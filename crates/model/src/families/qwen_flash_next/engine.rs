//! Build a text-only Flash-Next engine. Weight regions and the warm n-gram table are
//! budgeted before loading, because the model contract allocates KV and weights together.
use super::backend::FlashNextBackend;
use super::config::{FlashNextConfig, Member};
use super::model::{FlashNextModel, ModelOptions};
use super::ngram::NgramTable;
use super::prefix;
use super::weights::WeightMap;
use crate::error::ModelError;
use crate::hostmem::{self, MemInfo};
use crate::memory::MemoryOptions;
use crate::pack::Pack;
use crate::plan::{
    choose_slots, plan_memory_cached_windowed, plan_memory_pool_cached_reserved, CacheRequest, MemoryPlan, PlanError,
    MIN_TOKENS_PER_SLOT, POOL_UNPROVEN_SPARE_BYTES,
};
use crate::serve::{gib, PrefixCacheOption, ServeOptions};
use gb_cuda::qfn_kv::QfnKvFmt;
use gb_engine::{boot, BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts};
use gb_exl3::checkpoint::{read_header_checked, scan, Checkpoint};
use gb_sched::{CostModel, MemoryProfile, ModelMemory, RoundCost, StepCost};
use sha2::{Digest, Sha256};
use std::path::Path;

const WINDOW_ROWS: usize = super::memory::WINDOW_ROWS;
/// Flash-Next's step times (ms) by window rows: the verify cost its cost model prices a round with.
pub const STEP_MS: &[(usize, f64)] =
    &[(1, 29.0), (2, 34.1), (3, 38.7), (4, 43.6), (5, 47.9), (6, 52.0), (8, 59.2), (16, 85.0), (32, 130.0), (64, 220.0)];
/// Qwen4-35B-A3B's measured step times (ms) by window rows on one GB10 (from the family scorecard). A single row costs 17.1 ms where Flash-Next's
/// table has 29.0. The unified-memory cost model does not read this table ([`step_table`]): it fails the Stage-4 burst proof (12/13).
pub const QWEN4_STEP_MS: &[(usize, f64)] =
    &[(1, 17.1), (2, 20.2), (3, 22.6), (4, 25.0), (5, 27.3), (6, 29.5), (8, 34.0), (16, 52.0), (32, 84.0), (64, 145.0)];

/// Qwen4-35B-A3B's measured step times (ms) by window rows on a discrete Ada GPU (RTX 4090, 1,008 GB/s): flatter verify-row slope
/// (~1.65x at 8 rows vs 2.0x on LPDDR5x GB10) so the DFlash2 arbiter picks the deeper verify windows the card can sustain.
pub const QWEN4_DISCRETE_STEP_MS: &[(usize, f64)] =
    &[(1, 6.8), (2, 7.6), (3, 8.2), (4, 8.8), (5, 9.4), (6, 10.0), (8, 11.2), (16, 16.5), (32, 27.0), (64, 48.0)];

/// The step table a member's cost model reads on a unified-memory device: [`STEP_MS`] for both members ([`QWEN4_STEP_MS`] is not read here).
pub fn step_table(member: Member) -> &'static [(usize, f64)] {
    match member {
        Member::FlashNext => STEP_MS,
        Member::Qwen4Moe => STEP_MS,
    }
}

/// L40S verify timings for the DFlash2 block's one through eight rows at one or two ranks. Larger batch rows retain the existing
/// extrapolation.
pub const DISCRETE_STEP_TABLE_LOW_RANK: &[(usize, f64)] = &[
    (1, super::spec::DISCRETE_STEP_MS_LOW_RANK[0] as f64),
    (2, super::spec::DISCRETE_STEP_MS_LOW_RANK[1] as f64),
    (3, super::spec::DISCRETE_STEP_MS_LOW_RANK[2] as f64),
    (4, super::spec::DISCRETE_STEP_MS_LOW_RANK[3] as f64),
    (5, super::spec::DISCRETE_STEP_MS_LOW_RANK[4] as f64),
    (6, super::spec::DISCRETE_STEP_MS_LOW_RANK[5] as f64),
    (7, super::spec::DISCRETE_STEP_MS_LOW_RANK[6] as f64),
    (8, super::spec::DISCRETE_STEP_MS_LOW_RANK[7] as f64),
    (16, 85.0),
    (32, 130.0),
    (64, 220.0),
];

/// The measured TP=4 curve, also used for every larger discrete TP group.
pub const DISCRETE_STEP_TABLE_HIGH_RANK: &[(usize, f64)] = &[
    (1, super::spec::DISCRETE_STEP_MS_HIGH_RANK[0] as f64),
    (2, super::spec::DISCRETE_STEP_MS_HIGH_RANK[1] as f64),
    (3, super::spec::DISCRETE_STEP_MS_HIGH_RANK[2] as f64),
    (4, super::spec::DISCRETE_STEP_MS_HIGH_RANK[3] as f64),
    (5, super::spec::DISCRETE_STEP_MS_HIGH_RANK[4] as f64),
    (6, super::spec::DISCRETE_STEP_MS_HIGH_RANK[5] as f64),
    (7, super::spec::DISCRETE_STEP_MS_HIGH_RANK[6] as f64),
    (8, super::spec::DISCRETE_STEP_MS_HIGH_RANK[7] as f64),
    (16, 85.0),
    (32, 130.0),
    (64, 220.0),
];

/// The step table a member's cost model reads for a device class and tensor-parallel group size: the Flash-Next discrete tables are
/// fitted per rank count (one or two ranks; three or more), Qwen4-MoE keeps its measured discrete table at any rank count.
pub fn step_ms_for_ranks(member: Member, integrated: bool, ranks: usize) -> &'static [(usize, f64)] {
    match (member, integrated) {
        (Member::Qwen4Moe, false) => QWEN4_DISCRETE_STEP_MS,
        (Member::FlashNext, false) if ranks >= 3 => DISCRETE_STEP_TABLE_HIGH_RANK,
        (Member::FlashNext, false) => DISCRETE_STEP_TABLE_LOW_RANK,
        _ => step_table(member),
    }
}

/// The step table a member's cost model reads for a device class (`integrated` = unified memory GB10, `!integrated` = discrete GPU).
pub fn step_table_for(member: Member, integrated: bool) -> &'static [(usize, f64)] {
    step_ms_for_ranks(member, integrated, 1)
}

/// Budget from reclaimable MemAvailable, not the smaller CUDA MemFree. The model
/// has not been loaded yet, so its weight regions must be deducted before the KV plan
/// is sized. The warmed n-gram table is NOT deducted: it lives in reclaimable page cache,
/// which `MemAvailable` already counts as recoverable, so subtracting it again would
/// double-count it as an anonymous/device reservation (and shrink the KV pool below what
/// a CF 131072 context needs). The planner takes its own reserve and floor out separately
/// (once).
///
/// The bytes the exact MTP draft-head copy adds to the weight plan: the first `MTP_HEAD_N`
/// columns of the packed LM head, derived from `cfg.vocab` (the same domain `mtpk::pick`
/// reads, validated again at model load). A pack whose checkpoint LM head is missing or does
/// not cover the candidate domain is refused here, before any memory plan is sized.
fn draft_head_plan_bytes(
    groups: &std::collections::BTreeMap<String, super::weights::Exl3Group>,
    vocab: usize,
) -> Result<u64, ModelError> {
    let h = groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let nv = super::model::draft_head_nv(vocab);
    super::model::check_draft_head_shapes(nv, h.n)?;
    let bits = h.bits.twice() as usize / 2;
    Ok(super::model::draft_head_prefix_bytes(h.k, nv, bits) as u64)
}

/// Bytes the DFlash2 restricted vocabulary sub-head will own, charged before the KV pool is sized.
/// A full head owns nothing beyond the target's already-loaded `lm_head`.
fn dflash_sub_head_plan_bytes(
    groups: &std::collections::BTreeMap<String, super::weights::Exl3Group>,
    cfg: &FlashNextConfig,
    slots: usize,
    block: usize,
) -> Result<u64, ModelError> {
    let Some(ranges) = crate::costs::DraftVocab::from_env()?.ranges() else { return Ok(0) };
    let head = groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let bits = head.bits.twice() as usize / 2;
    let max_seqs = slots.clamp(1, crate::draft::MAX_DRAFT_SEQS.min(128 / block));
    let max_rows = max_seqs * (block - 1);
    Ok(crate::draft::Draft::restricted_vocab_plan_bytes(&ranges, head.k, head.n, bits, cfg.hidden, max_rows)? as u64)
}

/// Device memory left for the KV plan after the loaded weights are deducted from the
/// planning figure (used by the 262K plan before the pool is sized), for the probed device class
/// (`hostmem::device_integrated`): a discrete GPU plans from the smaller of its free bytes and the host's
/// `MemAvailable`; at `integrated` == true this is the unified-memory rule to the byte.
fn free_after_load_on(cuda_free: u64, host: Option<&MemInfo>, integrated: bool, weights: u64) -> u64 {
    hostmem::planning_free_on(cuda_free, host, integrated).saturating_sub(weights)
}

/// [`free_after_load_on`] with the device class named last (the tests' seam).
fn free_after_load_for(cuda_free: u64, host: Option<&MemInfo>, weights: u64, integrated: bool) -> u64 {
    free_after_load_on(cuda_free, host, integrated, weights)
}

/// The bytes of the weight regions a rank holds (`with_mtp` false: the MTP head is left out, a group or a `--draft` boot never
/// loads it).
fn region_weight_bytes(weights: &WeightMap, with_mtp: bool) -> Result<u64, ModelError> {
    weights
        .regions
        .iter()
        .filter(|r| with_mtp || !r.name.starts_with("mtp"))
        .try_fold(0u64, |sum, r| sum.checked_add(r.bytes))
        .ok_or_else(|| ModelError::Config("weight region sizes overflow".into()))
}

/// Rank 0 must plan for the heaviest rank whenever expert ownership is uneven. A resident DFlash2 draft is an additional leader
/// allocation, not a substitute for another rank's target experts. The draft therefore must not suppress the target-weight skew delta:
/// the follower still owns its own target experts even though it does not load a draft.
fn leader_needs_weight_skew(group: Option<usize>, experts: usize, ranks: usize) -> bool {
    group == Some(0) && ranks > 1 && experts % ranks != 0
}

/// The heaviest rank's resident weight bytes, using the already-scanned tensor inventory.
fn max_rank_weight_bytes(weights: &WeightMap, cfg: &FlashNextConfig, ranks: usize, with_mtp: bool) -> Result<u64, ModelError> {
    let tensors: super::inventory::Tensors =
        weights.slots.iter().map(|(name, slot)| (name.clone(), (slot.dtype.clone(), slot.shape.clone()))).collect();
    let mut max = 0;
    for rank in 0..ranks {
        let own = gb_cuda::moe::ExpertOwnership::range(cfg.experts, rank, ranks)
            .map_err(|e| ModelError::Config(format!("expert ownership for rank {rank} of {ranks}: {e}")))?;
        let map = WeightMap::bind_owned(cfg, &tensors, Some(own))
            .map_err(|errors| ModelError::Config(format!("Flash-Next pack: {}", errors.join("; "))))?;
        max = max.max(region_weight_bytes(&map, with_mtp)?);
    }
    Ok(max)
}

/// The per-sequence drafter factory. Any drafting run installs a copy drafter per stream, so a round the backend
/// serves no native drafts for — every multi-request decode batch (the Flash-Next MTP head proposes for one sequence
/// at a time) and any pack without an MTP head — still speculates per stream. Native MTP drafts override it whenever
/// the backend proposes them (single-request rounds). Drafts never change what is emitted, only how many rows ride in
/// the verify window, so the fallback keeps the exactness contract.
fn make_drafter(drafting: bool) -> Box<dyn Fn() -> Box<dyn Drafter>> {
    if drafting {
        Box::new(|| Box::new(gb_spec::CopyDrafter::new(8, 7)))
    } else {
        Box::new(|| Box::new(NoDrafts))
    }
}

/// `REXL3_NGRAM_WARM`: unset or `auto` warms in the background when the memory plan leaves room
/// for the whole table, `background` always warms in the background, `0` turns warming off, any
/// other value warms before ready (readiness waits for the read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmMode {
    Off,
    Auto,
    Background,
    On,
}

pub fn warm_mode_from_env(value: Option<&str>) -> WarmMode {
    match value {
        None | Some("auto") => WarmMode::Auto,
        Some("0") => WarmMode::Off,
        Some("background") => WarmMode::Background,
        Some(_) => WarmMode::On,
    }
}

/// When the n-gram table is read into the page cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmPlan {
    /// Never: rows are faulted on first use (`0`, or `auto` when the plan leaves no room).
    Off,
    /// As the model loads (`REXL3_NGRAM_WARM=1`): readiness waits for the read, except on Qwen4-MoE, whose load starts it and goes
    /// on (`ngram::warm_background`; its `auto` too).
    AtLoad,
    /// After the boot's last allocation, while the server serves (`background`, or `auto` when the plan leaves room).
    Background,
}

/// When the table is warmed, from the mode and the memory plan. `spare` is what the plan leaves of MemAvailable after the
/// weights, every planned allocation (KV pool, prefix cache, reserves) and the floor (`None`: no host figure, e.g. an old
/// kernel). `auto` warms in the background only when the whole table fits in that spare. Where it does not (one GB10 at
/// the full 262,144-token window with the 22,528 MiB prefix cache: about 25 GiB spare for the 30.4 GiB table), a read
/// still leaves most of the table resident (about 27 GiB measured) and helps decode as much as a read before ready, but it
/// takes MemFree down to 2-3 GiB while MemAvailable stays flat, so every device allocation after ready has to reclaim page
/// cache first; `auto` skips it there and `background` is the explicit opt-in. Only an explicit `On` reads before ready.
pub fn warm_plan(mode: WarmMode, spare: Option<u64>, table: u64) -> WarmPlan {
    match mode {
        WarmMode::Off => WarmPlan::Off,
        WarmMode::On => WarmPlan::AtLoad,
        WarmMode::Background => WarmPlan::Background,
        WarmMode::Auto if spare.is_none_or(|s| s >= table) => WarmPlan::Background,
        WarmMode::Auto => WarmPlan::Off,
    }
}

/// Whether the n-gram warm should run. `Auto` runs it only when the reclaimable headroom left
/// after the weights still holds the whole table plus the floor; on a tight box the kernel would
/// reclaim the warm pages under pressure anyway, so skipping avoids the churn. `On` and
/// `Background` ignore headroom, `Off` never warms. With no host figure (an old kernel) the device's numbers plan
/// the pool, and auto warms.
pub fn wants_warm(mode: WarmMode, host: Option<&MemInfo>, weights: u64, table: u64, floor: u64) -> bool {
    match mode {
        WarmMode::Off => false,
        WarmMode::On | WarmMode::Background => true,
        WarmMode::Auto => host.map_or(true, |h| h.available.saturating_sub(weights) >= table.saturating_add(floor)),
    }
}

/// The weight bytes [`wants_warm`] measures the warm headroom after. A unified-memory device's weights come out of the `MemAvailable` the warm
/// decision reads; a discrete GPU holds them in its own VRAM, so none of them leave host memory.
fn warm_headroom_weights(integrated: bool, weights: u64) -> u64 {
    if integrated {
        weights
    } else {
        0
    }
}

/// What a full table read may take of the host's memory once the boot is done: MemAvailable less the weights and every planned
/// allocation (KV pool, prefix cache, reserves) on a unified-memory device, whose plan (`free`, already without the weights) comes
/// out of the same memory; a discrete GPU holds all of those in its own VRAM, so none of them leave host memory. The floor stays
/// free in both. `None` without a host figure.
fn warm_spare(integrated: bool, host: Option<&MemInfo>, free: u64, planned: u64, floor: u64) -> Option<u64> {
    let left = |h: &MemInfo| if integrated { free.saturating_sub(planned) } else { h.available };
    host.map(|h| left(h).saturating_sub(floor))
}

fn warm_word(plan: WarmPlan, mode: WarmMode) -> &'static str {
    match (plan, mode) {
        (WarmPlan::AtLoad, _) => "on",
        (WarmPlan::Background, _) => "background",
        (WarmPlan::Off, WarmMode::Auto) => "auto-skip",
        (WarmPlan::Off, _) => "off",
    }
}

/// The plan of `slots` slots. The window-sized cache beside the KV pool ([`plan_memory_cached_windowed`]); with `pool` (`--prefix-cache pool`)
/// the pool-page cache ([`plan_memory_pool_cached_reserved`]): the minimum two snapshot slots come out of the free bytes before the pool is
/// sized, and the cache has no pages of its own, so the pool is the plan without a cache. Any slot count (the planner's write-ahead reserve,
/// `plan::pool_write_ahead_pages`). In pool mode `cache` is not read: the serve layer admits `--prefix-cache pool` only with the cache on
/// (`serve::refuse_unbuilt_pool_cache`).
///
/// In pool mode the purchase is on: snapshot slots beyond the minimum come from the spare the KV pool left, less
/// [`POOL_UNPROVEN_SPARE_BYTES`] (the activation reserve does not prove that free) and the cache margin, up to the window rule's wanted count
/// (`max(8, 4 x slots)`). A tight box (a spare under that reserve) keeps the minimum two; a generous one holds the entries the streams need.
/// The reach is the pool either way.
#[allow(clippy::too_many_arguments)]
pub fn plan_for_slots(
    profile: &MemoryProfile,
    free: u64,
    floor: u64,
    slots: usize,
    kv_tokens_cap: u64,
    cache: CacheRequest,
    snapshot_bytes: u64,
    window_tokens: u64,
    pool: bool,
) -> Result<MemoryPlan, PlanError> {
    plan_for_slots_with_vision(profile, free, floor, slots, kv_tokens_cap, 0, cache, snapshot_bytes, window_tokens, pool)
}

#[allow(clippy::too_many_arguments)]
fn plan_for_slots_with_vision(
    profile: &MemoryProfile,
    free: u64,
    floor: u64,
    slots: usize,
    kv_tokens_cap: u64,
    vision_reserve: u64,
    cache: CacheRequest,
    snapshot_bytes: u64,
    window_tokens: u64,
    pool: bool,
) -> Result<MemoryPlan, PlanError> {
    if pool {
        return plan_memory_pool_cached_reserved(
            profile,
            free,
            floor,
            slots,
            kv_tokens_cap,
            vision_reserve,
            snapshot_bytes,
            0,
            window_tokens,
            true,
            POOL_UNPROVEN_SPARE_BYTES,
        );
    }
    plan_memory_cached_windowed(
        profile,
        free,
        floor,
        slots,
        kv_tokens_cap,
        vision_reserve,
        cache,
        snapshot_bytes,
        0,
        window_tokens,
    )
}

/// The reach a prefix cache reports at boot: a region cache's own pages, or for a pool-page cache the whole pool (`kv_tokens`), since its
/// entries keep any of the pool's idle pages and the cache has none of its own.
pub use crate::plan::{prefix_reach_tokens, prefix_reach_warning};

fn check_flash_options(o: &ServeOptions) -> Result<(), ModelError> {
    crate::serve::check_options(o)?;
    if o.window_rows != WINDOW_ROWS {
        return Err(ModelError::Config(format!("Flash-Next --window-rows must be {WINDOW_ROWS}")));
    }
    if o.max_model_len == 0 {
        return Err(ModelError::Config("--max-model-len must be at least 1".into()));
    }
    Ok(())
}

/// The upstream canonical pack fingerprint covers indexed EXL3 groups and plain tensors.
/// Sidecars are outside the shard index, so fold their checked tensor descriptions
/// (including payload offsets) and file lengths without reading their payloads.
/// As with upstream's fingerprint, a payload edit with unchanged metadata is not detected.
/// `ck` is the scan of the pack in `dir` (`scan(dir, true)`); the sidecar headers are read from `dir`.
pub(crate) fn pack_header_fingerprint_of(dir: &Path, ck: &Checkpoint) -> Result<String, ModelError> {
    let issues: Vec<_> = ck.issues.iter().filter(|issue| !issue.contains(" as the index says")).collect();
    if !issues.is_empty() {
        return Err(ModelError::Config(format!(
            "pack fingerprint: {}",
            issues.into_iter().map(String::as_str).collect::<Vec<_>>().join("; ")
        )));
    }
    let mut h = Sha256::new();
    h.update(b"rexl3-flash-next-pack-headers-v1\0");
    h.update(crate::fingerprint::fingerprint(ck).as_bytes());
    // the table file the pack is served from: a pack without stored rows names and hashes its coded table as it always did
    for file in [super::inventory::ngram_file(dir), super::inventory::MTP_MIXER_FILE] {
        let path = dir.join(file);
        // A pack may carry what a sidecar holds elsewhere, or not at all, exactly where the weight loader allows it: the MTP head's
        // input mixer in the indexed shards (the scan then names it), and no n-gram stage tensors at all (a pack the loader runs
        // only with the stage skipped). Such a pack's fingerprint folds the file's name as absent; every other missing sidecar is
        // refused here, as before, and a pack that has both files hashes as it always did.
        if !path.exists() {
            let names = || ck.plain.keys().chain(ck.groups.keys());
            let elsewhere = if file == super::inventory::MTP_MIXER_FILE {
                names().any(|k| k.starts_with("mtp.hyper_connection_mixer.")) || !names().any(|k| k.starts_with("mtp."))
            } else {
                !names().any(|k| k.contains(".ple."))
            };
            if elsewhere {
                h.update(file.as_bytes());
                h.update(b"\0absent\0");
                continue;
            }
        }
        let (_, _, entries) = read_header_checked(&path).map_err(|e| ModelError::Config(format!("pack fingerprint: {e}")))?;
        let size = path.metadata().map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?.len();
        h.update(file.as_bytes());
        h.update([0]);
        h.update(size.to_le_bytes());
        let mut header_digest = Sha256::new();
        header_digest.update((entries.len() as u64).to_le_bytes());
        for (name, entry) in entries {
            let dtype =
                entry.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| ModelError::Config(format!("{file}:{name}: dtype")))?;
            let shape = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ModelError::Config(format!("{file}:{name}: shape")))?;
            let offsets = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ModelError::Config(format!("{file}:{name}: offsets")))?;
            header_digest.update(name.as_bytes());
            header_digest.update([0]);
            header_digest.update(dtype.as_bytes());
            header_digest.update([0]);
            for values in [shape, offsets] {
                header_digest.update((values.len() as u64).to_le_bytes());
                for value in values {
                    let n =
                        value.as_u64().ok_or_else(|| ModelError::Config(format!("{file}:{name}: noninteger shape or offset")))?;
                    header_digest.update(n.to_le_bytes());
                }
            }
        }
        h.update(header_digest.finalize());
    }
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// What a Qwen4-MoE pack is served from, as one value: the pack's canonical fingerprint with the sidecars the engine loads folded
/// in ([`pack_header_fingerprint_of`]: the n-gram table file it reads, by name, size and header, and the MTP mixer file or its
/// absence). The canonical fingerprint covers the indexed shards only, so a folder with the stored rows and the same folder
/// without them (served from the coded table: different logits) share it; this value tells them apart, and a profile lock pins
/// it beside the files' hashes. `None` for a pack that is not this member (`ck` is `scan(dir, true)`). It is also the prefix
/// cache's namespace input, so two folders that differ here never share a saved prefix.
pub fn served_fingerprint(dir: &Path, ck: &Checkpoint) -> Option<Result<String, ModelError>> {
    (super::config::Member::of(&ck.config) == super::config::Member::Qwen4Moe).then(|| pack_header_fingerprint_of(dir, ck))
}

/// The pack gate before anything is loaded: the target against the validated list and, with `--draft`, the draft beside it (the shared
/// `serve::check_packs`, which records `target_fingerprint`, `draft_fingerprint`, `pack_validated` (the pair's name for a listed pair)
/// and `draft_validated` as boot facts, the identity `/metrics` and `/v1/models` report). `target` is the target's scan (`scan(dir, true)`),
/// refused here as `Pack::open` refuses it. Returns `load`'s value, the target's fingerprint, and the target and draft packs it opened,
/// which the load then reads instead of scanning them again.
fn validate_scanned_pack_before_load<T>(
    target_dir: &Path,
    target: TargetScan,
    draft_dir: Option<&Path>,
    allow_unvalidated: bool,
    load: impl FnOnce() -> Result<T, ModelError>,
) -> Result<(T, String, Pack, Option<Pack>), ModelError> {
    let (pack, gate_draft) = match target {
        TargetScan::Own(ck) => (Pack::from_checkpoint(ck)?, None),
        TargetScan::Gate(s) => (s.target, s.draft),
    };
    // the gate opened the draft in `--draft`, which is the one this boot drafts with whenever it drafts at all
    let draft = match (draft_dir, gate_draft) {
        (Some(_), Some(d)) => Some(d),
        (Some(dir), None) => Some(Pack::open(dir)?),
        (None, _) => None,
    };
    let target = crate::serve::check_packs(target_dir, &pack, draft.as_ref(), allow_unvalidated)?;
    boot::mark("packs_checked", None);
    Ok((load()?, target, pack, draft))
}

/// The target's scan as the build has it: its own (`scan(dir, true)`), or the pack gate's (`serve::check_pack_dirs`, already opened as a
/// pack, with the draft it opened).
enum TargetScan {
    Own(Checkpoint),
    Gate(crate::serve::ScannedPacks),
}

impl TargetScan {
    fn checkpoint(&self) -> &Checkpoint {
        match self {
            TargetScan::Own(ck) => ck,
            TargetScan::Gate(s) => &s.target.ck,
        }
    }
}

/// Whether this boot loads the pack's MTP head. It does only when a drafter proposes from the head: a DFlash2 draft given with `--draft` takes
/// its place, and `--no-drafts`, `--spec none` and `--spec copy` (which drafts from the context alone) never read it, so its weights, its KV
/// planes and the exact prefix head are neither planned nor loaded. `mtp_k` in [`build_engine`] reads the same options, so a head loaded here
/// is one the boot drafts with.
pub fn loads_mtp_head(mtp_layers: usize, draft_dir: Option<&Path>, o: &ServeOptions) -> bool {
    mtp_layers > 0 && draft_dir.is_none() && o.drafting && o.spec.uses_mtp()
}

/// What a boot decides before its model is loaded: the shapes, the memory plan (slots, KV pages, the prefix cache), the DFlash2 draft
/// (loaded already: the plan is made from what is free with it resident), and the facts the model and the engine are built with.
pub struct Planned {
    pub cfg: FlashNextConfig,
    /// The already scanned pack and rank-owned map, consumed by the weight load.
    pub pack: Option<Pack>,
    pub weights: Option<WeightMap>,
    /// The resident routed experts of this process (`None` on one GPU).
    pub own: Option<gb_cuda::moe::ExpertOwnership>,
    pub max_context: usize,
    pub profile: gb_sched::MemoryProfile,
    pub slots: usize,
    pub plan: MemoryPlan,
    /// KV pages the model allocates: the admitted pool and the prefix cache's pages.
    pub pool_pages: usize,
    /// The load reads the n-gram table ([`WarmPlan::AtLoad`]).
    pub want_warm: bool,
    /// The table is read once the boot has made its last allocation ([`WarmPlan::Background`]).
    pub background_warm: bool,
    /// The cache's format: the plan priced it, the model allocates it, and the boot facts and the prefix namespace name it.
    pub kv_fmt: QfnKvFmt,
    pub with_mtp: bool,
    /// The prefix cache's namespace fingerprint (the pack's headers and the draft's), when the cache is on.
    pub fingerprint: Option<String>,
    pub draft: Option<LoadedDraft>,
    pub weight_bytes: u64,
    pub host: Option<MemInfo>,
    /// The device class and the boot floor its plan is sized with.
    pub integrated: bool,
    pub floor_bytes: u64,
    /// The vision tower, loaded during the plan so the free figure already holds its weights and scratch (`serve::build_engine`
    /// does the same); `None` when the server asked for no vision or the pack carries no visual tensors.
    pub tower: Option<crate::vision::VisionTower>,
    /// The image-feature reserve the plan counted for `slots` in-flight images, which the vision service partitions its pool by.
    pub vision_reserve_bytes: u64,
}

impl Planned {
    /// The options the model is loaded with.
    pub fn model_options(&self, prefill_rows: usize) -> ModelOptions {
        ModelOptions {
            slots: self.slots,
            kv_pages: self.pool_pages,
            max_context: self.max_context,
            prefill_rows,
            warm: self.want_warm,
            kv_fmt: self.kv_fmt,
        }
    }
}

pub fn build_engine(o: &ServeOptions) -> Result<Engine<FlashNextBackend>, ModelError> {
    build_engine_from(o, None)
}

/// [`build_engine`] from the pack gate's scan of the target in `o.model_dir` (and of the draft in `o.draft_dir`), the boot's path
/// (`ModelFamily::build_scanned`): the pack is not scanned again.
pub fn build_engine_scanned(
    o: &ServeOptions,
    scanned: crate::serve::ScannedPacks,
) -> Result<Engine<FlashNextBackend>, ModelError> {
    build_engine_from(o, Some(scanned))
}

fn build_engine_from(
    o: &ServeOptions,
    scanned: Option<crate::serve::ScannedPacks>,
) -> Result<Engine<FlashNextBackend>, ModelError> {
    let p = plan_boot_from(o, None, scanned)?;
    finish_engine(o, p, |p, draft| {
        let mut model = FlashNextModel::load_from(
            &o.model_dir,
            p.pack.as_ref().expect("planned pack"),
            p.weights.as_ref().expect("planned weight map"),
            p.model_options(o.prefill_chunk),
            p.with_mtp,
        )
        .map_err(|e| {
            crate::serve::allocation_error(
                "Flash-Next weights and engine buffers",
                e,
                p.weight_bytes.saturating_add(p.plan.planned_bytes(p.slots)),
                p.floor_bytes,
                p.host.as_ref(),
            )
        })?;
        // the scan has served the load: its host memory is released before the prefix arena is allocated
        p.pack = None;
        p.weights = None;
        if p.background_warm {
            super::ngram::defer_background_warm(model.ngram_table());
        }
        // the draft joins the model before its snapshot arena (whose slots then keep the draft's window) and before any forward (the taps)
        if let Some(d) = draft {
            model.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes)?;
        }
        let mtp_k = if p.with_mtp && o.drafting && o.spec.uses_mtp() {
            std::env::var("REXL3_MTP_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).min(WINDOW_ROWS - 1)
        } else {
            0
        };
        Ok(FlashNextBackend::new(model, o.prefill_chunk, mtp_k))
    })
}

/// The boot's plan ([`Planned`]). `group` is this process's rank in a tensor-parallel group (`None`: one node): a rank never loads the
/// MTP head (it is not built for a group), and only rank 0 loads the DFlash2 draft.
pub fn plan_boot(o: &ServeOptions, group: Option<usize>) -> Result<Planned, ModelError> {
    plan_boot_from(o, group, None)
}

/// [`plan_boot`] from the pack gate's scan when the boot has it (`scanned`); without it the plan scans the pack itself.
fn plan_boot_from(
    o: &ServeOptions,
    group: Option<usize>,
    scanned: Option<crate::serve::ScannedPacks>,
) -> Result<Planned, ModelError> {
    check_flash_options(o)?;
    let mut cfg = FlashNextConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    cfg.check_shapes().map_err(ModelError::Config)?;
    if cfg.bringup_skip_ngram() {
        boot::fact("bringup", "n-gram stage skipped (REXL3_BRINGUP_QWEN4_NO_NGRAM=1): not the model's function");
    }
    // The declared prefill contract: the compensated-fp16 tensor-core hyper-connection pre-mix (hcg) is the
    // always-on default for tiled prefill on every qualifying shape (H % 4 == 0, hc >= 1, rank >= 1 — true of
    // this family); decode and GEMV prefill keep the fp32 `hcx::pre` reference. There is no switch (the env
    // reader was removed); the contract is unconditional. The marker is asserted by the gate recipe's expect_log.
    let prefill_contract = if cfg.hidden % 4 == 0 && cfg.hc_streams >= 1 && cfg.hc_lowrank >= 1 {
        "hcg-compensated-fp16"
    } else {
        "hcx-fp32-reference"
    };
    let max_context = o.max_model_len.min(cfg.max_position_embeddings);
    // a DFlash2 draft given with `--draft` drafts instead of the MTP head, which is then left on disk (its KV planes are not planned);
    // only rank 0 of a group loads it
    let draft_dir = if group.is_some_and(|r| r > 0) { None } else { draft_dir_of(o)? };
    let with_mtp = loads_mtp_head(cfg.mtp_layers, draft_dir, o) && group.is_none();
    // the cache's format (`REXL3_QFN_KV`; `--kv-dtype` names bf16 only), read once: the plan prices it, the model allocates it, and the boot,
    // the prefix namespace and the snapshot sizes below all name it
    let kv_fmt = QfnKvFmt::configured().map_err(ModelError::Config)?;
    // The family's memory model at the serving settings (`memory_options`: the window, the prefill chunk, the MTP head and the vision
    // component when the server asks for vision), with the context clamped to what the model accepts, as the planner always had it.
    let mem_opts = MemoryOptions { max_context, ..crate::serve::memory_options(o, with_mtp) };
    let profile =
        super::memory::memory_profile_with_kv(&cfg, &mem_opts, kv_fmt).map_err(|e| ModelError::Config(e.to_string()))?;

    let (own, ranks) = match group {
        Some(rank) => {
            let ranks = o.tp.as_ref().map(|t| t.ranks).ok_or_else(|| ModelError::Config("a TP rank needs --tp-ranks".into()))?;
            let own = gb_cuda::moe::ExpertOwnership::range(cfg.experts, rank, ranks)
                .map_err(|e| ModelError::Config(format!("expert ownership for rank {rank} of {ranks}: {e}")))?;
            (Some(own), ranks)
        }
        None => (None, 1),
    };
    // The pack is scanned once (its headers and EXL3 codebook markers, not the tensor payloads; a scan of the 3.05 bpw pack
    // takes seconds): the weight map, the pack gate, the prefix cache's header fingerprint and the weight load below all read
    // this scan, which is the boot's pack gate's when it hands it over (`scanned`). A rank binds only its owned routed experts; the same scan
    // feeds the pack gate, fingerprint and weight load.
    let target = match scanned {
        Some(s) => TargetScan::Gate(s),
        None => TargetScan::Own(scan(&o.model_dir, true).map_err(|e| ModelError::Config(format!("Flash-Next pack: {e}")))?),
    };
    let weights = WeightMap::from_checkpoint_owned(&o.model_dir, target.checkpoint(), &cfg, own.clone())
        .map_err(|errors| ModelError::Config(format!("Flash-Next pack: {}", errors.join("; "))))?;
    boot::mark("packs_scanned", None);
    let mode = warm_mode_from_env(std::env::var("REXL3_NGRAM_WARM").ok().as_deref());
    let (table_bytes, target_fp, pack, draft_pack) =
        validate_scanned_pack_before_load(&o.model_dir, target, draft_dir, o.allow_unvalidated_pack, || {
            let table_bytes = if mode != WarmMode::Off && !cfg.ple_layer_ids.is_empty() {
                let table = NgramTable::open(&o.model_dir, &cfg).map_err(ModelError::Config)?;
                (table.rows as u64)
                    .checked_mul(table.words as u64)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| ModelError::Config("n-gram table size overflows".into()))?
            } else {
                0
            };
            gb_cuda::rt::init_context()?;
            Ok(table_bytes)
        })?;
    boot::mark("cuda_ready", None);
    // The device class decides the floor (a discrete GPU keeps its own small floor unless REXL3_MEMORY_FLOOR_GIB is set) and whether the
    // weights come out of the host's MemAvailable. Resolved once, before the draft and the plan read it.
    let integrated = hostmem::device_integrated();
    let floor_bytes = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    // The vision tower is loaded before the device's free memory is read, so that figure already holds its weights and scratch (as
    // `serve::build_engine` does). The language model's weights are deducted from it below; the tower is not one of them.
    let tower = load_vision_tower(o, &pack, cfg.hidden)?;
    let has_tower = tower.is_some();
    // A rank counts only the regions it holds (and the MTP head only when this boot loads it); the ledger below adds the
    // per-rank collective staging, the DFlash2 tap and the exact MTP draft-head prefix on top of this figure.
    let mut weight_bytes = region_weight_bytes(&weights, with_mtp)?;
    // The exact MTP draft-head prefix: the model owns a device copy of the first MTP_HEAD_N columns of the LM head
    // (the drafter's whole candidate domain), so the plan accounts for its bytes before `free_after_load` sizes the KV
    // plan. Same domain and bytes as the model's `FlashNextModel::new` (both derive from `cfg.vocab` and validate the
    // checkpoint head covers it), so the plan stays truthful for the 262K contract.
    if with_mtp {
        let extra = draft_head_plan_bytes(&weights.groups, cfg.vocab)?;
        weight_bytes =
            weight_bytes.checked_add(extra).ok_or_else(|| ModelError::Config("prefix-head accounting overflow".into()))?;
        eprintln!("rexl3 event=mtp_exact_prefix_plan extra_bytes={extra}");
    }
    // The DFlash2 draft is loaded before the room that is left is measured (MemAvailable then no longer counts it); its tap buffer, which
    // the model allocates later, is planned with the weights.
    let draft = match (draft_dir, draft_pack) {
        (Some(dir), Some(draft_pack)) => {
            let d = load_draft_from(dir, &draft_pack, &cfg, &weights, o.slots, o.prefill_chunk, floor_bytes)?;
            let tap = super::model::tap_buffer_bytes(o.prefill_chunk.max(WINDOW_ROWS), cfg.hidden);
            weight_bytes = weight_bytes
                .checked_add(tap)
                .and_then(|b| b.checked_add(d.sub_head_bytes))
                .ok_or_else(|| ModelError::Config("draft tap and sub-head accounting overflow".into()))?;
            eprintln!(
                "rexl3 event=model_drafter drafter=dflash2 draft={} form={} draft_gib={:.2} tap_gib={:.3} sub_head_mib={} validated=\"{}\" mtp=not_loaded",
                d.check.fingerprint,
                d.form,
                gib(d.total_bytes),
                gib(tap),
                d.sub_head_bytes / (1 << 20),
                d.check.how(&target_fp)
            );
            boot::fact("model_drafter", "dflash2 (--draft); MTP head not loaded");
            Some(d)
        }
        _ => None,
    };
    // NCCL reserves the collective policy's per-peer one-shot staging slots (`model_tp.rs`); partial prefill adds no scratch.
    if group.is_some() {
        let dims = gb_cuda::moe::MoeDims {
            hidden: cfg.hidden,
            inter: cfg.moe_intermediate,
            experts: cfg.experts,
            topk: cfg.experts_per_tok,
            scale: 1.0,
            limit: 0.0,
        };
        let extra = super::model::tp_rank_extra_bytes(&dims, o.prefill_chunk, ranks)?;
        weight_bytes =
            weight_bytes.checked_add(extra).ok_or_else(|| ModelError::Config("rank buffer accounting overflow".into()))?;
    }
    let mut plan_weights = weight_bytes;
    if leader_needs_weight_skew(group, cfg.experts, ranks) {
        let max_rank_weights = max_rank_weight_bytes(&weights, &cfg, ranks, with_mtp)?;
        plan_weights = plan_weights
            .checked_add(max_rank_weights.saturating_sub(weight_bytes))
            .ok_or_else(|| ModelError::Config("rank weight-skew accounting overflow".into()))?;
    }
    // `load_draft` has resident device allocations, while the target weights, tap and future sub-head do not. Refresh
    // device free after that load: discrete planning then deducts only the not-yet-allocated bytes in `plan_weights`.
    // Integrated planning still selects the post-load host `MemAvailable` below, so the draft is never deducted twice.
    let cuda_free = gb_cuda::rt::mem_info()?.0 as u64;
    let host = MemInfo::read();
    let free = free_after_load_on(cuda_free, host.as_ref(), integrated, plan_weights);
    eprintln!("{}", hostmem::memory_view_line_on(cuda_free, host.as_ref(), floor_bytes, integrated));
    boot::fact("plan_free_gib", format!("{:.1}", gib(free)));
    boot::fact("prefill_contract", prefill_contract);
    boot::fact("kv_dtype", kv_fmt.name().to_string());
    let kv_tokens_cap = crate::plan::requested_kv_tokens_for_window(o.kv_tokens, o.slots, max_context, o.max_model_len)
        .map_err(ModelError::Config)?;
    let snapshot_bytes = prefix::snapshot_bytes_with(&cfg, with_mtp, draft.is_some());
    // the cache is sized from the window, for `auto` and an explicit `--prefix-cache-mib` alike (`docs/PREFIX_CACHE_SIZING.md` section 5); a
    // pool-page cache (`--prefix-cache pool`) plans its snapshot slots and no pages (`plan_for_slots_with_vision`).
    // The features of the images in flight come out of the pool (slots x images), priced per candidate slot count as the Qwen plan does.
    let plan_at = |slots: usize| match super::memory::counted_vision_reserve(&profile, mem_opts.vision, has_tower, slots) {
        Ok(vision_reserve) => plan_for_slots_with_vision(
            &profile,
            free,
            floor_bytes,
            slots,
            kv_tokens_cap,
            vision_reserve,
            o.prefix_cache.request(),
            snapshot_bytes,
            max_context as u64,
            o.prefix_pool,
        ),
        Err(e) => Err(PlanError::Memory(e)),
    };
    let choice = choose_slots(o.slots, o.slots_auto, kv_tokens_cap, plan_at).map_err(|e| {
        ModelError::Config(format!("Flash-Next memory plan: {e}; MemAvailable after weights and warm table {:.1} GiB", gib(free)))
    })?;
    if choice.plan.kv_tokens < (choice.slots as u64 * MIN_TOKENS_PER_SLOT).min(kv_tokens_cap) {
        return Err(ModelError::Config("Flash-Next KV pool too small for the requested slots".into()));
    }
    let slots = choice.slots;
    // when the table is warmed is decided from what the plan leaves: its pages are page cache, never planned, so the plan
    // itself is the same in every mode
    let spare = warm_spare(integrated, host.as_ref(), free, choice.plan.planned_bytes(slots), floor_bytes);
    let warm = if mode == WarmMode::Off || cfg.ple_layer_ids.is_empty() {
        WarmPlan::Off
    } else if mode == WarmMode::Auto && cfg.member == super::config::Member::Qwen4Moe {
        // this member's load starts its read behind readiness (`ngram::warm_background`) and keeps the headroom rule it was
        // measured with
        match wants_warm(mode, host.as_ref(), warm_headroom_weights(integrated, weight_bytes), table_bytes, floor_bytes) {
            true => WarmPlan::AtLoad,
            false => WarmPlan::Off,
        }
    } else {
        warm_plan(mode, spare, table_bytes)
    };
    let want_warm = warm == WarmPlan::AtLoad;
    let background_warm = warm == WarmPlan::Background;
    eprintln!(
        "rexl3 event=flash_next_plan_weights weights_gib={:.2} warm_table_gib={:.2} ngram_warm={} free_after_gib={:.2} spare_after_plan_gib={} prefill_contract={} kv_dtype={}",
        gib(weight_bytes),
        gib(table_bytes),
        warm_word(warm, mode),
        gib(free),
        spare.map_or("unknown".into(), |s| format!("{:.2}", gib(s))),
        prefill_contract,
        kv_fmt.name()
    );
    boot::fact("ngram_warm", warm_word(warm, mode));
    if choice.shrunk() {
        eprintln!("rexl3 event=slots_shrunk requested={} granted={slots}", choice.requested);
    }
    let plan = choice.plan;
    // The reserve the plan counted for this slot count, kept for the vision service it partitions its feature pool by.
    let vision_reserve_bytes = super::memory::counted_vision_reserve(&profile, mem_opts.vision, has_tower, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    eprintln!(
        "rexl3 event=flash_next_kv_plan kv_tokens={} slots={} kv_pages={} free_after_gib={:.2}",
        plan.kv_tokens,
        slots,
        plan.kv_blocks,
        gib(free)
    );
    if plan.cache.enabled() {
        // a pool-page cache reaches the pool (`prefix_reach_tokens`): its line names the mode, and no reach warning is due for it
        let reach = prefix_reach_tokens(&plan, o.prefix_pool);
        eprintln!(
            "rexl3 event=flash_next_prefix_plan entries={} pages={} gib={:.2} reach_tokens={reach} window={max_context} mode={}",
            plan.cache.snapshot_slots,
            plan.cache.page_blocks,
            gib(plan.cache.bytes()),
            if o.prefix_pool { "pool" } else { "region" }
        );
        boot::fact("prefix_cache_reach_tokens", reach.to_string());
        if o.prefix_pool {
            boot::fact("prefix_cache_mode", "pool");
        }
        if let Some(note) = prefix_reach_warning(reach, o.prefix_pool, max_context as u64) {
            eprintln!("rexl3 level=warn event=prefix_cache_reach reach_tokens={reach} window={max_context} note=\"{note}\"");
        }
    } else {
        let reason = if o.prefix_cache == PrefixCacheOption::Off { "off" } else { "insufficient spare memory for two entries" };
        eprintln!("rexl3 event=flash_next_prefix_plan entries=0 reason={reason}");
    }
    // the cache namespace covers the draft too: a snapshot keeps the draft's window
    // A cache of a format other than bf16 names it in the namespace as well, so a snapshot of one format is never restored
    // into another (bf16 keeps its fingerprint).
    let fingerprint = if plan.cache.enabled() {
        let target = pack_header_fingerprint_of(&o.model_dir, &pack.ck)?;
        let target = match &draft {
            Some(d) => format!("{target}|dflash2={}", d.check.fingerprint),
            None => target,
        };
        Some(match kv_fmt {
            QfnKvFmt::Bf16 => target,
            f => format!("{target}|kv={}", f.name()),
        })
    } else {
        None
    };
    let pool_pages = plan
        .kv_blocks
        .checked_add(plan.cache.page_blocks)
        .ok_or_else(|| ModelError::Config("Flash-Next KV page count overflows".into()))?;
    boot::fact("slots", slots.to_string());
    boot::fact("kv_pages", plan.kv_blocks.to_string());
    boot::fact("kv_tokens", plan.kv_tokens.to_string());
    Ok(Planned {
        cfg,
        pack: Some(pack),
        weights: Some(weights),
        own,
        max_context,
        profile,
        slots,
        plan,
        pool_pages,
        want_warm,
        background_warm,
        kv_fmt,
        with_mtp,
        fingerprint,
        draft,
        weight_bytes,
        host,
        integrated,
        floor_bytes,
        tower,
        vision_reserve_bytes,
    })
}

/// The engine over the backend `make` builds from the loaded model (given the plan and the draft, which it joins to its model): the prefix
/// cache's arena (on every rank of a group: the leader's runtime forwards it), the admission and the drafters.
pub fn finish_engine<M: super::backend::FlashNextRuntime>(
    o: &ServeOptions,
    mut p: Planned,
    make: impl FnOnce(&mut Planned, Option<LoadedDraft>) -> Result<FlashNextBackend<M>, ModelError>,
) -> Result<Engine<FlashNextBackend<M>>, ModelError> {
    let ranks = o.tp.as_ref().map_or(1, |tp| tp.ranks);
    let has_dflash = p.draft.is_some();
    let mtp_k = if p.with_mtp && o.drafting && o.spec.uses_mtp() {
        std::env::var("REXL3_MTP_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).min(WINDOW_ROWS - 1)
    } else {
        0
    };
    let draft = p.draft.take();
    let mut backend = make(&mut p, draft)?.with_tp_ranks(ranks);
    if let Some(fingerprint) = p.fingerprint.clone() {
        // a pool-page cache keeps its entries in the pool's idle pages: its budget has no pages of its own (`with_pool_prefix_cache`)
        let arena = if o.prefix_pool {
            backend.with_pool_prefix_cache(p.plan.cache, fingerprint)
        } else {
            backend.with_prefix_cache(p.plan.cache, fingerprint)
        };
        backend = arena.map_err(|e| {
            crate::serve::allocation_error(
                "Flash-Next prefix snapshot arena",
                e,
                p.weight_bytes.saturating_add(p.plan.planned_bytes(p.slots)),
                p.floor_bytes,
                p.host.as_ref(),
            )
        })?;
    }
    let mm = ModelMemory::from_profile(&p.profile, 0, 0);
    let pools = p.plan.pools(mm, p.slots, p.max_context).map_err(|e| ModelError::Config(e.to_string()))?;
    let drafting = o.drafting && o.spec.drafts();
    let drafter = make_drafter(drafting);
    boot::mark("kv_planned", Some(gib(p.plan.kv_tokens * p.profile.kv_bytes_per_token())));
    let cost = CostModel::from_table(step_ms_for_ranks(p.cfg.member, p.integrated, ranks).to_vec());
    let engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig { max_rows: WINDOW_ROWS, max_drafts: 7, cost: cost.clone(), drafting },
        drafter,
    )
    .build();
    // Every device with a DFlash2 draft prices verify rows only and lets `DraftSpec`'s arbiter own the depth: the
    // integrated-memory (GB10) path used to keep `BudgetPolicy::Legacy`, whose second trim is decided by the verify
    // step alone and so priced the draft at nothing on the very device the draft was tuned for.
    let engine = if has_dflash {
        eprintln!(
            "rexl3 event=spec_budget policy=plan drafter=dflash family=qwen_flash_next device={}",
            if p.integrated { "integrated" } else { "discrete" }
        );
        engine.with_budget(
            BudgetPolicy::Plan,
            RoundCost {
                verify: StepCost::rows_only(cost),
                tree_verify: None,
                draft: None,
                kv_ms_per_token: 0.0,
                kv_pass_ms_per_token: 0.0,
                fixed_ms: 0.0,
            },
        )
    } else {
        engine
    };
    // the vision service goes up once the engine is built: its feature reserve is the one this plan counted (`slots` x images)
    if let (Some(slot), Some(tower)) = (&o.vision, p.tower.take()) {
        let vision_reserve = p.vision_reserve_bytes;
        boot::fact("vision_features_reserve_gib", format!("{:.2}", gib(vision_reserve)));
        let svc = crate::serve::qwen_vision_service(tower, o.max_image_tokens, vision_reserve)?;
        let _ = slot.set(std::sync::Arc::new(svc));
    }
    let engine = engine.with_prefix_cache(flash_next_prefix_config(&|name| std::env::var(name).ok())?);
    // every boot allocation is made (the prefix arena included): a background warm of the n-gram table starts now and never
    // delays ready
    super::ngram::start_deferred_warm();
    // the MTP head drafts one stream at a time, so a round's head cost grows with the streams it drafts for: a model with a measured
    // round cost decides before the head runs which streams draft (`mtp_budget`); a DFlash2 draft keeps its own arbiter
    if mtp_k == 0 || has_dflash {
        return Ok(engine);
    }
    match super::mtp_budget::budget(super::mtp_budget::table_for(&p.cfg))? {
        Some((policy, cost)) => {
            eprintln!(
                "rexl3 event=spec_budget policy={} drafter=mtp family=qwen_flash_next",
                format!("{policy:?}").to_lowercase()
            );
            Ok(engine.with_budget(policy, cost))
        }
        None => Ok(engine),
    }
}

/// The Qwen3.8-Flash-Next vision tower, when the server asks for vision (`o.vision`) and the pack's `vision_config` is the tower this
/// encoder runs at the language model's width (`hidden`, 2560): loaded from the pack in a pipeline of its own, its scratch sized for
/// `o.max_image_tokens` patches' worth of tokens. A config the encoder does not run — or a text-only pack that kept upstream
/// `vision_config` in `config.json` without shipping the `model.visual.*` tensors — is logged and the engine serves text, refusing
/// images by name (`event=no_vision_tower`), as the Qwen and GLM engines do; a tower that is present and fails to load is an error.
fn load_vision_tower(o: &ServeOptions, pack: &Pack, hidden: usize) -> Result<Option<crate::vision::VisionTower>, ModelError> {
    if o.vision.is_none() {
        return Ok(None);
    }
    let cfg_json = std::fs::read_to_string(o.model_dir.join("config.json")).unwrap_or_default();
    if let Err(e) = crate::vision::check_config_with_out_hidden(&cfg_json, hidden) {
        eprintln!("rexl3 level=warn event=no_vision_tower reason=\"{e}\" (image requests will be refused)");
        return Ok(None);
    }
    if !pack.has_plain("model.visual.patch_embed.proj.weight") {
        eprintln!(
            "rexl3 level=warn event=no_vision_tower reason=\"the pack has no vision tower\" (image requests will be refused)"
        );
        return Ok(None);
    }
    let tower = crate::vision::VisionTower::load_with_out_hidden(pack, o.max_image_tokens * 4, hidden)?;
    boot::mark("vision_loaded", Some(gib(tower.weight_bytes as u64 + tower.scratch_bytes() as u64)));
    boot::fact("vision_scratch_gib", format!("{:.2}", gib(tower.scratch_bytes() as u64)));
    Ok(Some(tower))
}

/// The DFlash2 draft directory this boot drafts with: `--draft` when drafting is on. `--spec mtp` names the pack's MTP head, so it is
/// refused with a draft rather than served with another drafter (`--spec copy` never reaches here with one: `serve::draft_dir_for`).
pub fn draft_dir_of(o: &ServeOptions) -> Result<Option<&Path>, ModelError> {
    let Some(dir) = o.draft_dir.as_deref().filter(|_| o.drafting && o.spec.drafts()) else { return Ok(None) };
    if o.spec == gb_spec::SpecMode::Mtp {
        return Err(ModelError::Config(format!(
            "--spec mtp drafts with the pack's MTP head, and --draft {} gives a DFlash2 draft instead: pass --spec auto to draft with it, \
             or leave --draft out to draft with the MTP head",
            dir.display()
        )));
    }
    Ok(Some(dir))
}

/// A loaded DFlash2 draft, before it joins the model.
pub struct LoadedDraft {
    pub draft: crate::draft::Draft,
    pub check: crate::draft::DraftCheck,
    /// Bytes of its weights (the context rings excluded) and of everything it allocated.
    pub weight_bytes: u64,
    /// Bytes the restricted vocabulary sub-head will add after this load, already charged to the target plan.
    pub sub_head_bytes: u64,
    pub total_bytes: u64,
    pub form: &'static str,
}

/// Load the DFlash2 draft at `dir` for a target of `cfg` (whose `lm_head` the pack's `weights` describe) serving `slots` slots in prompt
/// chunks of `chunk` rows: the structural check first (refused by name), then its weights and context rings.
pub fn load_draft(
    dir: &Path,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let check = super::dflash::check_dir(dir, cfg)?;
    let block = crate::draft::draft_block_from_env()?;
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, block)?;
    let pack = Pack::open(dir).map_err(|e| ModelError::Config(format!("{}: {e}", dir.display())))?;
    load_checked_draft(&pack, check, sub_head_bytes, cfg, weights, slots, chunk, floor)
}

/// [`load_draft`] with the draft in `dir` already opened as `pack` (what `Pack::open(dir)` returns), so it is not scanned again.
pub fn load_draft_from(
    dir: &Path,
    pack: &Pack,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let check = super::dflash::check_dir(dir, cfg)?;
    let block = crate::draft::draft_block_from_env()?;
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, block)?;
    load_checked_draft(pack, check, sub_head_bytes, cfg, weights, slots, chunk, floor)
}

#[allow(clippy::too_many_arguments)]
fn load_checked_draft(
    pack: &Pack,
    check: crate::draft::DraftCheck,
    sub_head_bytes: u64,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let head = weights.groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let head_bits = head.bits.twice() as usize / 2;
    let form = if pack.has_group("fc") { "exl3" } else { "bf16" };
    let before = MemInfo::read().map(|m| m.available);
    // one arena block sized to the pack, not the default 1 GiB blocks (their unused tail would be most of a 0.5 GiB draft's footprint)
    let fp8 = crate::draft::use_fp8_draft(*cfg.member.draft_geom());
    let mut ctx = crate::loadctx::LoadCtx::from_env_with_block(crate::draft::arena_block_bytes(pack, fp8));
    // the absorbs come in pieces of at most one window (`model_dflash.rs`), so the draft's context scratch is sized for one piece
    let ctx_rows = chunk.min(super::dflash::WINDOW);
    let block = crate::draft::draft_block_from_env()?;
    let (draft, bytes) = crate::draft::Draft::declare_geom(
        &mut ctx,
        pack,
        *cfg.member.draft_geom(),
        head_bits,
        cfg.vocab,
        slots,
        ctx_rows,
        block,
    )?;
    ctx.finish()?;
    let ring = gb_cuda::dflash2::DraftCtxLayout::with_kv_heads(slots, cfg.member.draft_geom().kv_heads).total_bytes() as u64;
    let after = MemInfo::read().map(|m| m.available);
    let total_bytes = match (before, after) {
        (Some(b), Some(a)) => b.saturating_sub(a).max(bytes as u64),
        _ => bytes as u64,
    };
    if after.is_some_and(|a| a < floor) {
        return Err(ModelError::Config(format!(
            "the DFlash2 draft ({:.2} GiB) leaves MemAvailable below the {:.2} GiB floor: start without --draft",
            gib(total_bytes),
            gib(floor)
        )));
    }
    Ok(LoadedDraft { draft, check, weight_bytes: bytes as u64 - ring, sub_head_bytes, total_bytes, form })
}

/// The Flash-Next prefix config: the interactive cut policy (cuts that serve a second question about a long document and a short tool
/// loop; the default policy serves neither), then the environment's overrides as in [`crate::serve::prefix_config_from_env`]. The restore
/// path is exact at any cut: `restore` copies the partial page and scrubs the donor's continuation (K/V rows and QSA pooled-key groups at
/// or beyond the cut) before the resumed sequence rewrites those positions, so no `cut_align` rounding is needed and short shared prefixes
/// (under one KV page) hit again.
fn flash_next_prefix_config(var: &dyn Fn(&str) -> Option<String>) -> Result<gb_engine::PrefixConfig, ModelError> {
    let c = crate::serve::interactive_prefix_config_from(var)?;
    Ok(c)
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;

/// The Qwen4 boot's decisions, checked where they are made: the step table the cost model reads, the rule that loads the MTP head, the
/// warm headroom of a discrete device, and the floor a boot keeps. The floor reads the process environment through the function the boot
/// calls, so its defaults are asserted only when `REXL3_MEMORY_FLOOR_GIB` is unset, and the override is asserted when it is set.
#[cfg(test)]
mod qwen4_boot_tests {
    use super::*;
    use crate::serve::{floor_bytes_for_device, SpecMode, DISCRETE_MEMORY_FLOOR};

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_qwen4_cost_table_is_the_gb10_measurement_and_the_unified_cost_model_reads_the_flash_next_table() {
        let ms: Vec<f64> = QWEN4_STEP_MS.iter().map(|&(_, ms)| ms).collect();
        assert_eq!(ms, vec![17.1, 20.2, 22.6, 25.0, 27.3, 29.5, 34.0, 52.0, 84.0, 145.0]);
        // both members price a unified-memory round from STEP_MS: the Qwen4 table fails the Stage-4 burst proof
        assert_eq!(step_table(Member::Qwen4Moe), STEP_MS, "by value: the Qwen4 member reads the Flash-Next table here");
        assert_eq!(step_table(Member::FlashNext), STEP_MS);
        // a one-row round is priced at the table the member reads
        assert!((CostModel::from_table(step_table(Member::Qwen4Moe).to_vec()).ms(1) - 29.0).abs() < 1e-9);
        assert!((CostModel::from_table(step_table(Member::FlashNext).to_vec()).ms(1) - 29.0).abs() < 1e-9);
        // the table meets the cost model's contract: rows strictly increase and the cost never decreases
        assert!(QWEN4_STEP_MS.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
    }

    #[test]
    fn the_mtp_head_loads_only_where_a_drafter_proposes_from_it() {
        let opts = |drafting: bool, spec: SpecMode| {
            let mut o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
            o.drafting = drafting;
            o.spec = spec;
            o
        };
        // the default serve and an explicit MTP serve load the head
        assert!(loads_mtp_head(1, None, &opts(true, SpecMode::Auto)));
        assert!(loads_mtp_head(1, None, &opts(true, SpecMode::Mtp)));
        // `--spec none` and `--spec copy` never propose from the head, so it is neither loaded nor planned
        assert!(!loads_mtp_head(1, None, &opts(true, SpecMode::None)));
        assert!(!loads_mtp_head(1, None, &opts(true, SpecMode::Copy)));
        // without drafting nothing proposes, whatever the spec
        assert!(!loads_mtp_head(1, None, &opts(false, SpecMode::Auto)));
        assert!(!loads_mtp_head(1, None, &opts(false, SpecMode::Mtp)));
        // a DFlash2 draft takes the head's place, and a pack without MTP layers has no head
        assert!(!loads_mtp_head(1, Some(std::path::Path::new("/draft")), &opts(true, SpecMode::Auto)));
        assert!(!loads_mtp_head(0, None, &opts(true, SpecMode::Mtp)));
    }

    /// A discrete GPU's weights live in its own VRAM, so they do not come out of the host's available memory: with 40 GiB available, a
    /// 36 GiB table warms on a discrete device whose 40 GiB of weights are not measured against the host, and not on a unified one.
    #[test]
    fn a_discrete_devices_weights_do_not_come_out_of_the_host_headroom() {
        let host = MemInfo { available: 40 * GIB, ..MemInfo::default() };
        let (weights, table, floor) = (40 * GIB, 36 * GIB, DISCRETE_MEMORY_FLOOR);
        assert!(wants_warm(WarmMode::Auto, Some(&host), warm_headroom_weights(false, weights), table, floor));
        assert!(!wants_warm(WarmMode::Auto, Some(&host), warm_headroom_weights(true, weights), table, floor));
        assert_eq!((warm_headroom_weights(true, weights), warm_headroom_weights(false, weights)), (weights, 0));
    }

    /// A discrete GPU keeps 0.5 GiB and a unified-memory device keeps the options' 8 GiB, unless `REXL3_MEMORY_FLOOR_GIB` is set: an
    /// explicit floor wins on both classes.
    #[test]
    fn the_boot_floor_is_the_discrete_default_unless_the_environment_sets_one() {
        let unified_default = 8 * GIB;
        if std::env::var_os("REXL3_MEMORY_FLOOR_GIB").is_some() {
            eprintln!("REXL3_MEMORY_FLOOR_GIB is set in this environment: the default floors are not asserted");
            assert_eq!(floor_bytes_for_device(3 * GIB, false), 3 * GIB, "an explicit floor wins on a discrete device");
            assert_eq!(floor_bytes_for_device(3 * GIB, true), 3 * GIB, "an explicit floor wins on a unified device");
            return;
        }
        assert_eq!(floor_bytes_for_device(unified_default, false), DISCRETE_MEMORY_FLOOR);
        assert_eq!(floor_bytes_for_device(unified_default, true), unified_default);
    }
}
