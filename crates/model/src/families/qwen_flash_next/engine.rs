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
use gb_engine::{boot, Drafter, Engine, EngineConfig, NoDrafts};
use gb_exl3::checkpoint::{read_header_checked, scan, Checkpoint};
use gb_sched::{CostModel, MemoryProfile, ModelMemory};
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

/// The step table a member's cost model reads for a device class (`integrated` = unified memory GB10, `!integrated` = discrete GPU).
pub fn step_table_for(member: Member, integrated: bool) -> &'static [(usize, f64)] {
    match (member, integrated) {
        (Member::Qwen4Moe, false) => QWEN4_DISCRETE_STEP_MS,
        _ => step_table(member),
    }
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

/// `REXL3_NGRAM_WARM`: unset or `auto` decides from headroom, `0` turns warming off, any
/// other value forces it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmMode {
    Off,
    Auto,
    On,
}

pub fn warm_mode_from_env(value: Option<&str>) -> WarmMode {
    match value {
        None | Some("auto") => WarmMode::Auto,
        Some("0") => WarmMode::Off,
        Some(_) => WarmMode::On,
    }
}

/// Whether the n-gram warm should run. `Auto` runs it only when the reclaimable headroom left
/// after the weights still holds the whole table plus the floor; on a tight box the kernel would
/// reclaim the warm pages under pressure anyway, so skipping avoids the churn. `On` ignores
/// headroom, `Off` never warms. With no host figure (an old kernel) the device's numbers plan
/// the pool, and auto warms.
pub fn wants_warm(mode: WarmMode, host: Option<&MemInfo>, weights: u64, table: u64, floor: u64) -> bool {
    match mode {
        WarmMode::Off => false,
        WarmMode::On => true,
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

fn warm_word(want: bool, mode: WarmMode) -> &'static str {
    if want {
        "on"
    } else if mode == WarmMode::Auto {
        "auto-skip"
    } else {
        "off"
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
    if pool {
        return plan_memory_pool_cached_reserved(
            profile,
            free,
            floor,
            slots,
            kv_tokens_cap,
            0,
            snapshot_bytes,
            0,
            window_tokens,
            true,
            POOL_UNPROVEN_SPARE_BYTES,
        );
    }
    plan_memory_cached_windowed(profile, free, floor, slots, kv_tokens_cap, 0, cache, snapshot_bytes, 0, window_tokens)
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
    if o.vision.is_some() {
        return Err(ModelError::NotBuilt("Flash-Next images need vision_flash_next; start with --no-vision".into()));
    }
    Ok(())
}

/// The upstream canonical pack fingerprint covers indexed EXL3 groups and plain tensors.
/// Sidecars are outside the shard index, so fold their checked tensor descriptions
/// (including payload offsets) and file lengths without reading their payloads.
/// As with upstream's fingerprint, a payload edit with unchanged metadata is not detected.
/// `ck` is the scan of the pack in `dir` (`scan(dir, true)`); the sidecar headers are read from `dir`.
fn pack_header_fingerprint_of(dir: &Path, ck: &Checkpoint) -> Result<String, ModelError> {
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
    target: Checkpoint,
    draft_dir: Option<&Path>,
    allow_unvalidated: bool,
    load: impl FnOnce() -> Result<T, ModelError>,
) -> Result<(T, String, Pack, Option<Pack>), ModelError> {
    let pack = Pack::from_checkpoint(target)?;
    let draft = draft_dir.map(Pack::open).transpose()?;
    let target = crate::serve::check_packs(target_dir, &pack, draft.as_ref(), allow_unvalidated)?;
    boot::mark("packs_checked", None);
    Ok((load()?, target, pack, draft))
}

/// Whether this boot loads the pack's MTP head. It does only when a drafter proposes from the head: a DFlash2 draft given with `--draft` takes
/// its place, and `--no-drafts`, `--spec none` and `--spec copy` (which drafts from the context alone) never read it, so its weights, its KV
/// planes and the exact prefix head are neither planned nor loaded. `mtp_k` in [`build_engine`] reads the same options, so a head loaded here
/// is one the boot drafts with.
pub fn loads_mtp_head(mtp_layers: usize, draft_dir: Option<&Path>, o: &ServeOptions) -> bool {
    mtp_layers > 0 && draft_dir.is_none() && o.drafting && o.spec.uses_mtp()
}

pub fn build_engine(o: &ServeOptions) -> Result<Engine<FlashNextBackend>, ModelError> {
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
    // a DFlash2 draft given with `--draft` drafts instead of the MTP head, which is then left on disk (its KV planes are not planned)
    let draft_dir = draft_dir_of(o)?;
    let with_mtp = loads_mtp_head(cfg.mtp_layers, draft_dir, o);
    let profile = super::memory::memory_profile(
        &cfg,
        &MemoryOptions {
            window_rows: WINDOW_ROWS,
            prefill_rows: o.prefill_chunk,
            max_context,
            mtp: with_mtp,
            vision: None,
            trees: false,
        },
    )
    .map_err(|e| ModelError::Config(e.to_string()))?;

    // The pack is scanned once (its headers and EXL3 codebook markers, not the tensor payloads; a scan of the 3.05 bpw pack
    // takes seconds): the weight map, the pack gate, the prefix cache's header fingerprint and the weight load below all read
    // this scan. The weight map validates the entire text pack's headers, including both sidecars, as `WeightMap::from_dir` does.
    let ck = scan(&o.model_dir, true).map_err(|e| ModelError::Config(format!("Flash-Next pack: {e}")))?;
    let weights = WeightMap::from_checkpoint(&o.model_dir, &ck, &cfg)
        .map_err(|errors| ModelError::Config(format!("Flash-Next pack: {}", errors.join("; "))))?;
    boot::mark("packs_scanned", None);
    let mode = warm_mode_from_env(std::env::var("REXL3_NGRAM_WARM").ok().as_deref());
    let (loaded, target_fp, pack, draft_pack) =
        validate_scanned_pack_before_load(&o.model_dir, ck, draft_dir, o.allow_unvalidated_pack, || {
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
            Ok((table_bytes, gb_cuda::rt::mem_info()?.0 as u64))
        })?;
    let (table_bytes, cuda_free) = loaded;
    boot::mark("cuda_ready", None);
    // The device class decides the floor (a discrete GPU keeps its own small floor unless REXL3_MEMORY_FLOOR_GIB is set) and whether the
    // weights come out of the host's MemAvailable. Resolved once, before the draft and the plan read it.
    let integrated = hostmem::device_integrated();
    let floor_bytes = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated);
    let mut weight_bytes = weights
        .regions
        .iter()
        .try_fold(0u64, |sum, r| sum.checked_add(r.bytes))
        .ok_or_else(|| ModelError::Config("weight region sizes overflow".into()))?;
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
    let host = MemInfo::read();
    let want_warm = mode != WarmMode::Off
        && !cfg.ple_layer_ids.is_empty()
        && wants_warm(mode, host.as_ref(), warm_headroom_weights(integrated, weight_bytes), table_bytes, floor_bytes);
    let free = free_after_load_on(cuda_free, host.as_ref(), integrated, weight_bytes);
    eprintln!("{}", hostmem::memory_view_line_on(cuda_free, host.as_ref(), floor_bytes, integrated));
    eprintln!(
        "rexl3 event=flash_next_plan_weights weights_gib={:.2} warm_table_gib={:.2} ngram_warm={} free_after_gib={:.2} prefill_contract={}",
        gib(weight_bytes),
        gib(table_bytes),
        warm_word(want_warm, mode),
        gib(free),
        prefill_contract
    );
    boot::fact("plan_free_gib", format!("{:.1}", gib(free)));
    boot::fact("ngram_warm", warm_word(want_warm, mode));
    boot::fact("prefill_contract", prefill_contract);
    let kv_tokens_cap = crate::plan::requested_kv_tokens_for_window(o.kv_tokens, o.slots, max_context, o.max_model_len)
        .map_err(ModelError::Config)?;
    let snapshot_bytes = prefix::snapshot_bytes_with(&cfg, with_mtp, draft.is_some());
    // the cache is sized from the window, for `auto` and an explicit `--prefix-cache-mib` alike (`docs/PREFIX_CACHE_SIZING.md` section 5); a
    // pool-page cache (`--prefix-cache pool`) plans its snapshot slots and no pages (`plan_for_slots`)
    let plan_at = |slots: usize| {
        plan_for_slots(
            &profile,
            free,
            floor_bytes,
            slots,
            kv_tokens_cap,
            o.prefix_cache.request(),
            snapshot_bytes,
            max_context as u64,
            o.prefix_pool,
        )
    };
    let choice = choose_slots(o.slots, o.slots_auto, kv_tokens_cap, plan_at).map_err(|e| {
        ModelError::Config(format!("Flash-Next memory plan: {e}; MemAvailable after weights and warm table {:.1} GiB", gib(free)))
    })?;
    if choice.plan.kv_tokens < (choice.slots as u64 * MIN_TOKENS_PER_SLOT).min(kv_tokens_cap) {
        return Err(ModelError::Config("Flash-Next KV pool too small for the requested slots".into()));
    }
    let slots = choice.slots;
    if choice.shrunk() {
        eprintln!("rexl3 event=slots_shrunk requested={} granted={slots}", choice.requested);
    }
    let plan = choice.plan;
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
    let fingerprint = if plan.cache.enabled() {
        let target = pack_header_fingerprint_of(&o.model_dir, &pack.ck)?;
        Some(match &draft {
            Some(d) => format!("{target}|dflash2={}", d.check.fingerprint),
            None => target,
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
    let mut model = FlashNextModel::load_from(
        &o.model_dir,
        &pack,
        &weights,
        ModelOptions { slots, kv_pages: pool_pages, max_context, prefill_rows: o.prefill_chunk, warm: want_warm },
        with_mtp,
    )
    .map_err(|e| {
        crate::serve::allocation_error(
            "Flash-Next weights and engine buffers",
            e,
            weight_bytes.saturating_add(plan.planned_bytes(slots)),
            floor_bytes,
            host.as_ref(),
        )
    })?;
    // the scan has served the load: its host memory is released before the prefix arena is allocated
    drop(pack);
    // the draft joins the model before its snapshot arena (whose slots then keep the draft's window) and before any forward (the taps)
    let has_dflash = draft.is_some();
    if let Some(d) = draft {
        model.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes)?;
    }
    let mtp_k = if o.drafting && o.spec.uses_mtp() && model.has_mtp() {
        std::env::var("REXL3_MTP_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6).min(WINDOW_ROWS - 1)
    } else {
        0
    };
    let mut backend = FlashNextBackend::new(model, o.prefill_chunk, mtp_k);
    if let Some(fingerprint) = fingerprint {
        // a pool-page cache keeps its entries in the pool's idle pages: its budget has no pages of its own (`with_pool_prefix_cache`)
        let arena = if o.prefix_pool {
            backend.with_pool_prefix_cache(plan.cache, fingerprint)
        } else {
            backend.with_prefix_cache(plan.cache, fingerprint)
        };
        backend = arena.map_err(|e| {
            crate::serve::allocation_error(
                "Flash-Next prefix snapshot arena",
                e,
                weight_bytes.saturating_add(plan.planned_bytes(slots)),
                floor_bytes,
                host.as_ref(),
            )
        })?;
    }
    let mm = ModelMemory::from_profile(&profile, 0, 0);
    let pools = plan.pools(mm, slots, max_context).map_err(|e| ModelError::Config(e.to_string()))?;
    let drafting = o.drafting && o.spec.drafts();
    let make = make_drafter(drafting);
    boot::mark("kv_planned", Some(gib(plan.kv_tokens * profile.kv_bytes_per_token())));
    let engine = gb_engine::EngineBuilder::new(
        backend,
        pools,
        EngineConfig {
            max_rows: WINDOW_ROWS,
            max_drafts: 7,
            cost: CostModel::from_table(step_table_for(cfg.member, integrated).to_vec()),
            drafting,
        },
        make,
    )
    .build();
    let engine = engine.with_prefix_cache(flash_next_prefix_config(&|name| std::env::var(name).ok())?);
    // the MTP head drafts one stream at a time, so a round's head cost grows with the streams it drafts for: a model with a measured
    // round cost decides before the head runs which streams draft (`mtp_budget`); a DFlash2 draft keeps its own arbiter
    if mtp_k == 0 || has_dflash {
        return Ok(engine);
    }
    match super::mtp_budget::budget(super::mtp_budget::table_for(&cfg))? {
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
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, crate::draft::BLOCK)?;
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
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, crate::draft::BLOCK)?;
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
    let (draft, bytes) = crate::draft::Draft::declare_geom(
        &mut ctx,
        pack,
        *cfg.member.draft_geom(),
        head_bits,
        cfg.vocab,
        slots,
        ctx_rows,
        crate::draft::BLOCK,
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
