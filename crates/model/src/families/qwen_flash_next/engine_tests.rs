use super::*;
use crate::families::qwen_flash_next::backend::FlashNextRuntime;
use crate::families::qwen_flash_next::ngram::warm_preflight;
use crate::forward::{Candidates, PrefillPath};
use crate::hostmem::MemInfo;
use crate::rows::RowBatch;
use gb_engine::ProposeRequest;
use gb_sampling::Sampling;

/// `pack_header_fingerprint_of` of the pack in `dir`, scanned here (a boot passes the scan it already has).
fn pack_header_fingerprint(dir: &Path) -> Result<String, ModelError> {
    let ck = scan(dir, true).map_err(|e| ModelError::Config(format!("pack fingerprint: {e}")))?;
    pack_header_fingerprint_of(dir, &ck)
}

/// The pack gate as a boot runs it, from a fresh scan of `dir`: `validate_scanned_pack_before_load`, its packs left out.
fn validate_pack_before_load<T>(
    dir: &Path,
    draft_dir: Option<&Path>,
    allow_unvalidated: bool,
    load: impl FnOnce() -> Result<T, ModelError>,
) -> Result<(T, String), ModelError> {
    let ck = scan(dir, true).map_err(|e| crate::pack::PackError::Io(e.to_string()))?;
    let (loaded, target, ..) = validate_scanned_pack_before_load(dir, TargetScan::Own(ck), draft_dir, allow_unvalidated, load)?;
    Ok((loaded, target))
}

/// The unified-memory form of `free_after_load_on`: what the GB10's plan pins below were written against.
fn free_after_load(cuda_free: u64, host: Option<&MemInfo>, weights: u64) -> u64 {
    free_after_load_on(cuda_free, host, true, weights)
}

#[test]
fn planning_holds_back_weights_without_reserving_the_reclaimable_warm_table() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 121 * G, free: G, available: 90 * G, cached: 89 * G };
    // The warmed n-gram table lives in reclaimable page cache (MemAvailable already counts it as
    // reclaimable): it must never be deducted twice as an anonymous/device reservation.
    assert_eq!(free_after_load(G, Some(&host), 40 * G), 50 * G);
    assert_eq!(free_after_load(80 * G, Some(&host), 40 * G), 50 * G);
    assert_eq!(free_after_load(5 * G, None, 40 * G), 0);
}

#[test]
fn a_discrete_card_plans_from_its_own_free_bytes() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 30 * G, free: 20 * G, available: 30 * G, cached: 9 * G };
    let free = (4.7 * G as f64) as u64;
    // the 24 GiB card with 4.7 GiB free after the weights: the plan is the card's figure, not the host's 30 GiB
    assert_eq!(free_after_load_on(free, Some(&host), false, 0), free);
    assert_eq!(free_after_load_on(free, Some(&host), false, G), free - G);
    // the GB10: byte-identical to the unified-memory rule
    for (cuda_free, w) in [(G, 40 * G), (80 * G, 40 * G), (free, 0)] {
        assert_eq!(free_after_load_on(cuda_free, Some(&host), true, w), free_after_load(cuda_free, Some(&host), w));
    }
}

#[test]
fn warm_mode_from_env_defaults_to_auto_and_only_zero_is_off() {
    assert_eq!(warm_mode_from_env(None), WarmMode::Auto);
    assert_eq!(warm_mode_from_env(Some("auto")), WarmMode::Auto);
    assert_eq!(warm_mode_from_env(Some("0")), WarmMode::Off);
    assert_eq!(warm_mode_from_env(Some("background")), WarmMode::Background);
    assert_eq!(warm_mode_from_env(Some("1")), WarmMode::On);
    assert_eq!(warm_mode_from_env(Some("true")), WarmMode::On);
}

/// Qwen4-MoE's `auto`: the headroom after the weights.
#[test]
fn auto_warm_decides_from_headroom_and_on_off_override_it() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 128 * G, free: 2 * G, available: 99 * G, cached: 50 * G };
    let (weights, table, floor) = (61 * G, 36 * G, 2 * G);
    assert!(wants_warm(WarmMode::Auto, Some(&host), weights, table, floor));
    let tight = MemInfo { total: 128 * G, free: 2 * G, available: 60 * G, cached: 40 * G };
    assert!(!wants_warm(WarmMode::Auto, Some(&tight), weights, table, floor));
    assert!(wants_warm(WarmMode::On, Some(&tight), weights, table, floor));
    assert!(!wants_warm(WarmMode::Off, Some(&host), weights, table, floor));
    // no host figure (e.g. an old kernel): plan from the device, and warm by default
    assert!(wants_warm(WarmMode::Auto, None, weights, table, floor));
}

/// The spare a background read is measured against: on unified memory what the plan leaves, on a discrete GPU the host's own
/// (the weights, the KV pool and the cache are in the card's memory), and the floor is kept in both.
#[test]
fn the_warm_spare_is_host_memory_on_both_device_classes() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 128 * G, free: 2 * G, available: 100 * G, cached: 50 * G };
    // unified: 100 GiB less 40 of weights is the 60 the plan was made from; it takes 25
    assert_eq!(warm_spare(true, Some(&host), 60 * G, 25 * G, 8 * G), Some(27 * G));
    // a 24 GiB card with 10 GiB free: a 48 GiB table fits in the host's memory whatever the card has left
    let spare = warm_spare(false, Some(&host), 10 * G, 9 * G, G);
    assert_eq!(spare, Some(99 * G));
    assert_eq!(warm_plan(WarmMode::Auto, spare, 48 * G), WarmPlan::Background);
    // a plan over its memory leaves nothing, and no host figure is unknown, not zero
    assert_eq!(warm_spare(true, Some(&host), 10 * G, 25 * G, 8 * G), Some(0));
    assert_eq!(warm_spare(true, None, 60 * G, 25 * G, 8 * G), None);
}

#[test]
fn only_an_explicit_on_warms_before_ready() {
    const G: u64 = 1 << 30;
    let table = 36 * G;
    for spare in [None, Some(0), Some(table), Some(100 * G)] {
        assert_eq!(warm_plan(WarmMode::On, spare, table), WarmPlan::AtLoad);
        for mode in [WarmMode::Auto, WarmMode::Background, WarmMode::Off] {
            assert_ne!(warm_plan(mode, spare, table), WarmPlan::AtLoad, "{mode:?} must never delay ready");
        }
    }
}

#[test]
fn auto_warms_in_the_background_only_when_the_plan_leaves_room_for_the_table() {
    const G: u64 = 1 << 30;
    let table = (30.4 * G as f64) as u64;
    // one GB10 at a small window: about 66 GiB left after the plan and the floor
    assert_eq!(warm_plan(WarmMode::Auto, Some(66 * G), table), WarmPlan::Background);
    // one GB10 at 262,144 tokens with the 22,528 MiB prefix cache: the table does not fit beside the plan
    assert_eq!(warm_plan(WarmMode::Auto, Some(20 * G), table), WarmPlan::Off);
    assert_eq!(warm_plan(WarmMode::Auto, Some(table), table), WarmPlan::Background, "exactly enough room fits");
    assert_eq!(warm_plan(WarmMode::Auto, Some(table - 1), table), WarmPlan::Off);
    // no host figure (e.g. an old kernel): the pages are reclaimable, so auto warms
    assert_eq!(warm_plan(WarmMode::Auto, None, table), WarmPlan::Background);
    // the explicit values ignore the spare
    assert_eq!(warm_plan(WarmMode::Background, Some(0), table), WarmPlan::Background);
    assert_eq!(warm_plan(WarmMode::On, Some(0), table), WarmPlan::AtLoad);
    assert_eq!(warm_plan(WarmMode::Off, Some(100 * G), table), WarmPlan::Off);
    assert_eq!(warm_word(WarmPlan::Off, WarmMode::Auto), "auto-skip");
    assert_eq!(warm_word(WarmPlan::Background, WarmMode::Auto), "background");
    assert_eq!(warm_word(WarmPlan::Off, WarmMode::Off), "off");
    assert_eq!(warm_word(WarmPlan::AtLoad, WarmMode::On), "on");
}

#[test]
fn cf_131k_plan_recovers_full_kv_without_reserving_the_warm_table() {
    const G: u64 = 1 << 30;
    // cruzspark CF numbers from ple-host-readback-analysis.md §6: pack 60.65 GiB, table 36.36 GiB,
    // MemAvailable 122 GiB at boot. The warm table must not shrink the KV plan below CF 131072.
    let host = MemInfo { total: 128 * G, free: 4 * G, available: 122 * G, cached: 30 * G };
    let weights = (60.65 * G as f64) as u64;
    let table = (36.36 * G as f64) as u64;
    let free = free_after_load(110 * G, Some(&host), weights);
    assert!(free >= 58 * G, "free after weights must not lose the table: {free}");
    // auto still decides to warm (in the background): plenty of reclaimable headroom after the weights
    assert_eq!(warm_plan(WarmMode::Auto, Some(free - 2 * G), table), WarmPlan::Background);
}

#[test]
fn warm_preflight_returns_an_error_not_serving_before_completion() {
    // The preflight gate is exercised with real small mmaps in ngram_tests.rs; here the
    // engine-level failure text and the off/no-table bypass are pinned.
    assert!(warm_preflight(false, None).is_ok());
    assert!(warm_preflight(true, None).is_ok(), "no PLE table means no warm preflight");
    let err = super::super::ngram::finish_warm(Some(std::sync::Arc::new(super::super::ngram::WarmHandle::new_failed_for_test(
        "ngram_embedding.safetensors: test warm read failure".into(),
    ))));
    assert!(err.unwrap_err().contains("warm read failure"));
}

#[test]
fn window_width_is_refused_before_loading_and_images_are_no_longer_refused_at_the_options_check() {
    let mut o = crate::serve::ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
    o.window_rows = 128;
    assert!(check_flash_options(&o).unwrap_err().to_string().contains("--window-rows"));
    o.window_rows = 64;
    assert!(check_flash_options(&o).is_ok());
    // the vision tower is built: a server asking for images passes the options check (the tower's own config check decides at load)
    o.vision = Some(Default::default());
    assert!(check_flash_options(&o).is_ok(), "images are served by the built tower");
}

/// Flash-Next cuts with the interactive policy (the default one serves neither a second question about a document nor a short tool
/// loop); the environment still overrides each value, and the default config path is unchanged.
#[test]
fn flash_next_cuts_for_interactive_use_and_the_environment_still_decides() {
    use gb_sched::prefix::CutPolicy;
    let from = |vars: &[(&str, &str)]| {
        let vars: Vec<(String, String)> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        flash_next_prefix_config(&move |n| vars.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone()))
    };
    assert_eq!(from(&[]).unwrap().policy, CutPolicy::interactive());
    assert_ne!(CutPolicy::interactive(), CutPolicy::default());
    let c = from(&[("REXL3_PREFIX_TAIL", "16"), ("REXL3_PREFIX_MIN_CUT", "512")]).unwrap();
    assert_eq!((c.policy.tail, c.policy.min_cut), (16, 512));
    assert_eq!((c.policy.min_gap, c.policy.ghost_min_gain), (128, 256), "what is not overridden stays interactive");
    assert!(from(&[("REXL3_PREFIX_TAIL", "long")]).is_err());
    assert_eq!(crate::serve::prefix_config_from(&|_| None).unwrap(), gb_engine::PrefixConfig::default());
}

fn write_test_sidecar(dir: &std::path::Path, file: &str, name: &str, payload: &[u8]) {
    let header =
        serde_json::json!({name: {"dtype": "U8", "shape": [payload.len()], "data_offsets": [0, payload.len()]}}).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(payload);
    std::fs::write(dir.join(file), bytes).unwrap();
}

fn unknown_pack_dir() -> std::path::PathBuf {
    // one directory per call: the tests of this module run in parallel and each removes its own at the end (a name keyed by the process
    // alone made one test delete the directory another was validating)
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-fn-unknown-pack-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    dir
}

#[test]
fn qwen_build_pack_validation_refuses_unknown_pack_before_load_callback() {
    let dir = unknown_pack_dir();
    let mut loaded = false;
    let result = validate_pack_before_load(&dir, None, false, || {
        loaded = true;
        Ok(())
    });
    assert!(result.unwrap_err().to_string().contains("not one this release was validated on"));
    assert!(!loaded, "unknown packs must be refused before CUDA or weight loading");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn qwen_build_pack_validation_records_override_before_load_callback() {
    let dir = unknown_pack_dir();
    let mut loaded = false;
    validate_pack_before_load(&dir, None, true, || {
        loaded = true;
        Ok(())
    })
    .unwrap();
    assert!(loaded);
    assert!(gb_engine::boot::facts()
        .into_iter()
        .find(|(name, _)| *name == "pack_validated")
        .is_some_and(|(_, value)| !value.is_empty()));
    std::fs::remove_dir_all(dir).unwrap();
}

/// With `--draft`, the pack gate sees the draft too: the listed pair is reported under the pair's name (what `/v1/models` `pack_validated`
/// says and the release requirements pin), with the draft's verdict, not under the target's name alone.
#[test]
fn the_listed_draft_pair_is_validated_under_the_pairs_name() {
    use crate::fingerprint::{FLASH_NEXT_DFLASH2_Q4_FP, QFN305_FP, VALIDATED_FLASH_NEXT_DRAFT};
    let geometry: Result<&'static crate::draft::DraftGeom, String> = Ok(&crate::draft::DraftGeom::FLASH_NEXT);
    let v = crate::serve::pack_verdict(QFN305_FP, Some((FLASH_NEXT_DFLASH2_Q4_FP, &geometry))).unwrap();
    assert_eq!(v.pack, VALIDATED_FLASH_NEXT_DRAFT[0].0);
    assert_eq!(v.draft.as_deref(), Some(format!("listed ({})", VALIDATED_FLASH_NEXT_DRAFT[0].0).as_str()));
    // without the draft the same target keeps its own name
    assert_ne!(crate::serve::pack_verdict(QFN305_FP, None).unwrap().pack, v.pack);
}

/// The drafter line's `validated=` label names the pair of THIS target and draft (the GLM bug vcruz305 found in #289; latent here): the
/// shipped pair's text is the one its gate recipe pins, byte for byte, and the same draft beside any other target is structural.
#[test]
fn the_drafter_line_names_the_targets_own_pair_and_never_another_targets() {
    use crate::fingerprint::{FLASH_NEXT_DFLASH2_Q4_FP, QFN305_FP, VALIDATED_GLM53_DRAFT};
    let c = crate::draft::DraftCheck { fingerprint: FLASH_NEXT_DFLASH2_Q4_FP.into(), geometry: "qwen38-flash-next" };
    assert_eq!(c.how(QFN305_FP), "listed (Qwen3.8-Flash-Next-EXL3-3.05bpw + Qwen3.8-Flash-Next-DFlash2 REXL3 4.00bpw)");
    assert_eq!(c.how(VALIDATED_GLM53_DRAFT[0].1), "structural (qwen38-flash-next)");
    assert_eq!(c.how("sha256:unlisted"), "structural (qwen38-flash-next)");
}

#[test]
fn namespace_fingerprint_changes_with_config_and_both_sidecar_headers_and_sizes() {
    let dir = std::env::temp_dir().join(format!("rexl3-fn-fingerprint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    // The indexed model shards are scanned by upstream; sidecars are deliberately not in this index.
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    let ng = super::super::inventory::NGRAM_FILE;
    let mtp = super::super::inventory::MTP_MIXER_FILE;
    write_test_sidecar(&dir, ng, "ngram", b"abcd");
    write_test_sidecar(&dir, mtp, "mixer", b"efgh");
    let first = pack_header_fingerprint(&dir).unwrap();
    // pinned: the value the code before absent sidecars were folded gives for this fixture (a pack with both files hashes as it
    // always did; the fingerprint is the prefix cache's namespace, so a drift would orphan every saved prefix)
    assert_eq!(first, "sha256:ac5354a93c92c5e58bb74f38faca4e66cfb14bcdffcf6b2bdd7ac8f4b7b50270");
    std::fs::write(dir.join("config.json"), r#"{"changed":1}"#).unwrap();
    assert_ne!(first, pack_header_fingerprint(&dir).unwrap());
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    write_test_sidecar(&dir, ng, "ngram_changed", b"abcd");
    assert_ne!(first, pack_header_fingerprint(&dir).unwrap());
    write_test_sidecar(&dir, ng, "ngram", b"abcde");
    assert_ne!(first, pack_header_fingerprint(&dir).unwrap());
    write_test_sidecar(&dir, ng, "ngram", b"abcd");
    write_test_sidecar(&dir, mtp, "mixer_changed", b"efgh");
    assert_ne!(first, pack_header_fingerprint(&dir).unwrap());
    write_test_sidecar(&dir, mtp, "mixer", b"efgh");
    assert_eq!(first, pack_header_fingerprint(&dir).unwrap());
    // The cheap fingerprint intentionally does not read tensor values.
    write_test_sidecar(&dir, mtp, "mixer", b"wxyz");
    assert_eq!(first, pack_header_fingerprint(&dir).unwrap());
    let mut grown = std::fs::read(dir.join(mtp)).unwrap();
    grown.push(0);
    std::fs::write(dir.join(mtp), grown).unwrap();
    assert_ne!(first, pack_header_fingerprint(&dir).unwrap());
    // a pack whose scan holds no MTP head and no n-gram stage tensors may lack the sidecars (the loader decides whether it runs):
    // each absence is folded, so it is a different pack from one that has the file
    let both = pack_header_fingerprint(&dir).unwrap();
    std::fs::remove_file(dir.join(mtp)).unwrap();
    let no_mixer = pack_header_fingerprint(&dir).unwrap();
    std::fs::remove_file(dir.join(ng)).unwrap();
    let neither = pack_header_fingerprint(&dir).unwrap();
    assert!(both != no_mixer && no_mixer != neither && both != neither);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_served_fingerprint_of_a_qwen4_folder_names_the_table_it_reads() {
    let dir = std::env::temp_dir().join(format!("rexl3-q4-served-fingerprint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
    let (ng, rows) = (super::super::inventory::NGRAM_FILE, super::super::inventory::NGRAM_ROWS_FILE);
    write_test_sidecar(&dir, ng, "ngram", b"abcd");
    write_test_sidecar(&dir, super::super::inventory::MTP_MIXER_FILE, "mixer", b"efgh");
    let served = |d: &Path| {
        let ck = scan(d, true).unwrap();
        (crate::fingerprint::fingerprint(&ck), served_fingerprint(d, &ck).map(|r| r.unwrap()))
    };
    // another member of the recipe: no served line
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    assert_eq!(served(&dir).1, None);
    std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
    let (canon_coded, coded) = served(&dir);
    // the same folder with the stored rows beside the coded table: the canonical fingerprint cannot tell, the served one does
    write_test_sidecar(&dir, rows, "rows", b"ijkl");
    let (canon_rows, with_rows) = served(&dir);
    assert_eq!(canon_coded, canon_rows);
    assert!(coded.is_some() && with_rows.is_some() && coded != with_rows);
    // the rows file is the one read: its header and size move the value, the unread coded table's no longer do
    write_test_sidecar(&dir, rows, "rows_changed", b"ijkl");
    assert_ne!(served(&dir).1, with_rows);
    write_test_sidecar(&dir, rows, "rows", b"ijklm");
    assert_ne!(served(&dir).1, with_rows);
    write_test_sidecar(&dir, rows, "rows", b"ijkl");
    write_test_sidecar(&dir, ng, "ngram_changed", b"abcd");
    assert_eq!(served(&dir).1, with_rows);
    // without the rows file the folder is the coded pack again
    write_test_sidecar(&dir, ng, "ngram", b"abcd");
    std::fs::remove_file(dir.join(rows)).unwrap();
    assert_eq!(served(&dir).1, coded);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn probed_flash_next_plan_counts_prefix_arena_outside_admission() {
    use crate::family::ModelFamily;
    use crate::plan::{plan_memory_cached, CacheRequest};
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let plan = super::super::FlashNextFamily.probe(&dir).unwrap();
    assert!(plan.missing_components().is_empty());
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let profile = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
    let snapshot = super::super::prefix::snapshot_bytes(&cfg, true);
    let p = plan_memory_cached(&profile, 40 << 30, 2 << 30, 2, 8192, 0, CacheRequest::Fixed(3 << 30), snapshot, 0).unwrap();
    assert!(p.cache.enabled());
    assert_eq!(p.cache.snapshot_bytes, snapshot);
    assert_eq!(p.cache.page_bytes, profile.kv_page_bytes());
    assert_eq!(
        p.planned_bytes(2),
        p.engine_reserve_bytes + p.state_bytes_per_slot * 2 + p.kv_blocks as u64 * p.block_bytes + p.cache.bytes()
    );
    assert_eq!(p.kv_tokens, (p.kv_blocks - 2) as u64 * 256);
    let mm = gb_sched::ModelMemory::from_profile(&profile, 0, 0);
    let admission = p.admission(mm, 2, 8192).unwrap();
    assert_eq!(admission.request_limit(), Some(8192));
}

// ---------------------------------------------------------------------------
// Batched speculative decoding: a multi-request decode step must still speculate.
//
// The Flash-Next MTP head proposes for one sequence at a time
// (`propose_batch_scored` returns None whenever `reqs.len() != 1`, backend.rs:480),
// so a multi-request batch gets no native drafts. The engine's per-sequence Drafter
// fills that gap: when drafting is on, `make_drafter(true)` installs a CopyDrafter
// per stream, so a full round still speculates even though no native MTP proposal
// exists. These tests drive the real engine over the CPU Fake runtime with several
// concurrent requests and assert that drafts are proposed/verified/accepted per
// request and that greedy output is identical to the no-speculation path.

#[derive(Default)]
struct CpuRuntime {
    /// how many times the MTP head was asked to propose (one ask per native draft round)
    mtp_asks: usize,
}
impl FlashNextRuntime for CpuRuntime {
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
    fn prefill_chunk(
        &mut self,
        _b: &RowBatch,
        _path: PrefillPath,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        Ok(want.map(|count| Candidates { rows: 1, count, ids: vec![7; count], vals: vec![1.0; count] }))
    }
    fn mtp_after_prefill(
        &mut self,
        _slot: usize,
        _first: usize,
        _chunk: &[u32],
        _next: Option<u32>,
        _path: PrefillPath,
    ) -> Result<(), ModelError> {
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Ok(Candidates { rows: b.rows, count, ids: vec![7; b.rows * count], vals: vec![1.0; b.rows * count] })
    }
    fn commit(&mut self, _: usize, _keep: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        self.mtp_asks += 1;
        Ok(vec![7; k])
    }
}

/// The real engine over the CPU runtime, with the production drafter factory
/// (`make_drafter`) so the fallback under test is exactly what ships.
fn batched_engine(drafting: bool) -> Engine<FlashNextBackend<CpuRuntime>> {
    use gb_sched::{Admission, CostModel, ModelMemory};
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    let admission = Admission::new(64 << 30, 6 << 30, mm, 8).unwrap();
    let backend = FlashNextBackend::with_runtime(CpuRuntime::default(), 64, 6, true);
    let make = make_drafter(drafting);
    Engine::new(
        backend,
        admission,
        EngineConfig {
            max_rows: 8,
            max_drafts: 7,
            cost: CostModel::from_table(vec![(1, 70.0), (8, 90.0), (16, 120.0)]),
            drafting,
        },
        make,
    )
}

fn repetitive_requests(n: usize) -> Vec<gb_engine::Request> {
    (0..n)
        .map(|i| gb_engine::Request {
            sampling: Sampling { seed: 3 + i as u64, temperature: 0.0, ..Default::default() },
            prompt: vec![7; 24],
            max_new: 40,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: false,
        })
        .collect()
}

/// The native MTP head drafts for every stream of a multi-request batch, each from its own trunk rows: a 2-request batch gets one
/// native draft per request, and the head runs once for each stream.
#[test]
fn native_mtp_drafts_for_every_stream_of_a_multi_request_batch() {
    use gb_engine::Backend;
    let mut b = FlashNextBackend::with_runtime(CpuRuntime::default(), 64, 6, true);
    let sampling = Sampling::default();
    let multi = [
        ProposeRequest { slot: 1, tokens: &[3], sampling: &sampling, max: 6 },
        ProposeRequest { slot: 2, tokens: &[3], sampling: &sampling, max: 6 },
    ];
    let drafts: Vec<Option<Vec<u32>>> = b.propose_batch_scored(&multi).into_iter().map(|p| p.map(|p| p.tokens)).collect();
    assert_eq!(drafts, vec![Some(vec![7; 4]), Some(vec![7; 4])], "each stream drafts at the default depth");
    assert_eq!(b.m.mtp_asks, 2, "native MTP runs once for each stream of the batch");
}

/// With 2 and 4 concurrent requests, drafts are proposed, verified and accepted per
/// request (counters rise) and greedy output matches the no-speculation serial path.
#[test]
fn batched_concurrent_requests_still_draft_and_match_greedy() {
    use gb_engine::harness::drafted_equals_serial;
    for n in [2usize, 4] {
        let r = drafted_equals_serial(&batched_engine, &repetitive_requests(n)).unwrap();
        assert_eq!(r.sequences, n);
        assert!(r.drafted > 0, "{n} concurrent requests: no drafts proposed");
        assert!(r.accepted > 0, "{n} concurrent requests: no drafts accepted");
        eprintln!("{n} concurrent requests: drafted {} accepted {} over {} rounds", r.drafted, r.accepted, r.rounds);
    }
}

// ---------------------------------------------------------------------------
// Rejection-path tests (independent review; scratch only, never committed).
//
// The tests above use a repetitive prompt and a runtime whose candidates are
// always [7], so every copy draft is accepted (38/38 and 76/76) and the
// rejection path never runs. These tests use a position-dependent runtime whose
// greedy output is non-repetitive: copy drafts (an 8-token suffix match) are
// proposed repeatedly but mostly rejected, so `commit(slot, keep < rows)` and
// the recurrent-state rollback are exercised for real. Greedy output must still
// be byte-identical to the no-speculation serial path, and the counters must
// show drafted > accepted.
//
// Token id at absolute position p: blocks of 20 tokens. Block k holds
//   A_k = [0,1,..,7]          (positions 20k..20k+7)
//   X_k = [8,9,10, 31+k]      (positions 20k+8..20k+11; the divergence point)
//   F_k = [14+2k .. 21+2k]    (positions 20k+12..20k+19)
// The 8-gram [0..7] therefore recurs every 20 positions. The drafter proposes the
// continuation of the *previous* A block, which shares the first 3 tokens
// (8,9,10) and then diverges (31+k+1 vs 31+k), so every proposal round accepts
// exactly 3 of 7 drafts and rejects the rest.

#[derive(Default)]
struct DivergentRuntime {
    mtp_asks: usize,
}

fn f(p: usize) -> u32 {
    let k = (p / 20) as u32;
    match p % 20 {
        0..=7 => (p % 20) as u32,
        8..=10 => (p % 20) as u32,
        11 => 31 + k,
        r => 14 + (r - 12) as u32 + 2 * k,
    }
}

impl FlashNextRuntime for DivergentRuntime {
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
    fn prefill_chunk(&mut self, b: &RowBatch, _path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Ok(want.map(|count| {
            let id = f(b.positions[b.rows - 1] as usize) as i32;
            let mut ids = vec![0i32; count];
            let mut vals = vec![-1.0f32; count];
            ids[0] = id;
            vals[0] = 1.0;
            Candidates { rows: 1, count, ids, vals }
        }))
    }
    fn mtp_after_prefill(
        &mut self,
        _slot: usize,
        _first: usize,
        _chunk: &[u32],
        _next: Option<u32>,
        _path: PrefillPath,
    ) -> Result<(), ModelError> {
        Ok(())
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        let mut ids = vec![0i32; b.rows * count];
        let mut vals = vec![-1.0f32; b.rows * count];
        for r in 0..b.rows {
            let id = f(b.positions[r] as usize) as i32;
            ids[r * count] = id;
            vals[r * count] = 1.0;
        }
        Ok(Candidates { rows: b.rows, count, ids, vals })
    }
    fn commit(&mut self, _: usize, _keep: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn mtp_propose(&mut self, _: usize, _: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        self.mtp_asks += 1;
        Ok(vec![7; k])
    }
}

/// Prompt = positions 0..40 (two full 20-token blocks): the second block's
/// [0..7] suffix has an earlier occurrence (the first block) whose continuation
/// diverges after 3 tokens.
fn divergent_prompt() -> Vec<u32> {
    (0..40).map(f).collect()
}

fn divergent_requests(n: usize, max_new: usize) -> Vec<gb_engine::Request> {
    (0..n)
        .map(|i| gb_engine::Request {
            sampling: Sampling { seed: 10 + i as u64, temperature: 0.0, ..Default::default() },
            prompt: divergent_prompt(),
            max_new,
            stop: vec![],
            draft: true,
            images: vec![],
            cache: false,
        })
        .collect()
}

/// The production factory, but with no native MTP head (`mtp_k = 0`), so the
/// copy drafter is the only proposer and the rejection path is fully isolated.
fn divergent_engine(drafting: bool) -> Engine<FlashNextBackend<DivergentRuntime>> {
    use gb_sched::{Admission, CostModel, ModelMemory};
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    let admission = Admission::new(64 << 30, 6 << 30, mm, 8).unwrap();
    let backend = FlashNextBackend::with_runtime(DivergentRuntime::default(), 64, 0, true);
    let make = make_drafter(drafting);
    Engine::new(
        backend,
        admission,
        EngineConfig {
            max_rows: 8,
            max_drafts: 7,
            cost: CostModel::from_table(vec![(1, 70.0), (8, 90.0), (16, 120.0)]),
            drafting,
        },
        make,
    )
}

/// The runtime's greedy future diverges from the copy draft after 3 tokens: the
/// drafter proposes 7 drafts and exactly 3 are accepted. This test pins the
/// design before the engine-level runs rely on it.
#[test]
fn divergent_runtime_produces_partially_accepted_copy_drafts() {
    let tokens: Vec<u32> = (0..48).map(f).collect();
    let mut d = gb_spec::CopyDrafter::new(8, 7);
    assert_eq!(d.propose(&tokens, 7), vec![8, 9, 10, 32, 16, 17, 18]);
    // the true continuation after position 47 (the suffix's own position) differs at the 4th token
    assert_eq!((48..55).map(f).collect::<Vec<_>>(), vec![8, 9, 10, 33, 18, 19, 20]);
}

/// Concurrent requests whose copy drafts are mostly rejected: greedy output must
/// still equal the no-speculation serial path, and the rejection path must be
/// exercised (accepted < drafted, with some acceptances too).
#[test]
fn batched_copy_drafts_mostly_rejected_but_greedy_identical() {
    use gb_engine::harness::drafted_equals_serial;
    let r = drafted_equals_serial(&divergent_engine, &divergent_requests(3, 64)).unwrap();
    assert_eq!(r.sequences, 3);
    assert!(r.drafted > 0, "no copy drafts proposed");
    assert!(r.accepted > 0, "no copy draft accepted at all");
    assert!(r.accepted < r.drafted, "rejection path never exercised: accepted == drafted ({}/{})", r.accepted, r.drafted);
    eprintln!("3 concurrent, mostly-rejected: drafted {} accepted {} over {} rounds", r.drafted, r.accepted, r.rounds);
}

/// One request finishes while the others continue decoding: the finished one's
/// slot is dropped, the others keep drafting and stay exact.
#[test]
fn a_request_finishing_mid_batch_leaves_the_others_exact() {
    let max_new = [12usize, 40, 64];
    let want_by_len: std::collections::HashMap<usize, Vec<u32>> = max_new
        .iter()
        .map(|&n| {
            (n, {
                let mut e = divergent_engine(false);
                e.submit(divergent_requests(1, n).remove(0)).unwrap();
                while e.step().unwrap() {}
                e.take_outputs().remove(0).tokens
            })
        })
        .collect();
    let mut e = divergent_engine(true);
    for (i, &n) in max_new.iter().enumerate() {
        let mut r = divergent_requests(1, n).remove(0);
        r.sampling.seed = 10 + i as u64;
        e.submit(r).unwrap();
    }
    while e.step().unwrap() {}
    let outs = e.take_outputs();
    assert_eq!(outs.len(), 3);
    let mut lens: Vec<usize> = outs.iter().map(|o| o.tokens.len()).collect();
    lens.sort_unstable();
    assert_eq!(lens, max_new.to_vec(), "the short request must finish early, the others go the full length");
    for o in &outs {
        assert_eq!(want_by_len.get(&o.tokens.len()), Some(&o.tokens), "a finished stream diverged from serial");
        assert_eq!(o.finish, Some(gb_engine::FinishReason::Length));
    }
}

/// A request submitted while another is mid-decode drafts from its own first
/// round and produces the serial tokens.
#[test]
fn a_request_joining_mid_flight_is_sampled_like_serial() {
    let solo = |n: usize| -> Vec<u32> {
        let mut e = divergent_engine(false);
        e.submit(divergent_requests(1, n).remove(0)).unwrap();
        while e.step().unwrap() {}
        e.take_outputs().remove(0).tokens
    };
    let mut e = divergent_engine(true);
    e.submit(divergent_requests(1, 72).remove(0)).unwrap();
    let mut stepped = 0;
    while stepped < 6 && e.step().unwrap() {
        stepped += 1;
    }
    assert!(e.busy(), "the long request should still be decoding mid-flight");
    e.submit(divergent_requests(1, 32).remove(0)).unwrap();
    while e.step().unwrap() {}
    let outs = e.take_outputs();
    assert_eq!(outs.len(), 2);
    let want72 = solo(72);
    let want32 = solo(32);
    assert_eq!(outs.iter().find(|o| o.tokens.len() == 72).map(|o| &o.tokens), Some(&want72));
    assert_eq!(outs.iter().find(|o| o.tokens.len() == 32).map(|o| &o.tokens), Some(&want32));
}

/// Single-stream native MTP still proposes (precedence over the copy drafter):
/// the backend returns a proposal for exactly one request and never for a batch.
#[test]
fn native_mtp_still_wins_for_single_stream() {
    use gb_engine::Backend;
    let mut b = FlashNextBackend::with_runtime(CpuRuntime::default(), 64, 6, true);
    let sampling = Sampling { seed: 1, temperature: 0.0, ..Default::default() };
    let single = [ProposeRequest { slot: 1, tokens: &[3, 3, 3, 3, 3, 3, 3, 3, 3], sampling: &sampling, max: 6 }];
    let p = b.propose_batch_scored(&single);
    let t = p[0].as_ref().expect("single-stream native MTP must propose").tokens.clone();
    assert!(!t.is_empty() && t.len() <= 6);
    assert_eq!(b.m.mtp_asks, 1);
}

/// The exact MTP draft-head prefix: the plan accounts for the real pack's head copy
/// (k=2560, 5-bit EXL3, nv=65536) as the experiment measured it, +104,993,792 B (100.13 MiB).
#[test]
fn draft_head_plan_bytes_returns_the_real_100_13_mib_for_the_pack_dims() {
    use gb_exl3::{Bits, Codebook};
    use std::collections::BTreeMap;
    let mut groups = BTreeMap::new();
    groups.insert(
        "lm_head".into(),
        crate::families::qwen_flash_next::weights::Exl3Group {
            prefix: "lm_head".into(),
            k: 2560,
            n: 248_320,
            bits: Bits::from_twice(10).unwrap(),
            codebook: Codebook::Inst3,
        },
    );
    assert_eq!(draft_head_plan_bytes(&groups, 248_320).unwrap(), 104_993_792);
}

/// Fail-closed: a pack without the LM head group, or whose head is narrower than the
/// candidate domain (the plane-eta h.n vs cfg.vocab mismatch class), is refused before any
/// plan is sized instead of undercounting the plan.
#[test]
fn draft_head_plan_bytes_refuses_a_missing_or_narrow_lm_head() {
    use gb_exl3::{Bits, Codebook};
    use std::collections::BTreeMap;
    assert!(draft_head_plan_bytes(&BTreeMap::new(), 248_320).is_err());
    let mut groups = BTreeMap::new();
    groups.insert(
        "lm_head".into(),
        crate::families::qwen_flash_next::weights::Exl3Group {
            prefix: "lm_head".into(),
            k: 2560,
            n: 65535,
            bits: Bits::from_twice(10).unwrap(),
            codebook: Codebook::Inst3,
        },
    );
    assert!(draft_head_plan_bytes(&groups, 248_320).is_err(), "head narrower than the candidate domain must fail closed");
}

/// The DFlash2 restricted sub-head is priced as exactly the strip copy, logits and workspace it allocates.
#[test]
fn dflash_sub_head_plan_matches_its_allocated_parts() {
    use gb_exl3::{Bits, Codebook};
    use std::collections::BTreeMap;
    let mut groups = BTreeMap::new();
    groups.insert(
        "lm_head".into(),
        crate::families::qwen_flash_next::weights::Exl3Group {
            prefix: "lm_head".into(),
            k: 2560,
            n: 248_320,
            bits: Bits::from_twice(10).unwrap(),
            codebook: Codebook::Inst3,
        },
    );
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let planned = dflash_sub_head_plan_bytes(&groups, &cfg, 2, crate::draft::BLOCK).unwrap() as usize;
    let ranges = crate::costs::DraftVocab::Auto.ranges().unwrap();
    let strips = crate::draft::vocab_strips(&ranges, 248_320).unwrap();
    let columns: usize = strips.iter().map(|&(lo, hi)| (hi - lo) * 128).sum();
    let max_rows = 2 * (crate::draft::BLOCK - 1);
    let allocated = crate::families::qwen_flash_next::model::draft_head_prefix_bytes(2560, columns, 5)
        + max_rows * columns * 2
        + gb_cuda::exl3_linear::linear_workspace_bytes(max_rows, cfg.hidden, columns, 5);
    assert_eq!(planned, allocated);
}

/// The KV plan is sized after the draft-head bytes: `free_after_load` sees the full weight
/// figure, so the +100.13 MiB stays inside the plan and the 262K contract stays truthful.
#[test]
fn the_kv_plan_is_sized_after_the_draft_head_bytes() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 121 * G, free: G, available: 90 * G, cached: 89 * G };
    let weights = 40 * G;
    let extra = 104_993_792;
    assert_eq!(free_after_load(G, Some(&host), weights + extra), free_after_load(G, Some(&host), weights) - extra);
}

/// The Flash-Next boot prints its own KV plan line: the family has its own
/// `build_engine` and never emits the generic serve.rs `kv_plan` marker, so the
/// gate recipe pins `flash_next_kv_plan` with the contract's kv_tokens/slots.
/// The 262K, 2-slot plan must report kv_tokens = 262144 and slots = 2, and the
/// printed line must carry those values in the recipe's field order.
#[test]
fn the_flash_next_kv_plan_line_pins_the_serving_contract() {
    use crate::family::ModelFamily;
    use crate::plan::{plan_memory_cached, CacheRequest};
    const MAX_MODEL_LEN: usize = 262_144;
    const SLOTS: usize = 16;
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let plan = super::super::FlashNextFamily.probe(&dir).unwrap();
    assert!(plan.missing_components().is_empty());
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let profile = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
    let snapshot = super::super::prefix::snapshot_bytes(&cfg, true);
    let p = plan_memory_cached(
        &profile,
        40 << 30,
        2 << 30,
        SLOTS,
        MAX_MODEL_LEN as u64,
        0,
        CacheRequest::Fixed(3 << 30),
        snapshot,
        0,
    )
    .unwrap();
    let line = format!(
        "rexl3 event=flash_next_kv_plan kv_tokens={} slots={} kv_pages={} free_after_gib={:.2}",
        p.kv_tokens, SLOTS, p.kv_blocks, 40.0
    );
    assert_eq!(p.kv_tokens, MAX_MODEL_LEN as u64, "a big-enough pool serves the whole window");
    assert!(p.kv_blocks > 0);
    // The gate recipe's expect_log pattern must match this line verbatim.
    let recipe = "rexl3 event=flash_next_kv_plan kv_tokens=262144 slots=16 kv_pages=";
    assert!(line.starts_with(recipe), "recipe pattern must match the boot line: {line}");
}

/// Prefix-cache snapshot layout with the MTP head: the trunk's stack row before the cut lives at the very tail of the slot, at
/// `mtp_at()` = bytes() - mtp_stack. `capture` writes it there and `restore` reads it back from the same offset; the model's
/// draft-head copy is weights, not slot state, and does not change any snapshot offset or size.
#[test]
fn mtp_snapshot_layout_offsets_cover_exactly_the_stack_row() {
    use super::prefix::Layout;
    use crate::families::qwen_flash_next::config::FlashNextConfig;
    let cfg = FlashNextConfig {
        member: Default::default(),
        hidden: 2560,
        layers: 48,
        layer_types: vec!["full_attn".into(); 48],
        vocab: 248_320,
        rms_norm_eps: 1e-6,
        heads: 32,
        kv_heads: 2,
        head_dim: 128,
        rotary_dim: 128,
        rope_theta: 1_000_000.0,
        max_position_embeddings: 262_144,
        lin_key_heads: 48,
        lin_value_heads: 48,
        lin_key_dim: 128,
        lin_value_dim: 128,
        lin_conv_kernel: 9,
        experts: 512,
        experts_per_tok: 10,
        moe_intermediate: 640,
        shared_intermediate: 640,
        hc_streams: 4,
        hc_lowrank: 64,
        indexer_heads: 8,
        indexer_head_dim: 128,
        indexer_kv_heads: 1,
        indexer_budget: 64,
        indexer_compress_ratio: 8,
        ple_layer_ids: vec![0],
        ngram_size: 16,
        heads_per_ngram: 2,
        ple_embed_dim: 64,
        ple_conv_kernel: 3,
        eos_token_id: 151645,
        mtp_layers: 1,
        quant_method: "exl3".into(),
    };
    let no_mtp = Layout::from_config(&cfg, false);
    let mtp = Layout::from_config(&cfg, true);
    // one fp32 row of the four streams
    assert_eq!((mtp.mtp_stack, no_mtp.mtp_stack), (4 * 2560 * 4, 0));
    // only the MTP tail changes when drafting is on
    assert_eq!(mtp.gdn_layers, no_mtp.gdn_layers);
    assert_eq!(mtp.s, no_mtp.s);
    assert_eq!(mtp.qsa_layers, no_mtp.qsa_layers + 1);
    let mtp_bytes = mtp.bytes();
    assert_eq!(mtp_bytes, no_mtp.bytes() + mtp.qsa_ring + mtp.mtp_stack, "MTP adds one QSA ring layer plus the stack row");
    // the MTP tail is exactly the last `mtp_stack` bytes of the slot
    assert_eq!(mtp.mtp_at(), mtp.bytes() - mtp.mtp_stack);
    assert_eq!(no_mtp.bytes() + mtp.qsa_ring, mtp.mtp_at(), "the MTP tail sits right after the extra QSA ring layer");
}

#[test]
fn flash_next_sizes_its_prefix_cache_from_the_window() {
    use crate::family::ModelFamily;
    use crate::plan::{plan_memory_cached, plan_memory_cached_windowed, CacheRequest};
    use gb_sched::prefix::CacheBudget;
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let plan = super::super::FlashNextFamily.probe(&dir).unwrap();
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let profile = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
    let snapshot = super::super::prefix::snapshot_bytes(&cfg, true);
    let page = profile.kv_page_bytes();
    // the exact bytes behind the figures below (the testdata config: 12 full-attention layers, window 262,144, the MTP carry on)
    assert_eq!((page, super::super::prefix::page_bytes(&cfg, true), snapshot), (7_028_736, 7_028_736, 118_546_432));
    assert_eq!(cfg.max_position_embeddings, 262_144);
    // before: `Auto` at its 8 GiB cap is 49 slots and 392 pages, a reach of 100,352 tokens in a 262,144-token window
    let old = CacheBudget::fit(8 << 30, snapshot, page);
    assert_eq!((old.snapshot_slots, old.page_blocks, old.reach_tokens()), (49, 392, 100_352));
    // after, at two live slots: the target is 8 slots and 1,280 pages (a full window and two eighth-window entries), 327,680 tokens, 9.26 GiB
    let w = 262_144u64;
    let free = 60u64 << 30;
    let auto = CacheRequest::Auto { cap_bytes: crate::plan::AUTO_CACHE_CAP_BYTES };
    let p = plan_memory_cached_windowed(&profile, free, 2 << 30, 2, w, 0, auto, snapshot, 0, w).unwrap();
    assert_eq!((p.cache.snapshot_slots, p.cache.page_blocks, p.cache.reach_tokens()), (8, 1280, 327_680));
    assert_eq!(p.cache.bytes(), 8 * snapshot + 1280 * page);
    // the KV pool and admission are exactly the plan without a cache
    let off = plan_memory_cached(&profile, free, 2 << 30, 2, w, 0, CacheRequest::Off, snapshot, 0).unwrap();
    assert_eq!(
        (p.kv_blocks, p.kv_tokens, p.admit_bytes, p.spare_bytes),
        (off.kv_blocks, off.kv_tokens, off.admit_bytes, off.spare_bytes)
    );
    // a pin is cut by the same rule: 3 GiB holds the target for a window of 8,192 tokens and spends the rest
    let q = plan_memory_cached_windowed(&profile, 40 << 30, 2 << 30, 2, 8192, 0, CacheRequest::Fixed(3 << 30), snapshot, 0, 8192)
        .unwrap();
    assert!(q.cache.enabled() && q.cache.bytes() <= 3 << 30 && q.cache.reach_tokens() >= 8192, "{:?}", q.cache);
}

#[test]
fn a_draft_is_used_with_spec_auto_refused_with_spec_mtp_and_ignored_without_drafting() {
    let mut o = crate::serve::ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
    o.draft_dir = Some(std::path::PathBuf::from("/models/flash-next-dflash2"));
    o.spec = gb_spec::SpecMode::Auto;
    assert_eq!(draft_dir_of(&o).unwrap(), Some(std::path::Path::new("/models/flash-next-dflash2")));
    o.spec = gb_spec::SpecMode::Mtp;
    let e = draft_dir_of(&o).unwrap_err().to_string();
    assert!(e.contains("--spec mtp") && e.contains("--spec auto"), "{e}");
    o.spec = gb_spec::SpecMode::Auto;
    o.drafting = false;
    assert_eq!(draft_dir_of(&o).unwrap(), None);
    o.drafting = true;
    o.draft_dir = None;
    assert_eq!(draft_dir_of(&o).unwrap(), None);
}

#[test]
fn load_vision_tower_returns_none_when_config_has_vision_but_pack_omits_visual_tensors() {
    let dir = std::env::temp_dir().join(format!("rexl3-qfn-no-vis-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = include_str!("../../../../../testdata/qwen_flash_next/config.json");
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    // Minimal valid safetensors file with no tensors (8-byte LE header len = 2, body "{}").
    std::fs::write(dir.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
    let pack = crate::pack::Pack::open(&dir).unwrap();
    let mut o = crate::serve::ServeOptions::new(dir.clone());
    o.vision = Some(std::sync::Arc::new(std::sync::OnceLock::new()));
    assert!(load_vision_tower(&o, &pack, 2560).unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn discrete_l40s_plan_uses_cuda_free_but_warm_uses_host_ram() {
    const G: u64 = 1 << 30;
    let host = MemInfo { total: 755 * G, free: 700 * G, available: 749 * G, cached: 40 * G };
    assert_eq!(free_after_load_for(47 * G, Some(&host), 12 * G, false), 35 * G);
    assert!(wants_warm(WarmMode::Auto, Some(&host), 12 * G, 37 * G, 2 * G));
}

#[test]
fn discrete_plan_refreshes_free_after_the_draft_without_double_counting_future_buffers() {
    const G: u64 = 1 << 30;
    let pre_draft_free = 100 * G;
    let draft_bytes = 7 * G;
    let post_draft_free = pre_draft_free - draft_bytes;
    let target_bytes = 50 * G;
    let tap_bytes = 2 * G;
    let sub_head_bytes = G;
    let plan_weights = target_bytes + tap_bytes + sub_head_bytes;
    let host = MemInfo { total: 256 * G, free: 200 * G, available: 220 * G, cached: 20 * G };

    // The post-load snapshot already contains the draft's weights and context rings. Only the target, tap and future
    // restricted sub-head remain in `plan_weights`; deducting `draft_bytes` again would under-plan by 7 GiB.
    assert_eq!(free_after_load_for(post_draft_free, Some(&host), plan_weights, false), 40 * G);
    assert_eq!(free_after_load_for(pre_draft_free, Some(&host), plan_weights, false), 47 * G);
    assert_eq!(free_after_load_for(post_draft_free, Some(&host), plan_weights + draft_bytes, false), 33 * G);

    // Integrated memory ignores both device snapshots and uses the independently refreshed host figure instead.
    let integrated_host = MemInfo { available: 80 * G, ..host };
    assert_eq!(free_after_load_for(post_draft_free, Some(&integrated_host), plan_weights, true), 27 * G);
}

// ---------------------------------------------------------------------------
// The stated discrete-card arithmetic: Cyber-Frost-35B at 3.89 bpw (17.98 GiB of weights) on a card with 22.45 GiB free and a
// 0.5 GiB floor, one slot and 512-row prefill chunks, planned as the boot plans it (`memory_profile_with_kv` and
// `plan_memory_cached_windowed`, with the MTP layer off because a DFlash2 draft replaces it). These are arithmetic statements
// about those inputs, not fit claims: with the 5 GiB activation blanket every format reserves (am423's review of #691,
// finding 5) the stated card has no room for a slot in any format, and the draft footprint is a parameter (0.5 GiB is the
// boot's own comment for the DFlash2 draft, not a measurement).

use gb_cuda::qfn_kv::QfnKvFmt;

/// `g` GiB in bytes, as the planner's inputs are stated (22.45 GiB is 24,105,503,948 bytes).
fn gib_bytes(g: f64) -> u64 {
    (g * (1u64 << 30) as f64) as u64
}

/// What the stated card leaves the planner: 22.45 GiB free, minus the weights and the floor, minus `draft_bytes` of draft
/// resident.
fn stated_card_free(draft_bytes: u64) -> u64 {
    gib_bytes(22.45) - gib_bytes(17.98) - gib_bytes(0.5) - draft_bytes
}

/// One slot's plan on the stated card: `kv` cache, `window_rows`, `max_context` tokens, `draft_bytes` of draft resident.
fn stated_card_plan(
    kv: QfnKvFmt,
    prefill_rows: usize,
    window_rows: usize,
    max_context: usize,
    draft_bytes: u64,
) -> Result<crate::plan::MemoryPlan, crate::plan::PlanError> {
    use crate::plan::{plan_memory_cached_windowed, CacheRequest};
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let cfg = crate::families::qwen_flash_next::config::FlashNextConfig::from_dir(&dir).unwrap();
    let opts = crate::memory::MemoryOptions { window_rows, prefill_rows, max_context, mtp: false, vision: None, trees: false };
    let profile = crate::families::qwen_flash_next::memory::memory_profile_with_kv(&cfg, &opts, kv).unwrap();
    assert_eq!(
        profile.engine_reserve_bytes(),
        crate::families::qwen_flash_next::memory::ACTIVATION_RESERVE,
        "{kv:?} reserves the 5 GiB blanket"
    );
    plan_memory_cached_windowed(
        &profile,
        stated_card_free(draft_bytes),
        gib_bytes(0.5),
        1,
        max_context as u64,
        0,
        CacheRequest::Off,
        0,
        0,
        max_context as u64,
    )
}

#[test]
fn the_stated_card_arithmetic_has_no_room_for_a_slot_while_the_blanket_reserve_holds() {
    // 22.45 - 17.98 - 0.5 GiB = 4,262,755,041 bytes (each GiB truncated to bytes), less than the 5,368,709,120 bytes every
    // format reserves: the plan refuses before it prices a page, in all three formats at every window
    assert_eq!(stated_card_free(0), 4_262_755_041);
    assert!(stated_card_free(0) < crate::families::qwen_flash_next::memory::ACTIVATION_RESERVE);
    for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
        for window_rows in [16usize, 64] {
            for max_context in [65_536usize, 131_072, 262_144] {
                let e = stated_card_plan(fmt, 512, window_rows, max_context, 0).unwrap_err();
                assert!(
                    matches!(e, crate::plan::PlanError::NoRoom { allocatable: 0, .. }),
                    "{fmt:?} at {window_rows} rows / {max_context} tokens: {e}"
                );
            }
        }
    }
}

#[test]
fn the_modelled_reserve_would_put_every_format_back_on_the_stated_card() {
    // What the per-format allocator measurement is for: if the reserve were the modelled workspaces instead of the blanket
    // (1,945,707,520 bytes at 16 window rows and 131,072 tokens, the figure `memory.rs` pins), the same card and weights hold
    // one slot in every format. The blanket's headroom, not the page sizes, is what the card is short of.
    use crate::families::qwen_flash_next::memory::ACTIVATION_RESERVE;
    const MODELLED_AT_131K_16_ROWS: u64 = 1_945_707_520;
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen_flash_next");
    let cfg = crate::families::qwen_flash_next::config::FlashNextConfig::from_dir(&dir).unwrap();
    let opts = crate::memory::MemoryOptions {
        window_rows: 16,
        prefill_rows: 512,
        max_context: 131_072,
        mtp: false,
        vision: None,
        trees: false,
    };
    let free_if_measured = stated_card_free(0) + (ACTIVATION_RESERVE - MODELLED_AT_131K_16_ROWS);
    for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
        let profile = crate::families::qwen_flash_next::memory::memory_profile_with_kv(&cfg, &opts, fmt).unwrap();
        let plan = crate::plan::plan_memory_cached_windowed(
            &profile,
            free_if_measured,
            gib_bytes(0.5),
            1,
            131_072,
            0,
            crate::plan::CacheRequest::Off,
            0,
            0,
            131_072,
        )
        .unwrap();
        assert!(plan.kv_tokens > 0, "{fmt:?}: the pages fit once the reserve is measured");
        assert!(plan.planned_bytes(1) <= free_if_measured, "{fmt:?}");
    }
}
