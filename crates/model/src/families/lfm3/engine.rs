//! Build a ready-to-serve [`gb_engine::Engine`] around [`super::backend::Lfm3Backend`].

use super::alloc::{Scratch, State};
use super::backend::{namespace_of, pool_snapshot_bytes, prefix_snapshot_bytes, Lfm3Backend, PREFIX_CAP_TOKENS};
use super::config::Lfm3Config;
use super::device::DeviceWeights;
use super::dflash2::{self, ABSORB_ROWS, DRAFTS};
use super::inventory;
use super::memory::{
    kv_page_bytes, memory_profile_with_draft, state_bytes_per_seq, tree_window_bytes, vision_feature_bytes, vision_scratch_bytes,
};
use super::model::{Lfm3Model, PIECE_ROWS};
use super::pool::{PagePool, GUARD_PAGES};
use super::vision::{Lfm3ImageEncoder, Lfm3VisionTower, PREPROCESS_FACTOR};
use super::weights::Lfm3Weights;
use crate::draft::DraftReq;
use crate::error::ModelError;
use crate::hostmem;
use crate::memory::MemoryOptions;
use crate::plan::{
    choose_slots, largest_viable_slots, pool_snapshot_purchase, MemoryPlan, PlanError, SlotChoice, MIN_TOKENS_PER_SLOT,
    POOL_UNPROVEN_SPARE_BYTES,
};
use crate::serve::{FeatureBudget, PrefixCacheOption, ServeOptions, VisionService};
use gb_engine::StepBudget;
use gb_engine::{BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts, TreeConfig};
use gb_sched::prefix::{CacheBudget, WindowRule, MIN_CACHE_SNAPSHOT_SLOTS};
use gb_sched::{Admission, CostModel, DraftCost, ModelMemory, Pools, RoundCost, StepCost};
use gb_spec::CopyDrafter;

/// LFM3 verify-step milliseconds by rows at one stream and short context: the family's own
/// table (measured on the target box: `verify1` ~9 ms and `verify8` ~10 ms once chain verify
/// runs from a CUDA graph; wider rows grow with attention and head work).
pub const STEP_TABLE: &[(usize, f64)] = &[(1, 9.0), (2, 9.1), (4, 9.4), (8, 10.0), (16, 12.0), (32, 16.5), (64, 29.0)];

/// LFM3 tree-verify milliseconds by rows at one stream: the exact tree kernels (`conv7_tree`,
/// path-table `gqa_attn`, mode-2 KV write) over [`STEP_TABLE`] plus the small graphed commit
/// premium. The tree body is a CUDA graph and the commit is two batched launches
/// (`conv7_commit_path_all` + `kv_commit_path_all`), so a tree window costs only a fraction of
/// a millisecond more than the same-width chain window — not the multi-millisecond penalty that
/// starved trees below chain acceptance. The family owns this shape; the scheduler's optimal
/// tree size follows it.
///
/// `forward_tree` pads its rows to the next bucket (`NT = 1` serves 1..=16 rows, `NT = 2` serves
/// 17..=24, `NT = 3` serves 25..=32), so this is a STEP function of rows, not a line from 16 to 32:
/// the table carries a point on every bucket edge (`(17, t24), (24, t24), (25, t32), (32, t32)`) and
/// stays flat inside each bucket, so `plan_trees` sees the full `16 -> 17` and `24 -> 25` cliffs
/// instead of linearly interpolating the rows in between. `t24` is the `NT = 2` bucket (~30% of the
/// way from the 16-row to the 32-row window, as measured: 9.15 / 9.40 / 10.00 ms). The 33..=48 rows
/// are the NT = 4 bucket (`t48 = t32 + (t32 - t24) * 2.0`: the `NT = 4` window's measured shape over
/// the NT = 2 -> NT = 3 step, `linear_kernel<16,2,4,4,2>` is a dear bucket, so the planner never
/// jumps into 48 rows for free), so `plan_trees` sees the full `32 -> 33` cliff too: the 32-row
/// bucket is flat and high-confidence copy chains can fill it without paying a partial bucket.
pub const TREE_STEP_TABLE: &[(usize, f64)] = &[
    (1, 9.05),
    (2, 9.18),
    (4, 9.52),
    (8, 10.18),
    (16, 12.25),
    (17, 13.62),
    (24, 13.62),
    (25, 16.9),
    (32, 16.9),
    (33, 23.46),
    (48, 23.46),
    (64, 29.6),
];

/// Extra verify milliseconds per context token of the stream (the 6 full-attention layers +
/// 5 sliding rings read once per round).
pub const VERIFY_MS_PER_KV_TOKEN: f64 = 5.0e-5;
/// Extra ms per draft row and context token.
pub const ROW_MS_PER_KV_TOKEN: f64 = 3.0e-6;
/// Extra verify ms per additional stream in one window.
pub const STREAM_MS: f64 = 0.35;
/// Extra tree-verify ms per additional stream in one window.
pub const TREE_STREAM_MS: f64 = 0.45;
/// Draft layers ms (one draft round's five layers at short context, block 16) and per-pick ms,
/// before calibration (measured `draft15_ms` ~4.7 ms, mostly the fixed 16-row block).
pub const DRAFT_BASE_MS: f64 = 3.8;
pub const DRAFT_MS_PER_PICK: f64 = 0.06;
/// Draft layers growth per additional drafting stream: each stream runs another 16-row block
/// through the draft's five layers (fraction of the base layers cost).
pub const DRAFT_LAYER_PER_STREAM: f64 = 0.55;
/// The DFlash2 draft reads its 32,768-token context window: no short-sliding depth term.
pub const DFLASH2_DRAFT_MS_PER_KV_TOKEN: f64 = 0.0;

/// Stream counts the family's step grids cover.
const GRID_STREAMS: usize = 8;

/// Draft layers table for `base_ms` at one stream, growing with the streams sharing a round.
fn draft_layer_table(base_ms: f64) -> Vec<(usize, f64)> {
    [1usize, 2, 4, 8, 16]
        .into_iter()
        .map(|n| (n, base_ms * (1.0 + DRAFT_LAYER_PER_STREAM * n.saturating_sub(1) as f64)))
        .collect()
}

/// A verify grid: one rows-to-ms curve per stream count `1..=GRID_STREAMS`, `stream_ms`
/// added per additional stream.
fn step_grid(rows: &[(usize, f64)], stream_ms: f64) -> Vec<(usize, usize, f64)> {
    (1..=GRID_STREAMS).flat_map(|s| rows.iter().map(move |&(r, ms)| (s, r, ms + stream_ms * (s - 1) as f64))).collect()
}

/// The DFlash2 draft's cost at its real block 16: layers by drafting streams, head by picks.
/// `group` is the sequences one round carries at block 16 (`MAX_DRAFT_SEQS.min(128 / 16)`).
fn draft_cost(base_ms: f64, per_pick_ms: f64) -> DraftCost {
    let head: Vec<(usize, f64)> = (1..=DRAFTS).map(|r| (r, per_pick_ms * r as f64)).collect();
    DraftCost::new(draft_layer_table(base_ms), head, 0.0)
        .with_group(crate::draft::MAX_DRAFT_SEQS.min(128 / dflash2::GEOM.block_size))
}

/// What one boot measured of its own round ([`calibrate_round`]). The three tree fields are the
/// graphed tree-verify windows at 16, 24 and 32 nodes (`forward_tree` pads rows up to its next
/// 16-row bucket, so 24 is the `NT = 2` bucket that rows 17..=24 actually pay); `None` when the
/// boot ran without a tree window (`Trees` disabled) or the probe failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundCalibration {
    pub draft1_ms: f64,
    pub draft15_ms: f64,
    pub verify1_ms: f64,
    pub verify8_ms: f64,
    pub verify16_ms: f64,
    pub verify32_ms: f64,
    pub tree_verify16_ms: Option<f64>,
    pub tree_verify24_ms: Option<f64>,
    pub tree_verify32_ms: Option<f64>,
    pub tree_verify48_ms: Option<f64>,
    pub tree_verify64_ms: Option<f64>,
    pub boot_ms: f64,
}

/// The cost of one speculative round before calibration: LFM3's own verify and tree-verify
/// tables (rows x streams), its depth term, and the draft by picks at block 16.
pub fn round_cost(with_draft: bool) -> RoundCost {
    let draft = with_draft.then(|| draft_cost(DRAFT_BASE_MS, DRAFT_MS_PER_PICK));
    RoundCost {
        verify: StepCost::from_grid(step_grid(STEP_TABLE, STREAM_MS)),
        tree_verify: Some(StepCost::from_grid(step_grid(TREE_STEP_TABLE, TREE_STREAM_MS))),
        draft,
        kv_ms_per_token: VERIFY_MS_PER_KV_TOKEN,
        // LFM3's GQA serves each row through the coalesced multi-warp `gqa_attn_k` (50x the old
        // per-row-warp pass), so a further 8-row block pays only a slim second read of the stream's
        // committed KV on top of the flat term.
        kv_pass_ms_per_token: ROW_MS_PER_KV_TOKEN * gb_sched::ATTN_ROW_BLOCK as f64,
        fixed_ms: 0.0,
    }
}

/// [`round_cost`] with the short-context terms taken from a boot's own measurement: the
/// single-stream verify curve is rebuilt from the measured 1/8/16/32-row steps (row 64 keeps
/// the family's 32->64 shape ratio), the tree curve from the measured 16-, 24- and 32-node tree
/// windows when the boot probed them (else that chain curve plus the family's small tree
/// premium) with a point on every `NT` bucket edge, and the draft base and per-pick cost come
/// from the 1- and 15-pick drafts.
pub fn round_cost_from(cal: Option<RoundCalibration>) -> RoundCost {
    let base = round_cost(true);
    let Some(c) = cal else { return base };
    // measured single-stream chain verify curve; noise flattened so rows never get cheaper
    let v16 = c.verify16_ms.max(c.verify8_ms);
    let v32 = c.verify32_ms.max(v16);
    let shape_64 = base.verify.ms(64, 1) / base.verify.ms(32, 1);
    let chain_rows: Vec<(usize, f64)> = vec![
        (1, c.verify1_ms.max(0.01)),
        (8, c.verify8_ms.max(0.01)),
        (16, v16.max(0.01)),
        (32, v32.max(0.01)),
        (64, (v32 * shape_64).max(0.01)),
    ];
    let chain_ms = |r: usize| -> f64 { chain_rows.iter().find(|&&(rr, _)| rr == r).map_or(0.01, |&(_, ms)| ms) };
    // the family's small tree premium (graphed tree kernels + the two-launch batched commit)
    // over its own chain curve, row by row: the fallback where no tree window was measured
    let tree_premium =
        |r: usize| -> f64 { base.tree_verify.as_ref().map_or(0.0, |t| (t.ms(r, 1) - base.verify.ms(r, 1)).max(0.0)) };
    let fallback = |r: usize| -> f64 { (chain_ms(r) + tree_premium(r)).max(0.01) };
    // the measured tree windows drive the mid curve; a tree never prices below the chain at the
    // same rows, and rows stay monotonic
    let t16 = c.tree_verify16_ms.map_or_else(|| fallback(16), |ms| ms.max(chain_ms(16)).max(0.01));
    let t32_measured = c.tree_verify32_ms.map_or_else(|| fallback(32), |ms| ms.max(chain_ms(32)).max(t16).max(0.01));
    // `forward_tree` pads its rows up to the next 16-row bucket (`NT = 1` serves 1..=16 rows,
    // `NT = 2` serves 17..=24, `NT = 3` serves 25..=32), so the cost of a tree step is a step
    // function of its rows, not a line from 16 to 32: row 17 already pays the whole `NT = 2`
    // bucket (measured ~10.3 ms vs ~9.05 ms at row 16). `t24` is that bucket, measured when the
    // boot probed the 24-row warmup and interpolated between 16 and 32 otherwise; it never
    // prices below the 16-row window, and the 32-row window never below it.
    let t24 =
        c.tree_verify24_ms.map_or_else(|| t16 + (t32_measured - t16) * (24.0 - 16.0) / (32.0 - 16.0), |ms| ms.max(t16).max(0.01));
    let t32 = t32_measured.max(t24);
    let t8 = fallback(8).min(t16).max(0.01);
    let t1 = fallback(1).min(t8).max(0.01);
    // Use measured 48- and 64-row tree windows when calibrated at boot (fused 64-row path),
    // falling back to the conservative shape estimate when unmeasured.
    let p48 = c.tree_verify48_ms.map_or_else(|| (t32 + (t32 - t24) * 2.0).max(0.01), |ms| ms.max(t32).max(0.01));
    let p64 = c.tree_verify64_ms.map_or_else(|| (t32 * shape_64).max(p48).max(0.01), |ms| ms.max(p48).max(0.01));
    // every bucket edge is a point: flat inside a bucket (9..=16, 17..=24, 25..=32, 33..=48, 49..=64)
    let tree_rows: Vec<(usize, f64)> = vec![
        (1, t1),
        (8, t8),
        (9, t16),
        (16, t16),
        (17, t24),
        (24, t24),
        (25, t32),
        (32, t32),
        (33, p48),
        (48, p48),
        (49, p64),
        (64, p64),
    ];
    let verify = StepCost::from_grid(step_grid(&chain_rows, STREAM_MS));
    let tree_verify = Some(StepCost::from_grid(step_grid(&tree_rows, TREE_STREAM_MS)));
    let k = DRAFTS as f64;
    let per = ((c.draft15_ms - c.draft1_ms) / (k - 1.0)).max(0.01);
    let base_ms = (c.draft1_ms - per).max(0.05);
    RoundCost {
        verify,
        tree_verify,
        draft: Some(draft_cost(base_ms, per)),
        kv_ms_per_token: VERIFY_MS_PER_KV_TOKEN,
        kv_pass_ms_per_token: base.kv_pass_ms_per_token,
        fixed_ms: 0.0,
    }
}

/// `REXL3_LFM3_COST_CALIBRATE`: unset or `1` calibrates the round at boot, `0` keeps the constants.
pub fn cost_calibrate_from(v: Option<&str>) -> Result<bool, String> {
    match v.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(o) => Err(format!("REXL3_LFM3_COST_CALIBRATE={o:?}: expected 0 or 1")),
    }
}

/// The candidates a no-override chat request asks for: `generation_config.json`'s `top_k`
/// (served like the server's `top_k`, default 20), plus `gb_sampling::MARGIN`, capped by the
/// vocabulary. Boot-time graph prewarm uses this count so the warmed keys match the keys
/// serving requests look up (a per-request `top_k` is a different key either way).
pub(crate) fn default_candidates(dir: &std::path::Path, vocab: usize) -> usize {
    const TOP_K_CAP: usize = 56;
    let top_k = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("top_k").and_then(|x| x.as_i64()))
        .map(|k| if k <= 0 { TOP_K_CAP } else { (k as usize).min(TOP_K_CAP) })
        .unwrap_or(20);
    top_k.saturating_add(gb_sampling::MARGIN).min(vocab.max(1))
}

/// Measure this boot's own round on slot 0 before the engine takes the backend: draft of 1 and
/// 15 picks, the 1-, 8-, 16- and 32-row chain verify windows, and (when the boot has a tree
/// window) the 16-, 24- and 32-node tree verify windows through the graphed `forward_tree` path —
/// each run three times at an empty context (the fastest kept); slot 0 is cleared after every
/// run, and the probe tree round is dropped before returning. `None` without a drafter or on
/// failure.
pub fn calibrate_round(model: &mut Lfm3Model, candidates: usize) -> Option<RoundCalibration> {
    if !model.has_dflash() || model.state.slots == 0 {
        return None;
    }
    let greedy = gb_sampling::Sampling { temperature: 0.0, ..gb_sampling::Sampling::default() };
    let cand = candidates.clamp(1, 64);
    let t0 = std::time::Instant::now();
    let vocab = model.vocab_size().max(2000) as u32;
    let toks: Vec<u32> = (0..64u32).map(|i| 1000 + (i * 7919) % (vocab - 1000)).collect();
    let mut best_d1 = f64::INFINITY;
    let mut best_d15 = f64::INFINITY;
    let mut best_v1 = f64::INFINITY;
    let mut best_v8 = f64::INFINITY;
    let mut best_v16 = f64::INFINITY;
    let mut best_v32 = f64::INFINITY;
    let mut best_t16 = f64::INFINITY;
    let mut best_t24 = f64::INFINITY;
    let mut best_t32 = f64::INFINITY;
    let mut best_t48 = f64::INFINITY;
    let mut best_t64 = f64::INFINITY;
    // draft timings: absorb an 8-token context once, then time 1- and 15-pick rounds
    if model.clear_slot(0).is_err() {
        return None;
    }
    if model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_err() {
        let _ = model.clear_slot(0);
        return None;
    }
    model.state.seq_lens[0] = 8;
    for _ in 0..3 {
        model.quiesce().ok()?;
        let t = std::time::Instant::now();
        if model.propose_dflash(0, toks[7], 1, &greedy).is_err() {
            break;
        }
        model.quiesce().ok()?;
        best_d1 = best_d1.min(t.elapsed().as_secs_f64() * 1e3);
    }
    for _ in 0..3 {
        model.quiesce().ok()?;
        let t = std::time::Instant::now();
        if model.propose_dflash(0, toks[7], DRAFTS, &greedy).is_err() {
            break;
        }
        model.quiesce().ok()?;
        best_d15 = best_d15.min(t.elapsed().as_secs_f64() * 1e3);
    }
    // verify timings: chain verify (undo on, all rows emitted) for 1/8/16/32 rows so the
    // scheduler prices its trees from this boot's own row curve
    for (rows, slot_best) in [(1usize, &mut best_v1), (8usize, &mut best_v8), (16usize, &mut best_v16), (32usize, &mut best_v32)]
    {
        for _ in 0..3 {
            if model.clear_slot(0).is_err() {
                return None;
            }
            model.quiesce().ok()?;
            let t = std::time::Instant::now();
            if model.forward_serial(0, 0, &toks[..rows], &[], cand, rows > 1, rows > 1).is_err() {
                break;
            }
            model.quiesce().ok()?;
            *slot_best = slot_best.min(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    // Pre-warm every chain-verify row count a DFlash2 round can verify (`1 + drafted`, drafted
    // up to `DRAFTS`) with the same candidate count serving asks for: the decode-graph key
    // carries the exact row count and candidate count, so an unwarmed one captures at serving.
    for rows in 2..=DRAFTS + 1 {
        if model.clear_slot(0).is_err() {
            return None;
        }
        model.quiesce().ok()?;
        let _ = model.forward_serial(0, 0, &toks[..rows], &[], cand, rows > 1, true);
        model.quiesce().ok()?;
    }
    // tree verify timings: the exact tree kernels on a chain-shaped probe tree (root + rows - 1
    // children, `parents[i] = i - 1`) at the same empty context, through the tree graph cache so
    // the measured figure is the graphed window the scheduler will actually pay. Needs a tree
    // window of at least 32 rows and 32 logits rows; skipped (None) otherwise.
    if model.trees_enabled() && model.tree_cap() >= 32 && model.logit_cap() >= 32 {
        for (rows, slot_best) in [(16usize, &mut best_t16), (32usize, &mut best_t32)] {
            let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
            for _ in 0..3 {
                if model.clear_slot(0).is_err() {
                    break;
                }
                // same 8-token committed context the draft timings run over, so the tree window
                // sits on a populated slot rather than an empty one
                if model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_err() {
                    break;
                }
                model.state.seq_lens[0] = 8;
                model.quiesce().ok()?;
                let t = std::time::Instant::now();
                if model.forward_tree(0, 8, &toks[..rows], &parents, cand, 0).is_err() {
                    break;
                }
                model.quiesce().ok()?;
                *slot_best = slot_best.min(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        // Pre-warm the 8- and 24-row buckets between the 16- and 32-row probes (one pass captures
        // each) so every tree bucket the scheduler can hit at boot is instantiated before serving,
        // keeping serving-time `captures = 0, eager = 0`. The 24-row bucket is also timed (the
        // capture pass warms the graph, then three replays, fastest kept): `forward_tree` pads
        // rows 17..=24 up to its `NT = 2` bucket, so this is the measurement the `16 -> 17` step
        // cliff needs.
        for rows in [8usize, 24] {
            if model.clear_slot(0).is_ok() && model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_ok() {
                model.state.seq_lens[0] = 8;
                let _ = model.quiesce();
                let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
                let _ = model.forward_tree(0, 8, &toks[..rows], &parents, cand, 0);
                let _ = model.quiesce();
                if rows == 24 {
                    for _ in 0..3 {
                        if model.clear_slot(0).is_err() {
                            break;
                        }
                        if model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_err() {
                            break;
                        }
                        model.state.seq_lens[0] = 8;
                        model.quiesce().ok()?;
                        let t = std::time::Instant::now();
                        if model.forward_tree(0, 8, &toks[..rows], &parents, cand, 0).is_err() {
                            break;
                        }
                        model.quiesce().ok()?;
                        best_t24 = best_t24.min(t.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
        }
        // Pre-warm and time the 48- and 64-row buckets (fused 64-row path) when the tree window holds them.
        for (rows, slot_best) in [(48usize, &mut best_t48), (64usize, &mut best_t64)] {
            if model.tree_cap() < rows || model.logit_cap() < rows {
                continue;
            }
            let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
            if model.clear_slot(0).is_ok() && model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_ok() {
                model.state.seq_lens[0] = 8;
                let _ = model.quiesce();
                let _ = model.forward_tree(0, 8, &toks[..rows], &parents, cand, 0);
                let _ = model.quiesce();
                for _ in 0..3 {
                    if model.clear_slot(0).is_err() {
                        break;
                    }
                    if model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_err() {
                        break;
                    }
                    model.state.seq_lens[0] = 8;
                    model.quiesce().ok()?;
                    let t = std::time::Instant::now();
                    if model.forward_tree(0, 8, &toks[..rows], &parents, cand, 0).is_err() {
                        break;
                    }
                    model.quiesce().ok()?;
                    *slot_best = slot_best.min(t.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        // Pre-warm the DFlash2 draft's own graphs with the serving buffers: every draft width
        // the scheduler asks for (`want` 1..=DRAFTS) and every accepted path length the draft
        // absorbs as a graph (`keep` 1..=block, 16). They sit in the draft's own caches, separate
        // from the model's graph counters, and would otherwise capture on first sight at serving.
        if model.has_dflash()
            && model.trees_enabled()
            && model.clear_slot(0).is_ok()
            && model.forward_serial(0, 0, &toks[..8], &[], cand, false, false).is_ok()
        {
            model.state.seq_lens[0] = 8;
            let _ = model.quiesce();
            for want in 1..=DRAFTS {
                let req = DraftReq { anchor: toks[7], slot: 0, p: 8, sampling: &greedy, want, coverage: 1.0 };
                let _ = model.propose_dflash_reqs(&[req]);
                let _ = model.quiesce();
            }
            let block = model.dflash.as_ref().map_or(16, |d| d.block());
            for n in 1..=block.min(16) {
                let _ = model.prewarm_draft_absorb(n);
                let _ = model.quiesce();
            }
        }
    }
    let _ = model.clear_slot(0);
    let _ = model.quiesce();
    if !(best_d1.is_finite()
        && best_d15.is_finite()
        && best_v1.is_finite()
        && best_v8.is_finite()
        && best_v16.is_finite()
        && best_v32.is_finite())
    {
        return None;
    }
    Some(RoundCalibration {
        draft1_ms: best_d1,
        draft15_ms: best_d15,
        verify1_ms: best_v1,
        verify8_ms: best_v8,
        verify16_ms: best_v16,
        verify32_ms: best_v32,
        tree_verify16_ms: best_t16.is_finite().then_some(best_t16),
        tree_verify24_ms: best_t24.is_finite().then_some(best_t24),
        tree_verify32_ms: best_t32.is_finite().then_some(best_t32),
        tree_verify48_ms: best_t48.is_finite().then_some(best_t48),
        tree_verify64_ms: best_t64.is_finite().then_some(best_t64),
        boot_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// The encoder's feature budget: `feature_bytes(one image) x images x slots`.
pub(crate) fn vision_feature_budget_bytes(cfg: &Lfm3Config, o: &ServeOptions, slots: usize) -> u64 {
    vision_feature_bytes(cfg, o.max_image_tokens.max(256))
        .saturating_mul(o.max_images_per_request.max(1) as u64)
        .saturating_mul(slots.max(1) as u64)
}

/// What the operator asked of the prefix cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixAsk {
    Window,
    Mib(u64),
}

pub(crate) fn prefix_request(o: &ServeOptions) -> Option<PrefixAsk> {
    match o.prefix_cache {
        PrefixCacheOption::Off | PrefixCacheOption::Mib(0) => None,
        PrefixCacheOption::On | PrefixCacheOption::Auto => Some(PrefixAsk::Window),
        PrefixCacheOption::Mib(m) => Some(PrefixAsk::Mib(m)),
    }
}

/// Snapshot slots that fit `mib` MiB when each slot is `snap_bytes`.
pub fn prefix_slots(mib: u64, snap_bytes: u64) -> usize {
    if snap_bytes == 0 {
        return 0;
    }
    ((mib << 20) / snap_bytes) as usize
}

/// The prefix cache's shape: `(snapshot slots, cap tokens, arena bytes)`, or `None` when no
/// cache is asked for or none fits.
pub fn prefix_shape(
    ask: Option<PrefixAsk>,
    cfg: &Lfm3Config,
    with_draft: bool,
    ring_bytes: u64,
    max_ctx: usize,
    free: Option<u64>,
) -> Result<Option<(usize, usize, usize)>, ModelError> {
    let Some(ask) = ask else { return Ok(None) };
    let window_cap = (max_ctx.min(cfg.max_position_embeddings).min(PREFIX_CAP_TOKENS) / 256) * 256;
    if window_cap == 0 {
        return Ok(None);
    }
    let _ = with_draft;
    match ask {
        PrefixAsk::Mib(mib) => {
            let snap = prefix_snapshot_bytes(cfg, window_cap, ring_bytes);
            let slots = prefix_slots(mib, snap);
            if slots < 2 {
                return Err(ModelError::Config(format!(
                    "the prefix cache: {mib} MiB holds {slots} snapshot(s) of {snap} bytes ({window_cap} tokens); two are the least a cache is"
                )));
            }
            let bytes = slots as u64 * snap;
            if let Some(r) = free {
                if bytes > r {
                    return Err(ModelError::Config(format!(
                        "the prefix cache: {slots} snapshots of {snap} bytes do not fit the {r} bytes left (use --prefix-cache auto)"
                    )));
                }
            }
            Ok(Some((slots, window_cap, bytes as usize)))
        }
        PrefixAsk::Window => {
            let mut cap = window_cap;
            loop {
                let snap = prefix_snapshot_bytes(cfg, cap, ring_bytes);
                let bytes = 2 * snap;
                if free.is_none_or(|r| bytes <= r) {
                    return Ok(Some((2, cap, bytes as usize)));
                }
                cap = (cap / 2 / 256) * 256;
                if cap < 2048 {
                    return Ok(None);
                }
            }
        }
    }
}

pub fn prefix_plan_line(entries: usize, cap_tokens: usize, bytes: usize) -> String {
    format!("rexl3 event=lfm3_prefix_plan entries={entries} cap_tokens={cap_tokens} bytes={bytes}")
}

pub fn prefix_plan_off_line(reason: &str) -> String {
    format!("rexl3 event=lfm3_prefix_plan entries=0 reason=\"{reason}\"")
}

/// The line of a pool-page cache (`--prefix-cache pool`): the entries the plan granted of those the rule wants for the pool, and the
/// pages they share with the live slots.
pub fn pool_plan_line(plan: &MemoryPlan, slots: usize, max_ctx: usize) -> String {
    let (granted, bytes) = (plan.cache.snapshot_slots, plan.cache.bytes() as usize);
    let wanted = pool_wanted(slots, max_ctx, plan.kv_blocks, plan.block_bytes, plan.cache.snapshot_bytes);
    let cap = State::pages_for(max_ctx) * crate::kvtables::BLOCK_TOKENS;
    format!("{} mode=pool pool_pages={} wanted={wanted}", prefix_plan_line(granted, cap, bytes), plan.kv_blocks)
}

/// The snapshots the rule wants for a pool of `pages` pages (`WindowRule::pool_wanted_slots`).
fn pool_wanted(slots: usize, max_ctx: usize, pages: usize, page_bytes: u64, snapshot_bytes: u64) -> u64 {
    let rule = WindowRule { window_tokens: max_ctx as u64, live_slots: slots };
    rule.pool_wanted_slots((pages * crate::kvtables::BLOCK_TOKENS) as u64, pages as u64 * page_bytes, snapshot_bytes)
}

/// What a pool-page cache adds to the boot's budget: bytes taken once (the least snapshots a cache is and the pool's guard page) and
/// bytes a slot (its page past the window, [`PagePool::pages`]).
pub fn pool_terms(cfg: &Lfm3Config, snapshot_bytes: u64) -> (u64, u64) {
    let page = kv_page_bytes(cfg);
    (MIN_CACHE_SNAPSHOT_SLOTS * snapshot_bytes + GUARD_PAGES as u64 * page, page)
}

/// The LFM3 boot's byte budget at a candidate slot count: what is fixed whatever `slots` is (the scratch, the tree
/// window, the vision rows and encoder scratch, the prefix arena and the activation reserve) and what one slot costs
/// (its full-attention KV pages, SWA rings, conv state and block tables, plus the image features a slot may hold).
/// With a pool-page prefix cache, [`pool_terms`] are in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootBudget {
    /// Bytes the boot may spend above the floor: the planning free memory after the resident weights and draft.
    pub room: u64,
    /// Bytes that do not scale with `slots`.
    pub fixed: u64,
    /// Bytes one sequence slot costs (`State::planned_bytes(cfg, 1, max_ctx)` plus its vision feature rows).
    pub per_slot: u64,
    pub max_ctx: usize,
    /// Bytes of one snapshot of a pool-page prefix cache; `None`: the cache, if any, has an arena of its own in `fixed`.
    pub pool_snapshot: Option<u64>,
}

impl BootBudget {
    /// Bytes the boot allocates for `slots` sequence slots: the fixed allocations plus every slot's state.
    pub fn total(&self, slots: usize) -> Option<u64> {
        self.fixed.checked_add(self.per_slot.checked_mul(slots as u64)?)
    }
}

/// The [`MemoryPlan`] an LFM3 boot at `slots` slots has: every slot owns its pages (`kv_blocks = slots x pages`),
/// `state_bytes_per_slot` is the target's per-slot state (the DFlash2 draft ring is resident with the draft), and the
/// free memory left after the fixed allocations and the slots' state is the spare. [`PlanError::NoRoom`] when the boot
/// does not fit `room`.
///
/// With a pool-page prefix cache the slots' windows are one pool ([`PagePool::pages`]) and `cache` is its snapshots: the least two, which
/// `fixed` has paid for, and as many more as the spare pays for past [`POOL_UNPROVEN_SPARE_BYTES`], up to what the rule wants
/// ([`pool_snapshot_purchase`]).
pub fn plan_slots(b: &BootBudget, cfg: &Lfm3Config, slots: usize) -> Result<MemoryPlan, PlanError> {
    if slots == 0 {
        return Err(PlanError::NoSlots);
    }
    let need = b.total(slots).ok_or(PlanError::Overflow("slot state"))?;
    if need > b.room {
        return Err(PlanError::NoRoom { allocatable: b.room, needed: need });
    }
    let pages = State::pages_for(b.max_ctx);
    let kv_tokens = (slots as u64).checked_mul(b.max_ctx as u64).ok_or(PlanError::Overflow("kv tokens"))?;
    let slot_state = state_bytes_per_seq(cfg).checked_mul(slots as u64).ok_or(PlanError::Overflow("slot state"))?;
    let admit_bytes = kv_tokens
        .checked_mul(super::memory::kv_bytes_per_token(cfg))
        .and_then(|kv| kv.checked_add(slot_state))
        .ok_or(PlanError::Overflow("admission capacity"))?;
    let windows = slots.checked_mul(pages).ok_or(PlanError::Overflow("kv blocks"))?;
    let (page_bytes, spare) = (kv_page_bytes(cfg), b.room - need);
    let (kv_blocks, cache, bought) = match b.pool_snapshot {
        None => (windows, CacheBudget::NONE, 0),
        Some(snapshot_bytes) => {
            let pool = PagePool::pages(slots, pages);
            let wanted = pool_wanted(slots, b.max_ctx, pool, page_bytes, snapshot_bytes);
            let more = pool_snapshot_purchase(spare, POOL_UNPROVEN_SPARE_BYTES, snapshot_bytes, wanted);
            let snapshot_slots = (MIN_CACHE_SNAPSHOT_SLOTS + more) as usize;
            (pool, CacheBudget { snapshot_slots, page_blocks: 0, snapshot_bytes, page_bytes }, more * snapshot_bytes)
        }
    };
    Ok(MemoryPlan {
        kv_blocks,
        block_bytes: page_bytes,
        state_bytes_per_slot: state_bytes_per_seq(cfg),
        kv_tokens,
        admit_bytes,
        engine_reserve_bytes: b.fixed,
        vision_reserve_bytes: 0,
        cache,
        spare_bytes: spare - bought,
        wq_budget_bytes: 0,
        draft_bytes: 0,
    })
}

/// The slot count an LFM3 boot runs ([`choose_slots`] over [`plan_slots`]): the most that fit `b` up to `requested`
/// when the count was not asked for (`auto`), else exactly `requested` or the plan's [`PlanError::NoRoom`].
pub fn choose_boot_slots(b: &BootBudget, cfg: &Lfm3Config, requested: usize, auto: bool) -> Result<SlotChoice, PlanError> {
    let cap = (requested as u64).saturating_mul(b.max_ctx as u64);
    choose_slots(requested, auto, cap, |slots| plan_slots(b, cfg, slots))
}

/// The context an LFM3 boot serves: `--max-model-len` clamped to the checkpoint's `max_position_embeddings` (LFM3-1.7B:
/// 262,144; LFM3-VL-2B: 128,000).
pub fn boot_max_context(cfg: &Lfm3Config, asked: usize) -> usize {
    asked.clamp(1, cfg.max_position_embeddings.max(1))
}

/// The tree configuration for an LFM3 tree round: the shared `REXL3_TREE_NODES` / `REXL3_TREE_BRANCH` /
/// `REXL3_TREE_COPY` knobs, with LFM3's own defaults on top: when `REXL3_TREE_NODES` is unset the tree caps at 31 nodes
/// (the Wave 20 optimum: 31 beat 63 by +28 tok/s on math and +17 tok/s on code_edit), the DFlash2 draft always computes
/// all [`DRAFTS`] levels of its fixed 16-row block, so the tree asks for the whole block
/// (`fixed_block_depth = Some(DRAFTS)`), and the copy branch is on at a 5-token minimum match unless `REXL3_TREE_COPY`
/// pins it (`0` turns it off). Five keeps verbatim code-block copies while dropping the false 3-token matches that stole
/// tree slots from math/python/json rounds.
fn tree_config() -> Result<TreeConfig, ModelError> {
    let mut tcfg = crate::costs::tree_config_from_env()?;
    if std::env::var("REXL3_TREE_NODES").is_err() {
        tcfg.max_nodes = LFM3_DEFAULT_TREE_NODES;
    }
    Ok(tree_config_from(
        tcfg,
        std::env::var("REXL3_TREE_COPY").ok().as_deref(),
        std::env::var("REXL3_COPY_BYPASS_MIN_MATCH").ok().as_deref(),
    ))
}

/// LFM3's default tree node cap when `REXL3_TREE_NODES` is unset (Wave 20: 31 beat 63 by +28 tok/s on math and
/// +17 tok/s on code_edit). An explicit `REXL3_TREE_NODES` still wins.
const LFM3_DEFAULT_TREE_NODES: usize = 31;

/// LFM3's default AnchorCopy draft-bypass threshold when `REXL3_COPY_BYPASS_MIN_MATCH` is unset and copy is active.
const LFM3_DEFAULT_COPY_BYPASS_MIN_MATCH: usize = 8;

/// [`tree_config`] without the env read: `copy_env` is the raw `REXL3_TREE_COPY` value and `bypass_env` is the raw
/// `REXL3_COPY_BYPASS_MIN_MATCH` value (`None` when unset).
fn tree_config_from(mut tcfg: TreeConfig, copy_env: Option<&str>, bypass_env: Option<&str>) -> TreeConfig {
    if copy_env.is_none_or(|v| v.trim().is_empty()) {
        tcfg.copy_min_match = 5;
    }
    // The anchor copy branch hangs straight off the root, so one copy branch can accept a whole copied line/block in one verify
    // round: scale max_copy with max_nodes (32 at t31, 63 at t63), capped by the widest verify window (`max_rows - 1` = 63).
    if tcfg.copy_min_match > 0 {
        tcfg.max_copy = tcfg.max_copy.max(tcfg.max_nodes.max(32)).min(63);
        if bypass_env.is_none_or(|v| v.trim().is_empty()) {
            tcfg.copy_bypass_min_match = LFM3_DEFAULT_COPY_BYPASS_MIN_MATCH;
        }
    } else {
        tcfg.copy_bypass_min_match = 0;
    }
    tcfg.fixed_block_depth = Some(DRAFTS);
    // LFM3's 15-level bidirectional diffusion DFlash2 lattice is sharper than Qwen3.8's 7-level causal lattice
    // (`Policy::default()` has `scale = 1.5, edge = 0.6`); Wave 25 live calibration on GB10 showed `scale = 1.0,
    // edge = 0.6` lifts aggregate decode +26..+47 tok/s (+73 tok/s on code_edit -> 1,021.6 tok/s) at 100% exactness
    // without hurting math acceptance (edge = 0.8 regressed math by -110 tok/s in Wave 26).
    tcfg.policy.scale = 1.0;
    tcfg.policy.edge = 0.6;
    // LFM3 `forward_tree` pads rows (`nodes + 1`) up to its graphed bucket sizes {8, 16, 24, 32, 48, 64}:
    // rows left unused inside a paid bucket are free GPU time, so the engine fills them with the next real
    // ranked candidates instead of dummy pad rows (0.000 ms extra verify cost).
    tcfg.bucket_sizes = &[8, 16, 24, 32, 48, 64];
    tcfg
}

/// Probe, bind, upload and assemble the live CUDA serving engine for an LFM3 pack.
pub fn build_engine(o: &ServeOptions) -> Result<Engine<Lfm3Backend>, ModelError> {
    let dir = &o.model_dir;
    let cfg = Lfm3Config::from_dir(dir).map_err(ModelError::Config)?;
    let main = inventory::read_main(dir).map_err(ModelError::Config)?;
    let weights = Lfm3Weights::new(&cfg, dir, main).map_err(ModelError::Config)?;

    // `--draft DIR`: the DFlash2 draft (`--spec copy` loads neither: `serve::draft_dir_for`)
    let draft_dir =
        crate::serve::draft_dir_for(o.spec, o.draft_dir.clone()).filter(|_| o.drafting && (o.spec.uses_mtp() || o.spec_tree));
    let draft_pack = draft_dir.as_deref().map(|d| dflash2::check(d, &cfg)).transpose()?;

    let requested_slots = o.slots.max(1);
    // The context this pack serves: `--max-model-len` clamped to the checkpoint's `max_position_embeddings` (LFM3-VL-2B
    // serves 128,000 tokens, not the text checkpoint's 262,144).
    let max_ctx = boot_max_context(&cfg, o.max_model_len);
    if max_ctx < o.max_model_len {
        eprintln!(
            "rexl3 level=warn event=max_context_clamped requested={} granted={max_ctx} max_position_embeddings={}",
            o.max_model_len, cfg.max_position_embeddings
        );
    }
    let prefill_chunk = o.prefill_chunk.clamp(1, 4096);
    // EngineConfig::max_rows bounds a tree window (one row per node); the logits buffer holds
    // at most 64 emitted rows, so cap the tree window at 64.
    let engine_max_rows = o.window_rows.clamp(1, 64);
    let scratch_rows = prefill_chunk.min(PIECE_ROWS).max(engine_max_rows).max(64);
    // Trees are verified only with a DFlash2 draft loaded beside the target (`serve::trees_wanted`): no draft, no trees.
    let want_trees = crate::serve::trees_wanted(o);

    let dev_weights = DeviceWeights::load(&weights, &cfg).map_err(ModelError::Config)?;
    let mut weight_bytes = dev_weights.total_bytes;

    // Vision (VL only): load the tower into the shared service slot before the memory plan. Its weights are resident;
    // its encoder scratch (one encode in flight) and the feature rows of the images in flight are reserved below.
    let tower = if cfg.is_vl() && o.vision.is_some() {
        let t = Lfm3VisionTower::load(&cfg, &weights)?;
        weight_bytes += t.weight_bytes();
        Some(t)
    } else {
        None
    };
    let vision_scratch = if tower.is_some() { vision_scratch_bytes(&cfg, o.max_image_tokens.max(256)) } else { 0 };
    let vision_feature_per_slot = if tower.is_some() {
        vision_feature_bytes(&cfg, o.max_image_tokens.max(256)).saturating_mul(o.max_images_per_request.max(1) as u64)
    } else {
        0
    };

    // DFlash2 draft: loaded beside the target weights, before the plan (which reads memory left). Its weights and its
    // per-slot context ring are resident, so the planning free memory below already excludes them.
    let loaded_draft = match (&draft_pack, &draft_dir) {
        (Some(pack), Some(ddir)) => {
            let d = dflash2::load(pack, &cfg, dev_weights.lm_head.bits, requested_slots, ABSORB_ROWS)?;
            eprintln!(
                "rexl3 event=dflash2_draft family=lfm3 dir={} form={} fingerprint={} declared_bytes={} mem_available_fell={} geometry={}",
                ddir.display(),
                d.form,
                d.fingerprint,
                d.declared_bytes,
                d.total_bytes,
                dflash2::GEOM.name
            );
            weight_bytes += d.total_bytes;
            Some(d)
        }
        _ => None,
    };
    let with_draft = loaded_draft.is_some();
    let draft_ring = loaded_draft.as_ref().map_or(0u64, |d| d.draft.slot_ring_bytes() as u64);

    // The family's memory model at the serving settings of `o`: the context clamped to the pack's, the prefill rows
    // the scratch is actually allocated at (`Scratch::alloc(scratch_rows)`), and trees when they will be built.
    let mem_opts = MemoryOptions {
        window_rows: engine_max_rows,
        prefill_rows: scratch_rows,
        max_context: max_ctx,
        trees: want_trees,
        ..crate::serve::memory_options(o, with_draft)
    };
    let profile = memory_profile_with_draft(&cfg, &mem_opts, with_draft).map_err(|e| ModelError::Config(e.to_string()))?;

    let scratch_bytes = Scratch::planned_bytes(&cfg, scratch_rows, want_trees);
    let tree_bytes = if want_trees { tree_window_bytes(&cfg, scratch_rows) } else { 0 };
    let reserve = profile.engine_reserve_bytes();

    // What is left to allocate. `cudaMemGetInfo` free on a discrete GPU, `MemAvailable` on a unified-memory box
    // (`hostmem::planning_free_on`): the weights and the draft are resident already, so the figure excludes them.
    let (cuda_free, _) = gb_cuda::rt::mem_info()?;
    let cuda_free = cuda_free as u64;
    let host = hostmem::MemInfo::read();
    let integrated = hostmem::device_integrated();
    let planning_free = hostmem::planning_free_on(cuda_free, host.as_ref(), integrated);
    eprintln!("{}", hostmem::memory_view_line_on(cuda_free, host.as_ref(), o.floor_bytes, integrated));
    let floor = crate::serve::floor_bytes_for_device(o.floor_bytes, integrated).max(1 << 28);
    let room = planning_free.saturating_sub(floor);

    // Prefix cache sizing: the arena comes out of what is left after one encoder's scratch, the feature rows, the
    // scratch, the tree window, the activation reserve and at least one slot's state.
    let fixed_before_prefix = reserve.saturating_add(scratch_bytes).saturating_add(tree_bytes).saturating_add(vision_scratch);
    let prefix_free = room.saturating_sub(
        fixed_before_prefix.saturating_add(State::planned_bytes(&cfg, 1, max_ctx)).saturating_add(vision_feature_per_slot),
    );
    // With `--prefix-cache pool` the entries' pages are the slots' own: the least snapshots are paid for here and the rest out of the spare.
    let pool_snapshot = o.prefix_pool.then(|| pool_snapshot_bytes(&cfg, draft_ring));
    let (pool_once, pool_a_slot) = pool_snapshot.map_or((0, 0), |s| pool_terms(&cfg, s));
    let region = match pool_snapshot {
        Some(_) => None,
        None => prefix_shape(prefix_request(o), &cfg, with_draft, draft_ring, max_ctx, Some(prefix_free))?,
    };
    let region_bytes = region.map_or(0u64, |(_, _, b)| b as u64);

    // The slot count: the default (`--slots` not given: `slots_auto`) is the most that fit; an explicit `--slots N`
    // is granted as asked or refused by name.
    let budget = BootBudget {
        room,
        fixed: fixed_before_prefix.saturating_add(region_bytes).saturating_add(pool_once),
        per_slot: State::planned_bytes(&cfg, 1, max_ctx).saturating_add(vision_feature_per_slot).saturating_add(pool_a_slot),
        max_ctx,
        pool_snapshot,
    };
    let kv_cap = (requested_slots as u64).saturating_mul(max_ctx as u64);
    let choice = choose_boot_slots(&budget, &cfg, requested_slots, o.slots_auto).map_err(|e| {
        let fit = largest_viable_slots(requested_slots, kv_cap, |s| plan_slots(&budget, &cfg, s));
        ModelError::Config(format!(
            "LFM3 memory plan: {e}; {:.2} GiB of weights{} resident, {:.2} GiB free for state and scratch above a {:.2} GiB floor, \
             {requested_slots} slots requested at {max_ctx} tokens{}",
            crate::serve::gib(weight_bytes),
            if with_draft { " (with the DFlash2 draft)" } else { "" },
            crate::serve::gib(room),
            crate::serve::gib(floor),
            fit.map_or(String::new(), |f| format!(" (at most {} fit)", f.slots)),
        ))
    })?;
    let slots = choice.slots;
    if slots as u64 * MIN_TOKENS_PER_SLOT > choice.plan.kv_tokens.min(kv_cap) {
        return Err(ModelError::Config(format!(
            "LFM3 KV pool too small for {slots} slots: {} tokens planned, {} needed ({} a slot)",
            choice.plan.kv_tokens,
            (slots as u64 * MIN_TOKENS_PER_SLOT).min(kv_cap),
            MIN_TOKENS_PER_SLOT
        )));
    }
    if choice.shrunk() {
        eprintln!(
            "rexl3 level=warn event=slots_shrunk requested={requested_slots} granted={slots} max_ctx={max_ctx} \
             reason=\"the {:.2} GiB left after the resident weights does not hold {requested_slots} slots\" (pass --slots N to pin the count)",
            crate::serve::gib(room)
        );
    }
    gb_engine::boot::fact("slots", slots.to_string());

    // Allocate: the state at the granted slot count, the scratch (with the tree window when trees are wanted), the
    // model, the draft, the tree buffers and the prefix arena.
    let (state, pool_extra) = match pool_snapshot {
        Some(_) => (State::alloc_pooled(&cfg, slots, max_ctx)?, State::pool_extra_bytes(&cfg, slots, max_ctx)),
        None => (State::alloc(&cfg, slots, max_ctx)?, 0),
    };
    let scratch = Scratch::alloc(&cfg, scratch_rows, want_trees)?;
    let scratch_bytes = scratch.total_bytes;
    let mut model = Lfm3Model::new(cfg.clone(), dev_weights, state, scratch)?;
    if let Some(d) = loaded_draft {
        model.enable_dflash(d.draft)?;
    }
    let mut backend = Lfm3Backend::new(model, prefill_chunk);
    if want_trees {
        backend = backend.with_trees()?;
    }
    if pool_snapshot.is_some() {
        backend = backend.with_pool_prefix_cache(&cfg, choice.plan.cache.snapshot_slots).map_err(ModelError::Config)?;
        eprintln!("{}", pool_plan_line(&choice.plan, slots, max_ctx));
    } else if let Some((ns, cap, bytes)) = region {
        backend = backend.with_prefix_cache(&cfg, ns, cap).map_err(ModelError::Config)?;
        eprintln!("{}", prefix_plan_line(ns, cap, bytes));
        let _ = namespace_of(&cfg, cap, draft_ring);
    } else if prefix_request(o).is_none() {
        eprintln!("{}", prefix_plan_off_line("off"));
    }
    if let Some(t) = tower {
        if let Some(slot) = &o.vision {
            let budget_bytes = vision_feature_budget_bytes(&cfg, o, slots);
            let encoder = Lfm3ImageEncoder::new(t, FeatureBudget::new(budget_bytes));
            let _ = slot.set(std::sync::Arc::new(VisionService::new(Box::new(encoder), o.max_image_tokens)));
        }
    }

    // Admission: every allocation the boot makes is up front (the state's pages and rings, the scratch, the tree
    // window, the prefix arena, the pool's own pages, the vision scratch and feature rows, and the activation reserve), so the capacity the
    // admission hands out is the state of the granted slots. The draft's ring is resident with the draft and sits in
    // `weights_bytes`.
    let vision_features_total = vision_feature_per_slot.saturating_mul(slots as u64);
    let fixed_alloc = scratch_bytes
        .saturating_add(tree_bytes)
        .saturating_add(region_bytes)
        .saturating_add(choice.plan.cache.bytes())
        .saturating_add(pool_extra)
        .saturating_add(vision_scratch)
        .saturating_add(vision_features_total)
        .saturating_add(reserve);
    let mm = ModelMemory {
        weights_bytes: weight_bytes,
        kv_bytes_per_token: profile.kv_bytes_per_token(),
        state_bytes_per_slot: profile.state_bytes_per_seq(),
        activation_reserve: fixed_alloc,
    };
    // the whole device budget the boot was planned in: the resident weights plus the free memory above the floor
    let allocatable = weight_bytes.saturating_add(planning_free);
    let admission = Admission::new(allocatable, floor, mm, slots)
        .map_err(|e| ModelError::Config(e.to_string()))?
        .with_max_context(max_ctx as u64)
        .with_kv_tokens((slots * max_ctx) as u64);
    let pools = Pools::hand_derived("lfm3 own boot plan", gb_sched::KvPoolSpec::unsized_(), admission);

    // Drafter fallback closure: copy drafter when asked, else no drafts (the backend drafts natively)
    let using_copy = !with_draft && o.drafting && o.spec.uses_copy();
    let make: Box<dyn Fn() -> Box<dyn Drafter>> =
        if using_copy { Box::new(|| Box::new(CopyDrafter::new(8, DRAFTS))) } else { Box::new(|| Box::new(NoDrafts)) };

    let policy = crate::costs::budget_policy_from_env(BudgetPolicy::Plan)?;
    let warm_candidates = default_candidates(dir, cfg.vocab as usize);
    let calibrate = with_draft
        && cost_calibrate_from(std::env::var("REXL3_LFM3_COST_CALIBRATE").ok().as_deref()).map_err(ModelError::Config)?;
    let cal = if calibrate { calibrate_round(&mut backend.model, warm_candidates) } else { None };
    if !with_draft {
        // Serial boots never run `calibrate_round`; pre-warm the single-row decode graph with the
        // default candidate count so the first served decode replays instead of capturing.
        if backend.model.state.slots > 0 && backend.model.clear_slot(0).is_ok() {
            let tok = 1000u32.min(cfg.vocab.saturating_sub(1) as u32);
            let _ = backend.model.forward_serial(0, 0, &[tok], &[], warm_candidates, false, false);
            let _ = backend.model.quiesce();
            let _ = backend.model.clear_slot(0);
            let _ = backend.model.quiesce();
        }
    }
    if let Some(c) = cal {
        let ms_or_na = |v: Option<f64>| v.map_or_else(|| "na".to_string(), |ms| format!("{ms:.2}"));
        eprintln!(
            "rexl3 event=round_calibration family=lfm3 draft1_ms={:.2} draft15_ms={:.2} verify1_ms={:.2} verify8_ms={:.2} \
             verify16_ms={:.2} verify32_ms={:.2} tree_verify16_ms={} tree_verify24_ms={} tree_verify32_ms={} tree_verify48_ms={} tree_verify64_ms={} boot_ms={:.0}",
            c.draft1_ms,
            c.draft15_ms,
            c.verify1_ms,
            c.verify8_ms,
            c.verify16_ms,
            c.verify32_ms,
            ms_or_na(c.tree_verify16_ms),
            ms_or_na(c.tree_verify24_ms),
            ms_or_na(c.tree_verify32_ms),
            ms_or_na(c.tree_verify48_ms),
            ms_or_na(c.tree_verify64_ms),
            c.boot_ms
        );
    }
    let rc = if with_draft { round_cost_from(cal) } else { round_cost(false) };
    let _ = DFLASH2_DRAFT_MS_PER_KV_TOKEN;
    let _ = ROW_MS_PER_KV_TOKEN;
    let _ = PREPROCESS_FACTOR;

    let ec = EngineConfig {
        max_rows: engine_max_rows,
        max_drafts: if with_draft { DRAFTS } else { 7 },
        cost: CostModel::from_table(STEP_TABLE.to_vec()),
        drafting: o.drafting,
    };
    let mut engine = gb_engine::EngineBuilder::new(backend, pools, ec, make).build().with_budget(policy, rc);
    if want_trees {
        engine = engine.with_trees(tree_config()?);
    }
    if region.is_some() || pool_snapshot.is_some() {
        engine = engine.with_prefix_cache(crate::serve::prefix_config_from_env_with(gb_sched::prefix::CutPolicy::interactive())?);
    }
    let _ = StepBudget::GB10_QWEN;
    Ok(engine)
}

/// One boot fact line for tests.
pub fn boot_line() -> String {
    format!("family=lfm3 piece_rows={PIECE_ROWS} draft_rows={ABSORB_ROWS} drafts={DRAFTS}")
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::*;
    use std::path::PathBuf;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_round_cost_prices_chains_trees_and_the_draft() {
        let rc = round_cost(true);
        assert!(rc.tree_verify.is_some(), "tree verify table is present");
        assert!(rc.draft.is_some());
        assert!(rc.verify.ms(1, 1) > 0.0);
        assert!(
            rc.ms_tree_charged(
                &gb_sched::RoundShape { streams: 1, rows: 8, drafting: 7, head_rows: 7, kv_tokens: 100 },
                gb_sched::DraftCharge::Spent(0.0)
            ) > 0.0
        );
        let bare = round_cost(false);
        assert!(bare.draft.is_none());
    }

    #[test]
    fn calibration_scales_the_verify_table_and_the_draft() {
        let base = round_cost(true);
        let cal = RoundCalibration {
            draft1_ms: 2.0,
            draft15_ms: 8.0,
            verify1_ms: 30.0,
            verify8_ms: 55.0,
            verify16_ms: 70.0,
            verify32_ms: 95.0,
            tree_verify16_ms: None,
            tree_verify24_ms: None,
            tree_verify32_ms: None,
            tree_verify48_ms: None,
            tree_verify64_ms: None,
            boot_ms: 0.0,
        };
        let c = round_cost_from(Some(cal));
        assert!((c.verify.ms(1, 1) - 30.0).abs() < 1e-6);
        assert!((c.verify.ms(8, 1) - 55.0).abs() < 1e-6);
        assert!((c.verify.ms(16, 1) - 70.0).abs() < 1e-6);
        assert!((c.verify.ms(32, 1) - 95.0).abs() < 1e-6);
        assert!(c.tree_verify.is_some());
        assert!(c.draft.is_some());
        let dm = c.draft_ms(1, 1);
        assert!(dm > 0.0);
        // a calibration matching the table reproduces it at 1 and 8 rows
        let _ = base;
    }

    #[test]
    fn the_tree_cost_has_the_16_to_17_and_24_to_25_bucket_cliffs() {
        // even without calibration the family tree table is a step function of rows at the 16/24/32
        // buckets: flat 17..=24 and 25..=32, with the full cliff at 17 and at 25
        let rc = round_cost(true);
        let tv = rc.tree_verify.as_ref().unwrap();
        assert_eq!(tv.ms(17, 1), tv.ms(24, 1), "rows 17..=24 are the NT=2 bucket, flat");
        assert_eq!(tv.ms(25, 1), tv.ms(32, 1), "rows 25..=32 are the NT=3 bucket, flat");
        assert!(tv.ms(17, 1) > tv.ms(16, 1), "row 17 jumps to the NT=2 bucket: {} vs {}", tv.ms(17, 1), tv.ms(16, 1));
        assert!(tv.ms(25, 1) > tv.ms(24, 1), "row 25 jumps to the NT=3 bucket: {} vs {}", tv.ms(25, 1), tv.ms(24, 1));
        assert_eq!(tv.ms(33, 1), tv.ms(48, 1), "rows 33..=48 are the NT=4 bucket, flat");
        assert!(tv.ms(33, 1) > tv.ms(32, 1), "row 33 jumps to the NT=4 bucket: {} vs {}", tv.ms(33, 1), tv.ms(32, 1));
        for r in 2..=64 {
            assert!(tv.ms(r, 1) >= tv.ms(r - 1, 1), "row {r} costs less than row {}", r - 1);
        }
    }

    #[test]
    fn the_tree_cost_grows_with_rows_and_keeps_the_family_premium() {
        let rc = round_cost(true);
        let tv = rc.tree_verify.as_ref().unwrap();
        // wider tree windows cost more ms than narrow ones (so the planner can trade tree size
        // against expected tokens rather than always buying the maximum window)
        assert!(tv.ms(16, 1) > tv.ms(8, 1));
        assert!(tv.ms(32, 1) > tv.ms(16, 1));
        assert!(tv.ms(16, 1) > rc.verify.ms(16, 1), "tree verify keeps a premium over chain verify");
        // calibrated tree curve follows the measured chain curve plus the family premium
        let cal = RoundCalibration {
            draft1_ms: 3.8,
            draft15_ms: 4.7,
            verify1_ms: 8.99,
            verify8_ms: 9.6,
            verify16_ms: 11.5,
            verify32_ms: 16.0,
            tree_verify16_ms: None,
            tree_verify24_ms: None,
            tree_verify32_ms: None,
            tree_verify48_ms: None,
            tree_verify64_ms: None,
            boot_ms: 0.0,
        };
        let c = round_cost_from(Some(cal));
        let ctv = c.tree_verify.as_ref().unwrap();
        assert!(ctv.ms(16, 1) > ctv.ms(8, 1));
        assert!(ctv.ms(32, 1) > ctv.ms(16, 1));
        // draft cost at block 16: 1 and 15 picks match the measurements
        assert!((c.draft_ms(1, 1) - 3.8).abs() < 0.06);
        assert!((c.draft_ms(1, 15) - 4.7).abs() < 0.06);
        // the draft layer table scales with streams and the group is 8 at block 16
        assert!(c.draft_ms(2, 1) > c.draft_ms(1, 1));
        assert_eq!(crate::draft::MAX_DRAFT_SEQS.min(128 / dflash2::GEOM.block_size), 8);
    }

    #[test]
    fn calibrated_tree_rows_come_from_the_measured_tree_windows() {
        // Wave-7 boot on GB10: chain verify 8.82 / 9.15 / 9.57 / 11.47 ms; the graphed tree
        // windows at 16, 24 and 32 nodes measured 9.82 / 10.65 / 11.87 ms
        let cal = RoundCalibration {
            draft1_ms: 2.72,
            draft15_ms: 3.11,
            verify1_ms: 8.82,
            verify8_ms: 9.15,
            verify16_ms: 9.57,
            verify32_ms: 11.47,
            tree_verify16_ms: Some(9.82),
            tree_verify24_ms: Some(10.65),
            tree_verify32_ms: Some(11.87),
            tree_verify48_ms: None,
            tree_verify64_ms: None,
            boot_ms: 0.0,
        };
        let c = round_cost_from(Some(cal));
        let tv = c.tree_verify.as_ref().unwrap();
        assert!((tv.ms(16, 1) - 9.82).abs() < 1e-6, "the measured 16-node tree window is used as measured");
        assert!((tv.ms(24, 1) - 10.65).abs() < 1e-6, "the measured 24-node tree window is used as measured");
        assert!((tv.ms(32, 1) - 11.87).abs() < 1e-6, "the measured 32-node tree window is used as measured");
        assert!(tv.ms(16, 1) > tv.ms(8, 1), "tree rows stay monotonic");
        assert!(tv.ms(32, 1) > tv.ms(24, 1) && tv.ms(24, 1) > tv.ms(16, 1));
        // the tree premium over the chain window is the small graphed one, not the old multi-ms penalty
        assert!(tv.ms(16, 1) - c.verify.ms(16, 1) < 0.6);
        assert!(tv.ms(32, 1) - c.verify.ms(32, 1) < 0.8);
        // a tree measurement below the chain curve at the same rows is clamped: a tree never
        // prices cheaper than the chain it replaces
        let clamped = round_cost_from(Some(RoundCalibration {
            tree_verify16_ms: Some(4.0),
            tree_verify24_ms: Some(4.5),
            tree_verify32_ms: Some(5.0),
            ..cal
        }));
        let cv = clamped.tree_verify.as_ref().unwrap();
        assert!((cv.ms(16, 1) - clamped.verify.ms(16, 1)).abs() < 1e-6);
        assert!((cv.ms(32, 1) - clamped.verify.ms(32, 1)).abs() < 1e-6);
        // no measured tree windows: the small family premium over the measured chain curve
        let unmeasured = round_cost_from(Some(RoundCalibration {
            tree_verify16_ms: None,
            tree_verify24_ms: None,
            tree_verify32_ms: None,
            ..cal
        }));
        let uv = unmeasured.tree_verify.as_ref().unwrap();
        assert!(uv.ms(16, 1) > uv.ms(8, 1) && uv.ms(32, 1) > uv.ms(16, 1));
        assert!(uv.ms(16, 1) - unmeasured.verify.ms(16, 1) < 0.3);
        assert!(uv.ms(32, 1) - unmeasured.verify.ms(32, 1) < 0.5);
        // the context term reflects the coalesced multi-warp gqa_attn_k (50x the old per-row pass)
        assert_eq!(VERIFY_MS_PER_KV_TOKEN, 5.0e-5);
        assert_eq!(ROW_MS_PER_KV_TOKEN, 3.0e-6);
    }

    #[test]
    fn the_tree_cost_has_the_16_to_17_bucket_cliff() {
        // Wave-9C GB10 boot: chain verify 8.9 / 8.9 / 8.98 / 10.5 ms; the graphed tree windows
        // at 16, 24 and 32 nodes measured 9.05 / 10.4 / 10.66 ms. `forward_tree` pads rows
        // 17..=24 up to the `NT = 2` bucket, so row 17 costs 10.4 ms, not the 9.15 ms a straight
        // line from 16 to 32 would have priced it at.
        let cal = RoundCalibration {
            draft1_ms: 2.8,
            draft15_ms: 3.3,
            verify1_ms: 8.9,
            verify8_ms: 8.9,
            verify16_ms: 8.98,
            verify32_ms: 10.5,
            tree_verify16_ms: Some(9.05),
            tree_verify24_ms: Some(10.4),
            tree_verify32_ms: Some(10.66),
            tree_verify48_ms: None,
            tree_verify64_ms: None,
            boot_ms: 0.0,
        };
        let c = round_cost_from(Some(cal));
        let tv = c.tree_verify.as_ref().unwrap();
        // the bucket edges are exact: flat 9..=16, flat 17..=24, flat 25..=32
        assert!((tv.ms(9, 1) - 9.05).abs() < 1e-6, "row 9 is the NT=1 bucket, {}", tv.ms(9, 1));
        assert!((tv.ms(16, 1) - 9.05).abs() < 1e-6, "ms(16) is the measured 16-row window, {}", tv.ms(16, 1));
        assert!((tv.ms(17, 1) - 10.4).abs() < 1e-6, "ms(17) is the NT=2 (24-row) bucket, {}", tv.ms(17, 1));
        assert!((tv.ms(24, 1) - 10.4).abs() < 1e-6, "ms(24) is the measured 24-row window, {}", tv.ms(24, 1));
        assert!((tv.ms(25, 1) - 10.66).abs() < 1e-6, "ms(25) is the NT=3 bucket, {}", tv.ms(25, 1));
        assert!((tv.ms(32, 1) - 10.66).abs() < 1e-6, "ms(32) is the measured 32-row window, {}", tv.ms(32, 1));
        assert!(tv.ms(33, 1) >= tv.ms(32, 1), "rows past the 32-row bucket still grow with the 32->48 shape");
        assert!(tv.ms(48, 1) > tv.ms(32, 1) && tv.ms(64, 1) > tv.ms(48, 1));
        // the 16 -> 17 step is the full +1.35 ms cliff, not a 0.1 ms interpolation
        let cliff = tv.ms(17, 1) - tv.ms(16, 1);
        assert!((cliff - 1.35).abs() < 1e-6, "the 16 -> 17 cliff is {cliff:.2} ms");
        assert!(cliff > 1.0, "row 17 pays the NT=2 bucket ({cliff:.2} ms)");
        // monotonic at one stream across every row the scheduler can ask for
        for r in 2..=64 {
            assert!(tv.ms(r, 1) >= tv.ms(r - 1, 1) - 1e-12, "row {r} costs less than row {}", r - 1);
        }
        // the streams lines are the same curve plus the per-stream term
        assert!((tv.ms(17, 2) - tv.ms(17, 1) - TREE_STREAM_MS).abs() < 1e-6);
        // without the 24-row measurement, 17 interpolates between the 16- and 32-node windows
        let unmeasured = round_cost_from(Some(RoundCalibration { tree_verify24_ms: None, ..cal }));
        let uv = unmeasured.tree_verify.as_ref().unwrap();
        assert!((uv.ms(16, 1) - 9.05).abs() < 1e-6);
        assert!((uv.ms(24, 1) - (9.05 + (10.66 - 9.05) / 2.0)).abs() < 1e-6, "{}", uv.ms(24, 1));
        assert!(uv.ms(17, 1) >= uv.ms(16, 1) && uv.ms(32, 1) >= uv.ms(24, 1));
        // a 24-row measurement below the 16-row one never prices the bucket cheaper
        let low24 = round_cost_from(Some(RoundCalibration { tree_verify24_ms: Some(8.0), ..cal }));
        let lv = low24.tree_verify.as_ref().unwrap();
        assert!((lv.ms(17, 1) - 9.05).abs() < 1e-6, "t24 is clamped to at least t16, {}", lv.ms(17, 1));
        assert!((lv.ms(32, 1) - 10.66).abs() < 1e-6);
    }

    #[test]
    fn the_prefix_shape_is_window_sized_and_refuses_small_explicit_budgets() {
        let c = real();
        let snap = prefix_snapshot_bytes(&c, 4096, 0);
        let got = prefix_shape(Some(PrefixAsk::Window), &c, false, 0, 4096, None).unwrap().unwrap();
        assert_eq!((got.0, got.1), (2, 4096));
        assert_eq!(got.2 as u64, 2 * snap);
        let mib = (3 * snap).div_ceil(1 << 20);
        let got = prefix_shape(Some(PrefixAsk::Mib(mib)), &c, false, 0, 4096, None).unwrap().unwrap();
        assert_eq!((got.0, got.1), (3, 4096));
        assert!(prefix_shape(Some(PrefixAsk::Mib(1)), &c, false, 0, 4096, None).is_err());
        assert_eq!(prefix_shape(None, &c, false, 0, 4096, None).unwrap(), None);
        // halving when the free memory is short of two full-window snapshots
        let half = prefix_snapshot_bytes(&c, 2048, 0);
        let got = prefix_shape(Some(PrefixAsk::Window), &c, false, 0, 4096, Some(2 * half)).unwrap().unwrap();
        assert_eq!(got.1, 2048);
        assert_eq!(prefix_shape(Some(PrefixAsk::Window), &c, false, 0, 4096, Some(0)).unwrap(), None);
    }

    #[test]
    fn calibration_is_off_only_by_the_explicit_zero() {
        assert_eq!(cost_calibrate_from(None), Ok(true));
        assert_eq!(cost_calibrate_from(Some("1")), Ok(true));
        assert_eq!(cost_calibrate_from(Some("0")), Ok(false));
        assert!(cost_calibrate_from(Some("yes")).is_err());
    }

    #[test]
    fn the_context_is_clamped_to_the_packs_max_position_embeddings() {
        // LFM3-VL-2B serves a 128,000-token context; the default --max-model-len (262,144) is the text checkpoint's
        let vl = real_vl();
        assert_eq!(vl.max_position_embeddings, 128_000);
        assert_eq!(boot_max_context(&vl, 262_144), 128_000);
        assert_eq!(boot_max_context(&vl, 131_072), 128_000);
        assert_eq!(boot_max_context(&vl, 65_536), 65_536);
        assert_eq!(boot_max_context(&vl, 1), 1);
        let text = real();
        assert_eq!(text.max_position_embeddings, 262_144);
        assert_eq!(boot_max_context(&text, 262_144), 262_144);
        assert_eq!(boot_max_context(&text, 0), 1, "a nonsensical flag never plans zero context");
        // the VL context is the ring plan's too: 128,000 tokens of full-attention KV, not 262,144
        let per_slot_vl = State::planned_bytes(&vl, 1, boot_max_context(&vl, 262_144));
        assert_eq!(per_slot_vl, 128_000 * 12_288 + 5_562_368 + 2 * 500 * 4);
    }

    #[test]
    fn slots_shrink_on_a_24_gb_card_and_keep_eight_on_a_spark() {
        let c = real();
        let max_ctx = c.max_position_embeddings;
        assert_eq!(max_ctx, 262_144);
        let per_slot = State::planned_bytes(&c, 1, max_ctx);
        assert_eq!(per_slot, 3_226_796_032, "3 GiB of pages + 5,562,368 B of rings/conv + 8,192 B of block tables");
        // a 24 GB RTX 4090 after the 2.26 GiB pack, the DFlash2 draft and its 8-slot ring: ~10 GiB free above the floor
        let room_4090 = 10 * GIB;
        // the activation reserve (5 GiB) plus the scratch and the 64-row tree window
        let fixed = 5 * GIB + Scratch::planned_bytes(&c, 256, true);
        let b = BootBudget { room: room_4090, fixed, per_slot, max_ctx, pool_snapshot: None };
        let choice = choose_boot_slots(&b, &c, 8, true).unwrap();
        assert!(choice.requested == 8 && choice.shrunk(), "the default eight slots shrink: {choice:?}");
        assert_eq!(choice.slots, 1, "10 GiB holds one 3 GiB slot and the 5 GiB reserve, not two");
        assert!(b.total(choice.slots).unwrap() <= room_4090);
        assert!(b.total(choice.slots + 1).unwrap() > room_4090, "one more slot would not fit");
        assert_eq!(choice.plan.kv_blocks, State::pages_for(max_ctx));
        assert_eq!(choice.plan.kv_tokens, max_ctx as u64);
        // the same request on a 128 GB Spark (100 GiB free after the weights): all eight slots at the full context
        let b_spark = BootBudget { room: 100 * GIB, ..b };
        let spark = choose_boot_slots(&b_spark, &c, 8, true).unwrap();
        assert_eq!((spark.slots, spark.shrunk()), (8, false));
        assert_eq!(spark.plan.kv_tokens, 8 * max_ctx as u64);
        assert!(spark.slots >= choice.slots);
        // an explicit --slots 8 that does not fit is refused by the planner, never shrunk
        let e = choose_boot_slots(&b, &c, 8, false).unwrap_err();
        assert!(matches!(e, PlanError::NoRoom { .. }), "{e}");
        assert!(e.to_string().contains("not enough memory"), "{e}");
        // and one that does fit is kept exactly, whichever way it was asked
        for auto in [true, false] {
            let c1 = choose_boot_slots(&b, &c, 1, auto).unwrap();
            assert_eq!((c1.slots, c1.shrunk()), (1, false));
        }
        // nothing viable (a box with less room than the fixed allocations) falls back to the request's refusal
        let none = BootBudget { room: 4 * GIB, ..b };
        assert!(matches!(choose_boot_slots(&none, &c, 8, true), Err(PlanError::NoRoom { .. })));
    }

    /// `--prefix-cache pool` at the profile's four slots and full window, with the draft's ring in every snapshot.
    #[test]
    fn a_pool_cache_shares_the_windows_and_buys_its_snapshots_from_the_spare() {
        let c = real();
        let max_ctx = c.max_position_embeddings;
        let ring = super::super::memory::drafter_ring_bytes_per_slot(&c);
        let snapshot = pool_snapshot_bytes(&c, ring);
        assert_eq!(snapshot, 340_787_200 + 5_562_368, "the draft's ring, the sliding windows and the short-conv states: no page");
        let fixed = 5 * GIB + Scratch::planned_bytes(&c, 1024, true);
        let budget = |room: u64| {
            let (once, a_slot) = pool_terms(&c, snapshot);
            let per_slot = State::planned_bytes(&c, 1, max_ctx) + a_slot;
            BootBudget { room, fixed: fixed + once, per_slot, max_ctx, pool_snapshot: Some(snapshot) }
        };

        // no byte to spare: the least two snapshots, and every slot's window is still there
        let need = budget(0).total(4).unwrap();
        let tight = plan_slots(&budget(need), &c, 4).unwrap();
        assert_eq!((tight.cache.snapshot_slots, tight.cache.page_blocks, tight.spare_bytes), (2, 0, 0));
        assert_eq!((tight.kv_blocks, tight.kv_tokens), (PagePool::pages(4, 1024), 4 * max_ctx as u64));
        assert!(matches!(plan_slots(&budget(need - 1), &c, 4), Err(PlanError::NoRoom { .. })));
        let boot = State::planned_bytes(&c, 4, max_ctx) + State::pool_extra_bytes(&c, 4, max_ctx) + 2 * snapshot;
        assert_eq!(need, fixed + boot, "the budget is what the boot allocates");
        // the first 4 GiB of spare may be memory the boot takes past its plan: they buy nothing
        assert_eq!(plan_slots(&budget(need + POOL_UNPROVEN_SPARE_BYTES), &c, 4).unwrap().cache.snapshot_slots, 2);

        // a GB10: as many as half the pool's bytes pay for, in less memory than the two windows of a region cache
        let roomy = plan_slots(&budget(need + 60 * GIB), &c, 4).unwrap();
        assert_eq!(roomy.cache.snapshot_slots, 18);
        assert_eq!((roomy.kv_blocks, roomy.spare_bytes), (tight.kv_blocks, 60 * GIB - 16 * snapshot));
        assert!(roomy.cache.bytes() < 2 * prefix_snapshot_bytes(&c, max_ctx, ring));
        let line = pool_plan_line(&roomy, 4, max_ctx);
        let bytes = 18 * snapshot;
        assert_eq!(
            line,
            format!(
                "rexl3 event=lfm3_prefix_plan entries=18 cap_tokens=262144 bytes={bytes} mode=pool pool_pages=4100 wanted=18"
            )
        );
    }

    #[test]
    fn a_vl_boot_prices_the_vision_rows_per_slot_and_its_scratch_once() {
        let c = real_vl();
        let max_ctx = boot_max_context(&c, 262_144);
        let o = ServeOptions::new(PathBuf::from("."));
        let feat = vision_feature_bytes(&c, o.max_image_tokens.max(256)) * o.max_images_per_request.max(1) as u64;
        assert_eq!(feat, 4096 * 2048 * 2 * 4);
        let scratch = vision_scratch_bytes(&c, o.max_image_tokens.max(256));
        assert_eq!(scratch, 486_539_264, "16,384 patch rows x 29,696 B (vision::Scratch::bytes)");
        assert_eq!(scratch, 4096 * 4 * 29_696);
        let per_slot = State::planned_bytes(&c, 1, max_ctx) + feat;
        let fixed = 5 * GIB + Scratch::planned_bytes(&c, 256, false);
        let b = BootBudget { room: 25 * GIB, fixed, per_slot, max_ctx, pool_snapshot: None };
        // per-slot: 1.5 GiB of pages (128,000 tokens) + the state + 4 images' feature rows
        assert_eq!(State::planned_bytes(&c, 1, max_ctx), 128_000 * 12_288 + 5_562_368 + 2 * 500 * 4);
        assert_eq!(per_slot, State::planned_bytes(&c, 1, max_ctx) + 64 * 1024 * 1024);
        // 25 GiB of room after the weights holds thirteen 1.53 GiB slots, not sixteen
        let c16 = choose_boot_slots(&b, &c, 16, true).unwrap();
        assert!(c16.shrunk() && c16.slots >= 1, "{c16:?}");
        assert_eq!(c16.slots, 13);
        assert!(b.total(c16.slots).unwrap() <= 25 * GIB);
        assert!(b.total(c16.slots + 1).unwrap() > 25 * GIB);
        // and a VL boot's encoder scratch is one encode's Scratch::bytes, not a per-step term of the slot state
        assert!(Scratch::planned_bytes(&c, 256, false) < scratch, "the encoder scratch dwarfs the text scratch");
    }

    #[test]
    fn trees_are_wanted_only_with_a_dflash2_draft_and_the_gates_read_it() {
        let mut o = ServeOptions::new(PathBuf::from("."));
        o.spec_tree = true;
        o.drafting = true;
        o.draft_dir = None;
        assert!(!crate::serve::trees_wanted(&o), "no --draft: no trees, no tree buffers");
        o.draft_dir = Some(PathBuf::from("/nonexistent-draft"));
        assert!(crate::serve::trees_wanted(&o));
        o.spec_tree = false;
        assert!(!crate::serve::trees_wanted(&o));
        o.spec_tree = true;
        o.drafting = false;
        assert!(!crate::serve::trees_wanted(&o));
        // the boot and the backend read `trees_wanted`, and `supports_trees` is the model's own `trees_enabled()`
        let src = include_str!("engine.rs");
        assert!(src.contains("let want_trees = crate::serve::trees_wanted(o);"));
        assert!(src.contains("if want_trees {\n        backend = backend.with_trees()?;"));
        assert!(src.contains("if want_trees {\n        engine = engine.with_trees(tree_config()?);"));
        assert!(
            src.contains("let mut tcfg = crate::costs::tree_config_from_env()?;"),
            "LFM3 must read the shared REXL3_TREE_NODES / REXL3_TREE_BRANCH / REXL3_TREE_COPY knobs"
        );
        assert!(src.contains("tcfg.fixed_block_depth = Some(DRAFTS);"));
        let bsrc = include_str!("backend.rs");
        assert!(bsrc.contains("fn supports_trees(&self) -> bool {\n        // trees are built only when `with_trees` ran (`serve::trees_wanted`: a DFlash2 draft is loaded)\n        self.model.trees_enabled()\n    }"));
    }

    #[test]
    fn tree_config_reads_the_tree_knobs_and_defaults_copy_to_five_on_the_fixed_block() {
        let base = tree_config_from(TreeConfig::default(), None, None);
        assert_eq!(base.copy_min_match, 5, "unset REXL3_TREE_COPY: the copy branch is on at 5 tokens");
        assert_eq!(base.copy_bypass_min_match, 8, "unset REXL3_COPY_BYPASS_MIN_MATCH: LFM3 defaults to 8");
        assert_eq!(
            tree_config_from(TreeConfig::default(), None, Some("0")).copy_bypass_min_match,
            0,
            "REXL3_COPY_BYPASS_MIN_MATCH=0 turns bypass off"
        );
        assert_eq!(
            tree_config_from(TreeConfig::default(), Some("0"), None).copy_bypass_min_match,
            0,
            "copy off disables bypass too"
        );
        assert_eq!(
            base.max_copy,
            TreeConfig::default().max_nodes.max(32).min(63),
            "max_copy scales with max_nodes up to 63 (32 at 31-node default, 63 at 63-node window)"
        );
        let t31 = tree_config_from(TreeConfig { max_nodes: 31, ..TreeConfig::default() }, None, None);
        assert_eq!(t31.max_copy, 32, "31-node tree keeps 32-token copy chain");
        let t63 = tree_config_from(TreeConfig { max_nodes: 63, ..TreeConfig::default() }, None, None);
        assert_eq!(t63.max_copy, 63, "63-node tree allows 63-token copy chain");
        assert_eq!(base.fixed_block_depth, Some(DRAFTS));
        assert_eq!(
            base.bucket_sizes,
            &[8, 16, 24, 32, 48, 64],
            "LFM3 fills the free tail of every forward_tree bucket {{8,16,24,32,48,64}} with real candidates"
        );
        assert!(TreeConfig::default().bucket_sizes.is_empty(), "other families keep the empty default");
        assert_eq!(DRAFTS, 15, "LFM3 DFlash2 computes a fixed 15-level (16-row) block");
        assert_eq!(tree_config_from(TreeConfig::default(), Some("0"), None).copy_min_match, 0, "REXL3_TREE_COPY=0 turns it off");
        assert_eq!(
            tree_config_from(TreeConfig::default(), Some("0"), None).max_copy,
            gb_spec::tree::MAX_COPY,
            "no copy branch: max_copy stays the tree default"
        );
        let long = tree_config_from(TreeConfig { max_copy: 100, ..TreeConfig::default() }, None, None);
        assert_eq!(long.max_copy, 63, "a copy chain never asks for more than max_rows - 1 = 63 rows");
        let pinned = tree_config_from(TreeConfig { copy_min_match: 4, ..TreeConfig::default() }, Some("4"), None);
        assert_eq!(pinned.copy_min_match, 4, "an explicit REXL3_TREE_COPY wins over the LFM3 default");
        assert_eq!(
            tree_config_from(TreeConfig { copy_min_match: 3, ..TreeConfig::default() }, Some("3"), None).copy_min_match,
            3,
            "an explicit 3 is honored"
        );
        assert_eq!(
            tree_config_from(TreeConfig { copy_min_match: 6, ..TreeConfig::default() }, Some("6"), None).copy_min_match,
            6,
            "an explicit 6 is honored"
        );
        assert_eq!(pinned.fixed_block_depth, Some(DRAFTS));

        // the real env path: REXL3_TREE_NODES / REXL3_TREE_COPY are honored (and restored afterwards)
        struct EnvGuard(Vec<(&'static str, Option<String>)>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                for (k, v) in &self.0 {
                    match v {
                        Some(v) => std::env::set_var(k, v),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
        let keys = ["REXL3_TREE_NODES", "REXL3_TREE_BRANCH", "REXL3_TREE_COPY", "REXL3_COPY_BYPASS_MIN_MATCH"];
        let _guard = EnvGuard(keys.iter().map(|&k| (k, std::env::var(k).ok())).collect());
        std::env::set_var("REXL3_TREE_NODES", "15");
        std::env::remove_var("REXL3_TREE_BRANCH");
        std::env::remove_var("REXL3_TREE_COPY");
        let t = tree_config().unwrap();
        assert_eq!(t.max_nodes, 15, "REXL3_TREE_NODES=15 caps the tree at 15 nodes");
        assert_eq!(t.copy_min_match, 5);
        assert_eq!(t.fixed_block_depth, Some(DRAFTS));
        std::env::set_var("REXL3_TREE_NODES", "31");
        let t = tree_config().unwrap();
        assert_eq!(t.max_nodes, 31, "REXL3_TREE_NODES=31 caps the tree at 31 nodes");
        std::env::set_var("REXL3_TREE_NODES", "63");
        let t = tree_config().unwrap();
        assert_eq!(t.max_nodes, 63, "an explicit REXL3_TREE_NODES=63 wins over the 31 default");
        std::env::remove_var("REXL3_TREE_NODES");
        std::env::set_var("REXL3_TREE_COPY", "0");
        let t = tree_config().unwrap();
        assert_eq!(t.max_nodes, 31, "unset REXL3_TREE_NODES: the LFM3 default cap is 31 nodes");
        assert_eq!((t.max_nodes, t.copy_min_match), (31, 0));
        std::env::remove_var("REXL3_TREE_COPY");
        let t = tree_config().unwrap();
        assert_eq!((t.max_nodes, t.copy_min_match), (31, 5), "defaults: 31 nodes and copy at 5");
    }
}
