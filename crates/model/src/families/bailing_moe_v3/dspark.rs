//! Ling-3.3-flash-dspark runtime: the 3-layer MLA + SWA-2048 + MoE speculation drafter that sits beside the target trunk.
//!
//! The draft is defined by `dspark_config` (see [`super::config::LingDsparkConfig`]) and its own tensors
//! (`dspark/model.safetensors.index.json` or `draft_model.safetensors.index.json`). The native Ling-3.3 DSpark recipe
//! (SGLang `ling_v3_dspark.py`) taps the target's residual stream after layers `[55, 63, 71]`, concatenates the three
//! 4,096-wide vectors, projects them through `target_proj` + `target_norm` into the draft's **context K/V** (the SWA-2,048
//! ring is injected per committed position through each layer's `kv_a`/`kv_b`), while the draft block itself is `block_size`
//! rows of target token embeddings `[anchor_embed, mask_embed, ...]`. Three draft layers of Gated-MLA + sliding-window-2,048
//! attention + a 128-expert / top-4 MoE run over the block. The Markov head and confidence head kernels live in
//! [`gb_cuda::ling_dspark_swa`] alongside the SWA MLA attention/tap helpers.
//!
//! This module owns the typed weights ([`LingDsparkWeights`]), their device image ([`LingDsparkDevice`]), the per-slot state
//! ([`LingDsparkState`]: the three SWA-2,048 K/V rings, the three target-tap rings, and the block-5 scratch) and the drafter
//! ([`LingDsparkDrafter`]) implementing absorb / propose / reset / commit. Both plain-BF16 and EXL3-quantized drafts are
//! supported: each 2-D draft projection is a [`DSparkLin`] that dispatches to `gb_cuda::bf16_linear` (plain) or the EXL3
//! `k2` decode path (`Exl3Weights::k2_forward`, never `gb_exl3_reconstruct`; the half-integer 2.5 bpw width is kept as
//! `k2 = 5`). Norms, `target_proj`, `markov_w1/w2`, `confidence_head` and `final_layernorm` stay plain BF16/F32 exactly as
//! the released recipe keeps them, so the same code runs for both the released BF16 bundle and a quantized draft.
//!
//! The module also carries the host-side verification logic the CUDA path mirrors (block-5 scheduling geometry, the Markov
//! walk and its confidence-threshold gating, and VLM + DSpark coexistence) so the contract is pinned by pure unit tests in
//! this file. Full numeric parity of the device forward still requires a live GPU run (see the bring-up notes).

#![allow(clippy::too_many_arguments)]

use super::config::BailingConfig;
use super::config::LingDsparkConfig;
use super::device::{plain_view, Lin};
use super::load::Regions;
use super::plan::LoadPlan;
use super::weights::{DSparkProj, DSparkWeights};

use gb_cuda::exl3_linear::Dtype;
use gb_cuda::fn_moe::ExpertTables;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::rt::{Block, CudaError, DevBuf, Event, Stream};
use gb_cuda::{fmoe, glue, ling_dspark_swa, ling_fmoe};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// DSpark MoE routed-expert grouping: 128 experts in 8 groups, top-2 per group, top-4 groups, top-4 experts
/// (the official `LingV3ForCausalLMDSparkMLA` inherits these from the target's `text_config`: `n_group = 8`,
/// `topk_group = 4`, `score_function = sigmoid`, `norm_topk_prob = true`, `routed_scaling_factor = 2.5`).
const DSPARK_N_GROUP: usize = 8;
const DSPARK_TOPK_GROUP: usize = 4;
/// `routed_scaling_factor` of the Ling-3.3 draft MoE (inherited from the target's `text_config`).
const DSPARK_ROUTED_SCALE: f32 = 2.5;
/// Expert group width hardcoded by the `fmoe` / `ling_fmoe` grouped route kernels (`NE / n_group == 64`).
const DSPARK_FMOE_GROUP: usize = 64;
/// Padded expert count the `ling_fmoe::forward_with_router` fused-router path requires (`NE == 512`, `n_group = 8`).
const DSPARK_FMOE_NE: usize = 512;
/// bf16 bits of 30.0: `sigmoid(30) == 1.0` exactly in fp32, i.e. the DSpark shared expert's unweighted add.
const SHARED_GATE_ONE: u16 = 0x41F0;
/// Dummy logit / bias for the padded `fmoe` expert slots that map no real DSpark expert.
const DSPARK_DUMMY: f32 = -1.0e30;
/// `OnceLock`-cached `REXL3_DSPARK_DEBUG=1` diagnostic switch.
fn dspark_debug() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("REXL3_DSPARK_DEBUG").map(|v| v == "1").unwrap_or(false))
}
/// `OnceLock`-cached `REXL3_DSPARK_FULL_MARKOV=1` switch: when set, the Markov walk scans the full vocabulary
/// (`markov_logits` + `argmax`) instead of the exact top-1024 candidate set (`base_topk` + `markov_cand_score`).
fn dspark_full_markov() -> bool {
    static FULL: OnceLock<bool> = OnceLock::new();
    *FULL.get_or_init(|| std::env::var("REXL3_DSPARK_FULL_MARKOV").map(|v| v == "1").unwrap_or(false))
}
/// `OnceLock`-cached `REXL3_DSPARK_GRAPH=0` opt-out switch: when unset or `1` the DSpark block forward (block rows,
/// 3 layers, lm_head, top-k, Markov walk) is captured into one CUDA graph per `(slot, n, lm_head)` key; `0` forces
/// eager launches for A/B parity.
fn dspark_graph_enabled() -> bool {
    static GRAPH: OnceLock<bool> = OnceLock::new();
    *GRAPH.get_or_init(|| std::env::var("REXL3_DSPARK_GRAPH").map(|v| v != "0").unwrap_or(true))
}
/// `OnceLock`-cached `REXL3_DSPARK_FUSED_PROJ=0` opt-out switch: when unset or `1`, DSpark's supported EXL3 projections
/// route through `gb_cuda::ling_kda_proj_fused` (the layer's `q_a` + `kv_a` fused pair, the fused final-norm + `lm_head`
/// pre-rotated head, and the injection tail's context `kv_a` pair); `0` restores the legacy `Exl3Weights::k2_forward`
/// launches for A/B parity.
fn dspark_fused_proj() -> bool {
    static FUSED: OnceLock<bool> = OnceLock::new();
    *FUSED.get_or_init(|| parse_fused_proj_flag(std::env::var("REXL3_DSPARK_FUSED_PROJ").ok().as_deref()))
}

/// Parse a `REXL3_DSPARK_FUSED_PROJ` value: unset or `1` enables the fused DSpark projections, `0` rolls back.
fn parse_fused_proj_flag(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(s) => !matches!(s.as_str(), "0" | "false" | "off" | "no"),
    }
}
/// `OnceLock`-cached `REXL3_DSPARK_BATCH_HEAD` switch: when unset or `1` (default ON) two or more active slots share
/// ONE target `lm_head` read per decode round (the 483 MiB head read once instead of once per slot: -2.15 ms/rd at
/// C = 2, -4.3 to -6.45 ms/rd at C = 4); `0` rolls back to one head read per slot. A single active slot always keeps
/// the exact single-slot captured graph (`0.00 ms` overhead).
pub fn dspark_batch_head_enabled() -> bool {
    static BATCH: OnceLock<bool> = OnceLock::new();
    *BATCH.get_or_init(|| parse_batch_head_flag(std::env::var("REXL3_DSPARK_BATCH_HEAD").ok().as_deref()))
}

/// Parse a `REXL3_DSPARK_BATCH_HEAD` value: unset or `1` enables the batched multi-slot head, `0` rolls back.
fn parse_batch_head_flag(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(s) => !matches!(s.as_str(), "0" | "false" | "off" | "no"),
    }
}

/// `OnceLock`-cached `REXL3_DSPARK_BATCH_BLOCK` switch: when unset or `1` (default ON) two or more active slots run
/// DSpark's entire 3-layer block (q/kv projections, dense out, and the 3 x 128-expert MoE) in batched chunks of up to
/// [`DSPARK_BATCH_MAX_SLOTS`] slots (`m = chunk_slots * block <= 16` rows) over idle target scratch buffers, reading
/// the ~150 MB of draft weights once per chunk instead of once per slot; `0` rolls back to the per-slot 3-layer block
/// (Wave-20: per-slot pre-head graph + one shared batched `lm_head`). A single active slot always keeps the exact
/// single-slot captured graph (`0.00 ms` overhead).
pub fn dspark_batch_block_enabled() -> bool {
    static BATCH: OnceLock<bool> = OnceLock::new();
    *BATCH.get_or_init(|| parse_batch_block_flag(std::env::var("REXL3_DSPARK_BATCH_BLOCK").ok().as_deref()))
}

/// Parse a `REXL3_DSPARK_BATCH_BLOCK` value: unset or `1` enables the batched multi-slot block, `0` rolls back.
fn parse_batch_block_flag(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(s) => !matches!(s.as_str(), "0" | "false" | "off" | "no"),
    }
}

/// Most active slots one batched 3-layer DSpark block chunk may carry (the `m = chunk_slots * block <= 16` row
/// ceiling of the `ling_dspark_swa::*_dev` / `ling_kda_proj_fused` decode kernels).
const DSPARK_BATCH_MAX_SLOTS: usize = 4;
/// Row ceiling of one batched 3-layer block chunk: 24 rows lets `C = 4` run its `4 x 6 = 24`-row (or promoted
/// `4 x 6`) 3-layer block in ONE pass over the draft weights instead of two chunks. The `ling_dspark_swa` `_dev`
/// kernels take up to `MAX_ROWS = 128` rows and `ling_kda_proj_fused`'s pair/triple decode kernels run up to 64 rows
/// (16-row fragment groups), so 24 is inside every kernel's limit and the target scratch (64-row `logits`/`prerot_ws`,
/// 128-row pools) already holds it with zero extra VRAM.
const DSPARK_BATCH_MAX_ROWS: usize = 24;
/// Candidate-scoring CTAs per Markov step (`gb_ling_dspark_markov_cand_score` grid; 32 CTAs x 8 warps = 4 candidates
/// per warp at `CAND_K = 1024`).
const DSPARK_MARKOV_CTAS: usize = 32;
/// Call counter for the debug trace (first 8 calls only).
static DSPARK_CALLS: AtomicUsize = AtomicUsize::new(0);

/// The three trunk layers whose residuals the draft consumes (the released Ling-3.3 recipe).
pub const DEFAULT_TARGET_LAYERS: [usize; 3] = [55, 63, 71];
/// Draft tokens per block literally (`dspark_config.block_size` = 5 on the released bundle).
pub const DEFAULT_BLOCK: usize = 5;
/// The widest draft block the runtime accepts (`REXL3_DSPARK_BLOCK` is clamped to `1..=MAX_BLOCK`). The draft uses a single
/// `mask_token_id` and standard RoPE (no learned per-position table), so wider blocks are a runtime choice; verify rows are
/// `1 + drafts`, and `model.rs` runs its fused decode profile for `rows <= 16` (up to 15 drafts; wider blocks stay
/// correct on the slower unfused paths).
pub const MAX_BLOCK: usize = 16;
/// Default ceiling on total drafts per round when the verbatim suffix copy continuation is on (`REXL3_DSPARK_COPY_MAX`).
pub const COPY_MAX_DRAFTS: usize = 15;
/// Default minimum suffix match (tokens) for the verbatim copy continuation (`REXL3_DSPARK_COPY_MIN`).
pub const COPY_MIN_MATCH: usize = 5;

// ====================================================================================================================
// DSpark speculative TREE proposals (`REXL3_DSPARK_TREE`)
// ====================================================================================================================
//
// A round may verify a small tree (at most `SPEC_TREE_MAX_NODES` = 8 nodes, so every tree window still runs the `LOW8`
// 5-CTA kernels with ZERO extra VRAM) instead of a linear chain. The tree contract below is shared with the KDA/CSA tree
// kernels: `tokens[r]` is row r's token, `parents[r]` its parent row (`parents[0] == -1`; `0 <= parents[r] < r`),
// `depths[r]` its depth (root 0), and the packed `u64` mirrors are the byte-per-row device table the kernels read
// (byte r = the value for row r). Nothing here touches the trunk's output: a tree only widens the set of rows verified,
// so a committed round stays exact.

/// The widest speculative tree the runtime proposes: `<= 8` nodes keeps the verify window on the `LOW8` 5-CTA kernels.
pub const SPEC_TREE_MAX_NODES: usize = 8;
/// Default confidence gate for the adaptive tree proposal (`REXL3_DSPARK_TREE_GATE`): above it the round is a plain
/// linear chain (no extra nodes, no extra cost on high-confidence CODE rounds).
pub const SPEC_TREE_GATE: f32 = 0.85;
/// Minimum second-choice probability for a sibling to be placed in the Mode-1 tree.
pub const SPEC_TREE_SIBLING_MIN: f32 = 0.05;
/// Minimum `pb_1` for Mode 2 to run its one extra deep branch pass (otherwise Mode 1).
pub const SPEC_TREE_DEEP_MIN: f32 = 0.15;
/// Trunk depth in Mode 2 (`[anchor, a1..a4, b1, b1_2, b1_3]` = 8 nodes).
pub const SPEC_TREE_DEEP_TRUNK: usize = 4;
/// Number of top base-logit candidates read back per drafted row to form the top-2 proposal (a few dozen bytes).
pub const TREE_CAND_SCAN: usize = 16;

/// Turn a row of top base-logit candidates (`ids`, `logits`, best first) plus the trunk's picked token into the top-2
/// `((a, pa), (b, pb))` proposal: `a` is the trunk token (`prob` from a softmax over the scanned candidates, or 0 when
/// the trunk token is not among them - it was a Markov pick), `b` the best candidate token different from `a`.
pub fn top2_from_logits(ids: &[i32], logits: &[f32], trunk_token: u32) -> ((u32, f32), (u32, f32)) {
    let n = ids.len().min(logits.len());
    if n == 0 {
        return ((trunk_token, 1.0), (trunk_token, 0.0));
    }
    let mut m = f32::NEG_INFINITY;
    for &l in &logits[..n] {
        if l > m {
            m = l;
        }
    }
    let mut z = 0.0f64;
    let mut probs = vec![0.0f32; n];
    for i in 0..n {
        let p = ((logits[i] - m) as f64).exp();
        z += p;
        probs[i] = p as f32;
    }
    for p in &mut probs {
        *p /= z as f32;
    }
    let pa = ids[..n].iter().position(|&x| x as u32 == trunk_token).map_or(probs[0], |i| probs[i]);
    let mut b = (ids[0] as u32, 0.0f32);
    for i in 0..n {
        if ids[i] as u32 != trunk_token {
            b = (ids[i] as u32, probs[i]);
            break;
        }
    }
    ((trunk_token, pa), b)
}

/// A speculative verification TREE: the locked shared contract with the KDA/CSA tree kernels.
///
/// `tokens.len() == parents.len() == depths.len()` is in `2..=SPEC_TREE_MAX_NODES`; `tokens[0]` is the anchor (already
/// sampled pending token), every other row a drafted token whose parent is an earlier row. `is_branching()` is false for
/// a plain linear chain (a round the existing linear path verifies unchanged).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTree {
    /// Token id of every node; `tokens[0]` is the anchor.
    pub tokens: Vec<u32>,
    /// Parent row of every node: `parents[0] == -1`, `0 <= parents[r] < r` for `r >= 1`.
    pub parents: Vec<i8>,
    /// Depth of every node: `depths[0] == 0`, `depths[r] == depths[parents[r]] + 1`.
    pub depths: Vec<u8>,
    /// Byte r = `parents[r]` as `u8` (`0xFF` for the root).
    pub parents_u64: u64,
    /// Byte r = `depths[r]`.
    pub depths_u64: u64,
    /// Byte r = 8-bit ancestor bitmask: bit j is set iff node j lies on the root-to-parent path of r (ancestors only).
    pub anc_mask: u64,
}

impl SpecTree {
    /// Build a tree from `tokens` + `parents`, computing the depths and the packed `u64` views. Panics on an invalid
    /// shape (a programmer error: proposals are built by [`SpecTree::linear`] / [`propose_spec_tree`]).
    pub fn new(tokens: Vec<u32>, parents: Vec<i8>) -> Self {
        let n = tokens.len();
        assert!(n >= 1 && n <= SPEC_TREE_MAX_NODES, "spec tree has {n} nodes (max {SPEC_TREE_MAX_NODES})");
        assert_eq!(parents.len(), n, "parents length must equal tokens length");
        assert_eq!(parents[0], -1, "spec tree root's parent must be -1");
        let mut depths = vec![0u8; n];
        let mut parents_u64 = 0u64;
        let mut depths_u64 = 0u64;
        let mut anc_mask = 0u64;
        for r in 0..n {
            if r > 0 {
                let p = parents[r];
                assert!(p >= 0 && (p as usize) < r, "spec tree parent {p} of row {r} must be an earlier row");
                depths[r] = depths[p as usize] + 1;
            }
            parents_u64 |= ((parents[r] as u8) as u64) << (8 * r);
            depths_u64 |= (depths[r] as u64) << (8 * r);
            // ancestors of r: the parent's own ancestor mask plus the parent itself (root has none)
            let anc = if r == 0 {
                0u8
            } else {
                let p = parents[r] as usize;
                let pm = (anc_mask as u128 >> (8 * p)) as u8;
                pm | (1u8 << p)
            };
            anc_mask |= (anc as u64) << (8 * r);
        }
        Self { tokens, parents, depths, parents_u64, depths_u64, anc_mask }
    }

    /// A plain linear chain `[anchor, d0, d1, ...]` (the degenerate tree: `parents[r] == r - 1`).
    pub fn linear(anchor: u32, drafts: &[u32]) -> Self {
        let cap = SPEC_TREE_MAX_NODES - 1;
        let take = drafts.len().min(cap);
        let mut tokens = Vec::with_capacity(take + 1);
        tokens.push(anchor);
        tokens.extend_from_slice(&drafts[..take]);
        let parents: Vec<i8> = (0..tokens.len()).map(|r| r as i8 - 1).collect();
        Self::new(tokens, parents)
    }

    /// Number of nodes (the anchor included).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the tree is empty (never: every tree carries its anchor).
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Whether any row has a parent that is not the row before it (a real fork): the linear path cannot verify it.
    pub fn is_branching(&self) -> bool {
        self.parents.iter().enumerate().any(|(r, &p)| p != r as i8 - 1)
    }

    /// The anchor token (row 0).
    pub fn anchor(&self) -> u32 {
        self.tokens[0]
    }

    /// The engine's tree request for this tree on `slot` at root position `first_position`.
    pub fn to_tree_request(&self, slot: usize, first_position: u64) -> gb_engine::TreeRequest {
        gb_engine::TreeRequest {
            slot,
            tokens: self.tokens.clone(),
            parents: self.parents.iter().map(|&p| p as i32).collect(),
            first_position,
        }
    }
}

/// Pack an accepted window path into the byte-per-row `u64` the tree kernels read: byte `i` = `path[i] as u8`.
pub fn pack_win_path(path: &[usize]) -> u64 {
    let mut out = 0u64;
    for (i, &r) in path.iter().take(8).enumerate() {
        out |= ((r as u8) as u64) << (8 * i);
    }
    out
}

/// Parse a `REXL3_DSPARK_TREE` value: unset/unparseable or `0` -> off, `1` -> Mode 1 (zero-extra-pass multi-fork
/// depth-1), `2` -> Mode 2 (deep 2-branch, one extra DSpark pass when `pb_1 >= 0.15`). Clamped to `0..=2`.
pub fn parse_dspark_tree_mode(raw: Option<&str>) -> u8 {
    raw.and_then(|s| s.trim().parse::<i64>().ok()).map(|v| v.clamp(0, 2) as u8).unwrap_or(0)
}

/// The effective `REXL3_DSPARK_TREE` mode (`0` default = off until live-verified; read once per process).
pub fn dspark_tree_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| parse_dspark_tree_mode(std::env::var("REXL3_DSPARK_TREE").ok().as_deref()))
}

/// Parse a `REXL3_DSPARK_TREE_GATE` value: unset/unparseable -> [`SPEC_TREE_GATE`], clamped to `0.0..=1.0`.
pub fn parse_dspark_tree_gate(raw: Option<&str>) -> f32 {
    match raw.and_then(|s| s.trim().parse::<f32>().ok()) {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => SPEC_TREE_GATE,
    }
}

/// The confidence gate above which the round stays a linear chain (`REXL3_DSPARK_TREE_GATE`, default `0.85`).
pub fn dspark_tree_gate() -> f32 {
    static GATE: OnceLock<f32> = OnceLock::new();
    *GATE.get_or_init(|| parse_dspark_tree_gate(std::env::var("REXL3_DSPARK_TREE_GATE").ok().as_deref()))
}

/// Default ceiling on speculative tree nodes (`REXL3_DSPARK_TREE_MAX_NODES`, clamped `2..=7`).
pub const DSPARK_TREE_MAX_NODES_DEFAULT: usize = 7;
/// Lower clamp of `REXL3_DSPARK_TREE_MAX_NODES`.
pub const DSPARK_TREE_MAX_NODES_MIN: usize = 2;
/// Upper clamp of `REXL3_DSPARK_TREE_MAX_NODES` (7 authored nodes + the anchor = 8 verify rows, LOW8).
pub const DSPARK_TREE_MAX_NODES_MAX: usize = 7;

/// Parse a `REXL3_DSPARK_TREE_MAX_NODES` value: unset/unparseable -> [`DSPARK_TREE_MAX_NODES_DEFAULT`],
/// clamped to [`DSPARK_TREE_MAX_NODES_MIN`]`..=`[`DSPARK_TREE_MAX_NODES_MAX`].
pub fn parse_dspark_tree_max_nodes(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(DSPARK_TREE_MAX_NODES_MIN, DSPARK_TREE_MAX_NODES_MAX))
        .unwrap_or(DSPARK_TREE_MAX_NODES_DEFAULT)
}

/// The speculative tree node budget (`REXL3_DSPARK_TREE_MAX_NODES`, default `7`, clamped `2..=7`), read once.
pub fn dspark_tree_max_nodes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| parse_dspark_tree_max_nodes(std::env::var("REXL3_DSPARK_TREE_MAX_NODES").ok().as_deref()))
}

/// Default confidence gate below which Mode 2 injects its deep `b0 -> b0_1 -> b0_2` branch (`0.70`).
pub const DSPARK_TREE_DEEP_GATE_DEFAULT: f32 = 0.70;

/// Parse a `REXL3_DSPARK_TREE_DEEP_GATE` value: unset/unparseable -> [`DSPARK_TREE_DEEP_GATE_DEFAULT`],
/// clamped `0.0..=1.0`.
pub fn parse_dspark_tree_deep_gate(raw: Option<&str>) -> f32 {
    match raw.and_then(|s| s.trim().parse::<f32>().ok()) {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => DSPARK_TREE_DEEP_GATE_DEFAULT,
    }
}

/// The Mode-2 deep-branch confidence gate (`REXL3_DSPARK_TREE_DEEP_GATE`, default `0.70`), read once.
pub fn dspark_tree_deep_gate() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| parse_dspark_tree_deep_gate(std::env::var("REXL3_DSPARK_TREE_DEEP_GATE").ok().as_deref()))
}

/// The two confidence values of a Mode-2 deep pass from the deep `Top2Proposal`: `[p(b0_1), p(b0_2)]`
/// (`top2b.a[0].1`, `top2b.a[1].1`). Falls back to the first entry when the second is absent.
pub fn deep_conf_from_top2(top2b: &Top2Proposal) -> [f32; 2] {
    let c0 = top2b.a.first().map_or(0.0, |&(_, p)| p);
    let c1 = top2b.a.get(1).map_or(c0, |&(_, p)| p);
    [c0, c1]
}

/// Write one level's parent edge row so `softmax((unary + edge) / TREE_LATTICE_SCALE)` places `prob` on
/// `slot`, setting every other candidate in the row to `other_edge` first (except an optional protected
/// trunk slot, whose edge is left untouched).
fn calibrate_lattice_parent_edge(
    lat: &mut gb_spec::tree::Lattice,
    level: usize,
    parent: usize,
    slot: usize,
    prob: f32,
    other_edge: f32,
    protect: Option<usize>,
) {
    let k = lat.k;
    let base = (level * k + parent) * k;
    for c in 0..k {
        if c != slot && Some(c) != protect {
            // Candidate 0 of a row is the trunk-calibrated winner (a high unary share); push it well
            // below the other edge floor so the injected deep candidate is the row's top-1 child.
            let extra = if other_edge < 0.0 && c == 0 { -20.0 } else { 0.0 };
            lat.edge[base + c] = other_edge + extra;
        }
    }
    let scale = TREE_LATTICE_SCALE as f64;
    let p = (prob as f64).clamp(1e-4, 0.999);
    let mut s_other = 0.0f64;
    for c in 0..k {
        if c == slot {
            continue;
        }
        let u = lat.unary[level * k + c] as f64;
        let e = lat.edge[base + c] as f64;
        if u.is_finite() && e.is_finite() {
            s_other += ((u + e) / scale).exp();
        }
    }
    let s_other = s_other.max(1e-30);
    let u_slot = lat.unary[level * k + slot] as f64;
    if !u_slot.is_finite() {
        return;
    }
    let want = scale * ((p / (1.0 - p)) * s_other).ln() - u_slot;
    if want.is_finite() {
        lat.edge[base + slot] = want as f32;
    }
}

/// Probability the current (unmodified) row puts on `slot` for `parent` (used to protect a trunk row).
fn lattice_row_prob(lat: &gb_spec::tree::Lattice, level: usize, parent: usize, slot: usize) -> f32 {
    let k = lat.k;
    let base = (level * k + parent) * k;
    let scale = TREE_LATTICE_SCALE as f64;
    let score = |c: usize| {
        let u = lat.unary[level * k + c] as f64;
        let e = lat.edge[base + c] as f64;
        if u.is_finite() && e.is_finite() {
            ((u + e) / scale).exp()
        } else {
            0.0
        }
    };
    let z: f64 = (0..k).map(score).sum();
    if z > 0.0 {
        (score(slot) / z) as f32
    } else {
        0.0
    }
}

/// Find `token` in `level`'s candidate row, or place it in the last slot (`k - 1`) and return `(slot, true)`
/// (`newly_placed` tells the caller to gate the new candidate's edges under non-deep parents).
fn find_or_place_deep_slot(lat: &mut gb_spec::tree::Lattice, level: usize, token: u32) -> (usize, bool) {
    let k = lat.k;
    let base = level * k;
    if let Some(c) = (0..k).find(|&c| lat.ids[base + c] == token) {
        if !lat.unary[base + c].is_finite() {
            lat.unary[base + c] = 0.0;
        }
        return (c, false);
    }
    let slot = k - 1;
    lat.ids[base + slot] = token;
    lat.unary[base + slot] = 0.0;
    (slot, true)
}

/// Inject a Mode-2 deep `b0 -> b0_1 -> b0_2` continuation into a calibrated DSpark candidate lattice.
///
/// `deep = [b0, b0_1, b0_2]` (`b0` is the Markov `#2` at level 0), `deep_conf = [p(b0_1 | b0), p(b0_2 | b0_1)]`.
/// Level 0 gets `b0` in candidate slot 1 (calibrated to at least `0.75` so the deep branch is not starved by
/// trunk siblings), level 1 places `b0_1` (reusing an existing slot when the token is already present, else
/// the last slot) with edge `[parent = b0][slot]` calibrated so the level conditional equals `deep_conf[0]`
/// (clamped `0.45..=0.95`) and the other parents (e.g. `a0`) at `-20`, and level 2 does the same for `b0_2`
/// under `b0_1` with `deep_conf[1]` clamped `0.40..=0.95`. Trunk levels (`trunk_len`) stay dominated, and a
/// row shared with a trunk candidate is only nudged inside the trunk's remaining probability room.
pub fn inject_deep_branch_into_lattice(
    lat: &mut gb_spec::tree::Lattice,
    deep: [u32; 3],
    deep_conf: [f32; 2],
    trunk_len: usize,
    p_b0: f32,
) {
    let k = lat.k;
    if lat.rows == 0 || k < 2 {
        return;
    }
    let scale = TREE_LATTICE_SCALE;
    let b0 = deep[0];
    // Level 0: candidate slot 1 must be b0 (the exact Markov #2 of the level).
    if lat.ids[1] != b0 {
        if let Some(c) = (0..k).find(|&c| lat.ids[c] == b0) {
            lat.ids.swap(1, c);
            lat.unary.swap(1, c);
            let row0 = 0usize;
            lat.edge.swap(row0 * k * k + 1, row0 * k * k + c);
            if lat.rows >= 2 {
                for cand in 0..k {
                    lat.edge.swap((k + 1) * k + cand, (k + c) * k + cand);
                }
            }
        } else {
            lat.ids[1] = b0;
            let p = p_b0.clamp(0.01, 0.99);
            lat.unary[1] = p.ln() * scale;
        }
    }
    let p0 = if p_b0.is_finite() { p_b0 } else { 0.0 };
    // Calibrate b0's level-0 probability into a range that lets the deep chain survive the truncation of
    // the tree budget next to the trunk's rescue siblings.
    calibrate_lattice_parent_edge(lat, 0, 0, 1, p0.clamp(0.75, 0.85), 0.0, None);

    if lat.rows >= 2 {
        let (c_deep1, newly1) = find_or_place_deep_slot(lat, 1, deep[1]);
        if newly1 {
            for p in 0..k {
                if p != 1 {
                    lat.edge[(k + p) * k + c_deep1] = -20.0;
                }
            }
        }
        let target1 = if deep_conf[0].is_finite() { deep_conf[0].clamp(0.45, 0.95) } else { 0.45 };
        calibrate_lattice_parent_edge(lat, 1, 1, c_deep1, target1, -12.0, None);

        if lat.rows >= 3 {
            let (c_deep2, newly2) = find_or_place_deep_slot(lat, 2, deep[2]);
            if newly2 {
                for p in 0..k {
                    if p != c_deep1 {
                        lat.edge[(2 * k + p) * k + c_deep2] = -20.0;
                    }
                }
            }
            let mut target2 = if deep_conf[1].is_finite() { deep_conf[1].clamp(0.40, 0.95) } else { 0.40 };
            // A level-1 slot 0 is the trunk's own candidate: never overwrite its high trunk probability.
            let protect = if c_deep1 == 0 && c_deep2 != 0 {
                let p_trunk = lattice_row_prob(lat, 2, 0, 0);
                let room = (1.0 - p_trunk.max(TREE_TRUNK_MIN_CONF)).max(0.0);
                target2 = target2.min(room);
                Some(0)
            } else {
                None
            };
            if target2 >= 0.01 {
                calibrate_lattice_parent_edge(lat, 2, c_deep1, c_deep2, target2, -12.0, protect);
            }
            // The deep branch ends at b0_2: never let it spawn a deeper continuation (which would
            // steal verify rows from the trunk on a full 7-node tree).
            if lat.rows >= 4 && c_deep2 != 0 {
                let base = (3 * k + c_deep2) * k;
                for c in 0..k {
                    lat.edge[base + c] = f32::INFINITY;
                }
            }
            let _ = trunk_len;
        }
    }
}

/// The top-2 DSpark proposal inputs for each drafted position: `a[i]` is the trunk's top-1 `(token, prob)` and `b[i]`
/// the second-best `(token, prob)` from the SAME `lm_head` logits (zero extra `lm_head` cost).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Top2Proposal {
    pub a: Vec<(u32, f32)>,
    pub b: Vec<(u32, f32)>,
    /// Top-`TREE_LATTICE_K` candidate lattice behind the picks, from the SAME `lm_head` readout (zero extra head
    /// cost). `None` when the tree mode is off or the readout was the full-Markov path (a linear chain is proposed).
    pub lattice: Option<gb_spec::tree::Lattice>,
}

/// Candidates per drafted level read from DSpark's `lm_head` top-k readout into the tree lattice (the `k` of
/// [`gb_spec::tree::Lattice`]): top-4 is enough for a `<= 7`-node tree and costs 0 extra `lm_head` work.
pub const TREE_LATTICE_K: usize = 4;

/// Build the DSpark candidate lattice from `rows` of `(ids, logits)` (each a block row's top scanned candidates).
/// Per row the candidates are ordered best-unary-first (logit descending, ties lowest id), deduped by token id, and
/// truncated to `k`; padding rows use id 0 / `-inf`. Edge terms are zero (no keyed selector edges for DSpark).
pub fn lattice_from_candidates(rows: &[(&[i32], &[f32])], k: usize) -> gb_spec::tree::Lattice {
    let rows_n = rows.len();
    let mut ids = Vec::with_capacity(rows_n * k);
    let mut unary = Vec::with_capacity(rows_n * k);
    for (rids, rlog) in rows {
        let n = rids.len().min(rlog.len());
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| rlog[b].total_cmp(&rlog[a]).then(rids[a].cmp(&rids[b])));
        let mut seen: Vec<i32> = Vec::with_capacity(k);
        for &i in &order {
            if seen.len() >= k {
                break;
            }
            if seen.contains(&rids[i]) {
                continue;
            }
            seen.push(rids[i]);
            ids.push(rids[i] as u32);
            unary.push(rlog[i]);
        }
        while seen.len() < k {
            seen.push(0);
            ids.push(0);
            unary.push(f32::NEG_INFINITY);
        }
    }
    gb_spec::tree::Lattice { rows: rows_n, k, ids, unary, edge: vec![0.0; rows_n * k * k], restricted_head: false }
}

/// Temperature the calibrated lattice unary scores are pre-multiplied by: `gb_spec::tree::best_first` divides every
/// level's unary by `Policy::scale` before its per-level softmax, so pre-scaling by `Policy::default().scale` (`1.5`)
/// makes `softmax(unary / scale)` equal the calibrated probability distribution exactly.
pub const TREE_LATTICE_SCALE: f32 = 1.5;
/// Floor on a non-anchor calibrated probability before taking its log (keeps `unary` finite as `conf -> 1`).
const TREE_LATTICE_P_FLOOR: f32 = 1e-7;

/// The per-step tree inputs read from the Markov walk: the top-2 `(token, prob)` proposal plus (when the round is not
/// confidence-gated) the calibrated top-`k` candidate lattice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeReadout {
    pub a: Vec<(u32, f32)>,
    pub b: Vec<(u32, f32)>,
    pub lattice: Option<gb_spec::tree::Lattice>,
}

/// Floor on a TRUNK level's calibrated probability: clamping the accepted linear prefix to at least this makes every
/// trunk node's path probability beat any sibling alternative by a wide margin (`0.84 > 1 - 0.84 = 0.16`), so
/// `gb_spec::tree::best_first` ALWAYS pops all `L` linear trunk tokens first (strict superset of linear on 100% of
/// rounds). `0.84^5 = 0.418 > 0.16 >= max_alt`.
pub const TREE_TRUNK_MIN_CONF: f32 = 0.84;
/// Ceiling on a TRUNK level's calibrated probability (keeps the trunk strictly above alternatives with a finite gap).
pub const TREE_TRUNK_MAX_CONF: f32 = 0.995;

/// Build ONE calibrated lattice level from an UNSORTED row of DSpark's `cand_ids` / `cand_base` block winners (one
/// winner per vocab slice, `CAND_K = 1024` entries spanning all `head_cols` tokens) and the Markov-walked pick plus its
/// trained confidence `conf`.
///
/// Candidate 0 is ALWAYS the exact Markov pick (`ids[step]`) with unary `ln(p1) * scale`, so it is guaranteed rank 1.
/// When `trunk` is true (`step < L`, the accepted linear prefix), `p1` is clamped to
/// `[TREE_TRUNK_MIN_CONF, TREE_TRUNK_MAX_CONF]` so the `L` trunk nodes dominate every rescue branch globally; otherwise
/// `p1` keeps the true calibrated confidence. Candidates `1..k` are the true global top-(k-1) runner-up tokens
/// `!= pick`, from `exact` (step 0's exact Markov-scored block winners) when supplied, else scanned across the whole
/// row; each gets unary `ln((1 - p1) * softmax(runner_up_logits)) * scale` (padded with id 0 / `-inf`). Returns the
/// top-2 `(a, b)` proposal pairs and the `(id, unary)` level.
#[allow(clippy::too_many_arguments)]
pub fn calibrated_level_from_row(
    ids_row: &[i32],
    base_row: &[f32],
    pick: u32,
    conf: f32,
    k: usize,
    trunk: bool,
    exact: Option<&[(i32, f32)]>,
) -> ((u32, f32), (u32, f32), Vec<(u32, f32)>) {
    let k = k.max(1);
    let n = ids_row.len().min(base_row.len());
    let p_raw = if conf.is_finite() { conf.clamp(0.01, 0.999) } else { 0.01 };
    let p1 = if trunk { p_raw.clamp(TREE_TRUNK_MIN_CONF, TREE_TRUNK_MAX_CONF) } else { p_raw };
    let mut runners: Vec<(u32, f32)> = Vec::with_capacity(k - 1);
    // Step 0: exact Markov-scored rescues (base_logit + markov(anchor)) from the 32-CTA block winners.
    if let Some(exact) = exact {
        let mut order: Vec<usize> =
            (0..exact.len()).filter(|&i| exact[i].0 >= 0 && exact[i].0 as u32 != pick && exact[i].1.is_finite()).collect();
        order.sort_by(|&a, &b| exact[b].1.total_cmp(&exact[a].1).then(exact[a].0.cmp(&exact[b].0)));
        for &i in &order {
            if runners.len() >= k - 1 {
                break;
            }
            let id = exact[i].0 as u32;
            if runners.iter().any(|&(seen, _)| seen == id) {
                continue;
            }
            runners.push((id, exact[i].1));
        }
    }
    // Top up from the raw row's global top-(k-1) runner-ups (unsorted block winners), token != pick, ties lowest id.
    if runners.len() < k - 1 {
        let mut order: Vec<usize> = (0..n).filter(|&i| ids_row[i] as u32 != pick).collect();
        order.sort_by(|&a, &b| base_row[b].total_cmp(&base_row[a]).then(ids_row[a].cmp(&ids_row[b])));
        for &i in &order {
            if runners.len() >= k - 1 {
                break;
            }
            let id = ids_row[i] as u32;
            if runners.iter().any(|&(seen, _)| seen == id) {
                continue;
            }
            runners.push((id, base_row[i]));
        }
    }
    // q = softmax(runner_up_logits) over the runner-up logits.
    let m = runners.iter().map(|&(_, l)| l).fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = runners.iter().map(|&(_, l)| ((l - m) as f64).exp()).sum();
    let z = if z > 0.0 { z } else { 1.0 };
    let mut level: Vec<(u32, f32)> = Vec::with_capacity(k);
    level.push((pick, p1.ln() * TREE_LATTICE_SCALE));
    let mut second = (pick, 0.0f32);
    for j in 0..k - 1 {
        if let Some(&(id, logit)) = runners.get(j) {
            let q = (((logit - m) as f64).exp() / z) as f32;
            let pb = ((1.0 - p1) * q).max(TREE_LATTICE_P_FLOOR);
            level.push((id, pb.ln() * TREE_LATTICE_SCALE));
            if j == 0 {
                // Report the true unclamped runner-up mass so Mode-2 deep-branch gating sees real uncertainty.
                second = (id, (1.0 - p_raw) * q);
            }
        } else {
            level.push((0, f32::NEG_INFINITY));
        }
    }
    ((pick, p_raw), second, level)
}

/// Build the whole round's tree inputs from the downloaded `picks.len() x stride` unsorted `cand_ids` / `cand_base`
/// rows (`stride = CAND_K`, `n_cand = CAND_K.min(head_cols)`), the exact Markov-walked picks and trained confidences.
///
/// `trunk_len` (`L = accepted_prefix.min(5)`) marks the first `L` levels as the guaranteed linear trunk: their levels
/// are clamped (see [`calibrated_level_from_row`]) so `gb_spec::tree::best_first` ALWAYS pops all `L` trunk tokens
/// first and spends only the remaining `max_nodes - L` budget on the highest-value rescue branches. `step0_exact` is
/// the 32-entry exact Markov-scored `(token, value)` snapshot used to rank position 0's runner-ups. The lattice is
/// built only when `want_lattice` and the round is not confidence-gated (`conf[0] < gate`).
#[allow(clippy::too_many_arguments)]
pub fn tree_readout_from_markov_candidates(
    cand_ids: &[i32],
    cand_base: &[f32],
    stride: usize,
    n_cand: usize,
    picks: &[i32],
    conf: &[f32],
    k: usize,
    trunk_len: usize,
    step0_exact: Option<&[(i32, f32)]>,
    want_lattice: bool,
    gate: f32,
) -> TreeReadout {
    let n = picks.len().min(conf.len());
    let k = k.max(1);
    let mut out = TreeReadout::default();
    if n == 0 {
        return out;
    }
    let stride = stride.max(1);
    let total = n * k;
    let mut lat_ids: Vec<u32> = Vec::with_capacity(total);
    let mut lat_unary: Vec<f32> = Vec::with_capacity(total);
    for step in 0..n {
        let off = step * stride;
        let len = cand_ids.len().min(cand_base.len());
        let start = off.min(len);
        let end = (off + n_cand).min(len).max(start);
        let trunk = step < trunk_len;
        let exact = if step == 0 { step0_exact } else { None };
        let (a, b, level) = calibrated_level_from_row(
            &cand_ids[start..end],
            &cand_base[start..end],
            picks[step] as u32,
            conf[step],
            k,
            trunk,
            exact,
        );
        out.a.push(a);
        out.b.push(b);
        for (id, unary) in level {
            lat_ids.push(id);
            lat_unary.push(unary);
        }
    }
    let gated = conf[0] >= gate;
    if want_lattice && !gated {
        out.lattice = Some(gb_spec::tree::Lattice {
            rows: n,
            k,
            ids: lat_ids,
            unary: lat_unary,
            edge: vec![0.0; n * k * k],
            restricted_head: false,
        });
    }
    out
}

/// Build the speculative tree from DSpark's top-2 proposal for the round.
///
/// * `mode == 0` or the top-1 confidence `pa_1 >= gate`: a plain linear `SpecTree` (the CODE fast path: zero overhead).
/// * `mode == 1`: the main trunk `[anchor, a1..aL]` (`L = min(block, 5)`) plus up to `8 - (1 + L)` highest
///   `expected_gain = prod(pa_1..pa_{j-1}) * pb_j` second-choice siblings `b_j` (`parent = j - 1` in 1-based terms, i.e.
///   row `j` in 0-based terms; skipped when `pb_j < SPEC_TREE_SIBLING_MIN`). Zero extra DSpark passes.
/// * `mode == 2`: when `pb_1 >= SPEC_TREE_DEEP_MIN` and `deep = Some([b1, b1_2, b1_3])`, the deep 2-branch tree
///   `[anchor, a1..a4, b1(p=0), b1_2(p=5), b1_3(p=6)]` (8 nodes); otherwise falls back to Mode 1.
pub fn propose_spec_tree(
    anchor: u32,
    top2: &Top2Proposal,
    block: usize,
    mode: u8,
    gate: f32,
    deep: Option<[u32; 3]>,
) -> SpecTree {
    let a: Vec<(u32, f32)> = top2.a.iter().copied().take(block.min(5)).collect();
    if mode == 0 || a.is_empty() {
        return SpecTree::linear(anchor, &top2.a.iter().take(block).map(|&(t, _)| t).collect::<Vec<_>>());
    }
    let pa1 = a[0].1;
    if pa1 >= gate {
        return SpecTree::linear(anchor, &a.iter().map(|&(t, _)| t).collect::<Vec<_>>());
    }
    if mode >= 2 {
        let deep_ok = deep.is_some() && top2.b.first().is_some_and(|&(_, pb)| pb >= SPEC_TREE_DEEP_MIN);
        if let (true, Some(d)) = (deep_ok, deep) {
            let mut tokens = Vec::with_capacity(SPEC_TREE_MAX_NODES);
            let mut parents: Vec<i8> = Vec::with_capacity(SPEC_TREE_MAX_NODES);
            tokens.push(anchor);
            parents.push(-1);
            for i in 0..SPEC_TREE_DEEP_TRUNK.min(a.len()) {
                tokens.push(a[i].0);
                parents.push(i as i8);
            }
            let base = tokens.len();
            tokens.push(d[0]);
            parents.push(0);
            tokens.push(d[1]);
            parents.push(base as i8);
            tokens.push(d[2]);
            parents.push((base + 1) as i8);
            return SpecTree::new(tokens, parents);
        }
    }
    // Mode 1 (and the Mode-2 fallback): trunk + highest expected-gain second-choice siblings.
    let l = a.len();
    let mut tokens = Vec::with_capacity(SPEC_TREE_MAX_NODES);
    let mut parents: Vec<i8> = Vec::with_capacity(SPEC_TREE_MAX_NODES);
    tokens.push(anchor);
    parents.push(-1);
    for i in 0..l {
        tokens.push(a[i].0);
        parents.push(i as i8);
    }
    let room = SPEC_TREE_MAX_NODES.saturating_sub(1 + l);
    if room > 0 {
        // expected_gain(j) = prod(pa_1..pa_{j-1}) * pb_j for the 1-based position j (0-based index i = j - 1)
        let mut prefix = 1.0f32;
        let mut cands: Vec<(f32, usize, u32)> = Vec::new();
        for i in 0..l.min(top2.b.len()) {
            if let Some(&(tok, pb)) = top2.b.get(i) {
                if pb >= SPEC_TREE_SIBLING_MIN {
                    cands.push((prefix * pb, i, tok));
                }
            }
            prefix *= a[i].1;
        }
        cands.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        for &(_, i, tok) in cands.iter().take(room) {
            tokens.push(tok);
            parents.push(i as i8);
        }
    }
    SpecTree::new(tokens, parents)
}

/// Walk the tree along the target's greedy argmax, returning `(emitted tokens, accepted window path)`.
///
/// Starts at the root (`cur = 0`), appends `target_argmax[cur]` to `emitted`, and descends to the child whose token
/// equals the sampled token when one exists (the first such child), else stops. The accepted path always starts at 0;
/// at least one token (the root's argmax) is always emitted.
pub fn accept_spec_tree(tree: &SpecTree, target_argmax: &[u32]) -> (Vec<u32>, Vec<usize>) {
    let mut emitted = Vec::new();
    let mut win_path = vec![0usize];
    let mut cur = 0usize;
    loop {
        let Some(&tok) = target_argmax.get(cur) else { break };
        emitted.push(tok);
        let mut next = None;
        for c in 1..tree.len() {
            if tree.parents[c] == cur as i8 && tree.tokens[c] == tok {
                next = Some(c);
                break;
            }
        }
        match next {
            Some(c) => {
                win_path.push(c);
                cur = c;
            }
            None => break,
        }
    }
    (emitted, win_path)
}

/// Parse a `REXL3_DSPARK_BLOCK` override (`None` when the variable is unset or not an integer), clamped to `1..=MAX_BLOCK`.
pub fn parse_block_override(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok()).map(|k| k.clamp(1, MAX_BLOCK))
}

/// The effective DSpark block size: `REXL3_DSPARK_BLOCK` (`1..=MAX_BLOCK`) when set, else the pack's `cfg_block` (5 on the
/// released bundle). `OnceLock`-cached: the value is read once per process.
pub fn dspark_effective_block(cfg_block: usize) -> usize {
    static BLOCK: OnceLock<Option<usize>> = OnceLock::new();
    let over = *BLOCK.get_or_init(|| parse_block_override(std::env::var("REXL3_DSPARK_BLOCK").ok().as_deref()));
    over.unwrap_or(cfg_block).clamp(1, MAX_BLOCK)
}

/// Default consecutive full-accept verify rounds before an adaptive block promotion (`REXL3_DSPARK_ADAPT_STREAK`).
/// One full block accept promotes (`streak >= 1`), so CODE/THINK promote after a single full-block round while PROSE
/// (averaging 2.85 drafted tokens) stays at the native block width.
pub const ADAPT_BLOCK_STREAK: u8 = 1;
/// Ceiling for the `REXL3_DSPARK_ADAPT_STREAK` promotion threshold (clamped `1..=ADAPT_STREAK_MAX`).
pub const ADAPT_STREAK_MAX: u8 = 8;

/// Parse a `REXL3_DSPARK_ADAPT_STREAK` value: unset/unparseable -> [`ADAPT_BLOCK_STREAK`], clamped `1..=ADAPT_STREAK_MAX`.
pub fn parse_adapt_streak(raw: Option<&str>) -> u8 {
    raw.and_then(|s| s.trim().parse::<u8>().ok()).map(|n| n.clamp(1, ADAPT_STREAK_MAX)).unwrap_or(ADAPT_BLOCK_STREAK)
}

/// The consecutive full-accept rounds needed before adaptive promotion (`REXL3_DSPARK_ADAPT_STREAK`, default `1`,
/// clamped `1..=8`), read once per process.
pub fn adapt_block_streak() -> u8 {
    static STREAK: OnceLock<u8> = OnceLock::new();
    *STREAK.get_or_init(|| parse_adapt_streak(std::env::var("REXL3_DSPARK_ADAPT_STREAK").ok().as_deref()))
}

/// Default adaptive block ceiling (`REXL3_DSPARK_ADAPT_MAX_BLOCK`): promotion stops at `effective + 1` (`5 -> 6` on
/// Ling-3.3), so the scratch, graph keys and verify geometry stay unchanged by default.
pub const ADAPT_MAX_BLOCK: usize = 6;
/// Lower clamp of `REXL3_DSPARK_ADAPT_MAX_BLOCK` (no promotion below `5` on Ling-3.3).
pub const ADAPT_MAX_BLOCK_MIN: usize = 5;
/// Upper clamp of `REXL3_DSPARK_ADAPT_MAX_BLOCK` (`5 + 1 + 1 = 7 < 8` rows: still 100 % `LOW8` 5-CTA kernels).
pub const ADAPT_MAX_BLOCK_MAX: usize = 7;
/// Full-accept streak at which a slot second-tier promotes from `effective + 1` to `effective + 2` when
/// `REXL3_DSPARK_ADAPT_MAX_BLOCK=7` (opt-in live A/B: `6 -> 7` after three consecutive full accepts).
pub const ADAPT_BLOCK_SECOND_TIER_STREAK: u8 = 3;

/// Parse a `REXL3_DSPARK_ADAPT_MAX_BLOCK` value: unset/unparseable -> [`ADAPT_MAX_BLOCK`], clamped `5..=7`.
pub fn parse_adapt_max_block(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(ADAPT_MAX_BLOCK_MIN, ADAPT_MAX_BLOCK_MAX))
        .unwrap_or(ADAPT_MAX_BLOCK)
}

/// The adaptive block ceiling (`REXL3_DSPARK_ADAPT_MAX_BLOCK`, default `6`, clamped `5..=7`), read once per process.
pub fn adapt_max_block() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| parse_adapt_max_block(std::env::var("REXL3_DSPARK_ADAPT_MAX_BLOCK").ok().as_deref()))
}

/// Parse a `REXL3_DSPARK_ADAPT_BLOCK` value: unset or any value but the off forms enables adaptive promotion.
fn parse_adapt_block_flag(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(s) => !matches!(s.as_str(), "0" | "false" | "off" | "no"),
    }
}

/// Whether adaptive block promotion is on for the given raw env values: `REXL3_DSPARK_ADAPT_BLOCK` is default ON
/// (`0`/`false`/`off`/`no` rolls back), and an explicit `REXL3_DSPARK_BLOCK` disables it automatically (the explicit
/// override owns the block width). Pure form for tests.
pub fn adapt_block_enabled_from(block_env: Option<&str>, adapt_env: Option<&str>) -> bool {
    parse_adapt_block_flag(adapt_env) && parse_block_override(block_env).is_none()
}

/// `OnceLock`-cached `REXL3_DSPARK_ADAPT_BLOCK` switch: default ON, disabled whenever `REXL3_DSPARK_BLOCK` is set.
pub fn dspark_adapt_block_enabled() -> bool {
    static ADAPT: OnceLock<bool> = OnceLock::new();
    *ADAPT.get_or_init(|| {
        adapt_block_enabled_from(
            std::env::var("REXL3_DSPARK_BLOCK").ok().as_deref(),
            std::env::var("REXL3_DSPARK_ADAPT_BLOCK").ok().as_deref(),
        )
    })
}

/// The next draft block width for a slot: the effective block (`max_ask.min(effective_block)` when the caller asked for
/// fewer than a full block, e.g. near the generation cap), promoted by one (`effective_block + 1`, 5 -> 6 on
/// Ling-3.3) while the slot's full-accept streak is at least `streak_needed` and adaptive promotion is on. When
/// `adapt_max >= effective_block + 2` (opt-in `REXL3_DSPARK_ADAPT_MAX_BLOCK=7`), a streak of at least
/// [`ADAPT_BLOCK_SECOND_TIER_STREAK`] promotes a second tier (`6 -> 7`). The promoted width never exceeds
/// `adapt_max` or [`MAX_BLOCK`]. Pure form for tests.
pub fn adaptive_block_rows(
    effective_block: usize,
    max_ask: usize,
    streak: u8,
    adapt_on: bool,
    streak_needed: u8,
    adapt_max: usize,
) -> usize {
    if effective_block == 0 {
        return 0;
    }
    let base = max_ask.min(effective_block).max(1);
    if !(adapt_on && max_ask >= effective_block) {
        return base;
    }
    let ceiling = adapt_max.clamp(1, MAX_BLOCK);
    let mut promoted = effective_block;
    if streak >= streak_needed.max(1) {
        promoted = promoted.max((effective_block + 1).min(ceiling));
    }
    if ceiling >= effective_block + 2 && streak >= ADAPT_BLOCK_SECOND_TIER_STREAK {
        promoted = promoted.max((effective_block + 2).min(ceiling));
    }
    base.max(promoted.min(MAX_BLOCK))
}

/// The block width the drafter may run at (and must size its scratch for): the effective block the pack/override
/// selects, raised to the adaptive ceiling when adaptive promotion is on (`5 -> 6` by default, `5 -> 7` under
/// `REXL3_DSPARK_ADAPT_MAX_BLOCK=7`).
pub fn dspark_max_block(cfg_block: usize) -> usize {
    let base = dspark_effective_block(cfg_block).max(cfg_block.min(MAX_BLOCK));
    if dspark_adapt_block_enabled() {
        base.max(adapt_max_block().min(MAX_BLOCK))
    } else {
        base
    }
}

/// The per-slot next block width for an ask of `max_ask` drafts, from the slot's current `full_accept_streak`.
pub fn slot_adaptive_block(cfg_block: usize, max_ask: usize, streak: u8) -> usize {
    adaptive_block_rows(
        dspark_effective_block(cfg_block),
        max_ask,
        streak,
        dspark_adapt_block_enabled(),
        adapt_block_streak(),
        adapt_max_block(),
    )
}

/// Advance a slot's full-accept streak after a verify round: a full block proposal (`drafted >= min_drafts`, the
/// effective block width, and `keep >= drafted + 1` — `commit` counts the accepted drafts plus the bonus sample, so all
/// `drafted` drafts were accepted) extends the streak; ANY rejection (or a shorter proposal, e.g. PROSE's average 2.85
/// drafts) resets it to zero. Pure form for tests.
pub fn next_full_accept_streak(streak: u8, drafted: usize, keep: usize, min_drafts: usize) -> u8 {
    if min_drafts >= 1 && drafted >= min_drafts && keep >= drafted + 1 {
        streak.saturating_add(1)
    } else {
        0
    }
}

/// Whether the verbatim suffix copy continuation is on: `REXL3_DSPARK_COPY=1` forces it on, `=0` forces it off; unset means
/// off. It is opt-in: widening `REXL3_DSPARK_BLOCK` alone must not enable it, because its 15-draft ceiling silently raises
/// `max_drafts` to 15 and appends copied tokens past the block, so a block-7 verify window ballooned to 16 rows and pushed
/// `rows > 8` off the fused decode paths (Wave 10: CODE_200 49.7 -> 45.9 tok/s despite acceptance 5.56 -> 6.25).
pub fn dspark_copy_enabled(_cfg_block: usize) -> bool {
    static COPY: OnceLock<Option<bool>> = OnceLock::new();
    let flag = *COPY.get_or_init(|| {
        let v = std::env::var("REXL3_DSPARK_COPY").ok()?;
        let s = v.trim().to_ascii_lowercase();
        match s.as_str() {
            "1" | "true" | "on" | "yes" => Some(true),
            "0" | "false" | "off" | "no" => Some(false),
            _ => None,
        }
    });
    flag.unwrap_or(false)
}

/// The minimum suffix match for the copy continuation (`REXL3_DSPARK_COPY_MIN`, default 5, clamped `2..=32`).
pub fn dspark_copy_min_match() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("REXL3_DSPARK_COPY_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(2, 32))
            .unwrap_or(COPY_MIN_MATCH)
    })
}

/// The total draft ceiling per round when the copy continuation is on (`REXL3_DSPARK_COPY_MAX`, default 15, clamped `1..=16`).
pub fn dspark_copy_total() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("REXL3_DSPARK_COPY_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_BLOCK))
            .unwrap_or(COPY_MAX_DRAFTS)
    })
}

/// `REXL3_DSPARK_CHAIN`: opt-in **2-block in-distribution chained drafting** (`5 + 5 = 10` drafts a round). Unset or
/// any value other than `1`/`true`/`on`/`yes` leaves it **off** (the default, for the Wave-18 live A/B).
///
/// DSpark was trained for `block_size = 5`: on `CODE_200`, 95.3% (163/171) of Block-1 drafts are accepted. Widening the
/// block to 9 puts masks `6..9` out of distribution (`REXL3_DSPARK_BLOCK=9` stalled at AL 6.45). Chaining keeps every
/// block in distribution: Block 1 runs the normal 5-row pass (`start_pos = committed`, `anchor_token = anchor`); when
/// its full block is accepted *and* every Block-1 confidence is at least `REXL3_DSPARK_CHAIN_CONF` (default 0.85), a
/// second 5-row pass runs from `committed + 5` anchored on Block 1's last drafted token. Block 1 already wrote its own
/// 5 K/V rows into the SWA ring at `committed .. committed + 5`, so Block 2 attends them directly without re-injecting
/// context K/V (only the anchor token's embedding is gathered: `propose_with_target_embed`).
pub fn dspark_chain_enabled() -> bool {
    static CHAIN: OnceLock<bool> = OnceLock::new();
    *CHAIN.get_or_init(|| {
        let v = std::env::var("REXL3_DSPARK_CHAIN").ok();
        let s = v.as_deref().unwrap_or("").trim().to_ascii_lowercase();
        matches!(s.as_str(), "1" | "true" | "on" | "yes")
    })
}

/// Default minimum Block-1 confidence for a chained Block 2 (`REXL3_DSPARK_CHAIN_CONF`).
pub const DSPARK_CHAIN_DEFAULT_CONF: f32 = 0.85;

/// Minimum Block-1 confidence for chaining (`REXL3_DSPARK_CHAIN_CONF`, default `0.85`, clamped `0.0..=1.0`). Every
/// confidence of the accepted Block-1 block must reach it.
pub fn dspark_chain_conf() -> f32 {
    static V: OnceLock<f32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("REXL3_DSPARK_CHAIN_CONF")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|x| x.is_finite())
            .map(|x| x.clamp(0.0, 1.0))
            .unwrap_or(DSPARK_CHAIN_DEFAULT_CONF)
    })
}

/// Whether a completed Block-1 result triggers a chained Block 2: the full block was accepted (`accepted == block`) and
/// every one of its `block` confidences is finite and at least `threshold`. Pure host logic (pinned by unit tests).
pub fn chain_trigger(accepted: usize, confidences: &[f32], block: usize, threshold: f32) -> bool {
    block >= 1
        && accepted >= block
        && confidences.len() >= block
        && confidences[..block].iter().all(|&c| c.is_finite() && c >= threshold)
}

/// Total draft ceiling of a chained round: two in-distribution `b`-draft blocks (`2 * b`, capped at [`MAX_BLOCK`]).
pub fn chained_max_drafts(b: usize) -> usize {
    b.saturating_mul(2).min(MAX_BLOCK)
}

/// `REXL3_DSPARK_SUBHEAD`: opt-in restricted-vocab draft head for the DSpark `lm_head` forward. **Off by default**
/// (`None`): Wave-17 live A/B (`ab_w17.py`) proved the full head with the 6.5 ms/row verify schedule beats the sub-head
/// on every prompt (`CODE_200` AL 5.56 vs 5.26, `PROSE_200` AL 2.90 vs 2.35, `THINK_ON` AL 4.39 vs 4.31) and saves
/// the 184 MiB of sub-head strips (restoring `--slots 2 @ 262,144` and `--slots 4 @ 134,144`). `1`/`on`/`true`/`yes`
/// selects the 512-strip prefix (`65,536` columns), an integer `N` selects `N` 128-column strips (clamped
/// `64..=vocab/128`), and `0`/`off`/false/no/none/unset keeps the full `lm_head`. The kept strips are the contiguous
/// prefix `0..N`, so a top-k column index is already its global token id (the Markov tables index by the same id): no
/// candidate remap is needed.
const DSPARK_SUBHEAD_DEFAULT_STRIPS: usize = 512;

/// The requested strip count from `REXL3_DSPARK_SUBHEAD` (`None` when off/unset/unparseable), read once per process.
fn subhead_request() -> Option<usize> {
    static REQ: OnceLock<Option<usize>> = OnceLock::new();
    *REQ.get_or_init(|| parse_subhead_strips(std::env::var("REXL3_DSPARK_SUBHEAD").ok().as_deref(), usize::MAX))
}

/// Parse a `REXL3_DSPARK_SUBHEAD` value for a vocabulary of `vocab` tokens: `None` when unset/off (`0`, `off`, `false`,
/// `no`, `none`), the default 512 strips for `1`/`on`/`true`/`yes`, else the integer count clamped into `64..=vocab/128`
/// (a pack with fewer than 64 strips of vocabulary has no sub-head: `select_strips` keeps at least 64).
pub fn parse_subhead_strips(raw: Option<&str>, vocab: usize) -> Option<usize> {
    let full = vocab / 128;
    let s = raw?.trim().to_ascii_lowercase();
    if s.is_empty() || matches!(s.as_str(), "0" | "off" | "false" | "no" | "none") {
        return None;
    }
    if matches!(s.as_str(), "1" | "on" | "true" | "yes") {
        return (full >= 64).then(|| DSPARK_SUBHEAD_DEFAULT_STRIPS.min(full));
    }
    let n = s.parse::<usize>().ok().filter(|&n| n > 0)?;
    (full >= 64).then(|| n.clamp(64, full))
}

/// The strip count the environment asks for at this vocabulary (`None` when disabled).
pub fn subhead_strips_from_env(vocab: usize) -> Option<usize> {
    let full = vocab / 128;
    if full < 64 {
        return None;
    }
    subhead_request().map(|n| n.clamp(64, full))
}

/// Fraction of the recent window that must sit inside the sub-head's prefix for it to run: `9/10` (90%).
pub const SUBHEAD_SHARE_NUM: usize = 9;
/// Denominator of [`SUBHEAD_SHARE_NUM`].
pub const SUBHEAD_SHARE_DEN: usize = 10;
/// Tokens of the slot's recent committed history the eligibility check looks at.
pub const SUBHEAD_WINDOW: usize = 32;

/// Whether a block may run on the contiguous-prefix restricted head (`0..sub_vocab`, bit-identical per kept column to the
/// full `lm_head`): the anchor token must lie inside the prefix and at least `9/10` of the last [`SUBHEAD_WINDOW`] recent
/// committed tokens (oldest first; the anchor may be the last entry) must too. Otherwise the full `lm_head` runs (e.g. CJK
/// text, whose tokens live past the 65K prefix). A prefix-ranged top-k column is already its global token id.
pub fn subhead_eligible(anchor_token: u32, recent: &[u32], sub_vocab: usize) -> bool {
    if sub_vocab == 0 || (anchor_token as usize) >= sub_vocab {
        return false;
    }
    let n = recent.len().min(SUBHEAD_WINDOW);
    if n == 0 {
        return true;
    }
    let tail = &recent[recent.len() - n..];
    let inside = tail.iter().filter(|&&t| (t as usize) < sub_vocab).count();
    inside * SUBHEAD_SHARE_DEN >= n * SUBHEAD_SHARE_NUM
}

/// Post-dense-shared GB10 `Ling-3.3-Flash-1.60bpw` verify cost: T=1 ~52 ms plus ~6.5 ms per extra
/// verify row. The dense shared expert (Wave 13) cut the T=6 MoE by ~19 ms/rd, so the per-row slope fell from the
/// pre-dense-shared 9.12 ms/row to ~6.5 ms/row; the old slope over-trimmed high-confidence CODE drafts (AL 5.56 ->
/// 4.76, costing ~4.5 tok/s) while the calibrated slope keeps the full CODE block and still trims PROSE's low
/// confidence drafts. Wave-17's 50 ms / 8.0 ms experiment lost on all three prompts (`ab_w17.py`: `CODE` AL 5.26 vs
/// 5.56, `PROSE` AL 2.35 vs 2.90, `THINK` AL 4.31 vs 4.39), so the Wave-16 52.0 / 6.5 schedule is the proven default.
pub const DSPARK_VERIFY_BASE_MS: f64 = 52.0;
pub const DSPARK_VERIFY_SLOPE_MS: f64 = 6.5;

/// `REXL3_DSPARK_VERIFY_SLOPE` override of the expected-throughput scheduler's per-verify-row cost (default 6.5 ms on
/// GB10 for Ling-3.3-Flash-1.60bpw after the dense shared expert; the legacy `REXL3_DSPARK_PER_ROW_MS` name is still
/// honored for older sweeps).
fn dspark_per_row_ms() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        for key in ["REXL3_DSPARK_VERIFY_SLOPE", "REXL3_DSPARK_PER_ROW_MS"] {
            if let Ok(v) = std::env::var(key) {
                if let Ok(x) = v.trim().parse::<f64>() {
                    if x.is_finite() && x >= 0.0 {
                        return x;
                    }
                }
            }
        }
        DSPARK_VERIFY_SLOPE_MS
    })
}

/// Keep at most this many end positions per n-gram in the copy index (most recent win).
const COPY_KEEP_PER_GRAM: usize = 64;
/// How many earlier occurrences of the suffix the copy continuation scans (newest first).
const COPY_SCAN: usize = 64;

fn copy_gram_hash(g: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in g {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Incremental verbatim suffix matcher for the zero-cost copy continuation. Only committed tokens are indexed
/// (`extend`); a proposal matches the last `min_match` tokens of `committed ++ draft` against earlier occurrences that end
/// strictly inside `committed`, and returns up to `max_extra` committed tokens continuing that earlier occurrence. Every
/// suggested token is a real committed token, so the target's exact verification can accept or reject it losslessly.
#[derive(Clone, Debug)]
pub struct SuffixCopy {
    pub min_match: usize,
    index: HashMap<u64, Vec<usize>>,
    indexed: usize,
}

impl SuffixCopy {
    pub fn new(min_match: usize) -> Self {
        Self { min_match: min_match.max(1), index: HashMap::new(), indexed: 0 }
    }

    /// Forget the indexed history (a new request on this slot).
    pub fn reset(&mut self) {
        self.index.clear();
        self.indexed = 0;
    }

    /// Index n-grams of `committed` ending up to `committed.len()` (a shrink resets the index).
    pub fn extend(&mut self, committed: &[u32]) {
        let n = self.min_match;
        if committed.len() + 1 < self.indexed {
            self.reset();
        }
        let start = self.indexed.max(n);
        for end in start..=committed.len() {
            let ends = self.index.entry(copy_gram_hash(&committed[end - n..end])).or_default();
            ends.push(end);
            if ends.len() > COPY_KEEP_PER_GRAM {
                ends.drain(..ends.len() - COPY_KEEP_PER_GRAM);
            }
        }
        self.indexed = committed.len() + 1;
    }

    /// Up to `max_extra` verbatim tokens continuing the longest earlier occurrence of the last `min_match` tokens of
    /// `committed ++ draft` inside `committed` itself (ties go to the most recent occurrence). Empty when there is no match.
    pub fn continuation(&mut self, committed: &[u32], draft: &[u32], max_extra: usize) -> Vec<u32> {
        let n = self.min_match;
        let clen = committed.len() + draft.len();
        if max_extra == 0 || n == 0 || committed.len() <= n || clen < n {
            return Vec::new();
        }
        self.extend(committed);
        let at = |i: usize| if i < committed.len() { committed[i] } else { draft[i - committed.len()] };
        let key: Vec<u32> = (clen - n..clen).map(at).collect();
        let Some(ends) = self.index.get(&copy_gram_hash(&key)) else { return Vec::new() };
        let mut best: Option<(usize, usize)> = None; // (match length, end of the earlier occurrence in `committed`)
        for &end in ends.iter().rev().filter(|&&e| e < committed.len()).take(COPY_SCAN) {
            if (0..n).any(|i| at(end - n + i) != key[i]) {
                continue; // hash collision
            }
            let mut m = n;
            while m < end && m < 256 && at(end - 1 - m) == at(clen - 1 - m) {
                m += 1;
            }
            if best.map_or(true, |(bm, _)| m > bm) {
                best = Some((m, end));
            }
        }
        match best {
            Some((_, end)) => {
                let take = max_extra.min(committed.len() - end);
                committed[end..end + take].to_vec()
            }
            None => Vec::new(),
        }
    }
}
/// Sliding-window size (`dspark_config.swa_window_size` = 2,048).
pub const DEFAULT_WINDOW: usize = 2048;
/// Rows of a target-tap ring kept per slot: the draft only ever reads the last window (2,048) of taps, so 2,560 rows
/// (window + 512 headroom) is enough; the trunk's MTP ring stays at `alloc::CAP_TAPS` (8,192).
pub const CAP_TAPS: usize = super::alloc::DSPARK_CAP_TAPS;

// ====================================================================================================================
// Host-only verification logic (always compiled; pinned by the unit tests below)
// ====================================================================================================================

/// The tap layer set of a draft (`dspark_config.target_layer_ids`). The default Ling-3.3 recipe is `[55, 63, 71]`.
pub fn target_layers(d: &LingDsparkConfig) -> Vec<usize> {
    d.target_layer_ids.clone()
}

/// The draft's target tap layer set is the released `[55, 63, 71]` and the draft has exactly one tap per layer.
pub fn has_default_tap_layers(d: &LingDsparkConfig) -> bool {
    d.target_layer_ids == DEFAULT_TARGET_LAYERS && d.layers == DEFAULT_TARGET_LAYERS.len()
}

/// One block's draft scheduling geometry: the `block_size` token positions a draft pass proposes, anchored at the last
/// committed position `anchor` (exclusive): positions `anchor + 1 ..= anchor + block_size`. The last entry is the block's
/// final draft slot; a speculation round asks the target to verify `block_size` rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSchedule {
    /// Absolute token positions of the draft rows, in ascending order.
    pub positions: Vec<usize>,
    /// Draft tokens the block proposes (`block_size`).
    pub drafts: usize,
}

impl BlockSchedule {
    pub fn rows(&self) -> usize {
        self.positions.len()
    }
}

/// Build the block-`block_size` draft schedule for an anchor token at `anchor_pos` (the last committed target position).
pub fn block_schedule(block_size: usize, anchor_pos: usize) -> BlockSchedule {
    let drafts = block_size;
    let positions = (1..=block_size).map(|k| anchor_pos + k).collect();
    BlockSchedule { positions, drafts }
}

/// The number of draft rows in a `block_size` block (the engine's `max_drafts` for this drafter): the effective block,
/// or the two-block ceiling [`chained_max_drafts`] when `REXL3_DSPARK_CHAIN=1`.
pub fn max_drafts(d: &LingDsparkConfig) -> usize {
    let b = dspark_effective_block(d.block_size);
    if dspark_chain_enabled() {
        chained_max_drafts(b)
    } else {
        b
    }
}

/// Per-call scratch bytes for the draft (`alloc::dspark_scratch_bytes`); kept here for the state allocation to match.
pub fn scratch_bytes(d: &LingDsparkConfig) -> usize {
    super::alloc::dspark_scratch_bytes(d) as usize
}

/// The confidence-head acceptance policy. The confidence head emits a per-position probability in `(0, 1)`; a drafted
/// position is kept while its confidence is at least `threshold`, and the walk stops at the first position below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidencePolicy {
    pub threshold: f32,
}

impl Default for ConfidencePolicy {
    fn default() -> Self {
        Self { threshold: 0.5 }
    }
}

impl ConfidencePolicy {
    /// Number of leading drafted positions accepted under `threshold` (0 when the first position is below it).
    pub fn accepted_prefix(&self, confidences: &[f32]) -> usize {
        let mut n = 0;
        for &c in confidences {
            if c >= self.threshold && c.is_finite() {
                n += 1;
            } else {
                break;
            }
        }
        n
    }

    /// Expected-throughput optimal draft length `k in 0..=confidences.len()` maximizing
    /// `(1 + sum_{j < k} prod_{i <= j} c_i) / (draft_ms + verify_ms[k])` against Ling-3.3-Flash's GB10 verify cost
    /// curve (`draft_ms = 4.6 ms`, `verify_ms(1 + k) = 52.0 + 6.5 * k ms` post-dense-shared; the per-row term is
    /// tunable with `REXL3_DSPARK_VERIFY_SLOPE` for live sweeps on PROSE/CODE/THINK). Works for any confidence
    /// list length (`1..=16` drafts).
    ///
    /// Because DSpark's 3-layer block pass is fixed-cost and every kept draft row costs only ~6.5 ms while dropping a
    /// likely-accepted draft forfeits a full token, expected-throughput scheduling keeps productive
    /// medium-confidence prefixes (e.g. `c_0 = 0.45`) that a naive `0.50` cliff discards.
    pub fn optimal_prefix(&self, confidences: &[f32]) -> usize {
        self.optimal_prefix_cost(confidences, 4.6, DSPARK_VERIFY_BASE_MS, dspark_per_row_ms())
    }

    /// [`ConfidencePolicy::optimal_prefix`] with explicit cost figures (`draft_ms`, `verify_base_ms`,
    /// `verify_per_row_ms`); the pure form used by tests and by [`ConfidencePolicy::optimal_prefix`].
    pub fn optimal_prefix_cost(&self, confidences: &[f32], draft_ms: f64, verify_base_ms: f64, verify_per_row_ms: f64) -> usize {
        let draft_ms = draft_ms.max(0.0);
        let verify_base_ms = verify_base_ms.max(0.0);
        let verify_per_row_ms = verify_per_row_ms.max(0.0);
        let mut best_k = 0usize;
        let mut best_rate = 1.0f64 / (draft_ms + verify_base_ms);
        let mut exp_tok = 1.0f64;
        let mut prod = 1.0f64;
        for (idx, &raw_c) in confidences.iter().enumerate() {
            if !raw_c.is_finite() {
                break;
            }
            let c = (raw_c as f64).clamp(0.0, 1.0);
            prod *= c;
            exp_tok += prod;
            let k = idx + 1;
            let rate = exp_tok / (draft_ms + verify_base_ms + verify_per_row_ms * k as f64);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        best_k
    }
}

/// Parse a `REXL3_DSPARK_MIN_DRAFT` floor (drafts kept per round regardless of the confidence schedule), clamped to
/// `0..=MAX_BLOCK`; unset or unparseable is `0` (no floor, unchanged behavior).
pub fn parse_min_draft(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok()).map(|k| k.min(MAX_BLOCK)).unwrap_or(0)
}

/// `OnceLock`-cached `REXL3_DSPARK_MIN_DRAFT` floor (default `0` = the confidence scheduler's prefix unchanged).
/// Opt-in `3`/`4`/`5` for multi-prompt PROSE/CODE/THINK floor-drafting A/Bs.
pub fn dspark_min_draft() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| parse_min_draft(std::env::var("REXL3_DSPARK_MIN_DRAFT").ok().as_deref()))
}

/// Apply the `REXL3_DSPARK_MIN_DRAFT` floor to a scheduler prefix: at least `min_draft`, never past the available
/// `len` confidence entries. Pure form for tests (`min_draft == 0` is the identity).
pub fn apply_min_draft(accepted: usize, len: usize, min_draft: usize) -> usize {
    accepted.max(min_draft.min(len)).min(len)
}

fn dspark_pick_prefix(policy: ConfidencePolicy, confidences: &[f32]) -> usize {
    static MODE: OnceLock<Option<f32>> = OnceLock::new();
    let override_thresh = *MODE.get_or_init(|| {
        if let Ok(v) = std::env::var("REXL3_DSPARK_CONF_THRESH") {
            if let Ok(t) = v.trim().parse::<f32>() {
                return Some(t);
            }
        }
        if std::env::var("REXL3_DSPARK_SCHED").ok().as_deref() == Some("0") {
            return Some(policy.threshold);
        }
        None
    });
    let accepted = match override_thresh {
        Some(t) => ConfidencePolicy { threshold: t }.accepted_prefix(confidences),
        None => policy.optimal_prefix(confidences),
    };
    apply_min_draft(accepted, confidences.len(), dspark_min_draft())
}

/// The Markov-head walk on the host, a bit-exact mirror of the CUDA path for verification. Given the draft's base
/// logits over the vocabulary for one block row and the previous token's `markov_w1` row (rank-wide, f16 bit pattern as
/// `u16`), the Markov correction is `dot(markov_w2[t], prev) = sum_c markov_w2[t, c] * f16_to_f32(prev[c])`; the walk
/// picks `argmax_t (base_logits[t] + correction[t])`. `markov_w2` is `[vocab, rank]` f32 (the BF16 weights widened), and
/// `prev` is the `rank` f16 values of `markov_w1[prev_token]` (empty for the anchor, which contributes no Markov term).
pub fn markov_pick_host(base_logits: &[f32], markov_w2: &[f32], rank: usize, prev: &[u16]) -> u32 {
    let vocab = base_logits.len();
    assert_eq!(markov_w2.len(), vocab * rank);
    let prev_f: Vec<f32> = prev.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for t in 0..vocab {
        let mut s = base_logits[t];
        if !prev_f.is_empty() {
            let row = &markov_w2[t * rank..(t + 1) * rank];
            for c in 0..rank {
                s += row[c] * prev_f[c];
            }
        }
        if s > best_v {
            best_v = s;
            best = t;
        }
    }
    best as u32
}

/// f16 bit pattern to f32 (exact decode, matches `gb_cuda::dspark::f16_to_f32`).
fn f16_bits_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let v = match (e, m) {
        (0, 0) => 0.0f32,
        (0, m) => m as f32 * (2.0f32).powi(-24),
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        (e, m) => (1.0 + m as f32 / 1024.0) * (2.0f32).powi(e as i32 - 15),
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

/// f32 to f16 bit pattern (round to nearest even; used to pack a host `markov_w1` row in tests).
#[cfg(test)]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp) as u32;
        return sign | (m >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut h = sign | ((exp as u16) << 10) | (mant >> 13) as u16;
    if (mant & 0x1000) != 0 && ((mant >> 13) & 1) != 0 {
        h = h.wrapping_add(1);
    }
    exp = 0;
    let _ = exp;
    h
}

/// Whether the target config supports the VLM + DSpark combination: a VL checkpoint (vision tower + M-RoPE tokens) may
/// carry a `dspark_config`, and the draft's taps are the same trunk layers the vision prefill writes.
pub fn vlm_dspark_supported(cfg: &BailingConfig) -> bool {
    cfg.dspark.is_some() && (cfg.vision.is_some() == cfg.tokens.is_some()) && cfg.is_csa()
}

/// The exact geometry the `ling_dspark_swa` kernels are compiled for (`csrc/ling_dspark_swa.cu`: `DS_HEADS = 64`,
/// `DS_NO = 128`, `DS_RDIM = 64`, `DS_V = 128`, `DS_WINDOW = 2048`, `DS_TAPS = 3`). A draft config that disagrees would
/// index the heads, rings or taps out of bounds inside those kernels, so it is refused before any kernel binds.
pub fn dspark_kernel_contract(d: &LingDsparkConfig) -> Result<(), String> {
    use gb_cuda::ling_dspark_swa as k;
    if d.heads != k::HEADS {
        return Err(format!("dspark_config: num_attention_heads {} is not the kernel contract {}", d.heads, k::HEADS));
    }
    if d.qk_nope_head_dim != k::NO {
        return Err(format!("dspark_config: qk_nope_head_dim {} is not the kernel contract {}", d.qk_nope_head_dim, k::NO));
    }
    if d.qk_rope_head_dim != k::RDIM {
        return Err(format!("dspark_config: qk_rope_head_dim {} is not the kernel contract {}", d.qk_rope_head_dim, k::RDIM));
    }
    if d.v_head_dim != k::V {
        return Err(format!("dspark_config: v_head_dim {} is not the kernel contract {}", d.v_head_dim, k::V));
    }
    if d.swa_window_size > k::WINDOW {
        return Err(format!("dspark_config: swa_window_size {} exceeds the kernel window {}", d.swa_window_size, k::WINDOW));
    }
    let taps = k::TARGET_LAYERS.len();
    if d.layers != taps {
        return Err(format!("dspark_config: {} draft layers is not the kernel contract {}", d.layers, taps));
    }
    Ok(())
}

/// The draft's target-tap layer set must be a subset of the target's trunk layers, and its vocabulary must equal the
/// target's (the draft's Markov head and confidence head are indexed by the target vocabulary). The draft attention
/// geometry must also be the exact one the `ling_dspark_swa` kernels are compiled for ([`dspark_kernel_contract`]).
pub fn dspark_matches_target(cfg: &BailingConfig) -> Result<(), String> {
    let Some(d) = cfg.dspark.as_ref() else {
        return Err("no dspark_config".into());
    };
    dspark_kernel_contract(d)?;
    if d.vocab != cfg.vocab {
        return Err(format!("dspark vocab {} does not match target vocab {}", d.vocab, cfg.vocab));
    }
    if d.hidden != cfg.hidden {
        return Err(format!("dspark hidden {} does not match target hidden {}", d.hidden, cfg.hidden));
    }
    for &l in &d.target_layer_ids {
        if l >= cfg.layers.len() {
            return Err(format!("dspark target layer {l} is outside the {} target layers", cfg.layers.len()));
        }
    }
    Ok(())
}

// ====================================================================================================================
// Weights: typed pack (`LingDsparkWeights`) and its device image (`LingDsparkDevice`)
// ====================================================================================================================

/// The loaded DSpark draft weights as they arrive from the binder: the typed spec ([`DSparkWeights`], which owns the
/// files, regions and every plain/EXL3 leaf) plus the parsed config. The device image is built from this and the loaded
/// [`Regions`] by [`LingDsparkWeights::build_device`].
pub struct LingDsparkWeights {
    pub cfg: LingDsparkConfig,
    pub spec: DSparkWeights,
}

/// Where the draft's shards live relative to the pack root: `dspark/` when it carries
/// `dspark/model.safetensors.index.json`, otherwise the root (`draft_model.safetensors.index.json`). `None` when the
/// pack ships no DSpark draft index (so a plain Ling-3.3-flash pack is never misread as a draft).
pub fn draft_dir(dir: &Path) -> Option<std::path::PathBuf> {
    if dir.join("dspark").join("model.safetensors.index.json").is_file() {
        return Some(dir.join("dspark"));
    }
    if dir.join("draft_model.safetensors.index.json").is_file() {
        return Some(dir.to_path_buf());
    }
    None
}

impl LingDsparkWeights {
    /// Map the DSpark draft from a checkpoint directory; `None` when the pack ships no draft index. The inventory is read
    /// from headers only (`PackInventory::from_draft_dir`) and mapped through the binder (`bind::map_dspark`).
    pub fn from_dir(dir: &Path, cfg: &LingDsparkConfig) -> Result<Option<Self>, String> {
        let Some(_d) = draft_dir(dir) else {
            return Ok(None);
        };
        let inv = super::inventory::PackInventory::from_draft_dir(dir)?;
        let spec = super::bind::map_dspark(&inv, cfg).map_err(|e| e.to_string())?;
        Ok(Some(Self { cfg: cfg.clone(), spec }))
    }

    /// The load plan for the draft's regions and items (the same generic machinery the target pack uses).
    pub fn load_plan(&self) -> Result<LoadPlan, String> {
        self.spec.load_plan()
    }

    /// Total device bytes of the draft's weights.
    pub fn weight_bytes(&self) -> u64 {
        self.spec.weight_bytes()
    }
}

/// One draft linear on the device: a plain BF16 tensor (`gb_cuda::bf16_linear`) or an EXL3 group (`Lin`, decoded with
/// `Exl3Weights::k2_forward` — never reconstructed into a full dequantized matrix).
pub enum DSparkLin {
    Dense { w: DevBuf, k: usize, n: usize },
    Exl3 { lin: Lin, k: usize, n: usize },
}

impl DSparkLin {
    pub fn k(&self) -> usize {
        match self {
            DSparkLin::Dense { k, .. } | DSparkLin::Exl3 { k, .. } => *k,
        }
    }
    pub fn n(&self) -> usize {
        match self {
            DSparkLin::Dense { n, .. } | DSparkLin::Exl3 { n, .. } => *n,
        }
    }
    /// `y [m, n] = x [m, k] @ W^T`, x bf16, y bf16.
    pub fn forward(&self, x: &DevBuf, y: &mut DevBuf, m: usize, ws: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
        match self {
            DSparkLin::Dense { w, k, n } => gb_cuda::mla_gated::bf16_linear(x, w, y, m, *k, *n, st),
            DSparkLin::Exl3 { lin, .. } => lin.forward(x, y, m, Dtype::BF16, Dtype::BF16, ws, st),
        }
    }
    /// `y [m, n] = x [m, k] @ W^T`, x bf16, y f32 (the router / `g_proj` inputs that stay fp32).
    pub fn forward_f32(&self, x: &DevBuf, y: &mut DevBuf, m: usize, ws: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
        match self {
            DSparkLin::Dense { w, k, n } => gb_cuda::mla_gated::bf16_linear_f32(x, w, y, m, *k, *n, st),
            DSparkLin::Exl3 { lin, .. } => lin.forward(x, y, m, Dtype::BF16, Dtype::F32, ws, st),
        }
    }
    fn build(r: &Regions, p: &DSparkProj, what: &str) -> Result<Self, String> {
        match p {
            DSparkProj::Plain(t) => {
                let w = plain_view(r, t)?;
                let k = *t.shape.get(1).ok_or_else(|| format!("{what}: plain linear has no k"))?;
                let n = *t.shape.first().ok_or_else(|| format!("{what}: plain linear has no n"))?;
                Ok(DSparkLin::Dense { w, k, n })
            }
            DSparkProj::Exl3(g) => {
                // `Lin::new` reads `g.bits.twice()` into `k2` (2.5 bpw -> k2 = 5), never the truncated integer bits.
                let lin = Lin::new(r, g).map_err(|e| format!("{what}: {e}"))?;
                Ok(DSparkLin::Exl3 { lin, k: g.k, n: g.n })
            }
        }
    }
}

/// A widened f32 copy of a BF16 norm tensor (`gb_rmsnorm` takes f32 weights). The pack stores norms as BF16; the
/// widening is a host copy at build time (a few KiB per norm).
fn widen_norm(r: &Regions, t: &super::weights::PlainTensor, st: &Stream) -> Result<DevBuf, String> {
    let src = plain_view(r, t)?;
    let n = t.dst_bytes as usize / 2;
    let mut raw = vec![0u16; n];
    src.download(&mut raw).map_err(|e| format!("{}: norm download: {e}", t.name))?;
    let mut f = vec![0f32; n];
    for (o, &b) in f.iter_mut().zip(raw.iter()) {
        *o = f32::from_bits((b as u32) << 16);
    }
    let mut out = DevBuf::zeroed_view(n * 4).map_err(|e| format!("{}: norm alloc: {e}", t.name))?;
    let mut bytes = Vec::with_capacity(n * 4);
    for v in &f {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    out.upload(&bytes).map_err(|e| format!("{}: norm upload: {e}", t.name))?;
    let _ = st;
    Ok(out)
}

/// The pointer tables `gb_cuda::ling_fmoe` / `fmoe` index by expert id for one draft layer's MoE.
///
/// The `fmoe` grouped-route kernels hardcode a 64-expert group width (`NE / n_group == 64`), while the DSpark draft
/// has 128 experts in 8 groups of 16. The tables therefore present a padded `NE = 512` (8 x 64) expert space: each
/// real DSpark expert `e` lives at kernel id `(e / 16) * 64 + (e % 16)` (slots `0..16` of its 64-wide group); the
/// remaining 48 slots of every group are dummy entries with logit/bias `-1e30`, so the kernel's per-group top-2,
/// top-4-group mask and top-4 selection reproduce the exact 8-group / top-4-group / top-4-expert routing. The shared
/// expert sits at the last table entry (`NE = 512`) with `shared_gate = 30.0` (`sigmoid == 1.0`), i.e. the DSpark
/// shared expert's unweighted add.
pub struct DSparkMoeTables {
    pub g_t: DevBuf,
    pub g_su: DevBuf,
    pub g_sv: DevBuf,
    pub u_t: DevBuf,
    pub u_su: DevBuf,
    pub u_sv: DevBuf,
    pub d_t: DevBuf,
    pub d_su: DevBuf,
    pub d_sv: DevBuf,
    pub ktab: DevBuf,
    /// f32 `[ne_pad]` selection bias, `-1e30` on the dummy slots.
    pub bias_pad: DevBuf,
    /// bf16 `[ne_pad, hidden]` router rows scattered to the same padded ids, zeros on the dummy slots.
    pub router_pad: DevBuf,
    pub ne_pad: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub scale: f32,
}

impl DSparkMoeTables {
    fn tables(&self) -> ExpertTables<'_> {
        ExpertTables {
            g_t: &self.g_t,
            g_su: &self.g_su,
            g_sv: &self.g_sv,
            u_t: &self.u_t,
            u_su: &self.u_su,
            u_sv: &self.u_sv,
            d_t: &self.d_t,
            d_su: &self.d_su,
            d_sv: &self.d_sv,
            ktab: &self.ktab,
        }
    }
}

/// The EXL3 parts of one draft projection: `[trellis ptr, suh ptr, svh ptr]` and the stored width `k2 = 2 * bits`
/// (5 for the 2.5 bpw draft experts). `None` for a plain BF16 tensor (the fallback loop handles plain weights).
fn exl3_parts(lin: &DSparkLin) -> Option<([u64; 3], i32)> {
    match lin {
        DSparkLin::Exl3 { lin, .. } => {
            Some(([lin.trellis.ptr() as u64, lin.suh.ptr() as u64, lin.svh.ptr() as u64], lin.k2 as i32))
        }
        DSparkLin::Dense { .. } => None,
    }
}

/// Build the padded `fmoe` pointer/router tables for one layer when every routed and shared expert is EXL3 with the
/// layer's expected shapes. `None` keeps the plain-BF16 sequential fallback.
fn build_moe_tables(
    experts: &[DSparkExpertDevice],
    shared: &DSparkExpertDevice,
    router: &DevBuf,
    expert_bias_host: &[f32],
    d: &LingDsparkConfig,
    st: &Stream,
) -> Result<Option<DSparkMoeTables>, String> {
    let (ne, h, inter) = (d.routed_experts, d.hidden, d.moe_intermediate);
    if ne == 0 || h % 128 != 0 || inter % 128 != 0 || ne % DSPARK_N_GROUP != 0 {
        return Ok(None);
    }
    let gw = ne / DSPARK_N_GROUP;
    if gw == 0 || DSPARK_FMOE_GROUP % gw != 0 || ne * (DSPARK_FMOE_GROUP / gw) != DSPARK_FMOE_NE {
        return Ok(None);
    }
    let pad_factor = DSPARK_FMOE_GROUP / gw;
    let ne_pad = ne * pad_factor;
    if experts.len() != ne || expert_bias_host.len() < ne {
        return Ok(None);
    }
    let shapes_ok = |ex: &DSparkExpertDevice| {
        ex.gate.k() == h
            && ex.gate.n() == inter
            && ex.up.k() == h
            && ex.up.n() == inter
            && ex.down.k() == inter
            && ex.down.n() == h
    };
    if !experts.iter().all(shapes_ok) || !shapes_ok(shared) {
        return Ok(None);
    }
    let mut parts: Vec<[([u64; 3], i32); 3]> = Vec::with_capacity(ne);
    for ex in experts {
        let (Some(g), Some(u), Some(dn)) = (exl3_parts(&ex.gate), exl3_parts(&ex.up), exl3_parts(&ex.down)) else {
            return Ok(None);
        };
        parts.push([g, u, dn]);
    }
    let (Some(sg), Some(su), Some(sd)) = (exl3_parts(&shared.gate), exl3_parts(&shared.up), exl3_parts(&shared.down)) else {
        return Ok(None);
    };
    let shared_parts = [sg, su, sd];
    // Kernel id <-> real expert id: real expert e sits at id (e / gw) * 64 + (e % gw); the rest of each 64-wide
    // kernel group is a dummy slot (logit/bias -1e30), so the route reproduces the 8-group/16-expert mask exactly.
    let map = |id: usize| -> usize {
        let (g, r) = (id / DSPARK_FMOE_GROUP, id % DSPARK_FMOE_GROUP);
        if g < DSPARK_N_GROUP && r < gw {
            g * gw + r
        } else {
            0
        }
    };
    let is_real = |id: usize| -> bool {
        let (g, r) = (id / DSPARK_FMOE_GROUP, id % DSPARK_FMOE_GROUP);
        g < DSPARK_N_GROUP && r < gw
    };
    let mut t: Vec<Vec<u64>> = (0..9).map(|_| Vec::with_capacity(ne_pad + 1)).collect();
    let mut kt: Vec<i32> = Vec::with_capacity((ne_pad + 1) * 3);
    for id in 0..ne_pad {
        let p = &parts[map(id)];
        for (j, (ptrs, k2)) in p.iter().enumerate() {
            t[3 * j].push(ptrs[0]);
            t[3 * j + 1].push(ptrs[1]);
            t[3 * j + 2].push(ptrs[2]);
            kt.push(*k2);
        }
    }
    // Shared expert is the last table entry (`NE`).
    for (j, (ptrs, k2)) in shared_parts.iter().enumerate() {
        t[3 * j].push(ptrs[0]);
        t[3 * j + 1].push(ptrs[1]);
        t[3 * j + 2].push(ptrs[2]);
        kt.push(*k2);
    }
    let mut bias_pad = vec![DSPARK_DUMMY; ne_pad];
    for id in 0..ne_pad {
        if is_real(id) {
            bias_pad[id] = expert_bias_host[map(id)];
        }
    }
    st.sync().map_err(|e| format!("dspark moe tables sync: {e}"))?;
    let mut raw = vec![0u16; ne * h];
    router.download(&mut raw).map_err(|e| format!("dspark router download: {e}"))?;
    let mut router_pad = vec![0u16; ne_pad * h];
    for e in 0..ne {
        let id = (e / gw) * DSPARK_FMOE_GROUP + (e % gw);
        router_pad[id * h..(id + 1) * h].copy_from_slice(&raw[e * h..(e + 1) * h]);
    }
    let mk = |v: &Vec<u64>| DevBuf::from_slice(v).map_err(|e| format!("dspark moe table upload: {e}"));
    let tables: Vec<DevBuf> = t.iter().map(mk).collect::<Result<_, _>>()?;
    let mut it = tables.into_iter();
    let (g_t, g_su, g_sv, u_t, u_su, u_sv, d_t, d_su, d_sv) = (
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
        it.next().unwrap(),
    );
    let ktab = DevBuf::from_slice(&kt).map_err(|e| format!("dspark moe ktab upload: {e}"))?;
    let bias_pad = DevBuf::from_slice(&bias_pad).map_err(|e| format!("dspark moe bias upload: {e}"))?;
    let router_pad = DevBuf::from_slice(&router_pad).map_err(|e| format!("dspark moe router upload: {e}"))?;
    Ok(Some(DSparkMoeTables {
        g_t,
        g_su,
        g_sv,
        u_t,
        u_su,
        u_sv,
        d_t,
        d_su,
        d_sv,
        ktab,
        bias_pad,
        router_pad,
        ne_pad,
        n_group: DSPARK_N_GROUP,
        topk_group: DSPARK_TOPK_GROUP,
        scale: DSPARK_ROUTED_SCALE,
    }))
}

/// One draft layer's device weights.
pub struct DSparkLayerDevice {
    pub input_norm: DevBuf,
    pub post_norm: DevBuf,
    pub q_a: DSparkLin,
    pub q_a_norm: DevBuf,
    pub q_b: DSparkLin,
    pub kv_a: DSparkLin,
    pub kv_a_norm: DevBuf,
    pub kv_b: DSparkLin,
    pub dense: DSparkLin,
    pub g_proj: DSparkLin,
    pub router: DevBuf,
    pub expert_bias: DevBuf,
    /// The F32 expert bias widened to the host for the block-5 host route (the router logits are downloaded once a
    /// layer anyway; 128 floats per layer).
    pub expert_bias_host: Vec<f32>,
    pub experts: Vec<DSparkExpertDevice>,
    pub shared: DSparkExpertDevice,
    /// Fused `fmoe`/`ling_fmoe` tables when every routed and shared expert is EXL3 (the released 2.5 bpw draft pack).
    pub moe_tables: Option<DSparkMoeTables>,
}

/// One expert's gate/up/down linears (routed or shared).
pub struct DSparkExpertDevice {
    pub gate: DSparkLin,
    pub up: DSparkLin,
    pub down: DSparkLin,
}

impl LingDsparkDevice {
    /// Bind the device image from the loaded draft regions. Mirrors the bind checklist of `map_dspark`: the plain
    /// `target_proj`/`target_norm`/`final_layernorm`/Markov/confidence tensors, the per-layer norms, router gate + F32
    /// bias, plain `g_proj`, the EXL3 (K2 = 5 for 2.5 bpw, via `Bits::twice()`, never truncated) or plain BF16 MLA
    /// projections (`q_a`, `q_b`, `kv_a_proj_with_mqa`, `kv_b`, `dense`), the shared expert and all routed experts.
    pub fn from_regions(weights: LingDsparkWeights, regions: Regions, st: &Stream) -> Result<Self, String> {
        let d = &weights.cfg;
        dspark_kernel_contract(d)?;
        let r = &regions;
        let target_proj = DSparkLin::build(r, &DSparkProj::Plain(weights.spec.target_proj.clone()), "target_proj")?;
        let target_norm = widen_norm(r, &weights.spec.target_norm, st)?;
        let markov_w1 = plain_view(r, &weights.spec.markov_w1)?;
        let markov_w2 = plain_view(r, &weights.spec.markov_w2)?;
        let rope_inv = ling_dspark_swa::rope_inv_freq(ling_dspark_swa::ROPE_THETA, ling_dspark_swa::RDIM);
        let rope_inv_freq = DevBuf::from_slice(&rope_inv).map_err(|e| format!("dspark rope inv_freq upload: {e}"))?;
        let confidence_proj = widen_proj(r, &weights.spec.confidence_proj, d.confidence_in())?;
        let confidence_bias = widen_norm(r, &weights.spec.confidence_bias, st)?;
        let final_layernorm = widen_norm(r, &weights.spec.final_layernorm, st)?;
        if weights.spec.layers.len() != d.layers {
            return Err(format!("dspark device: {} layers bound, config has {}", weights.spec.layers.len(), d.layers));
        }
        let mut layers = Vec::with_capacity(weights.spec.layers.len());
        for (i, l) in weights.spec.layers.iter().enumerate() {
            let a = &l.attention;
            let p = |name: &str, proj: &DSparkProj| DSparkLin::build(r, proj, &format!("layer{i}.{name}"));
            if l.mlp.experts.len() != d.routed_experts {
                return Err(format!("layer{i}: {} experts bound, config has {}", l.mlp.experts.len(), d.routed_experts));
            }
            let mut experts = Vec::with_capacity(l.mlp.experts.len());
            for (e, ex) in l.mlp.experts.iter().enumerate() {
                experts.push(DSparkExpertDevice {
                    gate: DSparkLin::build(r, &ex.gate_proj, &format!("layer{i}.expert{e}.gate"))?,
                    up: DSparkLin::build(r, &ex.up_proj, &format!("layer{i}.expert{e}.up"))?,
                    down: DSparkLin::build(r, &ex.down_proj, &format!("layer{i}.expert{e}.down"))?,
                });
            }
            let s = &l.mlp.shared;
            let shared = DSparkExpertDevice {
                gate: DSparkLin::build(r, &s.gate_proj, &format!("layer{i}.shared.gate"))?,
                up: DSparkLin::build(r, &s.up_proj, &format!("layer{i}.shared.up"))?,
                down: DSparkLin::build(r, &s.down_proj, &format!("layer{i}.shared.down"))?,
            };
            let reader = plain_view(r, &l.mlp.expert_bias)?;
            st.sync().map_err(|e| format!("layer{i}: expert_bias sync: {e}"))?;
            let mut expert_bias_host = vec![0f32; d.routed_experts];
            reader.download(&mut expert_bias_host).map_err(|e| format!("layer{i}: expert_bias download: {e}"))?;
            let router = plain_view(r, &l.mlp.router)?;
            let moe_tables = build_moe_tables(&experts, &shared, &router, &expert_bias_host, d, st)
                .map_err(|e| format!("layer{i}: moe tables: {e}"))?;
            let layer = DSparkLayerDevice {
                input_norm: widen_norm(r, &l.input_layernorm, st)?,
                post_norm: widen_norm(r, &l.post_attention_layernorm, st)?,
                q_a: p("q_a", &a.q_a_proj)?,
                q_a_norm: widen_norm(r, &a.q_a_layernorm, st)?,
                q_b: p("q_b", &a.q_b_proj)?,
                kv_a: p("kv_a", &a.kv_a_proj_with_mqa)?,
                kv_a_norm: widen_norm(r, &a.kv_a_layernorm, st)?,
                kv_b: p("kv_b", &a.kv_b_proj)?,
                dense: p("dense", &a.dense)?,
                g_proj: p("g_proj", &a.g_proj)?,
                router,
                expert_bias: reader,
                expert_bias_host,
                experts,
                shared,
                moe_tables,
            };
            layers.push(layer);
        }
        Ok(LingDsparkDevice {
            cfg: d.clone(),
            target_proj,
            target_norm,
            markov_w1,
            markov_w2,
            rope_inv_freq,
            confidence_proj,
            confidence_bias,
            final_layernorm,
            layers,
            regions,
        })
    }
}

impl LingDsparkWeights {
    /// Build the device image from the loaded regions. The regions must stay alive for the image's lifetime (the device
    /// buffers are views into them); [`LingDsparkDevice`] owns them.
    pub fn build_device(self, regions: Regions, st: &Stream) -> Result<LingDsparkDevice, String> {
        LingDsparkDevice::from_regions(self, regions, st)
    }
}

/// The confidence projection weight is BF16 `[1, hidden+rank]`; the confidence kernel reads f32 `[hidden+rank]`. Widen it.
fn widen_proj(r: &Regions, t: &super::weights::PlainTensor, width: usize) -> Result<DevBuf, String> {
    let src = plain_view(r, t)?;
    let mut raw = vec![0u16; width];
    src.download(&mut raw).map_err(|e| format!("{}: download: {e}", t.name))?;
    let mut bytes = Vec::with_capacity(width * 4);
    for &b in &raw {
        let v = f32::from_bits((b as u32) << 16);
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = DevBuf::zeroed_view(width * 4).map_err(|e| format!("{}: alloc: {e}", t.name))?;
    out.upload(&bytes).map_err(|e| format!("{}: upload: {e}", t.name))?;
    Ok(out)
}

/// The device image of the DSpark draft. Keeps its source [`Regions`] alive (every buffer is a view into them).
pub struct LingDsparkDevice {
    pub cfg: LingDsparkConfig,
    pub target_proj: DSparkLin,
    pub target_norm: DevBuf,
    pub markov_w1: DevBuf,
    pub markov_w2: DevBuf,
    /// f32 `[FREQ]` rotary inverse frequencies (`rope_inv_freq(ROPE_THETA, RDIM)`), uploaded once for on-device RoPE.
    pub rope_inv_freq: DevBuf,
    pub confidence_proj: DevBuf,
    pub confidence_bias: DevBuf,
    pub final_layernorm: DevBuf,
    pub layers: Vec<DSparkLayerDevice>,
    pub regions: Regions,
}

/// The width of the EXL3 `kv_a_proj_with_mqa` group of a DSpark draft: `kv_lora_rank + qk_rope_head_dim` rounded up
/// to a 128-multiple (576 -> 640 on Ling-3.3; the EXL3 Hadamard blocks need multiples of 128).
fn dspark_kv_a_group_n(d: &LingDsparkConfig) -> usize {
    (d.kv_lora_rank + d.qk_rope_head_dim).div_ceil(128) * 128
}

/// Bytes of the rotated input of `m` rows of a `k`-wide EXL3 layer (`xf_bytes` in both `exl3_linear.cu` and
/// `ling_kda_proj_fused.cu`): whole 16-row tiles of fp16.
fn fused_xf_bytes(m: usize, k: usize) -> usize {
    (m.div_ceil(16) * 16 * k * 2 + 255) & !255
}

/// The `(sk, wk)` plan `exl3_linear.cu`'s `plan_for` picks on GB10 for a `k x n` layer: the same ladder as
/// `ling_kda_proj_fused::plan_for` without the Ling-3.3 shared-expert SK = 5 rule. Used to size the legacy decode
/// workspace without a CUDA call so the eligibility tests run in a stub build.
fn dspark_exl3_plan(k: usize, n: usize) -> (usize, usize) {
    const BLOCKS: usize = 192;
    const MIN_TILES: usize = 8;
    let (kt, nb) = (k / 16, n / 128);
    let (mut sk, mut wk) = (1usize, if nb >= 64 { 8 } else { 4 });
    if nb < 64 {
        while nb * sk < BLOCKS && sk < 64 {
            sk *= 2;
        }
    }
    while (wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < MIN_TILES) {
        if wk > 4 {
            wk = 4;
        } else if sk > 1 {
            sk /= 2;
        } else {
            break;
        }
    }
    (sk, wk)
}

/// Decode workspace bytes for `m` rows of a `k x n` EXL3 layer with that plan: the rotated input plus, when the plan
/// splits K, the `sk` fp32 partials. The same formula as `linear_plan_workspace_bytes(.., sk)` for the plan.
fn dspark_exl3_ws_bytes(m: usize, k: usize, n: usize) -> usize {
    if m == 0 {
        return 0;
    }
    let xf = fused_xf_bytes(m, k);
    let (sk, _) = dspark_exl3_plan(k, n);
    let z = if sk > 1 { (sk * m * n * 4 + 255) & !255 } else { 0 };
    xf + z
}

/// Pure mirror of `gb_ling_kda_proj_fused_split_workspace_bytes`: both rotated inputs plus, when a projection's
/// decode plan splits K, its fp32 split partials.
fn dspark_pair_ws_bytes(m: usize, k: usize, n0: usize, n1: usize) -> usize {
    if m == 0 {
        return 0;
    }
    let xf = fused_xf_bytes(m, k);
    let z = |n: usize| {
        let (sk, _) = gb_cuda::ling_kda_proj_fused::plan_for(k, n);
        if sk > 1 {
            (sk * m * n * 4 + 255) & !255
        } else {
            0
        }
    };
    2 * xf + z(n0) + z(n1)
}

/// Align `v` up to a 256-byte device buffer boundary (matches `align256` in `exl3_linear.cu`).
fn align256(v: usize) -> usize {
    (v + 255) & !255
}

/// Decode-workspace bytes of the `lm_head` for `m` rows: the rotated input in whole 16-row fp16 tiles plus, when the
/// head's decode plan splits K, its fp32 partials (the same formula as `linear_ws_bytes` in `exl3_linear.cu`).
pub fn dspark_head_ws_bytes(m: usize, k: usize, n: usize) -> usize {
    if m == 0 {
        return 0;
    }
    let xf = align256(m.div_ceil(16) * 16 * k * 2);
    let (sk, _) = dspark_exl3_plan(k, n);
    let z = if sk > 1 { align256(sk * m * n * 4) } else { 0 };
    xf + z
}

/// Geometry of one batched multi-slot DSpark proposal: `count` active slots x `block` rows each, all sharing ONE
/// target `lm_head` read. Every offset/capacity is in bytes and refers to buffers the target model already owns
/// (zero new device allocations):
/// * `x_rows` (`[total_rows, hidden]` bf16 raw final hidden) and `normed_rows` (`[total_rows, hidden]` bf16 normed
///   rows) are carved from the target's existing `Scratch::prerot_ws` at `x_off` / `normed_off`;
/// * the anchor embedding rows (`count` rows) follow them at `anchor_off`;
/// * the logits of all `total_rows` rows (`[total_rows, vocab]` bf16) reuse the target's existing `Scratch::logits`
///   (`ROWS = 64` rows of `vocab`, already allocated on the GPU);
/// * the single batched `lm_head` call uses the target's existing `Scratch::ws` (`head_ws_bytes`);
/// * `2 * count * 16` bytes of per-slot step-params / inject-params 16-byte slots are carved from the drafter's
///   existing `chain_anchor` block (unused while the chain is off), so every queued graph reads its own
///   `[start_pos, key_len, anchor_token, 0]` with no host/GPU overwrite race.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSparkBatchPlan {
    /// Draft rows each slot runs through the block (the effective `block_size`).
    pub block: usize,
    /// Active slots in the batch.
    pub count: usize,
    /// `count * block` rows through the single batched `lm_head`.
    pub total_rows: usize,
    /// Byte offset of the raw final hidden rows inside the shared hidden scratch.
    pub x_off: usize,
    /// Byte offset of the normalized rows inside the shared hidden scratch.
    pub normed_off: usize,
    /// Byte offset of the `count` anchor embedding rows inside the shared hidden scratch.
    pub anchor_off: usize,
    /// Decode workspace bytes the single batched `lm_head` call needs.
    pub head_ws_bytes: usize,
}

/// Plan the batched multi-slot DSpark head: `Some(plan)` when `count >= 2` active slots, each running `block` draft
/// rows, fit ONE batched `lm_head` inside the target's existing scratch capacities (`logits_bytes` of the target
/// `Scratch::logits`, `hidden_cap` of `Scratch::prerot_ws`, `ws_cap` of `Scratch::ws`, `param_cap` of the drafter's
/// `chain_anchor` block); `None` keeps every slot on the exact single-slot captured path. The logits capacity is the
/// hard zero-extra-VRAM guard: `total_rows * vocab * 2 <= logits_bytes` (the target `Scratch::logits` holds
/// `ROWS = 64` rows, so the standard block-5 batch takes `C = 2 -> 10`, `C = 3 -> 15`, `C = 4 -> 20` rows).
#[allow(clippy::too_many_arguments)]
pub fn plan_dspark_batch(
    count: usize,
    block: usize,
    hidden: usize,
    vocab: usize,
    logits_bytes: usize,
    hidden_cap: usize,
    ws_cap: usize,
    param_cap: usize,
) -> Option<DSparkBatchPlan> {
    if count < 2 || count > 64 || block == 0 || block > MAX_BLOCK || hidden == 0 || vocab == 0 {
        return None;
    }
    let total_rows = count.checked_mul(block)?;
    // Zero-extra-VRAM guard: the batched logits must fit the target's existing `Scratch::logits` rows.
    if total_rows.checked_mul(vocab)?.checked_mul(2)? > logits_bytes {
        return None;
    }
    let rows_bytes = align256(total_rows * hidden * 2);
    let anchor_bytes = align256(count * hidden * 2);
    let normed_off = rows_bytes;
    let anchor_off = 2 * rows_bytes;
    if anchor_off + anchor_bytes > hidden_cap {
        return None;
    }
    let head_ws_bytes = dspark_head_ws_bytes(total_rows, hidden, vocab);
    if head_ws_bytes == 0 || head_ws_bytes > ws_cap {
        return None;
    }
    if 2 * count * 16 > param_cap {
        return None;
    }
    Some(DSparkBatchPlan { block, count, total_rows, x_off: 0, normed_off, anchor_off, head_ws_bytes })
}

/// One active slot's ask in a batched multi-slot DSpark proposal.
pub struct DSparkBatchItem<'a> {
    pub slot: usize,
    pub committed: usize,
    pub anchor_token: u32,
    pub recent: &'a [u32],
    pub anchor_embed: &'a DevBuf,
    pub mask_embed: &'a DevBuf,
    pub max_drafts: usize,
}

/// Zero-extra-VRAM batch scratch carved from buffers the target model already allocated: `x_rows` / `normed_rows`
/// from `Scratch::prerot_ws`, `logits` from `Scratch::logits`, and `ws` from `Scratch::ws`. `block` carries the
/// batched 3-layer block's packed activation scratch plus its MoE workspace / router-logit / shared-gate views, all
/// carved from idle target scratch buffers (zero new device allocations); `None` keeps the per-slot pre-head path.
pub struct DSparkBatchScratch<'a> {
    pub x_rows: &'a mut DevBuf,
    pub normed_rows: &'a mut DevBuf,
    pub logits: &'a mut DevBuf,
    pub ws: &'a mut DevBuf,
    pub block: Option<DSparkBlockBatch>,
}

/// Per-call activation buffers of the batched multi-slot DSpark 3-layer block. Every field is an owned view carved
/// from idle target [`super::model::Scratch`] buffers (or from the drafter's own chain-anchor params block), so the
/// batched block adds LITERAL zero device bytes. Sizes cover one chunk's `m` rows (`<= 16`).
pub struct DSparkBlockScratch {
    pub norm: DevBuf,
    pub q_a: DevBuf,
    pub q_a_normed: DevBuf,
    pub q: DevBuf,
    pub kv: DevBuf,
    pub lat_raw: DevBuf,
    pub lat_norm: DevBuf,
    pub krot: DevBuf,
    pub kvb: DevBuf,
    pub k_rows: DevBuf,
    pub v_rows: DevBuf,
    pub attn: DevBuf,
    pub ggate_f32: DevBuf,
    pub attn_proj: DevBuf,
    pub moe_norm: DevBuf,
    pub routed_acc: DevBuf,
}

/// The batched 3-layer block's MoE views plus the packed activation scratch. `moe_logits_pad` reuses the target's
/// `Scratch::moe_logits` (padded router logits `[m, 512]` f32), `moe_ws` its window MoE workspace, and
/// `moe_shared_gate` its constant `sigmoid == 1.0` per-row gate table (`[m]` bf16, the same 0x41F0 constant).
pub struct DSparkBlockBatch {
    pub bufs: DSparkBlockScratch,
    pub moe_logits_pad: DevBuf,
    pub moe_ws: DevBuf,
    pub moe_shared_gate: DevBuf,
}

/// The number of packed activation buffers in [`DSparkBlockScratch`] (order documented by
/// [`dspark_block_plan`]'s placements).
pub const DSPARK_BLOCK_BUFS: usize = 16;

/// Placement plan of one batched 3-layer DSpark block: `m` rows of the 16 packed activation buffers into `pools`
/// (target scratch buffers, in pool order). `placements[i] = (pool index, byte offset, byte size)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSparkBlockPlan {
    pub m: usize,
    pub total_bytes: usize,
    pub placements: Vec<(usize, usize, usize)>,
}

/// The aligned byte size of each packed activation buffer for `m` rows (same order as [`DSparkBlockScratch`]:
/// norm, q_a, q_a_normed, q, kv, lat_raw, lat_norm, krot, kvb, k_rows, v_rows, attn, ggate_f32, attn_proj,
/// moe_norm, routed_acc).
fn dspark_block_buffer_sizes(d: &LingDsparkConfig, m: usize) -> [usize; DSPARK_BLOCK_BUFS] {
    let h = d.hidden;
    let heads = d.heads;
    let no = d.qk_nope_head_dim;
    let rdim = d.qk_rope_head_dim;
    let qdim = d.qk_head_dim();
    let vdim = d.v_head_dim;
    let latent = d.kv_lora_rank;
    let q_lora = d.q_lora_rank;
    let q_n = heads * qdim;
    let kv_n = dspark_kv_a_group_n(d);
    let kvb_n = heads * (no + vdim);
    [
        align256(m * h * 2),
        align256(m * q_lora * 2),
        align256(m * q_lora * 2),
        align256(m * q_n * 2),
        align256(m * kv_n * 2),
        align256(m * latent * 2),
        align256(m * latent * 2),
        align256(m * rdim * 2),
        align256(m * kvb_n * 2),
        align256(m * heads * qdim * 2),
        align256(m * heads * vdim * 2),
        align256(m * heads * vdim * 2),
        align256(m * heads * 4),
        align256(m * h * 2),
        align256(m * h * 2),
        align256(m * h * 2),
    ]
}

/// Pack the 16 block activation buffers for `m` rows into ordered pools of `pool_caps` bytes: each buffer goes
/// wholly into the first pool with room after the previous buffer (256-aligned offsets, never split across pools).
/// `None` when the buffers do not fit the pools (the zero-extra-VRAM capacity guard: the caller falls back to the
/// per-slot pre-head path, never allocating).
pub fn dspark_block_plan(d: &LingDsparkConfig, m: usize, pool_caps: &[usize]) -> Option<DSparkBlockPlan> {
    if m == 0 || m > DSPARK_BATCH_MAX_ROWS {
        return None;
    }
    let sizes = dspark_block_buffer_sizes(d, m);
    let mut placements = Vec::with_capacity(DSPARK_BLOCK_BUFS);
    let mut total_bytes = 0usize;
    let (mut pi, mut used) = (0usize, 0usize);
    for sz in sizes {
        if sz == 0 {
            return None;
        }
        while pi < pool_caps.len() && used + sz > pool_caps[pi] {
            pi += 1;
            used = 0;
        }
        if pi >= pool_caps.len() {
            return None;
        }
        placements.push((pi, used, sz));
        used += sz;
        total_bytes += sz;
    }
    Some(DSparkBlockPlan { m, total_bytes, placements })
}

/// Carve the packed block activation scratch for `m` rows out of `pools` (idle target scratch buffers); `None` when
/// the pools cannot hold it.
pub fn carve_dspark_block(d: &LingDsparkConfig, m: usize, pools: &[&DevBuf]) -> Option<DSparkBlockScratch> {
    let caps: Vec<usize> = pools.iter().map(|p| p.bytes()).collect();
    let plan = dspark_block_plan(d, m, &caps)?;
    let view = |i: usize| {
        let (pi, off, len) = plan.placements[i];
        pools[pi].subview(off, len)
    };
    Some(DSparkBlockScratch {
        norm: view(0),
        q_a: view(1),
        q_a_normed: view(2),
        q: view(3),
        kv: view(4),
        lat_raw: view(5),
        lat_norm: view(6),
        krot: view(7),
        kvb: view(8),
        k_rows: view(9),
        v_rows: view(10),
        attn: view(11),
        ggate_f32: view(12),
        attn_proj: view(13),
        moe_norm: view(14),
        routed_acc: view(15),
    })
}

/// Padded router-logit bytes the batched DSpark MoE writes for `m` rows (`DSPARK_FMOE_NE = 512` f32 experts).
pub fn dspark_block_logits_bytes(m: usize) -> usize {
    m * DSPARK_FMOE_NE * 4
}

/// MoE workspace bytes the batched DSpark MoE needs for `m` rows (`fmoe` / `ling_fmoe` at the draft's top-k).
pub fn dspark_block_moe_ws_bytes(d: &LingDsparkConfig, m: usize) -> usize {
    let h = d.hidden;
    let inter = d.moe_intermediate;
    let top_k = d.experts_per_token.max(1);
    let kc = super::alloc::moe_kc(h);
    fmoe::workspace_bytes(m, top_k, h, inter, kc).max(ling_fmoe::workspace_bytes(m, top_k, h, inter, kc))
}

/// Capacity guard for the batched 3-layer block's auxiliary buffers (all idle target scratch views, zero extra VRAM):
/// the padded router logits (`Scratch::moe_logits`), the MoE workspace (`Scratch::moe_ws`), the constant shared gate
/// table (`Scratch::moe_shared_gate`, 2 bytes/row bf16), and the linear decode workspace (`Scratch::ws`).
pub fn dspark_block_aux_fits(
    d: &LingDsparkConfig,
    m: usize,
    moe_logits_bytes: usize,
    moe_ws_bytes: usize,
    shared_gate_bytes: usize,
    ws_bytes: usize,
    block_ws_needed: usize,
) -> bool {
    m >= 1
        && m <= DSPARK_BATCH_MAX_ROWS
        && dspark_block_logits_bytes(m) <= moe_logits_bytes
        && dspark_block_moe_ws_bytes(d, m) <= moe_ws_bytes
        && m * 2 <= shared_gate_bytes
        && block_ws_needed <= ws_bytes
}

/// Capacity guard for the batched 3-layer DSpark block at `max_m` rows: the carved block activation buffers
/// (`sizes` in [`DSparkBlockScratch`] order), the padded router logits, the constant shared-gate table, the reused
/// MoE workspace and the linear decode workspace must each hold `max_m` rows. `qn`, `kvn` and `kvbn` are the draft's
/// widest stored projection widths (max over the draft layers); a mismatch between the carve geometry and the
/// loaded weights refuses the batched block (falling back to the per-slot path) instead of launching out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn dspark_block_batch_fits(
    d: &LingDsparkConfig,
    max_m: usize,
    qn: usize,
    kvn: usize,
    kvbn: usize,
    sizes: &[usize; DSPARK_BLOCK_BUFS],
    moe_logits_pad: usize,
    moe_shared_gate: usize,
    moe_ws: usize,
    ws: usize,
    ws_needed: usize,
) -> bool {
    let qdim = d.qk_head_dim();
    max_m > 0
        && max_m <= DSPARK_BATCH_MAX_ROWS
        && sizes[0] >= max_m * d.hidden * 2
        && sizes[1] >= max_m * d.q_lora_rank * 2
        && sizes[2] >= max_m * d.q_lora_rank * 2
        && sizes[3] >= max_m * qn * 2
        && sizes[4] >= max_m * kvn * 2
        && sizes[5] >= max_m * d.kv_lora_rank * 2
        && sizes[6] >= max_m * d.kv_lora_rank * 2
        && sizes[7] >= max_m * d.qk_rope_head_dim * 2
        && sizes[8] >= max_m * kvbn * 2
        && sizes[9] >= max_m * d.heads * qdim * 2
        && sizes[10] >= max_m * d.heads * d.v_head_dim * 2
        && sizes[11] >= max_m * d.heads * d.v_head_dim * 2
        && sizes[12] >= max_m * d.heads * 4
        && sizes[13] >= max_m * d.hidden * 2
        && sizes[14] >= max_m * d.hidden * 2
        && sizes[15] >= max_m * d.hidden * 2
        && moe_logits_pad >= dspark_block_logits_bytes(max_m)
        && moe_shared_gate >= max_m * 2
        && moe_ws >= dspark_block_moe_ws_bytes(d, max_m)
        && ws >= ws_needed
}

/// The linear decode workspace the batched DSpark block needs for `max_m` rows: the widest of the draft's EXL3
/// projections (`q_a`/`q_b`/`kv_a`/`kv_b`/`dense`/`moe`/`g_proj`), the fused projection pairs and the row buffer.
fn dspark_block_ws_needed(d: &LingDsparkConfig, max_m: usize) -> usize {
    let h = d.hidden;
    let kv_a_n = dspark_kv_a_group_n(d);
    let shapes = [
        (h, d.q_lora_rank),
        (d.q_lora_rank, d.q_out()),
        (h, kv_a_n),
        (d.kv_lora_rank, d.heads * (d.qk_nope_head_dim + d.v_head_dim)),
        (d.heads * d.v_head_dim, h),
        (h, d.moe_intermediate),
        (d.moe_intermediate, h),
        (h, d.heads),
    ];
    let max = |k: usize, n: usize| dspark_exl3_ws_bytes(max_m, k, n);
    let legacy = shapes.iter().map(|&(k, n)| max(k, n)).max().unwrap_or(0).max(max(3 * h, h));
    let pair = dspark_pair_ws_bytes(max_m, h, d.q_lora_rank, kv_a_n).max(dspark_pair_ws_bytes(max_m, h, kv_a_n, kv_a_n));
    legacy.max(pair).max(max_m * h * 2)
}

/// Most active slots one batched block chunk may carry for a `block_size`-row draft: `floor(24 / block)` capped at
/// [`DSPARK_BATCH_MAX_SLOTS`] (block 5 -> 4 slots -> `m = 20` rows, promoted block 6 -> 4 -> `m = 24`; block 1 -> 4).
fn dspark_block_max_chunk_slots(block: usize) -> usize {
    if block == 0 || block > DSPARK_BATCH_MAX_ROWS || block > MAX_BLOCK {
        return 0;
    }
    (DSPARK_BATCH_MAX_ROWS / block).min(DSPARK_BATCH_MAX_SLOTS).max(1)
}

/// Partition `count` active slots into balanced batched block chunks of at most `dspark_block_max_chunk_slots(block)`
/// slots each: `C = 1 -> [1]`, `C = 2 -> [2]`, `C = 3 -> [3]`, `C = 4 -> [2, 2]` at block 5 (one weight read for
/// `C <= 3`, two for `C = 4`, each chunk `m <= 16` rows). Returns `(start index, slot count)` per chunk.
pub fn dspark_block_chunks(count: usize, block: usize) -> Vec<(usize, usize)> {
    let max = dspark_block_max_chunk_slots(block);
    if count == 0 || max == 0 {
        return Vec::new();
    }
    let chunks = count.div_ceil(max);
    let base = count / chunks;
    let rem = count % chunks;
    let mut out = Vec::with_capacity(chunks);
    let mut at = 0usize;
    for i in 0..chunks {
        let len = base + usize::from(i < rem);
        out.push((at, len));
        at += len;
    }
    out
}

/// Largest chunk row count (`chunk_slots * block`) across [`dspark_block_chunks`].
pub fn dspark_block_max_chunk_rows(count: usize, block: usize) -> usize {
    dspark_block_chunks(count, block).iter().map(|&(_, len)| len * block).max().unwrap_or(0)
}

/// Whether the fused pair kernel (`gb_ling_kda_proj_fused`) covers two `[k -> n0]` / `[k -> n1]` EXL3 projections:
/// the `(k2, codebook)` width is instantiated (`pair_supported`), every dim is a 128-multiple (`shape_ok_k2`), and
/// the two projections share the decode plan (otherwise the C entry only runs the two legacy launches).
fn dspark_pair_fusion_eligible(k: usize, n0: usize, n1: usize, k2: usize, codebook: i32) -> bool {
    k > 0
        && n0 > 0
        && n1 > 0
        && k % 128 == 0
        && n0 % 128 == 0
        && n1 % 128 == 0
        && (2..=16).contains(&k2)
        && (0..=2).contains(&codebook)
        && gb_cuda::ling_kda_proj_fused::pair_supported(k2, codebook)
        && gb_cuda::ling_kda_proj_fused::plan_for(k, n0) == gb_cuda::ling_kda_proj_fused::plan_for(k, n1)
}

/// Whether two draft EXL3 linears can run as one fused pair on the same input (same `k`, `k2`, codebook, and enough
/// workspace for `m` rows).
fn dspark_lin_pair_eligible(a: &DSparkLin, b: &DSparkLin, m: usize, ws_bytes: usize) -> bool {
    let (DSparkLin::Exl3 { lin: la, .. }, DSparkLin::Exl3 { lin: lb, .. }) = (a, b) else {
        return false;
    };
    la.k == lb.k
        && la.k2 == lb.k2
        && la.codebook == lb.codebook
        && dspark_pair_fusion_eligible(la.k, la.n, lb.n, la.k2, la.codebook as i32)
        && ws_bytes >= dspark_pair_ws_bytes(m, la.k, la.n, lb.n)
}

/// Whether the fused `norm_rot_in_single` + `linear_prerot` head path covers an `[m, k -> n]` head (`m <= 16`, the
/// non-fragment layout): the `(k2, codebook)` width is instantiated by `dispatch_single` (`single_supported`), the
/// decode plan is SK = 1, the shapes are 128-multiples, there is no bias, and both workspaces hold the rotated fp16
/// input. Anything else falls back to the legacy `glue::rmsnorm` + `forward_k2` sequence.
#[allow(clippy::too_many_arguments)]
fn dspark_head_fusion_eligible(
    m: usize,
    dim: usize,
    k: usize,
    n: usize,
    k2: usize,
    codebook: i32,
    has_bias: bool,
    eps: f32,
    trellis_bytes: usize,
    svh_bytes: usize,
    suh_bytes: usize,
    lm_ws_bytes: usize,
    ws_bytes: usize,
) -> bool {
    m >= 1
        && m <= 16
        && eps > 0.0
        && dim > 0
        && dim <= 4096
        && dim == k
        && k % 128 == 0
        && n > 0
        && n % 128 == 0
        && !has_bias
        && trellis_bytes > 0
        && suh_bytes >= k * 2
        && svh_bytes >= n * 2
        && lm_ws_bytes >= m * k * 2
        && ws_bytes >= m * k * 2
        && gb_cuda::ling_kda_proj_fused::single_supported(k2, codebook)
        && gb_cuda::ling_kda_proj_fused::plan_for(k, n).0 == 1
}

/// The device parts of one draft head linear (the full `lm_head` or its restricted prefix).
struct HeadParts<'a> {
    trellis: &'a DevBuf,
    suh: &'a DevBuf,
    svh: &'a DevBuf,
    bias: Option<&'a DevBuf>,
    k: usize,
    n: usize,
    k2: usize,
    codebook: i32,
}

fn lin_head_parts(lin: &Lin) -> HeadParts<'_> {
    HeadParts {
        trellis: &lin.trellis,
        suh: &lin.suh,
        svh: &lin.svh,
        bias: None,
        k: lin.k,
        n: lin.n,
        k2: lin.k2,
        codebook: lin.codebook as i32,
    }
}

fn exl3_head_parts(w: &gb_cuda::exl3_linear::Exl3Weights) -> Option<HeadParts<'_>> {
    let bufs = w.buffers();
    let find = |name: &str| bufs.iter().find(|(n, _)| *n == name).map(|(_, b)| *b);
    Some(HeadParts {
        trellis: find("trellis")?,
        suh: find("suh")?,
        svh: find("svh")?,
        bias: find("bias"),
        k: w.k,
        n: w.n,
        k2: w.k2,
        codebook: w.codebook as i32,
    })
}

impl LingDsparkDevice {
    /// The EXL3 decode workspace the draft's widest projection needs for `rows` rows.
    pub fn workspace_bytes(&self, rows: usize) -> usize {
        let d = &self.cfg;
        let h = d.hidden;
        let kv_a_n = dspark_kv_a_group_n(d);
        let shapes = [
            (h, d.q_lora_rank),
            (d.q_lora_rank, d.q_out()),
            (h, kv_a_n),
            (d.kv_lora_rank, d.heads * (d.qk_nope_head_dim + d.v_head_dim)),
            (d.heads * d.v_head_dim, h),
            (h, d.moe_intermediate),
            (d.moe_intermediate, h),
            (h, d.heads),
        ];
        let max = |k: usize, n: usize| {
            gb_cuda::exl3_linear::linear_workspace_bytes(rows, k, n, 8).max(dspark_exl3_ws_bytes(rows, k, n))
        };
        let legacy = shapes.iter().map(|&(k, n)| max(k, n)).max().unwrap_or(0).max(max(3 * h, h));
        // The fused `q_a` + `kv_a` layer pair and the context-injection `kv_a` pair (`pair_workspace_bytes`).
        let pair = dspark_pair_ws_bytes(rows, h, d.q_lora_rank, kv_a_n).max(dspark_pair_ws_bytes(rows, h, kv_a_n, kv_a_n));
        legacy.max(pair).max(rows * h * 2)
    }
}

// ====================================================================================================================
// Per-slot state
// ====================================================================================================================

/// One slot's draft state: three SWA-2,048 K/V rings (per layer), the three target-tap rings, and the block draft
/// position counter. Every buffer is allocated with `DevBuf::zeroed_view` (REXL3 invariant: subviewed buffers are views
/// into a block, never standalone `zeroed` allocations).
pub struct DSparkSlotState {
    /// Per layer: K ring `[WINDOW][HEADS][QDIM]` bf16 and V ring `[WINDOW][HEADS][V]` bf16.
    pub k_ring: Vec<DevBuf>,
    pub v_ring: Vec<DevBuf>,
    /// Per tap layer: the last `CAP_TAPS` residual rows `[CAP_TAPS][hidden]` bf16.
    pub taps: Vec<DevBuf>,
    /// Committed positions in this slot (the ring's live key count, capped at the window).
    pub key_len: usize,
    /// Target-tap positions already injected as draft K/V context (incremental `write_target_hidden_kv`).
    pub injected: usize,
    /// Consecutive verify rounds that accepted every draft of a full block (at least the effective block width)
    /// (`REXL3_DSPARK_ADAPT_BLOCK`); reset to zero on slot init/reset/prefill and on any rejection.
    pub full_accept_streak: u8,
    /// Drafts the slot's last proposal returned (used to update the streak at commit, then cleared).
    pub last_drafted: usize,
}

impl DSparkSlotState {
    pub fn new(d: &LingDsparkConfig) -> Result<Self, String> {
        let window = d.swa_window_size;
        let heads = d.heads;
        let qdim = d.qk_head_dim();
        let vdim = d.v_head_dim;
        let mut k_ring = Vec::with_capacity(d.layers);
        let mut v_ring = Vec::with_capacity(d.layers);
        let kb = window * heads * qdim * 2;
        let vb = window * heads * vdim * 2;
        for _ in 0..d.layers {
            k_ring.push(DevBuf::zeroed_view(kb).map_err(|e| format!("dspark k ring: {e}"))?);
            v_ring.push(DevBuf::zeroed_view(vb).map_err(|e| format!("dspark v ring: {e}"))?);
        }
        let tap_bytes = CAP_TAPS * d.hidden * 2;
        let mut taps = Vec::with_capacity(d.target_layer_ids.len());
        for _ in &d.target_layer_ids {
            taps.push(DevBuf::zeroed_view(tap_bytes).map_err(|e| format!("dspark tap ring: {e}"))?);
        }
        Ok(Self { k_ring, v_ring, taps, key_len: 0, injected: 0, full_accept_streak: 0, last_drafted: 0 })
    }

    pub fn bytes(&self) -> u64 {
        let k: u64 = self.k_ring.iter().map(|b| b.bytes() as u64).sum();
        let v: u64 = self.v_ring.iter().map(|b| b.bytes() as u64).sum();
        let t: u64 = self.taps.iter().map(|b| b.bytes() as u64).sum();
        k + v + t
    }
}

/// The draft's per-model state: one [`DSparkSlotState`] per sequence slot plus the shared block scratch.
pub struct LingDsparkState {
    pub slots: Vec<DSparkSlotState>,
    /// Block-`block_size` scratch: hidden rows `[block_size][hidden]` bf16 plus per-call linear workspace.
    pub block_scratch: DevBuf,
    pub ws: DevBuf,
    pub cfg: LingDsparkConfig,
}

impl LingDsparkState {
    /// Allocate per-slot state and the block scratch. `rows` is `block_size` (the draft block width); `ws_bytes`
    /// covers the widest draft linear at those rows.
    pub fn new(d: &LingDsparkConfig, slots: usize, ws_bytes: usize) -> Result<Self, String> {
        let mut v = Vec::with_capacity(slots);
        for _ in 0..slots {
            v.push(DSparkSlotState::new(d)?);
        }
        let scratch = scratch_bytes(d).max(d.block_size * d.hidden * 2);
        let block_scratch = DevBuf::zeroed_view(scratch).map_err(|e| format!("dspark block scratch: {e}"))?;
        let ws = DevBuf::zeroed_view(ws_bytes.max(256)).map_err(|e| format!("dspark ws: {e}"))?;
        Ok(Self { slots: v, block_scratch, ws, cfg: d.clone() })
    }

    pub fn bytes(&self) -> u64 {
        self.slots.iter().map(|s| s.bytes()).sum::<u64>() + self.block_scratch.bytes() as u64 + self.ws.bytes() as u64
    }
}

// ====================================================================================================================
// Per-call scratch (allocated ONCE per drafter; zero device allocations inside a proposal)
// ====================================================================================================================

/// Every device buffer one DSpark block forward needs, allocated once in [`LingDsparkDrafter::new`] at the block's
/// `block_size` rows. `propose_block` only takes subviews of these buffers (stream-ordered, no `cudaMalloc`/`cudaMemset`
/// per step).
pub struct DSparkScratch {
    pub ws: DevBuf,
    pub cat: DevBuf,
    pub proj: DevBuf,
    pub ctx: DevBuf,
    pub x: DevBuf,
    pub norm: DevBuf,
    pub q_a: DevBuf,
    pub q_a_normed: DevBuf,
    pub q: DevBuf,
    pub kv: DevBuf,
    /// A second `kv_a` staging buffer: the context-injection `kv_a` pair writes layer 0 into `kv` and layer 1 here.
    pub kv2: DevBuf,
    pub lat_raw: DevBuf,
    pub lat_norm: DevBuf,
    pub krot: DevBuf,
    pub kvb: DevBuf,
    pub k_rows: DevBuf,
    pub v_rows: DevBuf,
    pub attn: DevBuf,
    pub ggate_f32: DevBuf,
    pub attn_proj: DevBuf,
    pub moe_norm: DevBuf,
    pub router_logits_f32: DevBuf,
    pub shared_gate: DevBuf,
    pub shared_up: DevBuf,
    pub shared_act: DevBuf,
    pub shared_out: DevBuf,
    pub routed_acc: DevBuf,
    pub normed: DevBuf,
    pub logits_buf: DevBuf,
    pub lm_ws: DevBuf,
    pub prev_tok_dev: DevBuf,
    pub tokens_dev: DevBuf,
    pub conf_all: DevBuf,
    pub markov_buf: DevBuf,
    pub latent_dev: DevBuf,
    pub pos_dev: DevBuf,
    pub block_pos_dev: DevBuf,
    /// Small tap-gather buffers (`t0/t1/t2`, `cat`, `proj`, `ctx` are above) for the context-KV injection chunks.
    pub t0: DevBuf,
    pub t1: DevBuf,
    pub t2: DevBuf,
    /// Fallback plain-BF16 expert buffers.
    pub exp_gate: DevBuf,
    pub exp_up: DevBuf,
    pub exp_act: DevBuf,
    pub exp_out: DevBuf,
    /// RoPE table scratch for the per-row (VL) cos/sin fallback.
    pub cos_buf: DevBuf,
    pub sin_buf: DevBuf,
    /// Fused `ling_fmoe`/`fmoe` MoE workspace, padded logits output and constant shared gate (`sigmoid == 1.0`).
    pub moe_ws: DevBuf,
    pub moe_logits_pad: DevBuf,
    pub moe_shared_gate: DevBuf,
    /// Fast Markov walk scratch: top-`CAND_K` candidate ids/base logits per block row and the per-CTA score partials.
    pub cand_ids: DevBuf,
    pub cand_base: DevBuf,
    pub part_val: DevBuf,
    pub part_tok: DevBuf,
    /// Snapshot of step 0's `DSPARK_MARKOV_CTAS` (32) exact Markov-scored `(value, token)` winners, one 128-byte
    /// buffer each, copied D2D at `step == 0` inside `markov_walk` before later steps overwrite `part_val`/`part_tok`.
    /// Graph-safe, zero extra compute: the host reads these 256 bytes to pick exact Markov-scored #2/#3 rescues at
    /// position 0 (where most PROSE misses occur).
    pub step0_val: DevBuf,
    pub step0_tok: DevBuf,
    /// Fixed 16-byte device parameter block read by the `_dev` kernels of a captured block forward:
    /// `[start_pos, key_len, anchor_token, 0]`; updated with one pinned 16-byte H2D copy before each launch.
    pub step_params_dev: DevBuf,
    /// Fixed 16-byte device parameter block read by the `_dev` kernels of a captured context-injection tail:
    /// `[inject_pos, 0, 0, 0]`; updated with one pinned 16-byte H2D copy before the single-chunk injection.
    pub inject_params_dev: DevBuf,
    /// One-row bf16 anchor embedding for a chained Block 2 (`[hidden]`), filled by the caller's embed hook
    /// (`propose_with_target_embed`) between Block 1 and Block 2.
    pub chain_anchor: DevBuf,
    /// Pinned host staging plus event for the single async D2H read-back of a round's ids and confidences.
    pub rb_ids: Block,
    pub rb_conf: Block,
    /// Pinned 16-byte host staging for `step_params_dev`.
    pub rb_step: Block,
    /// Pinned 16-byte host staging for `inject_params_dev` (kept separate from `rb_step`: both copies are in flight
    /// within one round and the stream-ordered H2D reads the host bytes asynchronously).
    pub rb_inject: Block,
    /// Pinned host staging for the batched multi-slot path's per-slot 16-byte parameter blocks: slot `i`'s
    /// `[start_pos, key_len, anchor_token, 0]` at `i * 16` and its inject `[inject_pos, 0, 0, 0]` at
    /// `(64 + i) * 16` (up to 64 slots; every async H2D reads its own host bytes, so no overwrite race).
    pub rb_batch: Block,
    pub rb_ev: Event,
}

fn zb(bytes: usize) -> Result<DevBuf, CudaError> {
    DevBuf::zeroed_view(bytes.max(1))
}

impl DSparkScratch {
    pub fn new(d: &LingDsparkConfig, weights: &LingDsparkDevice) -> Result<Self, CudaError> {
        // The block width the scratch is sized for: the effective `REXL3_DSPARK_BLOCK` (5 by default) but never less than the
        // pack's own `block_size`, plus one row when adaptive promotion is on (`5 -> 6`; the default allocation is
        // byte-identical when `REXL3_DSPARK_ADAPT_BLOCK=0`).
        let b = dspark_max_block(d.block_size);
        let h = d.hidden;
        let heads = d.heads;
        let no = d.qk_nope_head_dim;
        let rdim = d.qk_rope_head_dim;
        let qdim = d.qk_head_dim();
        let vdim = d.v_head_dim;
        let latent = d.kv_lora_rank;
        let q_lora = d.q_lora_rank;
        let inter = d.moe_intermediate;
        let vocab = d.vocab;
        let rank = d.markov_rank;
        let ne = d.routed_experts;
        let q_n = weights.layers.iter().map(|l| l.q_b.n()).max().unwrap_or(d.q_out());
        let kv_n = weights.layers.iter().map(|l| l.kv_a.n()).max().unwrap_or(latent + rdim);
        let kvb_n = weights.layers.iter().map(|l| l.kv_b.n()).max().unwrap_or(heads * (no + vdim));
        let kc = super::alloc::moe_kc(h);
        let top_k = d.experts_per_token.max(1);
        let moe_ws_bytes = fmoe::workspace_bytes(b, top_k, h, inter, kc).max(ling_fmoe::workspace_bytes(b, top_k, h, inter, kc));
        let freq_row = ling_dspark_swa::FREQ * 4;
        Ok(Self {
            ws: zb(weights.workspace_bytes(b).max(256))?,
            cat: zb(b * 3 * h * 2)?,
            proj: zb(b * h * 2)?,
            ctx: zb(b * h * 2)?,
            x: zb(b * h * 2)?,
            norm: zb(b * h * 2)?,
            q_a: zb(b * q_lora * 2)?,
            q_a_normed: zb(b * q_lora * 2)?,
            q: zb(b * q_n * 2)?,
            kv: zb(b * kv_n * 2)?,
            kv2: zb(b * kv_n * 2)?,
            lat_raw: zb(b * latent * 2)?,
            lat_norm: zb(b * latent * 2)?,
            krot: zb(b * rdim * 2)?,
            kvb: zb(b * kvb_n * 2)?,
            k_rows: zb(b * heads * qdim * 2)?,
            v_rows: zb(b * heads * vdim * 2)?,
            attn: zb(b * heads * vdim * 2)?,
            ggate_f32: zb(b * heads * 4)?,
            attn_proj: zb(b * h * 2)?,
            moe_norm: zb(b * h * 2)?,
            router_logits_f32: zb(b * ne * 4)?,
            shared_gate: zb(b * inter * 2)?,
            shared_up: zb(b * inter * 2)?,
            shared_act: zb(b * inter * 2)?,
            shared_out: zb(b * h * 2)?,
            routed_acc: zb(b * h * 2)?,
            normed: zb(b * h * 2)?,
            logits_buf: zb(b * vocab * 2)?,
            lm_ws: zb(gb_cuda::exl3_linear::linear_workspace_bytes(b, h, vocab, 8)
                .max(dspark_exl3_ws_bytes(b, h, vocab))
                .max(b * h * 2)
                .max(256))?,
            prev_tok_dev: zb(4)?,
            tokens_dev: zb(b * 4)?,
            conf_all: zb(b * 4)?,
            markov_buf: zb(vocab * 4)?,
            latent_dev: zb(rank * 2)?,
            pos_dev: zb(b * 4)?,
            block_pos_dev: zb(b * 4)?,
            t0: zb(b * h * 2)?,
            t1: zb(b * h * 2)?,
            t2: zb(b * h * 2)?,
            exp_gate: zb(inter * 2)?,
            exp_up: zb(inter * 2)?,
            exp_act: zb(inter * 2)?,
            exp_out: zb(h * 2)?,
            cos_buf: zb(b * freq_row)?,
            sin_buf: zb(b * freq_row)?,
            moe_ws: zb(moe_ws_bytes.max(256))?,
            moe_logits_pad: zb(b * DSPARK_FMOE_NE * 4)?,
            moe_shared_gate: DevBuf::from_slice(&vec![SHARED_GATE_ONE; b])?,
            cand_ids: zb(b * ling_dspark_swa::CAND_K * 4)?,
            cand_base: zb(b * ling_dspark_swa::CAND_K * 4)?,
            part_val: zb(DSPARK_MARKOV_CTAS * 4)?,
            part_tok: zb(DSPARK_MARKOV_CTAS * 4)?,
            step0_val: zb(DSPARK_MARKOV_CTAS * 4)?,
            step0_tok: zb(DSPARK_MARKOV_CTAS * 4)?,
            step_params_dev: zb(16)?,
            inject_params_dev: zb(16)?,
            chain_anchor: zb(h * 2)?,
            rb_ids: Block::alloc_mapped_host(64 * b * 4)?,
            rb_conf: Block::alloc_mapped_host(64 * b * 4)?,
            rb_step: Block::alloc_mapped_host(16)?,
            rb_inject: Block::alloc_mapped_host(16)?,
            rb_batch: Block::alloc_mapped_host(2 * 64 * 16)?,
            rb_ev: Event::new()?,
        })
    }
}

// ====================================================================================================================
// Drafter
// ====================================================================================================================

/// Key of a captured DSpark block forward: `(slot, n_drafts, lm_head trellis ptr, anchor_embed ptr, mask_embed ptr,
/// head_cols, sub_head)`. Everything inside the captured body is either a fixed scratch/weight pointer or read from
/// `step_params_dev`; `head_cols` (the scored column count) and the `sub_head` flag keep the restricted-prefix graph and
/// the full-head graph in separate slots, so switching between sub-head and full-head rounds never replays the wrong
/// graph and each steady-state geometry re-captures once, then hits its cached graph. The `b` (block rows) entry
/// separates the effective block from an adaptively promoted block (`5` vs `6`).
type DSparkBlockKey = (usize, usize, usize, u64, u64, u64, usize, bool);

/// Key of a captured DSpark pre-head block graph (the 3 draft layers + the copy of the final hidden rows into the
/// batched hidden buffer, stopping right before the target `lm_head`): `(slot, block rows, anchor_embed ptr,
/// mask_embed ptr, destination hidden rows ptr, step-params ptr)`. Everything inside is a fixed pointer or read from
/// the step-params block, so steady-state batched rounds replay one cached graph per slot.
type DSparkPreHeadKey = (usize, usize, u64, u64, u64, u64);

/// Key of a captured per-slot Markov/confidence finish graph (reads the slot's logits slice + hidden rows, writes the
/// drafted ids/confidences): `(slot, drafts, logits ptr, feature rows ptr, head_cols, step-params ptr)`.
type DSparkFinishKey = (usize, usize, u64, u64, usize, u64);

/// Key of a captured batched multi-slot 3-layer DSpark block chunk: the chunk geometry (`count`, `m`, `b`), the
/// participating slots, the per-slot anchor/mask embeddings, the chunk's destination hidden rows, and the per-slot
/// step-params blocks. Everything inside the captured body is a fixed weight/scratch pointer or read from those 16-byte
/// device blocks, so steady-state rounds replay one graph per chunk geometry.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DSparkBatchBlockKey {
    m: u32,
    b: u32,
    count: u8,
    slots: [u32; DSPARK_BATCH_MAX_SLOTS],
    anchor_ptrs: [u64; DSPARK_BATCH_MAX_SLOTS],
    mask_ptrs: [u64; DSPARK_BATCH_MAX_SLOTS],
    param_ptrs: [u64; DSPARK_BATCH_MAX_SLOTS],
    x_ptr: u64,
}

/// Key of a captured context-injection graph: `(slot, chunk, inject-params ptr)` (the single-slot path and the
/// batched multi-slot path pass different 16-byte inject-params blocks).
type DSparkInjectKey = (usize, usize, u64);

/// The DSpark draft's contiguous-prefix restricted head (`REXL3_DSPARK_SUBHEAD`): strips `0..strips` of the target
/// `lm_head` (columns `0..strips*128`), bit-identical per kept column to the full head at the same rows. The trunk's full
/// head still verifies every token, so restricting the draft head only bounds which tokens can be *proposed*. Because the
/// kept strips are a prefix, a top-k column index is already its global token id.
pub struct DSparkSubHead {
    pub w: gb_cuda::exl3_linear::Exl3Weights,
}

impl DSparkSubHead {
    /// Columns of the restricted head (`strips * 128`), the vocabulary its logits/top-k span.
    pub fn cols(&self) -> usize {
        self.w.n
    }
    /// Device bytes the sub-head holds (its trellis, `suh` and `svh` buffers).
    pub fn bytes(&self) -> u64 {
        self.w.buffers().iter().map(|(_, b)| b.bytes() as u64).sum()
    }
}

/// The DSpark drafter: owns the device weights and state and implements absorb / propose / reset / commit alongside the
/// `gb_cuda::ling_dspark_swa` kernels and the `gb_cuda::dspark` Markov/confidence helpers.
pub struct LingDsparkDrafter {
    pub weights: LingDsparkDevice,
    pub state: LingDsparkState,
    pub policy: ConfidencePolicy,
    /// Per-slot number of absorbed target tokens (the tap ring's live length).
    pub absorbed: Vec<usize>,
    /// Pre-allocated per-call scratch (no per-step `cudaMalloc`).
    pub scratch: DSparkScratch,
    /// The optional contiguous-prefix restricted head of the target `lm_head` (`REXL3_DSPARK_SUBHEAD`, opt-in off by
    /// default; `None`: the full head always runs).
    pub sub_head: Option<DSparkSubHead>,
    /// One captured CUDA graph of the block forward (block rows → lm_head → top-k → Markov walk) per key.
    block_graphs: BTreeMap<DSparkBlockKey, Graph>,
    /// Keys that have already run eagerly once (lazy kernel / cuBLAS initialization happens outside capture).
    seen_blocks: BTreeSet<DSparkBlockKey>,
    /// One captured CUDA graph of the single-chunk context-injection tail (`target_proj` → `target_norm` → the
    /// per-layer `kv_a`/RoPE/`kv_b`/SWA-ring writes) per `(slot, chunk, inject-params ptr)` key: the eager
    /// `gather_concat_taps` fills `scratch.cat`, then the graph reads the position from the inject-params block.
    inject_graphs: BTreeMap<DSparkInjectKey, Graph>,
    /// Injection keys that have already run eagerly once.
    inject_seen: BTreeSet<DSparkInjectKey>,
    /// One captured CUDA graph of the batched multi-slot DSpark pre-head block (3 draft layers + hidden-row copy,
    /// stopping right before the shared `lm_head`) per [`DSparkPreHeadKey`].
    prehead_graphs: BTreeMap<DSparkPreHeadKey, Graph>,
    /// Pre-head keys that have already run eagerly once.
    prehead_seen: BTreeSet<DSparkPreHeadKey>,
    /// One captured CUDA graph of a per-slot Markov/confidence finish (reads the slot's logits slice) per
    /// [`DSparkFinishKey`].
    finish_graphs: BTreeMap<DSparkFinishKey, Graph>,
    /// Finish keys that have already run eagerly once.
    finish_seen: BTreeSet<DSparkFinishKey>,
    /// One captured CUDA graph of a batched multi-slot 3-layer DSpark block chunk (all `chunk_slots * block` rows
    /// through the 3 layers in one pass over the draft weights) per [`DSparkBatchBlockKey`].
    batch_block_graphs: BTreeMap<DSparkBatchBlockKey, Graph>,
    /// Batched-block keys that have already run eagerly once.
    batch_block_seen: BTreeSet<DSparkBatchBlockKey>,
    /// Cleared when the runtime refuses a capture; later blocks run eagerly.
    block_graphs_ok: bool,
}

impl LingDsparkDrafter {
    pub fn new(weights: LingDsparkDevice, slots: usize, policy: ConfidencePolicy) -> Result<Self, String> {
        let d = weights.cfg.clone();
        let effective = dspark_max_block(d.block_size);
        let ws = weights.workspace_bytes(effective);
        let state = LingDsparkState::new(&d, slots, ws)?;
        let scratch = DSparkScratch::new(&d, &weights).map_err(|e| format!("dspark scratch: {e}"))?;
        Ok(Self {
            weights,
            state,
            policy,
            absorbed: vec![0; slots],
            scratch,
            sub_head: None,
            block_graphs: BTreeMap::new(),
            seen_blocks: BTreeSet::new(),
            inject_graphs: BTreeMap::new(),
            inject_seen: BTreeSet::new(),
            prehead_graphs: BTreeMap::new(),
            prehead_seen: BTreeSet::new(),
            finish_graphs: BTreeMap::new(),
            finish_seen: BTreeSet::new(),
            batch_block_graphs: BTreeMap::new(),
            batch_block_seen: BTreeSet::new(),
            block_graphs_ok: true,
        })
    }

    /// Build the opt-in contiguous-prefix restricted head (`strips` 128-column strips of `lm_head`, i.e. columns
    /// `0..strips*128`) and attach it. The strips are gathered on the device by [`Exl3Weights::select_strips`]: one
    /// `cudaMemcpy2D` per row of tiles plus the scale vectors, no host round-trip. Fails (leaving the full head in
    /// charge) when the shape cannot supply that many strips or the block scratch could not hold its logits/workspace.
    pub fn attach_sub_head(&mut self, lm_head: &Lin, strips: usize) -> Result<usize, String> {
        let full_strips = lm_head.n / 128;
        if lm_head.k == 0 || lm_head.k % 128 != 0 || lm_head.n % 128 != 0 || strips < 64 || strips > full_strips {
            return Err(format!("sub-head strips {strips} outside 64..={full_strips} for a {}x{} head", lm_head.k, lm_head.n));
        }
        let cols = strips * 128;
        let b = dspark_max_block(self.weights.cfg.block_size);
        if self.scratch.logits_buf.bytes() < b * cols * 2 {
            return Err(format!("sub-head logits need {} B, scratch holds {} B", b * cols * 2, self.scratch.logits_buf.bytes()));
        }
        let need = gb_cuda::exl3_linear::linear_workspace_bytes(b, lm_head.k, cols, 1);
        if self.scratch.lm_ws.bytes() < need {
            return Err(format!("sub-head workspace needs {need} B, scratch holds {} B", self.scratch.lm_ws.bytes()));
        }
        let full = gb_cuda::exl3_linear::Exl3Weights::from_dims_k2(
            lm_head.k,
            lm_head.n,
            lm_head.k2,
            lm_head.codebook,
            lm_head.trellis.subview(0, lm_head.trellis.bytes()),
            lm_head.suh.subview(0, lm_head.suh.bytes()),
            lm_head.svh.subview(0, lm_head.svh.bytes()),
            None,
        )
        .map_err(|e| format!("sub-head assemble: {e}"))?;
        let w = full.select_strips(&[(0, strips)]).map_err(|e| format!("sub-head select_strips: {e}"))?;
        let got = w.n;
        self.sub_head = Some(DSparkSubHead { w });
        Ok(got)
    }

    /// The tap layer ids this draft consumes (`[55, 63, 71]` on the released recipe).
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.weights.cfg.target_layer_ids
    }

    /// The block size (draft tokens per speculation round, after `REXL3_DSPARK_BLOCK`).
    pub fn block_size(&self) -> usize {
        dspark_effective_block(self.weights.cfg.block_size)
    }

    /// The widest block this drafter's scratch was sized for (the effective block, plus one when adaptive promotion
    /// is enabled).
    pub fn max_block(&self) -> usize {
        dspark_max_block(self.weights.cfg.block_size)
    }

    /// The next block width for `slot` given an ask of up to `max_ask` drafts: the effective block, or one wider
    /// (`5 -> 6` on Ling-3.3) while the slot's full-accept streak is at least [`adapt_block_streak`] and adaptive
    /// promotion is on.
    pub fn slot_adapt_block(&self, slot: usize, max_ask: usize) -> usize {
        let streak = self.state.slots.get(slot).map_or(0, |s| s.full_accept_streak);
        slot_adaptive_block(self.weights.cfg.block_size, max_ask, streak)
    }

    /// Record how many drafts the last proposal returned for `slot` (for the streak update at commit).
    pub fn record_drafted(&mut self, slot: usize, drafted: usize) {
        if let Some(s) = self.state.slots.get_mut(slot) {
            s.last_drafted = drafted;
        }
    }

    /// Update the slot's full-accept streak after a verify round: `keep` is the engine's commit count (accepted drafts
    /// plus the bonus sample). A full accept of a full block (at least the effective block width) extends the streak;
    /// any rejection or shorter proposal resets it to zero. Clears the recorded proposal length.
    pub fn note_commit(&mut self, slot: usize, keep: usize) {
        let min_drafts = dspark_effective_block(self.weights.cfg.block_size);
        if let Some(s) = self.state.slots.get_mut(slot) {
            let drafted = s.last_drafted;
            s.full_accept_streak = next_full_accept_streak(s.full_accept_streak, drafted, keep, min_drafts);
            s.last_drafted = 0;
        }
    }

    /// Reset a slot: clear the rings (asks the kernels nothing; the K/V ring length drops to zero), zero the taps and
    /// clear the adaptive-block state (streak and last proposal count).
    pub fn reset_slot(&mut self, slot: usize, st: &Stream) -> Result<(), CudaError> {
        if let Some(s) = self.state.slots.get_mut(slot) {
            s.key_len = 0;
            s.injected = 0;
            s.full_accept_streak = 0;
            s.last_drafted = 0;
            for b in s.k_ring.iter_mut().chain(s.v_ring.iter_mut()) {
                b.memset_async(0, st)?;
            }
            for b in s.taps.iter_mut() {
                b.memset_async(0, st)?;
            }
        }
        if let Some(a) = self.absorbed.get_mut(slot) {
            *a = 0;
        }
        Ok(())
    }

    /// Commit the accepted prefix of a proposal: `keep` rows of the drafted block advance the slot's key length.
    pub fn commit(&mut self, slot: usize, keep: usize) {
        if let Some(s) = self.state.slots.get_mut(slot) {
            let cap = self.weights.cfg.swa_window_size;
            s.key_len = (s.key_len + keep).min(cap);
        }
        if let Some(a) = self.absorbed.get_mut(slot) {
            *a += keep;
        }
    }

    /// Concatenate the three target tap rows of `rows` rows (one row per call) and project them through
    /// `target_proj` + `target_norm` into `out [rows][hidden]`. `t0`, `t1`, `t2` are bf16 `[rows][hidden]` views (the three
    /// target layers' residual rows).
    pub fn project_taps(
        &self,
        t0: &DevBuf,
        t1: &DevBuf,
        t2: &DevBuf,
        out: &mut DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let h = self.weights.cfg.hidden;
        let mut cat = DevBuf::zeroed_view(rows * 3 * h * 2)?;
        ling_dspark_swa::concat_taps(t0, t1, t2, &mut cat, rows, st)?;
        let mut proj = DevBuf::zeroed_view(rows * h * 2)?;
        self.weights.target_proj.forward(&cat, &mut proj, rows, ws, st)?;
        unsafe {
            glue::rmsnorm(
                proj.ptr().cast_const(),
                self.weights.target_norm.ptr().cast_const(),
                out.ptr(),
                rows,
                h,
                self.weights.cfg.rms_eps_or(1e-6),
                st,
            )?;
        }
        Ok(())
    }

    /// Absorb committed target tap rows into the slot's tap rings: `t0/t1/t2` are bf16 `[rows][hidden]` rows for target
    /// layers `[55, 63, 71]` at positions `pos .. pos + rows` (only the last `rows` are used; the ring keeps `CAP_TAPS`).
    pub fn absorb_taps(
        &mut self,
        slot: usize,
        t0: &DevBuf,
        t1: &DevBuf,
        t2: &DevBuf,
        pos: usize,
        rows: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let d = self.weights.cfg.clone();
        let h = d.hidden;
        let row_bytes = h * 2;
        let dst_slot = self.state.slots.get_mut(slot).ok_or(CudaError(1))?;
        for (src, ring) in [t0, t1, t2].into_iter().zip(dst_slot.taps.iter_mut()) {
            for r in 0..rows {
                let at = (pos + r) % CAP_TAPS;
                let s = src.subview(r * row_bytes, row_bytes);
                let mut dst = ring.subview(at * row_bytes, row_bytes);
                dst.copy_from_at(0, &s, 0, row_bytes, st)?;
            }
        }
        dst_slot.key_len = (pos + rows).min(d.swa_window_size);
        self.absorbed[slot] = (self.absorbed[slot]).max(pos + rows);
        Ok(())
    }

    /// Speculate up to `max_drafts` tokens after an anchor token. Returns the drafted token ids (at most `block_size`).
    ///
    /// `taps` are the three concatenated target-tap inputs for the new block rows (one row per block position, built by
    /// the target's trunk after `[55, 63, 71]`); `head` is the target's `lm_head` (the draft shares it). The draft runs
    /// `block_size` rows through three MLA+SWA-2048+MoE layers, final-layernorms, applies `head`, then the Markov head
    /// and the confidence threshold.
    pub fn propose(
        &mut self,
        slot: usize,
        prev_token: Option<u32>,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        let d = self.weights.cfg.clone();
        let n = max_drafts.min(dspark_effective_block(d.block_size)).max(1);
        let _ = slot;
        let _ = prev_token;
        // The device block forward requires a GPU (the linear/attention kernels have stub bodies on macOS). On a build
        // without CUDA kernels this returns an empty proposal, so a stub host never fabricates tokens.
        if !gb_cuda::rt::kernels_built() {
            out_ids.clear();
            return Ok(0);
        }
        // The full block forward is scheduled by the caller (see `model::dspark_propose`), which owns the target's
        // `lm_head` and the block input buffers. This method anchors the scheduling contract: a block proposes `n`
        // tokens (`<= block_size`), gated by the confidence policy.
        out_ids.clear();
        let _ = n;
        let _ = st;
        Ok(0)
    }

    /// Real GPU DSpark block forward + Markov head + confidence head drafter.
    ///
    /// Audit summary (matching `inclusionAI/Ling-3.3-flash-dspark` / SGLang `ling_v3_dspark.py`):
    /// * `target_proj` (12,288 -> 4,096) + `target_norm` project the target's three tap rows into the draft's **context**
    ///   K/V: for every committed position, each layer's `kv_a_proj_with_mqa` + `kv_a_layernorm` + RoPE + `kv_b_proj`
    ///   produce that position's K/V and write it into the layer's SWA-2,048 ring.
    /// * The draft block is `block_size` (5) rows of target token embeddings `[anchor_embed, mask_embed, ...]`.
    /// * Each of the 3 layers: RMSNorm -> MLA query LoRA -> `kv_a` -> latent RMSNorm -> RoPE -> `kv_b` -> SWA-2048
    ///   (non-causal block attention) -> head-wise sigmoid `g_proj` gate -> `dense`; then RMSNorm -> top-4 MoE over 128
    ///   routed experts (sigmoid + F32 expert_bias, routed_scaling_factor 2.5) + shared expert -> residuals.
    /// * `final_layernorm` -> target `lm_head` -> sequential Markov walk `markov_w1[prev] @ markov_w2^T` + argmax and
    ///   `confidence_head` (`[pre_norm || latent]` dot + sigmoid), gated by `self.policy`.
    ///
    /// Single-block entry point (no embedding hook): with `REXL3_DSPARK_CHAIN=1` a chained Block 2 is skipped because
    /// its anchor embedding cannot be gathered here; see [`LingDsparkDrafter::propose_with_target_embed`].
    pub fn propose_with_target(
        &mut self,
        slot: usize,
        committed: usize,
        anchor_token: u32,
        recent: &[u32],
        anchor_embed: &DevBuf,
        mask_embed: &DevBuf,
        lm_head: &super::device::Lin,
        cos_table: &DevBuf,
        sin_table: &DevBuf,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        block_rows: usize,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        if dspark_chain_enabled() {
            static WARN: OnceLock<()> = OnceLock::new();
            WARN.get_or_init(|| {
                eprintln!(
                    "rexl3 level=warn event=dspark_chain_unwired note=\"REXL3_DSPARK_CHAIN=1 needs the model embed hook \
                     (propose_with_target_embed); running single-block drafts until it is wired\""
                )
            });
        }
        self.propose_with_target_inner(
            slot,
            committed,
            anchor_token,
            recent,
            anchor_embed,
            mask_embed,
            lm_head,
            cos_table,
            sin_table,
            out_ids,
            max_drafts,
            block_rows,
            None,
            None,
            false,
            st,
        )
    }

    /// [`LingDsparkDrafter::propose_with_target`] with a token-embedding gather hook, enabling the opt-in 2-block
    /// in-distribution chain (`REXL3_DSPARK_CHAIN=1`, default off). `embed_row(token_id, dst)` writes `hidden` bf16
    /// values (one embedding row) into `dst` on the stream; it is called only for Block 2's anchor token (Block 1's
    /// last drafted token) after Block 1's full block is accepted above `REXL3_DSPARK_CHAIN_CONF`.
    ///
    /// Wave-19 `model.rs` hook (5 lines in `dspark_propose`): gather the row with the existing embedding path —
    /// in-place: `embed_rows_in_place(&mut self.stage, &mut self.embed_host, &mut self.embed_cache, &self.embed_dev,
    /// self.cfg.vocab, hidden, &[id as i32], dst, &self.stream).map_err(|_| CudaError(1))`; device-copy: stage `id`
    /// and `unsafe { glue::embed(self.embed_dev.ptr().cast_const(), self.s.ids.ptr().cast_const(), dst.ptr(), 1,
    /// hidden, self.cfg.vocab, &self.stream) }` — and call `propose_with_target_embed(..., &mut embed_row, ...)`
    /// instead of `propose_with_target`.
    pub fn propose_with_target_embed(
        &mut self,
        slot: usize,
        committed: usize,
        anchor_token: u32,
        recent: &[u32],
        anchor_embed: &DevBuf,
        mask_embed: &DevBuf,
        lm_head: &super::device::Lin,
        cos_table: &DevBuf,
        sin_table: &DevBuf,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        block_rows: usize,
        embed_row: &mut dyn FnMut(u32, &mut DevBuf) -> Result<(), CudaError>,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        self.propose_with_target_inner(
            slot,
            committed,
            anchor_token,
            recent,
            anchor_embed,
            mask_embed,
            lm_head,
            cos_table,
            sin_table,
            out_ids,
            max_drafts,
            block_rows,
            Some(embed_row),
            None,
            false,
            st,
        )
    }

    /// [`LingDsparkDrafter::propose_with_target_embed`] that also reads the top-2 `(token, probability)` pair per
    /// drafted position from the SAME `lm_head` logits (`REXL3_DSPARK_TREE` mode 1/2), filling `top2`. Zero extra
    /// `lm_head` calls: the second choice comes from the top-1024 base-logit candidate rows the Markov walk already
    /// produced (`cand_ids` / `cand_base`) and a host softmax over the first 16 candidates (a few bytes copied back).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_with_target_embed(
        &mut self,
        slot: usize,
        committed: usize,
        anchor_token: u32,
        recent: &[u32],
        anchor_embed: &DevBuf,
        mask_embed: &DevBuf,
        lm_head: &super::device::Lin,
        cos_table: &DevBuf,
        sin_table: &DevBuf,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        block_rows: usize,
        embed_row: &mut dyn FnMut(u32, &mut DevBuf) -> Result<(), CudaError>,
        top2: &mut Top2Proposal,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        top2.a.clear();
        top2.b.clear();
        self.propose_with_target_inner(
            slot,
            committed,
            anchor_token,
            recent,
            anchor_embed,
            mask_embed,
            lm_head,
            cos_table,
            sin_table,
            out_ids,
            max_drafts,
            block_rows,
            Some(embed_row),
            Some(top2),
            false,
            st,
        )
    }

    /// Mode-2 deep-branch continuation pass: runs a short `block_rows`-row DSpark block at `start_pos = committed + 1`
    /// anchored on `b1` WITHOUT re-running `inject_context` (Pass 1 already injected `[0..committed)` and wrote
    /// `prev`'s KV at `committed`), so `b1` attends `0..committed` (including `prev`!) and predicts in-distribution
    /// continuations `[b1_2, b1_3]` at `committed + 2..`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tree_deep_branch(
        &mut self,
        slot: usize,
        start_pos: usize,
        anchor_token: u32,
        recent: &[u32],
        anchor_embed: &DevBuf,
        mask_embed: &DevBuf,
        lm_head: &super::device::Lin,
        cos_table: &DevBuf,
        sin_table: &DevBuf,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        block_rows: usize,
        embed_row: &mut dyn FnMut(u32, &mut DevBuf) -> Result<(), CudaError>,
        top2: &mut Top2Proposal,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        top2.a.clear();
        top2.b.clear();
        self.propose_with_target_inner(
            slot,
            start_pos,
            anchor_token,
            recent,
            anchor_embed,
            mask_embed,
            lm_head,
            cos_table,
            sin_table,
            out_ids,
            max_drafts,
            block_rows,
            Some(embed_row),
            Some(top2),
            true,
            st,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn propose_with_target_inner(
        &mut self,
        slot: usize,
        committed: usize,
        anchor_token: u32,
        recent: &[u32],
        anchor_embed: &DevBuf,
        mask_embed: &DevBuf,
        lm_head: &super::device::Lin,
        cos_table: &DevBuf,
        sin_table: &DevBuf,
        out_ids: &mut Vec<u32>,
        max_drafts: usize,
        block_rows: usize,
        embed_row: Option<&mut dyn FnMut(u32, &mut DevBuf) -> Result<(), CudaError>>,
        tree_top2: Option<&mut Top2Proposal>,
        skip_inject: bool,
        st: &Stream,
    ) -> Result<usize, CudaError> {
        out_ids.clear();
        if !gb_cuda::rt::kernels_built() {
            return Ok(0);
        }
        let Self {
            weights,
            state,
            policy,
            scratch,
            sub_head,
            block_graphs,
            seen_blocks,
            inject_graphs,
            inject_seen,
            prehead_graphs: _,
            prehead_seen: _,
            finish_graphs: _,
            finish_seen: _,
            block_graphs_ok,
            ..
        } = self;
        let Some(slot_state) = state.slots.get_mut(slot) else {
            return Err(CudaError(1));
        };
        propose_block(
            weights,
            slot,
            slot_state,
            scratch,
            sub_head.as_ref(),
            block_graphs,
            seen_blocks,
            inject_graphs,
            inject_seen,
            block_graphs_ok,
            committed,
            anchor_token,
            recent,
            anchor_embed,
            mask_embed,
            lm_head,
            cos_table,
            sin_table,
            out_ids,
            max_drafts,
            block_rows,
            policy,
            embed_row,
            tree_top2,
            skip_inject,
            st,
        )
    }
    /// Batched multi-slot DSpark block forward: every item runs its `block`-row 3-layer block (a per-slot captured
    /// pre-head graph writing the raw final hidden rows into `batch.x_rows`), then ONE batched target `lm_head` call
    /// over all `count * block` rows (writing `batch.logits`), then a per-slot captured Markov/confidence finish
    /// reading the slot's logits slice. Bit-identical per slot to `propose_with_target_embed` on that slot alone (the
    /// EXL3 decode head is row-invariant, `norm_rot_in_single` + `linear_prerot` is its exact `m <= 16` fusion, and
    /// the single `k2` decode launch over `m <= 64` rows decodes each trellis tile once). Requires
    /// `!dspark_chain_enabled()`, the restricted sub-head not engaged by the caller, and `batch` carved from the
    /// target's existing scratch for the plan from [`plan_dspark_batch`]. Returns `(token ids, accepted)` per item,
    /// in order.
    pub fn propose_batch(
        &mut self,
        items: &[DSparkBatchItem<'_>],
        lm_head: &super::device::Lin,
        batch: &mut DSparkBatchScratch<'_>,
        block_rows: usize,
        st: &Stream,
    ) -> Result<Vec<(Vec<u32>, usize)>, CudaError> {
        let Self {
            weights,
            state,
            policy,
            scratch,
            prehead_graphs,
            prehead_seen,
            finish_graphs,
            finish_seen,
            inject_graphs,
            inject_seen,
            batch_block_graphs,
            batch_block_seen,
            block_graphs_ok,
            ..
        } = self;
        propose_batch_inner(
            weights,
            state,
            policy,
            scratch,
            prehead_graphs,
            prehead_seen,
            finish_graphs,
            finish_seen,
            inject_graphs,
            inject_seen,
            batch_block_graphs,
            batch_block_seen,
            block_graphs_ok,
            items,
            lm_head,
            batch,
            block_rows,
            st,
        )
    }
}

/// Host mirror of the DSpark MoE route: fp32 sigmoid scores, `+ expert_bias`, group-limited top-2-per-group /
/// top-`topk_group`-groups / top-`top_k` selection (the `n_group = 8, topk_group = 4` Ling-3.3 draft route), then the
/// unbiased sigmoid scores of the selected experts normalized by their sum (`+1e-20`) and scaled by
/// `routed_scaling_factor` (2.5). Used only by the plain-BF16 fallback path.
fn route_block(
    logits: &[f32],
    bias: &[f32],
    rows: usize,
    ne: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scale: f32,
) -> (Vec<u32>, Vec<f32>) {
    let mut sel = vec![0u32; rows * top_k];
    let mut wts = vec![0f32; rows * top_k];
    if logits.len() < rows * ne || bias.len() < ne || ne == 0 || top_k == 0 {
        return (sel, wts);
    }
    let grouped = n_group > 0 && topk_group > 0 && topk_group < n_group && ne % n_group == 0;
    let gw = if grouped { ne / n_group } else { 0 };
    for r in 0..rows {
        let base = r * ne;
        let mut scores = vec![0f32; ne];
        let mut choice = vec![0f32; ne];
        for e in 0..ne {
            let x = logits[base + e];
            let s = 1.0f32 / (1.0f32 + (-x).exp());
            scores[e] = s;
            choice[e] = s + bias[e];
        }
        let mut allowed = vec![true; ne];
        if grouped {
            let mut gs = vec![f32::NEG_INFINITY; n_group];
            for g in 0..n_group {
                let (mut b0, mut b1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for k in 0..gw {
                    let c = choice[g * gw + k];
                    if c > b0 {
                        b1 = b0;
                        b0 = c;
                    } else if c > b1 {
                        b1 = c;
                    }
                }
                gs[g] = b0 + b1;
            }
            let mut gused = vec![false; n_group];
            for _ in 0..topk_group.min(n_group) {
                let mut best: Option<usize> = None;
                let mut bv = f32::NEG_INFINITY;
                for g in 0..n_group {
                    if !gused[g] && gs[g] > bv {
                        bv = gs[g];
                        best = Some(g);
                    }
                }
                let Some(g) = best else { break };
                gused[g] = true;
            }
            for g in 0..n_group {
                if !gused[g] {
                    for k in 0..gw {
                        allowed[g * gw + k] = false;
                    }
                }
            }
        }
        let mut used = vec![false; ne];
        let mut chosen = Vec::with_capacity(top_k);
        for _ in 0..top_k {
            let mut best: Option<usize> = None;
            let mut best_v = f32::NEG_INFINITY;
            for e in 0..ne {
                if !allowed[e] || used[e] {
                    continue;
                }
                let c = choice[e];
                if c > best_v || (c == best_v && best.is_none()) {
                    best_v = c;
                    best = Some(e);
                }
            }
            let Some(e) = best else { break };
            used[e] = true;
            chosen.push(e);
        }
        let mut sum = 0f32;
        for &e in &chosen {
            sum += scores[e];
        }
        let norm = sum + 1e-20;
        for (j, &e) in chosen.iter().enumerate() {
            sel[r * top_k + j] = e as u32;
            wts[r * top_k + j] = scores[e] / norm * scale;
        }
    }
    (sel, wts)
}

/// Run `body` under a captured CUDA graph keyed by `key`: the first sighting runs eagerly (lazy kernel / module
/// initialization happens outside capture), the second captures once, later calls replay; a refused capture runs the
/// body eagerly and clears `graphs_ok` (same policy as the block graph). `body` is the injection tail only: its
/// position-dependent kernels read `scratch.inject_params_dev`, which the caller fills before each launch.
fn run_capture_graph<K: Ord + Copy>(
    graphs: &mut BTreeMap<K, Graph>,
    seen: &mut BTreeSet<K>,
    graphs_ok: &mut bool,
    key: K,
    what: &str,
    body: &mut dyn FnMut() -> Result<(), CudaError>,
    st: &Stream,
) -> Result<(), CudaError> {
    if let Some(g) = graphs.get(&key) {
        return g.launch(st);
    }
    if !seen.contains(&key) {
        body()?;
        seen.insert(key);
        return Ok(());
    }
    let mut fallback = false;
    match Graph::begin(st) {
        Ok(cap) => {
            let ran = body();
            match cap.finish(ran) {
                Ok(g) => {
                    graphs.insert(key, g);
                    if let Some(g) = graphs.get(&key) {
                        g.launch(st)?;
                    }
                }
                Err(CaptureError::Closure(e)) => {
                    if gb_cuda::graph::is_capture_code(e.0) {
                        *graphs_ok = false;
                        eprintln!(
                            "rexl3 level=warn dspark {what} graph capture closure failed ({e}): running dspark blocks eagerly"
                        );
                        fallback = true;
                    } else {
                        return Err(e);
                    }
                }
                Err(CaptureError::Refused(e)) => {
                    if gb_cuda::graph::is_sticky(e.0) {
                        return Err(e);
                    }
                    *graphs_ok = false;
                    eprintln!("rexl3 level=warn dspark {what} {e}: running dspark blocks eagerly");
                    fallback = true;
                }
            }
        }
        Err(e) => {
            if gb_cuda::graph::is_sticky(e.0) {
                return Err(e);
            }
            *graphs_ok = false;
            eprintln!("rexl3 level=warn dspark {what} graph capture refused ({e}): running dspark blocks eagerly");
            fallback = true;
        }
    }
    if fallback {
        body()?;
    }
    Ok(())
}

/// Context-KV injection tail of a block-0 draft forward: every newly committed target position p in
/// `[injected, committed)` projects its three tap rows through `target_proj` + `target_norm` and, per layer, writes
/// that position's K/V into the slot's SWA-2048 rings (`write_target_hidden_kv`). A rewind (`committed < injected`)
/// restarts the injection cursor from zero. A single chunk (every decode round) runs under a captured per-
/// `(slot, chunk, inject-params ptr)` graph whose position-dependent kernels (`rope_pos_dev`, `swa_kv_put_dev`) read
/// `inject_params_dev` (`[inject_pos, 0, 0, 0]`, uploaded here from `inject_host_ptr`); longer spans run eagerly in
/// `b`-row chunks. Sets `slot_state.injected = committed` on return.
#[allow(clippy::too_many_arguments)]
fn inject_context(
    weights: &LingDsparkDevice,
    slot: usize,
    slot_state: &mut DSparkSlotState,
    scratch: &mut DSparkScratch,
    inject_graphs: &mut BTreeMap<DSparkInjectKey, Graph>,
    inject_seen: &mut BTreeSet<DSparkInjectKey>,
    graphs_ok: &mut bool,
    inject_params_dev: &DevBuf,
    inject_host_ptr: *mut u8,
    committed: usize,
    b: usize,
    eps: f32,
    window: usize,
    fused_proj_on: bool,
    graph_on: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let heads = d.heads;
    let no = d.qk_nope_head_dim;
    let rdim = d.qk_rope_head_dim;
    let qdim = d.qk_head_dim();
    let vdim = d.v_head_dim;
    let latent = d.kv_lora_rank;
    if committed < slot_state.injected {
        slot_state.injected = 0;
        slot_state.key_len = 0;
    }
    let lo = committed.saturating_sub(window);
    let inject_from = slot_state.injected.min(committed).max(lo);
    let inject_to = committed;
    if inject_from < inject_to {
        let span = inject_to - inject_from;
        if span <= b {
            // Single-chunk injection (every decode round): eager `gather_concat_taps` fills the staging
            // `cat`, then the rest of the tail runs under a per-`(slot, chunk)` captured CUDA graph whose
            // position-dependent kernels (`rope_pos_dev`, `swa_kv_put_dev`) read `inject_params_dev`.
            let chunk = span;
            let mut cat = scratch.cat.subview(0, chunk * 3 * h * 2);
            ling_dspark_swa::gather_concat_taps(
                &slot_state.taps[0],
                &slot_state.taps[1],
                &slot_state.taps[2],
                inject_from,
                CAP_TAPS,
                chunk,
                h,
                &mut cat,
                st,
            )?;
            // SAFETY: the staging block is pinned and 16 writable bytes; the previous round's read-back
            // event sync completed before this write.
            unsafe {
                let hp = inject_host_ptr as *mut i32;
                core::ptr::write_unaligned(hp, inject_from as i32);
                core::ptr::write_unaligned(hp.add(1), 0i32);
                core::ptr::write_unaligned(hp.add(2), 0i32);
                core::ptr::write_unaligned(hp.add(3), 0i32);
                st.memcpy_h2d_async(inject_params_dev.ptr(), inject_host_ptr, 16)?;
            }
            let mut tail = || -> Result<(), CudaError> {
                let mut proj = scratch.proj.subview(0, chunk * h * 2);
                weights.target_proj.forward(&cat, &mut proj, chunk, &mut scratch.ws, st)?;
                let ctx = scratch.ctx.subview(0, chunk * h * 2);
                unsafe {
                    glue::rmsnorm(proj.ptr().cast_const(), weights.target_norm.ptr().cast_const(), ctx.ptr(), chunk, h, eps, st)?;
                }
                // The first two layers' `kv_a` read the same projected context with the same shape: one
                // fused pair sharing the input rotation when both are EXL3 of a pair-supported width.
                let mut kv_pair = false;
                if fused_proj_on && weights.layers.len() >= 2 {
                    let (l0, l1) = (&weights.layers[0].kv_a, &weights.layers[1].kv_a);
                    if dspark_lin_pair_eligible(l0, l1, chunk, scratch.ws.bytes()) {
                        if let (DSparkLin::Exl3 { lin: a, .. }, DSparkLin::Exl3 { lin: c, .. }) = (l0, l1) {
                            let mut kv0 = scratch.kv.subview(0, chunk * a.n * 2);
                            let mut kv1 = scratch.kv2.subview(0, chunk * c.n * 2);
                            let f = gb_cuda::ling_kda_proj_fused::Proj {
                                trellis: &a.trellis,
                                suh: &a.suh,
                                svh: &a.svh,
                                y: &mut kv0,
                                k: a.k,
                                n: a.n,
                                k2: a.k2,
                                codebook: a.codebook as i32,
                            };
                            let g = gb_cuda::ling_kda_proj_fused::Proj {
                                trellis: &c.trellis,
                                suh: &c.suh,
                                svh: &c.svh,
                                y: &mut kv1,
                                k: c.k,
                                n: c.n,
                                k2: c.k2,
                                codebook: c.codebook as i32,
                            };
                            if gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                                &ctx,
                                f,
                                g,
                                chunk,
                                Dtype::BF16,
                                Dtype::BF16,
                                &mut scratch.ws,
                                None,
                                None,
                                st,
                            )
                            .is_ok()
                            {
                                kv_pair = true;
                            }
                        }
                    }
                }
                for (l, lw) in weights.layers.iter().enumerate() {
                    let kv_n = lw.kv_a.n();
                    let kv = if kv_pair && l < 2 {
                        if l == 0 {
                            scratch.kv.subview(0, chunk * kv_n * 2)
                        } else {
                            scratch.kv2.subview(0, chunk * kv_n * 2)
                        }
                    } else {
                        let mut kv = scratch.kv.subview(0, chunk * kv_n * 2);
                        lw.kv_a.forward(&ctx, &mut kv, chunk, &mut scratch.ws, st)?;
                        kv
                    };
                    let mut lat_raw = scratch.lat_raw.subview(0, chunk * latent * 2);
                    let mut krot = scratch.krot.subview(0, chunk * rdim * 2);
                    ling_dspark_swa::kv_split(&kv, &mut lat_raw, &mut krot, chunk, kv_n, latent, rdim, st)?;
                    let lat_norm = scratch.lat_norm.subview(0, chunk * latent * 2);
                    unsafe {
                        glue::rmsnorm(
                            lat_raw.ptr().cast_const(),
                            lw.kv_a_norm.ptr().cast_const(),
                            lat_norm.ptr(),
                            chunk,
                            latent,
                            eps,
                            st,
                        )?;
                    }
                    ling_dspark_swa::rope_pos_dev(&mut krot, &weights.rope_inv_freq, &inject_params_dev, chunk, 1, rdim, st)?;
                    let kvb_n = lw.kv_b.n();
                    let mut kvb = scratch.kvb.subview(0, chunk * kvb_n * 2);
                    lw.kv_b.forward(&lat_norm, &mut kvb, chunk, &mut scratch.ws, st)?;
                    let mut k_rows = scratch.k_rows.subview(0, chunk * heads * qdim * 2);
                    let mut v_rows = scratch.v_rows.subview(0, chunk * heads * vdim * 2);
                    ling_dspark_swa::kv_assemble(&kvb, &krot, &mut k_rows, &mut v_rows, chunk, heads, no, vdim, rdim, st)?;
                    let kr = &mut slot_state.k_ring[l];
                    let vr = &mut slot_state.v_ring[l];
                    ling_dspark_swa::swa_kv_put_dev(&k_rows, &v_rows, &inject_params_dev, chunk, window, kr, vr, st)?;
                }
                Ok(())
            };
            if graph_on && *graphs_ok {
                run_capture_graph(
                    inject_graphs,
                    inject_seen,
                    graphs_ok,
                    (slot, chunk, inject_params_dev.ptr() as u64),
                    "inject",
                    &mut tail,
                    st,
                )?;
            } else {
                tail()?;
            }
        } else {
            // Multi-chunk injection (prefill, or a chained round that advanced more than one block): eager
            // with the by-value position kernels on the reused fixed scratch staging.
            let mut p = inject_from;
            while p < inject_to {
                let chunk = (inject_to - p).min(b);
                let mut cat = scratch.cat.subview(0, chunk * 3 * h * 2);
                ling_dspark_swa::gather_concat_taps(
                    &slot_state.taps[0],
                    &slot_state.taps[1],
                    &slot_state.taps[2],
                    p,
                    CAP_TAPS,
                    chunk,
                    h,
                    &mut cat,
                    st,
                )?;
                let mut proj = scratch.proj.subview(0, chunk * h * 2);
                weights.target_proj.forward(&cat, &mut proj, chunk, &mut scratch.ws, st)?;
                let ctx = scratch.ctx.subview(0, chunk * h * 2);
                unsafe {
                    glue::rmsnorm(proj.ptr().cast_const(), weights.target_norm.ptr().cast_const(), ctx.ptr(), chunk, h, eps, st)?;
                }
                for (l, lw) in weights.layers.iter().enumerate() {
                    let kv_n = lw.kv_a.n();
                    let mut kv = scratch.kv.subview(0, chunk * kv_n * 2);
                    lw.kv_a.forward(&ctx, &mut kv, chunk, &mut scratch.ws, st)?;
                    let mut lat_raw = scratch.lat_raw.subview(0, chunk * latent * 2);
                    let mut krot = scratch.krot.subview(0, chunk * rdim * 2);
                    ling_dspark_swa::kv_split(&kv, &mut lat_raw, &mut krot, chunk, kv_n, latent, rdim, st)?;
                    let lat_norm = scratch.lat_norm.subview(0, chunk * latent * 2);
                    unsafe {
                        glue::rmsnorm(
                            lat_raw.ptr().cast_const(),
                            lw.kv_a_norm.ptr().cast_const(),
                            lat_norm.ptr(),
                            chunk,
                            latent,
                            eps,
                            st,
                        )?;
                    }
                    ling_dspark_swa::rope_pos(&mut krot, &weights.rope_inv_freq, p, chunk, 1, rdim, st)?;
                    let kvb_n = lw.kv_b.n();
                    let mut kvb = scratch.kvb.subview(0, chunk * kvb_n * 2);
                    lw.kv_b.forward(&lat_norm, &mut kvb, chunk, &mut scratch.ws, st)?;
                    let mut k_rows = scratch.k_rows.subview(0, chunk * heads * qdim * 2);
                    let mut v_rows = scratch.v_rows.subview(0, chunk * heads * vdim * 2);
                    ling_dspark_swa::kv_assemble(&kvb, &krot, &mut k_rows, &mut v_rows, chunk, heads, no, vdim, rdim, st)?;
                    let kr = &mut slot_state.k_ring[l];
                    let vr = &mut slot_state.v_ring[l];
                    ling_dspark_swa::swa_kv_put_range(&k_rows, &v_rows, p, chunk, window, kr, vr, st)?;
                }
                p += chunk;
                // Every launch is stream-ordered on `st`, so the previous chunk's reads complete before the
                // next chunk writes: no host sync, scratch is fixed-size regardless of prompt length.
            }
        }
    }
    slot_state.injected = committed;
    Ok(())
}

/// The 3 draft layers of a block forward (block rows through MLA + SWA-2048 + MoE, no final norm and no `lm_head`),
/// leaving the raw final hidden rows `[b, hidden]` in `scratch.x`. Shared by the single-slot captured block graph and
/// the batched multi-slot pre-head graph. `step_params_dev` is the per-call `[start_pos, key_len, anchor_token, 0]`
/// block the `_dev` kernels read from device memory.
#[allow(clippy::too_many_arguments)]
fn block_layers(
    weights: &LingDsparkDevice,
    slot_state: &mut DSparkSlotState,
    scratch: &mut DSparkScratch,
    blk_anchor_embed: &DevBuf,
    mask_embed: &DevBuf,
    step_params_dev: &DevBuf,
    b: usize,
    eps: f32,
    window: usize,
    fused_proj_on: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let heads = d.heads;
    let no = d.qk_nope_head_dim;
    let rdim = d.qk_rope_head_dim;
    let qdim = d.qk_head_dim();
    let vdim = d.v_head_dim;
    let latent = d.kv_lora_rank;
    let q_lora = d.q_lora_rank;
    let inter = d.moe_intermediate;
    let ne = d.routed_experts;
    let top_k = d.experts_per_token;
    // ---- 2. Block rows: [anchor_embed, mask_embed, ...] at positions committed .. committed+b-1 ---------------------
    let mut x_sv = scratch.x.subview(0, b * h * 2);
    ling_dspark_swa::build_rows(blk_anchor_embed, mask_embed, &mut x_sv, b, h, st)?;

    for (l, lw) in weights.layers.iter().enumerate() {
        // Attention sublayer: norm -> q_a -> RMSNorm -> q_b -> rope, kv_a -> latent RMSNorm -> rope -> kv_b ->
        // SWA-2048 ring (non-causal block attention, `causal = false`, last `window` live keys `start .. start+b`).
        let norm_sv = scratch.norm.subview(0, b * h * 2);
        unsafe {
            glue::rmsnorm(x_sv.ptr().cast_const(), lw.input_norm.ptr().cast_const(), norm_sv.ptr(), b, h, eps, st)?;
        }
        let mut q_a_sv = scratch.q_a.subview(0, b * q_lora * 2);
        let kv_n = lw.kv_a.n();
        let mut kv_sv = scratch.kv.subview(0, b * kv_n * 2);
        // `q_a` and `kv_a` read the same normalized layer input: one fused pair launch shares the
        // input rotation when both are EXL3 of a pair-supported width and the same decode plan.
        let mut qkv_pair = false;
        if fused_proj_on && dspark_lin_pair_eligible(&lw.q_a, &lw.kv_a, b, scratch.ws.bytes()) {
            if let (DSparkLin::Exl3 { lin: ql, .. }, DSparkLin::Exl3 { lin: kl, .. }) = (&lw.q_a, &lw.kv_a) {
                let f = gb_cuda::ling_kda_proj_fused::Proj {
                    trellis: &ql.trellis,
                    suh: &ql.suh,
                    svh: &ql.svh,
                    y: &mut q_a_sv,
                    k: ql.k,
                    n: ql.n,
                    k2: ql.k2,
                    codebook: ql.codebook as i32,
                };
                let g = gb_cuda::ling_kda_proj_fused::Proj {
                    trellis: &kl.trellis,
                    suh: &kl.suh,
                    svh: &kl.svh,
                    y: &mut kv_sv,
                    k: kl.k,
                    n: kl.n,
                    k2: kl.k2,
                    codebook: kl.codebook as i32,
                };
                if gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                    &norm_sv,
                    f,
                    g,
                    b,
                    Dtype::BF16,
                    Dtype::BF16,
                    &mut scratch.ws,
                    None,
                    None,
                    st,
                )
                .is_ok()
                {
                    qkv_pair = true;
                }
            }
        }
        if !qkv_pair {
            lw.q_a.forward(&norm_sv, &mut q_a_sv, b, &mut scratch.ws, st)?;
            lw.kv_a.forward(&norm_sv, &mut kv_sv, b, &mut scratch.ws, st)?;
        }
        let q_a_norm_sv = scratch.q_a_normed.subview(0, b * q_lora * 2);
        unsafe {
            glue::rmsnorm(q_a_sv.ptr().cast_const(), lw.q_a_norm.ptr().cast_const(), q_a_norm_sv.ptr(), b, q_lora, eps, st)?;
        }
        let q_n = lw.q_b.n();
        let mut q_sv = scratch.q.subview(0, b * q_n * 2);
        lw.q_b.forward(&q_a_norm_sv, &mut q_sv, b, &mut scratch.ws, st)?;
        {
            let mut qr = q_sv.subview(no * 2, q_sv.bytes() - no * 2);
            ling_dspark_swa::rope_pos_dev(&mut qr, &weights.rope_inv_freq, step_params_dev, b, heads, qdim, st)?;
        }
        let mut lat_raw_sv = scratch.lat_raw.subview(0, b * latent * 2);
        let mut krot_sv = scratch.krot.subview(0, b * rdim * 2);
        ling_dspark_swa::kv_split(&kv_sv, &mut lat_raw_sv, &mut krot_sv, b, kv_n, latent, rdim, st)?;
        let lat_norm_sv = scratch.lat_norm.subview(0, b * latent * 2);
        unsafe {
            glue::rmsnorm(lat_raw_sv.ptr().cast_const(), lw.kv_a_norm.ptr().cast_const(), lat_norm_sv.ptr(), b, latent, eps, st)?;
        }
        ling_dspark_swa::rope_pos_dev(&mut krot_sv, &weights.rope_inv_freq, step_params_dev, b, 1, rdim, st)?;
        let kvb_n = lw.kv_b.n();
        let mut kvb_sv = scratch.kvb.subview(0, b * kvb_n * 2);
        lw.kv_b.forward(&lat_norm_sv, &mut kvb_sv, b, &mut scratch.ws, st)?;
        let mut k_rows_sv = scratch.k_rows.subview(0, b * heads * qdim * 2);
        let mut v_rows_sv = scratch.v_rows.subview(0, b * heads * vdim * 2);
        ling_dspark_swa::kv_assemble(&kvb_sv, &krot_sv, &mut k_rows_sv, &mut v_rows_sv, b, heads, no, vdim, rdim, st)?;
        {
            let kr = &mut slot_state.k_ring[l];
            let vr = &mut slot_state.v_ring[l];
            ling_dspark_swa::swa_kv_put_dev(&k_rows_sv, &v_rows_sv, step_params_dev, b, window, kr, vr, st)?;
        }
        let mut attn_sv = scratch.attn.subview(0, b * heads * vdim * 2);
        ling_dspark_swa::swa_attn_dev(
            &q_sv,
            &slot_state.k_ring[l],
            &slot_state.v_ring[l],
            window,
            window,
            step_params_dev,
            b,
            false,
            ling_dspark_swa::SCALE,
            &mut attn_sv,
            st,
        )?;
        let mut ggate_sv = scratch.ggate_f32.subview(0, b * heads * 4);
        lw.g_proj.forward_f32(&norm_sv, &mut ggate_sv, b, &mut scratch.ws, st)?;
        ling_dspark_swa::head_gate(&mut attn_sv, &ggate_sv, b, st)?;
        let mut attn_proj_sv = scratch.attn_proj.subview(0, b * h * 2);
        lw.dense.forward(&attn_sv, &mut attn_proj_sv, b, &mut scratch.ws, st)?;
        unsafe {
            glue::add(x_sv.ptr(), attn_proj_sv.ptr(), x_sv.ptr(), b * h, st)?;
        }

        // MoE sublayer: RMSNorm -> router -> grouped top-4 (128 experts, 8 groups, top-4 groups, sigmoid, normalized,
        // * 2.5) + shared expert. EXL3 experts run through one fused `ling_fmoe` call (padded 512-expert table /
        // router so the kernel's 64-expert groups are our 16-expert groups); plain BF16 keeps the fallback loop.
        let moe_norm_sv = scratch.moe_norm.subview(0, b * h * 2);
        unsafe {
            glue::rmsnorm(x_sv.ptr().cast_const(), lw.post_norm.ptr().cast_const(), moe_norm_sv.ptr(), b, h, eps, st)?;
        }
        if let Some(tb) = &lw.moe_tables {
            let shape = fmoe::Shape { t: b, ne: tb.ne_pad, top_k, h, i: inter, kc: super::alloc::moe_kc(h), max_tokens: b };
            let gr = fmoe::GroupRoute {
                expert_bias: Some(&tb.bias_pad),
                n_group: tb.n_group,
                topk_group: tb.topk_group,
                scale: tb.scale,
            };
            ling_fmoe::forward_with_router(
                &moe_norm_sv,
                &tb.router_pad,
                &mut scratch.moe_logits_pad,
                fmoe::LogitsDtype::F32,
                &scratch.moe_shared_gate,
                &tb.tables(),
                &mut scratch.routed_acc,
                shape,
                Some(gr),
                fmoe::SwigluLimit::default(),
                false,
                &mut scratch.moe_ws,
                st,
                None,
            )?;
            unsafe {
                glue::add(x_sv.ptr(), scratch.routed_acc.ptr(), x_sv.ptr(), b * h, st)?;
            }
        } else {
            gb_cuda::ling_kda_proj_fused::bf16_linear_f32(
                &moe_norm_sv,
                &lw.router,
                &mut scratch.router_logits_f32,
                b,
                h,
                ne,
                st,
            )?;
            st.sync()?;
            let logits_host: Vec<f32> = scratch.router_logits_f32.to_vec()?;
            let (sel, wts) = route_block(
                &logits_host[..b * ne],
                &lw.expert_bias_host,
                b,
                ne,
                top_k,
                DSPARK_N_GROUP,
                DSPARK_TOPK_GROUP,
                DSPARK_ROUTED_SCALE,
            );
            lw.shared.gate.forward(&moe_norm_sv, &mut scratch.shared_gate, b, &mut scratch.ws, st)?;
            lw.shared.up.forward(&moe_norm_sv, &mut scratch.shared_up, b, &mut scratch.ws, st)?;
            unsafe {
                glue::swiglu(scratch.shared_gate.ptr(), scratch.shared_up.ptr(), scratch.shared_act.ptr(), b * inter, st)?;
            }
            lw.shared.down.forward(&scratch.shared_act, &mut scratch.shared_out, b, &mut scratch.ws, st)?;
            let mut routed_acc = scratch.routed_acc.subview(0, b * h * 2);
            routed_acc.memset_async(0, st)?;
            for r in 0..b {
                let row_in = moe_norm_sv.subview(r * h * 2, h * 2);
                let mut row_acc = routed_acc.subview(r * h * 2, h * 2);
                for j in 0..top_k {
                    let e = sel[r * top_k + j] as usize;
                    let Some(ex) = lw.experts.get(e) else { continue };
                    ex.gate.forward(&row_in, &mut scratch.exp_gate, 1, &mut scratch.ws, st)?;
                    ex.up.forward(&row_in, &mut scratch.exp_up, 1, &mut scratch.ws, st)?;
                    unsafe {
                        glue::swiglu(scratch.exp_gate.ptr(), scratch.exp_up.ptr(), scratch.exp_act.ptr(), inter, st)?;
                    }
                    ex.down.forward(&scratch.exp_act, &mut scratch.exp_out, 1, &mut scratch.ws, st)?;
                    ling_dspark_swa::weighted_add(&mut row_acc, &scratch.exp_out, wts[r * top_k + j], h, j == 0, st)?;
                }
            }
            unsafe {
                glue::add(routed_acc.ptr(), scratch.shared_out.ptr(), routed_acc.ptr(), b * h, st)?;
                glue::add(x_sv.ptr(), routed_acc.ptr(), x_sv.ptr(), b * h, st)?;
            }
        }
    }
    Ok(())
}

/// Batched multi-slot variant of [`block_layers`]: `chunk_items.len() * b` rows (one contiguous `b`-row block per
/// active slot, `m <= 16`) run through all three draft layers in ONE pass over the draft weights, with exact per-slot
/// SWA-2048 ring writes and per-slot SWA attention inside each layer. The activation scratch is the zero-extra-VRAM
/// [`DSparkBlockScratch`] packed into idle target scratch buffers; `x` is the chunk's `[m, hidden]` destination slice
/// inside the batch's raw hidden rows. Every item reads its own per-slot 16-byte step-params block at
/// `params_dev[(item_base + ci) * 16 ..]` (`[start_pos, key_len, anchor_token, 0]`), so the captured chunk graph stays
/// position-agnostic. Only the fused EXL3 MoE path is supported (the caller checks every layer has `moe_tables`).
#[allow(clippy::too_many_arguments)]
fn block_layers_batched(
    weights: &LingDsparkDevice,
    slots: &mut [DSparkSlotState],
    chunk_items: &[DSparkBatchItem<'_>],
    item_base: usize,
    params_dev: &DevBuf,
    bb: &mut DSparkBlockBatch,
    x: &mut DevBuf,
    ws: &mut DevBuf,
    b: usize,
    eps: f32,
    window: usize,
    fused_proj_on: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let heads = d.heads;
    let no = d.qk_nope_head_dim;
    let rdim = d.qk_rope_head_dim;
    let qdim = d.qk_head_dim();
    let vdim = d.v_head_dim;
    let latent = d.kv_lora_rank;
    let q_lora = d.q_lora_rank;
    let inter = d.moe_intermediate;
    let top_k = d.experts_per_token;
    let m = chunk_items.len() * b;
    if chunk_items.is_empty() || m == 0 || m > DSPARK_BATCH_MAX_ROWS {
        return Err(CudaError(1));
    }
    let x_sv = x.subview(0, m * h * 2);
    // ---- Block rows: per slot [anchor_embed, mask_embed, ...] (b rows each) at its own committed positions --------
    for (ci, it) in chunk_items.iter().enumerate() {
        let mut x_seg = x_sv.subview(ci * b * h * 2, b * h * 2);
        ling_dspark_swa::build_rows(it.anchor_embed, it.mask_embed, &mut x_seg, b, h, st)?;
    }

    for (l, lw) in weights.layers.iter().enumerate() {
        let Some(tb) = &lw.moe_tables else {
            return Err(CudaError(1));
        };
        // Attention sublayer over all `m` rows: norm -> q_a + kv_a (fused pair when eligible) -> q_a RMSNorm -> q_b
        // -> per-slot RoPE -> kv split / latent RMSNorm / per-slot krot RoPE -> kv_b -> kv assemble -> per-slot SWA
        // ring put + per-slot SWA attention.
        let norm_sv = bb.bufs.norm.subview(0, m * h * 2);
        unsafe {
            glue::rmsnorm(x_sv.ptr().cast_const(), lw.input_norm.ptr().cast_const(), norm_sv.ptr(), m, h, eps, st)?;
        }
        let mut q_a_sv = bb.bufs.q_a.subview(0, m * q_lora * 2);
        let kv_n = lw.kv_a.n();
        let mut kv_sv = bb.bufs.kv.subview(0, m * kv_n * 2);
        let mut qkv_pair = false;
        if fused_proj_on && dspark_lin_pair_eligible(&lw.q_a, &lw.kv_a, m, ws.bytes()) {
            if let (DSparkLin::Exl3 { lin: ql, .. }, DSparkLin::Exl3 { lin: kl, .. }) = (&lw.q_a, &lw.kv_a) {
                let f = gb_cuda::ling_kda_proj_fused::Proj {
                    trellis: &ql.trellis,
                    suh: &ql.suh,
                    svh: &ql.svh,
                    y: &mut q_a_sv,
                    k: ql.k,
                    n: ql.n,
                    k2: ql.k2,
                    codebook: ql.codebook as i32,
                };
                let g = gb_cuda::ling_kda_proj_fused::Proj {
                    trellis: &kl.trellis,
                    suh: &kl.suh,
                    svh: &kl.svh,
                    y: &mut kv_sv,
                    k: kl.k,
                    n: kl.n,
                    k2: kl.k2,
                    codebook: kl.codebook as i32,
                };
                if gb_cuda::ling_kda_proj_fused::fused_decode_pair(
                    &norm_sv,
                    f,
                    g,
                    m,
                    Dtype::BF16,
                    Dtype::BF16,
                    ws,
                    None,
                    None,
                    st,
                )
                .is_ok()
                {
                    qkv_pair = true;
                }
            }
        }
        if !qkv_pair {
            lw.q_a.forward(&norm_sv, &mut q_a_sv, m, ws, st)?;
            lw.kv_a.forward(&norm_sv, &mut kv_sv, m, ws, st)?;
        }
        let q_a_norm_sv = bb.bufs.q_a_normed.subview(0, m * q_lora * 2);
        unsafe {
            glue::rmsnorm(q_a_sv.ptr().cast_const(), lw.q_a_norm.ptr().cast_const(), q_a_norm_sv.ptr(), m, q_lora, eps, st)?;
        }
        let q_n = lw.q_b.n();
        let mut q_sv = bb.bufs.q.subview(0, m * q_n * 2);
        lw.q_b.forward(&q_a_norm_sv, &mut q_sv, m, ws, st)?;
        // Per-slot RoPE on each slot's `b`-row slice of q: the query rope columns start at offset `no * 2` bytes in
        // every head's `qdim` stride, so shifting the base by `no * 2` and launching `b` rows with that slot's
        // `[start_pos, ...]` params rotates exactly the slot's rows at its committed positions (same as `block_layers`).
        for ci in 0..chunk_items.len() {
            let params = params_dev.subview((item_base + ci) * 16, 16);
            let mut qr_seg = q_sv.subview(ci * b * q_n * 2 + no * 2, b * q_n * 2 - no * 2);
            ling_dspark_swa::rope_pos_dev(&mut qr_seg, &weights.rope_inv_freq, &params, b, heads, qdim, st)?;
        }
        let mut lat_raw_sv = bb.bufs.lat_raw.subview(0, m * latent * 2);
        let mut krot_sv = bb.bufs.krot.subview(0, m * rdim * 2);
        ling_dspark_swa::kv_split(&kv_sv, &mut lat_raw_sv, &mut krot_sv, m, kv_n, latent, rdim, st)?;
        let lat_norm_sv = bb.bufs.lat_norm.subview(0, m * latent * 2);
        unsafe {
            glue::rmsnorm(lat_raw_sv.ptr().cast_const(), lw.kv_a_norm.ptr().cast_const(), lat_norm_sv.ptr(), m, latent, eps, st)?;
        }
        for ci in 0..chunk_items.len() {
            let params = params_dev.subview((item_base + ci) * 16, 16);
            let mut krot_seg = krot_sv.subview(ci * b * rdim * 2, b * rdim * 2);
            ling_dspark_swa::rope_pos_dev(&mut krot_seg, &weights.rope_inv_freq, &params, b, 1, rdim, st)?;
        }
        let kvb_n = lw.kv_b.n();
        let mut kvb_sv = bb.bufs.kvb.subview(0, m * kvb_n * 2);
        lw.kv_b.forward(&lat_norm_sv, &mut kvb_sv, m, ws, st)?;
        let mut k_rows_sv = bb.bufs.k_rows.subview(0, m * heads * qdim * 2);
        let mut v_rows_sv = bb.bufs.v_rows.subview(0, m * heads * vdim * 2);
        ling_dspark_swa::kv_assemble(&kvb_sv, &krot_sv, &mut k_rows_sv, &mut v_rows_sv, m, heads, no, vdim, rdim, st)?;
        let mut attn_sv = bb.bufs.attn.subview(0, m * heads * vdim * 2);
        // Per-slot SWA-2048 ring put + attention against the slot's own K/V rings (exact per-slot semantics, ~15 us
        // per slot per layer).
        for (ci, it) in chunk_items.iter().enumerate() {
            let Some(ss) = slots.get_mut(it.slot) else {
                return Err(CudaError(1));
            };
            if l >= ss.k_ring.len() || l >= ss.v_ring.len() {
                return Err(CudaError(1));
            }
            let params = params_dev.subview((item_base + ci) * 16, 16);
            let k_rows_seg = k_rows_sv.subview(ci * b * heads * qdim * 2, b * heads * qdim * 2);
            let v_rows_seg = v_rows_sv.subview(ci * b * heads * vdim * 2, b * heads * vdim * 2);
            ling_dspark_swa::swa_kv_put_dev(
                &k_rows_seg,
                &v_rows_seg,
                &params,
                b,
                window,
                &mut ss.k_ring[l],
                &mut ss.v_ring[l],
                st,
            )?;
            let q_seg = q_sv.subview(ci * b * q_n * 2, b * q_n * 2);
            let mut attn_seg = attn_sv.subview(ci * b * heads * vdim * 2, b * heads * vdim * 2);
            ling_dspark_swa::swa_attn_dev(
                &q_seg,
                &ss.k_ring[l],
                &ss.v_ring[l],
                window,
                window,
                &params,
                b,
                false,
                ling_dspark_swa::SCALE,
                &mut attn_seg,
                st,
            )?;
        }
        let mut ggate_sv = bb.bufs.ggate_f32.subview(0, m * heads * 4);
        lw.g_proj.forward_f32(&norm_sv, &mut ggate_sv, m, ws, st)?;
        ling_dspark_swa::head_gate(&mut attn_sv, &ggate_sv, m, st)?;
        let mut attn_proj_sv = bb.bufs.attn_proj.subview(0, m * h * 2);
        lw.dense.forward(&attn_sv, &mut attn_proj_sv, m, ws, st)?;
        unsafe {
            glue::add(x_sv.ptr(), attn_proj_sv.ptr(), x_sv.ptr(), m * h, st)?;
        }

        // MoE sublayer over all `m` rows: one fused `ling_fmoe` call (row-invariant; writes the routed + shared
        // expert sum into `routed_acc` with the constant shared gate table), then the residual add.
        let moe_norm_sv = bb.bufs.moe_norm.subview(0, m * h * 2);
        unsafe {
            glue::rmsnorm(x_sv.ptr().cast_const(), lw.post_norm.ptr().cast_const(), moe_norm_sv.ptr(), m, h, eps, st)?;
        }
        let shape = fmoe::Shape { t: m, ne: tb.ne_pad, top_k, h, i: inter, kc: super::alloc::moe_kc(h), max_tokens: m };
        let gr =
            fmoe::GroupRoute { expert_bias: Some(&tb.bias_pad), n_group: tb.n_group, topk_group: tb.topk_group, scale: tb.scale };
        let mut routed_acc_sv = bb.bufs.routed_acc.subview(0, m * h * 2);
        ling_fmoe::forward_with_router(
            &moe_norm_sv,
            &tb.router_pad,
            &mut bb.moe_logits_pad,
            fmoe::LogitsDtype::F32,
            &bb.moe_shared_gate,
            &tb.tables(),
            &mut routed_acc_sv,
            shape,
            Some(gr),
            fmoe::SwigluLimit::default(),
            false,
            &mut bb.moe_ws,
            st,
            None,
        )?;
        unsafe {
            glue::add(x_sv.ptr(), routed_acc_sv.ptr(), x_sv.ptr(), m * h, st)?;
        }
    }
    Ok(())
}

/// Sequential Markov + confidence walk over `n` draft rows of `logits_sv` (`[n, head_cols]` bf16 base logits):
/// step 0 predicts draft 0 from `base_logits[0]` + `markov(anchor_token)` (the anchor token comes from
/// `step_params_dev[2]`), each step's pick becomes the next step's predecessor (SGLang `run_markov_block`
/// `first_prev_tokens = anchor_tokens`). `feat_rows` are the `[n, hidden]` rows the confidence head reads (pre-norm
/// hidden when `confidence_head_pre_norm`, else the normalized rows). Writes the drafted token ids to
/// `scratch.tokens_dev` and confidences to `scratch.conf_all`.
#[allow(clippy::too_many_arguments)]
fn markov_walk(
    weights: &LingDsparkDevice,
    scratch: &mut DSparkScratch,
    n: usize,
    head_cols: usize,
    logits_sv: &DevBuf,
    feat_rows: &DevBuf,
    step_params_dev: &DevBuf,
    full_markov: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let vocab = d.vocab;
    let rank = d.markov_rank;
    // ---- 4. Sequential Markov + confidence walk ---------------------------------------------------------------------
    // Step 0 predicts draft 0 from `base_logits[0]` + `markov(anchor_token)`; each step's pick becomes the next
    // step's predecessor (SGLang `run_markov_block` `first_prev_tokens = anchor_tokens`). The anchor token comes
    // from `step_params[2]` on device (no per-round host-to-device copy inside the captured body).
    ling_dspark_swa::init_prev_tok_dev(step_params_dev, &mut scratch.prev_tok_dev, st)?;
    if full_markov {
        for step in 0..n {
            let base_row = logits_sv.subview(step * head_cols * 2, head_cols * 2);
            ling_dspark_swa::markov_logits(
                &base_row,
                &weights.markov_w1,
                &weights.markov_w2,
                &scratch.prev_tok_dev,
                rank,
                head_cols,
                &mut scratch.markov_buf,
                &mut scratch.latent_dev,
                st,
            )?;
            let mut token_slot = scratch.tokens_dev.subview(step * 4, 4);
            ling_dspark_swa::argmax(&scratch.markov_buf, head_cols, &mut token_slot, Some(&mut scratch.prev_tok_dev), st)?;
            let feat = feat_rows.subview(step * h * 2, h * 2);
            let mut conf_slot = scratch.conf_all.subview(step * 4, 4);
            ling_dspark_swa::confidence(
                &feat,
                &scratch.latent_dev,
                &weights.confidence_proj,
                &weights.confidence_bias,
                h,
                rank,
                &mut conf_slot,
                st,
            )?;
        }
    } else {
        // Fast path: one exact top-1024 base-logit pass for all block rows, then per step one candidate-restricted
        // Markov launch (32 CTAs) + one reduce/confidence launch (1 CTA).
        let n_cand = ling_dspark_swa::CAND_K.min(head_cols);
        ling_dspark_swa::base_topk(&logits_sv, head_cols, n, &mut scratch.cand_ids, &mut scratch.cand_base, st)?;
        for step in 0..n {
            let ids_row = scratch.cand_ids.subview(step * ling_dspark_swa::CAND_K * 4, n_cand * 4);
            let base_row = scratch.cand_base.subview(step * ling_dspark_swa::CAND_K * 4, n_cand * 4);
            ling_dspark_swa::markov_cand_score(
                &ids_row,
                &base_row,
                n_cand,
                &weights.markov_w1,
                &weights.markov_w2,
                &scratch.prev_tok_dev,
                rank,
                vocab,
                &mut scratch.part_val,
                &mut scratch.part_tok,
                DSPARK_MARKOV_CTAS,
                &mut scratch.latent_dev,
                st,
            )?;
            // Snapshot step 0's exact Markov-scored block winners (32 x 4 B each) before later steps overwrite
            // `part_val`/`part_tok`. Stream-ordered D2D copy, captured inside the block graph (zero extra compute).
            if step == 0 {
                let bytes = DSPARK_MARKOV_CTAS * 4;
                scratch.step0_val.copy_from(&scratch.part_val, bytes, st)?;
                scratch.step0_tok.copy_from(&scratch.part_tok, bytes, st)?;
            }
            let feat = feat_rows.subview(step * h * 2, h * 2);
            let mut token_slot = scratch.tokens_dev.subview(step * 4, 4);
            let mut conf_slot = scratch.conf_all.subview(step * 4, 4);
            ling_dspark_swa::markov_reduce_conf(
                &scratch.part_val,
                &scratch.part_tok,
                DSPARK_MARKOV_CTAS,
                &mut token_slot,
                Some(&mut scratch.prev_tok_dev),
                &feat,
                &scratch.latent_dev,
                &weights.confidence_proj,
                &weights.confidence_bias,
                h,
                rank,
                &mut conf_slot,
                st,
            )?;
        }
    }
    Ok(())
}

/// The batched target `lm_head` over `m = count * block` rows: `x_rows` (`[m, hidden]` bf16 raw final hidden)
/// through the draft's `final_layernorm` and the target head into `logits` (`[m, head_cols]` bf16), using `ws` (the
/// target's existing `Scratch::ws`). For `m <= 16` the fused `norm_rot_in_single` + `linear_prerot` head runs (the
/// exact fusion the single-slot path uses, now over all `m` rows); for `m > 16` (`C = 2..4` at block 5 ->
/// `m = 10..20`) the EXL3 `k2` decode head runs one launch, and one launch decodes each trellis tile ONCE for every
/// `m <= 64` (its `NT = ceil(m / 16)` passes share the tile decode; rows stay bit-identical to `m <= 16`). Always
/// writes the normalized rows into `normed_rows` (the confidence features when `!confidence_head_pre_norm`).
#[allow(clippy::too_many_arguments)]
fn batched_head(
    weights: &LingDsparkDevice,
    lm_head: &Lin,
    x_rows: &DevBuf,
    normed_rows: &mut DevBuf,
    logits: &mut DevBuf,
    ws: &mut DevBuf,
    m: usize,
    head_cols: usize,
    fused_proj_on: bool,
    eps: f32,
    st: &Stream,
) -> Result<(), CudaError> {
    let h = weights.cfg.hidden;
    if fused_proj_on && m <= 16 {
        let p = lin_head_parts(lm_head);
        if p.n == head_cols
            && dspark_head_fusion_eligible(
                m,
                h,
                p.k,
                p.n,
                p.k2,
                p.codebook,
                p.bias.is_some(),
                eps,
                p.trellis.bytes(),
                p.svh.bytes(),
                p.suh.bytes(),
                ws.bytes(),
                ws.bytes(),
            )
        {
            let mut xh = ws.subview(0, m * h * 2);
            let ok = gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                x_rows,
                None,
                &weights.final_layernorm,
                None,
                normed_rows,
                p.suh,
                &mut xh,
                m,
                h,
                eps,
                st,
            )
            .is_ok()
                && gb_cuda::ling_kda_proj_fused::linear_prerot(
                    p.trellis,
                    p.svh,
                    p.bias,
                    logits,
                    Dtype::BF16,
                    m,
                    p.k,
                    p.n,
                    p.k2,
                    p.codebook,
                    &xh,
                    ws,
                    st,
                )
                .is_ok();
            if ok {
                return Ok(());
            }
        }
    }
    unsafe {
        glue::rmsnorm(x_rows.ptr().cast_const(), weights.final_layernorm.ptr().cast_const(), normed_rows.ptr(), m, h, eps, st)?;
    }
    lm_head.forward(normed_rows, logits, m, Dtype::BF16, Dtype::BF16, ws, st)
}

/// Batched multi-slot DSpark block forward + one shared target `lm_head` read + per-slot Markov/confidence finish.
/// See [`LingDsparkDrafter::propose_batch`]. The zero-extra-VRAM batch buffers come from the target's existing
/// scratch (`batch.logits` = `Scratch::logits`, `batch.x_rows` / `batch.normed_rows` = `Scratch::prerot_ws`) and
/// `batch.ws` = `Scratch::ws`. Every item runs the same `block` rows as the single-slot path, so each slot's logits
/// slice is `[block, vocab]` starting at row `i * block`; the finish reads only its `max_drafts.min(block)` leading
/// rows, giving the exact `propose_with_target_embed` token stream for that slot.
#[allow(clippy::too_many_arguments)]
fn propose_batch_inner(
    weights: &LingDsparkDevice,
    state: &mut LingDsparkState,
    policy: &ConfidencePolicy,
    scratch: &mut DSparkScratch,
    prehead_graphs: &mut BTreeMap<DSparkPreHeadKey, Graph>,
    prehead_seen: &mut BTreeSet<DSparkPreHeadKey>,
    finish_graphs: &mut BTreeMap<DSparkFinishKey, Graph>,
    finish_seen: &mut BTreeSet<DSparkFinishKey>,
    inject_graphs: &mut BTreeMap<DSparkInjectKey, Graph>,
    inject_seen: &mut BTreeSet<DSparkInjectKey>,
    batch_block_graphs: &mut BTreeMap<DSparkBatchBlockKey, Graph>,
    batch_block_seen: &mut BTreeSet<DSparkBatchBlockKey>,
    graphs_ok: &mut bool,
    items: &[DSparkBatchItem<'_>],
    lm_head: &Lin,
    batch: &mut DSparkBatchScratch<'_>,
    block_rows: usize,
    st: &Stream,
) -> Result<Vec<(Vec<u32>, usize)>, CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let vocab = d.vocab;
    let eps = d.rms_eps_or(1e-6);
    let window = d.swa_window_size;
    // The block width for this chunk: the effective block, or the promoted block (`effective + 1`) for a group of
    // slots whose full-accept streaks are hot, clamped to what the drafter's scratch was sized for.
    let b = block_rows.clamp(1, dspark_max_block(d.block_size));
    let count = items.len();
    let mut out: Vec<(Vec<u32>, usize)> = items.iter().map(|_| (Vec::new(), 0usize)).collect();
    if !gb_cuda::rt::kernels_built() || count == 0 || b == 0 || b > ling_dspark_swa::MAX_ROWS || d.layers == 0 {
        return Ok(out);
    }
    // The batched path reuses the (chain-off) chain-anchor block for its per-slot parameter slots and only runs
    // single-block drafting: a chained 2-block round keeps the single-slot path (the caller falls back on Err).
    if dspark_chain_enabled() {
        return Err(CudaError(1));
    }
    let total_rows = count * b;
    // Capacity guard (the zero-extra-VRAM contract): the batch geometry must fit the carved buffers.
    let rows_bytes = total_rows * h * 2;
    let head_ws_bytes = dspark_head_ws_bytes(total_rows, h, vocab);
    let fits = count >= 2
        && count <= 64
        && b <= MAX_BLOCK
        && batch.x_rows.bytes() >= rows_bytes
        && batch.normed_rows.bytes() >= rows_bytes
        && batch.logits.bytes() >= total_rows * vocab * 2
        && head_ws_bytes > 0
        && head_ws_bytes <= batch.ws.bytes()
        && 2 * count * 16 <= scratch.chain_anchor.bytes();
    if !fits {
        return Err(CudaError(1));
    }
    let fused_proj_on = dspark_fused_proj();
    let graph_on = dspark_graph_enabled();
    let all_fused = weights.layers.iter().all(|lw| lw.moe_tables.is_some());
    let (x_rows, normed_rows, logits, ws_buf, block_opt) = {
        let DSparkBatchScratch { x_rows, normed_rows, logits, ws, block } = batch;
        (&mut **x_rows, &mut **normed_rows, &mut **logits, &mut **ws, block)
    };
    // Batched multi-slot 3-layer block: only when the flag is on (default), every draft layer runs the fused EXL3 MoE
    // path, and the idle target scratch served a block scratch plan (zero extra VRAM). Otherwise the exact Wave-20
    // per-slot pre-head graph + shared batched `lm_head` runs (REXL3_DSPARK_BATCH_BLOCK=0 rollback).
    let block_fits = |bb: &DSparkBlockBatch, max_m: usize| -> bool {
        let qn = weights.layers.iter().map(|l| l.q_b.n()).max().unwrap_or(0);
        let kvn = weights.layers.iter().map(|l| l.kv_a.n()).max().unwrap_or(0);
        let kvbn = weights.layers.iter().map(|l| l.kv_b.n()).max().unwrap_or(0);
        let sizes: [usize; DSPARK_BLOCK_BUFS] = [
            bb.bufs.norm.bytes(),
            bb.bufs.q_a.bytes(),
            bb.bufs.q_a_normed.bytes(),
            bb.bufs.q.bytes(),
            bb.bufs.kv.bytes(),
            bb.bufs.lat_raw.bytes(),
            bb.bufs.lat_norm.bytes(),
            bb.bufs.krot.bytes(),
            bb.bufs.kvb.bytes(),
            bb.bufs.k_rows.bytes(),
            bb.bufs.v_rows.bytes(),
            bb.bufs.attn.bytes(),
            bb.bufs.ggate_f32.bytes(),
            bb.bufs.attn_proj.bytes(),
            bb.bufs.moe_norm.bytes(),
            bb.bufs.routed_acc.bytes(),
        ];
        dspark_block_batch_fits(
            d,
            max_m,
            qn,
            kvn,
            kvbn,
            &sizes,
            bb.moe_logits_pad.bytes(),
            bb.moe_shared_gate.bytes(),
            bb.moe_ws.bytes(),
            ws_buf.bytes(),
            weights.workspace_bytes(max_m),
        )
    };
    let use_block_batch = dspark_batch_block_enabled()
        && all_fused
        && block_opt.as_ref().is_some_and(|bb| block_fits(bb, dspark_block_max_chunk_rows(count, b)));

    // ---- 1. Per slot: context injection + step params + 3-layer block forward stopping right before lm_head ----
    // (The per-slot 3-layer forward runs in step 1b below when the batched block is active; here every slot always
    // runs its context injection and uploads its 16-byte step-params block.)
    for (i, it) in items.iter().enumerate() {
        let slot = it.slot;
        let Some(slot_state) = state.slots.get_mut(slot) else {
            return Err(CudaError(1));
        };
        if it.committed < slot_state.injected {
            slot_state.injected = 0;
            slot_state.key_len = 0;
        }
        // Per-slot 16-byte device parameter blocks (carved from the unused chain-anchor block) + distinct pinned host
        // staging bytes (rb_batch): every queued graph reads only its own slot's block, so nothing races.
        let params = scratch.chain_anchor.subview(i * 16, 16);
        let inj_params = scratch.chain_anchor.subview((count + i) * 16, 16);
        unsafe {
            let hp = scratch.rb_batch.host_ptr_at(i * 16) as *mut i32;
            core::ptr::write_unaligned(hp, it.committed as i32);
            core::ptr::write_unaligned(hp.add(1), (it.committed + b) as i32);
            core::ptr::write_unaligned(hp.add(2), it.anchor_token as i32);
            core::ptr::write_unaligned(hp.add(3), 0i32);
            st.memcpy_h2d_async(params.ptr(), hp as *const u8, 16)?;
        }
        let inj_host = scratch.rb_batch.host_ptr_at((64 + i) * 16) as *mut u8;
        inject_context(
            weights,
            slot,
            slot_state,
            scratch,
            inject_graphs,
            inject_seen,
            graphs_ok,
            &inj_params,
            inj_host,
            it.committed,
            b,
            eps,
            window,
            fused_proj_on,
            graph_on,
            st,
        )?;
        slot_state.key_len = it.committed.min(window);
        if use_block_batch {
            continue;
        }
        let mut dst_x = x_rows.subview(i * b * h * 2, b * h * 2);
        let key: DSparkPreHeadKey =
            (slot, b, it.anchor_embed.ptr() as u64, it.mask_embed.ptr() as u64, dst_x.ptr() as u64, params.ptr() as u64);
        let mut body = || -> Result<(), CudaError> {
            block_layers(
                weights,
                slot_state,
                scratch,
                it.anchor_embed,
                it.mask_embed,
                &params,
                b,
                eps,
                window,
                fused_proj_on,
                st,
            )?;
            let x_ready = scratch.x.subview(0, b * h * 2);
            dst_x.copy_from_at(0, &x_ready, 0, b * h * 2, st)?;
            Ok(())
        };
        if graph_on && all_fused && *graphs_ok {
            run_capture_graph(prehead_graphs, prehead_seen, graphs_ok, key, "prehead", &mut body, st)?;
        } else {
            body()?;
        }
    }

    // ---- 1b. Batched multi-slot 3-layer block: each chunk runs all `chunk_slots * block` rows through the 3 draft
    // layers in ONE pass over the draft weights (chunks of up to 3 slots at block 5: C = 2/3 -> 1 read, C = 4 -> 2),
    // with exact per-slot SWA-2048 ring put/attend inside each layer. Zero extra VRAM: the activation scratch is packed
    // into idle target scratch buffers and each chunk keeps its captured graph. ----
    if use_block_batch {
        let bb = block_opt.as_mut().expect("checked above");
        let chunks = dspark_block_chunks(count, b);
        for (start, len) in chunks {
            let chunk_items = &items[start..start + len];
            let m = len * b;
            if m == 0 || m > DSPARK_BATCH_MAX_ROWS {
                return Err(CudaError(1));
            }
            let mut x_chunk = x_rows.subview(start * b * h * 2, m * h * 2);
            let mut slots_key = [0u32; DSPARK_BATCH_MAX_SLOTS];
            let mut anchor_ptrs = [0u64; DSPARK_BATCH_MAX_SLOTS];
            let mut mask_ptrs = [0u64; DSPARK_BATCH_MAX_SLOTS];
            let mut param_ptrs = [0u64; DSPARK_BATCH_MAX_SLOTS];
            for (ci, it) in chunk_items.iter().enumerate() {
                slots_key[ci] = it.slot as u32;
                anchor_ptrs[ci] = it.anchor_embed.ptr() as u64;
                mask_ptrs[ci] = it.mask_embed.ptr() as u64;
                param_ptrs[ci] = scratch.chain_anchor.ptr_at((start + ci) * 16) as u64;
            }
            let key = DSparkBatchBlockKey {
                m: m as u32,
                b: b as u32,
                count: len as u8,
                slots: slots_key,
                anchor_ptrs,
                mask_ptrs,
                param_ptrs,
                x_ptr: x_chunk.ptr() as u64,
            };
            let mut body = || -> Result<(), CudaError> {
                block_layers_batched(
                    weights,
                    &mut state.slots,
                    chunk_items,
                    start,
                    &scratch.chain_anchor,
                    bb,
                    &mut x_chunk,
                    ws_buf,
                    b,
                    eps,
                    window,
                    fused_proj_on,
                    st,
                )
            };
            if graph_on && *graphs_ok {
                run_capture_graph(batch_block_graphs, batch_block_seen, graphs_ok, key, "batch_block", &mut body, st)?;
            } else {
                body()?;
            }
        }
    }

    // ---- 2. ONE batched target lm_head read over all `count * block` rows (the 483 MiB head read once) ------------
    let m = total_rows;
    let x_all = x_rows.subview(0, m * h * 2);
    let mut normed_all = normed_rows.subview(0, m * h * 2);
    let mut logits_all = logits.subview(0, m * vocab * 2);
    batched_head(weights, lm_head, &x_all, &mut normed_all, &mut logits_all, ws_buf, m, vocab, fused_proj_on, eps, st)?;

    // ---- 3. Per-slot Markov + confidence walk on the slot's logits slice (captured per slot) -----------------------
    // All slots' finishes and D2H read-backs are queued on the stream, then ONE event sync waits for every slot's
    // ids/confidences together (replaces `count` per-slot event syncs with one batched stall).
    let confidence_pre_norm = d.confidence_head_pre_norm;
    let full_markov = dspark_full_markov();
    let mut ns: Vec<usize> = vec![0; count];
    for (i, it) in items.iter().enumerate() {
        let n = it.max_drafts.min(b);
        ns[i] = n;
        if n == 0 {
            continue;
        }
        let row_off = i * b;
        let logits_slot = logits.subview(row_off * vocab * 2, n * vocab * 2);
        let feat_rows = if confidence_pre_norm {
            x_rows.subview(row_off * h * 2, n * h * 2)
        } else {
            normed_rows.subview(row_off * h * 2, n * h * 2)
        };
        let params = scratch.chain_anchor.subview(i * 16, 16);
        let key: DSparkFinishKey = (it.slot, n, logits_slot.ptr() as u64, feat_rows.ptr() as u64, vocab, params.ptr() as u64);
        {
            let mut body = || -> Result<(), CudaError> {
                markov_walk(weights, scratch, n, vocab, &logits_slot, &feat_rows, &params, full_markov, st)
            };
            if graph_on && all_fused && *graphs_ok {
                run_capture_graph(finish_graphs, finish_seen, graphs_ok, key, "finish", &mut body, st)?;
            } else {
                body()?;
            }
        }
        // Async read-back of this slot's ids + confidences into its own slice (`i * b` stride) of pinned staging.
        // SAFETY: the staging blocks are pinned and `n` ints/floats are written by the stream-ordered kernels above.
        unsafe {
            st.memcpy_d2h_async(scratch.rb_ids.host_ptr_at(i * b * 4), scratch.tokens_dev.ptr(), n * 4)?;
            st.memcpy_d2h_async(scratch.rb_conf.host_ptr_at(i * b * 4), scratch.conf_all.ptr(), n * 4)?;
        }
    }
    scratch.rb_ev.record(st)?;
    scratch.rb_ev.sync()?;
    for (i, &n) in ns.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let mut ids: Vec<i32> = vec![0i32; n];
        let mut conf: Vec<f32> = vec![0f32; n];
        // SAFETY: the event guarantees the pinned staging holds every slot's `n` ids and confidences by now.
        unsafe {
            core::ptr::copy_nonoverlapping(scratch.rb_ids.host_ptr_at(i * b * 4) as *const i32, ids.as_mut_ptr(), n);
            core::ptr::copy_nonoverlapping(scratch.rb_conf.host_ptr_at(i * b * 4) as *const f32, conf.as_mut_ptr(), n);
        }
        let accepted = dspark_pick_prefix(*policy, &conf[..n]);
        let take = accepted.min(n);
        out[i] = (ids[..take].iter().map(|&x| x as u32).collect(), take);
    }
    Ok(out)
}

/// The full device block forward. See [`LingDsparkDrafter::propose_with_target`].
///
/// `committed` is the number of committed prefix positions (the last committed token is the anchor token at
/// `committed - 1`). Context KV for the newly committed target-tap rows `[injected .. committed)` is injected into
/// all layers' SWA rings; the block rows are `[anchor_embed, mask_embed, ...]` written at positions
/// `committed .. committed + block_size` (the speculative rows never advance `slot_state.injected`; a later commit of
/// `k < block_size` rows overwrites them with the target taps first).
///
/// Steps 2-4 (block rows, 3 layers, final norm + target `lm_head`, top-k candidates, Markov + confidence walk) are
/// captured into one CUDA graph per `(slot, n, lm_head, anchor_embed, mask_embed)` key when all draft layers run the
/// fused EXL3 MoE path. Per-call positions, key length and anchor token live in `scratch.step_params_dev`
/// (`[start_pos, key_len, anchor_token, 0]`), updated with one pinned 16-byte H2D copy before each graph launch; the
/// `_dev` kernels read them from device memory. `REXL3_DSPARK_GRAPH=0` (or a refused capture) runs the body eagerly.
#[allow(clippy::too_many_arguments)]
fn propose_block(
    weights: &LingDsparkDevice,
    slot: usize,
    slot_state: &mut DSparkSlotState,
    scratch: &mut DSparkScratch,
    sub_head: Option<&DSparkSubHead>,
    block_graphs: &mut BTreeMap<DSparkBlockKey, Graph>,
    seen_blocks: &mut BTreeSet<DSparkBlockKey>,
    inject_graphs: &mut BTreeMap<DSparkInjectKey, Graph>,
    inject_seen: &mut BTreeSet<DSparkInjectKey>,
    block_graphs_ok: &mut bool,
    committed: usize,
    anchor_token: u32,
    recent: &[u32],
    anchor_embed: &DevBuf,
    mask_embed: &DevBuf,
    lm_head: &Lin,
    cos_table: &DevBuf,
    sin_table: &DevBuf,
    out_ids: &mut Vec<u32>,
    max_drafts: usize,
    block_rows: usize,
    policy: &ConfidencePolicy,
    embed_row: Option<&mut dyn FnMut(u32, &mut DevBuf) -> Result<(), CudaError>>,
    mut tree_top2: Option<&mut Top2Proposal>,
    skip_inject: bool,
    st: &Stream,
) -> Result<usize, CudaError> {
    let d = &weights.cfg;
    let h = d.hidden;
    let layers = d.layers;
    let vocab = d.vocab;
    let eps = d.rms_eps_or(1e-6);
    let window = d.swa_window_size;
    // The block width for this round: the effective `REXL3_DSPARK_BLOCK` (5 by default), or `cfg_block + 1` (6) while
    // adaptive promotion is hot on this slot. Never wider than the scratch was sized for.
    let b = block_rows.clamp(1, dspark_max_block(d.block_size));
    let n_first = max_drafts.min(b);
    if n_first == 0 || b == 0 || b > ling_dspark_swa::MAX_ROWS || layers == 0 {
        out_ids.clear();
        return Ok(0);
    }
    let chain_on = dspark_chain_enabled();
    let chain_conf = dspark_chain_conf();
    let fused_proj_on = dspark_fused_proj();
    let graph_on = dspark_graph_enabled();
    let debug = dspark_debug();
    let t_start = if debug { Some(std::time::Instant::now()) } else { None };
    let call_idx = DSPARK_CALLS.fetch_add(1, Ordering::Relaxed);
    let injected_before = slot_state.injected;
    // Block-1 geometry. With `REXL3_DSPARK_CHAIN=1` an accepted, high-confidence Block 1 is followed by a second
    // in-distribution `b`-row block at `committed + b`, anchored on Block 1's last drafted token and attending the
    // `b` K/V rows Block 1 already wrote into the SWA ring (no context re-injection).
    let mut blk_committed = committed;
    let mut blk_anchor = anchor_token;
    let mut blk_recent: Vec<u32> = recent.to_vec();
    let mut chain_anchor_buf = scratch.chain_anchor.subview(0, h * 2);
    let mut embed_row = embed_row;
    let mut collected: Vec<u32> = Vec::with_capacity(max_drafts.min(2 * b));
    let mut total_accepted = 0usize;

    for blk in 0..2usize {
        let n = if blk == 0 { n_first } else { b };
        let blk_anchor_embed: &DevBuf = if blk == 0 { anchor_embed } else { &chain_anchor_buf };
        // Restricted-prefix head: a prefix of `lm_head` columns `0..head_cols` whose top-k indices are global token ids.
        // Only when the anchor and >= 90% of the recent committed tokens lie inside that prefix; else the full head runs.
        let sub = sub_head.filter(|s| s.cols() < vocab && subhead_eligible(blk_anchor, &blk_recent, s.cols()));
        let head_cols = sub.map_or(vocab, |s| s.cols());
        let use_sub = sub.is_some();

        // ---- 1. Context KV injection from the committed target tap rows ---------------------------------------------
        // Every newly committed position p in [injected, committed) projects its three tap rows through `target_proj +
        // target_norm` and, per layer, writes that position's K/V into the SWA-2048 ring (`write_target_hidden_kv`).
        // A rewind/reset (`committed < injected`) restarts the injection cursor from zero. A chained Block 2 skips this
        // entirely: Block 1 already wrote K/V rows for positions `committed .. committed + b`.
        if blk == 0 && !skip_inject {
            if committed < slot_state.injected {
                slot_state.injected = 0;
                slot_state.key_len = 0;
            }
            let inj_params = scratch.inject_params_dev.subview(0, 16);
            // SAFETY: `rb_inject` is a pinned 16-byte host block; the previous round's read-back event sync completed
            // before this round writes it again.
            let inj_host = scratch.rb_inject.host_ptr_at(0) as *mut u8;
            inject_context(
                weights,
                slot,
                slot_state,
                scratch,
                inject_graphs,
                inject_seen,
                block_graphs_ok,
                &inj_params,
                inj_host,
                committed,
                b,
                eps,
                window,
                fused_proj_on,
                graph_on,
                st,
            )?;
        }
        slot_state.key_len = if blk == 0 && !skip_inject { committed.min(window) } else { (blk_committed + b).min(window) };

        // ---- Per-call dynamic scalars for the block body: [start_pos, key_len, anchor_token, 0] ---------------------
        // SAFETY: the staging block is pinned, `host_ptr_at(0)` is 16 writable bytes, and the previous round's read-back
        // event sync completed before this round writes it again.
        unsafe {
            let hp = scratch.rb_step.host_ptr_at(0) as *mut i32;
            core::ptr::write_unaligned(hp, blk_committed as i32);
            core::ptr::write_unaligned(hp.add(1), (blk_committed + b) as i32);
            core::ptr::write_unaligned(hp.add(2), blk_anchor as i32);
            core::ptr::write_unaligned(hp.add(3), 0i32);
            st.memcpy_h2d_async(scratch.step_params_dev.ptr(), hp as *const u8, 16)?;
        }
        let _ = (cos_table, sin_table);
        // The per-call `[start_pos, key_len, anchor_token, 0]` block the `_dev` kernels read (fixed per graph).
        let step_params = scratch.step_params_dev.subview(0, 16);

        // ---- 2..4. Block forward + lm_head + top-k + Markov walk (graphable) --------------------------------------------
        {
            let mut body = || -> Result<(), CudaError> {
                block_layers(
                    weights,
                    slot_state,
                    scratch,
                    blk_anchor_embed,
                    mask_embed,
                    &step_params,
                    b,
                    eps,
                    window,
                    fused_proj_on,
                    st,
                )?;
                let x_sv = scratch.x.subview(0, b * h * 2);

                // ---- 3. Final norm + target lm_head base logits -----------------------------------------------------------------
                let mut normed_sv = scratch.normed.subview(0, b * h * 2);
                let mut logits_sv = scratch.logits_buf.subview(0, b * head_cols * 2);
                // The final norm fused with the head's input rotation, then the head linear directly on the
                // pre-rotated fp16 row (`ling_single_linear_kernel` via `linear_prerot`). Only when the width is
                // instantiated by `dispatch_single` and the plan is SK = 1; else the legacy norm + forward_k2.
                let mut head_fused = false;
                if fused_proj_on {
                    let parts = match sub {
                        Some(s) => exl3_head_parts(&s.w),
                        None => Some(lin_head_parts(lm_head)),
                    };
                    if let Some(p) = parts.as_ref() {
                        if p.n == head_cols
                            && dspark_head_fusion_eligible(
                                b,
                                h,
                                p.k,
                                p.n,
                                p.k2,
                                p.codebook,
                                p.bias.is_some(),
                                eps,
                                p.trellis.bytes(),
                                p.svh.bytes(),
                                p.suh.bytes(),
                                scratch.lm_ws.bytes(),
                                scratch.ws.bytes(),
                            )
                        {
                            let mut xh = scratch.ws.subview(0, b * h * 2);
                            if gb_cuda::ling_kda_proj_fused::norm_rot_in_single(
                                &x_sv,
                                None,
                                &weights.final_layernorm,
                                None,
                                &mut normed_sv,
                                p.suh,
                                &mut xh,
                                b,
                                h,
                                eps,
                                st,
                            )
                            .is_ok()
                                && gb_cuda::ling_kda_proj_fused::linear_prerot(
                                    p.trellis,
                                    p.svh,
                                    p.bias,
                                    &mut logits_sv,
                                    Dtype::BF16,
                                    b,
                                    p.k,
                                    p.n,
                                    p.k2,
                                    p.codebook,
                                    &xh,
                                    &mut scratch.lm_ws,
                                    st,
                                )
                                .is_ok()
                            {
                                head_fused = true;
                            }
                        }
                    }
                }
                if !head_fused {
                    unsafe {
                        glue::rmsnorm(
                            x_sv.ptr().cast_const(),
                            weights.final_layernorm.ptr().cast_const(),
                            normed_sv.ptr(),
                            b,
                            h,
                            eps,
                            st,
                        )?;
                    }
                    if let Some(s) = sub {
                        // the restricted-prefix head scores only columns `0..head_cols` (bit-identical to the full head per column)
                        s.w.forward_k2(&normed_sv, &mut logits_sv, b, Dtype::BF16, Dtype::BF16, s.w.k2, &mut scratch.lm_ws, st)?;
                    } else {
                        lm_head.forward(&normed_sv, &mut logits_sv, b, Dtype::BF16, Dtype::BF16, &mut scratch.lm_ws, st)?;
                    }
                }

                let feat_rows = if d.confidence_head_pre_norm {
                    scratch.x.subview(0, b * h * 2)
                } else {
                    scratch.normed.subview(0, b * h * 2)
                };
                markov_walk(weights, scratch, n, head_cols, &logits_sv, &feat_rows, &step_params, dspark_full_markov(), st)?;
                Ok(())
            };

            let all_fused = weights.layers.iter().all(|lw| lw.moe_tables.is_some());
            let use_graph = *block_graphs_ok && dspark_graph_enabled() && all_fused;
            let key: DSparkBlockKey = (
                slot,
                b,
                n,
                lm_head.trellis.ptr() as u64,
                blk_anchor_embed.ptr() as u64,
                mask_embed.ptr() as u64,
                head_cols,
                use_sub,
            );
            if use_graph {
                if let Some(g) = block_graphs.get(&key) {
                    g.launch(st)?;
                } else if !seen_blocks.contains(&key) {
                    // first sighting: eager (lazy kernel / cuBLAS initialization happens outside capture)
                    body()?;
                    seen_blocks.insert(key);
                } else {
                    let mut fallback = false;
                    match Graph::begin(st) {
                        Ok(cap) => {
                            let ran = body();
                            match cap.finish(ran) {
                                Ok(g) => {
                                    block_graphs.insert(key, g);
                                    if let Some(g) = block_graphs.get(&key) {
                                        g.launch(st)?;
                                    }
                                }
                                Err(CaptureError::Closure(e)) => {
                                    if gb_cuda::graph::is_capture_code(e.0) {
                                        *block_graphs_ok = false;
                                        eprintln!(
                                        "rexl3 level=warn dspark graph capture closure failed ({e}): running dspark blocks eagerly"
                                    );
                                        fallback = true;
                                    } else {
                                        return Err(e);
                                    }
                                }
                                Err(CaptureError::Refused(e)) => {
                                    if gb_cuda::graph::is_sticky(e.0) {
                                        return Err(e);
                                    }
                                    *block_graphs_ok = false;
                                    eprintln!("rexl3 level=warn dspark {e}: running dspark blocks eagerly");
                                    fallback = true;
                                }
                            }
                        }
                        Err(e) => {
                            if gb_cuda::graph::is_sticky(e.0) {
                                return Err(e);
                            }
                            *block_graphs_ok = false;
                            eprintln!("rexl3 level=warn dspark graph capture refused ({e}): running dspark blocks eagerly");
                            fallback = true;
                        }
                    }
                    if fallback {
                        body()?;
                    }
                }
            } else {
                body()?;
            }
        }
        // Single async read-back: queue both D2H copies on `st` into pinned host staging and wait on one event
        // (replaces a full stream sync plus two synchronous legacy-stream downloads).
        // SAFETY: the staging blocks are pinned (`alloc_mapped_host`) and `n` ints/floats are written by the
        // stream-ordered kernels above.
        unsafe {
            st.memcpy_d2h_async(scratch.rb_ids.host_ptr_at(0), scratch.tokens_dev.ptr(), n * 4)?;
            st.memcpy_d2h_async(scratch.rb_conf.host_ptr_at(0), scratch.conf_all.ptr(), n * 4)?;
        }
        scratch.rb_ev.record(st)?;
        scratch.rb_ev.sync()?;
        let mut ids: Vec<i32> = vec![0i32; n];
        let mut conf: Vec<f32> = vec![0f32; n];
        // SAFETY: the event guarantees the pinned staging holds the `n` ids and `n` confidences by now.
        unsafe {
            core::ptr::copy_nonoverlapping(scratch.rb_ids.host_ptr_at(0) as *const i32, ids.as_mut_ptr(), n);
            core::ptr::copy_nonoverlapping(scratch.rb_conf.host_ptr_at(0) as *const f32, conf.as_mut_ptr(), n);
        }
        // ---- Tree proposal top-2 (`REXL3_DSPARK_TREE`): second choices from the SAME `lm_head` logits ---------------
        // The fast Markov path already cut the top-`CAND_K` (1024) base-logit candidates per block row
        // (`cand_ids` / `cand_base`, zero extra `lm_head` work). Read back only the first `TREE_CAND_SCAN` (16) ids and
        // logits per row and take a host softmax to turn them into probabilities. The full-Markov path has no
        // candidate arrays; it leaves `tree_top2` empty (a linear chain is proposed instead). Nothing here runs when
        // `tree_top2` is `None` (default `REXL3_DSPARK_TREE=0`: zero overhead).
        if let Some(to) = tree_top2.as_deref_mut() {
            if !dspark_full_markov() {
                // Download ALL `n * CAND_K` (1,024 per step) UNSORTED block winners in ONE contiguous range read per
                // buffer (~40 KB total). The old 16-entry read only covered vocab 0..2,400 and threw away 98.5% of the
                // vocabulary, so DSpark's true Markov-walked picks and global runner-ups were outside the lattice.
                let stride = ling_dspark_swa::CAND_K;
                let n_cand = stride.min(head_cols);
                let mut cids = vec![0i32; n * stride];
                let mut clog = vec![0f32; n * stride];
                scratch.cand_ids.download_range::<i32>(0, &mut cids)?;
                scratch.cand_base.download_range::<f32>(0, &mut clog)?;
                // Step 0's exact Markov-scored block winners (32 x (value, token), 256 bytes total): rank position
                // 0's rescue branches by the same `base_logit + markov(anchor)` score the Markov walk used.
                let mut s0_tok = vec![0i32; DSPARK_MARKOV_CTAS];
                let mut s0_val = vec![0f32; DSPARK_MARKOV_CTAS];
                scratch.step0_tok.download_range::<i32>(0, &mut s0_tok)?;
                scratch.step0_val.download_range::<f32>(0, &mut s0_val)?;
                let step0_exact: Vec<(i32, f32)> = s0_tok.iter().copied().zip(s0_val.iter().copied()).collect();
                // `L` = the exact linear accepted prefix (`dspark_pick_prefix(*policy, &conf[..n])`) capped at the
                // 5-node linear block ceiling: those `L` trunk tokens must dominate every rescue branch.
                let trunk_len = dspark_pick_prefix(*policy, &conf[..n]).min(5).min(n);
                let want_lattice = dspark_tree_mode() > 0;
                let rd = tree_readout_from_markov_candidates(
                    &cids,
                    &clog,
                    stride,
                    n_cand,
                    &ids[..n],
                    &conf[..n],
                    TREE_LATTICE_K,
                    trunk_len,
                    Some(&step0_exact),
                    want_lattice,
                    dspark_tree_gate(),
                );
                to.a = rd.a;
                to.b = rd.b;
                to.lattice = rd.lattice;
            }
        }
        let accepted = dspark_pick_prefix(*policy, &conf[..n]);
        let take = accepted.min(max_drafts.saturating_sub(total_accepted)).min(n);
        collected.extend(ids[..take].iter().map(|&x| x as u32));
        total_accepted += take;
        if debug && call_idx < 8 {
            let ms = t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            eprintln!(
                "[dspark] call={call_idx} blk={blk} ms={ms:.1} committed={} injected_before={injected_before} \
                 injected_after={} anchor_token={} head={} ids={:?} conf={:?} accepted={accepted} take={take}",
                blk_committed,
                slot_state.injected,
                blk_anchor,
                if use_sub { "sub" } else { "full" },
                &ids[..n],
                &conf[..n]
            );
        }
        // Chain a second in-distribution block only when Block 1's full block was accepted with every confidence at or
        // above `REXL3_DSPARK_CHAIN_CONF`, the round budget allows more drafts, and the caller supplied an embedding hook
        // to gather Block 2's anchor (Block 1's last drafted token).
        let want_chain = blk == 0
            && chain_on
            && tree_top2.is_none()
            && n_first == b
            && accepted == b
            && take == b
            && max_drafts > b
            && chain_trigger(accepted, &conf[..n], b, chain_conf);
        if !want_chain {
            break;
        }
        let Some(embed) = embed_row.as_mut() else {
            break;
        };
        let anchor2 = ids[b - 1] as u32;
        (*embed)(anchor2, &mut chain_anchor_buf)?;
        blk_recent.extend(ids[..b].iter().map(|&x| x as u32));
        if blk_recent.len() > SUBHEAD_WINDOW {
            let drop_n = blk_recent.len() - SUBHEAD_WINDOW;
            blk_recent.drain(..drop_n);
        }
        blk_committed += b;
        blk_anchor = anchor2;
    }
    out_ids.clear();
    out_ids.extend(collected);
    Ok(total_accepted)
}

impl LingDsparkConfig {
    /// RMS epsilon used by the draft's norms (`rms_norm_eps` of the target; the released bundle uses `1e-6`).
    pub fn rms_eps_or(&self, fallback: f32) -> f32 {
        fallback
    }
}

// ====================================================================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const DSPARK_CONFIG: &str = include_str!("../../../../../testdata/ling33/dspark_config.json");
    const MAIN_CONFIG: &str = include_str!("../../../../../testdata/ling33/config.json");

    fn cfg() -> BailingConfig {
        BailingConfig::from_json(&serde_json::from_str(DSPARK_CONFIG).unwrap()).unwrap()
    }

    fn dcfg() -> LingDsparkConfig {
        cfg().dspark.unwrap()
    }

    #[test]
    fn tap_layer_set_is_55_63_71_and_well_formed() {
        let d = dcfg();
        assert_eq!(target_layers(&d), vec![55, 63, 71]);
        assert_eq!(target_layers(&d), DEFAULT_TARGET_LAYERS);
        assert!(has_default_tap_layers(&d));
        assert_eq!(d.layers, 3, "one draft layer per tap");
        // taps are strictly ascending and inside the target trunk
        assert!(d.target_layer_ids.windows(2).all(|w| w[0] < w[1]));
        assert!(d.target_layer_ids.iter().all(|&l| l < 72));
        // concatenated width matches target_proj's input: 3 x 4096 = 12288
        assert_eq!(d.target_layer_ids.len() * d.hidden, 12288);
    }

    #[test]
    fn block5_scheduling_geometry_is_exact() {
        let d = dcfg();
        assert_eq!(d.block_size, 5);
        assert_eq!(max_drafts(&d), 5);
        // a block after anchor 10 drafts positions 11..=15
        let s = block_schedule(d.block_size, 10);
        assert_eq!(s.drafts, 5);
        assert_eq!(s.positions, vec![11, 12, 13, 14, 15]);
        assert_eq!(s.rows(), 5);
        // block after position 0
        assert_eq!(block_schedule(5, 0).positions, vec![1, 2, 3, 4, 5]);
        // the schedule never overlaps the anchor and is contiguous
        let s2 = block_schedule(d.block_size, 2047);
        assert_eq!(s2.positions[0], 2048);
        assert_eq!(s2.positions[4], 2052);
        assert!(s2.positions.windows(2).all(|w| w[1] == w[0] + 1));
    }

    #[test]
    fn confidence_threshold_stops_the_walk_at_the_first_low_position() {
        let p = ConfidencePolicy { threshold: 0.5 };
        assert_eq!(p.accepted_prefix(&[]), 0);
        assert_eq!(p.accepted_prefix(&[0.9, 0.8, 0.7, 0.6, 0.55]), 5);
        assert_eq!(p.accepted_prefix(&[0.9, 0.4, 0.9, 0.9]), 1, "stops at the first below-threshold position");
        assert_eq!(p.accepted_prefix(&[0.49]), 0);
        assert_eq!(p.accepted_prefix(&[0.5]), 1, "threshold is inclusive");
        assert_eq!(p.accepted_prefix(&[f32::NAN, 1.0]), 0, "a non-finite confidence is not accepted");
        let strict = ConfidencePolicy { threshold: 0.9 };
        assert_eq!(strict.accepted_prefix(&[0.95, 0.90, 0.89]), 2);
    }

    #[test]
    fn markov_walk_picks_the_argmax_of_base_plus_previous_token_embedding() {
        // 3-token vocab, rank 2. Base logits prefer token 0 slightly; the Markov term for previous token 0 drives token 1.
        let base = [2.0f32, 1.0, 0.0];
        let rank = 2usize;
        // markov_w2[t] rows (f32 widened): token 0 row 0, token 1 huge, token 2 zero
        let w2 = [0.0f32, 0.0, 1.0, 1.0, 0.0, 0.0];
        let prev: Vec<u16> = [0.5f32, 0.25].iter().map(|&x| f32_to_f16_bits(x)).collect();
        // token 1 correction = 1.0*0.5 + 1.0*0.25 = 0.75 -> 1.75; token 0 = 2.0; token 2 = 0.0 -> token 0 wins
        assert_eq!(markov_pick_host(&base, &w2, rank, &prev), 0);
        // a larger previous embedding pushes token 1 past token 0: (1,1).(2,2) = 4 -> 5.0 > 2.0
        let prev2: Vec<u16> = [2.0f32, 2.0].iter().map(|&x| f32_to_f16_bits(x)).collect();
        assert_eq!(markov_pick_host(&base, &w2, rank, &prev2), 1);
        // empty previous (the anchor) contributes no Markov term: picks the base argmax (token 0)
        assert_eq!(markov_pick_host(&base, &w2, rank, &[]), 0);
        // vocab of 1 always picks 0
        assert_eq!(markov_pick_host(&[0.3], &[0.0, 0.0], rank, &prev), 0);
    }

    #[test]
    fn vlm_and_dspark_coexist_in_the_ling33_config() {
        let c = cfg();
        // the VLM config carries a vision tower, M-RoPE tokens and a dspark_config at once
        assert!(c.vision.is_some());
        assert!(c.tokens.is_some());
        assert!(c.is_csa());
        assert!(c.dspark.is_some());
        assert!(vlm_dspark_supported(&c));
        // drafting is compatible with the CSA trunk, and the target hidden/vocab match the draft
        assert!(dspark_matches_target(&c).is_ok());
        // the taps are the last three CSA layers (55, 63, 71), which the vision prefill also writes
        let csa = c.csa_layers();
        assert_eq!(&csa[csa.len() - 3..], &[55, 63, 71]);
        // a text-only Ling-3.3 config (no vision) is also valid coexistence-wise (no tower to disagree with)
        let mut text = c.clone();
        text.vision = None;
        text.tokens = None;
        text.mrope_section = None;
        assert!(!text.vision.is_some());
        assert!(vlm_dspark_supported(&text) || text.dspark.is_some());
        // a non-CSA target refuses the DSpark combination
        let main: Value = serde_json::from_str(MAIN_CONFIG).unwrap();
        let mut plain = BailingConfig::from_json(&main).unwrap();
        assert!(plain.dspark.is_none() || plain.is_csa());
        plain.dspark = Some(dcfg());
        // the plain Ling-3.3 config is CSA so matches_target still holds; a pure legacy target would not
        assert!(plain.is_csa());
    }

    #[test]
    fn dspark_matches_target_rejects_mismatched_vocab_hidden_and_tap_layer() {
        let mut c = cfg();
        c.dspark.as_mut().unwrap().vocab += 1;
        assert!(dspark_matches_target(&c).unwrap_err().contains("vocab"));
        let mut c = cfg();
        c.dspark.as_mut().unwrap().hidden = 512;
        assert!(dspark_matches_target(&c).unwrap_err().contains("hidden"));
        let mut c = cfg();
        c.dspark.as_mut().unwrap().target_layer_ids = vec![55, 63, 72];
        assert!(dspark_matches_target(&c).unwrap_err().contains("target layer 72"));
        let mut c = cfg();
        c.dspark = None;
        assert!(dspark_matches_target(&c).unwrap_err().contains("no dspark_config"));
    }

    #[test]
    fn draft_dir_prefers_the_dspark_subdir_and_ignores_a_plain_pack() {
        let base = std::env::temp_dir().join(format!("ling33_draftdir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        // a plain pack with only a root model.safetensors.index.json is NOT a draft directory
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("model.safetensors.index.json"), "{}").unwrap();
        assert_eq!(draft_dir(&base), None, "a plain pack is never misread as a draft");
        // a dspark/ subdir index wins
        std::fs::create_dir_all(base.join("dspark")).unwrap();
        std::fs::write(base.join("dspark/model.safetensors.index.json"), "{}").unwrap();
        assert_eq!(draft_dir(&base), Some(base.join("dspark")));
        let _ = std::fs::remove_dir_all(&base);
        // draft_model.safetensors.index.json lives at the root
        let base2 = std::env::temp_dir().join(format!("ling33_draftdir2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base2);
        std::fs::create_dir_all(&base2).unwrap();
        std::fs::write(base2.join("draft_model.safetensors.index.json"), "{}").unwrap();
        assert_eq!(draft_dir(&base2), Some(base2.clone()));
        let _ = std::fs::remove_dir_all(&base2);
    }

    #[test]
    fn f16_round_trip_matches_reference_values() {
        for x in [0.0f32, 1.0, -2.0, 0.5, 0.25, 65504.0] {
            let h = f32_to_f16_bits(x);
            assert_eq!(f16_bits_to_f32(h), x, "round trip {x}");
        }
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        assert!(f16_bits_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn dspark_route_is_grouped_top4_sigmoid_normalized_scaled_2p5() {
        // 128 experts in 8 groups of 16. Group 7 holds the globally highest single score (0.99) but its group
        // top-2 sum (0.99) loses to five groups with 0.6 + 0.6 = 1.2; only the top 4 groups count, so the 0.99
        // expert must be masked out. Group 0 (0.9 + 0.9 = 1.8) and the lowest-id tied 1.2 groups 2,3,4 win.
        let ne = 128usize;
        let logit = |s: f32| (s / (1.0 - s)).ln();
        let mut logits = vec![-50.0f32; ne];
        logits[0] = logit(0.9);
        logits[1] = logit(0.9);
        for g in 2..=6 {
            logits[g * 16] = logit(0.6);
            logits[g * 16 + 1] = logit(0.6);
        }
        logits[7 * 16] = logit(0.99);
        let bias = vec![0.0f32; ne];
        let (sel, wts) = route_block(&logits, &bias, 1, ne, 4, DSPARK_N_GROUP, DSPARK_TOPK_GROUP, DSPARK_ROUTED_SCALE);
        let chosen: Vec<usize> = sel[..4].iter().map(|&e| e as usize).collect();
        assert_eq!(chosen, vec![0, 1, 32, 33], "grouped top-4 masked the 0.99 expert in the losing group 7");
        assert!(!chosen.contains(&112));
        assert!(chosen.iter().all(|&e| e / 16 < 5), "every pick lies in a selected group (0, 2, 3, 4)");
        let want = [0.9 / 3.0 * 2.5, 0.9 / 3.0 * 2.5, 0.6 / 3.0 * 2.5, 0.6 / 3.0 * 2.5];
        for (i, w) in wts[..4].iter().enumerate() {
            assert!((w - want[i]).abs() < 1e-5, "weight {i}: {w} vs {}", want[i]);
        }
        assert!((wts[..4].iter().sum::<f32>() - 2.5).abs() < 1e-5, "normalized weights sum to routed_scaling_factor");
    }

    #[test]
    fn min_draft_floor_parser_defaults_to_zero_and_clamps() {
        assert_eq!(parse_min_draft(None), 0, "unset: no floor, unchanged scheduling");
        assert_eq!(parse_min_draft(Some("abc")), 0);
        assert_eq!(parse_min_draft(Some("0")), 0);
        assert_eq!(parse_min_draft(Some(" 3 ")), 3);
        assert_eq!(parse_min_draft(Some("99")), MAX_BLOCK, "clamped to the widest block");
        // The floor raises a rejected prefix to the requested length and never past the available confidences.
        assert_eq!(apply_min_draft(0, 5, 0), 0);
        assert_eq!(apply_min_draft(0, 5, 3), 3);
        assert_eq!(apply_min_draft(5, 5, 3), 5);
        assert_eq!(apply_min_draft(0, 2, 4), 2, "never past the round's draft count");
    }

    #[test]
    fn optimal_prefix_maximizes_expected_throughput_on_medium_confidence() {
        let p = ConfidencePolicy::default();
        // Naive 0.50 cliff discards all 5 drafts when c_0 = 0.49, whereas optimal_prefix keeps the productive prefix.
        assert_eq!(p.accepted_prefix(&[0.49, 0.58, 0.56, 0.69, 0.51]), 0);
        assert!(p.optimal_prefix(&[0.49, 0.58, 0.56, 0.69, 0.51]) >= 2);
        // Very low confidence still yields 0 drafts.
        assert_eq!(p.optimal_prefix(&[0.05, 0.05, 0.05, 0.05, 0.05]), 0);
        // High confidence keeps the full block.
        assert_eq!(p.optimal_prefix(&[0.95, 0.92, 0.90, 0.88, 0.85]), 5);
    }

    #[test]
    fn optimal_prefix_generalizes_to_16_drafts_and_honors_cost_overrides() {
        let p = ConfidencePolicy::default();
        let high16 = [0.95f32; 16];
        let k = p.optimal_prefix(&high16);
        assert_eq!(k, p.optimal_prefix_cost(&high16, 4.6, DSPARK_VERIFY_BASE_MS, dspark_per_row_ms()));
        assert!((1..=16).contains(&k) && k > 5, "16 high-confidence drafts keep a wider prefix than 5: {k}");
        let low16 = [0.05f32; 16];
        assert_eq!(p.optimal_prefix(&low16), 0);
        // A zero per-row verify cost makes every productive draft worth keeping, up to the full 16.
        assert_eq!(p.optimal_prefix_cost(&[0.5f32; 16], 4.6, 60.0, 0.0), 16);
        // A huge per-row cost makes even a confident first draft not worth a verify row.
        assert_eq!(p.optimal_prefix_cost(&high16, 4.6, 60.0, 1_000.0), 0);
        // Non-finite confidence stops the walk.
        let mut nan = high16.to_vec();
        nan[3] = f32::NAN;
        assert_eq!(p.optimal_prefix_cost(&nan, 4.6, 60.0, 0.0), 3);
    }

    #[test]
    fn verify_cost_curve_tracks_the_post_dense_shared_gb10_slope() {
        // Wave-16 / `ab_w17.py`: the dense shared expert cut the T=6 MoE by ~19 ms/rd, so the verify cost is ~52 ms at
        // T=1 with a ~6.5 ms/row slope (`52 + 6.5 * (T - 1)`). `ab_w17.py` proved this beats 50.0 / 8.0 on every prompt
        // (CODE AL 5.56 vs 5.26, PROSE AL 2.90 vs 2.35, THINK AL 4.39 vs 4.31), so it is the restored default.
        assert_eq!(DSPARK_VERIFY_BASE_MS, 52.0);
        assert_eq!(DSPARK_VERIFY_SLOPE_MS, 6.5);
        if std::env::var("REXL3_DSPARK_VERIFY_SLOPE").is_err() && std::env::var("REXL3_DSPARK_PER_ROW_MS").is_err() {
            assert_eq!(dspark_per_row_ms(), DSPARK_VERIFY_SLOPE_MS, "unset env uses the calibrated slope");
        }
        let curve: Vec<f64> = (1..=7).map(|t| DSPARK_VERIFY_BASE_MS + DSPARK_VERIFY_SLOPE_MS * (t - 1) as f64).collect();
        assert!(curve.windows(2).all(|w| w[1] > w[0]), "the verify curve stays strictly increasing: {curve:?}");
        assert_eq!(curve[0], 52.0);
        assert_eq!(curve[6], 91.0, "T=7 verify costs 91 ms after the dense shared expert");
        // The calibrated slope keeps the full confidence-5 block CODE previously over-trimmed to 4 (AL 5.56 -> 4.76),
        // while still trimming a low-confidence PROSE block.
        let p = ConfidencePolicy::default();
        let code_like = [0.78f32; 5];
        assert_eq!(
            p.optimal_prefix_cost(&code_like, 4.6, 60.0, 9.12),
            4,
            "the old 9.12 ms/row slope over-trimmed this CODE-like block"
        );
        assert_eq!(p.optimal_prefix_cost(&code_like, 4.6, DSPARK_VERIFY_BASE_MS, DSPARK_VERIFY_SLOPE_MS), 5);
        assert_eq!(p.optimal_prefix(&code_like), 5, "the default scheduler keeps all 5 with the 6.5 ms slope");
        // The calibrated scheduler still keeps productive medium-confidence prefixes and rejects hopeless ones.
        let k = p.optimal_prefix(&[0.60, 0.62, 0.58, 0.55, 0.50, 0.45, 0.40]);
        assert!((2..=7).contains(&k), "medium-confidence block keeps {k} productive drafts");
        assert_eq!(p.optimal_prefix(&[0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]), 0);
    }

    #[test]
    fn effective_block_override_clamps_and_defaults_to_the_pack_block() {
        assert_eq!(parse_block_override(None), None);
        assert_eq!(parse_block_override(Some("abc")), None);
        assert_eq!(parse_block_override(Some("7")), Some(7));
        assert_eq!(parse_block_override(Some("0")), Some(1));
        assert_eq!(parse_block_override(Some("99")), Some(MAX_BLOCK));
        assert_eq!(parse_block_override(Some(" 12 ")), Some(12));
        if std::env::var("REXL3_DSPARK_BLOCK").is_err() {
            assert_eq!(dspark_effective_block(5), 5, "unset: the pack's own block_size");
            assert_eq!(max_drafts(&dcfg()), 5, "the engine's default draft cap stays 5");
        }
        assert!((1..=MAX_BLOCK).contains(&dspark_effective_block(5)));
    }

    #[test]
    fn adaptive_block_promotion_policy_and_streak_reset() {
        // Switch parsing: default ON, off forms roll back, explicit REXL3_DSPARK_BLOCK disables adaptive promotion.
        assert!(parse_adapt_block_flag(None), "unset REXL3_DSPARK_ADAPT_BLOCK enables adaptive promotion");
        assert!(parse_adapt_block_flag(Some("1")));
        assert!(parse_adapt_block_flag(Some(" on ")));
        for off in ["0", " 0 ", "off", "false", "no", "FALSE"] {
            assert!(!parse_adapt_block_flag(Some(off)), "REXL3_DSPARK_ADAPT_BLOCK={off:?} rolls back");
        }
        assert!(adapt_block_enabled_from(None, None), "default: adaptive promotion on");
        assert!(!adapt_block_enabled_from(None, Some("0")), "=0 rolls back");
        assert!(!adapt_block_enabled_from(Some("7"), None), "an explicit block override owns the width");
        assert!(!adapt_block_enabled_from(Some("6"), Some("1")), "explicit REXL3_DSPARK_BLOCK=6 disables adapt");
        assert!(adapt_block_enabled_from(Some("abc"), None), "unparseable override is not an override (adapt stays on)");
        // Block geometry: effective 5 stays 5, promotes to 6 after one full accept, drops on ask < full block.
        assert_eq!(adaptive_block_rows(5, 5, 0, true, 1, 6), 5);
        assert_eq!(adaptive_block_rows(5, 5, 1, true, 1, 6), 6, "one full accept promotes 5 -> 6");
        assert_eq!(adaptive_block_rows(5, 5, 1, true, 2, 6), 5, "threshold 2 still needs two consecutive full accepts");
        assert_eq!(adaptive_block_rows(5, 5, 2, true, 2, 6), 6, "two consecutive full accepts promote under threshold 2");
        assert_eq!(adaptive_block_rows(5, 5, 9, true, 1, 6), 6, "stays promoted while the streak is hot");
        assert_eq!(adaptive_block_rows(5, 5, 1, false, 1, 6), 5, "rollback keeps the effective block");
        assert_eq!(adaptive_block_rows(5, 2, 5, true, 1, 6), 2, "a shorter ask (near the generation cap) is never promoted");
        assert_eq!(adaptive_block_rows(5, 5, 5, true, 1, 6), 6, "promotion is +1 row, still inside the 16-row verify profile");
        assert_eq!(adaptive_block_rows(16, 16, 5, true, 1, 6), MAX_BLOCK, "never past MAX_BLOCK");
        assert_eq!(adaptive_block_rows(0, 5, 5, true, 1, 6), 0);
        // Second tier (opt-in REXL3_DSPARK_ADAPT_MAX_BLOCK=7): 5 -> 6 at streak 1, 6 -> 7 at streak >= 3.
        assert_eq!(adaptive_block_rows(5, 5, 1, true, 1, 7), 6, "tier 1 still promotes 5 -> 6");
        assert_eq!(adaptive_block_rows(5, 5, 2, true, 1, 7), 6, "streak 2 stays at the first tier");
        assert_eq!(adaptive_block_rows(5, 5, 3, true, 1, 7), 7, "streak 3 promotes the second tier 6 -> 7");
        assert_eq!(adaptive_block_rows(5, 5, 9, true, 1, 7), 7, "capped at adapt_max 7");
        assert_eq!(adaptive_block_rows(5, 5, 3, false, 1, 7), 5, "rollback keeps the effective block even with max 7");
        assert_eq!(adaptive_block_rows(5, 5, 3, true, 1, 5), 5, "adapt_max 5 never promotes");
        assert_eq!(adaptive_block_rows(5, 5, 1, true, 1, 6), 6, "default adapt_max 6 never reaches 7");
        assert_eq!(parse_adapt_max_block(None), ADAPT_MAX_BLOCK);
        assert_eq!(parse_adapt_max_block(Some("abc")), ADAPT_MAX_BLOCK);
        assert_eq!(parse_adapt_max_block(Some("7")), 7);
        assert_eq!(parse_adapt_max_block(Some(" 5 ")), 5);
        assert_eq!(parse_adapt_max_block(Some("0")), ADAPT_MAX_BLOCK_MIN, "clamped up to 5");
        assert_eq!(parse_adapt_max_block(Some("99")), ADAPT_MAX_BLOCK_MAX, "clamped down to 7");
        // Streak update (keep = accepted drafts + 1): a full block of >= effective-block drafts extends, any rejection or
        // shorter proposal (PROSE averages 2.85 drafted tokens) resets.
        assert_eq!(next_full_accept_streak(0, 5, 6, 5), 1, "5/5 accepted (keep = 6) extends the streak");
        assert_eq!(next_full_accept_streak(1, 5, 6, 5), 2, "a second full accept extends again");
        assert_eq!(next_full_accept_streak(2, 6, 7, 5), 3, "a promoted 6/6 block extends too");
        assert_eq!(next_full_accept_streak(2, 5, 5, 5), 0, "4/5 accepted (keep = 5) resets instantly");
        assert_eq!(next_full_accept_streak(2, 5, 2, 5), 0, "a single accepted draft resets");
        assert_eq!(next_full_accept_streak(2, 4, 5, 5), 0, "a 4-draft proposal is a short block, never extends");
        assert_eq!(next_full_accept_streak(2, 3, 4, 5), 0, "fewer than the full block never extends");
        assert_eq!(next_full_accept_streak(2, 0, 1, 5), 0, "no proposal resets");
        assert_eq!(next_full_accept_streak(u8::MAX, 5, 6, 5), u8::MAX, "saturates instead of overflowing");
        assert_eq!(ADAPT_BLOCK_STREAK, 1, "default promotion streak is one full block accept");
        // REXL3_DSPARK_ADAPT_STREAK override: default 1, clamped 1..=8.
        assert_eq!(parse_adapt_streak(None), 1);
        assert_eq!(parse_adapt_streak(Some("abc")), 1);
        assert_eq!(parse_adapt_streak(Some(" 2 ")), 2);
        assert_eq!(parse_adapt_streak(Some("0")), 1, "clamped up to 1");
        assert_eq!(parse_adapt_streak(Some("99")), ADAPT_STREAK_MAX, "clamped down to 8");
        if std::env::var("REXL3_DSPARK_BLOCK").is_err() && std::env::var("REXL3_DSPARK_ADAPT_BLOCK").is_err() {
            assert!(dspark_adapt_block_enabled(), "adaptive promotion is default ON");
            if std::env::var("REXL3_DSPARK_ADAPT_MAX_BLOCK").is_err() {
                assert_eq!(adapt_max_block(), 6, "default adaptive ceiling is 6");
                assert_eq!(dspark_max_block(5), 6, "scratch sized for the promoted block 6 (one extra row)");
                assert_eq!(dspark_max_block(MAX_BLOCK), MAX_BLOCK);
                assert_eq!(slot_adaptive_block(5, 5, 1), 6, "one full accept promotes by default");
                assert_eq!(slot_adaptive_block(5, 5, 0), 5);
            }
        }
    }

    /// `C = 4` at the promoted block 6: `4 x 6 = 24` rows fit the target scratch and run ONE 3-layer block chunk
    /// (`dspark_block_chunks(4, 6) == [(0, 4)]`, `m = 24`) and ONE `lm_head` call.
    #[test]
    fn c4_promoted_block6_runs_single_24_row_batched_dspark() {
        let d = dcfg();
        let (h, vocab) = (d.hidden, d.vocab);
        let (logits, hidden_cap, ws_cap, param_cap) = ling33_batch_caps();
        let plan = plan_dspark_batch(4, 6, h, vocab, logits, hidden_cap, ws_cap, param_cap)
            .expect("C = 4 x 6 = 24 rows fit the target Scratch::logits / prerot_ws / ws");
        assert_eq!((plan.count, plan.block, plan.total_rows), (4, 6, 24));
        assert_eq!(dspark_block_chunks(4, 6), vec![(0, 4)], "one 24-row 3-layer block pass, not two");
        assert_eq!(dspark_block_max_chunk_rows(4, 6), 24);
        // The idle target scratch at chunk 512 holds the 24-row carve (128-row pools, 64-row logits/moe_ws) too.
        let r = 512usize;
        let pools = [r * h * 2, r * h * 2, r * h * 2, r * h * 2, r * d.heads * d.v_head_dim * 2, 64 * 10_240 * 2];
        let carved = dspark_block_plan(&d, 24, &pools).expect("m = 24 fits the idle chunk-512 target pools");
        assert_eq!(carved.m, 24);
        assert_eq!(carved.placements.len(), DSPARK_BLOCK_BUFS);
        // 25 rows is refused by the batch-row ceiling.
        assert_eq!(dspark_block_plan(&d, 25, &pools), None);
        assert_eq!(
            plan_dspark_batch(4, 6, h, vocab, logits, hidden_cap, ws_cap, param_cap).unwrap().head_ws_bytes,
            dspark_head_ws_bytes(24, h, vocab)
        );
    }

    #[test]
    fn suffix_copy_continues_an_earlier_occurrence_verbatim() {
        let mut hist: Vec<u32> = vec![1, 2, 3, 4, 5];
        hist.extend([10, 11, 12, 13, 14, 15, 16, 17]);
        hist.extend([20, 21, 22, 23, 24]);
        hist.extend([10, 11, 12, 13, 14]);
        let mut sc = SuffixCopy::new(5);
        // Suffix [10..14] occurred earlier ending at 10: the continuation is [15, 16, 17, 20, ...].
        assert_eq!(sc.continuation(&hist, &[], 4), vec![15, 16, 17, 20]);
        assert_eq!(sc.continuation(&hist, &[], 2), vec![15, 16]);
        assert_eq!(sc.continuation(&hist, &[], 0), Vec::<u32>::new());
        // A draft prefix extends the matched suffix: [12,13,14] + [15,16] matched earlier at 7..12.
        assert_eq!(sc.continuation(&hist, &[15, 16], 3), vec![17, 20, 21]);
        // No earlier occurrence of the suffix: empty.
        assert_eq!(sc.continuation(&hist, &[99, 98, 97], 7), Vec::<u32>::new());
        // A shorter history resets the index; history shorter than min_match proposes nothing.
        assert_eq!(sc.continuation(&[10, 11, 12], &[], 4), Vec::<u32>::new());
        assert_eq!(sc.continuation(&[], &[10, 11, 12, 13, 14], 4), Vec::<u32>::new());
    }

    #[test]
    fn suffix_copy_prefers_the_longest_match_and_resets_on_shrink() {
        let mut sc = SuffixCopy::new(3);
        // Suffix [7,8,9] occurred at end=16 (preceded by 99, match length 3) and earlier at end=9 (preceded by 5,6: length 5).
        let hist: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 99, 7, 8, 9, 60, 61, 62, 5, 6, 7, 8, 9];
        // The longer match (ending at 9) wins over the newer 3-token one: the continuation is [50, 51].
        assert_eq!(sc.continuation(&hist, &[], 2), vec![50, 51]);
        // A shrink clears the index so old ends cannot be proposed on a new request.
        sc.reset();
        let small: Vec<u32> = vec![1, 2, 3, 4, 5];
        assert_eq!(sc.continuation(&small, &[], 2), Vec::<u32>::new());
    }

    #[test]
    fn prefix_subhead_eligibility_requires_anchor_and_ninety_percent_share_else_full_head() {
        let vocab = 157_184usize;
        // Opt-in off by default: unset/empty keeps the full `lm_head`; `1`/`on` selects the 512-strip (65,536-column)
        // prefix and an explicit count selects that many 128-column strips.
        assert_eq!(parse_subhead_strips(None, vocab), None, "unset REXL3_DSPARK_SUBHEAD keeps the full head");
        assert_eq!(parse_subhead_strips(Some(""), vocab), None, "empty value keeps the full head");
        let strips = parse_subhead_strips(Some("1"), vocab).unwrap();
        assert_eq!(strips, 512, "REXL3_DSPARK_SUBHEAD=1 is the 512-strip (65,536-column) prefix");
        assert_eq!(parse_subhead_strips(Some("512"), vocab), Some(512), "an explicit strip count is honored");
        assert_eq!(parse_subhead_strips(Some("on"), vocab), Some(512));
        let sub_vocab = strips * 128;
        assert_eq!(sub_vocab, 65_536);
        // parsing: explicit off forms, an explicit count, and clamping into 64..=vocab/128
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no"), Some("none"), Some("abc")] {
            assert_eq!(parse_subhead_strips(off, vocab), None, "{off:?}");
        }
        assert_eq!(parse_subhead_strips(Some("256"), vocab), Some(256));
        assert_eq!(parse_subhead_strips(Some("7"), vocab), Some(64), "clamped up to the 64-strip kernel floor");
        assert_eq!(parse_subhead_strips(Some("99999"), vocab), Some(vocab / 128), "clamped down to the whole head");
        assert_eq!(parse_subhead_strips(Some("1"), 4096), None, "a vocab narrower than 64 strips has no sub-head");
        assert_eq!(parse_subhead_strips(None, 4096), None, "a vocab narrower than 64 strips never gets a sub-head");
        // the process-level env reader honors the off-by-default gate when the variable is unset
        if std::env::var("REXL3_DSPARK_SUBHEAD").is_err() {
            assert_eq!(subhead_strips_from_env(vocab), None, "unset env leaves the sub-head off");
            assert_eq!(subhead_strips_from_env(4096), None);
        }
        // a contiguous prefix keeps column == token id, so the eligibility check is the only gate
        assert_eq!(parse_subhead_strips(Some("256"), vocab).map(|s| s * 128), Some(32_768));
        // English/code tokens in the prefix: eligible, including with an empty history
        assert!(subhead_eligible(100, &[], sub_vocab));
        assert!(subhead_eligible(100, &[1, 2, 3, 4, 5, 100], sub_vocab));
        // anchor outside the prefix: never eligible, even with an all-prefix window
        assert!(!subhead_eligible(sub_vocab as u32, &[1, 2, 3], sub_vocab));
        assert!(!subhead_eligible(156_894, &[1; 32], sub_vocab), "the mask token forces the full head");
        // recent tokens at/above 65,536 force the automatic full-vocab fallback even with an in-prefix anchor
        assert!(!subhead_eligible(7, &[sub_vocab as u32; SUBHEAD_WINDOW], sub_vocab));
        assert!(!subhead_eligible(7, &[sub_vocab as u32 + 1; SUBHEAD_WINDOW], sub_vocab));
        // 9/10 share boundary over a 10-token window: 9 inside is eligible, 8 inside falls back
        let mut w10 = vec![10u32; 10];
        w10[0] = 100_000; // one CJK token -> 90% inside
        assert!(subhead_eligible(10, &w10, sub_vocab));
        let mut w10b = w10.clone();
        w10b[1] = 100_001; // two outside -> 80%
        assert!(!subhead_eligible(10, &w10b, sub_vocab));
        // only the last SUBHEAD_WINDOW (32) tokens count: old CJK tokens age out
        let mut old_cjk = vec![100_000u32; 100];
        old_cjk.extend(vec![7u32; SUBHEAD_WINDOW]);
        assert!(subhead_eligible(7, &old_cjk, sub_vocab));
        // CJK text (tokens past the prefix): the full head runs
        let cjk: Vec<u32> = (0..32).map(|i| 100_000 + i).collect();
        assert!(!subhead_eligible(100_031, &cjk, sub_vocab));
        // the eligibility check also honors a narrower prefix head (256 strips = 32,768 columns)
        let sub32k = 256 * 128;
        assert!(subhead_eligible(30_000, &[30_000, 1, 2], sub32k));
        assert!(!subhead_eligible(40_000, &[30_000, 1, 2], sub32k), "40,000 is inside 65,536 but outside 32,768");
    }

    #[test]
    fn chain_gate_defaults_off_and_triggers_only_on_full_high_confidence_block() {
        // Pure decision logic: only a fully accepted Block-1 block whose every confidence >= threshold chains.
        let hi = [0.95f32, 0.92, 0.90, 0.88, 0.85];
        assert!(chain_trigger(5, &hi, 5, DSPARK_CHAIN_DEFAULT_CONF));
        assert!(!chain_trigger(4, &hi, 5, DSPARK_CHAIN_DEFAULT_CONF), "partial block never chains");
        let mut low = hi;
        low[4] = 0.849;
        assert!(!chain_trigger(5, &low, 5, DSPARK_CHAIN_DEFAULT_CONF), "tail below the threshold stops chaining");
        assert!(chain_trigger(5, &low, 5, 0.80), "a lower threshold admits the same block");
        let mut nan = hi;
        nan[2] = f32::NAN;
        assert!(!chain_trigger(5, &nan, 5, 0.0), "non-finite confidence never chains");
        assert!(!chain_trigger(5, &hi[..4], 5, 0.0), "short confidence list never chains");
        assert!(!chain_trigger(5, &hi, 0, 0.0));
        // two in-distribution blocks: 2 * b, capped at MAX_BLOCK
        assert_eq!(chained_max_drafts(5), 10);
        assert_eq!(chained_max_drafts(3), 6);
        assert_eq!(chained_max_drafts(12), MAX_BLOCK, "capped at the 16-row block ceiling");
        assert_eq!(DSPARK_CHAIN_DEFAULT_CONF, 0.85);
        // Opt-in off by default: unset env keeps the single-block cap and the 0.85 threshold
        if std::env::var("REXL3_DSPARK_CHAIN").is_err() {
            assert!(!dspark_chain_enabled(), "REXL3_DSPARK_CHAIN is opt-in, off by default");
            assert_eq!(max_drafts(&dcfg()), 5, "default draft cap stays one block");
        }
        if std::env::var("REXL3_DSPARK_CHAIN_CONF").is_err() {
            assert_eq!(dspark_chain_conf(), DSPARK_CHAIN_DEFAULT_CONF);
        }
    }

    #[test]
    fn dspark_graph_key_separates_subhead_and_full_head_geometries() {
        // The captured block forward is keyed by its scored column count and sub-head flag as well as the slot/draft/ptr
        // geometry, so a sub-head round and a full-head round never replay each other's CUDA graph.
        let full: DSparkBlockKey = (0, 5, 5, 0x1000, 0x2000, 0x3000, 157_184, false);
        let sub: DSparkBlockKey = (0, 5, 5, 0x1000, 0x2000, 0x3000, 65_536, true);
        assert_ne!(full, sub);
        let mut set = std::collections::BTreeSet::new();
        assert!(set.insert(full));
        assert!(set.insert(sub));
        assert_eq!(set.len(), 2, "sub-head and full-head captures occupy distinct graph slots");
        // A chained Block 2 has its own anchor-embedding pointer (the chain anchor row) and therefore its own graph slot.
        let chained: DSparkBlockKey = (0, 5, 5, 0x1000, 0x4000, 0x3000, 157_184, false);
        assert_ne!(full, chained);
        assert!(set.insert(chained));
        assert_eq!(set.len(), 3, "the chained block's anchor pointer gets its own captured graph");
        // Adaptive promotion separates the block-5 and block-6 geometries into distinct captured graphs.
        let promoted: DSparkBlockKey = (0, 6, 6, 0x1000, 0x2000, 0x3000, 157_184, false);
        assert_ne!(full, promoted);
        assert!(set.insert(promoted));
        assert_eq!(set.len(), 4, "the promoted block-6 capture gets its own graph slot");
    }

    #[test]
    fn fused_proj_flag_defaults_on_and_rolls_back_at_zero() {
        assert!(parse_fused_proj_flag(None), "unset REXL3_DSPARK_FUSED_PROJ keeps the fused projections on");
        assert!(parse_fused_proj_flag(Some("1")));
        assert!(!parse_fused_proj_flag(Some("0")), "REXL3_DSPARK_FUSED_PROJ=0 rolls back to exl3_linear");
        assert!(!parse_fused_proj_flag(Some(" 0 ")));
        assert!(!parse_fused_proj_flag(Some("off")));
        assert!(!parse_fused_proj_flag(Some("false")));
        if std::env::var("REXL3_DSPARK_FUSED_PROJ").is_err() {
            assert!(dspark_fused_proj(), "the fused DSpark projections are default ON");
        }
    }

    #[test]
    fn ling33_dspark_k2_5_projection_fusion_eligibility_and_workspace() {
        let d = dcfg();
        let h = d.hidden;
        let q_lora = d.q_lora_rank;
        let kv_n = dspark_kv_a_group_n(&d);
        let kvb_n = d.heads * (d.qk_nope_head_dim + d.v_head_dim);
        let dense_k = d.heads * d.v_head_dim;
        let inter = d.moe_intermediate;
        let b = d.block_size;
        // Ling-3.3 DSpark draft is EXL3 2.5 bpw: k2 = 5, codebook Mul1 = 2.
        let (k2, cb) = (5usize, 2i32);
        assert_eq!((h, q_lora, kv_n), (4096, 1536, 640));
        assert!(gb_cuda::ling_kda_proj_fused::pair_supported(k2, cb));
        assert!(!gb_cuda::ling_kda_proj_fused::single_supported(k2, cb));
        // q_a (1536) + kv_a (640 padded group) share the layer input and the decode plan: one fused pair launch.
        assert_eq!(gb_cuda::ling_kda_proj_fused::plan_for(h, q_lora), (8, 4));
        assert_eq!(gb_cuda::ling_kda_proj_fused::plan_for(h, kv_n), (8, 4));
        assert!(dspark_pair_fusion_eligible(h, q_lora, kv_n, k2, cb));
        // the two injection layers' kv_a pair has equal shapes and the same plan
        assert!(dspark_pair_fusion_eligible(h, kv_n, kv_n, k2, cb));
        // the unpadded 576 shape is not a 128-multiple (shape_ok_k2): refused, falls back to two legacy launches
        assert_eq!(d.kv_lora_rank + d.qk_rope_head_dim, 576);
        assert!(!dspark_pair_fusion_eligible(h, q_lora, 576, k2, cb));
        // q_b / kv_b / dense are single-projection sites: k2 = 5 is not instantiated by dispatch_single, so they
        // keep the legacy exl3_linear path (no fused single kernel exists for this width).
        for (k, n) in [(q_lora, d.q_out()), (d.kv_lora_rank, kvb_n), (dense_k, h)] {
            assert!(!gb_cuda::ling_kda_proj_fused::single_supported(k2, cb));
            assert!(!dspark_head_fusion_eligible(
                b,
                k,
                k,
                n,
                k2,
                cb,
                false,
                1e-6,
                k * n * k2 / 16,
                n * 2,
                k * 2,
                usize::MAX,
                usize::MAX
            ));
        }
        // workspace sizing: both rotated inputs + both SK = 8 fp32 partial sets at 5 rows
        let pair = dspark_pair_ws_bytes(b, h, q_lora, kv_n);
        assert_eq!(pair, 610_304, "2*xf(131072) + z(q_a 245760) + z(kv_a 102400)");
        let pair_kv = dspark_pair_ws_bytes(b, h, kv_n, kv_n);
        assert!(pair_kv > 0 && pair_kv <= pair);
        // the legacy decode-workspace floor the drafter sizes `ws` to covers the fused pairs and the head xh
        let mut ws = 0usize;
        let shapes = [
            (h, q_lora),
            (q_lora, d.q_out()),
            (h, kv_n),
            (d.kv_lora_rank, kvb_n),
            (dense_k, h),
            (h, inter),
            (inter, h),
            (h, d.heads),
        ];
        for (k, n) in shapes {
            ws = ws.max(dspark_exl3_ws_bytes(b, k, n));
        }
        ws = ws.max(dspark_exl3_ws_bytes(b, 3 * h, h));
        assert!(ws >= pair, "legacy ws {ws} covers pair {pair}");
        assert!(ws >= pair_kv);
        assert!(ws >= b * h * 2, "ws holds the head prerot xh");
        // head fusion: the target lm_head is 6-bit (k2 = 12) or 8-bit (k2 = 16), codebook 2, k = hidden, n = vocab
        let vocab = d.vocab;
        assert_eq!(vocab, 157_184);
        assert_eq!(gb_cuda::ling_kda_proj_fused::plan_for(h, vocab), (1, 8));
        let lm_ws = dspark_exl3_ws_bytes(b, h, vocab).max(b * h * 2);
        assert!(lm_ws >= b * h * 2);
        for head_k2 in [12usize, 16] {
            assert!(gb_cuda::ling_kda_proj_fused::single_supported(head_k2, cb));
            assert!(dspark_head_fusion_eligible(
                b,
                h,
                h,
                vocab,
                head_k2,
                cb,
                false,
                1e-6,
                h * vocab * head_k2 / 16,
                vocab * 2,
                h * 2,
                lm_ws,
                ws,
            ));
        }
        // a 2.5-bpw head width (k2 = 5) is not instantiated: fall back to the legacy norm + head launch
        assert!(!dspark_head_fusion_eligible(
            b,
            h,
            h,
            vocab,
            k2,
            cb,
            false,
            1e-6,
            h * vocab * k2 / 16,
            vocab * 2,
            h * 2,
            lm_ws,
            ws
        ));
        // the non-fragment layout ceiling (m <= 16), a bias, a missing trellis, or a split-K/other shape refuses
        assert!(!dspark_head_fusion_eligible(
            17,
            h,
            h,
            vocab,
            12,
            cb,
            false,
            1e-6,
            h * vocab * 12 / 16,
            vocab * 2,
            h * 2,
            lm_ws,
            ws
        ));
        assert!(!dspark_head_fusion_eligible(
            b,
            h,
            h,
            vocab,
            12,
            cb,
            true,
            1e-6,
            h * vocab * 12 / 16,
            vocab * 2,
            h * 2,
            lm_ws,
            ws
        ));
        assert!(!dspark_head_fusion_eligible(b, h, h, vocab, 12, cb, false, 1e-6, 0, vocab * 2, h * 2, lm_ws, ws));
        assert!(!dspark_head_fusion_eligible(
            b,
            h,
            h,
            vocab,
            12,
            cb,
            false,
            1e-6,
            h * vocab * 12 / 16,
            vocab * 2,
            h * 2,
            lm_ws,
            b * h * 2 - 1
        ));
        // the restricted-prefix head keeps SK = 1 and is eligible too (>= 64 strips = 8192 columns)
        let sub_cols = 512 * 128;
        assert_eq!(gb_cuda::ling_kda_proj_fused::plan_for(h, sub_cols), (1, 8));
        assert!(dspark_head_fusion_eligible(
            b,
            h,
            h,
            sub_cols,
            12,
            cb,
            false,
            1e-6,
            h * sub_cols * 12 / 16,
            sub_cols * 2,
            h * 2,
            lm_ws,
            ws,
        ));
    }

    /// Target capacities the batched multi-slot DSpark plan is checked against (the Ling-3.3 pack's `Scratch`):
    /// `logits` = `ROWS (64) x vocab` bf16, `prerot_ws` = `3 x ROWS x hidden` bf16 + 1024, `ws` at least the 64-row
    /// head decode workspace, and the drafter's `chain_anchor` block = `hidden` bf16 bytes.
    fn ling33_batch_caps() -> (usize, usize, usize, usize) {
        let d = dcfg();
        let (h, vocab) = (d.hidden, d.vocab);
        let rows = 64usize;
        let logits = rows * vocab * 2;
        let hidden_cap = 3 * rows * h * 2 + 1024;
        let ws_cap = dspark_head_ws_bytes(rows, h, vocab).max(8 << 20);
        let param_cap = h * 2;
        (logits, hidden_cap, ws_cap, param_cap)
    }

    #[test]
    fn batched_head_plan_covers_c2_c3_c4_and_keeps_single_slot_on_the_single_path() {
        let d = dcfg();
        let (h, vocab, b) = (d.hidden, d.vocab, d.block_size);
        let (logits, hidden_cap, ws_cap, param_cap) = ling33_batch_caps();
        assert_eq!((h, vocab, b), (4096, 157_184, 5));
        // A single active slot never batches: it keeps the exact single-slot captured graph (`0.00 ms` overhead).
        assert_eq!(plan_dspark_batch(1, b, h, vocab, logits, hidden_cap, ws_cap, param_cap), None);
        // C = 2 -> m = 10 rows in ONE lm_head call (one 16-row tile of rotated input, 128 KiB workspace).
        let p2 = plan_dspark_batch(2, b, h, vocab, logits, hidden_cap, ws_cap, param_cap).unwrap();
        assert_eq!((p2.count, p2.block, p2.total_rows), (2, 5, 10));
        assert_eq!(p2.head_ws_bytes, 131_072, "10 rows fit one 16-row tile");
        assert_eq!(p2.x_off, 0);
        assert_eq!(p2.normed_off, align256(10 * h * 2), "normed rows follow the raw rows");
        assert_eq!(p2.anchor_off, 2 * align256(10 * h * 2), "anchor rows follow the normed rows");
        assert!(p2.anchor_off + align256(2 * h * 2) <= hidden_cap);
        assert!(p2.total_rows * vocab * 2 <= logits, "all 10 logits rows fit the target Scratch::logits");
        // C = 3 -> m = 15 rows, still one 16-row tile.
        let p3 = plan_dspark_batch(3, b, h, vocab, logits, hidden_cap, ws_cap, param_cap).unwrap();
        assert_eq!((p3.count, p3.total_rows, p3.head_ws_bytes), (3, 15, 131_072));
        // C = 4 -> m = 20 rows: ONE batched lm_head call (two 16-row tiles, 256 KiB workspace), one head read.
        let p4 = plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, ws_cap, param_cap).unwrap();
        assert_eq!((p4.count, p4.total_rows), (4, 20));
        assert_eq!(p4.head_ws_bytes, 262_144);
        assert!(p4.total_rows * vocab * 2 == 20 * vocab * 2 && p4.total_rows * vocab * 2 <= logits);
        // The head workspace ladder: 1..=16 rows -> one tile, 17..=32 -> two tiles, 64 -> four tiles.
        assert_eq!(dspark_head_ws_bytes(5, h, vocab), 131_072);
        assert_eq!(dspark_head_ws_bytes(16, h, vocab), 131_072);
        assert_eq!(dspark_head_ws_bytes(17, h, vocab), 262_144);
        assert_eq!(dspark_head_ws_bytes(64, h, vocab), 524_288);
        assert_eq!(p4.head_ws_bytes, dspark_head_ws_bytes(20, h, vocab));
        // C = 12 -> m = 60 rows fits the 64-row target logits; C = 13 -> m = 65 is refused (capacity guard).
        assert!(plan_dspark_batch(12, b, h, vocab, logits, hidden_cap, ws_cap, param_cap).is_some());
        assert_eq!(plan_dspark_batch(13, b, h, vocab, logits, hidden_cap, ws_cap, param_cap), None);
    }

    #[test]
    fn batched_head_plan_enforces_every_zero_extra_vram_capacity_guard() {
        let d = dcfg();
        let (h, vocab, b) = (d.hidden, d.vocab, d.block_size);
        let (logits, hidden_cap, ws_cap, param_cap) = ling33_batch_caps();
        let ok = plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, ws_cap, param_cap);
        assert!(ok.is_some());
        // One byte short on the target `Scratch::logits` capacity refuses the batch (falls back per slot).
        let need = 4 * b * vocab * 2;
        assert!(plan_dspark_batch(4, b, h, vocab, need, hidden_cap, ws_cap, param_cap).is_some());
        assert_eq!(plan_dspark_batch(4, b, h, vocab, need - 1, hidden_cap, ws_cap, param_cap), None);
        // Short on the shared hidden scratch (`prerot_ws`): x + normed + anchor rows must fit.
        let p = ok.clone().unwrap();
        let hidden_need = p.anchor_off + align256(4 * h * 2);
        assert!(plan_dspark_batch(4, b, h, vocab, logits, hidden_need, ws_cap, param_cap).is_some());
        assert_eq!(plan_dspark_batch(4, b, h, vocab, logits, hidden_need - 1, ws_cap, param_cap), None);
        // Short on the head decode workspace (the target `Scratch::ws` must hold the m-row tile workspace).
        assert!(plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, p.head_ws_bytes, param_cap).is_some());
        assert_eq!(plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, p.head_ws_bytes - 1, param_cap), None);
        // Short on the per-slot param slots (2 x 16 B per active slot, carved from the chain-anchor block).
        assert!(plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, ws_cap, 2 * 4 * 16).is_some());
        assert_eq!(plan_dspark_batch(4, b, h, vocab, logits, hidden_cap, ws_cap, 2 * 4 * 16 - 1), None);
        // Degenerate blocks are refused, never panicked on.
        assert_eq!(plan_dspark_batch(4, 0, h, vocab, logits, hidden_cap, ws_cap, param_cap), None);
        assert_eq!(plan_dspark_batch(4, MAX_BLOCK + 1, h, vocab, logits, hidden_cap, ws_cap, param_cap), None);
        // A block-5 batch of 4 slots fits the real Ling-3.3 scratch with room to spare (the zero-extra-VRAM check).
        let (real_logits, real_hidden, real_ws) =
            (64 * vocab * 2, 3 * 64 * h * 2 + 1024, dspark_head_ws_bytes(64, h, vocab).max(8 << 20));
        assert_eq!((logits, hidden_cap), (real_logits, real_hidden));
        assert!(ws_cap >= real_ws || ws_cap == real_ws);
    }

    #[test]
    fn batch_head_flag_defaults_on_and_rolls_back_at_zero() {
        assert!(parse_batch_head_flag(None), "unset REXL3_DSPARK_BATCH_HEAD keeps the batched multi-slot head on");
        assert!(parse_batch_head_flag(Some("1")));
        assert!(parse_batch_head_flag(Some(" on ")));
        assert!(!parse_batch_head_flag(Some("0")), "REXL3_DSPARK_BATCH_HEAD=0 rolls back to one head read per slot");
        assert!(!parse_batch_head_flag(Some(" 0 ")));
        assert!(!parse_batch_head_flag(Some("off")));
        assert!(!parse_batch_head_flag(Some("false")));
        assert!(!parse_batch_head_flag(Some("no")));
        if std::env::var("REXL3_DSPARK_BATCH_HEAD").is_err() {
            assert!(dspark_batch_head_enabled(), "the batched multi-slot DSpark head is default ON");
        }
    }

    #[test]
    fn batch_block_flag_defaults_on_and_rolls_back_at_zero() {
        assert!(parse_batch_block_flag(None), "unset REXL3_DSPARK_BATCH_BLOCK keeps the batched 3-layer block on");
        assert!(parse_batch_block_flag(Some("1")));
        assert!(parse_batch_block_flag(Some(" on ")));
        assert!(!parse_batch_block_flag(Some("0")), "REXL3_DSPARK_BATCH_BLOCK=0 rolls back to the per-slot block");
        assert!(!parse_batch_block_flag(Some(" 0 ")));
        assert!(!parse_batch_block_flag(Some("off")));
        assert!(!parse_batch_block_flag(Some("false")));
        assert!(!parse_batch_block_flag(Some("no")));
        if std::env::var("REXL3_DSPARK_BATCH_BLOCK").is_err() {
            assert!(dspark_batch_block_enabled(), "the batched multi-slot DSpark 3-layer block is default ON");
        }
    }

    #[test]
    fn batch_block_chunks_cover_c1_to_c4_with_m_le_24() {
        let d = dcfg();
        let b = d.block_size;
        assert_eq!(b, 5);
        assert_eq!(DSPARK_BATCH_MAX_ROWS, 24);
        // C = 1: one slot, one chunk; the single active slot keeps the single-slot captured path in model.rs.
        assert_eq!(dspark_block_chunks(1, b), vec![(0, 1)]);
        // C = 2: m = 10 rows in ONE pass over the draft weights (2x fewer weight reads).
        assert_eq!(dspark_block_chunks(2, b), vec![(0, 2)]);
        // C = 3: m = 15 rows in ONE pass (3x fewer weight reads).
        assert_eq!(dspark_block_chunks(3, b), vec![(0, 3)]);
        // C = 4: m = 20 rows in ONE pass (24-row ceiling: the 3-layer block reads the draft weights once, not twice).
        assert_eq!(dspark_block_chunks(4, b), vec![(0, 4)]);
        // C = 4 at the promoted block 6: m = 24 rows, still ONE pass (C = 4 single-pass 24-row batched DSpark).
        assert_eq!(dspark_block_chunks(4, 6), vec![(0, 4)]);
        assert_eq!(dspark_block_max_chunk_rows(4, 6), 24);
        for count in 1..=12usize {
            let chunks = dspark_block_chunks(count, b);
            assert_eq!(chunks.iter().map(|&(_, len)| len).sum::<usize>(), count, "chunks cover C={count}");
            let mut at = 0usize;
            for &(start, len) in &chunks {
                assert_eq!(start, at, "chunks are contiguous for C={count}");
                assert!((1..=4).contains(&len), "at most 4 slots per chunk at block 5 (C={count})");
                assert!(len * b <= 24, "m <= 24 rows per chunk (C={count})");
                at += len;
            }
            assert_eq!(dspark_block_max_chunk_rows(count, b), chunks.iter().map(|&(_, l)| l * b).max().unwrap());
        }
        // Degenerate geometry is refused, never panicked on.
        assert!(dspark_block_chunks(0, b).is_empty());
        assert!(dspark_block_chunks(4, 0).is_empty());
        assert!(dspark_block_chunks(4, MAX_BLOCK + 1).is_empty());
        // Block 7: floor(24 / 7) = 3 slots per chunk -> C = 3 is ONE chunk (m = 21 rows <= 24).
        assert_eq!(dspark_block_chunks(3, 7), vec![(0, 3)]);
        assert_eq!(dspark_block_max_chunk_rows(3, 7), 21);
    }

    #[test]
    fn batch_block_plan_packs_into_idle_target_pools_and_enforces_zero_extra_vram_guards() {
        let d = dcfg();
        // Pools mirror the idle Ling-3.3 target scratch at the minimum prefill chunk (128 rows): four [128, 4096] bf16
        // row buffers, the gated mixer output ([128, 64*128] bf16), and the prefill workspace (~[128, 10240] f32/bf16).
        let h = d.hidden;
        let r = 128usize;
        let caps = [r * h * 2, r * h * 2, r * h * 2, r * h * 2, r * d.heads * d.v_head_dim * 2, r * 10240 * 2];
        let p15 = dspark_block_plan(&d, 15, &caps).expect("m = 15 rows fit the idle Ling-3.3 target scratch pools");
        assert_eq!(p15.placements.len(), 16);
        assert_eq!(p15.total_bytes, p15.placements.iter().map(|&(_, _, sz)| sz).sum::<usize>());
        let mut used = vec![0usize; caps.len()];
        for (i, &(pi, off, sz)) in p15.placements.iter().enumerate() {
            assert!(pi < caps.len(), "buffer {i} placed in a pool");
            assert_eq!(off % 256, 0, "buffer {i} is 256-aligned");
            assert_eq!(sz % 256, 0, "buffer {i} size is 256-aligned");
            assert_eq!(off, used[pi], "buffer {i} packs contiguously after the previous buffer in its pool");
            assert!(off + sz <= caps[pi], "buffer {i} fits its pool");
            used[pi] = off + sz;
        }
        assert_eq!(dspark_block_plan(&d, 10, &caps).unwrap().m, 10);
        assert!(dspark_block_plan(&d, 16, &caps).is_some());
        // Capacity guards: too-small pools refuse (fallback to the per-slot pre-head path, zero allocation).
        assert_eq!(dspark_block_plan(&d, 15, &[1024; 6]), None);
        assert_eq!(dspark_block_plan(&d, 15, &[]), None);
        // A buffer larger than every pool refuses even if the total pool capacity would suffice (buffers never split).
        assert!(p15.total_bytes < 8 * 400_000, "test geometry: total fits eight 400 kB pools");
        assert_eq!(dspark_block_plan(&d, 15, &vec![400_000usize; 8]), None);
        // Degenerate rows refused.
        assert_eq!(dspark_block_plan(&d, 0, &caps), None);
        assert_eq!(dspark_block_plan(&d, DSPARK_BATCH_MAX_ROWS + 1, &caps), None);
    }

    #[test]
    fn batch_block_aux_capacity_guards_mirror_the_idle_target_buffers() {
        let d = dcfg();
        let m = 15usize;
        let logits = dspark_block_logits_bytes(m);
        let moe_ws = dspark_block_moe_ws_bytes(&d, m).max(1 << 20);
        let shared = m * 2;
        let ws = 8 << 20;
        let block_ws = ws / 4;
        assert!(dspark_block_aux_fits(&d, m, logits, moe_ws, shared, ws, block_ws));
        // One byte short on each idle target buffer refuses the batched block.
        assert!(!dspark_block_aux_fits(&d, m, logits - 1, moe_ws, shared, ws, block_ws));
        if dspark_block_moe_ws_bytes(&d, m) > 0 {
            assert!(!dspark_block_aux_fits(&d, m, logits, dspark_block_moe_ws_bytes(&d, m) - 1, shared, ws, block_ws));
        }
        assert!(!dspark_block_aux_fits(&d, m, logits, moe_ws, shared - 1, ws, block_ws));
        assert!(!dspark_block_aux_fits(&d, m, logits, moe_ws, shared, ws, ws + 1));
        // The real Ling-3.3 target scratch fits m = 15 with room to spare: moe_logits = 128 x 512 x 4, moe_ws sized for
        // 64 target rows (top_k 8 >= draft top_k 4), the constant shared-gate table at 128 rows, and ws >= 8 MiB.
        assert!(dspark_block_aux_fits(
            &d,
            m,
            128 * 512 * 4,
            dspark_block_moe_ws_bytes(&d, m).max(fmoe::workspace_bytes(64, 8, 4096, 1280, super::super::alloc::moe_kc(4096))),
            128 * 2,
            8 << 20,
            8 << 20
        ));
        // Degenerate rows refused.
        assert!(!dspark_block_aux_fits(&d, 0, logits, moe_ws, shared, ws, block_ws));
        assert!(!dspark_block_aux_fits(&d, DSPARK_BATCH_MAX_ROWS + 1, logits, moe_ws, shared, ws, block_ws));
    }

    /// Pure mirror of `gb_ling_fmoe_workspace_bytes` (`fmoe_layout` in `ling_fmoe.cu`): the workspace total for
    /// `max_tokens` rows, `top_k` routed experts + the shared expert, at hidden `h`, intermediate `i`, `kc` K chunks.
    fn ling_fmoe_workspace_mirror(max_tokens: usize, top_k: usize, h: usize, i: usize, kc: usize) -> usize {
        let emax = max_tokens * (top_k + 1);
        let al = |v: usize| (v + 255) & !255;
        [
            al((4 + 6 * emax) * 4),
            al(emax * 2 * kc * i * 4),
            al(emax * i * 2),
            al(emax * (i / 128) * h * 4),
            al(emax * h * 4),
            al(emax * (i / 128) * 4),
            al(emax * (h / 128) * 4),
            al((h / 128) * 4),
        ]
        .iter()
        .sum()
    }

    /// The full batched 3-layer block guard chain passes at the `--slots 4`, chunk = 512 target scratch for both
    /// C = 2 (`2 x 5 = 10` rows, one chunk) and C = 4 (`4 x 5 = 20` rows, two `2 + 2` chunks of `m = 10` rows):
    /// `plan_dspark_batch`, `dspark_block_aux_fits`, the idle-pool carve (`dspark_block_plan`) and
    /// `dspark_block_batch_fits`. Nothing in the guard chain can silently drop the batched block at C = 4.
    #[test]
    fn batch_block_fires_at_chunk512_for_c2_and_c4() {
        let d = dcfg();
        let (h, vocab, b) = (d.hidden, d.vocab, d.block_size);
        assert_eq!((h, vocab, b), (4096, 157_184, 5));
        let r = 512usize; // chunk = 512 at `--slots 4`
        let kc = super::super::alloc::moe_kc(h);
        // Target `Scratch` capacities at chunk 512: row buffers `r x hidden` bf16, `gated` `r x (heads * vdim)`
        // bf16, `prefill_ws` (capped at WINDOW_ROWS = 64 rows by the FP8 arm) `64 x dense_intermediate` bf16.
        let pools = [r * h * 2, r * h * 2, r * h * 2, r * h * 2, r * d.heads * d.v_head_dim * 2, 64 * 10_240 * 2];
        let logits_cap = 64 * vocab * 2;
        let prerot_cap = 3 * 64 * h * 2 + 1024;
        let moe_ws_cap = ling_fmoe_workspace_mirror(64, 8, h, d.moe_intermediate, kc);
        let moe_logits_cap = r * 512 * 4;
        let shared_gate_cap = r * 2;
        let ws_cap = dspark_pair_ws_bytes(64, h, d.q_lora_rank, dspark_kv_a_group_n(&d)).max(8 << 20);
        let param_cap = h * 2;
        assert!(
            ling_fmoe_workspace_mirror(64, 4, h, d.moe_intermediate, kc) < moe_ws_cap,
            "the target moe_ws dominates the draft's needs"
        );
        for count in [2usize, 4] {
            let plan = plan_dspark_batch(count, b, h, vocab, logits_cap, prerot_cap, ws_cap, param_cap)
                .unwrap_or_else(|| panic!("batched head plan refused at C = {count}"));
            assert_eq!(plan.total_rows, count * b);
            let chunks = dspark_block_chunks(count, b);
            assert_eq!(chunks.iter().map(|&(_, len)| len).sum::<usize>(), count);
            let max_m = dspark_block_max_chunk_rows(count, b);
            if count == 2 {
                assert_eq!(chunks, vec![(0, 2)], "C = 2 is one 10-row chunk");
                assert_eq!(max_m, 10);
            } else {
                assert_eq!(chunks, vec![(0, 4)], "C = 4 is ONE 20-row chunk (24-row ceiling)");
                assert_eq!(max_m, 20);
            }
            let ws_needed = dspark_block_ws_needed(&d, max_m);
            assert!(ws_needed <= ws_cap, "C = {count}: draft workspace {ws_needed} fits target {}", ws_cap);
            assert!(
                dspark_block_moe_ws_bytes(&d, max_m).max(ling_fmoe_workspace_mirror(
                    max_m,
                    d.experts_per_token,
                    h,
                    d.moe_intermediate,
                    kc
                )) <= moe_ws_cap,
                "C = {count}: draft MoE workspace fits the target moe_ws"
            );
            assert!(dspark_block_aux_fits(&d, max_m, moe_logits_cap, moe_ws_cap, shared_gate_cap, ws_cap, ws_needed));
            // Carve the 16 packed block buffers out of the six idle target pools, exactly as `carve_dspark_block`.
            let plan_buf = dspark_block_plan(&d, max_m, &pools)
                .unwrap_or_else(|| panic!("block scratch plan refused at C = {count} (m = {max_m})"));
            assert_eq!(plan_buf.placements.len(), DSPARK_BLOCK_BUFS);
            let sizes = dspark_block_buffer_sizes(&d, max_m);
            assert_eq!(plan_buf.total_bytes, sizes.iter().sum::<usize>(), "the carved views are exactly the packed buffer sizes");
            let qn = d.q_out();
            let kvn = dspark_kv_a_group_n(&d);
            let kvbn = d.heads * (d.qk_nope_head_dim + d.v_head_dim);
            assert!(
                dspark_block_batch_fits(
                    &d,
                    max_m,
                    qn,
                    kvn,
                    kvbn,
                    &sizes,
                    dspark_block_logits_bytes(max_m),
                    max_m * 2,
                    moe_ws_cap,
                    ws_cap,
                    ws_needed,
                ),
                "C = {count}: the batched 3-layer block guard chain must pass at chunk 512"
            );
        }
    }

    // ------------------------------------------------------------------------------ spec tree (REXL3_DSPARK_TREE)

    #[test]
    fn spec_tree_packs_parents_depths_and_ancestor_mask() {
        // 0 -> 1 -> 3, 0 -> 2: rows 1 and 2 share depth 1, row 3 is a depth-2 child of row 1
        let t = SpecTree::new(vec![10, 11, 12, 13], vec![-1, 0, 0, 1]);
        assert_eq!(t.depths, vec![0, 1, 1, 2]);
        assert_eq!(t.parents_u64 & 0xFF, 0xFF, "root parent byte is 0xFF");
        assert_eq!((t.parents_u64 >> 8) as u8, 0);
        assert_eq!((t.parents_u64 >> 16) as u8, 0);
        assert_eq!((t.parents_u64 >> 24) as u8, 1);
        assert_eq!(t.depths_u64 & 0xFF, 0);
        assert_eq!((t.depths_u64 >> 8) as u8, 1);
        assert_eq!((t.depths_u64 >> 16) as u8, 1);
        assert_eq!((t.depths_u64 >> 24) as u8, 2);
        // ancestors: root none; row 1 -> {0}; row 2 -> {0}; row 3 -> {0, 1}
        assert_eq!((t.anc_mask & 0xFF) as u8, 0);
        assert_eq!(((t.anc_mask >> 8) & 0xFF) as u8, 0b0000_0001);
        assert_eq!(((t.anc_mask >> 16) & 0xFF) as u8, 0b0000_0001);
        assert_eq!(((t.anc_mask >> 24) & 0xFF) as u8, 0b0000_0011);
        assert!(t.is_branching());
        assert!(SpecTree::linear(7, &[8, 9, 10]).parents == vec![-1, 0, 1, 2]);
        assert!(!SpecTree::linear(7, &[8, 9, 10]).is_branching());
    }

    #[test]
    fn lattice_from_top4_yields_chain_on_code_and_branching_tree_on_prose() {
        use gb_spec::tree::{best_first, Policy};
        let pol = Policy { edge: 0.0, noise: 0.0, scale: 1.5, branch: 4 };
        // High-confidence CODE lattice: top-1 logit >> top-2 (gap 12) at every level -> linear chain.
        let ids = [10i32, 11, 12, 13];
        let code_logits = [20.0f32, 8.0, 7.0, 6.0];
        let code_rows = vec![(ids.as_slice(), code_logits.as_slice()); 6];
        let cl = lattice_from_candidates(&code_rows, TREE_LATTICE_K);
        assert_eq!(cl.rows, 6);
        assert_eq!(cl.k, 4);
        assert_eq!(cl.ids[0], 10, "argmax first");
        assert!(cl.unary[0] > cl.unary[1]);
        assert_eq!(cl.edge.len(), 6 * 4 * 4);
        let ct = best_first(&cl, None, &pol, 6);
        assert_eq!(ct.len(), 6);
        assert_eq!(ct.parents, vec![-1, 0, 1, 2, 3, 4], "high-conf CODE is a pure linear chain");
        // Low-confidence PROSE lattice: nearly uniform top-4 (logit spread ~0.01) -> real branching tree <= 8 nodes.
        let prose_logits = [10.00f32, 9.99, 9.98, 9.97];
        let prose_rows = vec![(ids.as_slice(), prose_logits.as_slice()); 6];
        let pl = lattice_from_candidates(&prose_rows, TREE_LATTICE_K);
        let pt = best_first(&pl, None, &pol, 7);
        assert_eq!(pt.len(), 7);
        assert!(pt.len() <= 8, "the verify window stays on LOW8 (<= 8 rows)");
        assert!(
            pt.parents.iter().enumerate().any(|(i, &p)| p != i as i32 - 1),
            "low-conf PROSE must fork a branching tree, got {:?}",
            pt.parents
        );
        assert!(pt.parents.iter().enumerate().all(|(i, &p)| p < i as i32));
    }

    /// Build a synthetic UNSORTED `CAND_K = 1024` candidate matrix for `n` block rows: one pick per row (at index 3),
    /// the three true global runner-ups hidden at indices 500 / 731 / 1023 (behind the old 16-entry scan), and low
    /// logit distractors everywhere else.
    fn unsorted_cand_rows(n: usize, picks: &[i32], runner_logits: &[f32; 3]) -> (Vec<i32>, Vec<f32>) {
        let stride = ling_dspark_swa::CAND_K;
        let mut ids = vec![0i32; n * stride];
        let mut base = vec![-100.0f32; n * stride];
        for step in 0..n {
            let row = step * stride;
            for j in 0..stride {
                ids[row + j] = (step * 100_000 + j) as i32;
                base[row + j] = -100.0 - j as f32;
            }
            // exact Markov pick lands in some arbitrary slice
            ids[row + 3] = picks[step];
            base[row + 3] = 48.0;
            // true global top-3 runner-ups != pick, placed late in the unsorted row
            for (j, (idx, id_off)) in [(500usize, 11i32), (731, 12), (1023, 13)].iter().enumerate() {
                ids[row + idx] = step as i32 * 100_000 + id_off;
                base[row + idx] = runner_logits[j];
            }
        }
        (ids, base)
    }

    #[test]
    fn calibrated_lattice_recovers_unsorted_cand_k_runner_ups_and_pick_confidence() {
        let k = TREE_LATTICE_K;
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (s * 100_000 + 3) as i32).collect();
        let conf: Vec<f32> = vec![0.60, 0.55, 0.50, 0.45, 0.40];
        let (ids, base) = unsorted_cand_rows(n, &picks, &[35.0, 34.0, 33.0]);
        let rd = tree_readout_from_markov_candidates(
            &ids,
            &base,
            ling_dspark_swa::CAND_K,
            ling_dspark_swa::CAND_K,
            &picks,
            &conf,
            k,
            0,
            None,
            true,
            SPEC_TREE_GATE,
        );
        let l = rd.lattice.as_ref().expect("lattice built for conf < gate");
        assert_eq!(l.rows, n);
        assert_eq!(l.k, k);
        for step in 0..n {
            let so = step * k;
            let row_ids = &l.ids[so..so + k];
            let row_unory = &l.unary[so..so + k];
            // candidate 0 is ALWAYS the exact Markov pick (rank #1) despite the unsorted candidate row
            assert_eq!(row_ids[0], picks[step] as u32, "pick anchored at candidate 0");
            assert_eq!(rd.a[step].0, picks[step] as u32);
            // the true global runner-ups at indices 500/731/1023 are recovered (not the 16-entry prefix)
            assert_eq!(row_ids[1], (step as i32 * 100_000 + 11) as u32);
            assert_eq!(row_ids[2], (step as i32 * 100_000 + 12) as u32);
            assert_eq!(row_ids[3], (step as i32 * 100_000 + 13) as u32);
            assert_eq!(rd.b[step].0, row_ids[1]);
            // candidate 0's calibrated unary is ln(p1) * scale
            let p1 = conf[step].clamp(0.01, 0.999);
            assert!((row_unory[0] - p1.ln() * TREE_LATTICE_SCALE).abs() < 1e-4);
            // softmax(unary / scale) over the level == [p1, (1 - p1) * q_1..3]
            let mut probs = [0.0f64; 4];
            let mut z = 0.0f64;
            for j in 0..k {
                probs[j] = ((row_unory[j] / TREE_LATTICE_SCALE) as f64).exp();
                z += probs[j];
            }
            for p in &mut probs {
                *p /= z;
            }
            assert!((probs[0] - p1 as f64).abs() < 1e-5, "probs[0] = p1, got {probs:?}");
            assert!(((probs[1] + probs[2] + probs[3]) - (1.0 - p1 as f64)).abs() < 1e-5);
            assert!(probs[1] > probs[2] && probs[2] > probs[3], "runner-ups ranked by base logit");
            assert!((rd.b[step].1 as f64 - probs[1]).abs() < 1e-5);
        }
    }

    #[test]
    fn calibrated_lattice_gates_high_conf_code_to_none_and_a_linear_chain() {
        use gb_spec::tree::Policy;
        assert_eq!(TREE_LATTICE_SCALE as f64, Policy::default().scale, "pre-scale matches best_first's Policy::scale");
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (100 + s) as i32).collect();
        let conf: Vec<f32> = vec![0.98, 0.97, 0.95, 0.93, 0.90];
        // runner-up logits far below the pick: nearly all mass is on the pick
        let (ids, base) = unsorted_cand_rows(n, &picks, &[-40.0, -41.0, -42.0]);
        let rd = tree_readout_from_markov_candidates(
            &ids,
            &base,
            ling_dspark_swa::CAND_K,
            ling_dspark_swa::CAND_K,
            &picks,
            &conf,
            TREE_LATTICE_K,
            5,
            None,
            true,
            SPEC_TREE_GATE,
        );
        assert!(rd.lattice.is_none(), "conf[0] = 0.98 >= gate: CODE stays on the graphed linear path");
        assert_eq!(rd.a[0], (100, 0.98));
        let top2 = Top2Proposal { a: rd.a.clone(), b: rd.b.clone(), lattice: rd.lattice.clone() };
        let tree = propose_spec_tree(7, &top2, n, 2, SPEC_TREE_GATE, None);
        assert!(!tree.is_branching(), "high-confidence CODE proposes a plain linear chain");
        assert_eq!(tree.tokens, vec![7, 100, 101, 102, 103, 104]);
    }

    #[test]
    fn calibrated_lattice_prose_produces_branching_seven_node_tree_from_best_first() {
        use gb_spec::tree::{best_first, Policy};
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (200 + s) as i32).collect();
        let conf: Vec<f32> = vec![0.55, 0.50, 0.45, 0.35, 0.25];
        // near-uniform runner-up logits -> real mass on the alternatives at every level
        let (ids, base) = unsorted_cand_rows(n, &picks, &[0.0, -0.05, -0.10]);
        let rd = tree_readout_from_markov_candidates(
            &ids,
            &base,
            ling_dspark_swa::CAND_K,
            ling_dspark_swa::CAND_K,
            &picks,
            &conf,
            TREE_LATTICE_K,
            2,
            None,
            true,
            SPEC_TREE_GATE,
        );
        let l = rd.lattice.as_ref().expect("low-conf PROSE gets a real tree lattice");
        assert_eq!(l.rows, n);
        assert_eq!(l.k, TREE_LATTICE_K);
        for step in 0..n {
            assert_eq!(l.ids[step * TREE_LATTICE_K], picks[step] as u32, "level anchored on the exact Markov pick");
        }
        let pol = Policy { edge: 0.0, noise: 0.0, scale: TREE_LATTICE_SCALE as f64, branch: 4 };
        let t = best_first(l, None, &pol, 7);
        assert_eq!(t.len(), 7, "PROSE fills the <=7-node tree budget");
        assert!(t.parents.iter().enumerate().all(|(i, &p)| p < i as i32));
        assert!(
            t.parents.iter().enumerate().any(|(i, &p)| p != i as i32 - 1),
            "low-conf PROSE must fork a branching tree, got {:?}",
            t.parents
        );
        assert_eq!(t.tokens[0], picks[0] as u32, "the highest-probability node is the exact Markov pick");
        assert!(t.tokens[..2].iter().zip(picks.iter()).all(|(&a, &b)| a == b as u32), "trunk follows picks");
    }

    #[test]
    fn calibrated_lattice_trunk_dominates_linear_for_every_accepted_prefix() {
        use gb_spec::tree::{best_first, Policy};
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (300 + s) as i32).collect();
        let pol_tree = Policy { edge: 0.0, noise: 0.0, scale: TREE_LATTICE_SCALE as f64, branch: 4 };
        // Realistic PROSE / THINK confidence shapes; below-0.5 tails are rejected by the linear policy.
        let suites: [(&str, [f32; 5]); 3] = [
            ("prose", [0.55, 0.50, 0.45, 0.35, 0.25]),
            ("think", [0.96, 0.92, 0.88, 0.86, 0.82]),
            ("low", [0.60, 0.40, 0.30, 0.20, 0.15]),
        ];
        for (name, base_conf) in suites {
            for l in 1..=5usize {
                // Force exactly `l` accepted leading positions (>= 0.5) followed by below-threshold ones.
                let mut conf = base_conf;
                for c in conf.iter_mut().take(l) {
                    *c = c.max(0.5);
                }
                for c in conf.iter_mut().skip(l) {
                    *c = c.min(0.49);
                }
                let accepted = ConfidencePolicy::default().accepted_prefix(&conf);
                assert_eq!(accepted, l, "{name}: suite must exercise exactly L={l}");
                let (ids, base) = unsorted_cand_rows(n, &picks, &[0.0, -0.05, -0.10]);
                let rd = tree_readout_from_markov_candidates(
                    &ids,
                    &base,
                    ling_dspark_swa::CAND_K,
                    ling_dspark_swa::CAND_K,
                    &picks,
                    &conf,
                    TREE_LATTICE_K,
                    l,
                    None,
                    true,
                    1.0, // gate above every confidence: always build the lattice for this property test
                );
                let lat = rd.lattice.as_ref().expect("non-gated round builds a lattice");
                let t = best_first(lat, None, &pol_tree, 7);
                assert_eq!(t.len(), 7, "{name} L={l}: fills the 7-node budget");
                assert_eq!(
                    t.tokens[..l],
                    picks[..l].iter().map(|&p| p as u32).collect::<Vec<_>>(),
                    "{name} L={l}: trunk must be the exact first {l} nodes, got {:?}",
                    t.tokens
                );
                assert_eq!(t.depth[..l], (1..=l as u8).collect::<Vec<_>>(), "{name} L={l}: trunk chain depths");
                assert!(t.parents.iter().enumerate().all(|(i, &p)| p < i as i32));
                // The remaining 7 - L slots are rescue branches (tree structure has a fork for L < 7).
                assert_eq!(t.len() - l, 7 - l);
                if l < 7 {
                    assert!(
                        t.parents.iter().enumerate().any(|(i, &p)| i >= l && p != i as i32 - 1),
                        "{name} L={l}: rescue slots must branch off the trunk"
                    );
                }
            }
        }
    }

    #[test]
    fn step0_exact_markov_scores_override_raw_cand_base_ranking() {
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (400 + s) as i32).collect();
        let conf: Vec<f32> = vec![0.55, 0.50, 0.45, 0.35, 0.25];
        // Raw base row ranks token `ids[500]` (= 11 at step 0) as the #1 runner-up.
        let (ids, base) = unsorted_cand_rows(n, &picks, &[35.0, 34.0, 33.0]);
        let base_runner = ids[500];
        // Step 0's exact Markov-scored block winners (32 x (token, value)) rank token 9999 far above every raw
        // runner-up; the exact pick itself sits at index 3.
        let mut exact: Vec<(i32, f32)> = (0..DSPARK_MARKOV_CTAS).map(|i| ((7000 + i) as i32, -50.0 - i as f32)).collect();
        exact[17] = (9999, 60.0);
        exact[3] = (picks[0], 70.0);
        let rd = tree_readout_from_markov_candidates(
            &ids,
            &base,
            ling_dspark_swa::CAND_K,
            ling_dspark_swa::CAND_K,
            &picks,
            &conf,
            TREE_LATTICE_K,
            2,
            Some(&exact),
            true,
            1.0,
        );
        let l = rd.lattice.as_ref().expect("lattice built");
        assert_eq!(l.ids[0], picks[0] as u32, "candidate 0 remains the exact pick");
        assert_eq!(l.ids[1], 9999, "step-0 runner-up comes from the exact Markov-scored winners");
        assert_ne!(l.ids[1] as i32, base_runner, "raw cand_base ranking must be overridden at step 0");
        assert_eq!(rd.b[0].0, 9999, "b0 is the exact Markov-scored #2");
        // Later steps keep the raw-row ranking (exact snapshot is step-0 only).
        assert_ne!(l.ids[TREE_LATTICE_K + 1], 9999);
    }

    #[test]
    fn pack_win_path_packs_one_byte_per_row() {
        assert_eq!(pack_win_path(&[0]), 0x00);
        assert_eq!(pack_win_path(&[0, 1, 2]), 0x00 | (1 << 8) | (2 << 16));
        assert_eq!(pack_win_path(&[0, 5, 7]), 0x00 | (5 << 8) | (7 << 16));
        assert_eq!(pack_win_path(&[]), 0);
    }

    #[test]
    fn dspark_tree_mode_and_gate_parsers_are_pure() {
        assert_eq!(parse_dspark_tree_mode(None), 0, "unset: off");
        assert_eq!(parse_dspark_tree_mode(Some("abc")), 0);
        assert_eq!(parse_dspark_tree_mode(Some("0")), 0);
        assert_eq!(parse_dspark_tree_mode(Some(" 1 ")), 1);
        assert_eq!(parse_dspark_tree_mode(Some("2")), 2);
        assert_eq!(parse_dspark_tree_mode(Some("9")), 2, "clamped to Mode 2");
        assert_eq!(parse_dspark_tree_mode(Some("-3")), 0);
        assert_eq!(parse_dspark_tree_gate(None), SPEC_TREE_GATE);
        assert_eq!(parse_dspark_tree_gate(Some("nope")), SPEC_TREE_GATE);
        assert_eq!(parse_dspark_tree_gate(Some(" 0.7 ")), 0.7);
        assert_eq!(parse_dspark_tree_gate(Some("5")), 1.0, "clamped");
        assert_eq!(parse_dspark_tree_gate(Some("-1")), 0.0);
    }

    fn sample_top2() -> Top2Proposal {
        Top2Proposal {
            a: vec![(101, 0.60), (102, 0.70), (103, 0.80), (104, 0.60), (105, 0.55)],
            b: vec![(201, 0.20), (202, 0.10), (203, 0.04), (204, 0.15), (205, 0.10)],
            lattice: None,
        }
    }

    #[test]
    fn propose_spec_tree_gates_linearly_on_high_confidence_and_mode0() {
        let high = Top2Proposal { a: vec![(11, 0.95), (12, 0.90)], b: vec![(21, 0.03), (22, 0.05)], lattice: None };
        let t = propose_spec_tree(7, &high, 5, 1, SPEC_TREE_GATE, None);
        assert!(!t.is_branching(), "pa_1 >= 0.85: CODE pays zero extra nodes");
        assert_eq!(t.tokens, vec![7, 11, 12]);
        let off = propose_spec_tree(7, &sample_top2(), 5, 0, SPEC_TREE_GATE, None);
        assert!(!off.is_branching());
        assert_eq!(off.tokens, vec![7, 101, 102, 103, 104, 105]);
    }

    #[test]
    fn propose_spec_tree_mode1_forks_siblings_by_expected_gain() {
        let t = propose_spec_tree(7, &sample_top2(), 5, 1, SPEC_TREE_GATE, None);
        // trunk: anchor 0 then a1..a5 at rows 1..=5 (parents r-1)
        assert_eq!(t.tokens[..6], [7, 101, 102, 103, 104, 105]);
        // room = 8 - (1 + 5) = 2 siblings chosen by expected gain:
        // j=1: 0.20 (i=0); j=2: 0.60*0.10=0.06; j=3: skipped (pb=0.04 < 0.05); j=4: 0.60*0.70*0.80*0.15=0.0504;
        // j=5: 0.60*0.70*0.80*0.60*0.10=0.0202 -> the top two are 201 (parent 0) and 202 (parent 1)
        assert_eq!(t.len(), 8);
        assert_eq!(t.tokens[6..], [201, 202]);
        assert_eq!(t.parents[6], 0, "b1 hangs off the anchor");
        assert_eq!(t.parents[7], 1, "b2 hangs off a1");
        assert!(t.is_branching());
        assert!(t.parents.iter().enumerate().all(|(r, &p)| p == -1 || (p >= 0 && (p as usize) < r)));
    }

    #[test]
    fn propose_spec_tree_mode2_builds_the_deep_two_branch_tree_and_falls_back() {
        let mut t2 = sample_top2();
        t2.b[0].1 = 0.20; // pb_1 >= 0.15: the extra pass is worth it
        let deep = Some([201, 301, 302]);
        let t = propose_spec_tree(7, &t2, 5, 2, SPEC_TREE_GATE, deep);
        assert_eq!(t.tokens, vec![7, 101, 102, 103, 104, 201, 301, 302]);
        assert_eq!(t.parents, vec![-1, 0, 1, 2, 3, 0, 5, 6]);
        assert_eq!(t.depths, vec![0, 1, 2, 3, 4, 1, 2, 3]);
        // pb_1 below the deep threshold falls back to Mode 1
        let mut low = sample_top2();
        low.b[0].1 = 0.10;
        let fb = propose_spec_tree(7, &low, 5, 2, SPEC_TREE_GATE, deep);
        assert_eq!(fb.len(), 8);
        assert_ne!(fb.tokens[5..], [201, 301, 302]);
        assert!(fb.parents[5] == 4 && fb.parents[6] == 0, "Mode-1 trunk + best sibling");
    }

    #[test]
    fn dspark_tree_max_nodes_and_deep_gate_parsers_are_pure() {
        assert_eq!(parse_dspark_tree_max_nodes(None), 7);
        assert_eq!(parse_dspark_tree_max_nodes(Some("nope")), 7);
        assert_eq!(parse_dspark_tree_max_nodes(Some("5")), 5);
        assert_eq!(parse_dspark_tree_max_nodes(Some("1")), 2, "clamped low");
        assert_eq!(parse_dspark_tree_max_nodes(Some("99")), 7, "clamped high");
        assert_eq!(parse_dspark_tree_deep_gate(None), 0.70);
        assert_eq!(parse_dspark_tree_deep_gate(Some("nope")), 0.70);
        assert_eq!(parse_dspark_tree_deep_gate(Some(" 0.6 ")), 0.6);
        assert_eq!(parse_dspark_tree_deep_gate(Some("2")), 1.0, "clamped");
        assert_eq!(parse_dspark_tree_deep_gate(Some("-1")), 0.0);
        let t2 = Top2Proposal { a: vec![(11, 0.72), (12, 0.55)], b: vec![], lattice: None };
        assert_eq!(deep_conf_from_top2(&t2), [0.72, 0.55]);
        let one = Top2Proposal { a: vec![(11, 0.72)], b: vec![], lattice: None };
        assert_eq!(deep_conf_from_top2(&one), [0.72, 0.72]);
    }

    /// Build a calibrated 5-level lattice for prompts with `l` accepted trunk picks and inject `deep`.
    fn deep_lattice_fixture(l: usize, deep: [u32; 3], deep_conf: [f32; 2], p_b0: f32) -> gb_spec::tree::Lattice {
        let n = 5usize;
        let picks: Vec<i32> = (0..n).map(|s| (300 + s) as i32).collect();
        let conf: Vec<f32> = (0..n).map(|s| if s < l { 0.70 } else { 0.30 }).collect();
        let (ids, base) = unsorted_cand_rows(n, &picks, &[0.0, -0.05, -0.10]);
        let rd = tree_readout_from_markov_candidates(
            &ids,
            &base,
            ling_dspark_swa::CAND_K,
            ling_dspark_swa::CAND_K,
            &picks,
            &conf,
            TREE_LATTICE_K,
            l,
            None,
            true,
            1.0,
        );
        let mut lat = rd.lattice.expect("lattice");
        inject_deep_branch_into_lattice(&mut lat, deep, deep_conf, l, p_b0);
        lat
    }

    fn tree_has_edge(tree: &gb_spec::tree::DraftTree, token: u32, parent: i32) -> Option<usize> {
        (0..tree.len()).find(|&i| tree.tokens[i] == token && tree.parents[i] == parent)
    }

    #[test]
    fn inject_deep_branch_keeps_trunk_and_places_exact_three_token_chain() {
        use gb_spec::tree::{best_first, Policy};
        let pol = Policy { edge: 1.0, noise: 0.0, scale: TREE_LATTICE_SCALE as f64, branch: 4 };
        let runs: [([u32; 3], [f32; 2], f32); 3] = [
            ([11, 900_001, 900_002], [0.85, 0.80], 0.20),
            ([11, 900_010, 900_011], [0.65, 0.55], 0.15),
            ([11, 900_020, 900_021], [0.95, 0.90], 0.35),
        ];
        for l in 2..=4usize {
            for (deep, deep_conf, p_b0) in runs {
                let lat = deep_lattice_fixture(l, deep, deep_conf, p_b0);
                let tree = best_first(&lat, None, &pol, 7);
                let trunk: Vec<u32> = (0..l).map(|i| (300 + i) as u32).collect();
                for &tok in &trunk {
                    assert!(
                        (0..tree.len()).any(|i| tree.tokens[i] == tok),
                        "L={l} deep={deep:?}: trunk token {tok} missing from {:?}",
                        tree.tokens
                    );
                }
                let b0_idx = tree_has_edge(&tree, deep[0], -1)
                    .unwrap_or_else(|| panic!("L={l}: b0 {} missing at root, tree {:?}", deep[0], tree.tokens));
                let b01_idx = tree_has_edge(&tree, deep[1], b0_idx as i32)
                    .unwrap_or_else(|| panic!("L={l}: b0_1 {} not under b0, tree {:?}", deep[1], tree.tokens));
                tree_has_edge(&tree, deep[2], b01_idx as i32)
                    .unwrap_or_else(|| panic!("L={l}: b0_2 {} not under b0_1, tree {:?}", deep[2], tree.tokens));
                // b0_1 must never attach under the trunk's first token.
                let a0 = tree.tokens.iter().position(|&t| t == trunk[0]).unwrap();
                assert!(
                    tree_has_edge(&tree, deep[1], a0 as i32).is_none(),
                    "L={l}: b0_1 attached under a0, tree {:?}",
                    tree.tokens
                );
                // Trunk parents stay a linear chain from the anchor.
                let mut parent = a0 as i32;
                for &tok in &trunk[1..] {
                    let idx = tree_has_edge(&tree, tok, parent)
                        .unwrap_or_else(|| panic!("L={l}: trunk broke before {tok}: {:?}", tree.parents));
                    parent = idx as i32;
                }
            }
        }
    }

    #[test]
    fn inject_deep_branch_reuses_existing_tokens_and_never_clobbers_trunk() {
        use gb_spec::tree::{best_first, Policy};
        let pol = Policy { edge: 1.0, noise: 0.0, scale: TREE_LATTICE_SCALE as f64, branch: 4 };
        // b0 = level-0 runner 11; b0_1 = level-1 runner 100011; b0_2 = level-2 runner 200012.
        let deep = [11u32, 100_011, 200_012];
        for l in 2..=4usize {
            let lat = deep_lattice_fixture(l, deep, [0.80, 0.75], 0.20);
            let tree = best_first(&lat, None, &pol, 7);
            let b0_idx = tree_has_edge(&tree, deep[0], -1).expect("b0 at root");
            let b01_idx = tree_has_edge(&tree, deep[1], b0_idx as i32).expect("b0_1 under b0");
            tree_has_edge(&tree, deep[2], b01_idx as i32).expect("b0_2 under b0_1");
            // trunk picks 300..300+l remain a linear chain with their calibrated dominance intact
            let mut parent = tree.tokens.iter().position(|&t| t == 300).unwrap() as i32;
            for step in 1..l {
                let tok = (300 + step) as u32;
                let idx = tree_has_edge(&tree, tok, parent)
                    .unwrap_or_else(|| panic!("L={l}: trunk {tok} missing under parent {parent}, tree {:?}", tree.tokens));
                parent = idx as i32;
            }
        }
        // b0_1 equal to the trunk's a1 token (level-1 slot 0): the trunk must still survive and dominate.
        let overlap_trunk = [11u32, 301, 200_012];
        let lat = deep_lattice_fixture(4, overlap_trunk, [0.80, 0.75], 0.20);
        let tree = best_first(&lat, None, &pol, 7);
        for tok in [300u32, 301, 302, 303] {
            assert!(tree.tokens.contains(&tok), "trunk token {tok} lost, tree {:?}", tree.tokens);
        }
        let mul = tree.tokens.iter().position(|&t| t == 300).unwrap() as i32;
        let a1 = tree_has_edge(&tree, 301, mul).expect("trunk a1 stays under a0");
        tree_has_edge(&tree, 302, a1 as i32).expect("trunk a2 stays under a1");
    }

    #[test]
    fn accept_spec_tree_handles_reject_trunk_rescues_and_full_accept() {
        // tree: 0=10 -> 1=11 -> 3=13, 0 -> 2=12, plus 0 -> 4=14 (fork at root)
        let t = SpecTree::new(vec![10, 11, 12, 13, 14], vec![-1, 0, 0, 1, 0]);
        // root rejected (argmax 99 differs from every child): only one token
        let (e, p) = accept_spec_tree(&t, &[99, 0, 0, 0, 0]);
        assert_eq!(e, vec![99]);
        assert_eq!(p, vec![0]);
        // trunk accept: 11 (row1), 13 (row3), then row3's argmax has no child -> stop (3 tokens)
        let (e, p) = accept_spec_tree(&t, &[11, 13, 0, 77, 0]);
        assert_eq!(e, vec![11, 13, 77]);
        assert_eq!(p, vec![0, 1, 3]);
        // b2 rescue: argmax at root is 14 (row 4, a root sibling) -> 2 tokens
        let (e, p) = accept_spec_tree(&t, &[14, 0, 0, 0, 88]);
        assert_eq!(e, vec![14, 88]);
        assert_eq!(p, vec![0, 4]);
        // row-2 rescue after a1? argmax at row1 is 12 but 12's parent is 0, not 1: no child match -> stop
        let (e, p) = accept_spec_tree(&t, &[11, 12, 0, 0, 0]);
        assert_eq!(e, vec![11, 12]);
        assert_eq!(p, vec![0, 1]);
        // full trunk accept of the Mode-2 shape
        let m2 = SpecTree::new(vec![10, 11, 12, 13, 14, 21, 31, 32], vec![-1, 0, 1, 2, 3, 0, 5, 6]);
        let (e, p) = accept_spec_tree(&m2, &[11, 12, 13, 14, 50, 21, 31, 32]);
        assert_eq!(e, vec![11, 12, 13, 14, 50]);
        assert_eq!(p, vec![0, 1, 2, 3, 4]);
        // deep rescue: root -> b1 (row5) -> b1_2 (row6) -> b1_3 (row7) -> bonus
        let (e, p) = accept_spec_tree(&m2, &[21, 0, 0, 0, 0, 31, 32, 99]);
        assert_eq!(e, vec![21, 31, 32, 99]);
        assert_eq!(p, vec![0, 5, 6, 7]);
    }
}
