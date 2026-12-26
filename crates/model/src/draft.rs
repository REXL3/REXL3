//! The DFlash2 draft model (spec section 8): weights, the per-slot context cache, and one draft round.
//!
//! A round, for one sequence at position `P` (the pending anchor token is at `P`; the draft context covers `0..P`):
//!
//! 1. Absorb the target's tap rows for the tokens committed since the last round: `ctx = hidden_norm(fc(taps))`, then
//!    per draft layer the context K/V (`k = rope(norm(k_proj(ctx)))`, `v = v_proj(ctx)`) go into the slot's ring.
//! 2. Run the 5-layer block on `[anchor, MASK x 7]` at positions `P..P+7` (dynamic convs, causal in-block attention
//!    over the ring plus the block's own K/V), then the target's own head on rows 1..7, top-16 per row, and the
//!    selector's chain walk, which picks the 7 draft tokens.
//!
//! The shapes are a [`DraftGeom`]: the Qwen3.8 draft's ([`DraftGeom::QWEN38`], what [`Draft::declare`] loads and what the module constants
//! say) or the GLM-5.3-Flash draft's ([`DraftGeom::GLM53_FLASH`], [`Draft::declare_geom`]). Each projection is read as the pack stores it:
//! an EXL3 group (`<name>.trellis`, ...) or the dense bf16 tensor (`<name>.weight`) of a draft used as published; the 16-bit
//! conv and selector tensors are taken as fp16, narrowed from bf16 at load when the pack stores bf16.

use crate::error::ModelError;
use crate::loadctx::{push_linear, LoadCtx};
use crate::pack::Pack;
use core::ffi::c_void;
use gb_cuda::dflash2::{self, DraftCache, DraftCtxLayout, GateDtype, WalkSampling};
use gb_cuda::exl3_linear::{
    linear_workspace_bytes, prefill_fp8_ok, prefill_fp8_scratch_bytes, prefill_scratch_bytes, Dtype, Exl3Weights,
    MAX_DECODE_ROWS, MAX_FP8_K,
};
use gb_cuda::exl3_split;
use gb_cuda::fp8_linear::{Fp8Weights, TILE as FP8_TILE};
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::mla_gated;
use gb_cuda::rt::{Block, HostStage};
use gb_cuda::{glue, DevBuf, Stream};
use std::collections::HashMap;
use std::sync::OnceLock;

pub const BLOCK: usize = 8;
/// Most sequences one batched draft round carries (its rows go through the decode kernels, which take at most 128).
pub const MAX_DRAFT_SEQS: usize = 16;
pub const DRAFTS: usize = BLOCK - 1;
/// The least and most rows a draft block may run (`REXL3_DRAFT_BLOCK`; the pack was trained with 8, which stays the
/// default and what `BLOCK`/`DRAFTS` say). A 16-row block halves the batched round to 8 sequences
/// (`MAX_DRAFT_SEQS` blocks of rows still fit the decode kernels' 128), so it is opt-in; a 4-row block is the
/// low-acceptance (prose) block, where paying for 8 rows to verify 3 of them is a loss.
pub const MIN_DRAFT_BLOCK: usize = 4;
pub const MAX_DRAFT_BLOCK: usize = 16;

/// The block sizes the draft attention kernels are built for (`attn_rows_ok` in `dflash2.cu`). Anything else is refused
/// before a launch: the launcher rejects it with `cudaErrorInvalidValue`, which is opaque at the engine boundary.
pub const DRAFT_BLOCKS: [usize; 3] = [4, 8, 16];

/// `REXL3_DRAFT_BLOCK`: the draft block's rows, 4, 8 or 16 (the trained value when unset). Only the depth study sets it;
/// the engine's chains stay at `DRAFTS` deep whatever it says (`arbiter::MAX_DEPTH` does not move).
pub fn draft_block_from_env() -> Result<usize, ModelError> {
    const EXPECTED: &str = "expected 4, 8 or 16";
    match std::env::var("REXL3_DRAFT_BLOCK").ok().as_deref() {
        None | Some("") => Ok(BLOCK),
        Some(v) => {
            let b = v.trim().parse::<usize>().map_err(|_| ModelError::Config(format!("REXL3_DRAFT_BLOCK={v:?}: {EXPECTED}")))?;
            if DRAFT_BLOCKS.contains(&b) {
                Ok(b)
            } else {
                Err(ModelError::Config(format!("REXL3_DRAFT_BLOCK={v:?}: {EXPECTED}")))
            }
        }
    }
}

/// A decode launch plan `(sk, wk)` of one draft projection: `sk` K splits x `wk` warps a block, so a `k x n` layer runs
/// `(n / 128) * sk` CTAs and a decode batch fills `sm_count` SMs instead of leaving them idle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftPlan {
    pub sk: usize,
    pub wk: usize,
}

/// The split-K decode plan a draft `k x n` projection uses on a device of `sm_count` SMs: `None` when the layer keeps the
/// default plan (`plan_for(k, n)`: one CTA per 128-column N tile).
///
/// A decode's only parallelism is its N tiles and its K splits (the 8 rows of a block give one warp's worth of work), so a
/// part with fewer SMs than tiles wants a deeper K split to keep the lanes busy. The plan is the one the Ergo-DSpark
/// drafter calibrated (`REXL3-dev` #739, `Plan::for_device`), in general form: `wk` 8 first (a wider block, fewer splits),
/// then 4, and the deepest `sk` that still divides the k-tile count. Only `sk > 1` is a plan worth taking; the shapes
/// must be tile aligned (`k % 128 == 0`, `n % 128 == 0`), and every plan it accepts is row-count invariant, so a plan only
/// moves bits between numerically equivalent reduction orders — the target verifies every draft either way.
///
/// `sm_count == 0` (no device: the no-CUDA stub) keeps the default plan.
pub fn draft_plan(k: usize, n: usize, sm_count: usize) -> Option<DraftPlan> {
    if sm_count == 0 || n == 0 || n % 128 != 0 || k % 128 != 0 {
        return None;
    }
    let base = n / 128; // CTAs the default plan issues
    let kt = k / 16;
    for &wk in &[8usize, 4] {
        if kt % wk != 0 {
            continue;
        }
        let unit = kt / wk; // the most K splits this wk can take
        if unit < 2 {
            continue;
        }
        let want = (sm_count / base).max(1);
        let mut sk = want.clamp(1, unit.min(64));
        while sk > 1 && unit % sk != 0 {
            sk -= 1;
        }
        // past the tiles the SM count asks for, nothing is gained by this wk: keep the default plan here, but let the
        // loop try a narrower wk (4) before giving up
        if sk > 1 {
            return Some(DraftPlan { sk, wk });
        }
    }
    None
}

/// Proven `sm_121` (GB10) decode plan `(sk, wk)` of an LFM3-1.7B DFlash2 draft projection shape, or `None` to keep the
/// default plan. The plan is a function of the shape alone, so every layer of a role takes one reduction order at every
/// row count.
fn lfm3_draft_sm121_plan(k: usize, n: usize) -> Option<(usize, usize)> {
    match (k, n) {
        (10240, 2048) => Some((5, 4)), // fc
        (2048, 6144) => Some((1, 8)),  // gate/up (w1/w3)
        (6144, 2048) => Some((2, 8)),  // down (w2)
        (2048, 2048) => Some((8, 4)),  // q, o
        (2048, 512) => Some((16, 4)),  // k, v
        _ => None,
    }
}

/// Whether the draft of `geom` runs the proven `sm_121` LFM3 plans: only the LFM3 geometry on an `sm_121` device.
fn uses_lfm3_sm121_plans(geom: DraftGeom) -> bool {
    geom.name == DraftGeom::LFM3_1_7B.name && gb_cuda::exl3_linear::is_sm_121()
}

/// Whether an LFM3 draft's (gate, up) EXL3 pair can run as one `exl3_split::forward_batch_plan` launch: the same K and
/// N, one whole width (even `k2`), bits and codebook, and the proven sm_121 gate/up plan `(1, 8)` (no split partials,
/// so the grouped decode writes both outputs itself and needs no finish launch).
fn gate_up_group_ok(g: &Exl3Weights, u: &Exl3Weights) -> bool {
    g.k == u.k
        && g.n == u.n
        && g.k2 % 2 == 0
        && g.k2 == u.k2
        && g.bits == u.bits
        && g.codebook == u.codebook
        && lfm3_draft_sm121_plan(g.k, g.n) == Some((1, 8))
}

/// The plans of a draft's projections, resolved once from the loaded shapes for the device's SM count (every layer of a
/// geometry shares one shape per role, so one plan a role serves them all).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DraftPlans {
    pub fc: Option<DraftPlan>,
    pub q: Option<DraftPlan>,
    pub kv: Option<DraftPlan>,
    pub o: Option<DraftPlan>,
    pub gate_up: Option<DraftPlan>,
    pub down: Option<DraftPlan>,
}

impl DraftPlans {
    /// The plans of the draft's `shapes`, in [`declare_geom`](Draft::declare_geom)'s order: `q, kv, o, gate_up, down, fc`.
    fn for_shapes(shapes: &[(usize, usize)], sm_count: usize) -> Self {
        let at = |i: usize| shapes.get(i).and_then(|&(k, n)| draft_plan(k, n, sm_count));
        Self { q: at(0), kv: at(1), o: at(2), gate_up: at(3), down: at(4), fc: at(5) }
    }

    /// The workspace bytes the plans need for `m` rows (0 when no plan is taken), under the same shape order.
    fn workspace_bytes(&self, m: usize, shapes: &[(usize, usize)]) -> usize {
        let all = [(self.q, 0usize), (self.kv, 1), (self.o, 2), (self.gate_up, 3), (self.down, 4), (self.fc, 5)];
        all.iter()
            .filter_map(|&(p, i)| {
                p.zip(shapes.get(i)).map(|(p, &(k, n))| gb_cuda::exl3_linear::linear_workspace_bytes_planned(m, k, n, p.sk))
            })
            .max()
            .unwrap_or(0)
    }
}
/// One sequence's drafts with the draft's own confidence in each: `score` is the winning selector score (on the target head's
/// logit scale), `margin` the winner's lead over the runner-up in what the pick maximised (the noised score in temperature units,
/// or the raw gap when greedy; at most 30). Each is as long as the number of drafts the sequence asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picked {
    pub tokens: Vec<u32>,
    pub score: Vec<f32>,
    pub margin: Vec<f32>,
    /// The selector's candidate lattice behind these picks, when the draft was asked to capture it (`Draft::capture_lattice`).
    pub lattice: Option<Lattice>,
}

/// One sequence's selector lattice for a draft round (see `gb_spec::tree::Lattice`): per draft row the head's top-16 candidates with their
/// unary scores and the dot terms between a node's token and each candidate of the next row. The walk's score of candidate `c` of row `i`
/// after pick `parent` is `unary[i][c] + edge[i][parent][c]`, bit for bit (`gb_dflash_selector_edges`). The tree policy and the S0 study
/// read it.
pub use gb_spec::tree::Lattice;

/// Target layers a draft taps (`dflash_config.target_layer_ids` has five entries for every draft this module loads).
pub const TAPS: usize = 5;

/// What differs between the DFlash2 drafts this module loads. The rest is shared and fixed: 5 layers, heads of 128, a block of 8, conv
/// group 16 with 2 taps, the selector's top-16 over rank 256, the 2,048-position window, [`TAPS`] tap layers. The attention is 32 query
/// over 8 key/value heads (groups of 4) or 16 over 2 (groups of 8): the two builds of the draft attention kernel.
/// A family that drafts with DFlash2 adds its geometry to [`DraftGeom::KNOWN`]: the structural check of a `--draft` pack
/// ([`structural_check`]) and the loader both read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftGeom {
    /// The geometry's name, as the boot facts report it (`draft_validated`).
    pub name: &'static str,
    /// The target's vocabulary (the draft's `vocab_size`; its codebooks' rows and the target head's columns).
    pub vocab: usize,
    /// The target layers the draft taps (`dflash_config.target_layer_ids`).
    pub tap_layers: [usize; TAPS],
    /// What the draft's `config.json` says of `is_causal` (the Qwen3.8 draft says `false` and the engine runs its block causal, as the
    /// implementation behind its published numbers does: [`DraftGeom::block_causal`]).
    pub config_causal: bool,
    pub hidden: usize,
    pub intermediate: usize,
    /// Query heads and key/value heads of [`HEAD_DIM`] (`num_attention_heads`, `num_key_value_heads`).
    pub q_heads: usize,
    pub kv_heads: usize,
    pub mask_token: i32,
    pub eps: f32,
    pub rope_theta: f64,
    /// Rows of the block see block rows `0..=t` (`true`) or every block row (`false`, a draft trained with `is_causal: false`).
    pub block_causal: bool,
    /// How many of `tap_layers` the draft reads ([`TAPS`] for every draft but Inkling-2-Mini's, which reads 4; entries past it are 0 and
    /// unused). The fc reads `n_taps * hidden` per row.
    pub n_taps: usize,
    /// Columns of the target head the draft's block rows are projected over (0: `vocab`, the head is exactly the vocabulary wide). A
    /// head stored wider than its vocabulary (Inkling-2-Mini: 201,088 columns for 201,024 rows) says its width here.
    pub head_cols: usize,
    /// The candidates' top-k reads only the first `head_valid` columns of each head row (0: every column): the target's sampler
    /// vocabulary when it is smaller than the head (Inkling-2-Mini: 200,058 sampled ids, the reference's `valid_vocab_size`).
    pub head_valid: usize,
    /// The selector's score softcap after the correction (`selector_softcap_mode: after_correction`): each candidate's score is
    /// `cap * tanh((unary + edge) / cap)` before the pick. 0: no cap (every draft but Inkling-2-Mini's).
    pub select_softcap: f32,
    /// Rows of the draft block the checkpoint was trained with: 8 for every older DFlash2 geometry, 16 for
    /// `LiquidAI/LFM3-*-DFlash2` (1 verified anchor + 15 drafted tokens). The attention kernel builds group-4 blocks of
    /// 4, 8 and 16 rows.
    pub block_size: usize,
    /// RoPE pairing: `true` rotate-half `(d, d + 64)` (the published DFlash2 drafts), `false` GPT-J interleaved
    /// `(2i, 2i + 1)` (`LiquidAI/LFM3-*-DFlash2`, `rope_is_neox_style: false`).
    pub rope_neox: bool,
    /// Context window the draft attends over (`sliding_window` in the config): `Some(2048)` for the five older
    /// geometries, `None` for `LFM3-*-DFlash2` (no sliding window: the full trained context).
    pub sliding_window: Option<usize>,
    /// The `architectures[0]` string the config must declare (`DFlash2DraftModel`, or `DFlash2DraftLfm3`).
    pub arch: &'static str,
}

impl DraftGeom {
    /// The Qwen3.8-27B draft as this engine has always run it (a causal block: `docs/QWEN38_SPEC.md` 8.5).
    pub const QWEN38: Self = Self {
        name: "qwen38",
        vocab: 248320,
        tap_layers: [5, 19, 33, 47, 61],
        config_causal: false,
        hidden: 5120,
        intermediate: 17408,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        mask_token: 248070,
        eps: 1e-6,
        rope_theta: 1e7,
        block_causal: true,
        n_taps: TAPS,
        head_cols: 0,
        head_valid: 0,
        select_softcap: 0.0,
        block_size: 8,
        rope_neox: true,
        sliding_window: Some(2048),
        arch: "DFlash2DraftModel",
    };
    /// `incoai/GLM-5.3-Flash-DFlash2`: its `config.json` (`hidden_size` 4096, `intermediate_size` 12288, `mask_token_id` 154856,
    /// `rms_norm_eps` 1e-5, `rope_theta` 1e4, `is_causal: false`, so the block is bidirectional, as in the reference).
    pub const GLM53_FLASH: Self = Self {
        name: "glm53-flash",
        vocab: 154880,
        tap_layers: [5, 14, 24, 33, 42],
        config_causal: false,
        hidden: 4096,
        intermediate: 12288,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        mask_token: 154856,
        eps: 1e-5,
        rope_theta: 1e4,
        block_causal: false,
        n_taps: TAPS,
        head_cols: 0,
        head_valid: 0,
        select_softcap: 0.0,
        block_size: 8,
        rope_neox: true,
        sliding_window: Some(2048),
        arch: "DFlash2DraftModel",
    };
    /// `incoai/Qwen3.8-Flash-Next-DFlash2`: its `config.json` (`hidden_size` 2560, `intermediate_size` 7680, `mask_token_id` 248077,
    /// `rms_norm_eps` 1e-6, `rope_theta` 1e4, `is_causal: false`: a bidirectional block, as GLM's), tapping the completed zero-based
    /// layers 5, 15, 25, 35 and 45 of the 48-layer target.
    pub const FLASH_NEXT: Self = Self {
        name: "qwen38-flash-next",
        vocab: 248320,
        tap_layers: [5, 15, 25, 35, 45],
        config_causal: false,
        hidden: 2560,
        intermediate: 7680,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        mask_token: 248077,
        eps: 1e-6,
        rope_theta: 1e4,
        block_causal: false,
        n_taps: TAPS,
        head_cols: 0,
        head_valid: 0,
        select_softcap: 0.0,
        block_size: 8,
        rope_neox: true,
        sliding_window: Some(2048),
        arch: "DFlash2DraftModel",
    };

    /// `incoai/Inkling-2-Mini-DFlash2` (rev 4f9088ea): its `config.json` (`hidden_size` 2304, `intermediate_size` 6912, `mask_token_id`
    /// 200056, `rms_norm_eps` 1e-6, `rope_theta` 1e4, `is_causal: false`, five sliding layers of window 2048), reading 4 taps of the
    /// Inkling-2-Mini target: the inputs of layer visits 5, 23 and 41 and the post-final-norm state (visit 48 of 48), the DSpark head's
    /// taps. Its head is the target's 201,088-column unembed over the 200,058 sampled ids, its selector softcaps at 30 after the correction
    /// (`selector_softcap_mode: after_correction`, `final_logit_softcapping` 30). Its taps count the target's layer visits
    /// (48, a looped target: [`DraftExpect::from_target_config`]), the last being the final-norm sentinel.
    pub const INKLING2_MINI: Self = Self {
        name: "inkling2-mini",
        vocab: 201024,
        tap_layers: [5, 23, 41, 48, 0],
        config_causal: false,
        hidden: 2304,
        intermediate: 6912,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        mask_token: 200056,
        eps: 1e-6,
        rope_theta: 1e4,
        block_causal: false,
        n_taps: 4,
        head_cols: 201088,
        head_valid: 200058,
        select_softcap: 30.0,
        block_size: 8,
        rope_neox: true,
        sliding_window: Some(2048),
        arch: "DFlash2DraftModel",
    };

    /// `RadixArk/Qwen4-35B-A3B-Dflash2`: its `config.json` (`hidden_size` 2048, `intermediate_size` 6144, 16 query over 2 key/value
    /// heads, `mask_token_id` 248077, `rms_norm_eps` 1e-6, `rope_theta` 1e7, `is_causal: true`: a causal block), tapping the
    /// completed zero-based layers 19, 23, 27, 31 and 35 of the 40-layer target.
    pub const QWEN4_MOE: Self = Self {
        name: "qwen4-moe",
        vocab: 248320,
        tap_layers: [19, 23, 27, 31, 35],
        config_causal: true,
        hidden: 2048,
        intermediate: 6144,
        q_heads: 16,
        kv_heads: 2,
        mask_token: 248077,
        eps: 1e-6,
        rope_theta: 1e7,
        block_causal: true,
        n_taps: TAPS,
        head_cols: 0,
        head_valid: 0,
        select_softcap: 0.0,
        block_size: 8,
        rope_neox: true,
        sliding_window: Some(2048),
        arch: "DFlash2DraftModel",
    };

    /// `LiquidAI/LFM3-1.7B-DFlash2` / `LiquidAI/LFM3-VL-2B-DFlash2` (identical configs but `target_model`): `architectures`
    /// `["DFlash2DraftLfm3"]`, `model_type` `lfm3_dflash2_draft`, `hidden_size` 2048, `intermediate_size` 6144, 16 query over
    /// 4 key/value heads, `block_size` 16 (15 drafted tokens per verified anchor), `target_layer_ids` [2, 6, 10, 18, 22],
    /// `vocab_size` 128000, `norm_eps` 1e-5, `rope_theta` 1e6, `rope_is_neox_style: false` (GPT-J interleaved), no
    /// `sliding_window` (trained context 32768), `is_causal` omitted (`is_causal = false`: bidirectional in-block
    /// diffusion attention, matching LiquidAI's published reference and onnxruntime-genai DFlash2 builder),
    /// `mask_token_id` 124893 (`<|pad|>`, a runtime contract constant the config omits).
    pub const LFM3_1_7B: Self = Self {
        name: "lfm3-1.7b",
        vocab: 128000,
        tap_layers: [2, 6, 10, 18, 22],
        config_causal: false,
        hidden: 2048,
        intermediate: 6144,
        q_heads: 16,
        kv_heads: 4,
        mask_token: 124893,
        eps: 1e-5,
        rope_theta: 1e6,
        block_causal: false,
        n_taps: TAPS,
        head_cols: 0,
        head_valid: 0,
        select_softcap: 0.0,
        block_size: 16,
        rope_neox: false,
        sliding_window: None,
        arch: "DFlash2DraftLfm3",
    };

    /// The tap layers the draft reads, in fc order.
    pub fn taps(&self) -> &[usize] {
        &self.tap_layers[..self.n_taps]
    }

    /// Columns of the head's logits rows ([`DraftGeom::head_cols`], or `vocab`).
    pub const fn head_width(&self) -> usize {
        if self.head_cols > 0 {
            self.head_cols
        } else {
            self.vocab
        }
    }

    /// Every geometry this engine runs, for [`structural_check`].
    pub const KNOWN: &'static [DraftGeom] =
        &[Self::QWEN38, Self::GLM53_FLASH, Self::FLASH_NEXT, Self::INKLING2_MINI, Self::QWEN4_MOE, Self::LFM3_1_7B];

    /// Context positions the draft attends back over: its `sliding_window`, or the full trained context (32768) when the
    /// config has no sliding window (LFM3-*-DFlash2).
    pub const fn ctx_window(&self) -> usize {
        match self.sliding_window {
            Some(w) => w,
            None => Self::FULL_CONTEXT,
        }
    }

    /// The ring `cap` for [`DraftGeom::ctx_window`]: the historical 2560 for a 2048 window, and `window + 512` for any
    /// other window (the same slack the older drafts have).
    pub const fn ctx_cap(&self) -> usize {
        match self.sliding_window {
            Some(w) if w == DraftCtxLayout::WINDOW => DraftCtxLayout::DEFAULT_CAP,
            Some(w) => w + (DraftCtxLayout::DEFAULT_CAP - DraftCtxLayout::WINDOW),
            None => Self::FULL_CONTEXT + (DraftCtxLayout::DEFAULT_CAP - DraftCtxLayout::WINDOW),
        }
    }

    /// Drafted tokens per block: rows minus the verified anchor (`block_size - 1`): 7 for the older geometries, 15 for
    /// LFM3-*-DFlash2.
    pub const fn drafts(&self) -> usize {
        self.block_size - 1
    }

    /// The full trained context of a draft with no sliding window (LiquidAI/LFM3-*-DFlash2's `trained_context_length`).
    pub const FULL_CONTEXT: usize = 32768;

    /// Width of one fc input row: the [`TAPS`] tapped hidden rows side by side.
    pub const fn fc_in(&self) -> usize {
        self.n_taps * self.hidden
    }

    /// The draft's query/key prep: the shared head layout with this draft's norm epsilon and rope theta.
    fn attn_prep(&self) -> glue::AttnPrepCfg {
        glue::AttnPrepCfg {
            heads: self.q_heads,
            kv_heads: self.kv_heads,
            eps: self.eps,
            theta: self.rope_theta as f32,
            ..glue::AttnPrepCfg::DFLASH2_DRAFT
        }
    }

    /// Bytes of one ring row (one position's K or V, all kv heads) of one draft layer.
    pub const fn ring_row_bytes(&self) -> usize {
        self.kv_heads * HEAD_DIM * 2
    }

    /// Bytes of the context window a prefix-cache snapshot keeps: K and V of every draft layer for the last
    /// [`DraftGeom::ctx_window`] positions.
    pub const fn window_snapshot_bytes(&self) -> u64 {
        (LAYERS * 2 * self.ctx_window() * self.ring_row_bytes()) as u64
    }
}

pub const HIDDEN: usize = 5120;
pub const LAYERS: usize = 5;
/// The head counts of the 32-over-8 drafts (every geometry but [`DraftGeom::QWEN4_MOE`], which says its own).
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const INTERMEDIATE: usize = 17408;
pub const CONV_GROUP: usize = 16;
pub const SELECTOR_RANK: usize = 256;
pub const SELECTOR_TOP_K: usize = 16;
pub const MASK_TOKEN: i32 = 248070;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f64 = 1e7;
/// Tap rows per fc input row: 5 taps x 5120.
pub const FC_IN: usize = TAPS * HIDDEN;
/// Context positions the draft can ever look back over (its window plus a block of slack).
pub const CTX_KEEP: usize = DraftCtxLayout::WINDOW + 16;

struct ConvPair {
    /// f16 `[2, 2, hidden]`
    base: DevBuf,
    /// f16 `[hidden / 4, hidden]`
    proj: DevBuf,
}

/// One projection of the draft: an EXL3 group, an in-memory FP8 E4M3 weight quantised from a published bf16 draft,
/// or a dense bf16 fallback for non-32-aligned shapes.
enum DraftLinear {
    Exl3(Exl3Weights),
    Fp8(Fp8Weights),
    Bf16 { w: DevBuf, k: usize, n: usize },
}

impl DraftLinear {
    fn exl3(&self) -> Option<&Exl3Weights> {
        match self {
            DraftLinear::Exl3(w) => Some(w),
            DraftLinear::Fp8(_) | DraftLinear::Bf16 { .. } => None,
        }
    }

    /// `y = x @ W^T` over `rows` bf16 rows, under `plan` when the layer is EXL3, the plan splits K, and the scratch has
    /// room for the split's workspace (`None` runs the default plan). On an `sm_121` LFM3 draft (`lfm3_sm121`) an EXL3
    /// layer at `rows <= 64` takes the proven LFM3 plan for its shape instead.
    #[allow(clippy::too_many_arguments)] // the two scratch buffers of the two EXL3 paths, the plan, and the sm_121 flag
    fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        pws: &mut DevBuf,
        plan: Option<DraftPlan>,
        lfm3_sm121: bool,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        match self {
            DraftLinear::Exl3(w) if rows > 128 => w.forward_prefill(x, y, rows, Dtype::BF16, pws, stream)?,
            DraftLinear::Exl3(w) => {
                if lfm3_sm121 && rows <= 64 && w.k2 % 2 == 0 {
                    if let Some((sk, wk)) = lfm3_draft_sm121_plan(w.k, w.n) {
                        let need = w.workspace_bytes_plan(rows, sk);
                        if need != 0 && ws.bytes() >= need {
                            w.forward_plan(x, y, rows, sk, wk, ws, stream).map_err(ModelError::Cuda)?;
                            return Ok(());
                        }
                    }
                }
                if let Some(p) = plan.filter(|_| w.k2() % 2 == 0) {
                    let need = gb_cuda::exl3_linear::linear_workspace_bytes_planned(rows, w.k, w.n, p.sk);
                    if need != 0 && ws.bytes() >= need {
                        w.forward_planned(x, y, rows, Dtype::BF16, Dtype::BF16, p.sk, p.wk, ws, stream)
                            .map_err(ModelError::Cuda)?;
                        return Ok(());
                    }
                }
                w.forward(x, y, rows, Dtype::BF16, Dtype::BF16, ws, stream)?
            }
            DraftLinear::Fp8(w) => {
                w.forward_bf16(x, y, rows, stream).map_err(|e| ModelError::Config(format!("draft fp8: {e}")))?
            }
            DraftLinear::Bf16 { w, k, n } => mla_gated::bf16_linear(x, w, y, rows, *k, *n, stream)?,
        }
        Ok(())
    }

    /// `y = x @ W^T` for a large prefill chunk (`rows > [`MAX_DECODE_ROWS`]`) when the device accepts the E4M3 prefill
    /// arm: an EXL3 projection with `k <= [`MAX_FP8_K`] takes [`Exl3Weights::forward_prefill_pinned_fp8`] (`pws` sized by
    /// [`prefill_fp8_scratch_bytes`]); every other projection keeps [`DraftLinear::forward`]'s path.
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_fp8(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        pws: &mut DevBuf,
        plan: Option<DraftPlan>,
        lfm3_sm121: bool,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        if let DraftLinear::Exl3(w) = self {
            if w.k <= MAX_FP8_K {
                w.forward_prefill_pinned_fp8(x, y, rows, Dtype::BF16, pws, stream)?;
                return Ok(());
            }
        }
        self.forward(x, y, rows, ws, pws, plan, lfm3_sm121, stream)
    }

    /// `y = x @ W^T` on the layer's default decode plan (the plan `Exl3Weights::forward` takes), ignoring the
    /// sm_121 LFM3 table and the device plan: the reduction order `exl3_split::forward_batch` gives the same layer,
    /// so the LFM3 grouped-QKV path (<= 16 rows) and its serial path (> 16 rows) stay bit-identical at every row count.
    #[allow(clippy::too_many_arguments)]
    fn forward_default(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        pws: &mut DevBuf,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        match self {
            DraftLinear::Exl3(w) if rows > 128 => w.forward_prefill(x, y, rows, Dtype::BF16, pws, stream)?,
            DraftLinear::Exl3(w) => w.forward(x, y, rows, Dtype::BF16, Dtype::BF16, ws, stream)?,
            DraftLinear::Fp8(w) => {
                w.forward_bf16(x, y, rows, stream).map_err(|e| ModelError::Config(format!("draft fp8: {e}")))?;
            }
            DraftLinear::Bf16 { w, k, n } => mla_gated::bf16_linear(x, w, y, rows, *k, *n, stream)?,
        }
        Ok(())
    }

    /// Fused `y1 = w1(x)` and `y2 = w2(x)` when both projections are FP8; falls back to two separate calls otherwise.
    #[allow(clippy::too_many_arguments)]
    fn forward_pair(
        w1: &Self,
        y1: &mut DevBuf,
        w2: &Self,
        y2: &mut DevBuf,
        x: &DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        pws: &mut DevBuf,
        plans: (Option<DraftPlan>, Option<DraftPlan>),
        lfm3_sm121: bool,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        if let (DraftLinear::Fp8(a), DraftLinear::Fp8(b)) = (w1, w2) {
            return Fp8Weights::forward_pair_bf16(a, y1, b, y2, x, rows, stream)
                .map_err(|e| ModelError::Config(format!("draft fp8 pair: {e}")));
        }
        w1.forward(x, y1, rows, ws, pws, plans.0, lfm3_sm121, stream)?;
        w2.forward(x, y2, rows, ws, pws, plans.1, lfm3_sm121, stream)
    }

    fn push<'a>(&'a self, v: &mut Vec<(String, &'a DevBuf)>, name: String) {
        match self {
            DraftLinear::Exl3(w) => push_linear(v, name, w),
            DraftLinear::Fp8(w) => {
                for (part, b) in w.buffers() {
                    v.push((format!("{name}.{part}"), b));
                }
            }
            DraftLinear::Bf16 { w, .. } => v.push((format!("{name}.weight"), w)),
        }
    }
}

struct DraftLayer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    q: DraftLinear,
    k: DraftLinear,
    v: DraftLinear,
    o: DraftLinear,
    q_norm: DevBuf,
    k_norm: DevBuf,
    gate: DraftLinear,
    up: DraftLinear,
    down: DraftLinear,
    attn_conv: ConvPair,
    mlp_conv: ConvPair,
}

/// One sequence's context rows to absorb: `n` tap rows from `row0` of the target's tap buffer, at positions `pos0..` of
/// `slot`'s ring.
#[derive(Clone, Copy, Debug)]
pub struct Absorb {
    pub row0: usize,
    pub n: usize,
    pub slot: usize,
    pub pos0: usize,
}

/// Where a draft round's block rows come from: the target's embedding table looked up by the round's ids (every draft but
/// Inkling-2-Mini's), or rows the caller embedded itself ([`Draft::propose_batch_scored_rows`]).
#[derive(Clone, Copy)]
enum BlockInput<'a> {
    Embed(&'a DevBuf),
    Rows(&'a DevBuf),
}

/// Remember a stage's stream and catch accidental cross-stream reuse in debug builds.
fn bind_stage_stream(stage_stream: &mut Option<usize>, stream: &Stream) {
    let raw = stream.raw() as usize;
    let previous = stage_stream.replace(raw);
    debug_assert_eq!(previous.unwrap_or(raw), raw, "a draft HostStage must stay on one stream");
}

/// Queue one absorb's position and slot arrays in the model stream's order.
///
/// A draft belongs to one model stream. Retire the previous absorb's host buffers before reusing the stage: without this
/// `sync`, `HostStage` must retain another pair of buffers on every call, and those buffers grow without bound over a long
/// sequence. Stream order already makes the two device arrays safe to overwrite. At steady state the stage owns two spare
/// buffers, reused by every absorb. Exposed for the integration test of this shared Generic Qwen / GLM / Flash-Next path.
#[doc(hidden)]
pub fn stage_absorb_indices(
    stage: &mut HostStage,
    stage_stream: &mut Option<usize>,
    ctx_pos: &mut DevBuf,
    ctx_slot: &mut DevBuf,
    pos: &[i32],
    slots: &[i32],
    stream: &Stream,
) -> Result<(), ModelError> {
    bind_stage_stream(stage_stream, stream);
    if stage.queued() != 0 {
        stage.sync(stream)?;
    }
    stage.upload(ctx_pos, pos, stream)?;
    stage.upload(ctx_slot, slots, stream)?;
    Ok(())
}

/// One sequence in a draft round: the anchor token (the last one, not yet fed) at position `p` of `slot`, and the
/// request's sampling (the walk draws with the target's keyed sampler on sampled requests).
#[derive(Clone, Copy, Debug)]
pub struct DraftReq<'a> {
    pub anchor: u32,
    pub slot: usize,
    pub p: usize,
    pub sampling: &'a gb_sampling::Sampling,
    /// How many drafts to return (1..=7). The block always runs its 8 rows through the layers; only the first `want` picks are
    /// computed (head rows, top-k and walk steps), and they are the same picks a full round would make first.
    pub want: usize,
    /// Share of the sequence's recent tokens that lie inside the draft's restricted vocabulary (see [`Draft::coverage`]); only an
    /// adaptive draft head reads it. 1.0 when nothing is restricted.
    pub coverage: f32,
}

/// Recent tokens an adaptive draft head looks at to tell whether a sequence is writing text its restricted vocabulary can reach.
pub const COVERAGE_WINDOW: usize = 64;

/// Whether a token id lies in `ranges`, `(first id, length)` pairs.
fn in_ranges(ranges: &[(usize, usize)], id: u32) -> bool {
    ranges.iter().any(|&(first, len)| (first..first + len).contains(&(id as usize)))
}

/// Share of `ids` inside `ranges` (1.0 for an empty list: nothing the set cannot reach).
pub fn coverage_of(ranges: &[(usize, usize)], ids: &[u32]) -> f32 {
    if ids.is_empty() {
        return 1.0;
    }
    ids.iter().filter(|&&t| in_ranges(ranges, t)).count() as f32 / ids.len() as f32
}

/// A restricted candidate set for the draft's vocabulary head: the target's `lm_head` columns of a few ranges of token ids, so the
/// head reads a fraction of its 0.95 GB each round. The verify path still uses the full head; this only decides which tokens the
/// draft can propose, so a token outside the set is a draft that cannot match, never a different output.
struct SubHead {
    /// The head over the kept columns (a copy of those strips of the target's `lm_head`).
    w: Exl3Weights,
    /// Token ids covered, as ascending `(first id, length)` ranges laid end to end in the compact numbering.
    ranges: Vec<(usize, usize)>,
    /// bf16 `[max rows, columns]`
    logits: DevBuf,
    ws: DevBuf,
}

/// A pack-bundled, frequency/BPE-indexed draft vocabulary sub-head (`sub_lm_head` in the draft pack): an EXL3
/// `[hidden, sub_vocab]` head over a strictly ascending subset of the target's token ids, plus the i32 LUT that maps
/// the head's compact columns `0..sub_vocab` back to the original token ids. Runs at K=4/K=6 over 16K/32K columns
/// (~0.075-0.158 ms) instead of the full 128K head (~0.565 ms), and falls back to the full head automatically when the
/// sequence's recent tokens have below-[`Draft::set_adaptive`] coverage.
struct PermSubHead {
    /// The restricted EXL3 head over the kept columns (`sub_lm_head.{trellis,suh,svh,mul1}`).
    weights: Exl3Weights,
    /// i32 `[sub_vocab]` on device: compact column -> original token id (`sub_lm_head.ids`).
    ids_dev: DevBuf,
    /// Columns of the sub-head (`< vocab`, a multiple of 128).
    sub_vocab: usize,
    /// Membership bitmap over the whole vocabulary: `bitmap[id]` is true when token `id` is a column of the sub-head
    /// (O(1) [`Draft::coverage`]).
    bitmap: Vec<bool>,
}

/// `REXL3_GRAPHS`: whether a draft captures and replays CUDA graphs (unset or anything but "0" is on). Cached once so a
/// draft round pays no `getenv` syscall.
fn graphs_enabled() -> bool {
    static GRAPHS_ENABLED: OnceLock<bool> = OnceLock::new();
    *GRAPHS_ENABLED.get_or_init(|| std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true))
}

/// Default adaptive coverage floor of a pack-bundled [`PermSubHead`]: `REXL3_DRAFT_SUB_MIN` (0.80 when unset; 1.01
/// cleanly disables the sub-head for A/B runs without changing packs). Cached once.
fn perm_sub_min_default() -> f32 {
    static SUB_MIN: OnceLock<f32> = OnceLock::new();
    *SUB_MIN.get_or_init(|| match std::env::var("REXL3_DRAFT_SUB_MIN") {
        Ok(v) => v.trim().parse::<f32>().unwrap_or_else(|_| {
            eprintln!("rexl3 event=draft_sub_min_invalid value={v:?} default=0.80");
            0.80
        }),
        Err(_) => 0.80,
    })
}

/// Validate and read the pack's `sub_lm_head.ids` LUT (`I32 [sub_vocab]`): strictly ascending unique token ids in
/// `[0, vocab)`. Returns the ids and a `vocab`-sized membership bitmap (for O(1) [`Draft::coverage`]).
fn read_perm_sub_ids(pack: &Pack, vocab: usize, sub_vocab: usize) -> Result<(Vec<i32>, Vec<bool>), ModelError> {
    let e = pack
        .ck
        .plain
        .get("sub_lm_head.ids")
        .ok_or_else(|| ModelError::Config("draft sub_lm_head: missing sub_lm_head.ids".into()))?;
    if e.dtype != "I32" || e.shape != [sub_vocab] {
        return Err(ModelError::Config(format!(
            "draft sub_lm_head.ids: expected I32 [{sub_vocab}], found {} {:?}",
            e.dtype, e.shape
        )));
    }
    let raw = pack.ck.read_tensor(e).map_err(|err| ModelError::Config(format!("draft sub_lm_head.ids: {err}")))?;
    parse_perm_sub_ids(&raw, vocab, sub_vocab)
}

/// [`read_perm_sub_ids`]'s validation and bitmap build from the raw little-endian i32 bytes of `sub_lm_head.ids`.
fn parse_perm_sub_ids(raw: &[u8], vocab: usize, sub_vocab: usize) -> Result<(Vec<i32>, Vec<bool>), ModelError> {
    if raw.len() != sub_vocab * 4 {
        return Err(ModelError::Config(format!("draft sub_lm_head.ids: {} bytes for {sub_vocab} int32 ids", raw.len())));
    }
    let mut ids = Vec::with_capacity(sub_vocab);
    let mut bitmap = vec![false; vocab];
    let mut prev = -1i64;
    for (c, chunk) in raw.chunks_exact(4).enumerate() {
        let id = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if id < 0 || id as usize >= vocab {
            return Err(ModelError::Config(format!("draft sub_lm_head.ids[{c}] = {id} is outside the {vocab}-token vocabulary")));
        }
        if id as i64 <= prev {
            return Err(ModelError::Config(format!(
                "draft sub_lm_head.ids: not strictly ascending at column {c} ({id} after {prev})"
            )));
        }
        prev = id as i64;
        bitmap[id as usize] = true;
        ids.push(id);
    }
    Ok((ids, bitmap))
}

/// Share of `ids` that are columns of a [`PermSubHead`] membership bitmap (1.0 for an empty list).
fn coverage_bitmap(bitmap: &[bool], ids: &[u32]) -> f32 {
    if ids.is_empty() {
        return 1.0;
    }
    let hit = ids.iter().filter(|&&t| bitmap.get(t as usize).copied().unwrap_or(false)).count();
    hit as f32 / ids.len() as f32
}

/// Wall time of the steps of [`Draft::restrict_vocab`], in seconds: the strip copy ([`gb_cuda::exl3_linear::StripTimes`]), the logits and
/// workspace buffers, and the whole call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RestrictTimes {
    pub strips: gb_cuda::exl3_linear::StripTimes,
    pub buffers: f64,
    pub total: f64,
}

fn cp(b: &DevBuf) -> *const c_void {
    b.ptr() as *const c_void
}
fn mp(b: &DevBuf) -> *mut c_void {
    b.ptr()
}

/// The draft's small fp16-weight linear `y = bf16(x w^T)`: uses the shared weight-stationary tiled kernel
/// (`glue::small_linear_f16w_rows`, 15.6-15.9 us/call on GB10).
fn small_linear_rows(
    x: &DevBuf,
    w: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    k: usize,
    n: usize,
    stream: &Stream,
) -> Result<(), ModelError> {
    unsafe { glue::small_linear_f16w_rows(cp(x), cp(w), mp(y), rows, k, n, stream)? };
    Ok(())
}

/// The draft head's logits over `nd` rows: the draft's own EXL3 `lm_head` when it carries one (never the target's
/// head), otherwise the target `head` passed in. An `sm_121` LFM3 draft's own head at `nd <= 64` takes the proven
/// `(sk, wk) = (1, 4)` plan on whole widths and the `forward_k2` decode kernel on a half-integer width (K=3.5);
/// its target head keeps the existing sm_121 plan rule.
#[allow(clippy::too_many_arguments)]
fn draft_head_logits(
    head: &Exl3Weights,
    own: bool,
    sel: &DevBuf,
    logits: &mut DevBuf,
    nd: usize,
    ws: &mut DevBuf,
    lfm3_sm121: bool,
    geom: DraftGeom,
    stream: &Stream,
) -> Result<(), ModelError> {
    if own {
        if geom.name == DraftGeom::LFM3_1_7B.name && gb_cuda::exl3_linear::is_sm_121() && nd <= 64 && head.k2 % 2 == 0 {
            head.forward_plan(sel, logits, nd, 1, 4, ws, stream)?;
        } else {
            head.forward_any(sel, logits, nd, Dtype::BF16, Dtype::BF16, ws, stream)?;
        }
    } else if lfm3_sm121 && head.k2 % 2 == 0 && ws.bytes() >= head.workspace_bytes_plan(nd, 1) {
        head.forward_plan(sel, logits, nd, 1, 4, ws, stream)?;
    } else {
        head.forward(sel, logits, nd, Dtype::BF16, Dtype::BF16, ws, stream)?;
    }
    Ok(())
}

pub struct Draft {
    /// The draft's shapes (see [`DraftGeom`]).
    pub geom: DraftGeom,
    fc: DraftLinear,
    hidden_norm: DevBuf,
    norm: DevBuf,
    layers: Vec<DraftLayer>,
    /// The draft's own EXL3 `lm_head` (`lm_head.{trellis,suh,svh,mul1}`), when its pack carries one: the draft runs
    /// this head instead of the target's `lm_head` (the target still verifies every draft with its own head).
    pub own_head: Option<Exl3Weights>,
    sel_proj: DevBuf,
    pred: DevBuf,
    succ: DevBuf,
    cache: DraftCache,
    pub slots: usize,
    /// Sequences per batched round: `slots` up to `MAX_DRAFT_SEQS`, further when a 16-row block halves it (8 sequences
    /// keep the round's rows within the decode kernels' 128).
    pub max_seqs: usize,
    /// Rows of the draft's block (`REXL3_DRAFT_BLOCK`, the trained 8 when unset). The layers run this many rows per
    /// sequence; `DRAFTS`-deep chains and the engine's `MAX_DEPTH` stay at 7/8 whatever it says.
    pub block: usize,
    /// The split-K decode plans of the draft's EXL3 projections for this device's SM count (all `None` for a BF16/FP8
    /// draft, and for a device whose tiles already fill it).
    plans: DraftPlans,
    max_ctx_rows: usize,
    // scratch (block rows = 8; context rows up to max_ctx_rows)
    fc_in: DevBuf,
    ctx: DevBuf,
    kproj: DevBuf,
    vproj: DevBuf,
    ctx_pos: DevBuf,
    ctx_slot: DevBuf,
    /// Host bytes of absorb's stream-ordered position and slot uploads, retired at the next absorb.
    absorb_stage: HostStage,
    absorb_stage_stream: Option<usize>,
    ws: DevBuf,
    pws: DevBuf,
    attn_ws: DevBuf,
    x: DevBuf,
    x2: DevBuf,
    h: DevBuf,
    y: DevBuf,
    o: DevBuf,
    dynv: DevBuf,
    qb: DevBuf,
    kb: DevBuf,
    vb: DevBuf,
    q2: DevBuf,
    k2: DevBuf,
    att: DevBuf,
    g: DevBuf,
    u: DevBuf,
    sw: DevBuf,
    /// fp16 `[16, intermediate]`: the fused SwiGLU + EXL3 rotate-in output the LFM3 draft's `down.forward_plan_prerotated`
    /// reads (rows <= 16); a dedicated buffer so it never aliases the EXL3 decode workspace.
    sw_xh: DevBuf,
    sel: DevBuf,
    logits: DevBuf,
    top_ids: DevBuf,
    top_vals: DevBuf,
    top_ws: DevBuf,
    gate: DevBuf,
    ids: DevBuf,
    pos: DevBuf,
    anchor: DevBuf,
    slot_a: DevBuf,
    p_a: DevBuf,
    out_tokens: DevBuf,
    /// f32 `[nd]`: the selector score of each pick (the draft's own confidence in it).
    conf: DevBuf,
    /// f32 `[nd]`: the winner's lead over the runner-up of each pick.
    margin: DevBuf,
    walk: DevBuf,
    /// i32 `[max_seqs + 1]`: where each sequence's picks start in the packed head rows
    row_off: DevBuf,
    /// Host bytes of a round's small stream-ordered uploads, retired by the round's final sync.
    propose_stage: HostStage,
    propose_stage_stream: Option<usize>,
    sub: Option<SubHead>,
    /// Pack-bundled frequency/BPE-indexed vocabulary sub-head (`sub_lm_head` + `sub_lm_head.ids`): present only when
    /// the draft pack carries one. Runs instead of `own_head` in rounds whose sequences cover its column set (see
    /// [`Draft::coverage`]); the full `own_head` is the lossless fallback.
    perm_sub: Option<PermSubHead>,
    /// With a restricted vocabulary: `Some(min)` runs the restricted head only in rounds where every sequence has at least `min` of
    /// its recent tokens inside the set (text the set cannot reach gets the full head), `None` runs it every round.
    adaptive_min: Option<f32>,
    /// Where the last [`Draft::restrict_vocab`] spent its time (boot-time diagnostics).
    restrict_times: Option<RestrictTimes>,
    /// Rounds the draft head ran over every column (`[0]`) and over the restricted set (`[1]`).
    pub head_rounds: [u64; 2],
    /// Download every round's selector lattice into [`Picked::lattice`] (tree drafting measurements; one extra kernel and three small
    /// downloads a round). Off for serving.
    pub capture_lattice: bool,
    /// f32 `[max_seqs * DRAFTS, k, k]`: the lattice's edge terms, allocated on first capture.
    edge: Option<DevBuf>,
    /// Captured CUDA graphs for `propose_batch_scored`, keyed by static launch geometry and external buffer addresses.
    propose_graphs: HashMap<DraftGraphKey, Graph>,
    /// Set once a capture refusal occurs so subsequent rounds skip capture attempts and run eagerly.
    propose_graph_disabled: bool,
    /// Whether the draft's QKV projections take the LFM3 grouped-QKV path (`exl3_split::forward_batch` at <= 16 rows
    /// and the default decode plan above it), resolved once at load: true only for the sm_121 LFM3 EXL3 draft.
    grouped_qkv: bool,
    /// Whether the draft's MLP (gate, up) pair takes the LFM3 grouped plan path (`exl3_split::forward_batch_plan` at
    /// plan (1, 8) and <= 16 rows: one batched rotation launch and one 96-CTA decode launch of both projections, both
    /// outputs stored straight from the blocks), resolved once at load: true only for the sm_121 LFM3 EXL3 draft whose
    /// gate and up are one matching whole-width EXL3 shape.
    grouped_gate_up: bool,
    /// Captured CUDA graphs for single-sequence `absorb_batch` (`n <= 8`), keyed by `(n, row0, taps_ptr, stream_raw)`.
    absorb_graphs: HashMap<(usize, usize, usize, usize), Graph>,
    /// Captured CUDA graphs for single-sequence `absorb_device` (`n <= block`), keyed by `(n, taps_ptr, positions_ptr,
    /// slots_ptr, stream_raw)`: the device index buffers are read at replay, so positions are free to change.
    absorb_device_graphs: HashMap<(usize, usize, usize, usize, usize), Graph>,
    /// Set once an `absorb_device` capture refusal occurs so later calls run eagerly.
    absorb_device_graph_disabled: bool,
    /// Pinned host staging block for coalesced async D2H readback of `[out_tokens | conf | margin]` plus, when the
    /// selector lattice is captured, `[top_ids | top_vals | edge]`, all queued on the model stream before one sync.
    readback: Option<Block>,
    /// Pinned host staging block for the round's small H2D inputs (`[ids | pos | anchor | slot | p | walk | row_off]`),
    /// written in place and queued as one async DMA batch on the propose stream: no per-round host `Vec`s, no pageable
    /// bounce through the driver.
    upload: Option<Block>,
    /// Byte offsets of each round input inside [`Draft::upload`].
    upload_at: UploadLayout,
    /// True while this round's pinned upload copies may still be queued on the propose stream (cleared at the sync).
    upload_pending: bool,
}

impl Drop for Draft {
    fn drop(&mut self) {
        // A pinned upload may still be in flight on the propose stream: wait for the device before the host block is freed.
        if self.upload_pending {
            let _ = gb_cuda::rt::device_sync();
        }
    }
}

/// Byte offsets of the per-round propose inputs inside the draft's pinned host upload block.
#[derive(Clone, Copy, Debug, Default)]
struct UploadLayout {
    ids: usize,
    pos: usize,
    anchor: usize,
    slot: usize,
    p: usize,
    walk: usize,
    row_off: usize,
    total: usize,
}

impl UploadLayout {
    fn new(max_seqs: usize, block: usize) -> Self {
        fn align_up(x: usize, a: usize) -> usize {
            x.div_ceil(a) * a
        }
        let nb = max_seqs * block;
        let mut o = 0usize;
        let mut take = |bytes: usize, a: usize| {
            o = align_up(o, a);
            let at = o;
            o += bytes;
            at
        };
        let ids = take(nb * 4, 16);
        let pos = take(nb * 4, 16);
        let anchor = take(max_seqs * 4, 16);
        let slot = take(max_seqs * 4, 16);
        let p = take(max_seqs * 4, 16);
        let walk = take(max_seqs * std::mem::size_of::<WalkSampling>(), 16);
        let row_off = take((max_seqs + 1) * 4, 16);
        Self { ids, pos, anchor, slot, p, walk, row_off, total: align_up(o, 16) }
    }
}

/// Bytes of the pinned readback block for `nd` head rows: `[out_tokens | conf | margin]` (4 bytes each) followed by the
/// optional lattice `[top_ids | top_vals | edge]` (`SELECTOR_TOP_K` wide per row, square edge table).
fn readback_bytes(nd: usize) -> usize {
    let k = SELECTOR_TOP_K;
    nd * (12 + 2 * k * 4 + k * k * 4)
}

/// Static launch geometry + buffer identity for one captured `propose_batch_scored` CUDA graph.
///
/// The graph bakes the device addresses it was captured with, so the key must name every buffer the body touches: the
/// block input (`input`), the head's EXL3 buffers (`head`) and, when the restricted head is on, the strips it reads
/// (`use_sub`; `restrict_vocab` clears the map, so the strips' own addresses are covered by that reset rather than by
/// the key). All of these are fixed allocations of one `Draft` for its whole life, so the pointer identity is stable and
/// costs no recap; what DOES vary round to round is `wants`, which sets the launch geometry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftGraphKey {
    wants: Vec<usize>,
    use_sub: bool,
    capture: bool,
    /// The block input buffer (`embed` or the caller's rows): the graph reads it at the captured address.
    input_ptr: usize,
    /// The head's first EXL3 buffer: every top-k row is read from it at the captured address.
    head_ptr: usize,
    stream_raw: usize,
}

const MAX_DRAFT_GRAPHS: usize = 32;

/// Whether a draft of geometry `geom` stores its BF16 linears as FP8 E4M3 in memory: the Qwen4-35B-A3B draft only (the GLM,
/// Qwen3.8 and Flash-Next drafts stay BF16). The one predicate for the draft load ([`Draft::declare_geom`]) and the arena
/// sizing (`engine.rs` via [`arena_block_bytes`]), so the two cannot drift.
pub(crate) fn use_fp8_draft(geom: DraftGeom) -> bool {
    geom == DraftGeom::QWEN4_MOE
}

/// A projection `k -> n`: the pack's EXL3 group `name` when it has one, otherwise its bf16 tensor `name.weight` (`[n, k]`).
/// A bf16 projection is quantised in memory to FP8 E4M3 (per-32x32 E8M0 scale) when tile-aligned and `fp8` (Qwen4-35B-A3B's draft
/// only: the other DFlash drafts stay BF16). Target verification stays lossless either way.
fn load_linear<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    k: usize,
    n: usize,
    bytes: &mut usize,
    fp8: bool,
) -> Result<DraftLinear, ModelError> {
    load_linear_named(ctx, pack, &[name], k, n, bytes, fp8)
}

/// [`load_linear`] with name aliases tried in order: the pack's EXL3 group under any of `names`, else the first bf16
/// tensor `"<name>.weight"` present. The published LiquidAI LFM3 drafters name `self_attn.out_proj` and the MLP `w1/w3/w2`
/// where the other DFlash2 packs say `o_proj` and `gate_proj/up_proj/down_proj`.
fn load_linear_named<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    names: &[&str],
    k: usize,
    n: usize,
    bytes: &mut usize,
    fp8: bool,
) -> Result<DraftLinear, ModelError> {
    let Some(name) = names.iter().copied().find(|name| pack.has_group(name)) else {
        let plain_name = names
            .iter()
            .map(|name| format!("{name}.weight"))
            .find(|name| pack.ck.plain.contains_key(name))
            .unwrap_or_else(|| format!("{}.weight", names[0]));
        if fp8 && n % FP8_TILE == 0 && k % FP8_TILE == 0 {
            let w = ctx.fp8_from_bf16(pack, &plain_name, n, k)?;
            *bytes += w.total_bytes();
            return Ok(DraftLinear::Fp8(w));
        }
        let w = ctx.raw16(pack, &plain_name, "BF16", &[n, k])?;
        *bytes += w.bytes();
        return Ok(DraftLinear::Bf16 { w, k, n });
    };
    let g = pack.group_meta(name)?;
    if (g.k, g.n) != (k, n) {
        return Err(ModelError::Config(format!("draft {name}: expected K={k} N={n}, found K={} N={}", g.k, g.n)));
    }
    // the draft's EXL3 projections run the whole-width decode and prefill paths only
    crate::weights::refuse_half_width(&format!("draft {name}"), g, "the DFlash draft")?;
    let w = ctx.group(pack, name)?;
    *bytes += w.weight_bytes();
    Ok(DraftLinear::Exl3(w))
}

fn f32_dev<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, name: &str, shape: &[usize]) -> Result<DevBuf, ModelError> {
    ctx.f32_from_bf16(pack, name, shape, false)
}

/// [`f32_dev`] with name aliases tried in order (e.g. `q_norm.weight` / `q_layernorm.weight`).
fn f32_dev_named<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, names: &[&str], shape: &[usize]) -> Result<DevBuf, ModelError> {
    let name = names.iter().copied().find(|name| pack.ck.plain.contains_key(*name)).unwrap_or(names[0]);
    f32_dev(ctx, pack, name, shape)
}

fn f16_dev<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    shape: &[usize],
    bytes: &mut usize,
) -> Result<DevBuf, ModelError> {
    // the kernels read fp16: a pack that stores the tensor as bf16 (a draft used as published) is narrowed at load
    let b = match pack.ck.plain.get(name).map(|e| e.dtype.as_str()) {
        Some("BF16") => ctx.f16_from_bf16(pack, name, shape)?,
        _ => ctx.raw16(pack, name, "F16", shape)?,
    };
    *bytes += b.bytes();
    Ok(b)
}

/// The selector codebook `name` (`[vocab, rank]`): stored as `name.weight` by a converted pack and as `name` by the published GLM draft.
fn codebook<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    shape: &[usize],
    bytes: &mut usize,
) -> Result<DevBuf, ModelError> {
    let with = format!("{name}.weight");
    let name = if pack.ck.plain.contains_key(&with) || !pack.ck.plain.contains_key(name) { with.as_str() } else { name };
    f16_dev(ctx, pack, name, shape, bytes)
}

fn conv_pair<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    p: &str,
    which: &str,
    hidden: usize,
    bytes: &mut usize,
) -> Result<ConvPair, ModelError> {
    Ok(ConvPair {
        base: f16_dev(ctx, pack, &format!("{p}{which}.base_kernel"), &[2, 2, hidden], bytes)?,
        proj: f16_dev(ctx, pack, &format!("{p}{which}.kernel_projection.weight"), &[4 * (hidden / CONV_GROUP), hidden], bytes)?,
    })
}

impl Draft {
    /// Load the draft pack in a pipeline of its own. `slots` sequence slots get a context ring each; `max_ctx_rows` is the
    /// most context rows absorbed in one call (a prefill chunk). The block is the trained 8; `Draft::load_block` for the
    /// depth study's.
    pub fn load(pack: &Pack, vocab: usize, slots: usize, max_ctx_rows: usize) -> Result<(Self, usize), ModelError> {
        Self::load_block(pack, vocab, slots, max_ctx_rows, BLOCK)
    }

    /// [`Draft::load`] with an explicit draft block (4, 8 or 16, `draft_block_from_env`): a 16-row block halves the batched
    /// round to 8 sequences, so it is opt-in.
    pub fn load_block(
        pack: &Pack,
        vocab: usize,
        slots: usize,
        max_ctx_rows: usize,
        block: usize,
    ) -> Result<(Self, usize), ModelError> {
        let mut ctx = LoadCtx::from_env();
        let r = Self::declare(&mut ctx, pack, vocab, slots, max_ctx_rows, block)?;
        ctx.finish()?;
        Ok(r)
    }

    /// Every weight buffer of the draft (not its scratch), named and in a fixed order, for comparing two loads of one pack.
    pub fn weight_buffers(&self) -> Vec<(String, &DevBuf)> {
        let mut v: Vec<(String, &DevBuf)> = Vec::new();
        self.fc.push(&mut v, "fc".into());
        v.push(("hidden_norm".into(), &self.hidden_norm));
        v.push(("norm".into(), &self.norm));
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            v.push((format!("{p}.input_norm"), &l.input_norm));
            v.push((format!("{p}.post_norm"), &l.post_norm));
            for (n, w) in
                [("q", &l.q), ("k", &l.k), ("v", &l.v), ("o", &l.o), ("gate", &l.gate), ("up", &l.up), ("down", &l.down)]
            {
                w.push(&mut v, format!("{p}.{n}"));
            }
            v.push((format!("{p}.q_norm"), &l.q_norm));
            v.push((format!("{p}.k_norm"), &l.k_norm));
            for (n, c) in [("attn_conv", &l.attn_conv), ("mlp_conv", &l.mlp_conv)] {
                v.push((format!("{p}.{n}.base"), &c.base));
                v.push((format!("{p}.{n}.proj"), &c.proj));
            }
        }
        v.push(("sel_proj".into(), &self.sel_proj));
        v.push(("pred".into(), &self.pred));
        v.push(("succ".into(), &self.succ));
        if let Some(oh) = &self.own_head {
            push_linear(&mut v, "lm_head".into(), oh);
        }
        if let Some(ps) = &self.perm_sub {
            push_linear(&mut v, "sub_lm_head".into(), &ps.weights);
            v.push(("sub_lm_head.ids".into(), &ps.ids_dev));
        }
        v
    }

    /// Declare the draft's weights against `ctx` and allocate its scratch. The weight buffers hold nothing until
    /// `ctx.finish()` has run.
    pub fn declare<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        vocab: usize,
        slots: usize,
        max_ctx_rows: usize,
        block: usize,
    ) -> Result<(Self, usize), ModelError> {
        Self::declare_geom(ctx, pack, DraftGeom::QWEN38, 6, vocab, slots, max_ctx_rows, block)
    }

    /// [`Draft::declare`] for a draft of shape `geom` whose target's `lm_head` (the draft's head) is `head_bits` wide. Every tensor's shape
    /// is checked against `geom`, so a pack of another shape is refused by name rather than half loaded.
    #[allow(clippy::too_many_arguments)]
    pub fn declare_geom<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        geom: DraftGeom,
        head_bits: usize,
        vocab: usize,
        slots: usize,
        max_ctx_rows: usize,
        block: usize,
    ) -> Result<(Self, usize), ModelError> {
        // The trained block is the geometry's own: a caller passing the generic 8-row default (`BLOCK`) gets the
        // geometry's block (16 for LFM3-*-DFlash2); any other explicit block stays an opt-in extension.
        let block = if block == BLOCK { geom.block_size } else { block };
        let (hidden, intermediate, fc_in) = (geom.hidden, geom.intermediate, geom.fc_in());
        let (q_heads, kv_heads) = (geom.q_heads, geom.kv_heads);
        // FP8 in-memory draft linears: the Qwen4-35B-A3B draft only (`am423` finding 4); GLM and Flash-Next DFlash stay BF16
        let fp8 = use_fp8_draft(geom);
        let allowed: &[usize] = if q_heads == 8 * kv_heads {
            &[4, 8]
        } else if q_heads == 4 * kv_heads {
            &[4, 8, 16]
        } else {
            &[]
        };
        if !allowed.contains(&block) {
            return Err(ModelError::Config(format!(
                "the draft block is {block} rows: the attention kernel builds {q_heads} query over {kv_heads} key/value heads for rows {allowed:?}"
            )));
        }
        // Opt each attention instantiation this geometry can launch into its dynamic shared-memory size now, before any
        // CUDA graph capture: cudaFuncSetAttribute is illegal inside capture, and a 16-row block at group 4 (LFM3) needs
        // 50,176 B of dynamic shared memory. The later launches only read the host-side once-flag.
        let gqa = q_heads / kv_heads;
        for &rows in allowed {
            dflash2::prepare_attn(gqa, rows)?;
        }
        let mut bytes = 0usize;
        let fc = load_linear(ctx, pack, "fc", fc_in, hidden, &mut bytes, fp8)?;
        let hidden_norm = f32_dev(ctx, pack, "hidden_norm.weight", &[hidden])?;
        let norm = f32_dev(ctx, pack, "norm.weight", &[hidden])?;
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("layers.{l}.");
            let o_primary = format!("{p}self_attn.o_proj");
            let o_alias = format!("{p}self_attn.out_proj");
            let qn_primary = format!("{p}self_attn.q_norm.weight");
            let qn_alias = format!("{p}self_attn.q_layernorm.weight");
            let kn_primary = format!("{p}self_attn.k_norm.weight");
            let kn_alias = format!("{p}self_attn.k_layernorm.weight");
            let gate_primary = format!("{p}mlp.gate_proj");
            let gate_alias = format!("{p}mlp.w1");
            let up_primary = format!("{p}mlp.up_proj");
            let up_alias = format!("{p}mlp.w3");
            let down_primary = format!("{p}mlp.down_proj");
            let down_alias = format!("{p}mlp.w2");
            layers.push(DraftLayer {
                input_norm: f32_dev(ctx, pack, &format!("{p}input_layernorm.weight"), &[hidden])?,
                post_norm: f32_dev(ctx, pack, &format!("{p}post_attention_layernorm.weight"), &[hidden])?,
                q: load_linear(ctx, pack, &format!("{p}self_attn.q_proj"), hidden, q_heads * HEAD_DIM, &mut bytes, fp8)?,
                k: load_linear(ctx, pack, &format!("{p}self_attn.k_proj"), hidden, kv_heads * HEAD_DIM, &mut bytes, fp8)?,
                v: load_linear(ctx, pack, &format!("{p}self_attn.v_proj"), hidden, kv_heads * HEAD_DIM, &mut bytes, fp8)?,
                o: load_linear_named(ctx, pack, &[&o_primary, &o_alias], q_heads * HEAD_DIM, hidden, &mut bytes, fp8)?,
                q_norm: f32_dev_named(ctx, pack, &[&qn_primary, &qn_alias], &[HEAD_DIM])?,
                k_norm: f32_dev_named(ctx, pack, &[&kn_primary, &kn_alias], &[HEAD_DIM])?,
                gate: load_linear_named(ctx, pack, &[&gate_primary, &gate_alias], hidden, intermediate, &mut bytes, fp8)?,
                up: load_linear_named(ctx, pack, &[&up_primary, &up_alias], hidden, intermediate, &mut bytes, fp8)?,
                down: load_linear_named(ctx, pack, &[&down_primary, &down_alias], intermediate, hidden, &mut bytes, fp8)?,
                attn_conv: conv_pair(ctx, pack, &p, "attention_conv", hidden, &mut bytes)?,
                mlp_conv: conv_pair(ctx, pack, &p, "mlp_conv", hidden, &mut bytes)?,
            });
        }
        let sel_proj = f16_dev(ctx, pack, "candidate_selector.hidden_projection.weight", &[SELECTOR_RANK, hidden], &mut bytes)?;
        let pred = codebook(ctx, pack, "candidate_selector.predecessor_codebook", &[vocab, SELECTOR_RANK], &mut bytes)?;
        let succ = codebook(ctx, pack, "candidate_selector.successor_codebook", &[vocab, SELECTOR_RANK], &mut bytes)?;
        // Optional draft-owned EXL3 `lm_head` (`lm_head.{trellis,suh,svh,mul1}`, any width the decode path takes — K=4 /
        // K=3 and the half-width K=3.5 through `forward_any` — full vocabulary): when the pack carries one the draft
        // runs it instead of the target's head. Absent parts are a shared target head, exactly as every existing BF16
        // and EXL3 draft pack runs; any part present requires the whole group at hidden x vocab.
        let lh_parts = ["trellis", "suh", "svh", "mul1"];
        let lh_any_part = lh_parts.iter().any(|p| pack.ck.plain.contains_key(&format!("lm_head.{p}")));
        let own_head = if pack.has_group("lm_head") {
            let g = pack.group_meta("lm_head")?;
            if (g.k, g.n) != (hidden, geom.vocab) {
                return Err(ModelError::Config(format!(
                    "draft lm_head: expected K={hidden} N={}, found K={} N={}",
                    geom.vocab, g.k, g.n
                )));
            }
            if g.in_scales != "suh" || g.out_scales != "svh" || g.codebook != gb_exl3::Codebook::Mul1 || g.bias {
                return Err(ModelError::Config(format!(
                    "draft lm_head: expected the four-part mul1 EXL3 group lm_head.{{trellis,suh,svh,mul1}}, found scales {}/{}, codebook {}, bias {}",
                    g.in_scales,
                    g.out_scales,
                    g.codebook.name(),
                    g.bias
                )));
            }
            let w = ctx.group(pack, "lm_head")?;
            bytes += w.weight_bytes();
            Some(w)
        } else {
            if lh_any_part {
                let missing: Vec<String> = lh_parts
                    .iter()
                    .filter(|p| !pack.ck.plain.contains_key(&format!("lm_head.{p}")))
                    .map(|p| format!("lm_head.{p}"))
                    .collect();
                return Err(ModelError::Config(format!(
                    "draft lm_head: an incomplete EXL3 group (missing {})",
                    missing.join(", ")
                )));
            }
            None
        };
        if let Some(oh) = &own_head {
            let bits = oh.k2 / 2;
            gb_engine::boot::fact("draft_own_head", format!("own_head_bits={bits}"));
            eprintln!("rexl3 event=draft_own_head own_head_bits={bits}");
        } else {
            gb_engine::boot::fact("draft_own_head", "own_head=shared");
            eprintln!("rexl3 event=draft_own_head own_head=shared");
        }
        // Optional pack-bundled BPE/frequency-indexed vocabulary sub-head (`sub_lm_head.{trellis,suh,svh,mul1}` plus
        // `sub_lm_head.ids`, K=4/K=6 over a 16K/32K-column subset of the vocabulary): when present the draft runs it
        // instead of the full head in rounds its sequences cover (see `Draft::coverage`), with the full head as the
        // lossless fallback. Absent parts keep every existing pack unchanged; any part present requires the whole group
        // and its LUT.
        let sub_head_parts = ["trellis", "suh", "svh", "mul1"];
        let sub_any = pack.has_group("sub_lm_head")
            || pack.has_plain("sub_lm_head.ids")
            || sub_head_parts
                .iter()
                .any(|p| pack.has_plain(&format!("sub_lm_head.{p}")) || pack.ck.part(&format!("sub_lm_head.{p}")).is_some());
        let perm_sub = if sub_any {
            if !pack.has_group("sub_lm_head") {
                let missing: Vec<String> = sub_head_parts
                    .iter()
                    .filter(|p| {
                        !pack.has_plain(&format!("sub_lm_head.{p}")) && pack.ck.part(&format!("sub_lm_head.{p}")).is_none()
                    })
                    .map(|p| format!("sub_lm_head.{p}"))
                    .collect();
                return Err(ModelError::Config(format!(
                    "draft sub_lm_head: an incomplete EXL3 group (missing {})",
                    missing.join(", ")
                )));
            }
            let g = pack.group_meta("sub_lm_head")?;
            let sub_vocab = g.n;
            if g.k != hidden || sub_vocab < 128 || sub_vocab % 128 != 0 || sub_vocab >= vocab {
                return Err(ModelError::Config(format!(
                    "draft sub_lm_head: expected K={hidden} N in (0, {vocab}) a multiple of 128, found K={} N={sub_vocab}",
                    g.k
                )));
            }
            if g.in_scales != "suh" || g.out_scales != "svh" || g.codebook != gb_exl3::Codebook::Mul1 || g.bias {
                return Err(ModelError::Config(format!(
                    "draft sub_lm_head: expected the four-part mul1 EXL3 group sub_lm_head.{{trellis,suh,svh,mul1}}, found scales {}/{}, codebook {}, bias {}",
                    g.in_scales,
                    g.out_scales,
                    g.codebook.name(),
                    g.bias
                )));
            }
            crate::weights::refuse_half_width("draft sub_lm_head", g, "the DFlash draft")?;
            let (ids, bitmap) = read_perm_sub_ids(pack, vocab, sub_vocab)?;
            let w = ctx.group(pack, "sub_lm_head")?;
            bytes += w.weight_bytes();
            let raw: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let ids_dev = ctx.computed(raw.len(), move || Ok(raw.clone()))?;
            bytes += ids_dev.bytes();
            Some(PermSubHead { weights: w, ids_dev, sub_vocab, bitmap })
        } else {
            None
        };
        if let Some(ps) = &perm_sub {
            let bits = ps.weights.k2 / 2;
            gb_engine::boot::fact("draft_perm_subhead", format!("sub_vocab={} bits={bits}", ps.sub_vocab));
            eprintln!("rexl3 event=draft_perm_subhead sub_vocab={} bits={bits}", ps.sub_vocab);
        }
        let layout = DraftCtxLayout::with_window(slots, kv_heads, geom.ctx_window(), geom.ctx_cap());
        let cache = DraftCache::new(layout)?;
        bytes += layout.total_bytes();
        // decode workspace for every draft shape at up to 128 rows; prefill scratch for the fc over a whole chunk
        // (an all-bf16 draft runs no EXL3 projection: its EXL3 scratch is the head's alone, and it has no prefill scratch)
        let exl3 = fc.exl3().is_some() || layers.iter().any(|l| l.q.exl3().is_some());
        let shapes: Vec<(usize, usize)> = if exl3 {
            vec![
                (hidden, q_heads * HEAD_DIM),
                (hidden, kv_heads * HEAD_DIM),
                (q_heads * HEAD_DIM, hidden),
                (hidden, intermediate),
                (intermediate, hidden),
                (fc_in, hidden),
            ]
        } else {
            Vec::new()
        };
        let max_seqs = slots.clamp(1, MAX_DRAFT_SEQS.min(128 / block));
        let (nb, nd) = (max_seqs * block, max_seqs * (block - 1));
        let upload_at = UploadLayout::new(max_seqs, block);
        let readback = Block::alloc_mapped_host(readback_bytes(nd)).ok();
        // the head's logits rows: `vocab` wide, or the head's own width when the geometry says it is stored wider
        let head_w = if geom.head_cols > 0 { geom.head_cols } else { vocab };
        // the split-K decode plans of the device's SM count, and the workspace their splits need at the decode row counts
        let plans = DraftPlans::for_shapes(&shapes, gb_cuda::rt::sm_count());
        let lfm3_sm121 = uses_lfm3_sm121_plans(geom);
        let plan_rows = max_ctx_rows.min(128).max(nb);
        // the split-K workspace the sm_121 LFM3 plans need at the decode row counts (up to 128 rows; k/v at sk=16 is the
        // largest), and the target head's `(1, 4)` plan at up to `nd` rows
        let lfm3_plan_ws = if lfm3_sm121 {
            let mut b = 0usize;
            let mut take = |e: &Exl3Weights| {
                if let Some((sk, _)) = lfm3_draft_sm121_plan(e.k, e.n) {
                    if e.k2 % 2 == 0 {
                        b = b.max(e.workspace_bytes_plan(plan_rows, sk));
                    }
                }
            };
            if let DraftLinear::Exl3(e) = &fc {
                take(e);
            }
            for l in &layers {
                for w in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                    if let DraftLinear::Exl3(e) = w {
                        take(e);
                    }
                }
            }
            // the grouped (gate, up) launch lays both layers' workspaces side by side (<= BATCH_MAX_ROWS rows)
            let group_rows = block.min(exl3_split::BATCH_MAX_ROWS);
            for l in &layers {
                if let (DraftLinear::Exl3(g), DraftLinear::Exl3(u)) = (&l.gate, &l.up) {
                    if gate_up_group_ok(g, u) {
                        b = b.max(exl3_split::batch_workspace_bytes_plan(&[g, u], group_rows, 1));
                    }
                }
            }
            b.max(gb_cuda::exl3_linear::linear_workspace_bytes_planned(nd, hidden, head_w, 1))
        } else {
            0
        };
        let own_head_ws = own_head.as_ref().map_or(0, |oh| oh.workspace_bytes(nd).max(oh.workspace_bytes_plan(nd, 1)));
        // the pack-bundled sub-head runs the (1, 4) plan at up to `nd` rows (its columns are narrower than `head_w`)
        let perm_ws =
            perm_sub.as_ref().map_or(0, |ps| ps.weights.workspace_bytes(nd).max(ps.weights.workspace_bytes_plan(nd, 1)));
        let ws_bytes = shapes
            .iter()
            .map(|&(k, n)| linear_workspace_bytes(max_ctx_rows.min(128).max(nb), k, n, 4))
            .max()
            .unwrap_or(0)
            .max(plans.workspace_bytes(nb, &shapes))
            .max(linear_workspace_bytes(nd, hidden, head_w, head_bits))
            .max(lfm3_plan_ws)
            .max(own_head_ws)
            .max(perm_ws);
        let pws_bytes = shapes
            .iter()
            .map(|&(k, n)| prefill_scratch_bytes(max_ctx_rows, k, n).max(prefill_fp8_scratch_bytes(max_ctx_rows, k, n)))
            .max()
            .unwrap_or(0);
        let top_ws_bytes = {
            let base = if geom.head_valid > 0 {
                glue::topk_valid_workspace_bytes(nd, geom.head_valid, SELECTOR_TOP_K)
            } else {
                glue::topk_workspace_bytes(nd, vocab, SELECTOR_TOP_K)
            };
            perm_sub.as_ref().map_or(base, |ps| base.max(glue::topk_workspace_bytes(nd, ps.sub_vocab, SELECTOR_TOP_K)))
        };
        let perm_sub_min = perm_sub.as_ref().map(|_| perm_sub_min_default());
        let z = |n: usize| DevBuf::zeroed(n);
        let mut d = Self {
            geom,
            fc,
            hidden_norm,
            norm,
            layers,
            own_head,
            sel_proj,
            pred,
            succ,
            cache,
            slots,
            max_seqs,
            block,
            max_ctx_rows,
            plans,
            fc_in: z(max_ctx_rows * fc_in * 2)?,
            ctx: z(max_ctx_rows * hidden * 2)?,
            kproj: z(max_ctx_rows * kv_heads * HEAD_DIM * 2)?,
            vproj: z(max_ctx_rows * kv_heads * HEAD_DIM * 2)?,
            ctx_pos: z(max_ctx_rows * 4)?,
            ctx_slot: z(max_ctx_rows * 4)?,
            absorb_stage: HostStage::new(),
            absorb_stage_stream: None,
            ws: z(ws_bytes)?,
            pws: z(pws_bytes)?,
            attn_ws: z(dflash2::attn_workspace_bytes(max_seqs, layout.window, q_heads, block))?,
            x: z(nb * hidden * 2)?,
            x2: z(nb * hidden * 2)?,
            h: z(nb * hidden * 2)?,
            y: z(nb * hidden * 2)?,
            o: z(nb * hidden * 2)?,
            dynv: z(nb * 4 * (hidden / CONV_GROUP) * 2)?,
            qb: z(nb * q_heads * HEAD_DIM * 2)?,
            kb: z(nb * kv_heads * HEAD_DIM * 2)?,
            vb: z(nb * kv_heads * HEAD_DIM * 2)?,
            q2: z(nb * q_heads * HEAD_DIM * 2)?,
            k2: z(nb * kv_heads * HEAD_DIM * 2)?,
            att: z(nb * q_heads * HEAD_DIM * 2)?,
            g: z(nb * intermediate * 2)?,
            u: z(nb * intermediate * 2)?,
            sw: z(nb * intermediate * 2)?,
            sw_xh: z(16 * intermediate * 2)?,
            sel: z(nd * hidden * 2)?,
            logits: z(nd * head_w * 2)?,
            top_ids: z(nd * SELECTOR_TOP_K * 4)?,
            top_vals: z(nd * SELECTOR_TOP_K * 4)?,
            top_ws: z(top_ws_bytes)?,
            gate: z(nd * SELECTOR_RANK * 2)?,
            ids: z(nb * 4)?,
            pos: z(nb * 4)?,
            anchor: z(max_seqs * 4)?,
            slot_a: z(max_seqs * 4)?,
            p_a: z(max_seqs * 4)?,
            out_tokens: z(nd * 4)?,
            conf: z(nd * 4)?,
            margin: z(nd * 4)?,
            walk: z(max_seqs * std::mem::size_of::<WalkSampling>())?,
            row_off: z((max_seqs + 1) * 4)?,
            propose_stage: HostStage::new(),
            propose_stage_stream: None,
            sub: None,
            perm_sub,
            adaptive_min: perm_sub_min,
            restrict_times: None,
            head_rounds: [0; 2],
            capture_lattice: false,
            edge: None,
            propose_graphs: HashMap::new(),
            propose_graph_disabled: false,
            grouped_qkv: false,
            grouped_gate_up: false,
            absorb_graphs: HashMap::new(),
            absorb_device_graphs: HashMap::new(),
            absorb_device_graph_disabled: false,
            readback,
            upload: Block::alloc_mapped_host(upload_at.total).ok(),
            upload_at,
            upload_pending: false,
        };
        // the LFM3 EXL3 draft on sm_121 groups q/k/v in one `forward_batch` call at <= 16 rows and, to keep one
        // reduction order at every row count, runs them on the default decode plan above it; the workspace must hold
        // three layers side by side for the grouped form.
        let max_group_rows = block.min(exl3_split::BATCH_MAX_ROWS);
        let grouped_qkv = lfm3_sm121
            && max_group_rows > 0
            && d.layers.iter().all(|l| match (&l.q, &l.k, &l.v) {
                (DraftLinear::Exl3(q), DraftLinear::Exl3(k), DraftLinear::Exl3(v)) => {
                    q.k == k.k && k.k == v.k && q.k2 % 2 == 0 && k.k2 % 2 == 0 && v.k2 % 2 == 0
                }
                _ => false,
            })
            && d.layers.first().is_some_and(|l| match (&l.q, &l.k, &l.v) {
                (DraftLinear::Exl3(q), DraftLinear::Exl3(k), DraftLinear::Exl3(v)) => {
                    d.ws.bytes() >= exl3_split::batch_workspace_bytes(&[q, k, v], max_group_rows)
                }
                _ => false,
            });
        d.grouped_qkv = grouped_qkv;
        // the LFM3 EXL3 draft on sm_121 runs each layer's MLP (gate, up) pair in ONE `forward_batch_plan` call at <= 16
        // rows: a batched rotation launch of both inputs, then one 96-CTA decode launch (2 exact waves on 48 SMs; plan
        // (1, 8) stores both outputs itself, no finish launch). Above 16 rows the pair runs as two `forward_pair` layers
        // on the same plan, which is the grouped launch's bits row for row.
        let grouped_gate_up = lfm3_sm121
            && max_group_rows > 0
            && d.layers.iter().all(|l| match (&l.gate, &l.up) {
                (DraftLinear::Exl3(g), DraftLinear::Exl3(u)) => gate_up_group_ok(g, u),
                _ => false,
            })
            && d.layers.first().is_some_and(|l| match (&l.gate, &l.up) {
                (DraftLinear::Exl3(g), DraftLinear::Exl3(u)) => {
                    d.ws.bytes() >= exl3_split::batch_workspace_bytes_plan(&[g, u], max_group_rows, 1)
                }
                _ => false,
            });
        d.grouped_gate_up = grouped_gate_up;
        Ok((d, bytes))
    }

    /// The most context rows one absorb call takes (a prefill chunk).
    pub fn max_ctx_rows(&self) -> usize {
        self.max_ctx_rows
    }

    /// Bytes of one ring row (one position's K or V, all kv heads) of one draft layer, for the 8-kv-head drafts
    /// ([`DraftGeom::ring_row_bytes`] is a geometry's own).
    pub const RING_ROW_BYTES: usize = KV_HEADS * HEAD_DIM * 2;

    /// [`DraftGeom::window_snapshot_bytes`] of the 8-kv-head drafts.
    pub const fn window_snapshot_bytes() -> u64 {
        (LAYERS * 2 * DraftCtxLayout::WINDOW * Self::RING_ROW_BYTES) as u64
    }

    /// The ring segments (`(ring byte offset, bytes, offset in the window copy)`) of positions `lo..lo + n` of `slot`: one, or two when the
    /// positions wrap the ring.
    fn ring_segments(&self, slot: usize, lo: usize, n: usize) -> Vec<(usize, usize, usize)> {
        let l = &self.cache.layout;
        let row = self.geom.ring_row_bytes();
        let first = n.min(l.cap - lo % l.cap);
        let mut v = vec![((slot * l.cap + lo % l.cap) * row, first * row, 0)];
        if first < n {
            v.push((slot * l.cap * row, (n - first) * row, first * row));
        }
        v
    }

    /// FNV-1a over the ring rows of positions `lo..lo + n` of `slot` (every layer, K then V, in position order), for tests that compare a
    /// restored window with the saved one ([`crate::snapshot::SnapPool::window_hash`] hashes a snapshot's the same way).
    pub fn ring_window_hash(&self, slot: usize, lo: usize, n: usize) -> Result<u64, ModelError> {
        self.cache_sync_hash(slot, lo, n)
    }

    fn cache_sync_hash(&self, slot: usize, lo: usize, n: usize) -> Result<u64, ModelError> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for layer in 0..LAYERS {
            for buf in [self.cache.k(layer), self.cache.v(layer)] {
                for (off, bytes, _) in self.ring_segments(slot, lo, n) {
                    let mut v = vec![0u8; bytes];
                    buf.download_range(off, &mut v)?;
                    h = v.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
                }
            }
        }
        Ok(h)
    }

    /// Copy the context ring's rows of positions `lo..lo + n` of `slot` into snapshot `snap` of `dk` / `dv` (one buffer per draft layer, each
    /// `[snapshots][WINDOW][kv_heads x head_dim]` bf16): row `i` of the snapshot is position `lo + i`. `n` is at most the window.
    #[allow(clippy::too_many_arguments)] // slot, the positions, both snapshot buffers and which snapshot, the stream
    pub fn save_window(
        &self,
        slot: usize,
        lo: usize,
        n: usize,
        dk: &mut [DevBuf],
        dv: &mut [DevBuf],
        snap: usize,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        let window = self.cache.layout.window;
        assert!(n <= window && dk.len() == LAYERS && dv.len() == LAYERS);
        for (layer, (k, v)) in dk.iter_mut().zip(dv.iter_mut()).enumerate() {
            for (off, bytes, at) in self.ring_segments(slot, lo, n) {
                let dst = snap * window * self.geom.ring_row_bytes() + at;
                k.copy_range_from(dst, self.cache.k(layer), off, bytes, stream)?;
                v.copy_range_from(dst, self.cache.v(layer), off, bytes, stream)?;
            }
        }
        Ok(())
    }

    /// The reverse of [`Draft::save_window`]: put snapshot `snap`'s rows back at positions `lo..lo + n` of `slot`'s ring.
    #[allow(clippy::too_many_arguments)]
    pub fn load_window(
        &mut self,
        slot: usize,
        lo: usize,
        n: usize,
        dk: &[DevBuf],
        dv: &[DevBuf],
        snap: usize,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        let window = self.cache.layout.window;
        assert!(n <= window && dk.len() == LAYERS && dv.len() == LAYERS);
        let segs = self.ring_segments(slot, lo, n);
        for (layer, (k, v)) in dk.iter().zip(dv.iter()).enumerate() {
            let (rk, rv) = self.cache.kv_mut(layer);
            for &(off, bytes, at) in &segs {
                let src = snap * window * self.geom.ring_row_bytes() + at;
                rk.copy_range_from(off, k, src, bytes, stream)?;
                rv.copy_range_from(off, v, src, bytes, stream)?;
            }
        }
        Ok(())
    }

    /// Absorb `n` contiguous tap rows (`taps` is the target's `[rows, 5, 5120]` tap buffer; rows `row0..row0+n`) of
    /// `slot` at absolute positions `pos0..pos0+n` into the slot's context ring.
    #[allow(clippy::too_many_arguments)]
    pub fn absorb(
        &mut self,
        taps: &DevBuf,
        row0: usize,
        n: usize,
        slot: usize,
        pos0: usize,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        self.absorb_batch(taps, &[Absorb { row0, n, slot, pos0 }], stream)
    }

    /// Absorb several sequences' committed tap rows in one pass: each item's rows `row0..row0+n` of `taps` land at
    /// positions `pos0..pos0+n` of its slot's ring. The rows share one fc, one K and one V projection per layer and one
    /// ring write per layer, instead of one set per sequence. Every row goes through row-invariant kernels, so the ring
    /// holds the same bits as absorbing the items one at a time.
    pub fn absorb_batch(&mut self, taps: &DevBuf, items: &[Absorb], stream: &Stream) -> Result<(), ModelError> {
        let total: usize = items.iter().map(|a| a.n).sum();
        if total == 0 {
            return Ok(());
        }
        if total > self.max_ctx_rows {
            return Err(ModelError::Request(format!(
                "absorbing {total} context rows at once; the draft takes {}",
                self.max_ctx_rows
            )));
        }
        if items.iter().any(|a| a.n >= self.cache.layout.cap) {
            return Err(ModelError::Request("one context write must span fewer positions than the ring holds".into()));
        }
        let mut pos: Vec<i32> = Vec::with_capacity(total);
        let mut slots: Vec<i32> = Vec::with_capacity(total);
        for a in items {
            pos.extend((0..a.n).map(|i| (a.pos0 + i) as i32));
            slots.extend(std::iter::repeat_n(a.slot as i32, a.n));
        }
        let n = total;
        stage_absorb_indices(
            &mut self.absorb_stage,
            &mut self.absorb_stage_stream,
            &mut self.ctx_pos,
            &mut self.ctx_slot,
            &pos,
            &slots,
            stream,
        )?;
        // the absorb and propose CUDA graphs: the Qwen4-35B-A3B draft and the LFM3-*-DFlash2 draft (block 16); every
        // other DFlash draft keeps its eager launches
        let max_graph_rows = if self.geom == DraftGeom::LFM3_1_7B { self.block } else { 8 };
        let can_graph = (self.geom == DraftGeom::QWEN4_MOE || self.geom == DraftGeom::LFM3_1_7B)
            && !self.propose_graph_disabled
            && items.len() == 1
            && n <= max_graph_rows
            && graphs_enabled();
        let absorb_key = if can_graph { Some((n, items[0].row0, taps.ptr() as usize, stream.raw() as usize)) } else { None };
        if let Some(key) = absorb_key {
            if let Some(g) = self.absorb_graphs.get(&key) {
                g.launch(stream)?;
                return Ok(());
            }
        }
        let Draft {
            geom,
            fc,
            hidden_norm,
            layers,
            cache,
            fc_in,
            ctx,
            kproj,
            vproj,
            ctx_pos,
            ctx_slot,
            ws,
            pws,
            plans,
            absorb_graphs,
            propose_graph_disabled,
            ..
        } = self;
        let (hidden, fcw) = (geom.hidden, geom.fc_in());
        let lfm3_sm121 = uses_lfm3_sm121_plans(*geom);
        let mut run_absorb = || -> Result<(), ModelError> {
            let mut at = 0usize;
            for a in items.iter().filter(|a| a.n > 0) {
                unsafe {
                    // fc input rows are the tap rows themselves: 5 consecutive hidden-wide taps
                    glue::copy_rows(
                        (taps.ptr() as *const u16).add(a.row0 * fcw) as *const c_void,
                        fcw,
                        (fc_in.ptr() as *mut u16).add(at * fcw) as *mut c_void,
                        fcw,
                        a.n,
                        fcw,
                        stream,
                    )?;
                }
                at += a.n;
            }
            fc.forward(fc_in, ctx, n, ws, pws, plans.fc, lfm3_sm121, stream)?;
            unsafe {
                glue::rmsnorm(cp(ctx), cp(hidden_norm), mp(ctx), n, hidden, geom.eps, stream)?;
            }
            for (l, layer) in layers.iter().enumerate() {
                DraftLinear::forward_pair(
                    &layer.k,
                    kproj,
                    &layer.v,
                    vproj,
                    ctx,
                    n,
                    ws,
                    pws,
                    (plans.kv, plans.kv),
                    lfm3_sm121,
                    stream,
                )?;
                cache.write_ctx_ex(
                    l,
                    kproj,
                    vproj,
                    &layer.k_norm,
                    ctx_pos,
                    ctx_slot,
                    n,
                    geom.eps,
                    geom.rope_theta,
                    geom.rope_neox,
                    stream,
                )?;
            }
            Ok(())
        };
        if let Some(key) = absorb_key.filter(|_| absorb_graphs.len() < MAX_DRAFT_GRAPHS) {
            match Graph::capture(stream, &mut run_absorb) {
                Ok(g) => {
                    g.launch(stream)?;
                    absorb_graphs.insert(key, g);
                }
                Err(CaptureError::Closure(e)) => return Err(e),
                Err(CaptureError::Refused(e)) => {
                    if let Some(fatal) = CaptureError::<ModelError>::Refused(e).fatal() {
                        return Err(gb_cuda::CudaError(fatal.0).into());
                    }
                    *propose_graph_disabled = true;
                    run_absorb()?;
                }
            }
        } else {
            run_absorb()?;
        }
        Ok(())
    }

    /// Absorb `n` context rows whose positions and slots are already on the device: `taps` is bf16 `[n, fc_in]` (the rows' taps side
    /// by side, the fc's input as it is), `positions` and `slots` i32 `[n]`. The same arithmetic as [`Draft::absorb_batch`] (fc,
    /// `hidden_norm`, each layer's K and V into its ring), with no host staging and no sync, so a target's decode graph can capture it.
    /// The rows of one slot must span fewer positions than the ring holds (one call writes each ring entry once at most), and `n` is at
    /// most [`Draft::max_ctx_rows`].
    pub fn absorb_device(
        &mut self,
        taps: &DevBuf,
        positions: &DevBuf,
        slots: &DevBuf,
        n: usize,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        self.absorb_device_fp8(taps, positions, slots, n, false, stream)
    }

    /// [`Draft::absorb_device`] with an optional E4M3 prefill arm for large chunks (`fp8 && n > MAX_DECODE_ROWS` on a
    /// device [`prefill_fp8_ok`] accepts): `fc` and each layer's `k`/`v` EXL3 projection runs
    /// [`Exl3Weights::forward_prefill_pinned_fp8`] instead of the fp16 prefill GEMM. Decode/verify rounds (`n <= 128`),
    /// `fp8 == false`, unsupported devices, and non-EXL3 projections take the exact [`Draft::absorb_device`] path.
    pub fn absorb_device_fp8(
        &mut self,
        taps: &DevBuf,
        positions: &DevBuf,
        slots: &DevBuf,
        n: usize,
        fp8: bool,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        if n == 0 {
            return Ok(());
        }
        if n > self.max_ctx_rows || n >= self.cache.layout.cap {
            return Err(ModelError::Request(format!(
                "absorbing {n} context rows at once; the draft takes {} (ring {})",
                self.max_ctx_rows, self.cache.layout.cap
            )));
        }
        if taps.bytes() < n * self.geom.fc_in() * 2 || positions.bytes() < n * 4 || slots.bytes() < n * 4 {
            return Err(ModelError::Request(format!("absorb_device: buffers shorter than {n} rows")));
        }
        // the LFM3 draft's decode passes absorb 1..=block rows every round: a captured graph turns the ~35 launches
        // (fc, hidden_norm, per layer k/v + the ring write) into one replay. Positions and slots are device arrays the
        // kernels read, so a graph keyed on their addresses (and `n`) replays at any position; inside a target graph
        // capture (which records these launches itself) the body runs eagerly instead of nesting a capture.
        let fp8_prefill = fp8 && n > MAX_DECODE_ROWS && prefill_fp8_ok();
        let can_graph = self.geom == DraftGeom::LFM3_1_7B
            && !fp8_prefill
            && n <= self.block
            && !self.absorb_device_graph_disabled
            && !dflash2::stream_is_capturing(stream)
            && graphs_enabled();
        let key = (n, taps.ptr() as usize, positions.ptr() as usize, slots.ptr() as usize, stream.raw() as usize);
        if can_graph {
            if let Some(g) = self.absorb_device_graphs.get(&key) {
                g.launch(stream)?;
                return Ok(());
            }
        }
        let Draft {
            geom,
            fc,
            hidden_norm,
            layers,
            cache,
            ctx,
            kproj,
            vproj,
            ws,
            pws,
            plans,
            absorb_device_graphs,
            absorb_device_graph_disabled,
            ..
        } = self;
        let lfm3_sm121 = uses_lfm3_sm121_plans(*geom);
        let mut run_absorb_device = || -> Result<(), ModelError> {
            if fp8_prefill {
                fc.forward_prefill_fp8(taps, ctx, n, ws, pws, plans.fc, lfm3_sm121, stream)?;
            } else {
                fc.forward(taps, ctx, n, ws, pws, plans.fc, lfm3_sm121, stream)?;
            }
            unsafe {
                glue::rmsnorm(cp(ctx), cp(hidden_norm), mp(ctx), n, geom.hidden, geom.eps, stream)?;
            }
            for (l, layer) in layers.iter().enumerate() {
                if fp8_prefill {
                    layer.k.forward_prefill_fp8(ctx, kproj, n, ws, pws, plans.kv, lfm3_sm121, stream)?;
                    layer.v.forward_prefill_fp8(ctx, vproj, n, ws, pws, plans.kv, lfm3_sm121, stream)?;
                } else {
                    layer.k.forward(ctx, kproj, n, ws, pws, plans.kv, lfm3_sm121, stream)?;
                    layer.v.forward(ctx, vproj, n, ws, pws, plans.kv, lfm3_sm121, stream)?;
                }
                cache.write_ctx_ex(
                    l,
                    kproj,
                    vproj,
                    &layer.k_norm,
                    positions,
                    slots,
                    n,
                    geom.eps,
                    geom.rope_theta,
                    geom.rope_neox,
                    stream,
                )?;
            }
            Ok(())
        };
        if can_graph && absorb_device_graphs.len() < MAX_DRAFT_GRAPHS {
            match Graph::capture(stream, &mut run_absorb_device) {
                Ok(g) => {
                    g.launch(stream)?;
                    absorb_device_graphs.insert(key, g);
                }
                Err(CaptureError::Closure(e)) => return Err(e),
                Err(CaptureError::Refused(e)) => {
                    if let Some(fatal) = CaptureError::<ModelError>::Refused(e).fatal() {
                        return Err(gb_cuda::CudaError(fatal.0).into());
                    }
                    *absorb_device_graph_disabled = true;
                    run_absorb_device()?;
                }
            }
        } else {
            run_absorb_device()?;
        }
        Ok(())
    }

    /// Bytes of one slot's whole context ring (every layer's K and V, all `cap` positions): what [`Draft::move_slot_ring`] moves.
    pub fn slot_ring_bytes(&self) -> usize {
        LAYERS * 2 * self.cache.layout.cap * self.geom.ring_row_bytes()
    }

    /// Copy `slot`'s whole ring to `arena` at `off` (`to_arena`) or back from it, every layer K then V: a prefix snapshot of a family whose
    /// rings are position-indexed keeps the slot's ring as it stands (the positions `len - cap .. len` of a slot of `len` tokens).
    pub fn move_slot_ring(
        &mut self,
        slot: usize,
        arena: &mut DevBuf,
        off: usize,
        to_arena: bool,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        let per = self.cache.layout.cap * self.geom.ring_row_bytes();
        if slot >= self.slots || arena.bytes() < off + self.slot_ring_bytes() {
            return Err(ModelError::Request(format!("ring move of slot {slot} at {off}: out of range")));
        }
        let mut at = off;
        for layer in 0..LAYERS {
            let (k, v) = self.cache.kv_mut(layer);
            for buf in [k, v] {
                if to_arena {
                    arena.copy_range_from(at, buf, slot * per, per, stream)?;
                } else {
                    buf.copy_range_from(slot * per, arena, at, per, stream)?;
                }
                at += per;
            }
        }
        Ok(())
    }

    /// One draft round for `slot` at position `p` (the anchor token's position; the ring must hold the context
    /// through `p - 1`). Returns the 7 proposed tokens. `embed` and `head` are the TARGET's embedding table and
    /// lm_head (the draft has none of its own).
    #[allow(clippy::too_many_arguments)] // mirrors the kernel inputs one for one
    pub fn propose(
        &mut self,
        embed: &DevBuf,
        head: &Exl3Weights,
        vocab: usize,
        anchor: u32,
        slot: usize,
        p: usize,
        sampling: &gb_sampling::Sampling,
        stream: &Stream,
    ) -> Result<Vec<u32>, ModelError> {
        let want = self.block - 1;
        Ok(self
            .propose_batch(embed, head, vocab, &[DraftReq { anchor, slot, p, sampling, want, coverage: 1.0 }], stream)?
            .swap_remove(0))
    }

    /// One draft round for up to `max_seqs` sequences at once. Their blocks share every weight read (the draft's layers
    /// and the target's lm_head are read once for all of them) and one sync. The kernels are row-invariant and each
    /// block is independent, so a sequence's drafts are the same bits whether it runs alone or in any batch.
    pub fn propose_batch(
        &mut self,
        embed: &DevBuf,
        head: &Exl3Weights,
        vocab: usize,
        reqs: &[DraftReq],
        stream: &Stream,
    ) -> Result<Vec<Vec<u32>>, ModelError> {
        Ok(self.propose_batch_scored(embed, head, vocab, reqs, stream)?.into_iter().map(|p| p.tokens).collect())
    }

    /// Bytes a restricted DFlash2 vocabulary sub-head owns: its packed LM-head strip copy, bf16 logits and EXL3 workspace.
    /// `max_rows` is the draft round's `max_seqs * (block - 1)`, the same row count the allocation uses.
    pub fn restricted_vocab_plan_bytes(
        token_ranges: &[(usize, usize)],
        k: usize,
        n: usize,
        bits: usize,
        hidden: usize,
        max_rows: usize,
    ) -> Result<usize, ModelError> {
        let strips = vocab_strips(token_ranges, n)?;
        let columns: usize = strips.iter().map(|&(lo, hi)| (hi - lo) * 128).sum();
        let weights = k * columns * bits * 2 / 16 + 2 * (k + columns);
        let logits = max_rows * columns * 2;
        let workspace = linear_workspace_bytes(max_rows, hidden, columns, bits);
        Ok(weights + logits + workspace)
    }

    /// Restrict the draft's vocabulary head to the target `head`'s columns of these token-id ranges (each `(first id, end id)`,
    /// widened to whole 128-column strips; overlapping or touching ranges merge; at most 4 remain and at least 64 strips must).
    /// The kept columns are bit-identical to the full head's, so the drafts are the full draft's whenever its choices lie inside
    /// the set. Costs one device-to-device copy of those strips of the head (3.6 ms plus 12 ms of `cudaMalloc` on a GB10; no host
    /// memory is involved) and their memory; returns the bytes added.
    pub fn restrict_vocab(&mut self, head: &Exl3Weights, token_ranges: &[(usize, usize)]) -> Result<usize, ModelError> {
        let t0 = std::time::Instant::now();
        let max_rows = self.max_seqs * (self.block - 1);
        let strips = vocab_strips(token_ranges, head.n)?;
        let (w, strip_times) = head.select_strips_timed(&strips)?;
        let ranges: Vec<(usize, usize)> = strips.iter().map(|&(lo, hi)| (lo * 128, (hi - lo) * 128)).collect();
        let t1 = std::time::Instant::now();
        let logits = DevBuf::zeroed(max_rows * w.n * 2)?;
        let ws = DevBuf::zeroed(linear_workspace_bytes(max_rows, self.geom.hidden, w.n, w.bits))?;
        let bytes = w.weight_bytes() + logits.bytes() + ws.bytes();
        let planned = Self::restricted_vocab_plan_bytes(token_ranges, head.k, head.n, head.bits, self.geom.hidden, max_rows)?;
        if bytes != planned {
            return Err(ModelError::Config(format!(
                "the restricted draft sub-head plan and allocation disagree: planned {planned} bytes, allocated {bytes}"
            )));
        }
        self.propose_graphs.clear();
        self.sub = Some(SubHead { w, ranges, logits, ws });
        self.restrict_times =
            Some(RestrictTimes { strips: strip_times, buffers: t1.elapsed().as_secs_f64(), total: t0.elapsed().as_secs_f64() });
        Ok(bytes)
    }

    /// Capture every round's selector lattice into [`Picked::lattice`] (what draft trees are searched over). Allocates the edge buffer now,
    /// so a server that calls it before its memory plan has the 114 KB counted (the plan measures what is free after it).
    pub fn enable_lattice(&mut self) -> Result<(), ModelError> {
        if self.edge.is_none() {
            self.edge = Some(DevBuf::zeroed(self.max_seqs * (self.block - 1) * SELECTOR_TOP_K * SELECTOR_TOP_K * 4)?);
        }
        self.capture_lattice = true;
        Ok(())
    }

    /// Where the last [`Self::restrict_vocab`] spent its time, or None when the draft has not been restricted.
    pub fn restrict_times(&self) -> Option<&RestrictTimes> {
        self.restrict_times.as_ref()
    }

    /// Back to the full vocabulary.
    pub fn use_full_vocab(&mut self) {
        self.propose_graphs.clear();
        self.sub = None;
        self.perm_sub = None;
        self.adaptive_min = None;
    }

    /// With a restricted vocabulary, run the restricted head only in rounds where every sequence has at least `min_in_set` of its
    /// last [`COVERAGE_WINDOW`] tokens inside the set, and the full head otherwise: the restricted head saves 2.5-4 ms a round on
    /// English and code (which live inside the set) and loses a quarter of the acceptance on text that does not (Chinese, Russian,
    /// Arabic), which the full head keeps. `None` runs the restricted head every round.
    pub fn set_adaptive(&mut self, min_in_set: Option<f32>) {
        self.adaptive_min = min_in_set;
    }

    /// Share of `ids` (a sequence's recent tokens) inside the restricted vocabulary; 1.0 when nothing is restricted.
    /// With a pack-bundled [`PermSubHead`] (`sub_lm_head`) this is an O(`ids.len()`) bitmap lookup over the
    /// sub-head's token-id set.
    pub fn coverage(&self, ids: &[u32]) -> f32 {
        if let Some(s) = &self.sub {
            return coverage_of(&s.ranges, ids);
        }
        if let Some(ps) = &self.perm_sub {
            return coverage_bitmap(&ps.bitmap, ids);
        }
        1.0
    }

    /// Token-id ranges the draft head covers, `(first id, length)`, or None for the full vocabulary.
    pub fn vocab_ranges(&self) -> Option<&[(usize, usize)]> {
        self.sub.as_ref().map(|s| s.ranges.as_slice())
    }

    /// [`Draft::propose_batch`] with the draft's own confidence in each pick (see [`Picked`]).
    pub fn propose_batch_scored(
        &mut self,
        embed: &DevBuf,
        head: &Exl3Weights,
        vocab: usize,
        reqs: &[DraftReq],
        stream: &Stream,
    ) -> Result<Vec<Picked>, ModelError> {
        self.propose_batch_scored_from(BlockInput::Embed(embed), head, vocab, reqs, stream)
    }

    /// [`Draft::propose_batch_scored`] whose block rows the caller has already embedded: `rows` is bf16 `[reqs.len() * block, hidden]`,
    /// each sequence's anchor row then its `block - 1` mask rows, as the target embeds its inputs (Inkling-2-Mini's draft reads
    /// `embed_norm(embed(ids))`, the target's own input embedding). The rows must be on `stream` before this call.
    pub fn propose_batch_scored_rows(
        &mut self,
        rows: &DevBuf,
        head: &Exl3Weights,
        vocab: usize,
        reqs: &[DraftReq],
        stream: &Stream,
    ) -> Result<Vec<Picked>, ModelError> {
        if rows.bytes() < reqs.len() * self.block * self.geom.hidden * 2 {
            return Err(ModelError::Request(format!(
                "{} block rows for {} sequences",
                rows.bytes() / (self.geom.hidden * 2),
                reqs.len()
            )));
        }
        self.propose_batch_scored_from(BlockInput::Rows(rows), head, vocab, reqs, stream)
    }

    fn propose_batch_scored_from(
        &mut self,
        input: BlockInput<'_>,
        head: &Exl3Weights,
        vocab: usize,
        reqs: &[DraftReq],
        stream: &Stream,
    ) -> Result<Vec<Picked>, ModelError> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > self.max_seqs {
            return Err(ModelError::Request(format!("a draft round of {n} sequences; the draft takes {}", self.max_seqs)));
        }
        let block = self.block;
        // the first `want` picks of each sequence: its rows 1..=want go through the head and the walk, packed one sequence after
        // another (the block's own 8 rows are all needed by the layers, but row 0 and the rows past `want` are not by the head)
        let wants: Vec<usize> = reqs.iter().map(|r| r.want.clamp(1, block - 1)).collect();
        let mut row_off = [0i32; MAX_DRAFT_SEQS + 1];
        for (s, &w) in wants.iter().enumerate() {
            row_off[s + 1] = row_off[s] + w as i32;
        }
        bind_stage_stream(&mut self.propose_stage_stream, stream);
        if self.propose_stage.queued() != 0 || self.upload_pending {
            // An earlier error may have skipped the round's final sync; retire those buffers before their reuse.
            self.propose_stage.sync(stream)?;
            self.upload_pending = false;
        }
        if let Some(ref ub) = self.upload {
            // Pinned upload block: write every input in place, then queue all seven DMAs on the stream async. Nothing is
            // allocated and no pageable source is staged through the driver.
            let at = self.upload_at;
            let nb = n * block;
            // Marked before the DMAs: an error mid-batch still leaves the guard to sync before the pinned block is reused/freed.
            self.upload_pending = true;
            unsafe {
                let ids = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.ids) as *mut i32, nb);
                let pos = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.pos) as *mut i32, nb);
                let anchors = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.anchor) as *mut i32, n);
                let slots = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.slot) as *mut i32, n);
                let ps = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.p) as *mut i32, n);
                let walks = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.walk) as *mut WalkSampling, n);
                let roff = std::slice::from_raw_parts_mut(ub.host_ptr_at(at.row_off) as *mut i32, n + 1);
                for (i, r) in reqs.iter().enumerate() {
                    let base = i * block;
                    ids[base] = r.anchor as i32;
                    ids[base + 1..base + block].fill(self.geom.mask_token);
                    for j in 0..block {
                        pos[base + j] = (r.p + j) as i32;
                    }
                    anchors[i] = r.anchor as i32;
                    slots[i] = r.slot as i32;
                    ps[i] = r.p as i32;
                    // the target samples draft i (absolute position p + 1 + i) with its keyed sampler; the walk uses the same draw
                    walks[i] = WalkSampling {
                        seed: r.sampling.seed,
                        first_position: r.p as u64 + 1,
                        temperature: r.sampling.temperature,
                        top_p: r.sampling.top_p,
                        min_p: r.sampling.min_p,
                        keyed: (r.sampling.temperature > 0.0) as u32,
                        pad: 0,
                    };
                }
                roff.copy_from_slice(&row_off[..n + 1]);
                stream.memcpy_h2d_async(self.ids.ptr(), ub.host_ptr_at(at.ids), nb * 4)?;
                stream.memcpy_h2d_async(self.pos.ptr(), ub.host_ptr_at(at.pos), nb * 4)?;
                stream.memcpy_h2d_async(self.anchor.ptr(), ub.host_ptr_at(at.anchor), n * 4)?;
                stream.memcpy_h2d_async(self.slot_a.ptr(), ub.host_ptr_at(at.slot), n * 4)?;
                stream.memcpy_h2d_async(self.p_a.ptr(), ub.host_ptr_at(at.p), n * 4)?;
                stream.memcpy_h2d_async(self.walk.ptr(), ub.host_ptr_at(at.walk), n * std::mem::size_of::<WalkSampling>())?;
                stream.memcpy_h2d_async(self.row_off.ptr(), ub.host_ptr_at(at.row_off), (n + 1) * 4)?;
            }
        } else {
            let mut ids: Vec<i32> = Vec::with_capacity(n * block);
            let mut pos: Vec<i32> = Vec::with_capacity(n * block);
            for r in reqs {
                ids.push(r.anchor as i32);
                ids.extend(std::iter::repeat_n(self.geom.mask_token, block - 1));
                pos.extend((0..block).map(|i| (r.p + i) as i32));
            }
            let anchors: Vec<i32> = reqs.iter().map(|r| r.anchor as i32).collect();
            let slots: Vec<i32> = reqs.iter().map(|r| r.slot as i32).collect();
            let ps: Vec<i32> = reqs.iter().map(|r| r.p as i32).collect();
            let walks: Vec<WalkSampling> = reqs
                .iter()
                .map(|r| WalkSampling {
                    seed: r.sampling.seed,
                    first_position: r.p as u64 + 1,
                    temperature: r.sampling.temperature,
                    top_p: r.sampling.top_p,
                    min_p: r.sampling.min_p,
                    keyed: (r.sampling.temperature > 0.0) as u32,
                    pad: 0,
                })
                .collect();
            self.propose_stage.upload(&mut self.ids, &ids, stream)?;
            self.propose_stage.upload(&mut self.pos, &pos, stream)?;
            self.propose_stage.upload(&mut self.anchor, &anchors, stream)?;
            self.propose_stage.upload(&mut self.slot_a, &slots, stream)?;
            self.propose_stage.upload(&mut self.p_a, &ps, stream)?;
            self.propose_stage.upload(&mut self.walk, &walks, stream)?;
            let row_off = row_off[..n + 1].to_vec();
            self.propose_stage.upload(&mut self.row_off, &row_off, stream)?;
        }
        // the restricted head runs when there is one and, if it is adaptive, when every sequence is writing text it can reach.
        // A caller-set `restrict_vocab` strip head takes precedence over the pack-bundled permuted sub-head.
        let adaptive_ok = self.adaptive_min.is_none_or(|min| reqs.iter().all(|r| r.coverage >= min));
        let use_strip = self.sub.is_some() && adaptive_ok;
        let use_perm = self.sub.is_none() && self.perm_sub.is_some() && adaptive_ok;
        let use_sub = use_strip || use_perm;
        let capture = self.capture_lattice;
        if capture && self.edge.is_none() {
            self.edge = Some(DevBuf::zeroed(self.max_seqs * (self.block - 1) * SELECTOR_TOP_K * SELECTOR_TOP_K * 4)?);
            self.propose_graphs.clear();
        }
        let nd = row_off[n] as usize;
        self.head_rounds[use_sub as usize] += 1;

        let head_ptr = if !use_sub {
            self.own_head.as_ref().map_or(head.buffers()[0].1.ptr() as usize, |oh| oh.buffers()[0].1.ptr() as usize)
        } else {
            head.buffers()[0].1.ptr() as usize
        };
        let graph_key = DraftGraphKey {
            wants: wants.clone(),
            use_sub,
            capture,
            input_ptr: match input {
                BlockInput::Embed(e) => e.ptr() as usize,
                BlockInput::Rows(r) => r.ptr() as usize,
            },
            head_ptr,
            stream_raw: stream.raw() as usize,
        };
        // CUDA graph capture of the draft round: the Qwen4-35B-A3B draft and the LFM3-*-DFlash2 draft (block 16). The
        // body reads every per-round scalar (positions, slots, context length, row offsets) from device buffers, so one
        // graph replays from the first decode position to the end of the trained context.
        let can_graph = (self.geom == DraftGeom::QWEN4_MOE || self.geom == DraftGeom::LFM3_1_7B)
            && !self.propose_graph_disabled
            && graphs_enabled();
        let replayed = if can_graph {
            if let Some(g) = self.propose_graphs.get(&graph_key) {
                g.launch(stream)?;
                true
            } else {
                false
            }
        } else {
            false
        };

        if !replayed {
            let Draft {
                geom,
                layers,
                norm,
                own_head,
                sel_proj,
                pred,
                succ,
                cache,
                ws,
                pws,
                plans,
                attn_ws,
                x,
                x2,
                h,
                y,
                o,
                dynv,
                qb,
                kb,
                vb,
                q2,
                k2,
                att,
                g,
                u,
                sw,
                sw_xh,
                sel,
                logits,
                top_ids,
                top_vals,
                top_ws,
                gate,
                ids: ids_d,
                pos: pos_d,
                anchor: anchor_d,
                slot_a,
                p_a,
                out_tokens,
                conf,
                margin,
                walk,
                row_off: row_off_d,
                sub,
                perm_sub,
                edge,
                propose_graphs,
                propose_graph_disabled,
                grouped_qkv,
                grouped_gate_up,
                ..
            } = self;
            let rows = n * block;
            let (hidden, eps) = (geom.hidden, geom.eps);
            let lfm3_sm121 = uses_lfm3_sm121_plans(*geom);
            let lfm3_small = *geom == DraftGeom::LFM3_1_7B && rows <= 16;
            let prep = geom.attn_prep();
            // a block's rows are at most 128 (`max_seqs`), so an EXL3 projection takes the decode kernels and never reads the prefill scratch
            let mut run_body = || -> Result<(), ModelError> {
                match input {
                    BlockInput::Embed(embed) => unsafe {
                        glue::embed(cp(embed), cp(ids_d), mp(x), rows, hidden, vocab, stream)?;
                    },
                    BlockInput::Rows(r) => x.copy_from(r, rows * hidden * 2, stream)?,
                }
                for (l, layer) in layers.iter().enumerate() {
                    // Step 0: read `x`, write `x2`.
                    unsafe {
                        glue::rmsnorm(cp(x), cp(&layer.input_norm), mp(h), rows, hidden, eps, stream)?;
                    }
                    small_linear_rows(h, &layer.attn_conv.proj, dynv, rows, hidden, 4 * (hidden / CONV_GROUP), stream)?;
                    dflash2::dynconv(h, dynv, &layer.attn_conv.base, 0, n, block, hidden, CONV_GROUP, None, y, stream)?;
                    if *grouped_qkv && rows <= exl3_split::BATCH_MAX_ROWS {
                        // the LFM3 draft's q/k/v in one call: one batched input rotation and output finish for the
                        // three projections instead of three separate launches per layer
                        let (q, k, v) = match (&layer.q, &layer.k, &layer.v) {
                            (DraftLinear::Exl3(q), DraftLinear::Exl3(k), DraftLinear::Exl3(v)) => (q, k, v),
                            _ => unreachable!("grouped_qkv is resolved from the loaded layers"),
                        };
                        let yv: &DevBuf = y;
                        let wsv: &DevBuf = ws;
                        exl3_split::forward_batch(
                            &[q, k, v],
                            &[yv, yv, yv],
                            &mut [&mut *qb, &mut *kb, &mut *vb],
                            rows,
                            Dtype::BF16,
                            Dtype::BF16,
                            true,
                            wsv,
                            stream,
                        )
                        .map_err(ModelError::Cuda)?;
                    } else if *grouped_qkv {
                        // same default decode plan as forward_batch: a batched round (> 16 rows) is the grouped
                        // round's bits row for row
                        layer.q.forward_default(y, qb, rows, ws, pws, stream)?;
                        layer.k.forward_default(y, kb, rows, ws, pws, stream)?;
                        layer.v.forward_default(y, vb, rows, ws, pws, stream)?;
                    } else {
                        layer.q.forward(y, qb, rows, ws, pws, plans.q, lfm3_sm121, stream)?;
                        DraftLinear::forward_pair(
                            &layer.k,
                            kb,
                            &layer.v,
                            vb,
                            y,
                            rows,
                            ws,
                            pws,
                            (plans.kv, plans.kv),
                            lfm3_sm121,
                            stream,
                        )?;
                    }
                    unsafe {
                        if geom.rope_neox {
                            glue::attn_prep(
                                &prep,
                                cp(qb),
                                cp(kb),
                                cp(pos_d),
                                cp(&layer.q_norm),
                                cp(&layer.k_norm),
                                mp(q2),
                                std::ptr::null_mut(),
                                mp(k2),
                                rows,
                                stream,
                            )?;
                        } else {
                            dflash2::qk_prep(
                                qb,
                                kb,
                                pos_d,
                                &layer.q_norm,
                                &layer.k_norm,
                                q2,
                                k2,
                                rows,
                                geom.q_heads,
                                geom.kv_heads,
                                geom.eps,
                                geom.rope_theta,
                                false,
                                stream,
                            )?;
                        }
                    }
                    dflash2::attn_vis(
                        q2,
                        k2,
                        vb,
                        cache.k(l),
                        cache.v(l),
                        slot_a,
                        p_a,
                        n,
                        geom.q_heads,
                        geom.kv_heads,
                        cache.layout.cap,
                        cache.layout.window,
                        block,
                        geom.block_causal,
                        attn_ws,
                        att,
                        stream,
                    )?;
                    layer.o.forward(att, o, rows, ws, pws, plans.o, lfm3_sm121, stream)?;
                    dflash2::dynconv(o, dynv, &layer.attn_conv.base, 1, n, block, hidden, CONV_GROUP, Some(x), x2, stream)?;
                    // Step 1: read `x2`, write `x`. Every layer returns to `x` with zero pointer swaps.
                    unsafe {
                        glue::rmsnorm(cp(x2), cp(&layer.post_norm), mp(h), rows, hidden, eps, stream)?;
                    }
                    small_linear_rows(h, &layer.mlp_conv.proj, dynv, rows, hidden, 4 * (hidden / CONV_GROUP), stream)?;
                    dflash2::dynconv(h, dynv, &layer.mlp_conv.base, 0, n, block, hidden, CONV_GROUP, None, y, stream)?;
                    if *grouped_gate_up && rows <= exl3_split::BATCH_MAX_ROWS {
                        // the LFM3 draft's MLP gate/up in one call: one batched input rotation and one 96-CTA decode
                        // launch (plan (1, 8) stores both outputs itself; two 48-CTA launches and two rotations before)
                        let (gate, up) = match (&layer.gate, &layer.up) {
                            (DraftLinear::Exl3(g), DraftLinear::Exl3(u)) => (g, u),
                            _ => unreachable!("grouped_gate_up is resolved from the loaded layers"),
                        };
                        let yv: &DevBuf = y;
                        exl3_split::forward_batch_plan(
                            &[gate, up],
                            &[yv, yv],
                            &mut [&mut *g, &mut *u],
                            rows,
                            1,
                            8,
                            &mut *ws,
                            stream,
                        )
                        .map_err(ModelError::Cuda)?;
                    } else {
                        DraftLinear::forward_pair(
                            &layer.gate,
                            g,
                            &layer.up,
                            u,
                            y,
                            rows,
                            ws,
                            pws,
                            (plans.gate_up, plans.gate_up),
                            lfm3_sm121,
                            stream,
                        )?;
                    }
                    let mut down_fused = false;
                    if lfm3_small && lfm3_sm121 {
                        if let DraftLinear::Exl3(w) = &layer.down {
                            if w.k2 % 2 == 0 && w.k % 128 == 0 && sw_xh.bytes() >= rows * w.k * 2 {
                                if let Some((sk, wk)) = lfm3_draft_sm121_plan(w.k, w.n) {
                                    if ws.bytes() >= w.workspace_bytes_plan(rows, sk) {
                                        // one SwiGLU + rotate-in launch instead of glue::swiglu + EXL3's separate
                                        // rot_in_kernel (the down projection at 16 rows with sk = 2 does not take the
                                        // inline rotation), then the same decode kernel on the rotated input
                                        dflash2::silu_mul_rot_in(g, u, w.suh_buf(), sw_xh, rows, w.k, stream)?;
                                        w.forward_plan_prerotated(sw_xh, o, rows, sk, wk, ws, stream)?;
                                        down_fused = true;
                                    }
                                }
                            }
                        }
                    }
                    if !down_fused {
                        unsafe {
                            glue::swiglu(cp(g), cp(u), mp(sw), rows * geom.intermediate, stream)?;
                        }
                        layer.down.forward(sw, o, rows, ws, pws, plans.down, lfm3_sm121, stream)?;
                    }
                    dflash2::dynconv(o, dynv, &layer.mlp_conv.base, 1, n, block, hidden, CONV_GROUP, Some(x2), x, stream)?;
                }
                unsafe {
                    glue::rmsnorm(cp(x), cp(norm), mp(h), rows, hidden, eps, stream)?;
                    let mut at = 0usize;
                    for (s, &want) in wants.iter().enumerate() {
                        glue::copy_rows(
                            (h.ptr() as *const u16).add((s * block + 1) * hidden) as *const c_void,
                            hidden,
                            (sel.ptr() as *mut u16).add(at * hidden) as *mut c_void,
                            hidden,
                            want,
                            hidden,
                            stream,
                        )?;
                        at += want;
                    }
                }
                match (sub.as_mut().filter(|_| use_sub), perm_sub.as_mut().filter(|_| use_perm)) {
                    (Some(sub), _) => {
                        sub.w.forward(sel, &mut sub.logits, nd, Dtype::BF16, Dtype::BF16, &mut sub.ws, stream)?;
                        unsafe {
                            glue::topk(
                                cp(&sub.logits),
                                nd,
                                sub.w.n,
                                SELECTOR_TOP_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        }
                        dflash2::remap_ids(top_ids, nd * SELECTOR_TOP_K, &sub.ranges, stream)?;
                    }
                    (None, Some(ps)) => {
                        // the pack-bundled frequency/BPE-indexed sub-head: its EXL3 head over the kept columns on the
                        // (1, 4) plan (K=4: 0.075 ms at 16K / 0.158 ms at 32K columns), top-k over its compact columns,
                        // then the 1 us LUT remap back to the original 128K token ids
                        ps.weights.forward_plan(sel, logits, nd, 1, 4, ws, stream).map_err(ModelError::Cuda)?;
                        unsafe {
                            glue::topk(
                                cp(logits),
                                nd,
                                ps.sub_vocab,
                                SELECTOR_TOP_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        }
                        dflash2::remap_ids_lut(top_ids, &ps.ids_dev, nd * SELECTOR_TOP_K, ps.sub_vocab, stream)?;
                    }
                    (None, None) if geom.head_valid > 0 => {
                        // a head stored wider than the sampled vocabulary: the top-k reads its first `head_valid` columns only
                        let own = own_head.is_some();
                        let head = own_head.as_ref().unwrap_or(head);
                        draft_head_logits(head, own, sel, logits, nd, ws, lfm3_sm121, *geom, stream)?;
                        unsafe {
                            glue::topk_valid(
                                cp(logits),
                                nd,
                                head.n,
                                geom.head_valid,
                                SELECTOR_TOP_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        }
                    }
                    (None, None) => {
                        let own = own_head.is_some();
                        let head = own_head.as_ref().unwrap_or(head);
                        draft_head_logits(head, own, sel, logits, nd, ws, lfm3_sm121, *geom, stream)?;
                        unsafe {
                            glue::topk(
                                cp(logits),
                                nd,
                                vocab,
                                SELECTOR_TOP_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        }
                    }
                }
                small_linear_rows(sel, sel_proj, gate, nd, hidden, SELECTOR_RANK, stream)?;
                dflash2::selector_walk_ragged_cap(
                    anchor_d,
                    top_ids,
                    top_vals,
                    gate,
                    GateDtype::Bf16,
                    pred,
                    succ,
                    n,
                    nd,
                    SELECTOR_TOP_K,
                    SELECTOR_RANK,
                    out_tokens,
                    Some(walk),
                    row_off_d,
                    geom.select_softcap,
                    Some(conf),
                    Some(margin),
                    stream,
                )?;
                if capture {
                    let edge = edge.as_mut().expect("allocated above");
                    dflash2::selector_edges(
                        anchor_d,
                        top_ids,
                        gate,
                        GateDtype::Bf16,
                        pred,
                        succ,
                        n,
                        nd,
                        SELECTOR_TOP_K,
                        SELECTOR_RANK,
                        row_off_d,
                        edge,
                        stream,
                    )?;
                }
                Ok(())
            };
            if can_graph && propose_graphs.len() < MAX_DRAFT_GRAPHS {
                match Graph::capture(stream, &mut run_body) {
                    Ok(g) => {
                        g.launch(stream)?;
                        propose_graphs.insert(graph_key, g);
                    }
                    Err(CaptureError::Closure(e)) => return Err(e),
                    Err(CaptureError::Refused(e)) => {
                        if let Some(fatal) = CaptureError::<ModelError>::Refused(e).fatal() {
                            return Err(gb_cuda::CudaError(fatal.0).into());
                        }
                        *propose_graph_disabled = true;
                        run_body()?;
                    }
                }
            } else {
                run_body()?;
            }
        }
        let k = SELECTOR_TOP_K;
        let (t, c, m, lat) = if let Some(ref rb) = self.readback {
            // One async D2H batch into the pinned readback block: the walk's tokens/conf/margin plus, when the lattice
            // is captured, top_ids/top_vals/edge, all before the round's single sync (no pageable bounce, no extra syncs).
            let b = nd * 4;
            let kb = nd * k * 4;
            unsafe {
                stream.memcpy_d2h_async(rb.host_ptr_at(0), self.out_tokens.ptr().cast_const(), b)?;
                stream.memcpy_d2h_async(rb.host_ptr_at(b), self.conf.ptr().cast_const(), b)?;
                stream.memcpy_d2h_async(rb.host_ptr_at(2 * b), self.margin.ptr().cast_const(), b)?;
                if capture {
                    stream.memcpy_d2h_async(rb.host_ptr_at(3 * b), self.top_ids.ptr().cast_const(), kb)?;
                    stream.memcpy_d2h_async(rb.host_ptr_at(3 * b + kb), self.top_vals.ptr().cast_const(), kb)?;
                    stream.memcpy_d2h_async(
                        rb.host_ptr_at(3 * b + 2 * kb),
                        self.edge.as_ref().expect("allocated above").ptr().cast_const(),
                        nd * k * k * 4,
                    )?;
                }
            }
            self.propose_stage.sync(stream)?;
            self.upload_pending = false;
            let mut t = vec![0i32; nd];
            let mut c = vec![0f32; nd];
            let mut m = vec![0f32; nd];
            let lat = if capture {
                let mut ids = vec![0i32; nd * k];
                let mut vals = vec![0f32; nd * k];
                let mut ed = vec![0f32; nd * k * k];
                unsafe {
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(0) as *const i32, t.as_mut_ptr(), nd);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(b) as *const f32, c.as_mut_ptr(), nd);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(2 * b) as *const f32, m.as_mut_ptr(), nd);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(3 * b) as *const i32, ids.as_mut_ptr(), nd * k);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(3 * b + kb) as *const f32, vals.as_mut_ptr(), nd * k);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(3 * b + 2 * kb) as *const f32, ed.as_mut_ptr(), nd * k * k);
                }
                Some((ids, vals, ed))
            } else {
                unsafe {
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(0) as *const i32, t.as_mut_ptr(), nd);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(b) as *const f32, c.as_mut_ptr(), nd);
                    std::ptr::copy_nonoverlapping(rb.host_ptr_at(2 * b) as *const f32, m.as_mut_ptr(), nd);
                }
                None
            };
            (t, c, m, lat)
        } else {
            self.propose_stage.sync(stream)?;
            self.upload_pending = false;
            let mut t = vec![0i32; nd];
            let mut c = vec![0f32; nd];
            let mut m = vec![0f32; nd];
            self.out_tokens.download(&mut t)?;
            self.conf.download(&mut c)?;
            self.margin.download(&mut m)?;
            let lat = if capture {
                let mut ids = vec![0i32; nd * k];
                self.top_ids.download(&mut ids)?;
                let mut vals = vec![0f32; nd * k];
                self.top_vals.download(&mut vals)?;
                let mut ed = vec![0f32; nd * k * k];
                self.edge.as_ref().expect("allocated above").download(&mut ed)?;
                Some((ids, vals, ed))
            } else {
                None
            };
            (t, c, m, lat)
        };
        Ok((0..n)
            .map(|s| {
                let (a, b) = (row_off[s] as usize, row_off[s + 1] as usize);
                let k = SELECTOR_TOP_K;
                let lattice = lat.as_ref().map(|(ids, vals, ed)| Lattice {
                    rows: b - a,
                    k,
                    ids: ids[a * k..b * k].iter().map(|&x| x as u32).collect(),
                    unary: vals[a * k..b * k].to_vec(),
                    edge: ed[a * k * k..b * k * k].to_vec(),
                    restricted_head: use_sub,
                });
                Picked {
                    tokens: t[a..b].iter().map(|&x| x as u32).collect(),
                    score: c[a..b].to_vec(),
                    margin: m[a..b].to_vec(),
                    lattice,
                }
            })
            .collect())
    }
}

// ------------------------------------------------------------------------------------------------------------- structural check

/// The mismatches of a DFlash2 draft's `config.json` against geometry `g` (empty: it matches). Every field the kernels or the loader
/// depend on is compared; a missing one is a mismatch.
pub fn config_mismatches(cfg: &serde_json::Value, g: &DraftGeom) -> Vec<String> {
    let num = |path: &[&str]| -> Option<f64> {
        let mut v = cfg;
        for k in path {
            v = v.get(*k)?;
        }
        v.as_f64()
    };
    let mut bad: Vec<String> = Vec::new();
    let mut want = |name: &str, paths: &[&[&str]], expect: f64| {
        // (relative 1e-6: an epsilon of 1e-5 read as f32 and widened is not 1e-5 to the last bit)
        match paths.iter().find_map(|p| num(p)) {
            Some(x) if (x - expect).abs() <= expect.abs() * 1e-6 => {}
            got => bad.push(format!("{name} {} (expected {expect})", got.map_or("missing".to_string(), |x| x.to_string()))),
        }
    };
    want("hidden_size", &[&["hidden_size"]], g.hidden as f64);
    want("intermediate_size", &[&["intermediate_size"]], g.intermediate as f64);
    want("num_hidden_layers", &[&["num_hidden_layers"]], LAYERS as f64);
    want("num_attention_heads", &[&["num_attention_heads"]], g.q_heads as f64);
    want("num_key_value_heads", &[&["num_key_value_heads"]], g.kv_heads as f64);
    want("head_dim", &[&["head_dim"]], HEAD_DIM as f64);
    // the published configs say `rms_norm_eps`; the LiquidAI LFM3 drafter says `norm_eps`
    want("rms_norm_eps", &[&["rms_norm_eps"], &["norm_eps"]], g.eps as f64);
    want("rope_theta", &[&["rope_parameters", "rope_theta"], &["rope_theta"]], g.rope_theta);
    if let Some(window) = g.sliding_window {
        want("sliding_window", &[&["sliding_window"]], window as f64);
    }
    want("vocab_size", &[&["vocab_size"]], g.vocab as f64);
    // the DFlash2 block fields are under `dflash_config.*` in the Qwen/GLM/Inkling drafts and at the top level in the
    // LiquidAI LFM3 config
    want("block_size", &[&["dflash_config", "block_size"], &["block_size"]], g.block_size as f64);
    want("conv_group_size", &[&["dflash_config", "conv_group_size"], &["conv_group_size"]], CONV_GROUP as f64);
    want("conv_kernel_size", &[&["dflash_config", "conv_kernel_size"], &["conv_kernel_size"]], 2.0);
    want("selector_rank", &[&["dflash_config", "selector_rank"], &["selector_rank"]], SELECTOR_RANK as f64);
    want("selector_top_k", &[&["dflash_config", "selector_top_k"], &["selector_top_k"]], SELECTOR_TOP_K as f64);
    // `mask_token_id` is a runtime contract constant for LFM3 (omitted from its config): absent defaults to `g.mask_token`
    let mask_paths: &[&[&str]] = &[&["dflash_config", "mask_token_id"], &["mask_token_id"]];
    if let Some(got) = mask_paths.iter().find_map(|p| num(p)) {
        let expect = g.mask_token as f64;
        if (got - expect).abs() > expect.abs() * 1e-6 {
            bad.push(format!("mask_token_id {got} (expected {expect})"));
        }
    }
    let arch = cfg.get("architectures").and_then(|a| a.get(0)).and_then(serde_json::Value::as_str);
    if arch != Some(g.arch) {
        bad.push(format!("architecture {arch:?} (expected {:?})", g.arch));
    }
    // the LiquidAI LFM3 drafter omits `is_causal` (the config's default is a causal block; accepted for DFlash2DraftLfm3)
    let is_causal = cfg.get("is_causal").and_then(serde_json::Value::as_bool);
    if is_causal.is_some() || g.arch != "DFlash2DraftLfm3" {
        if is_causal != Some(g.config_causal) {
            bad.push(format!("is_causal {:?} (expected {})", cfg.get("is_causal"), g.config_causal));
        }
    }
    let taps: Option<Vec<usize>> = cfg
        .get("dflash_config")
        .and_then(|d| d.get("target_layer_ids"))
        .or_else(|| cfg.get("target_layer_ids"))
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_u64).map(|x| x as usize).collect());
    if taps.as_deref() != Some(g.taps()) {
        bad.push(format!("target_layer_ids {taps:?} (expected {:?})", g.taps()));
    }
    // `rope_is_neox_style`: absent means the rotate-half default (every older geometry); LFM3 declares `false` (interleaved)
    let neox = cfg.get("rope_is_neox_style").and_then(serde_json::Value::as_bool);
    if !(neox == Some(g.rope_neox) || (neox.is_none() && g.rope_neox)) {
        bad.push(format!("rope_is_neox_style {neox:?} (expected {})", g.rope_neox));
    }
    let rope = cfg.get("rope_parameters").and_then(|r| r.get("rope_type")).and_then(serde_json::Value::as_str);
    if rope.is_some_and(|t| t != "default") {
        bad.push(format!("rope_type {rope:?} (expected \"default\")"));
    }
    bad
}

/// The mismatches of a DFlash2 draft pack's tensors against geometry `g` (empty: every tensor the loader reads is there with its shape and
/// a dtype it takes). A projection is an EXL3 group of the right `K x N` (the pack scan has already refused any group whose width or
/// codebook the kernels do not take) or its bf16 weight `[N, K]`; the norms are bf16; the conv and selector tensors fp16 or bf16; the
/// codebooks are named with or without `.weight`.
pub fn tensor_mismatches(pack: &Pack, g: &DraftGeom) -> Vec<String> {
    let mut bad: Vec<String> = Vec::new();
    let plain = |name: &str, dtypes: &[&str], shape: &[usize], bad: &mut Vec<String>| match pack.ck.plain.get(name) {
        Some(e) if !dtypes.contains(&e.dtype.as_str()) => {
            bad.push(format!("{name}: dtype {} (expected {})", e.dtype, dtypes.join(" or ")))
        }
        Some(e) if e.shape != shape => bad.push(format!("{name}: shape {:?} (expected {shape:?})", e.shape)),
        Some(_) => {}
        None => bad.push(format!("{name}: missing")),
    };
    // Name aliases tried in order: the canonical DFlash2 name first, then the LiquidAI LFM3 drafter's name.
    let plain_any = |names: &[&str], dtypes: &[&str], shape: &[usize], bad: &mut Vec<String>| match names
        .iter()
        .find_map(|n| pack.ck.plain.get(*n).map(|_| *n))
    {
        Some(name) => plain(name, dtypes, shape, bad),
        None => bad.push(format!("{}.weight: missing", names[0].strip_suffix(".weight").unwrap_or(names[0]))),
    };
    let linear = |names: &[&str], k: usize, n: usize, bad: &mut Vec<String>| {
        if let Some((name, gr)) = names.iter().find_map(|name| pack.ck.groups.get(*name).map(|gr| (*name, gr))) {
            if (gr.k, gr.n) != (k, n) {
                bad.push(format!("{name}: EXL3 group K={} N={} (expected K={k} N={n})", gr.k, gr.n));
            }
            return;
        }
        if let Some(plain_name) = names.iter().map(|name| format!("{name}.weight")).find(|name| pack.ck.plain.contains_key(name))
        {
            plain(&plain_name, &["BF16"], &[n, k], bad);
            return;
        }
        bad.push(format!("{}.weight: missing", names[0]));
    };
    let h = g.hidden;
    let sixteen = ["F16", "BF16"];
    linear(&["fc"], g.fc_in(), h, &mut bad);
    plain("hidden_norm.weight", &["BF16"], &[h], &mut bad);
    plain("norm.weight", &["BF16"], &[h], &mut bad);
    for l in 0..LAYERS {
        let p = format!("layers.{l}.");
        plain(&format!("{p}input_layernorm.weight"), &["BF16"], &[h], &mut bad);
        plain(&format!("{p}post_attention_layernorm.weight"), &["BF16"], &[h], &mut bad);
        let q_norm = format!("{p}self_attn.q_norm.weight");
        let q_layernorm = format!("{p}self_attn.q_layernorm.weight");
        plain_any(&[&q_norm, &q_layernorm], &["BF16"], &[HEAD_DIM], &mut bad);
        let k_norm = format!("{p}self_attn.k_norm.weight");
        let k_layernorm = format!("{p}self_attn.k_layernorm.weight");
        plain_any(&[&k_norm, &k_layernorm], &["BF16"], &[HEAD_DIM], &mut bad);
        let q_proj = format!("{p}self_attn.q_proj");
        let k_proj = format!("{p}self_attn.k_proj");
        let v_proj = format!("{p}self_attn.v_proj");
        let o_proj = format!("{p}self_attn.o_proj");
        let out_proj = format!("{p}self_attn.out_proj");
        linear(&[&q_proj], h, g.q_heads * HEAD_DIM, &mut bad);
        linear(&[&k_proj], h, g.kv_heads * HEAD_DIM, &mut bad);
        linear(&[&v_proj], h, g.kv_heads * HEAD_DIM, &mut bad);
        linear(&[&o_proj, &out_proj], g.q_heads * HEAD_DIM, h, &mut bad);
        let gate_proj = format!("{p}mlp.gate_proj");
        let w1 = format!("{p}mlp.w1");
        let up_proj = format!("{p}mlp.up_proj");
        let w3 = format!("{p}mlp.w3");
        let down_proj = format!("{p}mlp.down_proj");
        let w2 = format!("{p}mlp.w2");
        linear(&[&gate_proj, &w1], h, g.intermediate, &mut bad);
        linear(&[&up_proj, &w3], h, g.intermediate, &mut bad);
        linear(&[&down_proj, &w2], g.intermediate, h, &mut bad);
        for c in ["attention_conv", "mlp_conv"] {
            plain(&format!("{p}{c}.base_kernel"), &sixteen, &[2, 2, h], &mut bad);
            plain(&format!("{p}{c}.kernel_projection.weight"), &sixteen, &[4 * (h / CONV_GROUP), h], &mut bad);
        }
    }
    plain("candidate_selector.hidden_projection.weight", &sixteen, &[SELECTOR_RANK, h], &mut bad);
    for cb in ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"] {
        let with = format!("{cb}.weight");
        let name = if pack.ck.plain.contains_key(&with) || !pack.ck.plain.contains_key(cb) { with.as_str() } else { cb };
        plain(name, &sixteen, &[g.vocab, SELECTOR_RANK], &mut bad);
    }
    // Optional draft-owned EXL3 `lm_head`: the four parts `lm_head.{trellis,suh,svh,mul1}` together, or none at all
    // (the draft then shares the target's head). Absent keeps every existing BF16 / EXL3 draft pack valid unchanged.
    let lh_parts = ["trellis", "suh", "svh", "mul1"];
    let lh_any_plain = lh_parts.iter().any(|p| pack.ck.plain.contains_key(&format!("lm_head.{p}")));
    if pack.has_group("lm_head") || lh_any_plain {
        match pack.ck.groups.get("lm_head") {
            Some(gr) => {
                if (gr.k, gr.n) != (h, g.vocab) {
                    bad.push(format!("lm_head: EXL3 group K={} N={} (expected K={h} N={})", gr.k, gr.n, g.vocab));
                }
                if gr.in_scales != "suh" || gr.out_scales != "svh" || gr.codebook != gb_exl3::Codebook::Mul1 || gr.bias {
                    bad.push(format!(
                        "lm_head: EXL3 group must carry trellis/suh/svh/mul1 (no bias), found scales {}/{}, codebook {}, bias {}",
                        gr.in_scales,
                        gr.out_scales,
                        gr.codebook.name(),
                        gr.bias
                    ));
                }
            }
            None => {
                // parts without a parsed group: require all four, each with the shape its role needs
                for p in lh_parts {
                    if !pack.ck.plain.contains_key(&format!("lm_head.{p}")) {
                        bad.push(format!("lm_head.{p}: missing"));
                    }
                }
                if let Some(e) = pack.ck.plain.get("lm_head.trellis") {
                    let ok = e.dtype == "I16"
                        && e.shape.len() == 3
                        && (e.shape[0], e.shape[1]) == (h / 16, g.vocab / 16)
                        && gb_exl3::Bits::from_trellis_last(e.shape[2]).is_some_and(|b| b.is_integer());
                    if !ok {
                        bad.push(format!(
                            "lm_head.trellis: dtype {} shape {:?} (expected I16 [{}, {}, 16 * bits])",
                            e.dtype,
                            e.shape,
                            h / 16,
                            g.vocab / 16
                        ));
                    }
                }
                if let Some(e) = pack.ck.plain.get("lm_head.suh") {
                    if e.dtype != "F16" || e.shape != [h] {
                        bad.push(format!("lm_head.suh: dtype {} shape {:?} (expected F16 [{h}])", e.dtype, e.shape));
                    }
                }
                if let Some(e) = pack.ck.plain.get("lm_head.svh") {
                    if e.dtype != "F16" || e.shape != [g.vocab] {
                        bad.push(format!("lm_head.svh: dtype {} shape {:?} (expected F16 [{}])", e.dtype, e.shape, g.vocab));
                    }
                }
                if let Some(e) = pack.ck.plain.get("lm_head.mul1") {
                    if e.dtype != "I32" || e.nbytes() != 4 {
                        bad.push(format!("lm_head.mul1: dtype {} shape {:?} (expected I32 one int32)", e.dtype, e.shape));
                    }
                }
            }
        }
    }
    bad
}

/// The device arena block one draft pack's load needs (its tensors, the norms widened to fp32, alignment and a margin; `fp8` as
/// [`load_linear`]: the BF16 linears count at FP8 width only for Qwen4-35B-A3B's draft): a draft loads into
/// one block of this size instead of the default 1 GiB blocks, whose unused tail would otherwise hold most of a small pack's footprint.
pub fn arena_block_bytes(pack: &Pack, fp8: bool) -> usize {
    let plain_bytes: u64 = pack
        .ck
        .plain
        .iter()
        .map(|(name, e)| {
            // BF16 linear projections (fc + layer attn/mlp *_proj) are quantised in memory to FP8 E4M3 + E8M0 scales.
            let is_fp8_linear = fp8
                && e.dtype == "BF16"
                && e.shape.len() == 2
                && e.shape[0] % FP8_TILE == 0
                && e.shape[1] % FP8_TILE == 0
                && (name == "fc.weight" || (name.starts_with("layers.") && name.ends_with("_proj.weight")));
            if is_fp8_linear {
                let (n, k) = (e.shape[0] as u64, e.shape[1] as u64);
                n * k + (n / FP8_TILE as u64) * (k / FP8_TILE as u64)
            } else {
                e.nbytes()
            }
        })
        .sum();
    let bytes: u64 = plain_bytes
        + pack.ck.plain.values().filter(|e| e.dtype == "BF16" && e.shape.len() == 1).map(|e| e.nbytes()).sum::<u64>()
        + pack.ck.groups.values().map(|g| g.bytes).sum::<u64>()
        + (pack.ck.plain.len() + 4 * pack.ck.groups.len()) as u64 * 4096
        + (64 << 20);
    bytes as usize
}

/// The target-side facts a DFlash2 draft must fit: the target's hidden size and vocabulary, the layers its forward taps for the draft,
/// and its layer count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftExpect {
    pub hidden: usize,
    pub vocab: usize,
    pub tap_layers: [usize; TAPS],
    pub target_layers: usize,
}

impl DraftExpect {
    /// The facts of a target's `config.json` (at its top level or in its `text_config`) for geometry `g`'s taps; `None` without a hidden
    /// size and a vocabulary. A config without a layer count is not checked against the taps.
    pub fn from_target_config(cfg: &serde_json::Value, g: &DraftGeom) -> Option<Self> {
        let get = |v: &serde_json::Value| -> Option<Self> {
            Some(Self {
                hidden: v.get("hidden_size")?.as_u64()? as usize,
                vocab: v.get("vocab_size")?.as_u64()? as usize,
                tap_layers: g.tap_layers,
                target_layers: tap_space(v),
            })
        };
        get(cfg).or_else(|| cfg.get("text_config").and_then(get))
    }
}

/// The tap ids a target can serve, from its config: `num_hidden_layers` for a plain target (taps are completed layers `0..layers`). A
/// looped target (Inkling-2-Mini's `loop_config`: layers `core_start..core_end` run `num_passes` times) taps layer VISITS, and its
/// final-norm state is the extra visit `visits` (the DSpark convention its DFlash2 draft was trained with), so it serves `0..=visits`.
/// `usize::MAX` without a layer count (not checked).
fn tap_space(v: &serde_json::Value) -> usize {
    let Some(layers) = v.get("num_hidden_layers").and_then(serde_json::Value::as_u64).map(|x| x as usize) else {
        return usize::MAX;
    };
    let lc = v.get("loop_config");
    let num = |k: &str| lc.and_then(|l| l.get(k)).and_then(serde_json::Value::as_u64).map(|x| x as usize);
    match (num("core_start"), num("core_end"), num("num_passes")) {
        (Some(a), Some(b), Some(n)) if a <= b && b <= layers => a + (b - a) * n + (layers - b) + 1,
        _ => layers,
    }
}

/// A `--draft` pack that passed [`check_draft_pack`]: its fingerprint and the geometry it matched. Whether it is listed depends on the
/// target it drafts for ([`DraftCheck::pair`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftCheck {
    pub fingerprint: String,
    pub geometry: &'static str,
}

impl DraftCheck {
    /// The validated pair this draft makes with the target of fingerprint `target` (`fingerprint::validated_pack`), or `None`: the draft
    /// is then valid by its structure alone. Only that pair: a draft listed with another target is structural here.
    pub fn pair(&self, target: &str) -> Option<&'static str> {
        crate::fingerprint::validated_pack(target, Some(&self.fingerprint))
    }

    /// How this draft is validated beside the target of fingerprint `target` (the `draft_validated` boot fact): `listed (<pair>)` for
    /// that pair, `structural (<geometry>)` otherwise.
    pub fn how(&self, target: &str) -> String {
        match self.pair(target) {
            Some(n) => format!("listed ({n})"),
            None => format!("structural ({})", self.geometry),
        }
    }
}

/// Why a `--draft` pack is not a DFlash2 draft of the geometry for this target: every mismatch, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftCheckError {
    pub geometry: &'static str,
    pub mismatches: Vec<String>,
}

impl std::fmt::Display for DraftCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "not the {} DFlash2 geometry: {}", self.geometry, self.mismatches.join("; "))
    }
}

impl std::error::Error for DraftCheckError {}

/// THE structural check of a DFlash2 draft (the one every family's pack check calls): `pack`'s config and tensors against geometry `geom`,
/// and the geometry against the target's facts `expect`. A draft only proposes (the verify window decides every committed token, so
/// drafted == serial whatever it proposes), so this is a draft's whole validation: safety and compatibility, not a claim about quality.
pub fn check_draft(pack: &Pack, geom: &DraftGeom, expect: &DraftExpect) -> Result<(), DraftCheckError> {
    let mut bad = config_mismatches(&pack.ck.config, geom);
    bad.extend(tensor_mismatches(pack, geom));
    if expect.hidden != geom.hidden {
        bad.push(format!("the target's hidden size is {}, the draft reads {} wide taps", expect.hidden, geom.hidden));
    }
    if expect.vocab != geom.vocab {
        bad.push(format!("the target's vocabulary is {}, the draft's {}", expect.vocab, geom.vocab));
    }
    if expect.tap_layers != geom.tap_layers {
        bad.push(format!("the target taps layers {:?}, the draft reads {:?}", expect.tap_layers, geom.tap_layers));
    }
    if geom.taps().iter().any(|&l| l >= expect.target_layers) {
        bad.push(format!(
            "the target has {} layers (tap ids; a looped target counts its visits); the draft taps {:?}",
            expect.target_layers,
            geom.taps()
        ));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(DraftCheckError { geometry: geom.name, mismatches: bad })
    }
}

/// [`check_draft`] of the pack in `dir` (opened for its headers), with its fingerprint.
pub fn check_draft_pack(dir: &std::path::Path, geom: &DraftGeom, expect: &DraftExpect) -> Result<DraftCheck, DraftCheckError> {
    let pack = Pack::open(dir)
        .map_err(|e| DraftCheckError { geometry: geom.name, mismatches: vec![format!("{}: {e}", dir.display())] })?;
    check_draft(&pack, geom, expect)?;
    Ok(DraftCheck { fingerprint: crate::fingerprint::fingerprint(&pack.ck), geometry: geom.name })
}

/// The structural check of the boot's pack gate, which knows the target's config but not its family: [`check_draft`] against each geometry
/// of [`DraftGeom::KNOWN`] that fits the target's hidden size and vocabulary. Returns the geometry, or every mismatch by name.
pub fn structural_check(draft: &Pack, target_config: &serde_json::Value) -> Result<&'static DraftGeom, String> {
    let Some(probe) = DraftExpect::from_target_config(target_config, &DraftGeom::KNOWN[0]) else {
        return Err("the target's config.json has no hidden_size and vocab_size".to_string());
    };
    let (hidden, vocab) = (probe.hidden, probe.vocab);
    let candidates: Vec<&'static DraftGeom> =
        DraftGeom::KNOWN.iter().filter(|g| g.hidden == hidden && g.vocab == vocab).collect();
    if candidates.is_empty() {
        return Err(format!(
            "no DFlash2 draft geometry of this engine drafts for a target of hidden size {hidden} and vocabulary {vocab}"
        ));
    }
    let mut why = Vec::new();
    for g in candidates {
        let expect = DraftExpect::from_target_config(target_config, g).expect("read above");
        match check_draft(draft, g, &expect) {
            Ok(()) => return Ok(g),
            Err(e) => why.push(e.to_string()),
        }
    }
    Err(why.join(" / "))
}

/// The 128-column strips (half-open ranges, ascending, merged) that cover these token-id ranges (`(first id, end id)`) of a head with
/// `n` columns, widened outward to whole strips. Fails on an empty or out-of-range request, more than 4 resulting ranges, or fewer
/// than 64 strips (the decode kernel's K split depends on the strip count below that, so the kept columns would not be bit-identical to
/// the full head's).
pub fn vocab_strips(token_ranges: &[(usize, usize)], n: usize) -> Result<Vec<(usize, usize)>, ModelError> {
    let mut v: Vec<(usize, usize)> = Vec::new();
    for &(lo, hi) in token_ranges {
        if lo >= hi || hi > n {
            return Err(ModelError::Config(format!(
                "draft vocabulary range {lo}..{hi} is empty or past the {n} columns of the head"
            )));
        }
        v.push((lo / 128, hi.div_ceil(128)));
    }
    v.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (lo, hi) in v {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    let strips: usize = merged.iter().map(|&(lo, hi)| hi - lo).sum();
    if merged.is_empty() || merged.len() > 4 || strips < 64 {
        return Err(ModelError::Config(format!(
            "draft vocabulary needs 1 to 4 ranges covering at least 64 strips of 128 columns, got {} ranges and {strips} strips",
            merged.len()
        )));
    }
    Ok(merged)
}

/// The draft vocabulary TensorFold uses for this model family: token ids `[0, 98304)` and the special tokens at the top
/// (`[248032, 248320)`, the strips from 247936).
pub const TF_DRAFT_VOCAB: [(usize, usize); 2] = [(0, 98304), (248032, 248320)];

#[cfg(test)]
mod tests {
    use super::*;
    use gb_exl3::checkpoint::{Checkpoint, Entry, Group};
    use serde_json::json;

    /// The facts of a DFlash2 draft config for geometry `g` (what a published config or a quantization of it says).
    fn draft_cfg(g: &DraftGeom) -> serde_json::Value {
        json!({
            "architectures": ["DFlash2DraftModel"], "hidden_size": g.hidden, "intermediate_size": g.intermediate,
            "num_hidden_layers": 5, "num_attention_heads": g.q_heads, "num_key_value_heads": g.kv_heads, "head_dim": 128, "rms_norm_eps": g.eps,
            "sliding_window": 2048, "vocab_size": g.vocab, "is_causal": g.config_causal,
            "rope_parameters": {"rope_theta": g.rope_theta, "rope_type": "default"},
            "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": g.mask_token,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": g.tap_layers}
        })
    }

    fn entry(dtype: &str, shape: &[usize]) -> Entry {
        Entry { file: "model.safetensors".into(), dtype: dtype.into(), shape: shape.to_vec(), offsets: (0, 0) }
    }

    /// A draft pack of geometry `g` as the published checkpoint stores it (every tensor bf16; the codebooks without `.weight`).
    fn bf16_pack(g: &DraftGeom) -> Pack {
        let mut ck = Checkpoint::default();
        ck.config = draft_cfg(g);
        let h = g.hidden;
        let mut put = |n: String, shape: &[usize]| {
            ck.plain.insert(n, entry("BF16", shape));
        };
        put("fc.weight".into(), &[h, g.fc_in()]);
        put("hidden_norm.weight".into(), &[h]);
        put("norm.weight".into(), &[h]);
        for l in 0..LAYERS {
            let p = format!("layers.{l}.");
            put(format!("{p}input_layernorm.weight"), &[h]);
            put(format!("{p}post_attention_layernorm.weight"), &[h]);
            put(format!("{p}self_attn.q_norm.weight"), &[HEAD_DIM]);
            put(format!("{p}self_attn.k_norm.weight"), &[HEAD_DIM]);
            put(format!("{p}self_attn.q_proj.weight"), &[g.q_heads * HEAD_DIM, h]);
            put(format!("{p}self_attn.k_proj.weight"), &[g.kv_heads * HEAD_DIM, h]);
            put(format!("{p}self_attn.v_proj.weight"), &[g.kv_heads * HEAD_DIM, h]);
            put(format!("{p}self_attn.o_proj.weight"), &[h, g.q_heads * HEAD_DIM]);
            put(format!("{p}mlp.gate_proj.weight"), &[g.intermediate, h]);
            put(format!("{p}mlp.up_proj.weight"), &[g.intermediate, h]);
            put(format!("{p}mlp.down_proj.weight"), &[h, g.intermediate]);
            for c in ["attention_conv", "mlp_conv"] {
                put(format!("{p}{c}.base_kernel"), &[2, 2, h]);
                put(format!("{p}{c}.kernel_projection.weight"), &[4 * (h / CONV_GROUP), h]);
            }
        }
        put("candidate_selector.hidden_projection.weight".into(), &[SELECTOR_RANK, h]);
        put("candidate_selector.predecessor_codebook".into(), &[g.vocab, SELECTOR_RANK]);
        put("candidate_selector.successor_codebook".into(), &[g.vocab, SELECTOR_RANK]);
        Pack { ck }
    }

    fn group(prefix: &str, k: usize, n: usize) -> Group {
        Group {
            prefix: prefix.into(),
            bits: gb_exl3::Bits::from_twice(8).unwrap(),
            codebook: gb_exl3::Codebook::Mul1,
            k,
            n,
            in_scales: "suh",
            out_scales: "svh",
            bias: false,
            files: vec!["model.safetensors".into()],
            bytes: 0,
        }
    }

    fn group_at_bits(prefix: &str, k: usize, n: usize, twice: u8) -> Group {
        Group { bits: gb_exl3::Bits::from_twice(twice).unwrap(), ..group(prefix, k, n) }
    }

    /// The parts a pack stores: each plain tensor once, each EXL3 group as its four stored parts.
    fn tensor_part_count(pack: &Pack) -> usize {
        pack.ck.plain.len() + pack.ck.groups.len() * 4
    }

    /// The real `LiquidAI/LFM3-1.7B-DFlash2` header quantized to EXL3 (36 groups, 45 plain tensors = 189 parts).
    fn lfm3_exl3_pack() -> Pack {
        let cfg: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_config.json")).unwrap();
        let header: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_header.json")).unwrap();
        let mut ck = Checkpoint::default();
        ck.config = cfg;
        for (name, meta) in header.as_object().unwrap() {
            let dtype = meta["dtype"].as_str().unwrap().to_string();
            let shape: Vec<usize> = meta["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let off = meta["data_offsets"].as_array().unwrap();
            let offsets = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
            ck.plain.insert(name.clone(), Entry { file: "model.safetensors".into(), dtype, shape, offsets });
        }
        let projections: Vec<String> = ck
            .plain
            .keys()
            .filter(|n| {
                *n == "fc.weight"
                    || (n.starts_with("layers.")
                        && (n.ends_with("_proj.weight")
                            || n.ends_with(".mlp.w1.weight")
                            || n.ends_with(".mlp.w3.weight")
                            || n.ends_with(".mlp.w2.weight")))
            })
            .cloned()
            .collect();
        assert_eq!(projections.len(), 36);
        for name in projections {
            let e = ck.plain.remove(&name).unwrap();
            let prefix = name.strip_suffix(".weight").unwrap().to_string();
            ck.groups.insert(prefix.clone(), group(&prefix, e.shape[1], e.shape[0]));
        }
        Pack { ck }
    }

    /// The same pack as an operator's EXL3 quantization of it stores it: the 36 projections as groups, the 16-bit tensors fp16, the
    /// codebooks with `.weight`.
    fn exl3_pack(g: &DraftGeom) -> Pack {
        let mut p = bf16_pack(g);
        let names: Vec<String> = p.ck.plain.keys().filter(|n| n == &"fc.weight" || n.contains("_proj.weight")).cloned().collect();
        for n in names {
            let e = p.ck.plain.remove(&n).unwrap();
            let prefix = n.strip_suffix(".weight").unwrap().to_string();
            p.ck.groups.insert(prefix.clone(), group(&prefix, e.shape[1], e.shape[0]));
        }
        for n in ["predecessor", "successor"] {
            let e = p.ck.plain.remove(&format!("candidate_selector.{n}_codebook")).unwrap();
            p.ck.plain.insert(format!("candidate_selector.{n}_codebook.weight"), entry("F16", &e.shape));
        }
        let sixteen: Vec<String> =
            p.ck.plain.keys().filter(|n| n.contains("_conv.") || n.starts_with("candidate_selector.")).cloned().collect();
        for n in sixteen {
            p.ck.plain.get_mut(&n).unwrap().dtype = "F16".into();
        }
        p
    }

    fn target(hidden: usize, vocab: usize, nested: bool) -> serde_json::Value {
        let dims = json!({"hidden_size": hidden, "vocab_size": vocab, "num_hidden_layers": 64});
        if nested {
            json!({"text_config": dims})
        } else {
            dims
        }
    }

    #[test]
    fn a_draft_of_the_targets_geometry_passes_bf16_as_published_or_quantized() {
        let glm = DraftGeom::GLM53_FLASH;
        // the GLM target names its dimensions in `text_config`
        assert_eq!(structural_check(&bf16_pack(&glm), &target(4096, 154880, true)).unwrap().name, "glm53-flash");
        assert_eq!(structural_check(&exl3_pack(&glm), &target(4096, 154880, true)).unwrap().name, "glm53-flash");
        // the Qwen3.8 draft (its config says is_causal false; the engine runs its block causal) for its target
        let q = DraftGeom::QWEN38;
        assert_eq!(structural_check(&exl3_pack(&q), &target(5120, 248320, false)).unwrap().name, "qwen38");
        assert!(config_mismatches(&draft_cfg(&q), &q).is_empty() && config_mismatches(&draft_cfg(&glm), &glm).is_empty());
    }

    #[test]
    fn the_flash_next_draft_passes_for_its_target_and_the_other_geometries_are_refused_by_name() {
        let f = DraftGeom::FLASH_NEXT;
        // the Flash-Next target names its dimensions in `text_config`: 2560 wide, 248,320 tokens, 48 layers
        let fn_target = json!({"text_config": {"hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 48}});
        assert_eq!(structural_check(&bf16_pack(&f), &fn_target).unwrap().name, "qwen38-flash-next");
        assert_eq!(structural_check(&exl3_pack(&f), &fn_target).unwrap().name, "qwen38-flash-next");
        assert!(config_mismatches(&draft_cfg(&f), &f).is_empty());
        // the GLM draft and the Qwen3.8-27B draft (the same vocabulary, another width) offered to it: refused, naming the geometry
        for other in [DraftGeom::GLM53_FLASH, DraftGeom::QWEN38] {
            let e = structural_check(&exl3_pack(&other), &fn_target).unwrap_err();
            assert!(
                e.contains("qwen38-flash-next") && e.contains(&format!("hidden_size {} (expected 2560)", other.hidden)),
                "{}: {e}",
                other.name
            );
        }
        // its taps must fit the target: a 40-layer target is refused
        let short = json!({"text_config": {"hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 40}});
        assert!(structural_check(&bf16_pack(&f), &short).unwrap_err().contains("the target has 40 layers"));
        // the Flash-Next draft is not the Qwen3.8-27B target's draft
        assert!(structural_check(&exl3_pack(&f), &target(5120, 248320, false))
            .unwrap_err()
            .contains("not the qwen38 DFlash2 geometry: hidden_size 2560 (expected 5120)"));
    }

    /// The Qwen4-35B-A3B draft: 16 query over 2 key/value heads (every other geometry is 32 over 8), a causal block, 2,048 wide.
    #[test]
    fn the_qwen4_draft_passes_for_its_target_and_its_head_counts_are_checked() {
        let g = DraftGeom::QWEN4_MOE;
        assert_eq!((g.q_heads, g.kv_heads, g.ring_row_bytes(), g.window_snapshot_bytes()), (16, 2, 512, 10_485_760));
        assert_eq!((DraftGeom::QWEN38.ring_row_bytes(), DraftGeom::QWEN38.window_snapshot_bytes()), (2048, 41_943_040));
        assert_eq!(Draft::RING_ROW_BYTES, DraftGeom::FLASH_NEXT.ring_row_bytes());
        assert!(g.config_causal && g.block_causal);
        let q4_target = json!({"text_config": {"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 40}});
        assert_eq!(structural_check(&bf16_pack(&g), &q4_target).unwrap().name, "qwen4-moe");
        assert_eq!(structural_check(&exl3_pack(&g), &q4_target).unwrap().name, "qwen4-moe");
        assert!(config_mismatches(&draft_cfg(&g), &g).is_empty());
        // a 32-over-8 draft of the same width is not this geometry: the head counts and the projection shapes are named
        let wide = DraftGeom { q_heads: 32, kv_heads: 8, ..g };
        let e = structural_check(&exl3_pack(&wide), &q4_target).unwrap_err();
        assert!(e.contains("num_attention_heads 32 (expected 16)") && e.contains("num_key_value_heads 8 (expected 2)"), "{e}");
        assert!(e.contains("layers.0.self_attn.k_proj"), "{e}");
        // its taps reach layer 35: a 32-layer target is refused
        let short = json!({"text_config": {"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 32}});
        assert!(structural_check(&bf16_pack(&g), &short).unwrap_err().contains("the target has 32 layers"));
        // the published pack, when it is at hand
        match std::env::var_os("REXL3_QWEN4_DRAFT_DIR") {
            None => eprintln!("not run: REXL3_QWEN4_DRAFT_DIR is not set (the Qwen4 DFlash2 draft pack)"),
            Some(dir) => {
                let expect = DraftExpect::from_target_config(&q4_target, &g).unwrap();
                let c = check_draft_pack(std::path::Path::new(&dir), &g, &expect).unwrap_or_else(|e| panic!("{e}"));
                eprintln!(
                    "ran: {} is a {} draft, fingerprint {}",
                    std::path::Path::new(&dir).display(),
                    c.geometry,
                    c.fingerprint
                );
            }
        }
    }

    #[test]
    fn a_draft_of_another_geometry_or_with_a_wrong_tensor_is_refused_by_name() {
        let (glm, q) = (DraftGeom::GLM53_FLASH, DraftGeom::QWEN38);
        let glm_target = target(4096, 154880, true);
        // the Qwen geometry offered to the GLM target
        let e = structural_check(&exl3_pack(&q), &glm_target).unwrap_err();
        assert!(
            e.contains("glm53-flash") && e.contains("hidden_size 5120 (expected 4096)") && e.contains("fc: EXL3 group"),
            "{e}"
        );
        // a target no geometry drafts for
        let e = structural_check(&bf16_pack(&glm), &target(2048, 32000, false)).unwrap_err();
        assert!(e.contains("no DFlash2 draft geometry") && e.contains("2048"), "{e}");
        assert!(structural_check(&bf16_pack(&glm), &json!({})).unwrap_err().contains("hidden_size and vocab_size"));
        // a missing tensor, a wrong dtype, a wrong shape, a group of the wrong geometry: each named
        let mut p = bf16_pack(&glm);
        p.ck.plain.remove("layers.3.mlp.up_proj.weight");
        assert!(structural_check(&p, &glm_target).unwrap_err().contains("layers.3.mlp.up_proj.weight: missing"));
        let mut p = bf16_pack(&glm);
        p.ck.plain.get_mut("norm.weight").unwrap().dtype = "F32".into();
        assert!(structural_check(&p, &glm_target).unwrap_err().contains("norm.weight: dtype F32 (expected BF16)"));
        let mut p = bf16_pack(&glm);
        p.ck.plain.get_mut("candidate_selector.successor_codebook").unwrap().shape = vec![248320, 256];
        assert!(structural_check(&p, &glm_target).unwrap_err().contains("candidate_selector.successor_codebook: shape"));
        let mut p = exl3_pack(&glm);
        p.ck.groups.insert("layers.0.mlp.down_proj".into(), group("layers.0.mlp.down_proj", 4096, 12288));
        assert!(structural_check(&p, &glm_target)
            .unwrap_err()
            .contains("layers.0.mlp.down_proj: EXL3 group K=4096 N=12288 (expected K=12288 N=4096)"));
        // a config that is not a DFlash2 draft's, or names another tap set
        let mut p = bf16_pack(&glm);
        p.ck.config["architectures"] = json!(["Qwen3ForCausalLM"]);
        p.ck.config["dflash_config"]["target_layer_ids"] = json!([5, 19, 33, 47, 61]);
        let e = structural_check(&p, &glm_target).unwrap_err();
        assert!(e.contains("architecture") && e.contains("target_layer_ids"), "{e}");
    }

    /// The real `LiquidAI/LFM3-1.7B-DFlash2` / `LFM3-VL-2B-DFlash2` metadata (configs + 81-tensor safetensors header from the
    /// pinned revisions): zero config mismatches and zero tensor mismatches against [`DraftGeom::LFM3_1_7B`], and the target's
    /// config selects that geometry among `KNOWN`.
    #[test]
    fn the_real_lfm3_dflash2_configs_and_header_match_the_geometry() {
        let g = DraftGeom::LFM3_1_7B;
        assert_eq!(g.name, "lfm3-1.7b");
        assert_eq!(g.arch, "DFlash2DraftLfm3");
        assert_eq!((g.hidden, g.intermediate, g.q_heads, g.kv_heads), (2048, 6144, 16, 4));
        assert_eq!((g.vocab, g.tap_layers), (128000, [2, 6, 10, 18, 22]));
        assert_eq!((g.mask_token, g.block_size, g.drafts()), (124893, 16, 15));
        assert!((g.eps - 1e-5).abs() < 1e-9 && g.rope_theta == 1e6);
        assert!(!g.rope_neox && g.sliding_window.is_none());
        assert_eq!((g.ctx_window(), g.ctx_cap()), (DraftGeom::FULL_CONTEXT, DraftGeom::FULL_CONTEXT + 512));
        assert!(!g.config_causal && !g.block_causal, "LFM3 DFlash2 uses bidirectional in-block diffusion attention");
        let text_cfg: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_config.json")).unwrap();
        let vl_cfg: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_vl_config.json")).unwrap();
        for (name, cfg) in [("text", &text_cfg), ("vl", &vl_cfg)] {
            let bad = config_mismatches(cfg, &g);
            assert!(bad.is_empty(), "{name} config against LFM3_1_7B: {bad:?}");
        }
        // the LFM3 config is not one of the older geometries (a real guard that the new path is geometry-specific)
        assert!(!config_mismatches(&text_cfg, &DraftGeom::QWEN4_MOE).is_empty());
        assert!(!config_mismatches(&text_cfg, &DraftGeom::QWEN38).is_empty());
        // the published 81-tensor header (same inventory for both drafters): every loader tensor present with its shape
        let header: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_header.json")).unwrap();
        let mut ck = Checkpoint::default();
        ck.config = text_cfg.clone();
        for (tname, meta) in header.as_object().unwrap() {
            let dtype = meta["dtype"].as_str().unwrap().to_string();
            let shape: Vec<usize> = meta["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let off = meta["data_offsets"].as_array().unwrap();
            let offsets = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
            ck.plain.insert(tname.clone(), Entry { file: "model.safetensors".into(), dtype, shape, offsets });
        }
        let pack = Pack { ck };
        let bad = tensor_mismatches(&pack, &g);
        assert!(bad.is_empty(), "LFM3 header tensors against LFM3_1_7B: {bad:?}");
        assert_eq!(pack.ck.plain.len(), 81);
        // the target's config (24 layers, hidden 2048, vocab 128000, taps 2/6/10/18/22) selects the LFM3 geometry
        let target: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/config.json")).unwrap();
        let expect = DraftExpect::from_target_config(&target, &g).unwrap();
        assert_eq!((expect.hidden, expect.vocab, expect.target_layers), (2048, 128000, 24));
        assert_eq!(structural_check(&pack, &target).unwrap().name, "lfm3-1.7b");
    }

    /// Both forms of the `LiquidAI/LFM3-1.7B-DFlash2` draft pack pass `config_mismatches` and `tensor_mismatches` with
    /// zero errors: the published BF16 header (81 plain tensors) and its EXL3 quantization (`fc` plus each layer's
    /// q/k/v/out_proj and mlp w1/w3/w2 as 36 groups, the remaining 45 tensors -- norms, conv base_kernel and
    /// kernel_projection, candidate_selector.* and the codebooks -- plain BF16).
    #[test]
    fn lfm3_bf16_and_exl3_draft_packs_pass_the_geometry_checks_with_zero_errors() {
        let g = DraftGeom::LFM3_1_7B;
        let cfg: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_config.json")).unwrap();
        let header: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/dflash2_header.json")).unwrap();
        let pack_from_header = || -> Pack {
            let mut ck = Checkpoint::default();
            ck.config = cfg.clone();
            for (name, meta) in header.as_object().unwrap() {
                let dtype = meta["dtype"].as_str().unwrap().to_string();
                let shape: Vec<usize> = meta["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let off = meta["data_offsets"].as_array().unwrap();
                let offsets = (off[0].as_u64().unwrap(), off[1].as_u64().unwrap());
                ck.plain.insert(name.clone(), Entry { file: "model.safetensors".into(), dtype, shape, offsets });
            }
            Pack { ck }
        };
        let bf16 = pack_from_header();
        let bad = config_mismatches(&bf16.ck.config, &g);
        assert!(bad.is_empty(), "BF16 LFM3 config mismatches: {bad:?}");
        let bad = tensor_mismatches(&bf16, &g);
        assert!(bad.is_empty(), "BF16 LFM3 tensor mismatches: {bad:?}");
        assert_eq!(bf16.ck.plain.len(), 81);

        let mut ex = pack_from_header();
        let projections: Vec<String> = ex
            .ck
            .plain
            .keys()
            .filter(|n| {
                *n == "fc.weight"
                    || (n.starts_with("layers.")
                        && (n.ends_with("_proj.weight")
                            || n.ends_with(".mlp.w1.weight")
                            || n.ends_with(".mlp.w3.weight")
                            || n.ends_with(".mlp.w2.weight")))
            })
            .cloned()
            .collect();
        assert_eq!(projections.len(), 36, "fc + 5 layers x 7 attn/MLP projections: {projections:?}");
        for name in projections {
            let e = ex.ck.plain.remove(&name).unwrap();
            let prefix = name.strip_suffix(".weight").unwrap().to_string();
            ex.ck.groups.insert(prefix.clone(), group(&prefix, e.shape[1], e.shape[0]));
        }
        assert_eq!(ex.ck.groups.len(), 36);
        assert_eq!(ex.ck.plain.len(), 45);
        let bad = config_mismatches(&ex.ck.config, &g);
        assert!(bad.is_empty(), "EXL3 LFM3 config mismatches: {bad:?}");
        let bad = tensor_mismatches(&ex, &g);
        assert!(bad.is_empty(), "EXL3 LFM3 tensor mismatches: {bad:?}");
        // the boot gate's structural check selects the geometry for the EXL3 form too
        let target: serde_json::Value = serde_json::from_str(include_str!("../../../testdata/lfm3/config.json")).unwrap();
        assert_eq!(structural_check(&ex, &target).unwrap().name, "lfm3-1.7b");
    }

    /// The optional draft-owned EXL3 `lm_head` (`lm_head.{trellis,suh,svh,mul1}`, K=4 or K=3): the LFM3 DFlash2 pack
    /// passes with no `lm_head.*` (189 stored parts, the shared target head) and with it at K=4 / K=3 (193 parts); a
    /// half-present group (trellis without suh) or a wrong-shape head is refused by name.
    #[test]
    fn an_optional_draft_owned_lm_head_passes_at_k4_and_k3_and_a_partial_one_is_refused() {
        let g = DraftGeom::LFM3_1_7B;
        let base = lfm3_exl3_pack();
        assert_eq!(tensor_part_count(&base), 189, "36 groups x 4 parts + 45 plain tensors");
        let bad = tensor_mismatches(&base, &g);
        assert!(bad.is_empty(), "LFM3 EXL3 pack without lm_head: {bad:?}");

        for (twice, bits) in [(8u8, 4usize), (6u8, 3usize)] {
            let mut p = lfm3_exl3_pack();
            let head = group_at_bits("lm_head", g.hidden, g.vocab, twice);
            assert_eq!(head.k, 2048);
            assert_eq!(head.n, 128000);
            p.ck.groups.insert("lm_head".into(), head);
            assert_eq!(tensor_part_count(&p), 193, "lm_head at K={bits} adds its four parts");
            let bad = tensor_mismatches(&p, &g);
            assert!(bad.is_empty(), "LFM3 EXL3 pack with lm_head at K={bits}: {bad:?}");
        }

        // a head narrower than the vocabulary is refused by name and shape
        let mut wrong = lfm3_exl3_pack();
        wrong.ck.groups.insert("lm_head".into(), group_at_bits("lm_head", g.hidden, g.vocab - 128, 8));
        let bad = tensor_mismatches(&wrong, &g);
        assert!(bad.iter().any(|m| m == "lm_head: EXL3 group K=2048 N=127872 (expected K=2048 N=128000)"), "{bad:?}");

        // a half-present group (trellis, svh, mul1 without suh) is refused, naming the missing part
        let mut half = lfm3_exl3_pack();
        half.ck.plain.insert("lm_head.trellis".into(), entry("I16", &[g.hidden / 16, g.vocab / 16, 64]));
        half.ck.plain.insert("lm_head.svh".into(), entry("F16", &[g.vocab]));
        half.ck.plain.insert("lm_head.mul1".into(), entry("I32", &[1]));
        let bad = tensor_mismatches(&half, &g);
        assert!(bad.iter().any(|m| m == "lm_head.suh: missing"), "{bad:?}");
        // only lm_head.trellis present is refused the same way (all three other parts named)
        let mut only = lfm3_exl3_pack();
        only.ck.plain.insert("lm_head.trellis".into(), entry("I16", &[g.hidden / 16, g.vocab / 16, 48]));
        let bad = tensor_mismatches(&only, &g);
        assert!(
            ["lm_head.suh: missing", "lm_head.svh: missing", "lm_head.mul1: missing"]
                .iter()
                .all(|want| bad.iter().any(|m| m == want)),
            "{bad:?}"
        );
    }

    /// The `sm_121` LFM3 draft's plans are defined for every projection shape of the geometry (so a K=3 trunk
    /// takes them like a K=4 one: the plan depends on the shape alone) and every plan is one the decode kernel accepts
    /// (`k / 16` a multiple of `sk * wk`). The width gate the loader applies to the trunk passes a whole 3-bit width
    /// (k2 = 6) and refuses a 2.5-bit one (k2 = 5) by name and width; an owned `lm_head` is not gated, so any EXL3
    /// width it stores (including the half-width K = 3.5) runs the decode path.
    #[test]
    fn lfm3_sm121_plans_cover_every_projection_shape_and_widths_gate_k3_and_k25() {
        let g = DraftGeom::LFM3_1_7B;
        let shapes = [
            (g.hidden, g.q_heads * HEAD_DIM),
            (g.hidden, g.kv_heads * HEAD_DIM),
            (g.q_heads * HEAD_DIM, g.hidden),
            (g.hidden, g.intermediate),
            (g.intermediate, g.hidden),
            (g.fc_in(), g.hidden),
        ];
        for (k, n) in shapes {
            let (sk, wk) = lfm3_draft_sm121_plan(k, n).unwrap_or_else(|| panic!("no LFM3 plan for {k}x{n}"));
            assert!(sk >= 1 && sk <= 64 && (wk == 4 || wk == 8), "{k}x{n}: ({sk}, {wk})");
            assert_eq!((k / 16) % (sk * wk), 0, "{k}x{n}: plan ({sk}, {wk}) is not a decode plan");
        }
        for k2 in [6u8, 5u8] {
            let heads = [(
                "draft layers.0.self_attn.q_proj",
                group_at_bits("layers.0.self_attn.q_proj", g.hidden, g.q_heads * HEAD_DIM, k2),
                "k2 = 5",
            )];
            for (name, gr, want) in heads {
                let r = crate::weights::refuse_half_width(name, &gr, "the DFlash draft");
                if k2 == 6 {
                    assert!(r.is_ok(), "{name}: 3-bit width must pass: {r:?}");
                } else {
                    let e = r.expect_err("a 2.5-bit width must be refused");
                    assert!(e.to_string().contains(want) && e.to_string().contains("half-integer"), "{name}: {e}");
                }
            }
        }
    }

    #[test]
    fn the_draft_plan_scales_with_the_devices_sm_count() {
        // the Qwen3.8 draft's qkv (2560 -> 2048: 16 N tiles) and its down (8192 -> 2560: 20 tiles)
        let (k, n) = (2560usize, 2048);
        // no device (the no-CUDA stub) or a shape the kernel cannot plan: the default
        assert_eq!(draft_plan(k, n, 0), None);
        assert_eq!(draft_plan(2560, 2000, 48), None, "n is not a whole number of 128-wide tiles");
        assert_eq!(draft_plan(2544, 2048, 48), None, "k is not a whole number of 128-wide tiles");
        // a part whose tiles already cover it keeps the default; a narrower one splits K
        assert_eq!(draft_plan(2560, 4096, 16).map(|p| p.sk), None, "16 tiles over 16 SMs need no split");
        let p = draft_plan(k, n, 48).expect("a GB10 wants the split");
        assert!(p.sk > 1 && (p.wk == 4 || p.wk == 8), "{p:?}");
        // the kernel's own contract: (k / 16) must be a whole multiple of sk * wk
        assert_eq!((k / 16) % (p.sk * p.wk), 0, "{p:?} does not divide {} k-tiles", k / 16);
        // more SMs never ask for a shallower split, and every SM count that returns a plan stays inside the contract
        let mut last = 1;
        for sms in [1usize, 8, 16, 32, 48, 64, 96, 132, 188] {
            match draft_plan(k, n, sms) {
                Some(q) => {
                    assert_eq!((k / 16) % (q.sk * q.wk), 0, "{q:?} at {sms} SMs");
                    assert!(q.sk >= last, "{q:?} at {sms} SMs is shallower than {last}");
                    last = q.sk;
                }
                None => assert!(sms / (n / 128) <= 1, "{sms} SMs: no plan but {} tiles and a split wants {sms} CTAs", n / 128),
            }
        }
    }

    #[test]
    fn token_ranges_become_merged_strips() {
        // TensorFold's set: 768 strips from 0, and the strip holding 248032 up to the end (1937..1940)
        assert_eq!(vocab_strips(&TF_DRAFT_VOCAB, 248320).unwrap(), vec![(0, 768), (1937, 1940)]);
        // overlapping and touching ranges merge; a range is widened outward to whole strips
        assert_eq!(vocab_strips(&[(0, 100 * 128 + 1), (101 * 128, 200 * 128)], 248320).unwrap(), vec![(0, 200)]);
        assert_eq!(vocab_strips(&[(100, 9000), (50, 70)], 248320).unwrap(), vec![(0, 71)]);
    }

    #[test]
    fn coverage_is_the_share_of_tokens_the_set_can_reach() {
        let set = [(0usize, 100usize), (1000, 10)];
        assert_eq!(coverage_of(&set, &[]), 1.0, "nothing written, nothing out of reach");
        assert_eq!(coverage_of(&set, &[5, 99, 1000, 1009]), 1.0);
        // the first id past each range is outside it
        assert_eq!(coverage_of(&set, &[100, 1010]), 0.0);
        assert!((coverage_of(&set, &[5, 150, 1005]) - 2.0 / 3.0).abs() < 1e-6);
        // 63 of 64 inside is above the adaptive threshold, 62 of 64 is below it
        let mut ids = vec![5u32; 64];
        ids[0] = 5000;
        assert!(coverage_of(&set, &ids) >= 0.98);
        ids[1] = 5000;
        assert!(coverage_of(&set, &ids) < 0.98);
    }

    /// The pack-bundled `sub_lm_head.ids` LUT: strictly ascending unique ids inside the vocabulary build the
    /// membership bitmap (O(1) `Draft::coverage`); an id outside the vocabulary, a duplicate or an unsorted pair is
    /// refused by name.
    #[test]
    fn sub_lm_head_ids_build_the_membership_bitmap_and_malformed_luts_are_refused() {
        let ids: Vec<i32> = (0..8).map(|i| i * 100).collect();
        let raw: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let (got, bitmap) = parse_perm_sub_ids(&raw, 1000, ids.len()).unwrap();
        assert_eq!(got, ids);
        assert_eq!(bitmap.len(), 1000);
        for (id, &b) in bitmap.iter().enumerate() {
            assert_eq!(b, id % 100 == 0 && id < 800, "bitmap at {id}");
        }
        assert_eq!(coverage_bitmap(&bitmap, &[]), 1.0);
        assert_eq!(coverage_bitmap(&bitmap, &[0, 700]), 1.0);
        assert_eq!(coverage_bitmap(&bitmap, &[0, 1, 2, 3]), 0.25);
        assert_eq!(coverage_bitmap(&bitmap, &[1000, u32::MAX]), 0.0, "ids past the vocabulary are not covered");
        // a non-ascending pair (duplicate or out of order)
        let bad: Vec<u8> = [5i32, 3].iter().flat_map(|id| id.to_le_bytes()).collect();
        let e = parse_perm_sub_ids(&bad, 10, 2).unwrap_err().to_string();
        assert!(e.contains("not strictly ascending"), "{e}");
        let dup: Vec<u8> = [5i32, 5].iter().flat_map(|id| id.to_le_bytes()).collect();
        assert!(parse_perm_sub_ids(&dup, 10, 2).unwrap_err().to_string().contains("not strictly ascending"));
        // an id outside the vocabulary
        let bad: Vec<u8> = [0i32, 10].iter().flat_map(|id| id.to_le_bytes()).collect();
        let e = parse_perm_sub_ids(&bad, 10, 2).unwrap_err().to_string();
        assert!(e.contains("outside the 10-token vocabulary"), "{e}");
        // wrong length
        let e = parse_perm_sub_ids(&[0u8; 4], 10, 2).unwrap_err().to_string();
        assert!(e.contains("bytes for 2 int32 ids"), "{e}");
    }

    #[test]
    fn a_vocabulary_the_kernel_could_not_keep_exact_is_refused() {
        assert!(vocab_strips(&[], 248320).is_err());
        assert!(vocab_strips(&[(0, 128 * 63)], 248320).is_err(), "63 strips is below the 64 that keep the K split");
        assert!(vocab_strips(&[(0, 128 * 64)], 248320).is_ok());
        assert!(vocab_strips(&[(10, 10)], 248320).is_err(), "empty");
        assert!(vocab_strips(&[(0, 248321)], 248320).is_err(), "past the head");
        let five: Vec<(usize, usize)> = (0..5).map(|i| (i * 20_000, i * 20_000 + 12_800)).collect();
        assert!(vocab_strips(&five, 248320).is_err(), "more than four ranges");
    }

    /// A draft projection stored at a half-integer width (odd k2) is refused when the draft is loaded, by the projection's name and
    /// width, before anything is read or allocated: the draft's EXL3 linears run the whole-width decode and prefill paths only. A whole
    /// width passes the check (whatever the upload then does on this machine).
    #[test]
    fn a_half_width_draft_projection_is_refused_at_load_by_name_and_width() {
        let (k, n) = (4096usize, 512usize);
        for k2 in [3u8, 5, 7, 4, 8] {
            let name = "layers.0.self_attn.k_proj";
            let mut ck = Checkpoint::default();
            let mut g = group(name, k, n);
            g.bits = gb_exl3::Bits::from_twice(k2).unwrap();
            ck.groups.insert(name.into(), g);
            let pack = Pack { ck };
            let mut ctx = LoadCtx::new(crate::loadctx::LoadMode::Serial);
            let mut bytes = 0usize;
            let r = load_linear(&mut ctx, &pack, name, k, n, &mut bytes, false);
            if k2 % 2 == 0 {
                if let Err(e) = r {
                    assert!(!e.to_string().contains("half-integer"), "k2 = {k2} must pass the check: {e}");
                }
                continue;
            }
            let msg = r.err().unwrap_or_else(|| panic!("k2 = {k2} must be refused")).to_string();
            let bits = k2 as f64 / 2.0;
            assert!(msg.contains(&format!("draft {name}: an EXL3 tensor at {bits} bits per weight")), "{msg}");
            assert!(msg.contains(&format!("k2 = {k2}")) && msg.contains("not servable by the DFlash draft"), "{msg}");
            assert!(msg.contains(&format!("({} or {} bits)", k2 / 2, k2 / 2 + 1)), "{msg}");
            assert_eq!(bytes, 0);
        }
    }

    /// The arena follows the FP8 gate: the Qwen4 draft's BF16 linears are sized at FP8 width (`fp8 = true`), and the same pack
    /// sized at its BF16 width (`fp8 = false`, the base path every other draft takes) is wider by exactly the saving: one byte
    /// per element of each FP8 linear, less its E8M0 scale table. The fixture tensors carry real offsets here (each is its
    /// element count times 2 bytes for BF16), so the BF16 width is measurable.
    #[test]
    fn arena_block_bytes_counts_fp8_for_bf16_linear_projections() {
        let mut pack = bf16_pack(&DraftGeom::QWEN4_MOE);
        for e in pack.ck.plain.values_mut() {
            e.offsets = (0, e.shape.iter().product::<usize>() as u64 * 2);
        }
        let arena = arena_block_bytes(&pack, true) as u64;
        let bf16_arena = arena_block_bytes(&pack, false) as u64;
        let fp8_linears: Vec<(u64, u64)> = pack
            .ck
            .plain
            .iter()
            .filter(|(name, e)| {
                e.dtype == "BF16"
                    && e.shape.len() == 2
                    && e.shape[0] % FP8_TILE == 0
                    && e.shape[1] % FP8_TILE == 0
                    && (name.as_str() == "fc.weight" || (name.starts_with("layers.") && name.ends_with("_proj.weight")))
            })
            .map(|(_, e)| (e.shape[0] as u64, e.shape[1] as u64))
            .collect();
        assert!(!fp8_linears.is_empty(), "the Qwen4 draft has FP8-eligible linears");
        let saved: u64 = fp8_linears.iter().map(|&(n, k)| n * k - (n / FP8_TILE as u64) * (k / FP8_TILE as u64)).sum();
        assert!(arena < bf16_arena, "the FP8 draft is sized narrower than the same pack at BF16 width");
        assert_eq!(bf16_arena - arena, saved, "the arena saves one byte per FP8 element less its scale table");
    }
}
