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
use gb_cuda::exl3_linear::{linear_workspace_bytes, prefill_scratch_bytes, Dtype, Exl3Weights};
use gb_cuda::fp8_linear::{pack_bf16, Fp8Weights, TILE as FP8_TILE};
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::mla_gated;
use gb_cuda::rt::{Block, HostStage};
use gb_cuda::{glue, DevBuf, Stream};
use std::collections::HashMap;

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

/// SMs at or above which [`draft_plan`] accounts for the decode kernel's occupancy: the 1-pass 128-thread kernel (`wk = 4`)
/// is built for 3 resident blocks an SM (`__launch_bounds__(128, 3)` in `exl3_linear.cu`), the 256-thread `wk = 8` kernel
/// for 1. Below this SM count the historical single-block rule is kept verbatim (a GB10's 48 SMs).
const OCCUPANCY_MIN_SM: usize = 96;

/// Resident blocks an SM of the decode kernel at `wk`: 3 for the 128-thread `wk = 4` block on a wide device (>= 96 SMs),
/// 1 for `wk = 8` (and for every `wk` below [`OCCUPANCY_MIN_SM`]).
fn resident_blocks_per_sm(wk: usize, sm_count: usize) -> usize {
    if wk == 4 && sm_count >= OCCUPANCY_MIN_SM {
        3
    } else {
        1
    }
}

/// The split-K decode plan a draft `k x n` projection uses on a device of `sm_count` SMs: `None` when the layer keeps the
/// default plan (`plan_for(k, n)`).
///
/// A decode's only parallelism is its N tiles and its K splits (the 8 rows of a block give one warp's worth of work), so a
/// part with fewer SMs than tiles wants a deeper K split to keep the lanes busy. The plan is the one the Ergo-DSpark
/// drafter calibrated (`REXL3-dev` #739, `Plan::for_device`), in general form: `wk` 8 first (a wider block, fewer splits),
/// then 4, and the deepest `sk` that still divides the k-tile count. Only `sk > 1` is a plan worth taking; the shapes
/// must be tile aligned (`k % 128 == 0`, `n % 128 == 0`), and every plan it accepts is row-count invariant, so a plan only
/// moves bits between numerically equivalent reduction orders — the target verifies every draft either way.
///
/// On a wide device (`sm_count >= 96`, e.g. the 128-SM RTX 4090) the plan is occupancy aware instead: the `wk = 8` block
/// holds one block an SM while the 128-thread `wk = 4` block holds three, so the resident capacity is `sm_count` slots for
/// `wk = 8` and `3 * sm_count` for `wk = 4` (384 on an RTX 4090). Among the legal `(sk, wk)` it takes the one with the
/// fewest resident waves `ceil(nb * sk / slots)`, then the most CTAs inside that wave, then `wk = 8`: for Muse-Glimmer's
/// k/v (`6656 x 1024`, 8 tiles) `(26, 4)` = 208 CTAs fits in 0.54 resident waves where `(26, 8)` took 1.63, and for
/// gate+up (`6656 x 19968`, 156 tiles) `(2, 4)` = 312 CTAs fits in one resident wave where the default `{1, 8}` plan took
/// 2.44. Every plan stays inside the kernel's contract (`sk` 1..=64, `wk` 4 or 8, `(k / 16) % (sk * wk) == 0`).
///
/// `sm_count == 0` (no device: the no-CUDA stub) keeps the default plan.
pub fn draft_plan(k: usize, n: usize, sm_count: usize) -> Option<DraftPlan> {
    if sm_count == 0 || n == 0 || n % 128 != 0 || k % 128 != 0 {
        return None;
    }
    let base = n / 128; // CTAs the default plan issues
    let kt = k / 16;
    if sm_count < OCCUPANCY_MIN_SM {
        if base >= sm_count {
            return None;
        }
        let want = (sm_count / base).max(1);
        if want <= 1 {
            return None;
        }
        // `sk * wk` must divide the k-tile count (the kernel's plan contract). Take the shallowest valid plan whose CTA
        // count reaches the SM count (the smallest divisor of the wk's K-split capacity at or above `want`), and among
        // those the fewest CTAs (on a tie, the wider block `wk = 8`). If the capacity cannot reach `want`, the deepest
        // divisor below it (the old fallback). Splitting K further than the card holds adds partials and a reduction but
        // no bandwidth, so the nearest plan at or above one wave is the one to take: for 6656 x 1024 on 48 SMs (8 tiles)
        // this is `(8, 4)` = 64 CTAs instead of `(4, 8)` = 32 (16 SMs idle).
        let mut best: Option<(usize, DraftPlan)> = None;
        for &wk in &[8usize, 4] {
            if kt % wk != 0 {
                continue;
            }
            let unit = kt / wk; // the most K splits this wk can take
            if unit < 2 {
                continue;
            }
            let cap = unit.min(64);
            let up = (want..=cap).find(|&s| unit % s == 0);
            let sk = match up {
                Some(s) => s,
                None => {
                    let mut s = want.min(cap);
                    while s > 1 && unit % s != 0 {
                        s -= 1;
                    }
                    s
                }
            };
            if sk <= 1 {
                continue;
            }
            let plan = DraftPlan { sk, wk };
            let ctas = base * sk;
            if best.is_none_or(|(b, _)| ctas < b) {
                best = Some((ctas, plan));
            }
        }
        return best.map(|(_, p)| p);
    }
    // wide device: occupancy-aware plan (see above). Per `wk`, the deepest legal split whose CTAs still fit in one
    // resident wave (or `sk = 1` when the tiles alone exceed the wave); across `wk`, the fewest resident waves, then the
    // most CTAs inside that wave, then `wk = 8`.
    let mut best: Option<((usize, usize), DraftPlan)> = None;
    for &wk in &[8usize, 4] {
        if kt % wk != 0 {
            continue;
        }
        let unit = kt / wk;
        let cap = unit.min(64);
        let slots = sm_count * resident_blocks_per_sm(wk, sm_count);
        let fit = (slots / base).min(cap);
        let mut sk = fit;
        while sk > 1 && unit % sk != 0 {
            sk -= 1;
        }
        if sk < 1 || unit % sk != 0 {
            sk = 1;
        }
        let ctas = base * sk;
        let waves = ctas.div_ceil(slots);
        let key = (waves, usize::MAX - ctas);
        if best.is_none_or(|(b, _)| key < b) {
            best = Some((key, DraftPlan { sk, wk }));
        }
    }
    best.map(|(_, p)| p)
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
    /// Only [`DraftGeom::MUSE_GLIMMER`] takes planned split-K decode launches; every other geometry keeps the default
    /// plan it has always run (all `None`), so existing production drafts keep their exact launch geometry.
    fn for_shapes(shapes: &[(usize, usize)], sm_count: usize, geom: DraftGeom) -> Self {
        if geom != DraftGeom::MUSE_GLIMMER {
            return Self::default();
        }
        let at = |i: usize| shapes.get(i).and_then(|&(k, n)| draft_plan(k, n, sm_count));
        // Muse-Glimmer's `mlp.gate_proj` + `mlp.up_proj` pair runs the in-kernel `ZM = 0` finish (`sk == 1`) on both
        // device classes: `(1, 8)` on the 48-SM GB10 (Blackwell `wk = 8` grouped kernel), `(1, 4)` on the wide GPU.
        let gate_up = shapes.get(3).map(|_| DraftPlan { sk: 1, wk: if sm_count < OCCUPANCY_MIN_SM { 8 } else { 4 } });
        Self { q: at(0), kv: at(1), o: at(2), gate_up, down: at(4), fc: at(5) }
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
    /// Pre-selector unary logit multiplier (`output_multiplier` from target config; `1.0` for every draft here, including
    /// Muse-Glimmer, whose `unary_scale`/`unary_softcap`/`select_softcap` are all the identity). Applied to `top_vals`
    /// BEFORE `unary_softcap` and `candidate_selector` (`unary + edge`).
    pub unary_scale: f32,
    /// Pre-selector unary softcap (`cap * tanh((val * unary_scale) / cap)` applied to `top_vals` BEFORE `candidate_selector`,
    /// matching upstream DFlash-2 `_transform_unary_logits`). `0.0`: no pre-selector softcap (Muse-Glimmer included).
    pub unary_softcap: f32,
    /// The selector's score softcap after the correction (`selector_softcap_mode: after_correction`): each candidate's score is
    /// `cap * tanh((unary + edge) / cap)` before the pick. 0: no cap (every draft but Inkling-2-Mini's).
    pub select_softcap: f32,
    /// Draft block rows the pack was trained with (`dflash_config.block_size`; 8 for most drafts, 16 for Muse-Glimmer).
    pub block_size: usize,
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
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 0.0,
        block_size: BLOCK,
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
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 0.0,
        block_size: BLOCK,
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
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 0.0,
        block_size: BLOCK,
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
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 30.0,
        block_size: BLOCK,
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
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 0.0,
        block_size: BLOCK,
    };

    /// `meta-models/Muse-Glimmer-1.5-30B-assistant`: its `config.json` (`hidden_size` 6656, `intermediate_size` 19968,
    /// 32 query over 8 key/value heads of 128, `mask_token_id` 201818, `rms_norm_eps` 1e-5, `rope_theta` 500000.0,
    /// `is_causal: false`: a bidirectional block over 5 sliding layers of window 2048, `block_size` 16), tapping the completed
    /// zero-based layers 1, 13, 25, 37 and 49 of the 52-layer target. Its head is the target's 202,112-column unembed over the
    /// 202,048 vocabulary, with no pre-selector unary transform or softcap (`unary_scale: 1.0`, `unary_softcap: 0.0`,
    /// `select_softcap: 0.0`).
    pub const MUSE_GLIMMER: Self = Self {
        name: "muse-glimmer",
        vocab: 202048,
        tap_layers: [1, 13, 25, 37, 49],
        config_causal: false,
        hidden: 6656,
        intermediate: 19968,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        mask_token: 201818,
        eps: 1e-5,
        rope_theta: 500_000.0,
        block_causal: false,
        n_taps: TAPS,
        head_cols: 202112,
        head_valid: 202048,
        unary_scale: 1.0,
        unary_softcap: 0.0,
        select_softcap: 0.0,
        block_size: 16,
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
        &[Self::QWEN38, Self::GLM53_FLASH, Self::FLASH_NEXT, Self::INKLING2_MINI, Self::QWEN4_MOE, Self::MUSE_GLIMMER];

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

    /// Bytes of the context window a prefix-cache snapshot keeps: K and V of every draft layer for the last [`DraftCtxLayout::WINDOW`]
    /// positions.
    pub const fn window_snapshot_bytes(&self) -> u64 {
        (LAYERS * 2 * DraftCtxLayout::WINDOW * self.ring_row_bytes()) as u64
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
/// The candidate lattice width the tree search reads (the DFlash-2 selector kernel accepts `k <= 64`; the pack's trained
/// `selector_top_k` of 16 stays the chain-walk reporting value, and is checked against the config by `shapes`).
pub const SELECTOR_LATTICE_K: usize = 64;
pub const MASK_TOKEN: i32 = 248070;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f64 = 1e7;
/// Tap rows per fc input row: 5 taps x 5120.
pub const FC_IN: usize = TAPS * HIDDEN;
/// Context positions the draft can ever look back over (its window plus a block of slack).
pub const CTX_KEEP: usize = DraftCtxLayout::WINDOW + 16;

enum ConvProj {
    /// In-memory FP8 E4M3 quantisation of the projection (`[out, in]`, both 128-aligned), half the bytes of F16 and the
    /// FP8 E4M3 kernel.
    Fp8(Fp8Weights),
    /// Dense fp16 fallback: shapes not both multiples of 128.
    F16(DevBuf),
}

struct ConvPair {
    /// f16 `[2, 2, hidden]`
    base: DevBuf,
    /// f16 `[hidden / 4, hidden]`, or its in-memory FP8 E4M3 quantisation
    proj: ConvProj,
}

impl ConvPair {
    /// `y = x @ proj^T` over `rows` bf16 rows of `hidden` columns, bf16 out.
    fn forward_proj(&self, x: &DevBuf, y: &mut DevBuf, rows: usize, hidden: usize, stream: &Stream) -> Result<(), ModelError> {
        match &self.proj {
            ConvProj::Fp8(w) => {
                w.forward_bf16(x, y, rows, stream).map_err(|e| ModelError::Config(format!("draft conv fp8: {e}")))
            }
            ConvProj::F16(w) => unsafe {
                glue::small_linear_f16w(cp(x), cp(w), mp(y), rows, hidden, 4 * (hidden / CONV_GROUP), stream)?;
                Ok(())
            },
        }
    }

    fn push<'a>(&'a self, v: &mut Vec<(String, &'a DevBuf)>, name: &str) {
        v.push((format!("{name}.base"), &self.base));
        match &self.proj {
            ConvProj::Fp8(w) => {
                for (part, b) in w.buffers() {
                    v.push((format!("{name}.proj.{part}"), b));
                }
            }
            ConvProj::F16(b) => v.push((format!("{name}.proj"), b)),
        }
    }
}

/// Whether the E4M3 prefill arm ([`Exl3Weights::forward_prefill_pinned_fp8`]) accepts a `k x n` layer at `rows` rows on a
/// device where `fp8_ok` says the arm exists (`prefill_fp8_ok`): the row count reaches the arm's threshold (`512`), the
/// shape is 128-aligned, and `k` fits the kernel's shared-memory row cap (`MAX_FP8_K`).
fn fp8_prefill_shape_ok(rows: usize, k: usize, n: usize, fp8_ok: bool, fp8_min: usize) -> bool {
    fp8_ok && rows >= fp8_min && k % 128 == 0 && n % 128 == 0 && k <= gb_cuda::exl3_linear::MAX_FP8_K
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
    /// room for the split's workspace (`None` runs the default plan).
    #[allow(clippy::too_many_arguments)] // the two scratch buffers of the two EXL3 paths, and the plan
    fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        ws: &mut DevBuf,
        pws: &mut DevBuf,
        plan: Option<DraftPlan>,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        match self {
            DraftLinear::Exl3(w) if rows > 128 => w.forward_prefill(x, y, rows, Dtype::BF16, pws, stream)?,
            DraftLinear::Exl3(w) => {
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
        stream: &Stream,
    ) -> Result<(), ModelError> {
        if let (DraftLinear::Fp8(a), DraftLinear::Fp8(b)) = (w1, w2) {
            return Fp8Weights::forward_pair_bf16(a, y1, b, y2, x, rows, stream)
                .map_err(|e| ModelError::Config(format!("draft fp8 pair: {e}")));
        }
        // EXL3 pair: one rotate-in, one grouped decode launch (both layers' blocks together) and one rotate-out across
        // the pair when the rows fit the batch decode path (a single 16-row block and small batches); otherwise two
        // independent forwards. Row-invariant and bit-identical to the two calls it replaces. With equal split-K plans
        // (`Some(p)`) the pair still batches: `forward_batch_plan` runs one 128-thread `wk = 4` launch a layer at the
        // planned split count, whose partials finish with one `rotate_out_sk_n` (the bits of two `forward_planned` calls).
        if let (DraftLinear::Exl3(a), DraftLinear::Exl3(b)) = (w1, w2) {
            let pair_rows = (1..=gb_cuda::exl3_split::BATCH_MAX_ROWS).contains(&rows);
            let even = a.k2() % 2 == 0 && b.k2() % 2 == 0;
            if plans.0.is_none() && plans.1.is_none() && a.k == b.k && even && pair_rows {
                let need = gb_cuda::exl3_split::batch_workspace_bytes(&[a, b], rows);
                if need != 0 && ws.bytes() >= need {
                    let mut ys: [&mut DevBuf; 2] = [y1, y2];
                    gb_cuda::exl3_split::forward_batch(
                        &[a, b],
                        &[x, x],
                        &mut ys,
                        rows,
                        Dtype::BF16,
                        Dtype::BF16,
                        true,
                        ws,
                        stream,
                    )
                    .map_err(ModelError::Cuda)?;
                    return Ok(());
                }
            } else if let (Some(pa), Some(pb)) = (plans.0, plans.1) {
                if pa == pb && a.k == b.k && even && pair_rows {
                    let need = gb_cuda::exl3_split::batch_workspace_bytes_planned(&[a, b], rows, pa.sk);
                    if need != 0 && ws.bytes() >= need {
                        let mut ys: [&mut DevBuf; 2] = [y1, y2];
                        gb_cuda::exl3_split::forward_batch_plan(
                            &[a, b],
                            &[x, x],
                            &mut ys,
                            rows,
                            Dtype::BF16,
                            Dtype::BF16,
                            pa.sk,
                            pa.wk,
                            ws,
                            stream,
                        )
                        .map_err(ModelError::Cuda)?;
                        return Ok(());
                    }
                }
            }
        }
        w1.forward(x, y1, rows, ws, pws, plans.0, stream)?;
        w2.forward(x, y2, rows, ws, pws, plans.1, stream)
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

/// The draft-only full-vocabulary head in Hadamard space: the target's already-rotated `lm_head` reconstructed
/// chunk-by-chunk at boot and packed into per-column, per-128-K-group symmetric signed INT4 (`bits = 4`) or INT3
/// (`bits = 3`) in the coalesced `[N/32, K/128, words, 32]` layout (`gb_cuda::dflash2::qhead_*`). At draft time
/// `rotate_in -> qhead_gemm -> rotate_out` replaces the 6-bit EXL3 head for the top-16 candidates only; the target's
/// verification head is untouched, so it changes no committed token.
struct DraftQHead {
    w_packed: DevBuf,
    scales: DevBuf,
    /// f16 `[max_rows, k]` rotated input.
    xh: DevBuf,
    /// f32 `[max_rows, n]` raw GEMM output before `rotate_out`.
    c_fp32: DevBuf,
    bits: u8,
    k: usize,
    n: usize,
    max_rows: usize,
}

impl DraftQHead {
    /// One head pass over `m` rows of `sel` (bf16 `[m, k]`) into `logits` (bf16 `[m, n]`): rotate the input into
    /// Hadamard space, multiply the packed Q4/Q3 copy, rotate the output back (bias included).
    fn forward(
        &mut self,
        sel: &DevBuf,
        head: &Exl3Weights,
        logits: &mut DevBuf,
        m: usize,
        stream: &Stream,
    ) -> Result<(), ModelError> {
        if m > self.max_rows || head.k != self.k || head.n != self.n {
            return Err(ModelError::Request(format!(
                "quantized draft head: {m} rows (scratch holds {}) or head {} x {} over {k} x {n}",
                self.max_rows,
                head.k,
                head.n,
                k = self.k,
                n = self.n
            )));
        }
        dflash2::qhead_rotate_in(sel, Dtype::BF16, head, &mut self.xh, m, stream)?;
        dflash2::qhead_gemm(&self.xh, &self.w_packed, &self.scales, &mut self.c_fp32, m, self.k, self.n, self.bits, stream)?;
        dflash2::qhead_rotate_out(&self.c_fp32, head, logits, Dtype::BF16, m, stream)?;
        Ok(())
    }
}

/// The column strips of a draft quantized head reconstructed per chunk: each chunk must hold at least 64 strips
/// (`Exl3Weights::select_strips`'s minimum, the floor that keeps its decode K split), so a tail shorter than 64
/// strips is folded into the chunk before it. Returns ascending half-open strip ranges covering `n_strips`.
fn qhead_chunks(n_strips: usize) -> Result<Vec<(usize, usize)>, ModelError> {
    const CHUNK: usize = 64;
    if n_strips < CHUNK {
        return Err(ModelError::Config(format!(
            "the quantized draft head needs at least {CHUNK} 128-column strips ({0} columns); this head has {n_strips}",
            CHUNK * 128
        )));
    }
    let mut chunks = Vec::new();
    let mut lo = 0usize;
    while lo < n_strips {
        let rem = n_strips - lo;
        let mut take = rem.min(CHUNK);
        if rem > take && rem - take < CHUNK {
            take = rem;
        }
        chunks.push((lo, lo + take));
        lo += take;
    }
    Ok(chunks)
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

pub struct Draft {
    /// The draft's shapes (see [`DraftGeom`]).
    pub geom: DraftGeom,
    fc: DraftLinear,
    hidden_norm: DevBuf,
    norm: DevBuf,
    layers: Vec<DraftLayer>,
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
    /// The draft-only Hadamard-space Q4/Q3 full-vocabulary head, when [`Draft::quantize_head`] has run.
    qhead: Option<DraftQHead>,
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
    /// Captured CUDA graphs for single-sequence `absorb_batch` (`n <= block`), keyed by `(n, row0, taps_ptr, stream_raw)`.
    absorb_graphs: HashMap<(usize, usize, usize, usize), Graph>,
    /// Pinned host staging block for coalesced async D2H readback of `[out_tokens | conf | margin]` in one sync.
    readback: Option<Block>,
}

/// Static launch geometry + buffer identity for one captured `propose_batch_scored` CUDA graph.
///
/// The graph bakes the device addresses and launch grids it was captured with, so the key must name every buffer the body
/// touches: the block input (`input`), the head's EXL3 buffers (`head`) and, when the restricted head is on, the strips it
/// reads (`use_sub`; `restrict_vocab` clears the map, so the strips' own addresses are covered by that reset rather than
/// by the key). All of these are fixed allocations of one `Draft` for its whole life, so the pointer identity is stable and
/// costs no recap. The number of sequences (`seqs`) sets the row count; `wants` does not key the graph because the
/// graph-enabled drafts run a full `block - 1` rows per sequence whatever each request asked for and slice the picks on
/// the host, so a round where the draft budget shrinks replays the same graph instead of instantiating another.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftGraphKey {
    seqs: usize,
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

/// Whether a draft of geometry `geom` stores its two conv projection weights (`attention_conv` / `mlp_conv`) as in-memory
/// FP8 E4M3: Muse-Glimmer's draft only. Every other production geometry (Qwen3.8, GLM-5.3, Flash-Next, Inkling-2-Mini,
/// Qwen4-35B-A3B) keeps the original origin/main F16 conv path bit for bit.
pub(crate) fn use_fp8_conv(geom: DraftGeom) -> bool {
    geom == DraftGeom::MUSE_GLIMMER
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
    if !pack.has_group(name) {
        if fp8 && n % FP8_TILE == 0 && k % FP8_TILE == 0 {
            let w = ctx.fp8_from_bf16(pack, &format!("{name}.weight"), n, k)?;
            *bytes += w.total_bytes();
            return Ok(DraftLinear::Fp8(w));
        }
        let w = ctx.raw16(pack, &format!("{name}.weight"), "BF16", &[n, k])?;
        *bytes += w.bytes();
        return Ok(DraftLinear::Bf16 { w, k, n });
    }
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

/// A conv projection is stored at FP8 E4M3 width only for a geometry whose [`use_fp8_conv`] says so (Muse-Glimmer) and
/// when both its output and input widths are multiples of 128 (`hidden = 6656` and `hidden / 4 = 1664` for Muse-Glimmer,
/// both exact); anything else keeps the dense fp16 path.
const CONV_FP8_ALIGN: usize = 128;

fn conv_fp8_eligible(geom: DraftGeom, n: usize, k: usize) -> bool {
    use_fp8_conv(geom) && n > 0 && k > 0 && n % CONV_FP8_ALIGN == 0 && k % CONV_FP8_ALIGN == 0
}

/// A 16-bit plain weight quantised to FP8 E4M3 + per-32x32 E8M0 scales on a loader thread. BF16 goes through
/// [`LoadCtx::fp8_from_bf16`]; F16 (an operator's EXL3 conversion keeps the conv tensors fp16) is widened to bf16 first.
fn fp8_from_16bit<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, name: &str, n: usize, k: usize) -> Result<Fp8Weights, ModelError> {
    match pack.ck.plain.get(name).map(|e| e.dtype.as_str()) {
        Some("BF16") => ctx.fp8_from_bf16(pack, name, n, k),
        Some("F16") => {
            let _ = pack.entry(name, "F16", &[n, k])?;
            let w_len = n * k;
            let s_len = (n / FP8_TILE) * (k / FP8_TILE);
            let name_owned = name.to_string();
            let buf = ctx.computed(w_len + s_len, move || {
                let v = pack.f16(&name_owned, &[n, k])?;
                // f16 bits -> f32 -> bf16 bits (round to nearest, ties to even), then the shared host packer.
                let raw: Vec<u8> = v
                    .iter()
                    .flat_map(|&b| {
                        let f = gb_exl3::f16::f16_to_f64(b) as f32;
                        let u = f.to_bits();
                        let lsb = (u >> 16) & 1;
                        (((u.wrapping_add(0x7FFF + lsb)) >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                let (mut w, s) = pack_bf16(n, k, &raw).map_err(|e| ModelError::Config(format!("{name_owned}: {e}")))?;
                w.extend_from_slice(&s);
                Ok(w)
            })?;
            let w_buf = buf.subview(0, w_len);
            let s_buf = buf.subview(w_len, s_len);
            Fp8Weights::from_buffers(n, k, w_buf, s_buf).map_err(|e| ModelError::Config(format!("{name}: {e}")))
        }
        other => Err(ModelError::Config(format!("draft {name}: expected BF16 or F16, found {}", other.unwrap_or("nothing")))),
    }
}

fn conv_pair<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    p: &str,
    which: &str,
    hidden: usize,
    geom: DraftGeom,
    bytes: &mut usize,
) -> Result<ConvPair, ModelError> {
    let base = f16_dev(ctx, pack, &format!("{p}{which}.base_kernel"), &[2, 2, hidden], bytes)?;
    let name = format!("{p}{which}.kernel_projection.weight");
    let n = 4 * (hidden / CONV_GROUP);
    let proj = if conv_fp8_eligible(geom, n, hidden) {
        let w = fp8_from_16bit(ctx, pack, &name, n, hidden)?;
        *bytes += w.total_bytes();
        ConvProj::Fp8(w)
    } else {
        ConvProj::F16(f16_dev(ctx, pack, &name, &[n, hidden], bytes)?)
    };
    Ok(ConvPair { base, proj })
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
                c.push(&mut v, &format!("{p}.{n}"));
            }
        }
        v.push(("sel_proj".into(), &self.sel_proj));
        v.push(("pred".into(), &self.pred));
        v.push(("succ".into(), &self.succ));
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
        let mut bytes = 0usize;
        let fc = load_linear(ctx, pack, "fc", fc_in, hidden, &mut bytes, fp8)?;
        let hidden_norm = f32_dev(ctx, pack, "hidden_norm.weight", &[hidden])?;
        let norm = f32_dev(ctx, pack, "norm.weight", &[hidden])?;
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("layers.{l}.");
            layers.push(DraftLayer {
                input_norm: f32_dev(ctx, pack, &format!("{p}input_layernorm.weight"), &[hidden])?,
                post_norm: f32_dev(ctx, pack, &format!("{p}post_attention_layernorm.weight"), &[hidden])?,
                q: load_linear(ctx, pack, &format!("{p}self_attn.q_proj"), hidden, q_heads * HEAD_DIM, &mut bytes, fp8)?,
                k: load_linear(ctx, pack, &format!("{p}self_attn.k_proj"), hidden, kv_heads * HEAD_DIM, &mut bytes, fp8)?,
                v: load_linear(ctx, pack, &format!("{p}self_attn.v_proj"), hidden, kv_heads * HEAD_DIM, &mut bytes, fp8)?,
                o: load_linear(ctx, pack, &format!("{p}self_attn.o_proj"), q_heads * HEAD_DIM, hidden, &mut bytes, fp8)?,
                q_norm: f32_dev(ctx, pack, &format!("{p}self_attn.q_norm.weight"), &[HEAD_DIM])?,
                k_norm: f32_dev(ctx, pack, &format!("{p}self_attn.k_norm.weight"), &[HEAD_DIM])?,
                gate: load_linear(ctx, pack, &format!("{p}mlp.gate_proj"), hidden, intermediate, &mut bytes, fp8)?,
                up: load_linear(ctx, pack, &format!("{p}mlp.up_proj"), hidden, intermediate, &mut bytes, fp8)?,
                down: load_linear(ctx, pack, &format!("{p}mlp.down_proj"), intermediate, hidden, &mut bytes, fp8)?,
                attn_conv: conv_pair(ctx, pack, &p, "attention_conv", hidden, geom, &mut bytes)?,
                mlp_conv: conv_pair(ctx, pack, &p, "mlp_conv", hidden, geom, &mut bytes)?,
            });
        }
        let sel_proj = f16_dev(ctx, pack, "candidate_selector.hidden_projection.weight", &[SELECTOR_RANK, hidden], &mut bytes)?;
        let pred = codebook(ctx, pack, "candidate_selector.predecessor_codebook", &[vocab, SELECTOR_RANK], &mut bytes)?;
        let succ = codebook(ctx, pack, "candidate_selector.successor_codebook", &[vocab, SELECTOR_RANK], &mut bytes)?;
        let layout = DraftCtxLayout::with_kv_heads(slots, kv_heads);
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
        let fp8_prefill = (
            geom == DraftGeom::MUSE_GLIMMER && gb_cuda::exl3_linear::prefill_fp8_ok(),
            gb_cuda::exl3_linear::prefill_fp8_min_rows(),
        );
        let max_seqs = slots.clamp(1, MAX_DRAFT_SEQS.min(128 / block));
        let (nb, nd) = (max_seqs * block, max_seqs * (block - 1));
        // the head's logits rows: `vocab` wide, or the head's own width when the geometry says it is stored wider
        let head_w = if geom.head_cols > 0 { geom.head_cols } else { vocab };
        // the split-K decode plans of the device's SM count, and the workspace their splits need at the decode row counts
        let plans = DraftPlans::for_shapes(&shapes, gb_cuda::rt::sm_count(), geom);
        let pair_rows = block.min(gb_cuda::exl3_split::BATCH_MAX_ROWS);
        let batch_pair_ws = layers
            .first()
            .map(|l| {
                let mut w = 0usize;
                for (a, b, plan) in [(&l.k, &l.v, plans.kv), (&l.gate, &l.up, plans.gate_up)] {
                    if let (DraftLinear::Exl3(a), DraftLinear::Exl3(b)) = (a, b) {
                        if a.k == b.k {
                            w = w.max(gb_cuda::exl3_split::batch_workspace_bytes(&[a, b], pair_rows));
                            if let Some(p) = plan.filter(|_| a.k2() % 2 == 0 && b.k2() % 2 == 0) {
                                w = w.max(gb_cuda::exl3_split::batch_workspace_bytes_planned(&[a, b], pair_rows, p.sk));
                            }
                        }
                    }
                }
                w
            })
            .unwrap_or(0);
        let ws_bytes = shapes
            .iter()
            .map(|&(k, n)| linear_workspace_bytes(max_ctx_rows.min(128).max(nb), k, n, 4))
            .max()
            .unwrap_or(0)
            .max(plans.workspace_bytes(nb, &shapes))
            .max(linear_workspace_bytes(nd, hidden, head_w, head_bits))
            .max(batch_pair_ws);
        // prefill scratch: the FP16 pinned arm for every shape, plus the E4M3 arm's scratch for Muse-Glimmer's `fc` when
        // that arm accepts its shape (the FP8 arm never uses the FP16 scratch, but other projections still do).
        let pws_bytes = shapes
            .iter()
            .map(|&(k, n)| {
                let mut b = prefill_scratch_bytes(max_ctx_rows, k, n);
                if geom == DraftGeom::MUSE_GLIMMER && fp8_prefill_shape_ok(max_ctx_rows, k, n, fp8_prefill.0, fp8_prefill.1) {
                    b = b.max(gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(max_ctx_rows, k, n));
                }
                b
            })
            .max()
            .unwrap_or(0);
        let z = |n: usize| DevBuf::zeroed(n);
        let d = Self {
            geom,
            fc,
            hidden_norm,
            norm,
            layers,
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
            attn_ws: z(dflash2::attn_workspace_bytes(max_seqs, DraftCtxLayout::WINDOW, q_heads, block))?,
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
            sel: z(nd * hidden * 2)?,
            logits: z(nd * head_w * 2)?,
            top_ids: z(nd * SELECTOR_LATTICE_K * 4)?,
            top_vals: z(nd * SELECTOR_LATTICE_K * 4)?,
            top_ws: z(if geom.head_valid > 0 {
                glue::topk_valid_workspace_bytes(nd, geom.head_valid, SELECTOR_LATTICE_K)
            } else {
                glue::topk_workspace_bytes(nd, vocab, SELECTOR_LATTICE_K)
            })?,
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
            qhead: None,
            adaptive_min: None,
            restrict_times: None,
            head_rounds: [0; 2],
            capture_lattice: false,
            edge: None,
            propose_graphs: HashMap::new(),
            propose_graph_disabled: false,
            absorb_graphs: HashMap::new(),
            readback: Block::alloc_mapped_host(3 * nd * 4).ok(),
        };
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
        assert!(n <= DraftCtxLayout::WINDOW && dk.len() == LAYERS && dv.len() == LAYERS);
        for (layer, (k, v)) in dk.iter_mut().zip(dv.iter_mut()).enumerate() {
            for (off, bytes, at) in self.ring_segments(slot, lo, n) {
                let dst = snap * DraftCtxLayout::WINDOW * self.geom.ring_row_bytes() + at;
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
        assert!(n <= DraftCtxLayout::WINDOW && dk.len() == LAYERS && dv.len() == LAYERS);
        let segs = self.ring_segments(slot, lo, n);
        for (layer, (k, v)) in dk.iter().zip(dv.iter()).enumerate() {
            let (rk, rv) = self.cache.kv_mut(layer);
            for &(off, bytes, at) in &segs {
                let src = snap * DraftCtxLayout::WINDOW * self.geom.ring_row_bytes() + at;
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
        if items.iter().any(|a| a.n >= DraftCtxLayout::DEFAULT_CAP) {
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
        // the absorb and propose CUDA graphs cover the Qwen4-35B-A3B (8-row block) and Muse-Glimmer-1.5 (16-row block)
        // drafts; every other DFlash draft keeps its eager launches
        let can_graph = matches!(self.geom, DraftGeom::QWEN4_MOE | DraftGeom::MUSE_GLIMMER)
            && !self.propose_graph_disabled
            && items.len() == 1
            && n <= self.block
            && std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true);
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
            fc.forward(fc_in, ctx, n, ws, pws, plans.fc, stream)?;
            unsafe {
                glue::rmsnorm(cp(ctx), cp(hidden_norm), mp(ctx), n, hidden, geom.eps, stream)?;
            }
            for (l, layer) in layers.iter().enumerate() {
                DraftLinear::forward_pair(&layer.k, kproj, &layer.v, vproj, ctx, n, ws, pws, (plans.kv, plans.kv), stream)?;
                cache.write_ctx(l, kproj, vproj, &layer.k_norm, ctx_pos, ctx_slot, n, geom.eps, geom.rope_theta, stream)?;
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
        if n == 0 {
            return Ok(());
        }
        if n > self.max_ctx_rows || n >= self.cache.layout.cap {
            return Err(ModelError::Request(format!(
                "absorbing {n} context rows at once; the draft takes {} (ring {})",
                self.max_ctx_rows, self.cache.layout.cap
            )));
        }
        let Draft { geom, fc, hidden_norm, layers, cache, ctx, kproj, vproj, ws, pws, plans, .. } = self;
        if taps.bytes() < n * geom.fc_in() * 2 || positions.bytes() < n * 4 || slots.bytes() < n * 4 {
            return Err(ModelError::Request(format!("absorb_device: buffers shorter than {n} rows")));
        }
        // Muse-Glimmer's `fc` prefill takes the E4M3 tensor-core arm when the device, row count and shape accept it
        // (the same eligibility as the trunk's `linear_bf16_planned`); every other draft and the narrower `n` calls keep
        // the FP16 pinned/decode arm it has always run.
        let fc_fp8 = match fc {
            DraftLinear::Exl3(w) => {
                *geom == DraftGeom::MUSE_GLIMMER
                    && fp8_prefill_shape_ok(
                        n,
                        w.k,
                        w.n,
                        gb_cuda::exl3_linear::prefill_fp8_ok(),
                        gb_cuda::exl3_linear::prefill_fp8_min_rows(),
                    )
                    && pws.bytes() >= gb_cuda::exl3_linear::prefill_fp8_scratch_bytes(n, w.k, w.n)
            }
            _ => false,
        };
        if fc_fp8 {
            if let DraftLinear::Exl3(w) = fc {
                w.forward_prefill_pinned_fp8(taps, ctx, n, Dtype::BF16, pws, stream)?;
            }
        } else {
            fc.forward(taps, ctx, n, ws, pws, plans.fc, stream)?;
        }
        unsafe {
            glue::rmsnorm(cp(ctx), cp(hidden_norm), mp(ctx), n, geom.hidden, geom.eps, stream)?;
        }
        for (l, layer) in layers.iter().enumerate() {
            layer.k.forward(ctx, kproj, n, ws, pws, plans.kv, stream)?;
            layer.v.forward(ctx, vproj, n, ws, pws, plans.kv, stream)?;
            cache.write_ctx(l, kproj, vproj, &layer.k_norm, positions, slots, n, geom.eps, geom.rope_theta, stream)?;
        }
        Ok(())
    }

    /// Bytes of one slot's whole context ring (every layer's K and V, all `cap` positions): what [`Draft::move_slot_ring`] moves.
    pub fn slot_ring_bytes(&self) -> usize {
        LAYERS * 2 * self.cache.layout.cap * Self::RING_ROW_BYTES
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
        let per = self.cache.layout.cap * Self::RING_ROW_BYTES;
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

    /// Collect the target `head`'s full `k x n` `lm_head` into the draft-only Hadamard-space quantized copy at `bits`
    /// (`4`: INT4 `[-7, 7]` scale `amax / 7`, about `693.6 MB` for `6656 x 202112`; `3`: INT3 `[-3, 3]` scale
    /// `amax / 3`, about `525.5 MB`), plus its `rotate_in`/`rotate_out` scratch (`xh` f16 `[max_rows, k]`, `c_fp32`
    /// f32 `[max_rows, n]`). The head's `W_q` is already Hadamard-rotated (near-IID Gaussian), so no weight rotation is
    /// applied: `W_q` is reconstructed 64-strip (8,192-column) chunks at boot via [`Exl3Weights::select_strips`] and
    /// packed into `[N/32, K/128, words, 32]` (lane innermost, 100% coalesced). The verify head is untouched: at draft
    /// time every row runs `rotate_in -> qhead_gemm -> rotate_out` into the bf16 `logits` for the top-16 candidates.
    /// Clears the captured propose graphs (the head's launches changed); returns the bytes allocated.
    pub fn quantize_head(&mut self, head: &Exl3Weights, bits: u8, st: &Stream) -> Result<usize, ModelError> {
        if dflash2::qhead_words(bits).is_none() {
            return Err(ModelError::Config(format!("the quantized draft head takes bits = 3 or 4, given {bits}")));
        }
        let head_w = if self.geom.head_cols > 0 { self.geom.head_cols } else { self.geom.vocab };
        if head.k == 0 || head.n == 0 || head.k != self.geom.hidden || head.n != head_w || head.k % 128 != 0 || head.n % 128 != 0
        {
            return Err(ModelError::Config(format!(
                "the quantized draft head takes the target head's {} rows over {} columns (the draft reads {head_w}), \
                 not {} x {}",
                self.geom.hidden, head_w, head.k, head.n
            )));
        }
        if head.k2 % 2 != 0 {
            return Err(ModelError::Config(format!(
                "the quantized draft head needs a whole-bit EXL3 head (k2 even); this head's k2 is {}",
                head.k2
            )));
        }
        let chunks = qhead_chunks(head.n / 128)?;
        let max_rows = self.max_seqs * (self.block - 1);
        let packed_bytes = dflash2::qhead_packed_bytes(head.k, head.n, bits).expect("bits checked above");
        let scales_bytes = dflash2::qhead_scales_bytes(head.k, head.n);
        let xh_bytes = max_rows * head.k * 2;
        let c_bytes = max_rows * head.n * 4;
        let max_cols = chunks.iter().map(|&(lo, hi)| (hi - lo) * 128).max().unwrap_or(0);
        let mut w_packed = DevBuf::zeroed(packed_bytes)?;
        let mut scales = DevBuf::zeroed(scales_bytes)?;
        let xh = DevBuf::zeroed(xh_bytes)?;
        let c_fp32 = DevBuf::zeroed(c_bytes)?;
        // One reconstructed-chunk buffer, reused across chunks: its peak is the largest chunk's fp16 W_q (109 MB for a
        // 64-strip chunk of 6656 x 202112, 182 MB for the 107-strip tail chunk), beside the strip copy's trellis.
        let mut wq = DevBuf::zeroed(head.k * max_cols * 2)?;
        for &(lo, hi) in &chunks {
            let wchunk = head.select_strips(&[(lo, hi)])?;
            wchunk.reconstruct(&mut wq, st)?;
            dflash2::qhead_pack(&wq, &mut w_packed, &mut scales, head.k, wchunk.n, lo * 128, bits, st)?;
            // settle each chunk before its strip copy and the temporary construction are dropped
            st.sync()?;
        }
        self.propose_graphs.clear();
        let bytes = packed_bytes + scales_bytes + xh_bytes + c_bytes;
        self.qhead = Some(DraftQHead { w_packed, scales, xh, c_fp32, bits, k: head.k, n: head.n, max_rows });
        Ok(bytes)
    }

    /// Bits per weight of the draft-only quantized full-vocabulary head (3 or 4), or None when it is not active.
    pub fn qhead_bits(&self) -> Option<u8> {
        self.qhead.as_ref().map(|q| q.bits)
    }

    /// Drop the draft-only quantized head (back to the EXL3 full head or the restricted sub-head).
    pub fn clear_qhead(&mut self) {
        self.propose_graphs.clear();
        self.qhead = None;
    }

    /// Capture every round's selector lattice into [`Picked::lattice`] (what draft trees are searched over). Allocates the edge buffer now,
    /// so a server that calls it before its memory plan has the 114 KB counted (the plan measures what is free after it).
    /// Bytes of the selector-lattice edge buffer (`enable_lattice` allocates it lazily; the admission adds it to the tree
    /// budget so the widened 64-wide lattice is accounted for before boot).
    pub fn lattice_scratch_bytes(&self) -> usize {
        self.max_seqs * (self.block - 1) * SELECTOR_LATTICE_K * SELECTOR_LATTICE_K * 4
    }

    pub fn enable_lattice(&mut self) -> Result<(), ModelError> {
        if self.edge.is_none() {
            self.edge = Some(DevBuf::zeroed(self.max_seqs * (self.block - 1) * SELECTOR_LATTICE_K * SELECTOR_LATTICE_K * 4)?);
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
    pub fn coverage(&self, ids: &[u32]) -> f32 {
        self.sub.as_ref().map_or(1.0, |s| coverage_of(&s.ranges, ids))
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
        // the target samples draft i (absolute position p + 1 + i) with its keyed sampler; the walk uses the same draw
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
        // The graph-enabled drafts run a full `block - 1` head/walk rows per sequence whatever each request asked for:
        // the 5-layer block, head, top-k and walk then have one launch geometry for every `want`, so a round that
        // shrinks its draft budget replays the captured graph instead of instantiating another; the picks are sliced
        // on the host to each sequence's `want`. Other drafts run only the rows their requests need.
        // Muse-Glimmer tree drafting: the fill-cap tree gives a stream at most `(cap - 1) / n` nodes (7 at 4 streams, 10
        // at 3, the 32-row bucket), so the head/walk rows a graph runs follow the stream count (which the graph key
        // holds): 4 streams read 28 lattice rows instead of 60 and 3 streams 30 instead of 45, for the very same rows
        // 1..7 / 1..10 bit for bit (every head/walk row is row-invariant; the slots' `want` is clamped to it).
        let out_wants: Vec<usize> = reqs.iter().map(|r| r.want.clamp(1, block - 1)).collect();
        let muse_rows = match n {
            0..=2 => block - 1,
            3 => (block - 1).min(10),
            _ => (block - 1).min(7),
        };
        let row_wants: Vec<usize> = if matches!(self.geom, DraftGeom::QWEN4_MOE | DraftGeom::MUSE_GLIMMER) {
            if self.geom == DraftGeom::MUSE_GLIMMER {
                vec![muse_rows; n]
            } else {
                vec![block - 1; n]
            }
        } else {
            out_wants.clone()
        };
        let out_wants: Vec<usize> = out_wants.iter().zip(&row_wants).map(|(&w, &r)| w.min(r)).collect();
        let mut row_off = Vec::with_capacity(n + 1);
        row_off.push(0i32);
        for &w in &row_wants {
            row_off.push(row_off.last().unwrap() + w as i32);
        }
        bind_stage_stream(&mut self.propose_stage_stream, stream);
        if self.propose_stage.queued() != 0 {
            // An earlier error may have skipped the round's final sync; retire those buffers before their reuse.
            self.propose_stage.sync(stream)?;
        }
        self.propose_stage.upload(&mut self.ids, &ids, stream)?;
        self.propose_stage.upload(&mut self.pos, &pos, stream)?;
        self.propose_stage.upload(&mut self.anchor, &anchors, stream)?;
        self.propose_stage.upload(&mut self.slot_a, &slots, stream)?;
        self.propose_stage.upload(&mut self.p_a, &ps, stream)?;
        self.propose_stage.upload(&mut self.walk, &walks, stream)?;
        self.propose_stage.upload(&mut self.row_off, &row_off, stream)?;
        // the restricted head runs when there is one and, if it is adaptive, when every sequence is writing text it can reach
        let use_sub = self.sub.is_some() && self.adaptive_min.is_none_or(|min| reqs.iter().all(|r| r.coverage >= min));
        // the quantized full-vocabulary head runs whenever the restricted head is not taking the round
        let use_qhead = !use_sub && self.qhead.is_some();
        let capture = self.capture_lattice;
        if capture && self.edge.is_none() {
            self.edge = Some(DevBuf::zeroed(self.max_seqs * (self.block - 1) * SELECTOR_LATTICE_K * SELECTOR_LATTICE_K * 4)?);
            self.propose_graphs.clear();
        }
        let nd = row_off[n] as usize;
        self.head_rounds[use_sub as usize] += 1;

        let graph_key = DraftGraphKey {
            seqs: n,
            use_sub,
            capture,
            input_ptr: match input {
                BlockInput::Embed(e) => e.ptr() as usize,
                BlockInput::Rows(r) => r.ptr() as usize,
            },
            head_ptr: head.buffers()[0].1.ptr() as usize,
            stream_raw: stream.raw() as usize,
        };
        let can_graph = matches!(self.geom, DraftGeom::QWEN4_MOE | DraftGeom::MUSE_GLIMMER)
            && !self.propose_graph_disabled
            && std::env::var("REXL3_GRAPHS").map(|v| v != "0").unwrap_or(true);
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
                qhead,
                edge,
                propose_graphs,
                propose_graph_disabled,
                ..
            } = self;
            let rows = n * block;
            let (hidden, eps) = (geom.hidden, geom.eps);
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
                    layer.attn_conv.forward_proj(h, dynv, rows, hidden, stream)?;
                    dflash2::dynconv(h, dynv, &layer.attn_conv.base, 0, n, block, hidden, CONV_GROUP, None, y, stream)?;
                    layer.q.forward(y, qb, rows, ws, pws, plans.q, stream)?;
                    DraftLinear::forward_pair(&layer.k, kb, &layer.v, vb, y, rows, ws, pws, (plans.kv, plans.kv), stream)?;
                    unsafe {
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
                        DraftCtxLayout::DEFAULT_CAP,
                        DraftCtxLayout::WINDOW,
                        block,
                        geom.block_causal,
                        attn_ws,
                        att,
                        stream,
                    )?;
                    layer.o.forward(att, o, rows, ws, pws, plans.o, stream)?;
                    dflash2::dynconv(o, dynv, &layer.attn_conv.base, 1, n, block, hidden, CONV_GROUP, Some(x), x2, stream)?;
                    // Step 1: read `x2`, write `x`. Every layer returns to `x` with zero pointer swaps.
                    unsafe {
                        glue::rmsnorm(cp(x2), cp(&layer.post_norm), mp(h), rows, hidden, eps, stream)?;
                    }
                    layer.mlp_conv.forward_proj(h, dynv, rows, hidden, stream)?;
                    dflash2::dynconv(h, dynv, &layer.mlp_conv.base, 0, n, block, hidden, CONV_GROUP, None, y, stream)?;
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
                        stream,
                    )?;
                    unsafe {
                        glue::swiglu(cp(g), cp(u), mp(sw), rows * geom.intermediate, stream)?;
                    }
                    layer.down.forward(sw, o, rows, ws, pws, plans.down, stream)?;
                    dflash2::dynconv(o, dynv, &layer.mlp_conv.base, 1, n, block, hidden, CONV_GROUP, Some(x2), x, stream)?;
                }
                unsafe {
                    glue::rmsnorm(cp(x), cp(norm), mp(h), rows, hidden, eps, stream)?;
                    let mut at = 0usize;
                    for (s, &want) in row_wants.iter().enumerate() {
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
                if use_sub {
                    let sub = sub.as_mut().expect("use_sub implies a restricted head");
                    sub.w.forward(sel, &mut sub.logits, nd, Dtype::BF16, Dtype::BF16, &mut sub.ws, stream)?;
                    unsafe {
                        glue::topk(
                            cp(&sub.logits),
                            nd,
                            sub.w.n,
                            SELECTOR_LATTICE_K,
                            mp(top_ids),
                            mp(top_vals),
                            mp(top_ws),
                            top_ws.bytes(),
                            stream,
                        )?;
                    }
                    dflash2::remap_ids(top_ids, nd * SELECTOR_LATTICE_K, &sub.ranges, stream)?;
                } else if let Some(qh) = qhead.as_mut().filter(|_| use_qhead) {
                    qh.forward(sel, head, logits, nd, stream)?;
                    unsafe {
                        if geom.head_valid > 0 {
                            glue::topk_valid(
                                cp(logits),
                                nd,
                                qh.n,
                                geom.head_valid,
                                SELECTOR_LATTICE_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        } else {
                            glue::topk(
                                cp(logits),
                                nd,
                                vocab,
                                SELECTOR_LATTICE_K,
                                mp(top_ids),
                                mp(top_vals),
                                mp(top_ws),
                                top_ws.bytes(),
                                stream,
                            )?;
                        }
                    }
                } else if geom.head_valid > 0 {
                    // a head stored wider than the sampled vocabulary: the top-k reads its first `head_valid` columns only
                    head.forward(sel, logits, nd, Dtype::BF16, Dtype::BF16, ws, stream)?;
                    unsafe {
                        glue::topk_valid(
                            cp(logits),
                            nd,
                            head.n,
                            geom.head_valid,
                            SELECTOR_LATTICE_K,
                            mp(top_ids),
                            mp(top_vals),
                            mp(top_ws),
                            top_ws.bytes(),
                            stream,
                        )?;
                    }
                } else {
                    head.forward(sel, logits, nd, Dtype::BF16, Dtype::BF16, ws, stream)?;
                    unsafe {
                        glue::topk(
                            cp(logits),
                            nd,
                            vocab,
                            SELECTOR_LATTICE_K,
                            mp(top_ids),
                            mp(top_vals),
                            mp(top_ws),
                            top_ws.bytes(),
                            stream,
                        )?;
                    }
                }
                if geom.unary_softcap > 0.0 {
                    gb_cuda::muse_glimmer::scale_softcap(
                        top_vals,
                        nd,
                        SELECTOR_LATTICE_K,
                        SELECTOR_LATTICE_K,
                        geom.unary_scale,
                        geom.unary_softcap,
                        stream,
                    )?;
                }
                unsafe {
                    glue::small_linear_f16w(cp(sel), cp(sel_proj), mp(gate), nd, hidden, SELECTOR_RANK, stream)?;
                }
                if capture {
                    // Tree drafting: fill the lattice edges first (the edge kernel runs the walk's own arithmetic), then
                    // walk it without reading either codebook — same tokens/scores/margin bit for bit, ~2 ms less a round.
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
                        SELECTOR_LATTICE_K,
                        SELECTOR_RANK,
                        row_off_d,
                        edge,
                        stream,
                    )?;
                    dflash2::selector_walk_edges(
                        anchor_d,
                        top_ids,
                        top_vals,
                        &*edge,
                        n,
                        nd,
                        SELECTOR_LATTICE_K,
                        out_tokens,
                        Some(walk),
                        row_off_d,
                        geom.select_softcap,
                        Some(conf),
                        Some(margin),
                        stream,
                    )?;
                } else {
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
                        SELECTOR_LATTICE_K,
                        SELECTOR_RANK,
                        out_tokens,
                        Some(walk),
                        row_off_d,
                        geom.select_softcap,
                        Some(conf),
                        Some(margin),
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
        let mut t = vec![0i32; nd];
        let mut c = vec![0f32; nd];
        let mut m = vec![0f32; nd];
        if let Some(ref rb) = self.readback {
            let b = nd * 4;
            unsafe {
                stream.memcpy_d2h_async(rb.host_ptr_at(0), self.out_tokens.ptr().cast_const(), b)?;
                stream.memcpy_d2h_async(rb.host_ptr_at(b), self.conf.ptr().cast_const(), b)?;
                stream.memcpy_d2h_async(rb.host_ptr_at(2 * b), self.margin.ptr().cast_const(), b)?;
            }
            self.propose_stage.sync(stream)?;
            unsafe {
                std::ptr::copy_nonoverlapping(rb.host_ptr_at(0) as *const i32, t.as_mut_ptr(), nd);
                std::ptr::copy_nonoverlapping(rb.host_ptr_at(b) as *const f32, c.as_mut_ptr(), nd);
                std::ptr::copy_nonoverlapping(rb.host_ptr_at(2 * b) as *const f32, m.as_mut_ptr(), nd);
            }
        } else {
            self.propose_stage.sync(stream)?;
            self.out_tokens.download(&mut t)?;
            self.conf.download(&mut c)?;
            self.margin.download(&mut m)?;
        }
        let lat = if capture {
            let mut ids = vec![0i32; nd * SELECTOR_LATTICE_K];
            self.top_ids.download(&mut ids)?;
            let mut vals = vec![0f32; nd * SELECTOR_LATTICE_K];
            self.top_vals.download(&mut vals)?;
            let mut ed = vec![0f32; nd * SELECTOR_LATTICE_K * SELECTOR_LATTICE_K];
            self.edge.as_ref().expect("allocated above").download(&mut ed)?;
            Some((ids, vals, ed))
        } else {
            None
        };
        Ok((0..n)
            .map(|s| {
                let a = row_off[s] as usize;
                let b = a + out_wants[s];
                let k = SELECTOR_LATTICE_K;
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
    want("rms_norm_eps", &[&["rms_norm_eps"]], g.eps as f64);
    want("rope_theta", &[&["rope_parameters", "rope_theta"], &["rope_theta"]], g.rope_theta);
    want("sliding_window", &[&["sliding_window"]], DraftCtxLayout::WINDOW as f64);
    want("vocab_size", &[&["vocab_size"]], g.vocab as f64);
    want("block_size", &[&["dflash_config", "block_size"]], g.block_size as f64);
    want("conv_group_size", &[&["dflash_config", "conv_group_size"]], CONV_GROUP as f64);
    want("conv_kernel_size", &[&["dflash_config", "conv_kernel_size"]], 2.0);
    want("mask_token_id", &[&["dflash_config", "mask_token_id"]], g.mask_token as f64);
    want("selector_rank", &[&["dflash_config", "selector_rank"]], SELECTOR_RANK as f64);
    want("selector_top_k", &[&["dflash_config", "selector_top_k"]], SELECTOR_TOP_K as f64);
    let arch = cfg.get("architectures").and_then(|a| a.get(0)).and_then(serde_json::Value::as_str);
    if arch != Some("DFlash2DraftModel") {
        bad.push(format!("architecture {arch:?} (expected \"DFlash2DraftModel\")"));
    }
    if cfg.get("is_causal").and_then(serde_json::Value::as_bool) != Some(g.config_causal) {
        bad.push(format!("is_causal {:?} (expected {})", cfg.get("is_causal"), g.config_causal));
    }
    let taps: Option<Vec<usize>> = cfg
        .get("dflash_config")
        .and_then(|d| d.get("target_layer_ids"))
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_u64).map(|x| x as usize).collect());
    if taps.as_deref() != Some(g.taps()) {
        bad.push(format!("target_layer_ids {taps:?} (expected {:?})", g.taps()));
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
    let linear = |name: &str, k: usize, n: usize, bad: &mut Vec<String>| match pack.ck.groups.get(name) {
        Some(gr) if (gr.k, gr.n) != (k, n) => {
            bad.push(format!("{name}: EXL3 group K={} N={} (expected K={k} N={n})", gr.k, gr.n))
        }
        Some(_) => {}
        None => plain(&format!("{name}.weight"), &["BF16"], &[n, k], bad),
    };
    let h = g.hidden;
    let sixteen = ["F16", "BF16"];
    linear("fc", g.fc_in(), h, &mut bad);
    plain("hidden_norm.weight", &["BF16"], &[h], &mut bad);
    plain("norm.weight", &["BF16"], &[h], &mut bad);
    for l in 0..LAYERS {
        let p = format!("layers.{l}.");
        plain(&format!("{p}input_layernorm.weight"), &["BF16"], &[h], &mut bad);
        plain(&format!("{p}post_attention_layernorm.weight"), &["BF16"], &[h], &mut bad);
        plain(&format!("{p}self_attn.q_norm.weight"), &["BF16"], &[HEAD_DIM], &mut bad);
        plain(&format!("{p}self_attn.k_norm.weight"), &["BF16"], &[HEAD_DIM], &mut bad);
        linear(&format!("{p}self_attn.q_proj"), h, g.q_heads * HEAD_DIM, &mut bad);
        linear(&format!("{p}self_attn.k_proj"), h, g.kv_heads * HEAD_DIM, &mut bad);
        linear(&format!("{p}self_attn.v_proj"), h, g.kv_heads * HEAD_DIM, &mut bad);
        linear(&format!("{p}self_attn.o_proj"), g.q_heads * HEAD_DIM, h, &mut bad);
        linear(&format!("{p}mlp.gate_proj"), h, g.intermediate, &mut bad);
        linear(&format!("{p}mlp.up_proj"), h, g.intermediate, &mut bad);
        linear(&format!("{p}mlp.down_proj"), g.intermediate, h, &mut bad);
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
            // The conv projections are quantised in memory to FP8 E4M3 only for Muse-Glimmer's geometry, whatever the
            // draft's linear gate (`load_linear`'s `fp8`) says: the loader and this sizing read one predicate, and the
            // geometry is recovered from the conv tensor's `[4 * (hidden / 16), hidden]` shape so the arena matches the
            // loader for every draft pack.
            let is_fp8_conv = e.shape.len() == 2
                && (e.dtype == "BF16" || e.dtype == "F16")
                && name.starts_with("layers.")
                && name.ends_with("kernel_projection.weight")
                && DraftGeom::KNOWN
                    .iter()
                    .copied()
                    .find(|g| e.shape[1] == g.hidden && e.shape[0] == 4 * (g.hidden / CONV_GROUP))
                    .is_some_and(|g| conv_fp8_eligible(g, e.shape[0], e.shape[1]));
            if is_fp8_linear || is_fp8_conv {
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
            "dflash_config": {"block_size": g.block_size, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": g.mask_token,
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
        // Muse-Glimmer's k/v (6656 x 1024, 8 N tiles): the old plan took sk=4 wk=8 = 32 CTAs on 48 SMs; the nearest
        // valid plan at or above one wave is sk=8 wk=4 = 64 CTAs (416 % 32 == 0). sk=6/12 do not divide 416.
        let kv = draft_plan(6656, 1024, 48).expect("Muse-Glimmer's k/v splits on a GB10");
        assert_eq!((kv.sk, kv.wk), (8, 4), "{kv:?}");
        assert_eq!((6656 / 16) % (kv.sk * kv.wk), 0);
        assert!(8 * kv.sk >= 48, "{} CTAs leave SMs idle", 8 * kv.sk);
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
    fn the_draft_plan_is_occupancy_aware_on_a_128_sm_card_and_unchanged_on_gb10() {
        // GB10 (48 SMs): the single-block rule is untouched — base tiles past the SM count keep the default plan, and the
        // Muse-Glimmer k/v plan is the calibrated (8, 4) = 64 CTAs.
        assert_eq!(draft_plan(6656, 1024, 48), Some(DraftPlan { sk: 8, wk: 4 }));
        assert_eq!(draft_plan(6656, 6656, 48), None, "52 tiles already cover 48 SMs");
        assert_eq!(draft_plan(6656, 19968, 48), None, "156 tiles already cover 48 SMs");
        // RTX 4090 (128 SMs): wk = 4 holds 3 blocks an SM (384 resident slots), wk = 8 holds 1 (128 slots).
        let slots = |wk: usize| 128 * if wk == 4 { 3 } else { 1 };
        // Muse-Glimmer draft shapes: k/v 6656 x 1024 (8 tiles), q/o 6656 x 6656 (52 tiles), gate+up 6656 x 19968 (156),
        // down 19968 x 6656 (52). Each pick must fit one resident wave where the default plan needs two or more.
        let kv = draft_plan(6656, 1024, 128).expect("k/v plans on a 4090");
        assert_eq!((kv.sk, kv.wk), (26, 4), "{kv:?}");
        let q = draft_plan(6656, 6656, 128).expect("q plans on a 4090");
        assert_eq!((q.sk, q.wk), (4, 4), "{q:?}");
        let gu = draft_plan(6656, 19968, 128).expect("gate+up plans on a 4090");
        assert_eq!((gu.sk, gu.wk), (2, 4), "{gu:?}");
        assert_eq!(156 * gu.sk, 312, "the gate+up pair is 312 CTAs, one resident wave");
        let down = draft_plan(19968, 6656, 128).expect("down plans on a 4090");
        assert_eq!((down.sk, down.wk), (6, 4), "{down:?}");
        for &(k, n, p) in &[(6656usize, 1024usize, kv), (6656, 6656, q), (6656, 19968, gu), (19968, 6656, down)] {
            assert!((k / 16) % (p.sk * p.wk) == 0, "{p:?} does not divide {} k-tiles", k / 16);
            assert!(p.sk >= 1 && p.sk <= 64 && (p.wk == 4 || p.wk == 8));
            let ctas = (n / 128) * p.sk;
            assert!(ctas.div_ceil(slots(p.wk)) == 1, "{p:?} = {ctas} CTAs is not one resident wave");
        }
        // the same device rules hold at other wide SM counts and stay inside the kernel's plan contract
        for sms in [96usize, 128, 132, 142, 188] {
            for &(k, n) in &[(6656usize, 1024usize), (6656, 6656), (6656, 19968), (19968, 6656), (2560, 2048)] {
                let p = draft_plan(k, n, sms).expect("wide devices plan every draft shape");
                assert!((k / 16) % (p.sk * p.wk) == 0, "{p:?} at {sms} SMs");
                assert!(p.sk >= 1 && p.sk <= 64 && (p.wk == 4 || p.wk == 8));
            }
        }
        // a device just below the occupancy threshold keeps the single-block rule (want = 95 / 8 = 11 -> (13, 8))
        assert_eq!(draft_plan(6656, 1024, 95), Some(DraftPlan { sk: 13, wk: 8 }));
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
    fn qhead_chunks_cover_the_head_with_at_least_64_strips_each() {
        // Muse-Glimmer's 202112-column head: 1579 strips = 23 chunks of 64 plus a 107-strip tail chunk
        let c = qhead_chunks(1579).unwrap();
        assert_eq!(c.len(), 24);
        assert_eq!(c[0], (0, 64));
        assert_eq!(*c.last().unwrap(), (1472, 1579));
        for w in c.windows(2) {
            assert_eq!(w[0].1, w[1].0);
        }
        assert!(c.iter().all(|&(lo, hi)| hi - lo >= 64));
        assert_eq!(c.iter().map(|&(lo, hi)| hi - lo).sum::<usize>(), 1579);
        assert_eq!(qhead_chunks(64).unwrap(), vec![(0, 64)]);
        assert_eq!(qhead_chunks(65).unwrap(), vec![(0, 65)]);
        assert_eq!(qhead_chunks(128).unwrap(), vec![(0, 64), (64, 128)]);
        assert!(qhead_chunks(63).is_err());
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

    /// The FP8 conv path and the split-K decode plans are gated to Muse-Glimmer only: Qwen3.8, GLM-5.3, Flash-Next,
    /// Inkling-2-Mini and Qwen4-35B-A3B keep their original origin/main F16 conv tensors and default (no) draft plans,
    /// and the arena prices conv weights at FP8 width only for Muse-Glimmer's pack.
    #[test]
    fn fp8_conv_and_split_k_draft_plans_are_gated_to_muse_glimmer_only() {
        let muse = DraftGeom::MUSE_GLIMMER;
        let base_arena = |p: &Pack| -> u64 {
            let plain: u64 = p.ck.plain.values().map(|e| e.nbytes()).sum();
            let norms: u64 = p.ck.plain.values().filter(|e| e.dtype == "BF16" && e.shape.len() == 1).map(|e| e.nbytes()).sum();
            plain + norms + (p.ck.plain.len() as u64) * 4096 + (64 << 20)
        };
        for g in
            [DraftGeom::QWEN38, DraftGeom::GLM53_FLASH, DraftGeom::FLASH_NEXT, DraftGeom::INKLING2_MINI, DraftGeom::QWEN4_MOE]
        {
            let n = 4 * (g.hidden / CONV_GROUP);
            assert!(!use_fp8_conv(g), "{}", g.name);
            assert!(!conv_fp8_eligible(g, n, g.hidden), "{} must keep its F16 conv path", g.name);
            let shapes = [(g.hidden, g.q_heads * HEAD_DIM), (g.hidden, g.kv_heads * HEAD_DIM)];
            assert_eq!(
                DraftPlans::for_shapes(&shapes, 128, g),
                DraftPlans::default(),
                "{} must keep origin/main's default draft plan",
                g.name
            );
            let mut p = bf16_pack(&g);
            for e in p.ck.plain.values_mut() {
                e.offsets = (0, e.shape.iter().product::<usize>() as u64 * 2);
            }
            assert_eq!(arena_block_bytes(&p, false) as u64, base_arena(&p), "{} must size conv at 16-bit width", g.name);
        }
        let n = 4 * (muse.hidden / CONV_GROUP);
        assert!(use_fp8_conv(muse));
        assert!(conv_fp8_eligible(muse, n, muse.hidden));
        // Muse-Glimmer's 128-SM plan is occupancy aware for its k/v shape (6656 x 1024)
        let muse_shapes = [(muse.hidden, muse.q_heads * HEAD_DIM), (muse.hidden, muse.kv_heads * HEAD_DIM)];
        let plans = DraftPlans::for_shapes(&muse_shapes, 128, muse);
        assert_eq!(plans.kv, Some(DraftPlan { sk: 26, wk: 4 }));
        // gate+up (index 3) takes the in-kernel ZM=0 finish (`sk == 1`) on both device classes: (1, 8) on the 48-SM GB10
        // and (1, 4) on the wide GPU
        let full_shapes = [
            (muse.hidden, muse.q_heads * HEAD_DIM),
            (muse.hidden, muse.kv_heads * HEAD_DIM),
            (muse.q_heads * HEAD_DIM, muse.hidden),
            (muse.hidden, muse.intermediate),
            (muse.intermediate, muse.hidden),
            (muse.fc_in(), muse.hidden),
        ];
        assert_eq!(
            DraftPlans::for_shapes(&full_shapes, 48, muse).gate_up,
            Some(DraftPlan { sk: 1, wk: 8 }),
            "GB10 gate+up runs the wk=8 in-kernel finish"
        );
        assert_eq!(
            DraftPlans::for_shapes(&full_shapes, 128, muse).gate_up,
            Some(DraftPlan { sk: 1, wk: 4 }),
            "wide GPU gate+up runs the wk=4 in-kernel finish"
        );
        // the FC prefill E4M3 arm's eligibility: rows >= 512, 128-aligned, k within MAX_FP8_K, and the device arm on
        assert!(fp8_prefill_shape_ok(512, 6656, 6656, true, 512));
        assert!(!fp8_prefill_shape_ok(511, 6656, 6656, true, 512));
        assert!(!fp8_prefill_shape_ok(512, 6656, 6656, false, 512));
        assert!(!fp8_prefill_shape_ok(512, 6656, 6656, true, 513));
        assert!(!fp8_prefill_shape_ok(512, 6656 + 1, 6656, true, 512));
        assert!(!fp8_prefill_shape_ok(512, 6656, 6656 + 1, true, 512));
        assert!(!fp8_prefill_shape_ok(512, gb_cuda::exl3_linear::MAX_FP8_K + 128, 6656, true, 512));
        // its arena prices the 10 conv projection weights (5 layers x 2) at FP8 E4M3 width + E8M0 scale tables
        let mut p = bf16_pack(&muse);
        for e in p.ck.plain.values_mut() {
            e.offsets = (0, e.shape.iter().product::<usize>() as u64 * 2);
        }
        let (n64, k64) = (n as u64, muse.hidden as u64);
        let per_conv = n64 * k64 - (n64 / FP8_TILE as u64) * (k64 / FP8_TILE as u64);
        assert_eq!(
            arena_block_bytes(&p, false) as u64,
            base_arena(&p) - 10 * per_conv,
            "Muse-Glimmer prices its conv projections at FP8 width"
        );
    }
}
