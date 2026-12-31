//! The DSpark draft of MiniCPM5-15B-A2.5B (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, HF rev `085c6980`): the block forward,
//! stand-alone. Nothing here knows the engine, the target's forward or the `Backend`: a target forward hands it tap
//! rows ([`DraftModel::ingest_taps`] / [`DraftModel::ingest_taps_batch`]) and asks for 7 drafted tokens with their
//! confidences ([`DraftModel::propose`]); the engine's rounds make those two calls.
//!
//! No `dspark.py` ships with the checkpoint (its `auto_map` names a module the repository does not carry), so the
//! semantics are the v4.7 integration's (`families::minicpmv4_7::dspark`, gated there against the torch reference)
//! re-read at this model's geometry, cross-checked against the checkpoint README (7 tokens a round, block size 7 in
//! SGLang/vLLM) and the DeepSeek DSpark lineage both drafts descend from:
//!
//! * **Context rows.** For every committed target position `p` the draft keeps one K/V row per layer, computed from
//!   the target's residual stream *after* decoder layers 1, 7, 13, 19, 25 (the ids are the draft config's
//!   `target_layer_ids`, a runtime `Vec`). The tap indexing is 0-based over the target's decoder layers — the value
//!   is the residual stream AFTER that layer's output has joined it — not the `hidden_states` array index of the HF
//!   implementation (where index 0 is the embedding output). The v4.7 draft's config comments state this convention
//!   explicitly for its own taps, and its taps (3, 11, 19, 27, 35 of 40) line up with full-attention layers only
//!   under it; MiniCPM5's layers are all full attention, so nothing further constrains the choice here. The rows are
//!   concatenated in ascending layer order, `fc` ([2048, 10240]) and `hidden_norm` give one 2,048-wide row, and every
//!   draft layer projects it with its own `k_proj` / `v_proj` (the layer's `input_layernorm` is NOT applied to a
//!   context row), norms K per head with `k_norm`, rotates it at position `p` and stores K and V in its page.
//! * **Block.** 7 rows `[anchor, mask x 6]` at positions `P .. P + 6`, `P` = the committed length (the anchor is the
//!   last sampled token, which the target has not processed). Rows are the TARGET's embedding rows (the mask id 5 is
//!   a row of its table). Each row writes its K/V at its true position and sees every key from the start of the window
//!   to `P + 6`: the block is NON-causal and all of its rows see the same keys — built from the target attention
//!   kernel's position-bound rule (see `gb_cuda::minicpm5_dspark`), not a new kernel.
//! * **Window.** A block attends over the last [`ATTN_WINDOW`] context rows, rounded out to whole pages, and over itself
//!   ([`attn_view`]). The checkpoint declares full attention, which is the same thing up to 2,303 context rows; past that
//!   a round over the whole context costs more than its drafts save. The window is the page table and the bound the
//!   attention reads, nothing else: rows keep their true positions in the rotary, and context rows are written for every
//!   position, so the pages a prefix snapshot shares are complete.
//! * **Layer.** pre-norm Qwen3 layer with plain-gamma norms (`y = x / rms * w`), q/k per-head norms, rotary over the
//!   whole 128-wide head (theta 5e6, rotate-half pairs `(d, d + 64)`, one-dimensional positions: `glue::attn_prep` at
//!   rotary 128), 32 query / 2 KV heads, silu MLP 8,192.
//! * **Heads.** The final norm's rows go through the TARGET's `lm_head` (row `k` predicts the token at `P + k + 1`:
//!   the anchor row predicts the first draft). The Markov head is the keyed selector walk over the top-K candidates
//!   of those base logits: score `= base[c] + markov_w1[x_{k-1}] . markov_w2[c]` (`x_{-1}` = the anchor), the pick of
//!   row `k` is the predecessor of row `k + 1` (`gate` = ones). The confidence of row `k` is
//!   `sigmoid(proj . [h_k ; markov_w1[x_{k-1}]] + b)` in fp32.
//!
//! # Memory and rollback
//!
//! The draft's pages are 5 layers x 2 x 2 KV heads x 128 x 2 B = 5,120 B a token (`memory::allocations` prices them as
//! `kv_draft`; [`DraftKv::bytes`] and [`compare_with_plan`] keep plan == allocation). A slot's page list is the
//! engine's: draft page `i` of a slot is the page with the same id as the target's plus one private overflow page per
//! slot for the rows past the target's last page (`spec.rs` installs those), so prefix snapshots share draft pages by
//! reference exactly like the target's. Context rows are written once per committed position; block rows are
//! overwritten by the next round's context or block before anything reads them, so **rolling back the committed
//! length is a counter**: [`DraftModel::rollback`] never touches a page and the replay of the same taps rewrites the
//! same bits (every linear is the row-invariant `small_linear` kernel, so even the chunking of a replay cannot move
//! a bit).
//!
//! # The linears
//!
//! The checkpoint is BF16 and no EXL3 draft pack exists, so the dense path is the serving path: every weight is
//! uploaded once and converted to fp16 in place on the device (`bf16 -> fp16` overflow is counted and refused by
//! name), and the linears run as `glue::small_linear_f16w` / `small_linear_pair_f16w` — x stays bf16 end to end, the
//! per-output fp32 chain is row-invariant by construction, and the fused pairs compute (k, v) and (gate, up) in one
//! launch each. An EXL3 draft pack, should one ever be quantized, loads through the same `Lin` enum the v4.7 draft
//! uses; the layout (`inventory::draft_layout`) already admits either form.

use super::memory::PAGE_TOKENS;
use crate::error::ModelError;
use crate::graph_cache::{GraphLru, GRAPH_CACHE_CAP};
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use core::ffi::c_void;
use gb_cuda::attention::{BlockTable, RowIndex};
use gb_cuda::dflash2::{self, GateDtype, WalkSampling};
use gb_cuda::exl3_linear::{linear_workspace_bytes, Dtype, Exl3Weights};
use gb_cuda::glue::{self, AttnPrepCfg};
use gb_cuda::graph::{is_capture_code, is_sticky, CaptureError, Graph};
use gb_cuda::minicpm5_attn as m5a;
use gb_cuda::rt::HostStage;
use gb_cuda::{dspark as kern, DevBuf, Stream};
use serde_json::Value;
use std::path::Path;

pub const HIDDEN: usize = 2048;
pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const INTERMEDIATE: usize = 8192;
pub const LAYERS: usize = 5;
/// The Markov embedding width.
pub const RANK: usize = 256;
/// Draft rows (and drafted tokens) of one round: the anchor and 6 mask rows, each a next-token prediction.
pub const BLOCK: usize = 7;
/// Target rows the verify window needs per stream: the anchor row and the 7 drafts.
pub const VERIFY_ROWS: usize = BLOCK + 1;
/// Candidates per row the selector walk takes at most.
pub const MAX_TOP_K: usize = 64;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 5e6;
/// Bytes of one cached token over the draft's layers (K and V, bf16).
pub const KV_BYTES_PER_TOKEN: usize = LAYERS * 2 * KV_HEADS * HEAD_DIM * 2;
/// Rows of one decode-kernel call: EXL3 draft linears (should a pack exist) run in chunks of this many rows, so a
/// row's bits never depend on the chunking. The dense small-linear path is row-invariant at any row count.
pub const CHUNK_ROWS: usize = 128;
/// Attention chunk of the decode kernel (512 keys): the window is `ceil(context / 512)` chunks and only that count
/// reaches the kernel, so a window rounded up to whole chunks is the same launch as the exact window (and one graph
/// serves all of it).
const ATTN_CHUNK: usize = 512;

/// The attention window a captured block is keyed on: a power-of-two bucket of whole decode-kernel chunks covering
/// `max_ctx`, capped at `ctx_cap`. The kernels skip chunks past each row's position, so one graph stays exact while the
/// context grows inside its bucket. A block never sees more than [`MAX_VIEW`] keys, so four buckets serve every context.
pub fn graph_attn_window(max_ctx: usize, ctx_cap: usize) -> usize {
    (max_ctx.div_ceil(ATTN_CHUNK).next_power_of_two() * ATTN_CHUNK).min(ctx_cap).max(max_ctx)
}

/// Context rows a block sees: the last this many before it, and the rest of the page the first of them is in. The size the
/// DFlash2 drafts declare.
pub const ATTN_WINDOW: usize = 2048;
/// Keys the widest block sees: the window, the rest of its first page and the block.
pub const MAX_VIEW: usize = ATTN_WINDOW + PAGE_TOKENS as usize - 1 + BLOCK;
/// Pages the widest block sees.
const VIEW_PAGES: usize = MAX_VIEW.div_ceil(PAGE_TOKENS as usize);

/// What a block with its anchor at position `p` attends over: the pages of its slot's list `blocks` that hold the window
/// and the block, and the position the first of them starts at. `blocks` must reach position `p + 6`.
pub fn attn_view(blocks: &[u32], p: usize) -> (&[u32], usize) {
    let page = PAGE_TOKENS as usize;
    let first = p.saturating_sub(ATTN_WINDOW) / page;
    (&blocks[first..(p + BLOCK).div_ceil(page)], first * page)
}

/// Keys the block's attention is sized for when a slot holds at most `max_context` context rows.
fn view_cap(max_context: usize) -> usize {
    (max_context + BLOCK).min(MAX_VIEW)
}

/// Whether the draft block runs as a CUDA graph: `REXL3_DSPARK_GRAPH=0` runs it eagerly, any other value or none
/// captures it.
pub fn block_graphs_enabled(var: &dyn Fn(&str) -> Option<String>) -> bool {
    var("REXL3_DSPARK_GRAPH").is_none_or(|v| v != "0")
}

/// The attention prep of the block rows: 32 query and 2 KV heads of 128, no gate, rotary over the whole head.
pub const BLOCK_PREP: AttnPrepCfg = AttnPrepCfg {
    heads: HEADS,
    kv_heads: KV_HEADS,
    head_dim: HEAD_DIM,
    rotary_dim: HEAD_DIM,
    has_gate: false,
    eps: EPS,
    theta: ROPE_THETA,
};
/// The attention prep of a context row: only K exists, so the kernel's "q" path runs on the same rows with the same
/// weights (its output is discarded); two heads in, two heads out.
const CTX_PREP: AttnPrepCfg = AttnPrepCfg {
    heads: KV_HEADS,
    kv_heads: KV_HEADS,
    head_dim: HEAD_DIM,
    rotary_dim: HEAD_DIM,
    has_gate: false,
    eps: EPS,
    theta: ROPE_THETA,
};

// ------------------------------------------------------------------------------------------------------ the config

/// The DSpark draft's configuration (its `config.json`): flat, no `dflash_config` object (the v4.7 draft nests the
/// block/tap/Markov keys there; this checkpoint keeps everything at the top level, `rope_parameters` included).
#[derive(Clone, Debug, PartialEq)]
pub struct DSparkConfig {
    pub architecture: String,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub draft_vocab: usize,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    pub use_sliding_window: bool,
    pub rope_theta: f64,
    pub rope_type: String,
    pub rope_dim: usize,
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    pub mask_token_id: u32,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub enable_confidence_head: bool,
    pub confidence_head_with_markov: bool,
    pub confidence_head_alpha: f64,
    pub attention_mode: String,
    pub projector_type: String,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// `pad_token_id` is `null` in this checkpoint: optional, never used by the draft.
    pub pad_token_id: Option<u32>,
}

impl DSparkConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// The flat parse: every key is top-level. `dflash_config`, when present (a v4.7-style config by mistake), is not
    /// read — the top level must carry the keys itself.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: {k} is missing or not an integer"))
        };
        let f = |k: &str| -> Result<f64, String> {
            root.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("config.json: {k} is missing or not a number"))
        };
        let id = |k: &str| -> Result<Option<u32>, String> {
            match root.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .map(Some)
                    .ok_or_else(|| format!("config.json: {k} is not a token id")),
            }
        };
        let arch = root
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .and_then(|a| a.as_str())
            .unwrap_or("unknown")
            .to_string();
        let rv = root.get("rope_parameters").filter(|v| v.is_object()).ok_or("config.json: rope_parameters is missing")?;
        let rope_theta = rv
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .ok_or("config.json: rope_parameters.rope_theta is missing or not a number")?;
        let rope_type = rv.get("rope_type").and_then(|v| v.as_str()).unwrap_or("default").to_string();
        let head_dim = u("head_dim")?;
        let rope_dim = match rv.get("rope_dim") {
            None | Some(Value::Null) => head_dim,
            Some(v) => v.as_u64().map(|x| x as usize).ok_or("config.json: rope_parameters.rope_dim is not an integer")?,
        };
        let str_or = |k: &str, default: &str| -> Result<String, String> {
            match root.get(k) {
                None | Some(Value::Null) => Ok(default.to_string()),
                Some(v) => v.as_str().map(str::to_string).ok_or_else(|| format!("config.json: {k} is not a string")),
            }
        };
        let bool_or = |k: &str, default: bool| -> Result<bool, String> {
            match root.get(k) {
                None | Some(Value::Null) => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| format!("config.json: {k} is not a boolean")),
            }
        };
        let layer_types = match root.get("layer_types") {
            None | Some(Value::Null) => vec!["full_attention".to_string(); u("num_hidden_layers")?],
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(|| "config.json: layer_types holds a non-string".to_string()))
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("config.json: layer_types is not an array".into()),
        };
        let target_layer_ids = match root.get("target_layer_ids") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| {
                    v.as_u64().map(|x| x as usize).ok_or_else(|| "config.json: target_layer_ids holds a non-integer".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("config.json: target_layer_ids is missing or not an array".into()),
        };
        let sliding_window = match root.get("sliding_window") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().map(|w| w as usize).ok_or("config.json: sliding_window is not an integer or null")?),
        };
        let vocab = u("vocab_size")?;
        Ok(Self {
            architecture: arch,
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim,
            intermediate: u("intermediate_size")?,
            vocab,
            draft_vocab: match root.get("draft_vocab_size") {
                None | Some(Value::Null) => vocab,
                Some(v) => v.as_u64().map(|x| x as usize).ok_or("config.json: draft_vocab_size is not an integer")?,
            },
            rms_norm_eps: f("rms_norm_eps")?,
            max_position_embeddings: u("max_position_embeddings")?,
            layer_types,
            sliding_window,
            use_sliding_window: bool_or("use_sliding_window", false)?,
            rope_theta,
            rope_type,
            rope_dim,
            block_size: u("block_size")?,
            target_layer_ids,
            num_target_layers: u("num_target_layers")?,
            mask_token_id: id("mask_token_id")?.ok_or("config.json: mask_token_id is missing")?,
            markov_rank: u("markov_rank")?,
            markov_head_type: str_or("markov_head_type", "vanilla")?,
            enable_confidence_head: bool_or("enable_confidence_head", false)?,
            confidence_head_with_markov: bool_or("confidence_head_with_markov", false)?,
            confidence_head_alpha: root.get("confidence_head_alpha").and_then(Value::as_f64).unwrap_or(1.0),
            attention_mode: str_or("attention_mode", "gqa")?,
            projector_type: str_or("projector_type", "dspark")?,
            bos_token_id: id("bos_token_id")?,
            eos_token_id: id("eos_token_id")?,
            pad_token_id: id("pad_token_id")?,
        })
    }

    /// Tokens one round drafts: the block size.
    pub fn drafts_per_round(&self) -> usize {
        self.block_size
    }

    /// Rows one stream puts in the target's verify window: the anchor row and every draft (`8`).
    pub fn verify_rows(&self) -> usize {
        1 + self.block_size
    }

    /// Context K and V the draft keeps per token over its layers (bf16): 5,120 B.
    pub fn kv_bytes_per_token(&self) -> u64 {
        (self.layers * 2 * self.kv_heads * self.head_dim * 2) as u64
    }
}

/// Why a draft config cannot run on these kernels (every disagreement, by name; empty when it can). `target_vocab`
/// and `target_layers` are the target model's; the pairing rules are the same function's because a draft is never
/// meaningful without its target.
pub fn config_problems(c: &DSparkConfig, target_vocab: usize, target_layers: usize) -> Vec<String> {
    let mut p = Vec::new();
    let mut eq = |what: &str, got: usize, want: usize| {
        if got != want {
            p.push(format!("{what} is {got}, the kernels implement {want}"));
        }
    };
    eq("hidden_size", c.hidden, HIDDEN);
    eq("num_attention_heads", c.heads, HEADS);
    eq("num_key_value_heads", c.kv_heads, KV_HEADS);
    eq("head_dim", c.head_dim, HEAD_DIM);
    eq("intermediate_size", c.intermediate, INTERMEDIATE);
    eq("num_hidden_layers", c.layers, LAYERS);
    eq("rope_dim (the whole head rotates)", c.rope_dim, HEAD_DIM);
    eq("block_size", c.block_size, BLOCK);
    eq("markov_rank", c.markov_rank, RANK);
    eq("vocab_size", c.vocab, target_vocab);
    eq("draft_vocab_size", c.draft_vocab, target_vocab);
    if c.rope_theta != ROPE_THETA as f64 {
        p.push(format!("rope_theta is {}, the kernels implement {}", c.rope_theta, ROPE_THETA));
    }
    if c.rope_type != "default" {
        p.push(format!("rope_type is {:?}, only \"default\" is implemented", c.rope_type));
    }
    if c.sliding_window.is_some() || c.use_sliding_window || c.layer_types.iter().any(|t| t != "full_attention") {
        p.push("a sliding-window layer: the draft is five full-attention layers (the engine sets the window itself)".into());
    }
    if c.target_layer_ids.is_empty() || c.target_layer_ids.len() > 8 {
        p.push(format!("target_layer_ids has {} entries (1 to 8 taps)", c.target_layer_ids.len()));
    }
    if !c.target_layer_ids.windows(2).all(|w| w[0] < w[1]) {
        p.push(format!("target_layer_ids {:?} is not strictly ascending (fc concatenates in that order)", c.target_layer_ids));
    }
    if let Some(&m) = c.target_layer_ids.iter().max() {
        if m >= target_layers {
            p.push(format!("target_layer_ids names layer {m}, the target has {target_layers}"));
        }
    }
    if c.num_target_layers != target_layers {
        p.push(format!("num_target_layers is {}, the target has {target_layers}", c.num_target_layers));
    }
    if (c.mask_token_id as usize) >= target_vocab {
        p.push(format!("mask_token_id {} is outside the {target_vocab}-id vocabulary", c.mask_token_id));
    }
    if c.markov_head_type != "vanilla" || c.projector_type != "dspark" {
        p.push(format!(
            "markov_head_type {:?} / projector_type {:?}: only vanilla / dspark are implemented",
            c.markov_head_type, c.projector_type
        ));
    }
    if !c.enable_confidence_head || !c.confidence_head_with_markov {
        p.push("the confidence head is off or without the Markov embedding (the kernel reads [h ; markov_w1[x]])".into());
    }
    if (c.confidence_head_alpha - 1.0).abs() > 1e-9 {
        p.push(format!("confidence_head_alpha is {}, the kernel implements 1.0", c.confidence_head_alpha));
    }
    p
}

/// The pairing check of a draft config against the target's (`MiniCpm5MoeConfig`): every disagreement named, empty
/// when the two fit.
pub fn check_pairing(c: &DSparkConfig, target: &super::config::MiniCpm5MoeConfig) -> Result<(), String> {
    let mut problems = config_problems(c, target.vocab, target.layers);
    // the tap export copies one hidden row of the target into each tap column: a target of another width is not this draft's target,
    // whatever the rest of the config says (the family's kernels are fixed-geometry, so this refuses before those do)
    if target.hidden != c.hidden {
        problems.push(format!("the target's hidden size is {}, the draft taps {}-wide rows", target.hidden, c.hidden));
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!("{} pairing problems: {}", problems.len(), problems.join("; ")))
    }
}

// ------------------------------------------------------------------------------------------------------------ weights

/// A draft linear: an EXL3 group (a draft pack, should one ever be quantized), or the dense fp16 form the bf16
/// checkpoint converts to on the device.
enum Lin {
    Exl3(Exl3Weights),
    Dense { w: DevBuf, k: usize, n: usize },
}

impl Lin {
    fn k(&self) -> usize {
        match self {
            Lin::Exl3(w) => w.k,
            Lin::Dense { k, .. } => *k,
        }
    }
    fn n(&self) -> usize {
        match self {
            Lin::Exl3(w) => w.n,
            Lin::Dense { n, .. } => *n,
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Lin::Exl3(w) => w.weight_bytes(),
            Lin::Dense { w, .. } => w.bytes(),
        }
    }
}

struct Layer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: DevBuf,
    k_norm: DevBuf,
    gate: Lin,
    up: Lin,
    down: Lin,
}

/// How the draft's linears are stored: EXL3 groups (a draft pack), or dense fp16 converted from the bf16 checkpoint
/// (the serving path; `bf16 -> fp16` overflow is counted and refused).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    Exl3,
    Dense,
}

struct Weights {
    kind: WeightKind,
    fc: Lin,
    hidden_norm: DevBuf,
    norm: DevBuf,
    layers: Vec<Layer>,
    /// fp16 `[vocab, 256]` each (the checkpoint's bf16 converted in place; overflow is counted and refused).
    markov_w1: DevBuf,
    markov_w2: DevBuf,
    /// fp32 `[hidden + rank]` and fp32 `[1]`.
    conf_w: DevBuf,
    conf_b: DevBuf,
}

fn lin_decl<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, name: &str, k: usize, n: usize) -> Result<Lin, ModelError> {
    if pack.has_group(name) {
        let g = pack.group_meta(name)?;
        if (g.k, g.n) != (k, n) {
            return Err(ModelError::Config(format!("draft {name}: expected K={k} N={n}, found K={} N={}", g.k, g.n)));
        }
        return Ok(Lin::Exl3(ctx.group(pack, name)?));
    }
    let w = ctx.raw16(pack, &format!("{name}.weight"), "BF16", &[n, k])?;
    Ok(Lin::Dense { w, k, n })
}

impl Weights {
    fn declare<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, c: &DSparkConfig) -> Result<Self, ModelError> {
        let nt = c.target_layer_ids.len();
        let fc = lin_decl(ctx, pack, "fc", nt * HIDDEN, HIDDEN)?;
        let hidden_norm = ctx.f32_from_bf16(pack, "hidden_norm.weight", &[HIDDEN], false)?;
        let norm = ctx.f32_from_bf16(pack, "norm.weight", &[HIDDEN], false)?;
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("layers.{l}.");
            layers.push(Layer {
                input_norm: ctx.f32_from_bf16(pack, &format!("{p}input_layernorm.weight"), &[HIDDEN], false)?,
                post_norm: ctx.f32_from_bf16(pack, &format!("{p}post_attention_layernorm.weight"), &[HIDDEN], false)?,
                q: lin_decl(ctx, pack, &format!("{p}self_attn.q_proj"), HIDDEN, HEADS * HEAD_DIM)?,
                k: lin_decl(ctx, pack, &format!("{p}self_attn.k_proj"), HIDDEN, KV_HEADS * HEAD_DIM)?,
                v: lin_decl(ctx, pack, &format!("{p}self_attn.v_proj"), HIDDEN, KV_HEADS * HEAD_DIM)?,
                o: lin_decl(ctx, pack, &format!("{p}self_attn.o_proj"), HEADS * HEAD_DIM, HIDDEN)?,
                q_norm: ctx.f32_from_bf16(pack, &format!("{p}self_attn.q_norm.weight"), &[HEAD_DIM], false)?,
                k_norm: ctx.f32_from_bf16(pack, &format!("{p}self_attn.k_norm.weight"), &[HEAD_DIM], false)?,
                gate: lin_decl(ctx, pack, &format!("{p}mlp.gate_proj"), HIDDEN, INTERMEDIATE)?,
                up: lin_decl(ctx, pack, &format!("{p}mlp.up_proj"), HIDDEN, INTERMEDIATE)?,
                down: lin_decl(ctx, pack, &format!("{p}mlp.down_proj"), INTERMEDIATE, HIDDEN)?,
            });
        }
        let markov_w1 = ctx.raw16(pack, "markov_head.markov_w1.weight", "BF16", &[c.vocab, RANK])?;
        let markov_w2 = ctx.raw16(pack, "markov_head.markov_w2.weight", "BF16", &[c.draft_vocab, RANK])?;
        let conf_w = ctx.f32_from_bf16(pack, "confidence_head.proj.weight", &[1, HIDDEN + RANK], false)?;
        let conf_b = ctx.f32_from_bf16(pack, "confidence_head.proj.bias", &[1], false)?;
        let kind = if matches!(fc, Lin::Exl3(_)) { WeightKind::Exl3 } else { WeightKind::Dense };
        Ok(Self { kind, fc, hidden_norm, norm, layers, markov_w1, markov_w2, conf_w, conf_b })
    }

    /// After `ctx.finish()`: every dense linear and the Markov tables become fp16 in place; any value past fp16's
    /// range refuses the draft by name (nothing is clamped silently).
    fn convert(&mut self, st: &Stream) -> Result<(), ModelError> {
        let mut bad = DevBuf::zeroed(4)?;
        let mut jobs: Vec<(String, &mut DevBuf, usize)> = Vec::new();
        if let Lin::Dense { w, k, n } = &mut self.fc {
            jobs.push(("fc".into(), w, *k * *n));
        }
        for (l, ly) in self.layers.iter_mut().enumerate() {
            let Layer { q, k, v, o, gate, up, down, .. } = ly;
            for (name, lin) in [("q", q), ("k", k), ("v", v), ("o", o), ("gate", gate), ("up", up), ("down", down)] {
                if let Lin::Dense { w, k, n } = lin {
                    jobs.push((format!("layers.{l}.{name}"), w, *k * *n));
                }
            }
        }
        let (n1, n2) = (self.markov_w1.bytes() / 2, self.markov_w2.bytes() / 2);
        jobs.push(("markov_w1".into(), &mut self.markov_w1, n1));
        jobs.push(("markov_w2".into(), &mut self.markov_w2, n2));
        for (name, buf, n) in jobs {
            kern::bf16_to_f16_in_place(buf, n, &mut bad, st)?;
            st.sync()?;
            let mut h = [0i32; 1];
            bad.download(&mut h)?;
            if h[0] != 0 {
                return Err(ModelError::Config(format!("draft {name}: {} values do not fit fp16", h[0])));
            }
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        let mut b = self.fc.bytes() + self.markov_w1.bytes() + self.markov_w2.bytes() + self.conf_w.bytes() + self.conf_b.bytes();
        b += self.hidden_norm.bytes() + self.norm.bytes();
        for l in &self.layers {
            b += l.input_norm.bytes() + l.post_norm.bytes() + l.q_norm.bytes() + l.k_norm.bytes();
            b += [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|x| x.bytes()).sum::<usize>();
        }
        b
    }
}

// ------------------------------------------------------------------------------------------------------------ the KV pool

/// The draft's paged K/V: five layers' pages of the target attention's exact layout (`minicpm5_attn::KvPool`)
/// addressed by block tables with a row per slot. Page ids are the engine's (the target's page ids, plus one
/// private overflow page per slot past them), so the pool holds `pages` pages exactly like the target's.
pub struct DraftKv {
    pub layers: Vec<m5a::KvPool>,
    pub pages: usize,
    /// Every page of every slot: where rows are written.
    table: BlockTable,
    /// The pages the running round's blocks attend over ([`attn_view`]), rewritten every round.
    view: BlockTable,
    slot_blocks: Vec<Vec<u32>>,
}

impl DraftKv {
    pub fn new(slots: usize, pages: usize, max_blocks: usize) -> Result<Self, ModelError> {
        if slots == 0 || pages == 0 || max_blocks == 0 {
            return Err(ModelError::Config(format!("draft KV of {slots} slots, {pages} pages, {max_blocks} blocks")));
        }
        let layers = (0..LAYERS).map(|_| m5a::KvPool::new(pages)).collect::<Result<Vec<_>, _>>()?;
        let slot_blocks = vec![Vec::new(); slots];
        let table = BlockTable::from_host(&slot_blocks, max_blocks)?;
        let view = BlockTable::from_host(&slot_blocks, max_blocks.min(VIEW_PAGES))?;
        Ok(Self { layers, pages, table, view, slot_blocks })
    }

    /// Bytes of every K and V buffer.
    pub fn bytes(&self) -> u64 {
        self.layers.iter().map(|c| (c.k.bytes() + c.v.bytes()) as u64).sum()
    }

    pub fn max_blocks(&self) -> usize {
        self.table.max_blocks
    }
}

/// The draft's pool against the memory model's `kv_draft` item (`memory::allocations`): every difference named,
/// empty when plan and device agree.
pub fn compare_with_plan(items: &[super::memory::AllocItem], kv: &DraftKv) -> Vec<String> {
    use super::memory::AllocKind;
    match items.iter().find(|i| i.name == "kv_draft") {
        None => vec!["the plan prices no kv_draft item".to_string()],
        Some(it) => {
            debug_assert_eq!(it.kind, AllocKind::PerPage);
            let (want, held) = (it.bytes * kv.pages as u64, kv.bytes());
            if held == want {
                Vec::new()
            } else {
                vec![format!("kv_draft: the device holds {held} B, the plan prices {} x {} = {want} B", it.bytes, kv.pages)]
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------ the model

/// The target's vocabulary head as the draft needs it: the target pack's `lm_head` as one EXL3 group (`n` the padded
/// width, `valid` real ids). Unlike the v4.7 draft there is no dense stand-in: the tests run against the synthetic
/// EXL3 packs exactly like serving does.
pub enum Head<'a> {
    Exl3 { w: &'a Exl3Weights, valid: usize },
}

impl Head<'_> {
    pub fn valid(&self) -> usize {
        match self {
            Head::Exl3 { valid, .. } => *valid,
        }
    }
    /// Columns of one logits row (the padded width).
    pub fn stride(&self) -> usize {
        match self {
            Head::Exl3 { w, .. } => w.n,
        }
    }
}

/// One slot's share of a batched ingestion ([`DraftModel::ingest_taps_batch`]): `rows` tap rows starting at row
/// `taps_row0` of the tap buffer, for positions `pos0 ..` of `slot`.
#[derive(Clone, Copy, Debug)]
pub struct IngestSeg {
    pub slot: usize,
    pub pos0: usize,
    pub rows: usize,
    pub taps_row0: usize,
}

/// One stream of a draft round.
#[derive(Clone, Copy, Debug)]
pub struct ProposeReq<'a> {
    pub slot: usize,
    /// The anchor token: the last sampled one, not yet through the target.
    pub anchor: u32,
    /// The anchor's position = the slot's committed length `P` (context rows `0..P` exist).
    pub p: usize,
    /// The request's sampling: the walk draws with the target's keyed sampler on sampled requests, by argmax on
    /// greedy ones.
    pub sampling: &'a gb_sampling::Sampling,
}

/// One stream's proposal: the 7 drafted tokens (positions `P + 1 .. P + 7`) and the draft's confidence in each.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub tokens: Vec<u32>,
    pub confidence: Vec<f32>,
}

/// What a stage test reads back (bf16 bits of the engine's activations): see [`DraftModel::propose_debug`].
#[derive(Clone, Debug, Default)]
pub struct StageDump {
    /// `[rows, 2048]` the block's embedding rows.
    pub block_embed: Vec<u16>,
    /// per layer `[rows, 2048]`: the residual stream after the layer.
    pub layer_out: Vec<Vec<u16>>,
    /// `[rows, 2048]` the final norm's rows.
    pub final_norm: Vec<u16>,
    /// `[rows, stride]` bf16 base logits.
    pub logits: Vec<u16>,
    pub stride: usize,
    /// `[rows, k]` the candidates the walk saw (the top-K of the base logits, value descending).
    pub cand_ids: Vec<i32>,
    pub cand_vals: Vec<f32>,
}

/// What a context test reads back: the rows after `fc` and after `hidden_norm` (bf16 bits, `[rows, 2048]`).
#[derive(Clone, Debug, Default)]
pub struct CtxDump {
    pub fc: Vec<u16>,
    pub hidden_norm: Vec<u16>,
}

/// Construction options.
#[derive(Clone, Debug)]
pub struct DraftOptions {
    /// Sequence slots (context lengths tracked, page lists held).
    pub slots: usize,
    /// KV pages of 256 tokens (the engine's pool size plus the slots' overflow pages).
    pub pages: usize,
    /// Streams per round.
    pub max_streams: usize,
    /// Most tap rows one chunk of `ingest_taps` takes (longer inputs are cut into chunks of this size).
    pub max_ctx_rows: usize,
    /// Context rows a slot may hold.
    pub max_context: usize,
    /// Blocks per slot of the table (the engine's `max_blocks` plus the overflow page); `max_context + 7` must fit.
    pub max_blocks: usize,
    /// The target's vocabulary (130,560) and layer count (28), for the config check.
    pub vocab: usize,
    pub target_layers: usize,
    /// Columns of a logits row of the head the draft will be run with (`Head::stride`).
    pub head_stride: usize,
    /// The kind of head the draft will be run with: the head's decode workspace is allocated and counted at
    /// construction, so the bytes `DraftModel::new` returns are every byte the draft will ever hold.
    pub head: HeadKind,
}

/// The vocabulary head a draft is built for (see [`Head`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadKind {
    /// The target pack's EXL3 `lm_head` at `bits` bits.
    Exl3 { bits: usize },
}

impl DraftOptions {
    pub fn check(&self) -> Result<(), ModelError> {
        let bad = |m: String| Err(ModelError::Config(format!("draft options: {m}")));
        if self.max_streams == 0 || self.max_streams * BLOCK > CHUNK_ROWS {
            return bad(format!("{} streams x {BLOCK} rows exceeds the decode kernels' {CHUNK_ROWS} rows", self.max_streams));
        }
        if self.max_ctx_rows == 0 || self.slots == 0 || self.pages == 0 || self.head_stride < self.vocab {
            return bad(format!(
                "{} context rows, {} slots, {} pages, head stride {} for a {}-id vocabulary",
                self.max_ctx_rows, self.slots, self.pages, self.head_stride, self.vocab
            ));
        }
        if self.max_context == 0 || self.max_context > super::config::MAX_SUPPORTED_CONTEXT {
            return bad(format!(
                "max_context {} outside MiniCPM5-MoE's verified 1..={} context cap",
                self.max_context,
                super::config::MAX_SUPPORTED_CONTEXT
            ));
        }
        if self.max_context + BLOCK > self.max_blocks * PAGE_TOKENS as usize {
            return bad(format!(
                "max_context {} + a block exceeds {} blocks of {PAGE_TOKENS}",
                self.max_context, self.max_blocks
            ));
        }
        Ok(())
    }
}

/// Scratch the linears share: the EXL3 decode workspace only (the dense small-linear path needs no staging).
struct LinScratch {
    ws: DevBuf,
}

/// Context-row scratch (one chunk of at most `max_ctx_rows` rows).
struct CtxBufs {
    fc_in: DevBuf,
    ctx: DevBuf,
    kproj: DevBuf,
    vproj: DevBuf,
    kn: DevBuf,
    qd: DevBuf,
    pos: DevBuf,
    rows: RowIndex,
}

/// Block-row scratch (`max_streams x 7` rows).
struct BlockBufs {
    ids: DevBuf,
    pos: DevBuf,
    anchors: DevBuf,
    kv_rows: RowIndex,
    att_rows: RowIndex,
    x: DevBuf,
    h: DevBuf,
    o: DevBuf,
    q: DevBuf,
    kv: DevBuf,
    q2: DevBuf,
    k2: DevBuf,
    v: DevBuf,
    att: DevBuf,
    g: DevBuf,
    u: DevBuf,
    sw: DevBuf,
    attn_ws: m5a::AttnWorkspace,
    logits: DevBuf,
    head_ws: DevBuf,
    top_ids: DevBuf,
    top_vals: DevBuf,
    top_ws: DevBuf,
    ones: DevBuf,
    out_tokens: DevBuf,
    conf: DevBuf,
    walk: DevBuf,
}

fn cp(b: &DevBuf) -> *const c_void {
    b.ptr() as *const c_void
}

/// Stage a row index's two arrays in the order of `st` (`RowIndex::upload` is a pair of legacy-stream copies, which a
/// non-blocking stream does not order against).
fn put_row_index(stage: &mut HostStage, idx: &mut RowIndex, slots: &[i32], pos: &[i32], st: &Stream) -> Result<(), ModelError> {
    assert!(slots.len() == pos.len() && slots.len() <= idx.slot.bytes() / 4);
    stage.upload(&mut idx.slot, slots, st)?;
    stage.upload(&mut idx.pos, pos, st)?;
    Ok(())
}

/// `y [rows, n] = lin(x [rows, k])`, bf16 in and out. The dense path is the row-invariant small linear (any row
/// count, same bits); the EXL3 path chunks at `CHUNK_ROWS` rows of the row-invariant decode kernel. `x` and `y` must
/// be views (`DevBuf::zeroed_view`) when `rows` exceeds a chunk.
fn lin_rows(l: &Lin, x: &DevBuf, y: &mut DevBuf, rows: usize, sc: &mut LinScratch, st: &Stream) -> Result<(), ModelError> {
    let (k, n) = (l.k(), l.n());
    match l {
        Lin::Dense { w, .. } => unsafe {
            glue::small_linear_f16w_rows(cp(x), cp(w), y.ptr(), rows, k, n, st)?;
        },
        Lin::Exl3(_) => {
            let mut r0 = 0;
            while r0 < rows {
                let m = (rows - r0).min(CHUNK_ROWS);
                if r0 == 0 && m == rows {
                    lin_chunk(l, x, y, m, sc, st)?;
                } else {
                    let xs = x.subview(r0 * k * 2, m * k * 2);
                    let mut ys = y.subview(r0 * n * 2, m * n * 2);
                    lin_chunk(l, &xs, &mut ys, m, sc, st)?;
                }
                r0 += m;
            }
        }
    }
    Ok(())
}

/// Two linears on the same input in one launch where both are dense (the serving shape: k+v and gate+up), two calls
/// otherwise. Same bits either way.
#[allow(clippy::too_many_arguments)]
fn lin_pair_rows(
    a: &Lin,
    b: &Lin,
    x: &DevBuf,
    ya: &mut DevBuf,
    yb: &mut DevBuf,
    rows: usize,
    sc: &mut LinScratch,
    st: &Stream,
) -> Result<(), ModelError> {
    if let (Lin::Dense { w: wa, k, .. }, Lin::Dense { w: wb, .. }) = (a, b) {
        unsafe {
            glue::small_linear_pair_f16w(cp(x), cp(wa), cp(wb), ya.ptr(), yb.ptr(), rows, *k, a.n(), b.n(), st)?;
        }
        return Ok(());
    }
    lin_rows(a, x, ya, rows, sc, st)?;
    lin_rows(b, x, yb, rows, sc, st)
}

fn lin_chunk(l: &Lin, x: &DevBuf, y: &mut DevBuf, m: usize, sc: &mut LinScratch, st: &Stream) -> Result<(), ModelError> {
    match l {
        Lin::Exl3(w) => w.forward(x, y, m, Dtype::BF16, Dtype::BF16, &mut sc.ws, st)?,
        Lin::Dense { w, k, n } => unsafe {
            glue::small_linear_f16w(cp(x), cp(w), y.ptr(), m, *k, *n, st)?;
        },
    }
    Ok(())
}

/// The device side of one draft round: the block's embedding, the five layers, the head over the block's rows, the
/// candidates, the Markov walk and the confidence head. Every launch reads its per-round inputs from the device
/// buffers the caller uploaded (ids, positions, slots, walk parameters), so the same launches replay as a CUDA
/// graph; `dump` (the stage tests) needs syncs and never runs captured.
///
/// Attention is one decode launch per stream over its 7 rows: the split-K workspace scales with the row count, and
/// at this model's 32 heads a batched launch would price the workspace at the whole batch for a 524k context (~0.9
/// GiB) where the loop prices one stream (~117 MiB). The linears, prep and page writes batch across streams — only
/// the attention launch is per stream, and a row's output never depends on the batch it ran in.
#[allow(clippy::too_many_arguments)]
fn block_forward(
    cfg: &DSparkConfig,
    w: &Weights,
    kv: &mut DraftKv,
    sc: &mut LinScratch,
    bk: &mut BlockBufs,
    embed: &DevBuf,
    head: &Head<'_>,
    rows: usize,
    n: usize,
    max_ctx: usize,
    k_top: usize,
    poison_pad: bool,
    mut dump: Option<&mut StageDump>,
    st: &Stream,
) -> Result<(), ModelError> {
    let vocab = cfg.vocab;
    let rd = |b: &DevBuf, nn: usize| -> Result<Vec<u16>, ModelError> {
        let mut v = vec![0u16; nn];
        b.download_range(0, &mut v)?;
        Ok(v)
    };
    unsafe {
        glue::embed(cp(embed), cp(&bk.ids), bk.x.ptr(), rows, HIDDEN, vocab, st)?;
    }
    if let Some(d) = dump.as_deref_mut() {
        st.sync()?;
        d.block_embed = rd(&bk.x, rows * HIDDEN)?;
    }
    unsafe {
        glue::rmsnorm(cp(&bk.x), cp(&w.layers[0].input_norm), bk.h.ptr(), rows, HIDDEN, EPS, st)?;
    }
    for (l, layer) in w.layers.iter().enumerate() {
        lin_rows(&layer.q, &bk.h, &mut bk.q, rows, sc, st)?;
        lin_pair_rows(&layer.k, &layer.v, &bk.h, &mut bk.kv, &mut bk.v, rows, sc, st)?;
        unsafe {
            glue::attn_prep(
                &BLOCK_PREP,
                cp(&bk.q),
                cp(&bk.kv),
                cp(&bk.pos),
                cp(&layer.q_norm),
                cp(&layer.k_norm),
                bk.q2.ptr(),
                std::ptr::null_mut(),
                bk.k2.ptr(),
                rows,
                st,
            )?;
        }
        unsafe {
            m5a::kv_write(&bk.k2, &bk.v, &kv.layers[l], &kv.table, &bk.kv_rows, st)?;
        }
        // one launch per stream over its BLOCK rows at the stream's own context; q2/att are row-major across the
        // batch, so each stream's slice is contiguous
        for s in 0..n {
            let qv = bk.q2.subview(s * BLOCK * HEADS * HEAD_DIM * 2, BLOCK * HEADS * HEAD_DIM * 2);
            let mut av = bk.att.subview(s * BLOCK * HEADS * HEAD_DIM * 2, BLOCK * HEADS * HEAD_DIM * 2);
            let slot0 = s * BLOCK;
            let idx = RowIndex {
                slot: bk.att_rows.slot.subview(slot0 * 4, BLOCK * 4),
                pos: bk.att_rows.pos.subview(slot0 * 4, BLOCK * 4),
                rows: BLOCK,
            };
            // `max_ctx` is the caller's graph-key bucket, not merely this stream's exact maximum position. Launching at
            // the bucket is what makes a replay cover every smaller context of its key; the kernels skip chunks past
            // each row's own position, so the empty tail does not change a bit. A view is short enough for the scalar
            // kernel; past about 4,096 keys the prefill kernel would be the faster one.
            unsafe { m5a::decode(&qv, &kv.layers[l], &kv.view, &idx, &mut av, &mut bk.attn_ws, max_ctx, st)? };
        }
        lin_rows(&layer.o, &bk.att, &mut bk.o, rows, sc, st)?;
        // x = bf16(o + x) is the residual after attention; h = post_attention_layernorm(x)
        unsafe {
            glue::add_rmsnorm(cp(&bk.o), cp(&bk.x), cp(&layer.post_norm), bk.x.ptr(), bk.h.ptr(), rows, HIDDEN, EPS, st)?;
        }
        lin_pair_rows(&layer.gate, &layer.up, &bk.h, &mut bk.g, &mut bk.u, rows, sc, st)?;
        unsafe {
            glue::swiglu(cp(&bk.g), cp(&bk.u), bk.sw.ptr(), rows * INTERMEDIATE, st)?;
        }
        lin_rows(&layer.down, &bk.sw, &mut bk.o, rows, sc, st)?;
        // x = bf16(mlp + x) is the layer's output; h = the next layer's input_layernorm (or the final norm) of it
        let next = if l + 1 < LAYERS { &w.layers[l + 1].input_norm } else { &w.norm };
        unsafe {
            glue::add_rmsnorm(cp(&bk.o), cp(&bk.x), cp(next), bk.x.ptr(), bk.h.ptr(), rows, HIDDEN, EPS, st)?;
        }
        if let Some(d) = dump.as_deref_mut() {
            st.sync()?;
            d.layer_out.push(rd(&bk.x, rows * HIDDEN)?);
        }
    }
    if let Some(d) = dump {
        st.sync()?;
        d.final_norm = rd(&bk.h, rows * HIDDEN)?;
    }
    // the block's rows through the target's head; the candidates are the top-K of the BASE logits
    let stride = head.stride();
    match head {
        Head::Exl3 { w: hw, .. } => {
            hw.forward(&bk.h, &mut bk.logits, rows, Dtype::BF16, Dtype::BF16, &mut bk.head_ws, st)?;
        }
    }
    if poison_pad && stride > head.valid() {
        // the test knob: the head's pad columns hold the largest finite bf16, so a top-K that read them would return
        // a pad id
        st.sync()?;
        let pad = stride - head.valid();
        let junk = vec![0x7f7fu16; pad];
        for r in 0..rows {
            bk.logits.subview((r * stride + head.valid()) * 2, pad * 2).upload(&junk)?;
        }
    }
    unsafe {
        glue::topk_valid(
            cp(&bk.logits),
            rows,
            stride,
            head.valid(),
            k_top,
            bk.top_ids.ptr(),
            bk.top_vals.ptr(),
            bk.top_ws.ptr(),
            bk.top_ws.bytes(),
            st,
        )?;
    }
    dflash2::selector_walk_keyed(
        &bk.anchors,
        &bk.top_ids,
        &bk.top_vals,
        &bk.ones,
        GateDtype::F32,
        &w.markov_w1,
        &w.markov_w2,
        n,
        BLOCK,
        k_top,
        RANK,
        &mut bk.out_tokens,
        Some(&bk.walk),
        None,
        st,
    )?;
    kern::confidence(
        &bk.h,
        &bk.out_tokens,
        &bk.anchors,
        &w.markov_w1,
        &w.conf_w,
        &w.conf_b,
        &mut bk.conf,
        n,
        BLOCK,
        HIDDEN,
        RANK,
        vocab,
        st,
    )?;
    Ok(())
}

/// What a captured block graph is valid for: every host-side scalar and buffer address its launches bake in (the
/// per-round inputs live in fixed device buffers and are not part of the key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BlockKey {
    streams: usize,
    attn_ctx: usize,
    k_top: usize,
    embed: usize,
    head: usize,
}

fn head_ptr(h: &Head<'_>) -> usize {
    match h {
        Head::Exl3 { w, .. } => *w as *const Exl3Weights as usize,
    }
}

impl DraftModel {
    /// Load the draft from `dir` (the bf16 checkpoint, or an EXL3 draft pack should one exist) and allocate its pool
    /// and scratch. Returns the model and the bytes it holds (weights, pool and scratch: what the memory plan must
    /// account for).
    pub fn new(cfg: &DSparkConfig, dir: &Path, opts: DraftOptions) -> Result<(Self, usize), ModelError> {
        opts.check()?;
        let problems = config_problems(cfg, opts.vocab, opts.target_layers);
        if !problems.is_empty() {
            return Err(ModelError::Config(format!("draft config: {}", problems.join("; "))));
        }
        let pack = Pack::open(dir)?;
        let mut ctx = LoadCtx::from_env();
        let mut w = Weights::declare(&mut ctx, &pack, cfg)?;
        ctx.finish()?;
        let st = Stream::new()?;
        w.convert(&st)?;
        st.sync()?;

        let kv = DraftKv::new(opts.slots, opts.pages, opts.max_blocks)?;
        let z = DevBuf::zeroed_view;
        let rows = opts.max_streams * BLOCK;
        let cr = opts.max_ctx_rows;
        let tap_w = cfg.target_layer_ids.len() * HIDDEN;
        let hs = opts.head_stride;
        let head_ws = match opts.head {
            HeadKind::Exl3 { bits } => linear_workspace_bytes(CHUNK_ROWS, HIDDEN, hs, bits),
        };
        // the EXL3 workspace must cover every draft linear too (a draft pack's shapes are smaller than the head's at
        // the same width, but size it by the largest either way)
        let exl3_ws = match opts.head {
            HeadKind::Exl3 { bits } => linear_workspace_bytes(CHUNK_ROWS, HIDDEN, hs, bits)
                .max(linear_workspace_bytes(CHUNK_ROWS, HIDDEN, INTERMEDIATE, 8))
                .max(linear_workspace_bytes(CHUNK_ROWS, INTERMEDIATE, HIDDEN, 8))
                // fc concatenates the target taps: k = taps x HIDDEN (10,240 for the shipped five) into HIDDEN
                .max(linear_workspace_bytes(CHUNK_ROWS, cfg.target_layer_ids.len() * HIDDEN, HIDDEN, 8)),
        };
        let sc = LinScratch { ws: z(exl3_ws.max(16))? };
        let cx = CtxBufs {
            fc_in: z(cr * tap_w * 2)?,
            ctx: z(cr * HIDDEN * 2)?,
            kproj: z(cr * KV_HEADS * HEAD_DIM * 2)?,
            vproj: z(cr * KV_HEADS * HEAD_DIM * 2)?,
            kn: z(cr * KV_HEADS * HEAD_DIM * 2)?,
            qd: z(cr * KV_HEADS * HEAD_DIM * 2)?,
            pos: z(cr * 4)?,
            rows: RowIndex { slot: DevBuf::zeroed_view(cr * 4)?, pos: DevBuf::zeroed_view(cr * 4)?, rows: cr },
        };
        let bk = BlockBufs {
            ids: z(rows * 4)?,
            pos: z(rows * 4)?,
            anchors: z(opts.max_streams * 4)?,
            kv_rows: RowIndex { slot: DevBuf::zeroed_view(rows * 4)?, pos: DevBuf::zeroed_view(rows * 4)?, rows },
            att_rows: RowIndex { slot: DevBuf::zeroed_view(rows * 4)?, pos: DevBuf::zeroed_view(rows * 4)?, rows },
            x: z(rows * HIDDEN * 2)?,
            h: z(rows * HIDDEN * 2)?,
            o: z(rows * HIDDEN * 2)?,
            q: z(rows * HEADS * HEAD_DIM * 2)?,
            kv: z(rows * KV_HEADS * HEAD_DIM * 2)?,
            q2: z(rows * HEADS * HEAD_DIM * 2)?,
            k2: z(rows * KV_HEADS * HEAD_DIM * 2)?,
            v: z(rows * KV_HEADS * HEAD_DIM * 2)?,
            att: z(rows * HEADS * HEAD_DIM * 2)?,
            g: z(rows * INTERMEDIATE * 2)?,
            u: z(rows * INTERMEDIATE * 2)?,
            sw: z(rows * INTERMEDIATE * 2)?,
            attn_ws: m5a::AttnWorkspace::new(BLOCK, view_cap(opts.max_context))?,
            logits: z(rows * hs * 2)?,
            head_ws: z(head_ws.max(16))?,
            top_ids: z(rows * MAX_TOP_K * 4)?,
            top_vals: z(rows * MAX_TOP_K * 4)?,
            top_ws: z(glue::topk_valid_workspace_bytes(rows, opts.vocab, MAX_TOP_K).max(16))?,
            ones: {
                let mut b = z(rows * RANK * 4)?;
                b.upload(&vec![1.0f32; rows * RANK])?;
                b
            },
            out_tokens: z(rows * 4)?,
            conf: z(rows * 4)?,
            walk: z(opts.max_streams * std::mem::size_of::<WalkSampling>())?,
        };
        let use_graphs = block_graphs_enabled(&|k| std::env::var(k).ok());
        let model = Self {
            cfg: cfg.clone(),
            w,
            kv,
            len: vec![0; opts.slots],
            opts,
            sc,
            cx,
            bk,
            poison_pad: false,
            stage: HostStage::new(),
            graphs: GraphLru::new(GRAPH_CACHE_CAP),
            use_graphs,
        };
        let bytes = model.weight_bytes() + model.kv.bytes() as usize + model.scratch_bytes();
        Ok((model, bytes))
    }

    /// Bytes of the scratch buffers (not weights, not the pool).
    pub fn scratch_bytes(&self) -> usize {
        let (s, c, b) = (&self.sc, &self.cx, &self.bk);
        let bufs = [
            &s.ws,
            &c.fc_in,
            &c.ctx,
            &c.kproj,
            &c.vproj,
            &c.kn,
            &c.qd,
            &c.pos,
            &b.ids,
            &b.pos,
            &b.anchors,
            &b.x,
            &b.h,
            &b.o,
            &b.q,
            &b.kv,
            &b.q2,
            &b.k2,
            &b.v,
            &b.att,
            &b.g,
            &b.u,
            &b.sw,
            &b.logits,
            &b.head_ws,
            &b.top_ids,
            &b.top_vals,
            &b.top_ws,
            &b.ones,
            &b.out_tokens,
            &b.conf,
            &b.walk,
        ];
        bufs.iter().map(|x| x.bytes()).sum::<usize>()
            + self.bk.attn_ws.bytes()
            + 4 * 2 * (c.rows.rows + b.kv_rows.rows + b.att_rows.rows)
    }

    /// Fill the head's pad columns (those past `valid`) with the largest finite bf16 before every top-K: a test of
    /// the pad mask. Costs a synchronisation and a few small copies per round; never on in serving.
    pub fn poison_pad_columns(&mut self, on: bool) {
        self.poison_pad = on;
    }

    pub fn weight_kind(&self) -> WeightKind {
        self.w.kind
    }

    /// Bytes of the weights (fp16 dense linears or EXL3 trellis and scales, norms, Markov tables, confidence head).
    pub fn weight_bytes(&self) -> usize {
        self.w.bytes()
    }

    pub fn kv(&self) -> &DraftKv {
        &self.kv
    }

    pub fn options(&self) -> &DraftOptions {
        &self.opts
    }

    /// Committed context rows of a slot.
    pub fn len(&self, slot: usize) -> usize {
        self.len[slot]
    }

    pub fn is_empty(&self, slot: usize) -> bool {
        self.len[slot] == 0
    }

    // -------------------------------------------------------------------------------------------- slots and rollback

    /// Start a sequence in `slot` with the page list `blocks` (the engine's block ids for positions `256 i ..= 256 i
    /// + 255`, plus the slot's overflow page): the committed length is 0. Pages for positions up to `P + 6` of every
    /// round must be in the list before `propose`.
    pub fn begin_slot(&mut self, slot: usize, blocks: &[u32]) -> Result<(), ModelError> {
        self.set_blocks(slot, blocks)?;
        self.len[slot] = 0;
        Ok(())
    }

    /// [`DraftModel::begin_slot`] whose table upload is ordered on `st` through the draft's host stage.
    pub fn begin_slot_on(&mut self, slot: usize, blocks: &[u32], st: &Stream) -> Result<(), ModelError> {
        self.set_blocks_on(slot, blocks, st)?;
        self.len[slot] = 0;
        Ok(())
    }

    fn check_blocks(&self, slot: usize, blocks: &[u32]) -> Result<(), ModelError> {
        if slot >= self.opts.slots {
            return Err(ModelError::Request(format!("draft slot {slot} of {}", self.opts.slots)));
        }
        if blocks.len() > self.kv.max_blocks() {
            return Err(ModelError::Request(format!("{} blocks, the table holds {}", blocks.len(), self.kv.max_blocks())));
        }
        if let Some(&b) = blocks.iter().find(|&&b| b as usize >= self.kv.pages) {
            return Err(ModelError::Request(format!("block {b} of a {}-page draft pool", self.kv.pages)));
        }
        Ok(())
    }

    /// Replace a slot's page list (the engine grew the sequence); the committed length is unchanged. This legacy form
    /// copies the table synchronously; the serving rig uses [`DraftModel::set_blocks_on`].
    pub fn set_blocks(&mut self, slot: usize, blocks: &[u32]) -> Result<(), ModelError> {
        self.check_blocks(slot, blocks)?;
        self.kv.slot_blocks[slot] = blocks.to_vec();
        let tables = self.kv.slot_blocks.clone();
        self.kv.table.upload(&tables)?;
        Ok(())
    }

    /// [`DraftModel::set_blocks`] in the order of `st`: the first kernel after the upload reads the new table without a
    /// legacy-stream copy serializing the host.
    pub fn set_blocks_on(&mut self, slot: usize, blocks: &[u32], st: &Stream) -> Result<(), ModelError> {
        self.check_blocks(slot, blocks)?;
        self.kv.slot_blocks[slot] = blocks.to_vec();
        let tables = self.kv.slot_blocks.clone();
        self.kv.table.upload_on(&tables, &mut self.stage, st)?;
        Ok(())
    }

    /// Drain the stream every staged upload was queued on and release its host bytes.
    pub fn sync_uploads(&mut self, st: &Stream) -> Result<(), ModelError> {
        self.stage.sync(st)?;
        Ok(())
    }

    /// What the block graph cache has done (target counters stay in the model's own cache; these join the draft fields).
    pub fn graph_counters(&self) -> gb_engine::GraphCounters {
        self.graphs.graph_counters()
    }

    /// Captured block graphs resident.
    pub fn graph_count(&self) -> usize {
        self.graphs.len()
    }

    /// Roll the committed length of `slot` back to `len` rows. Exact and free: rows past `len` are never read (a block
    /// sees nothing past `P + 6` with `P` the new committed length, and it rewrites `P ..= P + 6` before its
    /// attention), and the replay of the same taps rewrites the same bits.
    pub fn rollback(&mut self, slot: usize, len: usize) -> Result<(), ModelError> {
        match self.len.get(slot) {
            Some(&cur) if len <= cur => {
                self.len[slot] = len;
                Ok(())
            }
            Some(&cur) => Err(ModelError::Request(format!("rollback of slot {slot} to {len} rows, committed {cur}"))),
            None => Err(ModelError::Request(format!("draft slot {slot} of {}", self.opts.slots))),
        }
    }

    /// Copy page `src` of every layer's K and V into page `dst` (the copy-on-write of the partial last page of a
    /// prefix-cache restore: the draft's page ids are the target's, so the target's copy of a page and the draft's go
    /// together). `st` orders it with the caller's other work.
    pub fn copy_page(&mut self, src: usize, dst: usize, st: &Stream) -> Result<(), ModelError> {
        if src >= self.kv.pages || dst >= self.kv.pages {
            return Err(ModelError::Request(format!("draft page copy {src} -> {dst} in a pool of {}", self.kv.pages)));
        }
        for layer in self.kv.layers.iter_mut() {
            let bytes = m5a::KvPool::block_bytes();
            layer.k.copy_within(dst * bytes, src * bytes, bytes, st)?;
            layer.v.copy_within(dst * bytes, src * bytes, bytes, st)?;
        }
        Ok(())
    }

    /// Declare that rows `0..len` of `slot` are already in its pages: a prefix-cache restore that shared a snapshot's
    /// draft pages by reference (the prefix-cache seam; the draft's page ids are the target's). The committed length
    /// becomes `len`; the caller owns the claim and must have installed the slot's page list
    /// ([`DraftModel::set_blocks`]) first.
    pub fn adopt_len(&mut self, slot: usize, len: usize) -> Result<(), ModelError> {
        if slot >= self.opts.slots {
            return Err(ModelError::Request(format!("draft slot {slot} of {}", self.opts.slots)));
        }
        let cap = self.kv.slot_blocks[slot].len() * PAGE_TOKENS as usize;
        if len > cap {
            return Err(ModelError::Request(format!(
                "adopting {len} context rows into slot {slot}, which holds pages for {cap}"
            )));
        }
        self.len[slot] = len;
        Ok(())
    }

    // -------------------------------------------------------------------------------------------- context rows

    /// Absorb tap rows: `rows` rows of `taps` (bf16 `[*, taps x 2048]`, the target's residual stream after each tap
    /// layer in ascending layer order, row-major, starting at row `taps_row0`) for positions `pos0 .. pos0 + rows` of
    /// `slot`. Writes each layer's K/V rows into the slot's pages and sets the committed length to `pos0 + rows`.
    /// `pos0` may not leave a hole past the committed length; re-ingesting already committed rows rewrites the same
    /// bits.
    pub fn ingest_taps(
        &mut self,
        slot: usize,
        pos0: usize,
        rows: usize,
        taps: &DevBuf,
        taps_row0: usize,
        st: &Stream,
    ) -> Result<(), ModelError> {
        self.ingest_taps_debug(slot, pos0, rows, taps, taps_row0, st, None)
    }

    /// [`DraftModel::ingest_taps`] that also reads back the rows after `fc` and after `hidden_norm` (the first chunk
    /// only: a test ingests at most `max_ctx_rows` rows).
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_taps_debug(
        &mut self,
        slot: usize,
        pos0: usize,
        rows: usize,
        taps: &DevBuf,
        taps_row0: usize,
        st: &Stream,
        mut dump: Option<&mut CtxDump>,
    ) -> Result<(), ModelError> {
        if slot >= self.opts.slots {
            return Err(ModelError::Request(format!("draft slot {slot} of {}", self.opts.slots)));
        }
        if pos0 > self.len[slot] {
            return Err(ModelError::Request(format!(
                "ingest at position {pos0} leaves a hole: slot {slot} holds {} context rows",
                self.len[slot]
            )));
        }
        let tap_w = self.cfg.target_layer_ids.len() * HIDDEN;
        if taps.bytes() < (taps_row0 + rows) * tap_w * 2 {
            return Err(ModelError::Request(format!(
                "tap buffer of {} bytes holds fewer than {} rows of {tap_w}",
                taps.bytes(),
                taps_row0 + rows
            )));
        }
        let cap = self.kv.slot_blocks[slot].len() * PAGE_TOKENS as usize;
        if pos0 + rows > cap {
            return Err(ModelError::Request(format!("positions up to {} but slot {slot} holds pages for {cap}", pos0 + rows)));
        }
        let Self { w, kv, sc, cx, opts, stage, .. } = self;
        let mut c0 = 0;
        while c0 < rows {
            let c = (rows - c0).min(opts.max_ctx_rows);
            // the chunk's tap rows into the fc input
            unsafe {
                glue::copy_rows(taps.ptr_at((taps_row0 + c0) * tap_w * 2), tap_w, cx.fc_in.ptr(), tap_w, c, tap_w, st)?;
            }
            lin_rows(&w.fc, &cx.fc_in, &mut cx.ctx, c, sc, st)?;
            if let Some(d) = dump.as_deref_mut().filter(|_| c0 == 0) {
                st.sync()?;
                d.fc = vec![0u16; c * HIDDEN];
                cx.ctx.download_range(0, &mut d.fc)?;
            }
            unsafe {
                glue::rmsnorm(cp(&cx.ctx), cp(&w.hidden_norm), cx.ctx.ptr(), c, HIDDEN, EPS, st)?;
            }
            if let Some(d) = dump.as_deref_mut().filter(|_| c0 == 0) {
                st.sync()?;
                d.hidden_norm = vec![0u16; c * HIDDEN];
                cx.ctx.download_range(0, &mut d.hidden_norm)?;
            }
            let pos: Vec<i32> = (0..c).map(|i| (pos0 + c0 + i) as i32).collect();
            stage.upload(&mut cx.pos, &pos, st)?;
            put_row_index(stage, &mut cx.rows, &vec![slot as i32; c], &pos, st)?;
            cx.rows.rows = c;
            for (l, layer) in w.layers.iter().enumerate() {
                lin_pair_rows(&layer.k, &layer.v, &cx.ctx, &mut cx.kproj, &mut cx.vproj, c, sc, st)?;
                unsafe {
                    glue::attn_prep(
                        &CTX_PREP,
                        cp(&cx.kproj),
                        cp(&cx.kproj),
                        cp(&cx.pos),
                        cp(&layer.k_norm),
                        cp(&layer.k_norm),
                        cx.qd.ptr(),
                        std::ptr::null_mut(),
                        cx.kn.ptr(),
                        c,
                        st,
                    )?;
                }
                unsafe {
                    m5a::kv_write(&cx.kn, &cx.vproj, &kv.layers[l], &kv.table, &cx.rows, st)?;
                }
            }
            c0 += c;
        }
        // A single-slot ingestion is the prefill/overflow path: keep its old blocking contract while the copies remain
        // ordered rather than legacy-stream. The batched per-round ingestion below is the one that stays asynchronous.
        self.stage.sync(st)?;
        self.len[slot] = self.len[slot].max(pos0 + rows);
        Ok(())
    }

    /// Absorb the tap rows of SEVERAL slots in one pass (the engine's round: every drafting stream committed a few
    /// rows since its last round): the segments' rows go through `fc`, `hidden_norm` and each layer's K and V
    /// projections together, and each row is written to its own slot's pages at its own position. A row's bits do not
    /// depend on the other rows of the pass (every linear is row-invariant; the prep and the page write are per row),
    /// so the pages hold exactly what one [`DraftModel::ingest_taps`] call per slot would have written. At most
    /// `max_ctx_rows` rows in all, no slot twice, no hole. The index uploads are ordered on `st` and stay asynchronous:
    /// the caller (`SpecRig::propose`) reads no ring row on the host and drains `st` at the end of the round, which is
    /// what makes the ring rows safe to overwrite afterwards. The layer loop is stream-ordered after the uploads.
    pub fn ingest_taps_batch(&mut self, segs: &[IngestSeg], taps: &DevBuf, st: &Stream) -> Result<(), ModelError> {
        let total: usize = segs.iter().map(|g| g.rows).sum();
        if segs.is_empty() || total == 0 {
            return Ok(());
        }
        if total > self.opts.max_ctx_rows {
            return Err(ModelError::Request(format!(
                "a batched ingestion of {total} rows; the draft takes {}",
                self.opts.max_ctx_rows
            )));
        }
        let tap_w = self.cfg.target_layer_ids.len() * HIDDEN;
        for (i, g) in segs.iter().enumerate() {
            if g.slot >= self.opts.slots || segs[..i].iter().any(|o| o.slot == g.slot) {
                return Err(ModelError::Request(format!(
                    "draft slot {} is out of range or repeated in a batched ingestion",
                    g.slot
                )));
            }
            if g.pos0 > self.len[g.slot] {
                return Err(ModelError::Request(format!(
                    "ingest at position {} leaves a hole: slot {} holds {} context rows",
                    g.pos0, g.slot, self.len[g.slot]
                )));
            }
            let cap = self.kv.slot_blocks[g.slot].len() * PAGE_TOKENS as usize;
            if g.pos0 + g.rows > cap {
                return Err(ModelError::Request(format!(
                    "positions up to {} but slot {} holds pages for {cap}",
                    g.pos0 + g.rows,
                    g.slot
                )));
            }
            if taps.bytes() < (g.taps_row0 + g.rows) * tap_w * 2 {
                return Err(ModelError::Request(format!(
                    "tap buffer of {} bytes holds fewer than {} rows of {tap_w}",
                    taps.bytes(),
                    g.taps_row0 + g.rows
                )));
            }
        }
        let Self { w, kv, sc, cx, stage, .. } = self;
        let c = total;
        let mut off = 0usize;
        for g in segs {
            unsafe {
                glue::copy_rows(
                    taps.ptr_at(g.taps_row0 * tap_w * 2),
                    tap_w,
                    cx.fc_in.ptr_at(off * tap_w * 2),
                    tap_w,
                    g.rows,
                    tap_w,
                    st,
                )?;
            }
            off += g.rows;
        }
        lin_rows(&w.fc, &cx.fc_in, &mut cx.ctx, c, sc, st)?;
        unsafe {
            glue::rmsnorm(cp(&cx.ctx), cp(&w.hidden_norm), cx.ctx.ptr(), c, HIDDEN, EPS, st)?;
        }
        let (mut slots, mut pos) = (Vec::with_capacity(c), Vec::with_capacity(c));
        for g in segs {
            for i in 0..g.rows {
                slots.push(g.slot as i32);
                pos.push((g.pos0 + i) as i32);
            }
        }
        // ordered asynchronous copies: the kernels after them read the new indices, and the round's final sync releases
        // the staged bytes (it is also what makes the ring rows safe to overwrite before the next round)
        stage.upload(&mut cx.pos, &pos, st)?;
        put_row_index(stage, &mut cx.rows, &slots, &pos, st)?;
        cx.rows.rows = slots.len();
        for (l, layer) in w.layers.iter().enumerate() {
            lin_pair_rows(&layer.k, &layer.v, &cx.ctx, &mut cx.kproj, &mut cx.vproj, c, sc, st)?;
            unsafe {
                glue::attn_prep(
                    &CTX_PREP,
                    cp(&cx.kproj),
                    cp(&cx.kproj),
                    cp(&cx.pos),
                    cp(&layer.k_norm),
                    cp(&layer.k_norm),
                    cx.qd.ptr(),
                    std::ptr::null_mut(),
                    cx.kn.ptr(),
                    c,
                    st,
                )?;
            }
            unsafe {
                m5a::kv_write(&cx.kn, &cx.vproj, &kv.layers[l], &kv.table, &cx.rows, st)?;
            }
        }
        for g in segs {
            self.len[g.slot] = self.len[g.slot].max(g.pos0 + g.rows);
        }
        Ok(())
    }

    /// The K and V rows (`[rows, 2, 128]` bf16 bits each) of `layer` at positions `pos0 ..` of `slot`, read back from
    /// its pages.
    pub fn read_kv(&self, slot: usize, layer: usize, pos0: usize, rows: usize) -> Result<(Vec<u16>, Vec<u16>), ModelError> {
        let blocks = &self.kv.slot_blocks[slot];
        let te = KV_HEADS * HEAD_DIM;
        let (mut k, mut v) = (vec![0u16; rows * te], vec![0u16; rows * te]);
        for r in 0..rows {
            let p = pos0 + r;
            let blk = *blocks
                .get(p / PAGE_TOKENS as usize)
                .ok_or_else(|| ModelError::Request(format!("position {p} has no page")))? as usize;
            let off = (blk * PAGE_TOKENS as usize + p % PAGE_TOKENS as usize) * te * 2;
            self.kv.layers[layer].k.download_range(off, &mut k[r * te..(r + 1) * te])?;
            self.kv.layers[layer].v.download_range(off, &mut v[r * te..(r + 1) * te])?;
        }
        Ok((k, v))
    }

    // -------------------------------------------------------------------------------------------- the block

    /// One draft round for up to `max_streams` streams: 7 drafted tokens and their confidences per stream. `embed` is
    /// the target's bf16 embedding table `[vocab, 2048]`, `head` its vocabulary head, `k_top` (1..=64) the candidates
    /// per row the Markov walk takes. Every stream's context (`0..P`) must have been ingested (`len(slot) == p`).
    /// Synchronises `stream` and returns.
    pub fn propose(
        &mut self,
        embed: &DevBuf,
        head: &Head<'_>,
        reqs: &[ProposeReq<'_>],
        k_top: usize,
        stream: &Stream,
    ) -> Result<Vec<Proposal>, ModelError> {
        self.propose_debug(embed, head, reqs, k_top, stream, None)
    }

    /// [`DraftModel::propose`] that also reads back the block's activations (the stage tests).
    // not `entry()`: a capture the runtime refuses must leave the map untouched and run the block eagerly instead
    #[allow(clippy::too_many_arguments, clippy::map_entry)]
    pub fn propose_debug(
        &mut self,
        embed: &DevBuf,
        head: &Head<'_>,
        reqs: &[ProposeReq<'_>],
        k_top: usize,
        st: &Stream,
        mut dump: Option<&mut StageDump>,
    ) -> Result<Vec<Proposal>, ModelError> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > self.opts.max_streams {
            return Err(ModelError::Request(format!("a draft round of {n} streams; the draft takes {}", self.opts.max_streams)));
        }
        if !(1..=MAX_TOP_K).contains(&k_top) || k_top > head.valid() {
            return Err(ModelError::Request(format!("k_top {k_top}: 1..={MAX_TOP_K} candidates per row")));
        }
        let kind = match head {
            Head::Exl3 { w, .. } => HeadKind::Exl3 { bits: w.bits },
        };
        if kind != self.opts.head || head.stride() != self.opts.head_stride {
            return Err(ModelError::Request(format!(
                "a {kind:?} head of {} columns for a draft built for {:?} of {} columns",
                head.stride(),
                self.opts.head,
                self.opts.head_stride
            )));
        }
        if head.valid() != self.opts.vocab {
            return Err(ModelError::Request(format!(
                "head of {} columns ({} valid) for a draft sized for {} ({} ids)",
                head.stride(),
                head.valid(),
                self.opts.head_stride,
                self.opts.vocab
            )));
        }
        for (i, r) in reqs.iter().enumerate() {
            if r.slot >= self.opts.slots || reqs[..i].iter().any(|o| o.slot == r.slot) {
                return Err(ModelError::Request(format!("stream {i}: slot {} is out of range or repeated in the round", r.slot)));
            }
            if self.len[r.slot] != r.p {
                return Err(ModelError::Request(format!(
                    "stream {i}: anchor position {} but slot {} holds {} context rows",
                    r.p, r.slot, self.len[r.slot]
                )));
            }
            let cap = self.kv.slot_blocks[r.slot].len() * PAGE_TOKENS as usize;
            if r.p + BLOCK > cap || r.p + BLOCK > self.opts.max_context + BLOCK {
                return Err(ModelError::Request(format!(
                    "stream {i}: position {} + a {BLOCK}-row block past {cap} cached positions / max_context {}",
                    r.p, self.opts.max_context
                )));
            }
        }
        let rows = n * BLOCK;
        let mask = self.cfg.mask_token_id as i32;
        let (mut ids, mut pos, mut kv_slot, mut att_pos) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut views = vec![Vec::new(); self.opts.slots];
        let mut max_ctx = 0;
        for r in reqs {
            // the attention finds a key by its place in the view; everything else keeps the row's own position
            let (pages, start) = attn_view(&self.kv.slot_blocks[r.slot], r.p);
            views[r.slot] = pages.to_vec();
            let keys = r.p + BLOCK - start;
            max_ctx = max_ctx.max(keys);
            ids.push(r.anchor as i32);
            ids.extend(std::iter::repeat_n(mask, BLOCK - 1));
            for j in 0..BLOCK {
                pos.push((r.p + j) as i32);
                kv_slot.push(r.slot as i32);
                att_pos.push((keys - 1) as i32); // every row sees the whole block: the bound is the last row's place
            }
        }
        let anchors: Vec<i32> = reqs.iter().map(|r| r.anchor as i32).collect();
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

        let ctx_cap = view_cap(self.opts.max_context);
        let Self { cfg, w, kv, sc, bk, poison_pad, stage, graphs, use_graphs, .. } = self;
        stage.upload(&mut bk.ids, &ids, st)?;
        stage.upload(&mut bk.pos, &pos, st)?;
        stage.upload(&mut bk.anchors, &anchors, st)?;
        put_row_index(stage, &mut bk.kv_rows, &kv_slot, &pos, st)?;
        bk.kv_rows.rows = rows;
        put_row_index(stage, &mut bk.att_rows, &kv_slot, &att_pos, st)?;
        bk.att_rows.rows = rows;
        kv.view.upload_on(&views, stage, st)?;
        stage.upload(&mut bk.walk, &walks, st)?;
        let rd = |b: &DevBuf, nn: usize| -> Result<Vec<u16>, ModelError> {
            let mut v = vec![0u16; nn];
            b.download_range(0, &mut v)?;
            Ok(v)
        };
        let stride = head.stride();
        let attn_ctx = graph_attn_window(max_ctx, ctx_cap);
        let key = BlockKey { streams: n, attn_ctx, k_top, embed: embed.ptr() as usize, head: head_ptr(head) };
        let mut launched = false;
        if dump.is_none() && !*poison_pad && *use_graphs {
            if graphs.get(&key).is_none() {
                match Graph::begin(st) {
                    Ok(cap) => {
                        let ran = block_forward(cfg, w, kv, sc, bk, embed, head, rows, n, attn_ctx, k_top, false, None, st);
                        match cap.finish(ran) {
                            Ok(g) => {
                                // the victims' launches are done before they are destroyed: `make_room` drains first
                                graphs.make_room(|| st.sync()).map_err(ModelError::Cuda)?;
                                graphs.insert(key, g);
                            }
                            Err(CaptureError::Closure(e)) => {
                                if !matches!(&e, ModelError::Cuda(c) if is_capture_code(c.0)) {
                                    return Err(e);
                                }
                                eprintln!("rexl3 level=warn graph capture invalidated ({e}): running this DSpark block eagerly");
                            }
                            Err(e) => {
                                if let Some(f) = e.fatal() {
                                    return Err(ModelError::Cuda(gb_cuda::CudaError(f.0)));
                                }
                                eprintln!("rexl3 level=warn {e}: running the DSpark block eagerly");
                                *use_graphs = false;
                            }
                        }
                    }
                    // a refused begin is recoverable like the finish path's refusals: only a sticky device fault is fatal
                    Err(e) if is_sticky(e.0) => return Err(ModelError::Cuda(e)),
                    Err(e) => {
                        eprintln!("rexl3 level=warn graph capture refused ({e}): running the DSpark block eagerly");
                        *use_graphs = false;
                    }
                }
            }
            if let Some(g) = graphs.peek(&key) {
                g.launch(st)?;
                launched = true;
            }
        }
        if !launched {
            block_forward(cfg, w, kv, sc, bk, embed, head, rows, n, attn_ctx, k_top, *poison_pad, dump.as_deref_mut(), st)?;
        }
        stage.sync(st)?;
        if let Some(d) = dump {
            d.stride = stride;
            d.logits = rd(&bk.logits, rows * stride)?;
            d.cand_ids = vec![0i32; rows * k_top];
            bk.top_ids.download_range(0, &mut d.cand_ids)?;
            d.cand_vals = vec![0f32; rows * k_top];
            bk.top_vals.download_range(0, &mut d.cand_vals)?;
        }
        let mut toks = vec![0i32; rows];
        bk.out_tokens.download_range(0, &mut toks)?;
        let mut conf = vec![0f32; rows];
        bk.conf.download_range(0, &mut conf)?;
        Ok((0..n)
            .map(|s| Proposal {
                tokens: toks[s * BLOCK..(s + 1) * BLOCK].iter().map(|&t| t as u32).collect(),
                confidence: conf[s * BLOCK..(s + 1) * BLOCK].to_vec(),
            })
            .collect())
    }
}

/// The draft on a device: weights, pool and scratch.
pub struct DraftModel {
    pub cfg: DSparkConfig,
    w: Weights,
    kv: DraftKv,
    opts: DraftOptions,
    /// Committed context rows per slot (the draft's view of the committed length).
    len: Vec<usize>,
    sc: LinScratch,
    cx: CtxBufs,
    bk: BlockBufs,
    /// Test knob ([`DraftModel::poison_pad_columns`]).
    poison_pad: bool,
    /// Host bytes of the ordered H2D uploads, live until the draft stream is drained.
    stage: HostStage,
    /// CUDA graphs of the block forward, bounded and keyed by [`BlockKey`]; `REXL3_DSPARK_GRAPH=0` runs the block eagerly.
    graphs: GraphLru<BlockKey, Graph>,
    use_graphs: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_options_enforce_the_262144_context_cap() {
        let base = |max_context: usize| DraftOptions {
            slots: 1,
            pages: 1026,
            max_streams: 1,
            max_ctx_rows: 512,
            max_context,
            max_blocks: max_context.div_ceil(PAGE_TOKENS as usize) + 1,
            vocab: 130_560,
            target_layers: 28,
            head_stride: 130_560,
            head: HeadKind::Exl3 { bits: 6 },
        };
        base(4096).check().unwrap();
        base(262_144).check().unwrap();
        for bad in [0usize, 262_145, 524_288] {
            let e = base(bad).check().unwrap_err().to_string();
            assert!(e.contains("262144") && e.contains("context cap"), "bad={bad}: {e}");
        }
    }
}
