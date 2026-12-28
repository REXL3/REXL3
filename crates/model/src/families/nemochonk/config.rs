//! `params.json` of a NemoChonk checkpoint, read and validated.
//!
//! The checkpoint is in Mistral's layout: `params.json` beside the weights, and no `config.json`. This family serves two
//! geometries, NemoChonk-Nano-95B and NemoChonk-Flash-422B, and its kernels carry each as compile-time constants, so the reader is
//! closed: `dim` picks the geometry's [`Table`], every field a kernel depends on must hold that table's value, and a field that
//! would switch on an operation the engine does not have (a positional encoding, low-rank attention, KV sharing, a residual
//! discount) must be absent or `null`. A refusal names the field, what it holds and what was expected. A file that mixes the two
//! models' values is refused like any other. Fields the engine never reads (initialisation scales, training-time settings) are not
//! checked.
//!
//! Four differences are not sizes, and the config carries each as a fact: [`NemoChonkConfig::fp8_linears`],
//! [`NemoChonkConfig::bias_space`], [`NemoChonkConfig::decay_floor`] and [`MtpShape::shortcut`].
//!
//! The layer pattern is one character a sublayer: `M` a Gated DeltaProduct mixer, `*` sparse attention with its own indexer,
//! `E` a latent mixture-of-experts feed-forward, `-` a dense feed-forward. A mixer starts a block and the feed-forward that
//! follows it, if any, belongs to that block; the tensors of both are named by the sublayer's index.

use gb_cuda::nck_geom::Geom;
use serde_json::Value;
use std::path::Path;

/// The architecture name of a pack's `config.json` (a pack this project writes; the source checkpoint has no `config.json`).
pub const ARCHITECTURE: &str = "NemoChonkForCausalLM";
/// The `model_type` of a pack's `config.json`.
pub const MODEL_TYPE: &str = "nemochonk";
/// The checkpoint's own configuration file.
pub use crate::family::PARAMS_FILE;

/// A key of a pack's `config.json` (never of `params.json`): the parts of the model the pack leaves out, as the pack writer
/// states them. An object `{"sublayers": N, "mtp": bool, "vision": bool}` ([`Truncation`]); `note`, free text for people, is
/// the one other key read, and any other key is refused.
pub const TRUNCATE_KEY: &str = "rexl3_truncated";

/// The marker's optional key for a bring-up pack that keeps the MTP block beside a cut trunk: `true` states that the block reads the cut
/// trunk's last hidden row, not the model's ([`NemoChonkConfig::cut_with_drafter`]). Its drafts mean nothing as text; the trunk still
/// checks each one, so the drafter's code runs on real weights before a whole pack exists.
pub const MTP_READS_CUT: &str = "mtp_reads_cut";

/// The `rexl3_truncated` marker of a pack's `config.json`: what of the source model the pack holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Truncation {
    /// The trunk's first this-many sublayers ([`NemoChonkConfig::truncated`]).
    pub sublayers: usize,
    /// Whether the pack holds the MTP block. Only a whole trunk can ([`MTP_READS_CUT`] is the stated exception): the block reads the last
    /// sublayer's hidden state.
    pub mtp: bool,
    /// Whether the pack holds the vision tower and its adapter.
    pub vision: bool,
}

impl Truncation {
    /// Read the marker. All three keys are required: a pack writer states each part, so a missing key is not read as a default.
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let o = v.as_object().ok_or_else(|| format!("`{TRUNCATE_KEY}` is {v}: expected an object"))?;
        if let Some(k) = o.keys().find(|k| !["sublayers", "mtp", "vision", "note", MTP_READS_CUT].contains(&k.as_str())) {
            return Err(format!("`{TRUNCATE_KEY}`: unknown key `{k}` (read: sublayers, mtp, vision, note, {MTP_READS_CUT})"));
        }
        let field = |k: &str| o.get(k).ok_or_else(|| format!("`{TRUNCATE_KEY}`: no `{k}`"));
        let flag =
            |k: &str| field(k)?.as_bool().ok_or_else(|| format!("`{TRUNCATE_KEY}/{k}` is {}: expected true or false", o[k]));
        let n = field("sublayers")?;
        let sublayers = n.as_u64().ok_or_else(|| format!("`{TRUNCATE_KEY}/sublayers` is {n}: expected a whole number"))? as usize;
        Ok(Self { sublayers, mtp: flag("mtp")?, vision: flag("vision")? })
    }
}

/// Residual streams a token carries.
pub const STREAMS: usize = 3;
pub const VOCAB: usize = 262_144;

/// Where a router adds its load-balancing bias to pick the experts. The weights of the picked experts never see the bias: they are
/// the sigmoids of the logits either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasSpace {
    /// `sigmoid(logit) + bias`.
    Score,
    /// `logit + bias`.
    Logit,
}

/// Everything in which the two served models differ. All other checked fields hold one value for both.
struct Table {
    geom: Geom,
    /// Sublayers with `M`, `*`, `E` and `-` counts of the pattern.
    sublayers: usize,
    counts: [usize; 4],
    index_heads: usize,
    /// The checkpoint has a `quantization` block: weights and inputs of the linears are FP8 values.
    fp8_linears: bool,
    bias_space: BiasSpace,
    decay_floor: Option<f32>,
    mtp_shortcut: bool,
}

const NANO: Table = Table {
    geom: Geom::NANO,
    sublayers: 72,
    counts: [32, 8, 28, 4],
    index_heads: 4,
    fp8_linears: true,
    bias_space: BiasSpace::Score,
    decay_floor: None,
    mtp_shortcut: true,
};

const FLASH: Table = Table {
    geom: Geom::FLASH,
    sublayers: 92,
    counts: [40, 12, 36, 4],
    index_heads: 8,
    fp8_linears: false,
    bias_space: BiasSpace::Logit,
    decay_floor: Some(-20.0),
    mtp_shortcut: false,
};

/// The table `dim` names.
fn table(root: &Value) -> Result<&'static Table, String> {
    let v = at(root, "dim");
    let dim = v.and_then(Value::as_u64);
    [&NANO, &FLASH]
        .into_iter()
        .find(|t| dim == Some(t.geom.dim as u64))
        .ok_or_else(|| format!("`dim` is {}: this engine is built for {} and {}", show(v), NANO.geom.dim, FLASH.geom.dim))
}

/// The token mixer of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated DeltaProduct: a delta rule with three updates a token over a fixed-size state.
    Gdp,
    /// Sparse attention over the tokens its indexer selects, with a paged cache.
    Dsa,
}

/// The feed-forward of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    /// Routed experts at a latent width, plus a shared expert.
    LatentMoe,
    Dense,
}

/// One block: a mixer and at most one feed-forward, each named by its sublayer index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: MixerKind,
    pub mixer_sublayer: usize,
    pub ffn: Option<(FfnKind, usize)>,
}

/// The Gated DeltaProduct mixer's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpShape {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Delta-rule updates a token.
    pub updates: usize,
    pub conv_taps: usize,
}

impl GdpShape {
    /// Channels of the causal convolution: `[q | k | v]`.
    pub fn conv_channels(&self) -> usize {
        self.heads * (self.key_dim + self.updates * (self.key_dim + self.value_dim))
    }
    /// Values of one sequence's state matrix in one layer.
    pub fn state_elems(&self) -> usize {
        self.heads * self.value_dim * self.key_dim
    }
}

/// The sparse attention and its indexer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsaShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Tokens the indexer selects; a context no longer than this is attended densely.
    pub top_k: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    /// The cached K and V rows are FP8 codes with an f32 scale for every 128 values.
    pub fp8_kv: bool,
    /// The cached indexer keys are FP8 codes with one f32 scale a key.
    pub fp8_index: bool,
}

/// The format the drafter's cached K and V rows are kept in. Both checkpoints say `mtp/fp8_kv_cache: false`; FP8 is this engine's
/// default, the smaller cache (528 B a token against 1,024). It can cost accepted drafts and never a token: the trunk checks every
/// draft. Measured so far as the KL of the first draft step between the two forms: 2.7e-3 for the 95B model (`memory`), 1.6e-2 on nine
/// sublayers of the 422B one, where the reference with another summation order moves by as much (1.7e-2). Acceptance with each on the
/// whole 422B model is not measured yet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrafterKv {
    /// FP8 codes with an f32 scale for every 128 values, as the trunk's rows.
    #[default]
    Fp8,
    /// BF16 values, as the checkpoint states.
    Bf16,
}

/// The environment switch that names the drafter's cache format at boot: `fp8` (the default) or `bf16`.
pub const DRAFTER_KV_SWITCH: &str = "REXL3_NCK_DRAFTER_KV";

impl DrafterKv {
    /// The format a value of [`DRAFTER_KV_SWITCH`] names; unset is the default and any other value is refused.
    pub fn parse(v: Option<&str>) -> Result<Self, String> {
        match v {
            None | Some("fp8") => Ok(DrafterKv::Fp8),
            Some("bf16") => Ok(DrafterKv::Bf16),
            Some(v) => Err(format!("{DRAFTER_KV_SWITCH}={v:?} must be fp8 or bf16")),
        }
    }

    /// The cache kernels' form of these rows.
    pub fn rows(self) -> gb_cuda::nck_dsa::KvRows {
        match self {
            DrafterKv::Fp8 => gb_cuda::nck_dsa::KvRows::Fp8,
            DrafterKv::Bf16 => gb_cuda::nck_dsa::KvRows::Bf16,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DrafterKv::Fp8 => "fp8",
            DrafterKv::Bf16 => "bf16",
        }
    }
}

/// The latent mixture of experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeShape {
    pub experts: usize,
    pub top: usize,
    pub latent: usize,
    pub hidden: usize,
    pub shared: usize,
    pub routed_scale: f32,
}

/// The multi-token-prediction block: one sparse-attention and MoE block applied `depth` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpShape {
    pub depth: usize,
    /// The routed experts read the block's input before the attention (as the trunk's do); without it they read what the shared
    /// expert reads, the normed state after the attention.
    pub shortcut: bool,
    /// The attention as the checkpoint states it.
    pub dsa: DsaShape,
    /// How this engine keeps its cached K and V rows, whatever [`MtpShape::dsa`] says.
    pub kv: DrafterKv,
}

impl MtpShape {
    /// The attention with the cache as this engine keeps it ([`MtpShape::kv`]).
    pub fn dsa_as_kept(&self) -> DsaShape {
        DsaShape { fp8_kv: self.kv == DrafterKv::Fp8, fp8_index: true, ..self.dsa }
    }
}

/// The vision tower, as far as the plan needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionShape {
    pub layers: usize,
    pub hidden: usize,
    pub patch: usize,
    pub merge: usize,
    pub max_image: usize,
    pub image_token_id: u32,
}

/// A validated `params.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    /// The sizes the kernels are compiled for.
    pub geom: Geom,
    /// The checkpoint quantizes its linears: their weights are FP8 values with a scale a block of 32 inputs, and what they read is
    /// rounded to FP8 the same way. `false` leaves both BF16. The routed experts, the indexer's queries and keys and the cached K
    /// and V rows are FP8 in both models.
    pub fp8_linears: bool,
    pub bias_space: BiasSpace,
    /// The least value of a GDP head's log decay, if it has one.
    pub decay_floor: Option<f32>,
    pub blocks: Vec<Block>,
    pub gdp: GdpShape,
    pub dsa: DsaShape,
    pub moe: MoeShape,
    pub dense_hidden: usize,
    pub max_context: usize,
    pub norm_eps: f32,
    /// The retention factor's range: a stream keeps at least `1 - max_forget` of itself a write.
    pub max_forget: f32,
    /// The squared ReLU's clamp: `relu(c * tanh(z / c))^2`.
    pub relu2_clamp: f32,
    pub mtp: Option<MtpShape>,
    pub vision: Option<VisionShape>,
    /// `Some(n)` for a truncated trunk: the sublayers of the model it was cut from.
    pub truncated_from: Option<usize>,
}

impl NemoChonkConfig {
    /// Read and validate `<dir>/params.json`; a pack's `config.json` beside it may shorten the trunk ([`TRUNCATE_KEY`]).
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join(PARAMS_FILE);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cfg = Self::from_json(&root).map_err(|e| format!("{PARAMS_FILE}: {e}"))?;
        let kv = DrafterKv::parse(std::env::var(DRAFTER_KV_SWITCH).ok().as_deref())?;
        cfg.mtp = cfg.mtp.map(|m| MtpShape { kv, ..m });
        let pack = dir.join("config.json");
        if !pack.exists() {
            return Ok(cfg);
        }
        let text = std::fs::read_to_string(&pack).map_err(|e| format!("{}: {e}", pack.display()))?;
        let pack_root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        match pack_root.get(TRUNCATE_KEY) {
            None | Some(Value::Null) => Ok(cfg),
            Some(v) => {
                let t = Truncation::from_json(v).map_err(|e| format!("config.json: {e}"))?;
                let reads_cut = match v.get(MTP_READS_CUT) {
                    None => false,
                    Some(b) => b.as_bool().ok_or_else(|| format!("config.json: `{TRUNCATE_KEY}/{MTP_READS_CUT}` is {b}"))?,
                };
                let cut = if reads_cut { cfg.cut_with_drafter(&t) } else { cfg.cut(&t) };
                cut.map_err(|e| format!("config.json: {e}"))
            }
        }
    }

    /// The model as a pack's `rexl3_truncated` marker states it: the trunk cut at `t.sublayers`, without the drafter and the
    /// tower when the marker says the pack leaves them out. A marker that claims a part `params.json` does not have, or the
    /// drafter beside a cut trunk, is refused.
    pub fn cut(self, t: &Truncation) -> Result<Self, String> {
        let used = self.sublayers();
        if t.mtp && t.sublayers != used {
            return Err(format!(
                "`{TRUNCATE_KEY}` keeps the MTP block with {} of the {used} sublayers: the block reads the last sublayer",
                t.sublayers
            ));
        }
        if t.mtp && self.mtp.is_none() {
            return Err(format!("`{TRUNCATE_KEY}/mtp` is true and params.json has no `mtp` block"));
        }
        if t.vision && self.vision.is_none() {
            return Err(format!("`{TRUNCATE_KEY}/vision` is true and params.json has no `vision_encoder`"));
        }
        let mut c = self.truncated(t.sublayers)?;
        if !t.mtp {
            c.mtp = None;
        }
        if !t.vision {
            c.vision = None;
        }
        Ok(c)
    }

    /// The model as a marker with [`MTP_READS_CUT`] states it: [`Self::cut`], with the MTP block kept beside the cut trunk.
    pub fn cut_with_drafter(self, t: &Truncation) -> Result<Self, String> {
        let mtp = self.mtp;
        if !t.mtp || t.sublayers == self.sublayers() {
            return Err(format!("`{TRUNCATE_KEY}/{MTP_READS_CUT}` is true: it needs `mtp: true` and a cut trunk"));
        }
        if mtp.is_none() {
            return Err(format!("`{TRUNCATE_KEY}/mtp` is true and params.json has no `mtp` block"));
        }
        let mut c = self.cut(&Truncation { mtp: false, ..*t })?;
        c.mtp = mtp;
        Ok(c)
    }

    /// The model cut after its first `sublayers` sublayers: the embedding, those blocks, then the final readout and the
    /// head. A bring-up shape (a pack of the first blocks boots and decodes before the full pack exists); its output is
    /// not the model's. The cut must fall between two blocks, and the drafter, which reads the full trunk's last hidden
    /// state, is dropped.
    pub fn truncated(mut self, sublayers: usize) -> Result<Self, String> {
        let used = self.sublayers();
        if sublayers == used {
            return Ok(self);
        }
        let keep = self.blocks.iter().take_while(|b| b.ffn.map_or(b.mixer_sublayer, |f| f.1) < sublayers).count();
        let kept: usize = self.blocks[..keep].iter().map(|b| 1 + b.ffn.is_some() as usize).sum();
        if sublayers == 0 || sublayers > used || kept != sublayers {
            return Err(format!(
                "`{TRUNCATE_KEY}/sublayers` is {sublayers}: expected a cut between two blocks of the {used} sublayers (the nearest below is {kept})"
            ));
        }
        self.blocks.truncate(keep);
        self.truncated_from = Some(used);
        self.mtp = None;
        Ok(self)
    }

    /// Sublayers of this trunk (72 or 92, or fewer for a truncated pack).
    pub fn sublayers(&self) -> usize {
        self.blocks.iter().map(|b| 1 + b.ffn.is_some() as usize).sum()
    }

    pub fn from_json(root: &Value) -> Result<Self, String> {
        if !root.is_object() {
            return Err("not a JSON object".into());
        }
        let t = table(root)?;
        let geom = t.geom;
        // the trunk's widths, which the kernels carry as constants
        for (k, want) in [
            ("n_layers", t.sublayers),
            ("vocab_size", VOCAB),
            ("n_heads", geom.attn_heads),
            ("n_kv_heads", 1),
            ("head_dim", 256),
            ("hidden_dim", geom.dense_hidden),
        ] {
            expect_usize(root, k, want)?;
        }
        // operations this engine does not have: each must be off
        for k in [
            "ragged_attention",
            "softmax_tanh_gating",
            "llama_4_scaling",
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
            "yarn",
            "kv_sharing",
            "residual/residual_discount",
        ] {
            expect_null(root, k)?;
        }
        match t.decay_floor {
            None => expect_null(root, "gdp/decay/lower_bound")?,
            Some(f) => {
                expect_f32(root, "gdp/decay/lower_bound", f)?;
            }
        }
        for k in ["tied_embeddings", "ssmax_scaling", "lerope", "dsa/ssmax_scaling", "residual/wide_residual/wide_embedding"] {
            expect_bool(root, k, false)?;
        }
        for (k, want) in [
            ("nope", "nope"),
            ("ffn_type", "squared_relu"),
            ("layer_naming_convention", "megatron"),
            ("gdp/output_gate", "mamba2"),
            ("gdp/decay/activation", "softplus"),
            ("moe/renorm_strategy", "NORMALIZED_SIGMOID"),
            (
                "moe/router_bias_space",
                match t.bias_space {
                    BiasSpace::Score => "score",
                    BiasSpace::Logit => "logit",
                },
            ),
        ] {
            expect_str(root, k, want)?;
        }
        for k in [
            "unemb_logits_in_fp32",
            "moe/expert_latent_rms_norm",
            "moe/shortcut_moe_pos1",
            "moe/use_load_balancing_bias",
            "dsa/match_nope",
        ] {
            expect_bool(root, k, true)?;
        }
        if t.fp8_linears {
            check_quantization(root)?;
        } else {
            expect_null(root, "quantization")?;
        }
        for (k, want) in [
            ("moe/route_every_n", 1),
            ("moe/first_k_dense_replace", 0),
            ("moe/num_expert_groups", 1),
            ("moe/num_expert_groups_per_tok", 1),
            ("dsa/rope_head_dim", 0),
            ("residual/wide_residual/num_residuals", STREAMS),
        ] {
            expect_usize(root, k, want)?;
        }
        let norm_eps = expect_f32(root, "norm_eps", 1e-5)?;
        expect_f32(root, "dsa/norm_eps", 1e-6)?;
        let max_forget = expect_f32(root, "residual/wide_residual/retention/max_forget", 0.1)?;
        let relu2_clamp = expect_f32(root, "squared_relu_tanh_clamp_scale", 16.0)?;

        let gdp = GdpShape { heads: geom.gdp_heads, key_dim: 128, value_dim: 64, updates: 3, conv_taps: 4 };
        for (k, want) in [
            ("gdp/n_qk_heads", gdp.heads),
            ("gdp/n_v_heads", gdp.heads),
            ("gdp/qk_head_dim", gdp.key_dim),
            ("gdp/v_head_dim", gdp.value_dim),
            ("gdp/num_householder", gdp.updates),
            ("gdp/conv_kernel_size", gdp.conv_taps),
        ] {
            expect_usize(root, k, want)?;
        }

        let dsa = dsa_shape(root, "dsa", t, true)?;
        let moe =
            MoeShape { experts: 512, top: 10, latent: geom.latent, hidden: geom.expert_hidden, shared: 1, routed_scale: 3.16 };
        for (k, want) in [
            ("moe/num_experts", moe.experts),
            ("moe/num_experts_per_tok", moe.top),
            ("moe/expert_latent_dim", moe.latent),
            ("moe/expert_hidden_dim", moe.hidden),
            ("moe/num_shared_experts", moe.shared),
        ] {
            expect_usize(root, k, want)?;
        }
        expect_f32(root, "moe/routed_scale", moe.routed_scale)?;

        let pattern = at(root, "hybrid_layer_pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("`hybrid_layer_pattern` is {}: expected a string", show(at(root, "hybrid_layer_pattern"))))?;
        let blocks = blocks_of(pattern)?;
        check_counts(t, &blocks)?;
        check_sharing(root, &blocks)?;

        let max_context = get_usize(root, "max_position_embeddings")?;
        if max_context == 0 {
            return Err("`max_position_embeddings` is 0".into());
        }

        let mtp = match at(root, "mtp") {
            None | Some(Value::Null) => None,
            Some(_) => {
                expect_usize(root, "mtp/n_layers", 1)?;
                expect_bool(root, "mtp/is_moe", true)?;
                if t.mtp_shortcut {
                    expect_bool(root, "mtp/shortcut_moe", true)?;
                } else {
                    expect_null(root, "mtp/shortcut_moe")?;
                }
                expect_str(root, "mtp/nope", "nope")?;
                expect_str(root, "mtp/norm_strategy", "megatron")?;
                expect_str(root, "mtp/target_activation_layers", "-1")?;
                for k in ["mtp/ragged_attention", "mtp/dspark", "mtp/dsa/sharing"] {
                    expect_null(root, k)?;
                }
                let depth = get_usize(root, "mtp/depth")?;
                if depth == 0 || depth > 8 {
                    return Err(format!("`mtp/depth` is {depth}: expected 1 to 8"));
                }
                Some(MtpShape {
                    depth,
                    shortcut: t.mtp_shortcut,
                    dsa: dsa_shape(root, "mtp/dsa", t, false)?,
                    kv: DrafterKv::default(),
                })
            }
        };

        let vision = match at(root, "vision_encoder") {
            None | Some(Value::Null) => None,
            Some(_) => {
                let g = |k: &str| get_usize(root, &format!("vision_encoder/{k}"));
                let v = VisionShape {
                    layers: g("num_hidden_layers")?,
                    hidden: g("hidden_size")?,
                    patch: g("patch_size")?,
                    merge: g("spatial_merge_size")?,
                    max_image: g("max_image_size")?,
                    image_token_id: g("image_token_id")? as u32,
                };
                if v.layers == 0 || v.hidden == 0 || v.patch == 0 || v.merge == 0 || v.max_image < v.patch * v.merge {
                    return Err(format!("`vision_encoder`: a zero or impossible extent ({v:?})"));
                }
                Some(v)
            }
        };

        Ok(Self {
            geom,
            fp8_linears: t.fp8_linears,
            bias_space: t.bias_space,
            decay_floor: t.decay_floor,
            blocks,
            gdp,
            dsa,
            moe,
            dense_hidden: geom.dense_hidden,
            max_context,
            norm_eps,
            max_forget,
            relu2_clamp,
            mtp,
            vision,
            truncated_from: None,
        })
    }

    pub fn gdp_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count()
    }
    pub fn dsa_layers(&self) -> usize {
        self.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count()
    }
    pub fn moe_layers(&self) -> usize {
        self.blocks.iter().filter(|b| matches!(b.ffn, Some((FfnKind::LatentMoe, _)))).count()
    }
    pub fn dense_layers(&self) -> usize {
        self.blocks.iter().filter(|b| matches!(b.ffn, Some((FfnKind::Dense, _)))).count()
    }
}

/// Whether `root` is a `params.json` of this family: it names the layer pattern and carries the three blocks no other family has
/// together. A claim is not a validation; [`NemoChonkConfig::from_json`] is.
pub fn claims(root: &Value) -> bool {
    root.get("hybrid_layer_pattern").is_some_and(Value::is_string)
        && root.get("gdp").is_some_and(Value::is_object)
        && root.get("residual").and_then(|r| r.get("wide_residual")).is_some_and(Value::is_object)
        && root.get("dsa").is_some_and(Value::is_object)
}

/// The FP8 rounding of a quantized checkpoint's weights and activations: E4M3 values, one power-of-two scale for every 32 inputs.
fn check_quantization(root: &Value) -> Result<(), String> {
    for (k, want) in [
        ("quantization/qformat_weight", "fp8_e4m3"),
        ("quantization/qformat_act", "fp8_e4m3"),
        ("quantization/qscheme_weight", "BLOCK"),
        ("quantization/qscheme_act", "BLOCK"),
    ] {
        expect_str(root, k, want)?;
    }
    for k in [
        "quantization/qdynamic_act",
        "quantization/use_ue8m0_for_qscales",
        "quantization/quantize_attn_projections",
        "quantization/quantize_indexer_q_projection",
    ] {
        expect_bool(root, k, true)?;
    }
    expect_bool(root, "quantization/quantize_kv_a", false)?;
    expect_usize(root, "quantization/block_size_in", 32)?;
    expect_usize(root, "quantization/block_size_out", 1)
}

/// The blocks a pattern describes. It must be well formed: it starts with a mixer and no two feed-forwards are adjacent.
pub fn blocks_of(pattern: &str) -> Result<Vec<Block>, String> {
    let mut blocks: Vec<Block> = Vec::new();
    for (i, c) in pattern.chars().enumerate() {
        match c {
            'M' | '*' => {
                blocks.push(Block { mixer: if c == 'M' { MixerKind::Gdp } else { MixerKind::Dsa }, mixer_sublayer: i, ffn: None })
            }
            'E' | '-' => {
                let kind = if c == 'E' { FfnKind::LatentMoe } else { FfnKind::Dense };
                match blocks.last_mut() {
                    Some(b) if b.ffn.is_none() => b.ffn = Some((kind, i)),
                    _ => return Err(format!("`hybrid_layer_pattern`: the feed-forward `{c}` at {i} follows no mixer")),
                }
            }
            other => return Err(format!("`hybrid_layer_pattern`: unknown sublayer `{other}` at {i}")),
        }
    }
    Ok(blocks)
}

/// The pattern must be the one the engine's schedule was built for in its counts of `M`, `*`, `E` and `-`.
fn check_counts(t: &Table, blocks: &[Block]) -> Result<(), String> {
    let count = |f: &dyn Fn(&Block) -> bool| blocks.iter().filter(|b| f(b)).count();
    let found = [
        count(&|b| b.mixer == MixerKind::Gdp),
        count(&|b| b.mixer == MixerKind::Dsa),
        count(&|b| matches!(b.ffn, Some((FfnKind::LatentMoe, _)))),
        count(&|b| matches!(b.ffn, Some((FfnKind::Dense, _)))),
    ];
    let (n, [m, a, e, d], [wm, wa, we, wd]) = (found.iter().sum::<usize>(), found, t.counts);
    if n != t.sublayers || found != t.counts {
        return Err(format!(
            "`hybrid_layer_pattern`: {n} sublayers with {m} M, {a} *, {e} E and {d} - (expected {} with {wm}, {wa}, {we} and {wd})",
            t.sublayers
        ));
    }
    Ok(())
}

/// `dsa.sharing` lists one entry a sublayer: `full` (the layer scores its own selection) exactly at the attention sublayers and
/// `off` everywhere else. A layer that reuses another's selection is not built.
fn check_sharing(root: &Value, blocks: &[Block]) -> Result<(), String> {
    let v = at(root, "dsa/sharing");
    let s = v.and_then(Value::as_str).ok_or_else(|| format!("`dsa/sharing` is {}: expected a string", show(v)))?;
    let entries: Vec<&str> = s.split(',').collect();
    let sublayers = blocks.iter().map(|b| 1 + b.ffn.is_some() as usize).sum::<usize>();
    if entries.len() != sublayers {
        return Err(format!("`dsa/sharing` has {} entries: expected {sublayers}", entries.len()));
    }
    for (i, e) in entries.iter().enumerate() {
        let attention = blocks.iter().any(|b| b.mixer == MixerKind::Dsa && b.mixer_sublayer == i);
        let want = if attention { "full" } else { "off" };
        if *e != want {
            return Err(format!("`dsa/sharing` entry {i} is `{e}`: expected `{want}`"));
        }
    }
    Ok(())
}

fn dsa_shape(root: &Value, path: &str, t: &Table, fp8_kv: bool) -> Result<DsaShape, String> {
    let d = DsaShape {
        heads: t.geom.attn_heads,
        kv_heads: 1,
        head_dim: 256,
        top_k: 2048,
        index_heads: t.index_heads,
        index_dim: 128,
        fp8_kv,
        fp8_index: true,
    };
    expect_usize(root, &format!("{path}/topk"), d.top_k)?;
    expect_usize(root, &format!("{path}/n_heads"), d.index_heads)?;
    expect_usize(root, &format!("{path}/head_dim"), d.index_dim)?;
    expect_bool(root, &format!("{path}/fp8_indexer"), d.fp8_index)?;
    expect_bool(root, &format!("{path}/fp8_kv_cache"), d.fp8_kv)?;
    Ok(d)
}

/// The value at a `/`-separated path of object keys.
fn at<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('/').try_fold(root, |v, k| v.get(k))
}

fn show(v: Option<&Value>) -> String {
    v.map_or_else(|| "absent".to_string(), Value::to_string)
}

fn get_usize(root: &Value, path: &str) -> Result<usize, String> {
    let v = at(root, path);
    v.and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| format!("`{path}` is {}: expected a whole number", show(v)))
}

fn expect_usize(root: &Value, path: &str, want: usize) -> Result<(), String> {
    let v = at(root, path);
    if v.and_then(Value::as_u64) == Some(want as u64) {
        Ok(())
    } else {
        Err(format!("`{path}` is {}: this engine is built for {want}", show(v)))
    }
}

fn expect_bool(root: &Value, path: &str, want: bool) -> Result<(), String> {
    let v = at(root, path);
    if v.and_then(Value::as_bool) == Some(want) {
        Ok(())
    } else {
        Err(format!("`{path}` is {}: this engine is built for {want}", show(v)))
    }
}

fn expect_str(root: &Value, path: &str, want: &str) -> Result<(), String> {
    let v = at(root, path);
    if v.and_then(Value::as_str) == Some(want) {
        Ok(())
    } else {
        Err(format!("`{path}` is {}: this engine is built for \"{want}\"", show(v)))
    }
}

/// Absent and `null` both mean the operation is off.
fn expect_null(root: &Value, path: &str) -> Result<(), String> {
    match at(root, path) {
        None | Some(Value::Null) => Ok(()),
        Some(v) => Err(format!("`{path}` is {v}: the engine has no such operation (expected null)")),
    }
}

/// The field as the f32 the kernels use, which must be the f32 nearest `want`.
fn expect_f32(root: &Value, path: &str, want: f32) -> Result<f32, String> {
    let v = at(root, path);
    match v.and_then(Value::as_f64) {
        Some(x) if x as f32 == want => Ok(want),
        _ => Err(format!("`{path}` is {}: this engine is built for {want}", show(v))),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The published sizes of NemoChonk-Nano, by hand.
    const SUBLAYERS: usize = 72;
    const BLOCKS: usize = 40;

    pub const PARAMS: &str = include_str!("../../../../../testdata/nemochonk/params.json");
    pub const PARAMS_FLASH: &str = include_str!("../../../../../testdata/nemochonk/params_flash.json");

    pub fn root_flash() -> Value {
        serde_json::from_str(PARAMS_FLASH).unwrap()
    }

    /// NemoChonk-Flash as published.
    pub fn flash() -> NemoChonkConfig {
        NemoChonkConfig::from_json(&root_flash()).expect("the fixture is the published params.json")
    }

    pub fn root() -> Value {
        serde_json::from_str(PARAMS).unwrap()
    }

    pub fn real() -> NemoChonkConfig {
        NemoChonkConfig::from_json(&root()).expect("the fixture is the published params.json")
    }

    /// `root` with the value at `path` replaced (or removed for `None`).
    fn with(path: &str, value: Option<Value>) -> Value {
        edit(root(), path, value)
    }

    fn edit(mut r: Value, path: &str, value: Option<Value>) -> Value {
        let (parents, leaf) = match path.rsplit_once('/') {
            Some((p, l)) => (p.split('/').collect::<Vec<_>>(), l),
            None => (Vec::new(), path),
        };
        let mut v = &mut r;
        for k in parents {
            v = v.get_mut(k).unwrap();
        }
        let obj = v.as_object_mut().unwrap();
        match value {
            Some(x) => {
                obj.insert(leaf.to_string(), x);
            }
            None => {
                obj.remove(leaf).expect("the fixture has the field");
            }
        }
        r
    }

    #[test]
    fn the_published_params_give_forty_blocks_by_hand() {
        let c = real();
        assert_eq!(c.blocks.len(), BLOCKS);
        assert_eq!((c.gdp_layers(), c.dsa_layers(), c.moe_layers(), c.dense_layers()), (32, 8, 28, 4));
        // the pattern opens `M-M-M*E`: two GDP blocks with a dense feed-forward, a GDP block with none, attention with an MoE
        assert_eq!(c.blocks[0], Block { mixer: MixerKind::Gdp, mixer_sublayer: 0, ffn: Some((FfnKind::Dense, 1)) });
        assert_eq!(c.blocks[1], Block { mixer: MixerKind::Gdp, mixer_sublayer: 2, ffn: Some((FfnKind::Dense, 3)) });
        assert_eq!(c.blocks[2], Block { mixer: MixerKind::Gdp, mixer_sublayer: 4, ffn: None });
        assert_eq!(c.blocks[3], Block { mixer: MixerKind::Dsa, mixer_sublayer: 5, ffn: Some((FfnKind::LatentMoe, 6)) });
        // and closes `M-M-`
        assert_eq!(c.blocks[39], Block { mixer: MixerKind::Gdp, mixer_sublayer: 70, ffn: Some((FfnKind::Dense, 71)) });
        let attention: Vec<usize> = c.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).map(|b| b.mixer_sublayer).collect();
        assert_eq!(attention, [5, 12, 21, 30, 39, 48, 57, 64]);
        // every attention block follows a GDP block that has no feed-forward, and has an MoE of its own
        for (i, b) in c.blocks.iter().enumerate() {
            if b.mixer == MixerKind::Dsa {
                assert_eq!(c.blocks[i - 1].ffn, None);
                assert!(matches!(b.ffn, Some((FfnKind::LatentMoe, _))));
            }
        }
        assert_eq!(c.blocks.iter().filter(|b| b.ffn.is_none()).count(), 8);
        // every sublayer index is used exactly once
        let mut seen = [false; SUBLAYERS];
        for b in &c.blocks {
            for i in std::iter::once(b.mixer_sublayer).chain(b.ffn.map(|f| f.1)) {
                assert!(!std::mem::replace(&mut seen[i], true));
            }
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn the_shapes_are_the_published_ones() {
        let c = real();
        assert_eq!(c.gdp.conv_channels(), 16_896);
        assert_eq!(c.gdp.state_elems(), 196_608);
        assert_eq!((c.dsa.top_k, c.dsa.index_heads, c.dsa.index_dim, c.dsa.fp8_kv, c.dsa.fp8_index), (2048, 4, 128, true, true));
        assert_eq!((c.moe.experts, c.moe.top, c.moe.latent, c.moe.hidden), (512, 10, 768, 4096));
        assert_eq!(c.max_context, 1_048_576);
        assert_eq!((c.norm_eps, c.max_forget, c.relu2_clamp, c.moe.routed_scale), (1e-5, 0.1, 16.0, 3.16));
        let m = c.mtp.unwrap();
        assert_eq!((m.depth, m.dsa.fp8_kv, m.dsa.fp8_index), (3, false, true));
        let v = c.vision.unwrap();
        assert_eq!((v.layers, v.hidden, v.patch, v.merge, v.max_image, v.image_token_id), (30, 2048, 14, 2, 1540, 10));
    }

    #[test]
    fn a_field_a_kernel_depends_on_is_refused_by_name() {
        use serde_json::json;
        for (path, value, needle) in [
            ("dim", json!(4096), "`dim` is 4096"),
            ("gdp/num_householder", json!(2), "`gdp/num_householder` is 2"),
            ("gdp/conv_kernel_size", json!(3), "`gdp/conv_kernel_size` is 3"),
            ("gdp/output_gate", json!("swish"), "`gdp/output_gate` is \"swish\""),
            ("residual/wide_residual/num_residuals", json!(4), "`residual/wide_residual/num_residuals` is 4"),
            ("residual/wide_residual/retention/max_forget", json!(0.2), "max_forget` is 0.2"),
            ("dsa/fp8_kv_cache", json!(false), "`dsa/fp8_kv_cache` is false"),
            ("dsa/fp8_indexer", json!(false), "`dsa/fp8_indexer` is false"),
            ("dsa/topk", json!(1024), "`dsa/topk` is 1024"),
            ("moe/renorm_strategy", json!("SOFTMAX"), "`moe/renorm_strategy` is \"SOFTMAX\""),
            ("moe/router_bias_space", json!("logit"), "`moe/router_bias_space` is \"logit\""),
            ("moe/num_experts_per_tok", json!(8), "`moe/num_experts_per_tok` is 8"),
            ("moe/routed_scale", json!(2.5), "`moe/routed_scale` is 2.5"),
            ("squared_relu_tanh_clamp_scale", json!(8.0), "`squared_relu_tanh_clamp_scale` is 8.0"),
            ("norm_eps", json!(1e-6), "`norm_eps` is"),
            ("unemb_logits_in_fp32", json!(false), "`unemb_logits_in_fp32` is false"),
            ("quantization/block_size_in", json!(16), "`quantization/block_size_in` is 16"),
            ("quantization/qformat_act", json!("int8"), "`quantization/qformat_act` is \"int8\""),
            ("mtp/dsa/fp8_kv_cache", json!(true), "`mtp/dsa/fp8_kv_cache` is true"),
            // an operation the engine does not have
            ("kv_sharing", json!({"every": 2}), "`kv_sharing` is"),
            ("yarn", json!({"factor": 4}), "`yarn` is"),
            ("residual/residual_discount", json!(0.9), "`residual/residual_discount` is 0.9"),
            ("gdp/decay/lower_bound", json!(-5.0), "`gdp/decay/lower_bound` is -5.0"),
            ("nope", json!("rope"), "`nope` is \"rope\""),
        ] {
            let e = NemoChonkConfig::from_json(&with(path, Some(value))).expect_err(path);
            assert!(e.contains(needle), "{path}: {e}");
        }
        // a missing field is a refusal too, never a default
        for path in ["gdp/n_qk_heads", "moe/num_experts", "dsa/sharing", "hybrid_layer_pattern", "quantization/qformat_weight"] {
            let e = NemoChonkConfig::from_json(&with(path, None)).expect_err(path);
            assert!(e.contains(&format!("`{path}` is absent")), "{path}: {e}");
        }
    }

    #[test]
    fn a_pattern_or_a_sharing_list_that_is_not_the_schedule_is_refused() {
        use serde_json::json;
        let p = root()["hybrid_layer_pattern"].as_str().unwrap().to_string();
        // one attention layer turned into a GDP layer: 72 characters, the wrong counts
        let swapped = p.replacen('*', "M", 1);
        let e = NemoChonkConfig::from_json(&with("hybrid_layer_pattern", Some(json!(swapped)))).unwrap_err();
        assert!(e.contains("33 M, 7 *"), "{e}");
        assert!(blocks_of("EM").unwrap_err().contains("follows no mixer"));
        assert!(blocks_of("ME-").unwrap_err().contains("follows no mixer"));
        assert!(blocks_of("MX").unwrap_err().contains("unknown sublayer `X`"));
        // the first attention layer told to reuse a selection
        let s = root()["dsa"]["sharing"].as_str().unwrap().replacen("full", "shared", 1);
        let e = NemoChonkConfig::from_json(&with("dsa/sharing", Some(json!(s)))).unwrap_err();
        assert!(e.contains("entry 5 is `shared`: expected `full`"), "{e}");
        // a GDP sublayer told to score a selection
        let s = root()["dsa"]["sharing"].as_str().unwrap().replacen("off", "full", 1);
        let e = NemoChonkConfig::from_json(&with("dsa/sharing", Some(json!(s)))).unwrap_err();
        assert!(e.contains("entry 0 is `full`: expected `off`"), "{e}");
    }

    #[test]
    fn the_drafter_and_the_tower_are_optional_and_checked_when_present() {
        use serde_json::json;
        let c = NemoChonkConfig::from_json(&with("mtp", None)).unwrap();
        assert_eq!(c.mtp, None);
        let c = NemoChonkConfig::from_json(&with("vision_encoder", Some(Value::Null))).unwrap();
        assert_eq!(c.vision, None);
        assert!(NemoChonkConfig::from_json(&with("mtp/depth", Some(json!(0)))).unwrap_err().contains("`mtp/depth` is 0"));
        assert!(NemoChonkConfig::from_json(&with("mtp/dspark", Some(json!({"k": 1})))).unwrap_err().contains("`mtp/dspark`"));
        assert!(NemoChonkConfig::from_json(&with("vision_encoder/patch_size", Some(json!(0))))
            .unwrap_err()
            .contains("vision_encoder"));
    }

    #[test]
    fn a_trunk_is_cut_only_between_blocks() {
        // `M-M-M*E`: seven sublayers, four blocks, one attention layer with its MoE; no drafter
        let c = real().truncated(7).unwrap();
        assert_eq!(c.blocks.len(), 4);
        assert_eq!((c.gdp_layers(), c.dsa_layers(), c.moe_layers(), c.dense_layers()), (3, 1, 1, 2));
        assert_eq!((c.sublayers(), c.truncated_from, c.mtp), (7, Some(72), None));
        assert_eq!(c.blocks[3], Block { mixer: MixerKind::Dsa, mixer_sublayer: 5, ffn: Some((FfnKind::LatentMoe, 6)) });
        // a block that has no feed-forward ends at its mixer: `M-M-M` is a cut
        assert_eq!(real().truncated(5).unwrap().blocks.len(), 3);
        assert_eq!(real().truncated(2).unwrap().blocks.len(), 1);
        // the whole trunk is not a truncation
        let whole = real().truncated(72).unwrap();
        assert_eq!((whole.truncated_from, whole.mtp.is_some()), (None, true));
        // inside a block (a mixer without its feed-forward), nothing, and too many
        for n in [1usize, 3, 6, 0, 73] {
            let e = real().truncated(n).unwrap_err();
            assert!(e.contains(&format!("`rexl3_truncated/sublayers` is {n}")), "{e}");
        }
    }

    #[test]
    fn the_truncation_marker_states_every_part() {
        use serde_json::json;
        let t = |v: Value| Truncation::from_json(&v);
        let ok = t(json!({"sublayers": 7, "mtp": false, "vision": false, "note": "bring-up"})).unwrap();
        assert_eq!(ok, Truncation { sublayers: 7, mtp: false, vision: false });
        let c = real().cut(&ok).unwrap();
        assert_eq!((c.sublayers(), c.truncated_from, c.mtp, c.vision), (7, Some(72), None, None));
        // the whole trunk without the tower keeps the drafter; without the drafter it drops it
        let c = real().cut(&Truncation { sublayers: 72, mtp: true, vision: false }).unwrap();
        assert_eq!((c.truncated_from, c.mtp.is_some(), c.vision), (None, true, None));
        assert!(real().cut(&Truncation { sublayers: 72, mtp: false, vision: true }).unwrap().mtp.is_none());
        for (v, want) in [
            (json!(7), "expected an object"),
            (json!({"sublayers": 7, "mtp": false}), "no `vision`"),
            (json!({"sublayers": 7, "mtp": false, "vision": false, "keep": 1}), "unknown key `keep`"),
            (json!({"sublayers": "7", "mtp": false, "vision": false}), "`rexl3_truncated/sublayers` is \"7\""),
            (json!({"sublayers": 7, "mtp": 0, "vision": false}), "`rexl3_truncated/mtp` is 0"),
        ] {
            let e = t(v).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        // the drafter reads the last sublayer: it cannot stay beside a cut trunk
        let e = real().cut(&Truncation { sublayers: 7, mtp: true, vision: false }).unwrap_err();
        assert!(e.contains("keeps the MTP block with 7 of the 72"), "{e}");
        // a part params.json does not have
        let mut r = root();
        r.as_object_mut().unwrap().remove("mtp");
        let e = NemoChonkConfig::from_json(&r).unwrap().cut(&Truncation { sublayers: 72, mtp: true, vision: false });
        assert!(e.unwrap_err().contains("no `mtp` block"));
    }

    #[test]
    fn flash_s_params_give_fifty_two_blocks_by_hand() {
        let c = flash();
        assert_eq!(c.geom, Geom::FLASH);
        assert_eq!(real().geom, Geom::NANO);
        assert_eq!((c.sublayers(), c.blocks.len()), (92, 52));
        assert_eq!((c.gdp_layers(), c.dsa_layers(), c.moe_layers(), c.dense_layers()), (40, 12, 36, 4));
        let attention: Vec<usize> = c.blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).map(|b| b.mixer_sublayer).collect();
        assert_eq!(attention, [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84]);
        assert_eq!(c.blocks[51], Block { mixer: MixerKind::Gdp, mixer_sublayer: 90, ffn: Some((FfnKind::Dense, 91)) });
        assert_eq!((c.gdp.heads, c.gdp.conv_channels(), c.gdp.state_elems()), (40, 28_160, 327_680));
        assert_eq!((c.dsa.heads, c.dsa.head_dim, c.dsa.index_heads, c.dsa.index_dim, c.dsa.top_k), (32, 256, 8, 128, 2048));
        assert_eq!((c.moe.experts, c.moe.top, c.moe.latent, c.moe.hidden, c.dense_hidden), (512, 10, 1536, 7168, 22528));
        assert_eq!(c.max_context, 1_048_576);
        let v = c.vision.unwrap();
        assert_eq!((v.layers, v.hidden, v.patch, v.merge, v.max_image, v.image_token_id), (30, 2048, 14, 2, 1540, 10));
    }

    #[test]
    fn the_two_models_differ_in_four_facts_beside_their_sizes() {
        let facts = |c: &NemoChonkConfig| (c.fp8_linears, c.bias_space, c.decay_floor, c.mtp.unwrap().shortcut);
        assert_eq!(facts(&real()), (true, BiasSpace::Score, None, true));
        assert_eq!(facts(&flash()), (false, BiasSpace::Logit, Some(-20.0), false));
        for c in [real(), flash()] {
            let m = c.mtp.unwrap();
            assert_eq!(m.kv, DrafterKv::Fp8, "the default");
            assert_eq!(m.dsa_as_kept(), DsaShape { fp8_kv: true, ..m.dsa }, "the drafter's KV rows are the one difference");
            assert_eq!(MtpShape { kv: DrafterKv::Bf16, ..m }.dsa_as_kept(), m.dsa, "BF16 rows are what the checkpoint states");
        }
        assert_eq!(flash().mtp.unwrap().depth, 3);
        assert!(flash().dsa.fp8_kv && flash().dsa.fp8_index && !flash().mtp.unwrap().dsa.fp8_kv);
    }

    #[test]
    fn the_drafter_s_cache_format_is_a_named_choice() {
        assert_eq!(DrafterKv::parse(None), Ok(DrafterKv::Fp8));
        for f in [DrafterKv::Fp8, DrafterKv::Bf16] {
            assert_eq!(DrafterKv::parse(Some(f.name())), Ok(f));
        }
        for v in ["", "FP8", "1", "fp16"] {
            assert!(DrafterKv::parse(Some(v)).unwrap_err().contains(DRAFTER_KV_SWITCH), "{v:?}");
        }
    }

    #[test]
    fn flash_is_as_closed_as_nano() {
        use serde_json::json;
        let nano = root();
        for (path, value, needle) in [
            // each of Nano's values in a file that says it is Flash
            ("n_heads", json!(16), "`n_heads` is 16"),
            ("n_layers", json!(72), "`n_layers` is 72"),
            ("hidden_dim", json!(12288), "`hidden_dim` is 12288"),
            ("gdp/n_qk_heads", json!(24), "`gdp/n_qk_heads` is 24"),
            ("dsa/n_heads", json!(4), "`dsa/n_heads` is 4"),
            ("mtp/dsa/n_heads", json!(4), "`mtp/dsa/n_heads` is 4"),
            ("moe/expert_latent_dim", json!(768), "`moe/expert_latent_dim` is 768"),
            ("moe/expert_hidden_dim", json!(4096), "`moe/expert_hidden_dim` is 4096"),
            ("moe/router_bias_space", json!("score"), "`moe/router_bias_space` is \"score\""),
            ("gdp/decay/lower_bound", Value::Null, "`gdp/decay/lower_bound` is null"),
            ("gdp/decay/lower_bound", json!(-5.0), "`gdp/decay/lower_bound` is -5.0"),
            ("mtp/shortcut_moe", json!(true), "`mtp/shortcut_moe` is true"),
            ("quantization", nano["quantization"].clone(), "`quantization` is {"),
            ("dim", nano["dim"].clone(), "`n_layers` is 92"),
            // and fields both models share
            ("dsa/topk", json!(1024), "`dsa/topk` is 1024"),
            ("moe/shortcut_moe_pos1", json!(false), "`moe/shortcut_moe_pos1` is false"),
            ("yarn", json!({"factor": 4}), "`yarn` is"),
            ("dim", json!(4096), "`dim` is 4096"),
        ] {
            let e = NemoChonkConfig::from_json(&edit(root_flash(), path, Some(value))).expect_err(path);
            assert!(e.contains(needle), "{path}: {e}");
        }
        let e =
            NemoChonkConfig::from_json(&edit(root_flash(), "hybrid_layer_pattern", Some(nano["hybrid_layer_pattern"].clone())));
        assert!(e.unwrap_err().contains("72 sublayers with 32 M, 8 *, 28 E and 4 - (expected 92 with 40, 12, 36 and 4)"));
    }

    #[test]
    fn flash_s_nine_sublayer_cut_holds_every_kind_of_block() {
        // `M-M-M*EME`
        let c = flash().cut(&Truncation { sublayers: 9, mtp: false, vision: false }).unwrap();
        assert_eq!((c.sublayers(), c.truncated_from, c.mtp, c.vision), (9, Some(92), None, None));
        assert_eq!((c.gdp_layers(), c.dsa_layers(), c.moe_layers(), c.dense_layers()), (4, 1, 2, 2));
        assert_eq!(c.blocks[4], Block { mixer: MixerKind::Gdp, mixer_sublayer: 7, ffn: Some((FfnKind::LatentMoe, 8)) });
        assert!(flash().truncated(8).is_err());
    }

    #[test]
    fn only_this_family_s_params_are_claimed() {
        use serde_json::json;
        assert!(claims(&root()));
        assert!(!claims(&json!({})));
        assert!(!claims(&json!({ "dim": 3072, "n_layers": 72, "moe": {} })));
        assert!(!claims(&with("gdp", None)));
        // another family's config.json is not a params.json of this one
        let qwen: Value = serde_json::from_str(include_str!("../../../../../testdata/qwen38/config.json")).unwrap();
        assert!(!claims(&qwen));
    }
}
