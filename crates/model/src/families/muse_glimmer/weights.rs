//! Target-model weights of Muse-Glimmer-1.5-30B on the GPU.
//!
//! EXL3 groups become [`Exl3Weights`] (every one of the pack's 11 widths `{1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}` with the `mul1`
//! codebook is accepted as stored). Plain tensors become device buffers in the dtype the norm kernels read:
//!
//! * **The four per-layer sandwich norms** (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
//!   `post_feedforward_layernorm`) are BF16 `[6656]` in the pack; the loader widens them to **FP32 and folds `+ 1.0`**
//!   (`(1 + w) * rms(x)`), because the kernels multiply by the f32 gamma. The pre-norms run at `rms_norm_eps = 1e-5`, the two
//!   post-norms at `post_norm_eps = 1e-8`.
//! * **The final norm** `model.language_model.norm.weight` is kept **RAW** (`+ 0.0`, no `+1`: about half its channels are
//!   negative) as FP32 `[6656]` at `rms_norm_eps = 1e-5`.
//! * **The embedding** is BF16 `[202048, 6656]` as stored.
//! * **The weightless RMSNorms** (`embed_norm` after the embedding lookup, and the per-head QK-norm before RoPE) are run with
//!   static FP32 `ones`: [`MuseGlimmerWeights::ones_hidden`] (`[6656]`) and [`MuseGlimmerWeights::ones_head`] (`[128]`),
//!   allocated here once at load.
//! * **The LM head** is the EXL3 group `lm_head` at `cfg.lm_head_width()` (202,112 columns: 202,048 real rows + 64 dead rows).

use super::config::{MuseGlimmerConfig, HEAD_DIM, POST_NORM_EPS, RMS_NORM_EPS};
use crate::error::ModelError;
use crate::loadctx::{push_linear, LoadCtx};
use crate::pack::Pack;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::DevBuf;

/// The trunk prefix of every pack name.
pub const PREFIX: &str = "model.language_model.";
/// The token embedding tensor name.
pub const EMBED: &str = "model.language_model.embed_tokens.weight";
/// The final norm tensor name (raw gamma, no `+ 1`).
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
/// The LM-head EXL3 group prefix.
pub const LM_HEAD: &str = "lm_head";

/// The five norms of the model and how the loader folds each one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// `layers.{L}.input_layernorm.weight`: `(1 + w)`, `rms_norm_eps`.
    Input,
    /// `layers.{L}.post_attention_layernorm.weight`: `(1 + w)`, `post_norm_eps`.
    PostAttention,
    /// `layers.{L}.pre_feedforward_layernorm.weight`: `(1 + w)`, `rms_norm_eps`.
    PreFeedforward,
    /// `layers.{L}.post_feedforward_layernorm.weight`: `(1 + w)`, `post_norm_eps`.
    PostFeedforward,
    /// `model.language_model.norm.weight`: raw `w` (no `+ 1`), `rms_norm_eps`.
    Final,
}

impl NormKind {
    pub fn suffix(self) -> &'static str {
        match self {
            NormKind::Input => "input_layernorm.weight",
            NormKind::PostAttention => "post_attention_layernorm.weight",
            NormKind::PreFeedforward => "pre_feedforward_layernorm.weight",
            NormKind::PostFeedforward => "post_feedforward_layernorm.weight",
            NormKind::Final => "norm.weight",
        }
    }

    pub fn from_suffix(s: &str) -> Option<Self> {
        match s {
            "input_layernorm.weight" => Some(NormKind::Input),
            "post_attention_layernorm.weight" => Some(NormKind::PostAttention),
            "pre_feedforward_layernorm.weight" => Some(NormKind::PreFeedforward),
            "post_feedforward_layernorm.weight" => Some(NormKind::PostFeedforward),
            "norm.weight" => Some(NormKind::Final),
            _ => None,
        }
    }

    /// Whether the loader adds `1.0` in FP32 to the stored gamma (all four sandwich norms; not the final norm).
    pub fn add_one(self) -> bool {
        !matches!(self, NormKind::Final)
    }

    /// The epsilon the norm kernel takes.
    pub fn eps(self) -> f64 {
        match self {
            NormKind::PostAttention | NormKind::PostFeedforward => POST_NORM_EPS,
            NormKind::Input | NormKind::PreFeedforward | NormKind::Final => RMS_NORM_EPS,
        }
    }
}

/// The attention projections of one layer (all EXL3 groups).
pub struct Attn {
    /// `[hidden -> 4096]`.
    pub q_proj: Exl3Weights,
    /// `[hidden -> 256]`.
    pub k_proj: Exl3Weights,
    /// `[hidden -> 256]`.
    pub v_proj: Exl3Weights,
    /// `[hidden -> 4096]`: the attention output gate, applied before `o_proj`.
    pub gate_proj: Exl3Weights,
    /// `[4096 -> hidden]`.
    pub o_proj: Exl3Weights,
}

/// The SwiGLU MLP of one layer (all EXL3 groups).
pub struct Mlp {
    /// `[hidden -> intermediate]`.
    pub gate_proj: Exl3Weights,
    /// `[hidden -> intermediate]`.
    pub up_proj: Exl3Weights,
    /// `[intermediate -> hidden]`.
    pub down_proj: Exl3Weights,
}

/// One decoder layer: four f32 sandwich norms (with `+ 1` folded), its attention projections and its MLP.
pub struct Layer {
    /// f32 `[hidden]`, `(1 + w)` folded, eps 1e-5.
    pub input_layernorm: DevBuf,
    /// f32 `[hidden]`, `(1 + w)` folded, eps 1e-8.
    pub post_attention_layernorm: DevBuf,
    /// f32 `[hidden]`, `(1 + w)` folded, eps 1e-5.
    pub pre_feedforward_layernorm: DevBuf,
    /// f32 `[hidden]`, `(1 + w)` folded, eps 1e-8.
    pub post_feedforward_layernorm: DevBuf,
    pub attn: Attn,
    pub mlp: Mlp,
}

pub struct MuseGlimmerWeights {
    /// bf16 `[vocab, hidden]` (202,048 x 6,656).
    pub embed: DevBuf,
    pub layers: Vec<Layer>,
    /// f32 `[hidden]`, the pack's raw gamma (no `+ 1`).
    pub final_norm: DevBuf,
    /// EXL3 `[hidden -> lm_head_width]` (6,656 -> 202,112).
    pub lm_head: Exl3Weights,
    /// f32 `[hidden]` of 1.0: the weightless `embed_norm` gamma.
    pub ones_hidden: DevBuf,
    /// f32 `[HEAD_DIM]` of 1.0: the weightless per-head QK-norm gamma.
    pub ones_head: DevBuf,
    /// Bytes of device memory the weights occupy.
    pub bytes: usize,
}

/// The little-endian bytes of `n` FP32 ones (the weightless norm gammas).
pub fn ones_f32_bytes(n: usize) -> Vec<u8> {
    vec![1.0f32; n].iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn exl3<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    prefix: &str,
    bytes: &mut usize,
    k: usize,
    n: usize,
) -> Result<Exl3Weights, ModelError> {
    let g = pack.group_meta(prefix)?;
    if (g.k, g.n) != (k, n) {
        return Err(ModelError::Config(format!("{prefix}: expected K={k} N={n}, found K={} N={}", g.k, g.n)));
    }
    if g.codebook != gb_exl3::Codebook::Mul1 {
        return Err(ModelError::Config(format!(
            "{prefix}: codebook {:?}, this family is built for the mul1 codebook",
            g.codebook
        )));
    }
    let w = ctx.group(pack, prefix)?;
    *bytes += w.weight_bytes();
    Ok(w)
}

impl MuseGlimmerWeights {
    /// Read every text tensor of the target from `pack` and upload it, in a pipeline of its own. `progress` is called after
    /// each layer is declared (in serial mode, uploaded).
    pub fn load(pack: &Pack, cfg: &MuseGlimmerConfig, progress: impl FnMut(usize, usize)) -> Result<Self, ModelError> {
        let mut ctx = LoadCtx::from_env();
        let w = Self::declare(&mut ctx, pack, cfg, progress)?;
        ctx.finish()?;
        Ok(w)
    }

    /// Declare every text tensor of the target against `ctx`. The buffers hold nothing until `ctx.finish()` has run.
    pub fn declare<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        cfg: &MuseGlimmerConfig,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self, ModelError> {
        let mut bytes = 0usize;
        let d = cfg.hidden;
        let embed = ctx.raw16(pack, EMBED, "BF16", &[cfg.vocab, d])?;
        bytes += embed.bytes();

        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let l = format!("{PREFIX}layers.{i}.");
            let norm = |ctx: &mut LoadCtx<'p>, k: NormKind, bytes: &mut usize| -> Result<DevBuf, ModelError> {
                let b = ctx.f32_from_bf16(pack, &format!("{l}{}", k.suffix()), &[d], k.add_one())?;
                *bytes += b.bytes();
                Ok(b)
            };
            let input_layernorm = norm(ctx, NormKind::Input, &mut bytes)?;
            let post_attention_layernorm = norm(ctx, NormKind::PostAttention, &mut bytes)?;
            let pre_feedforward_layernorm = norm(ctx, NormKind::PreFeedforward, &mut bytes)?;
            let post_feedforward_layernorm = norm(ctx, NormKind::PostFeedforward, &mut bytes)?;
            let a = format!("{l}self_attn.");
            let attn = Attn {
                q_proj: exl3(ctx, pack, &format!("{a}q_proj"), &mut bytes, d, cfg.q_dim())?,
                k_proj: exl3(ctx, pack, &format!("{a}k_proj"), &mut bytes, d, cfg.kv_dim())?,
                v_proj: exl3(ctx, pack, &format!("{a}v_proj"), &mut bytes, d, cfg.kv_dim())?,
                gate_proj: exl3(ctx, pack, &format!("{a}gate_proj"), &mut bytes, d, cfg.q_dim())?,
                o_proj: exl3(ctx, pack, &format!("{a}o_proj"), &mut bytes, cfg.q_dim(), d)?,
            };
            let m = format!("{l}mlp.");
            let mlp = Mlp {
                gate_proj: exl3(ctx, pack, &format!("{m}gate_proj"), &mut bytes, d, cfg.intermediate)?,
                up_proj: exl3(ctx, pack, &format!("{m}up_proj"), &mut bytes, d, cfg.intermediate)?,
                down_proj: exl3(ctx, pack, &format!("{m}down_proj"), &mut bytes, cfg.intermediate, d)?,
            };
            layers.push(Layer {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                attn,
                mlp,
            });
            progress(i + 1, cfg.layers);
        }

        let final_norm = ctx.f32_from_bf16(pack, FINAL_NORM, &[d], NormKind::Final.add_one())?;
        bytes += final_norm.bytes();
        let lm_head = exl3(ctx, pack, LM_HEAD, &mut bytes, d, cfg.lm_head_width())?;

        // static FP32 ones for the weightless RMSNorms (embed_norm [hidden], per-head QK-norm [HEAD_DIM])
        let hidden = cfg.hidden;
        let ones_hidden = ctx.computed(hidden * 4, move || Ok(ones_f32_bytes(hidden)))?;
        let ones_head = ctx.computed(HEAD_DIM * 4, || Ok(ones_f32_bytes(HEAD_DIM)))?;
        bytes += ones_hidden.bytes() + ones_head.bytes();

        Ok(Self { embed, layers, final_norm, lm_head, ones_hidden, ones_head, bytes })
    }

    /// Every device buffer of the target, named and in a fixed order, so two loads of one pack can be compared byte for byte.
    pub fn buffers(&self) -> Vec<(String, &DevBuf)> {
        let mut v: Vec<(String, &DevBuf)> = vec![("embed".into(), &self.embed)];
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            v.push((format!("{p}.input_layernorm"), &l.input_layernorm));
            v.push((format!("{p}.post_attention_layernorm"), &l.post_attention_layernorm));
            v.push((format!("{p}.pre_feedforward_layernorm"), &l.pre_feedforward_layernorm));
            v.push((format!("{p}.post_feedforward_layernorm"), &l.post_feedforward_layernorm));
            push_linear(&mut v, format!("{p}.self_attn.q_proj"), &l.attn.q_proj);
            push_linear(&mut v, format!("{p}.self_attn.k_proj"), &l.attn.k_proj);
            push_linear(&mut v, format!("{p}.self_attn.v_proj"), &l.attn.v_proj);
            push_linear(&mut v, format!("{p}.self_attn.gate_proj"), &l.attn.gate_proj);
            push_linear(&mut v, format!("{p}.self_attn.o_proj"), &l.attn.o_proj);
            push_linear(&mut v, format!("{p}.mlp.gate_proj"), &l.mlp.gate_proj);
            push_linear(&mut v, format!("{p}.mlp.up_proj"), &l.mlp.up_proj);
            push_linear(&mut v, format!("{p}.mlp.down_proj"), &l.mlp.down_proj);
        }
        v.push(("final_norm".into(), &self.final_norm));
        push_linear(&mut v, "lm_head".into(), &self.lm_head);
        v.push(("ones_hidden".into(), &self.ones_hidden));
        v.push(("ones_head".into(), &self.ones_head));
        v
    }

    /// Every EXL3 linear the trunk runs (all 52 layers x 8; not the head, which only sees one row), in layer order.
    pub fn prefill_linears(&self) -> Vec<&Exl3Weights> {
        let mut v = Vec::with_capacity(self.layers.len() * 8);
        for l in &self.layers {
            v.extend([
                &l.attn.q_proj,
                &l.attn.k_proj,
                &l.attn.v_proj,
                &l.attn.gate_proj,
                &l.attn.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ]);
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sandwich_norms_fold_one_but_the_final_norm_stays_raw() {
        for (suffix, kind, add_one, eps) in [
            ("input_layernorm.weight", NormKind::Input, true, 1e-5),
            ("post_attention_layernorm.weight", NormKind::PostAttention, true, 1e-8),
            ("pre_feedforward_layernorm.weight", NormKind::PreFeedforward, true, 1e-5),
            ("post_feedforward_layernorm.weight", NormKind::PostFeedforward, true, 1e-8),
            ("norm.weight", NormKind::Final, false, 1e-5),
        ] {
            assert_eq!(NormKind::from_suffix(suffix), Some(kind));
            assert_eq!(kind.suffix(), suffix);
            assert_eq!(kind.add_one(), add_one, "{suffix}");
            assert_eq!(kind.eps(), eps, "{suffix}");
        }
        assert_eq!(NormKind::from_suffix("other.weight"), None);
        assert_eq!(NormKind::Final.suffix(), "norm.weight");
    }

    #[test]
    fn the_pack_prefixes_are_the_canonical_tensor_names() {
        assert_eq!(PREFIX, "model.language_model.");
        assert_eq!(EMBED, "model.language_model.embed_tokens.weight");
        assert_eq!(FINAL_NORM, "model.language_model.norm.weight");
        assert_eq!(LM_HEAD, "lm_head");
        assert_eq!(HEAD_DIM, 128);
    }

    #[test]
    fn the_weightless_ones_are_fp32_one_bytes() {
        let bytes = ones_f32_bytes(4);
        assert_eq!(bytes.len(), 16);
        let vals: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(vals, vec![1.0, 1.0, 1.0, 1.0]);
        assert_eq!(ones_f32_bytes(6656).len(), 6656 * 4);
        assert_eq!(ones_f32_bytes(128).len(), 128 * 4);
    }
}
