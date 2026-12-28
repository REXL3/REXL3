//! The NemoChonk weights on the device: what the forward reads, loaded from a pack whose every tensor the layout has bound
//! ([`super::inventory`]). The forward takes [`NemoChonkWeights`] by reference and never opens the pack (ARCHITECTURE.md
//! section 12, loader-to-forward interface).
//!
//! * The quantized linears are EXL3 groups ([`LoadCtx::group`]), no bias.
//! * Norm weights, the Gated DeltaProduct decay constants and the indexer's LayerNorm parameters are widened from the stored
//!   BF16 to f32 on the device; `router_biases` and the indexer's `wq_b` block scales are F32 in the pack and kept so.
//! * The residual connection scalars (three per stream set) stay on the host as f32: the forward turns them into the
//!   wide-residual kernel's factors once.
//! * The embedding, the Gated DeltaProduct `w_decay` and `w_beta`, the router `gate`, and the indexer's `wq_b`, `wk` and
//!   `weights_proj` are the stored BF16 bytes. The three convolution filters are stacked `q | k | v` along the channels into one
//!   `[heads * 704, 4]` BF16 buffer, taps as stored.
//! * A layer's 512 experts of one projection share one width and one codebook (the grouped expert kernels take them as one
//!   set); a pack that breaks this is refused by name.
//! * A rank of a group ([`Share`]) reads its output columns of a linear that is cut, its heads' rows and its experts, and nothing
//!   of the other ranks' parts; the rest is whole on every rank.

use super::config::{DsaShape, FfnKind, MixerKind, NemoChonkConfig, STREAMS, VOCAB};
use super::inventory;
use super::split::{Columns, Linear, Share};
use crate::error::ModelError;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::DevBuf;
use std::ops::Range;

/// A connection's reader: the three stream logits (host) and the sublayer's input norm (f32 on the device).
pub struct ReadWeights {
    pub logit: [f32; STREAMS],
    pub norm: DevBuf,
}

/// A connection's writer: the write and retention logits of the three streams (host).
pub struct WriteWeights {
    pub write_logit: [f32; STREAMS],
    pub retention_logit: [f32; STREAMS],
}

pub struct GdpWeights {
    pub read: ReadWeights,
    pub write: WriteWeights,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo_gate: Linear,
    pub wo: Linear,
    /// BF16 `[heads, dim]`
    pub w_decay: DevBuf,
    /// BF16 `[heads * 3, dim]`
    pub w_beta: DevBuf,
    /// BF16 `[heads * 704, 4]`: `q_conv1d | k_conv1d | v_conv1d` along the channels.
    pub conv_w: DevBuf,
    /// f32 `[heads]`
    pub a_log: DevBuf,
    /// f32 `[heads]`
    pub dt_bias: DevBuf,
    /// f32 `[heads * 64]`
    pub o_norm: DevBuf,
}

/// The lightning indexer of one sparse-attention layer, as stored except the LayerNorm parameters (f32).
pub struct IndexerWeights {
    /// BF16 `[index heads * 128, dim]` and, in a checkpoint that quantizes its linears, its F32 block scales (one per 32
    /// inputs), as the source stores them.
    pub wq_b: DevBuf,
    pub wq_b_scale: Option<DevBuf>,
    /// BF16 `[128, dim]`
    pub wk: DevBuf,
    /// BF16 `[index heads, dim]`
    pub weights_proj: DevBuf,
    /// f32 `[128]`
    pub k_norm_w: DevBuf,
    pub k_norm_b: DevBuf,
    /// f32 `[dim]`
    pub q_norm_w: DevBuf,
    pub q_norm_b: DevBuf,
}

pub struct DsaWeights {
    pub read: ReadWeights,
    pub write: WriteWeights,
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub indexer: IndexerWeights,
}

pub enum MixerWeights {
    Gdp(Box<GdpWeights>),
    Dsa(Box<DsaWeights>),
}

pub struct DenseWeights {
    pub read: ReadWeights,
    pub write: WriteWeights,
    pub w1: Linear,
    pub w2: Linear,
}

pub struct MoeWeights {
    /// `ffn_connection.reader` and `ffn_norm` (the shared expert's input).
    pub read: ReadWeights,
    pub write: WriteWeights,
    /// BF16 `[512, dim]`
    pub gate: DevBuf,
    /// f32 `[512]`
    pub router_bias: DevBuf,
    pub down: Linear,
    pub up: Linear,
    /// This rank's experts by id; one width and codebook per projection.
    pub expert_w1: Vec<Exl3Weights>,
    pub expert_w2: Vec<Exl3Weights>,
    /// f32 `[latent]`
    pub expert_norm: DevBuf,
    pub shared_w1: Linear,
    pub shared_w2: Linear,
    /// `shortcut_moe_reader.read_logit` and `shortcut_moe_pre_norm` (the routed path's input). The trunk always has it; the MTP
    /// block of a model without that shortcut does not, and its routed experts read what the shared expert reads.
    pub shortcut_read: Option<ReadWeights>,
}

pub enum FfnWeights {
    Dense(Box<DenseWeights>),
    Moe(Box<MoeWeights>),
}

pub struct BlockWeights {
    pub mixer: MixerWeights,
    pub ffn: Option<FfnWeights>,
}

pub struct NemoChonkWeights {
    /// BF16 `[262,144, dim]`
    pub embed: DevBuf,
    /// `cfg.blocks` in order: a truncated pack is a shorter list.
    pub blocks: Vec<BlockWeights>,
    /// `wide_residual_readout.read_logit` and `norm.weight`.
    pub final_read: ReadWeights,
    /// `output`: an EXL3 group, not tied to the embedding.
    pub head: Linear,
}

/// Three host f32 values from a stored BF16 `[3]`.
fn host3(pack: &Pack, name: &str) -> Result<[f32; STREAMS], ModelError> {
    let v = pack.f32_from_bf16(name, &[STREAMS], false)?;
    Ok([v[0], v[1], v[2]])
}

fn read<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, logit: &str, norm: &str, dim: usize) -> Result<ReadWeights, ModelError> {
    Ok(ReadWeights { logit: host3(pack, logit)?, norm: ctx.f32_from_bf16(pack, norm, &[dim], false)? })
}

fn write(pack: &Pack, at: &str) -> Result<WriteWeights, ModelError> {
    Ok(WriteWeights {
        write_logit: host3(pack, &format!("{at}.writer.write_logit"))?,
        retention_logit: host3(pack, &format!("{at}.writer.discount.retention_logit"))?,
    })
}

/// Refuses a set of expert linears that is not one width and one codebook.
fn uniform(set: &[Exl3Weights], what: &str) -> Result<(), ModelError> {
    let first = set.first().ok_or_else(|| ModelError::Config(format!("{what}: no experts")))?;
    match set.iter().position(|w| (w.k2, w.codebook, w.k, w.n) != (first.k2, first.codebook, first.k, first.n)) {
        None => Ok(()),
        Some(e) => Err(ModelError::Config(format!(
            "{what}: expert {e} is {} half-bits {:?} and expert 0 is {} {:?}: the grouped expert kernels take one width and \
             codebook per projection",
            set[e].k2, set[e].codebook, first.k2, first.codebook
        ))),
    }
}

/// Output columns `cols` of the linear `name`: the whole group on one node, a cut run with the whole matrix's plan on a rank.
fn cut<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, share: &Share, name: String, cols: Range<usize>) -> Result<Linear, ModelError> {
    Ok(match share.is_whole() {
        true => ctx.group(pack, &name)?.into(),
        false => ctx.group_cols(pack, &name, cols)?.into(),
    })
}

/// Rows `rows` of the BF16 tensor `name` of `shape`, as stored.
fn rows16<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    share: &Share,
    name: String,
    shape: [usize; 2],
    rows: Range<usize>,
) -> Result<DevBuf, ModelError> {
    if share.is_whole() {
        return ctx.raw16(pack, &name, "BF16", &shape);
    }
    pack.entry(&name, "BF16", &shape)?;
    let part = rows.start * shape[1]..rows.end * shape[1];
    ctx.computed(part.len() * 2, move || {
        Ok(pack.bf16(&name, &shape)?[part.clone()].iter().flat_map(|x| x.to_le_bytes()).collect())
    })
}

/// Values `part` of the BF16 vector `name` of `n` values, widened to f32.
fn part32<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    share: &Share,
    name: String,
    n: usize,
    part: Range<usize>,
) -> Result<DevBuf, ModelError> {
    if share.is_whole() {
        return ctx.f32_from_bf16(pack, &name, &[n], false);
    }
    pack.entry(&name, "BF16", &[n])?;
    ctx.computed(part.len() * 4, move || {
        Ok(pack.f32_from_bf16(&name, &[n], false)?[part.clone()].iter().flat_map(|x| x.to_le_bytes()).collect())
    })
}

impl NemoChonkWeights {
    /// Check every tensor of `pack` against the layout of `cfg` (headers only), then declare every load into `ctx`; the bytes
    /// arrive when the caller runs [`LoadCtx::finish`].
    pub fn load<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        Self::load_share(ctx, pack, cfg, &Share::whole(cfg))
    }

    /// [`NemoChonkWeights::load`] of what `share` names: a rank reads its own parts only.
    pub fn load_share<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        cfg: &NemoChonkConfig,
        share: &Share,
    ) -> Result<Self, ModelError> {
        inventory::check_dir(&pack.ck.root, cfg).map_err(ModelError::Config)?;
        let g = &cfg.gdp;
        let dim = cfg.geom.dim;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for b in &cfg.blocks {
            let l = format!("layers.{}", b.mixer_sublayer);
            let a = format!("{l}.attention");
            let rd = read(
                ctx,
                pack,
                &format!("{l}.attention_connection.reader.read_logit"),
                &format!("{l}.attention_norm.weight"),
                dim,
            )?;
            let wr = write(pack, &format!("{l}.attention_connection"))?;
            let mixer = match b.mixer {
                MixerKind::Gdp => {
                    let (taps, own) = (g.conv_taps, share.gdp_heads());
                    let by = |w: usize| own.start * w..own.end * w;
                    let (q, k, v) = (g.key_dim, g.updates * g.key_dim, g.updates * g.value_dim);
                    let conv = [
                        (format!("{a}.q_conv1d.weight"), g.heads * q, by(q)),
                        (format!("{a}.k_conv1d.weight"), g.heads * k, by(k)),
                        (format!("{a}.v_conv1d.weight"), g.heads * v, by(v)),
                    ];
                    for (n, ch, _) in &conv {
                        pack.entry(n, "BF16", &[*ch, taps])?;
                    }
                    let bytes = share.conv_dim() * taps * 2;
                    let conv_w = ctx.computed(bytes, move || {
                        let mut out = Vec::with_capacity(bytes);
                        for (n, ch, own) in &conv {
                            let w = pack.bf16(n, &[*ch, taps])?;
                            out.extend(w[own.start * taps..own.end * taps].iter().flat_map(|x| x.to_le_bytes()));
                        }
                        Ok(out)
                    })?;
                    let gate = by(g.value_dim);
                    MixerWeights::Gdp(Box::new(GdpWeights {
                        read: rd,
                        write: wr,
                        wq: cut(ctx, pack, share, format!("{a}.wq"), by(q))?,
                        wk: cut(ctx, pack, share, format!("{a}.wk"), by(k))?,
                        wv: cut(ctx, pack, share, format!("{a}.wv"), by(v))?,
                        wo_gate: cut(ctx, pack, share, format!("{a}.wo_gate"), gate.clone())?,
                        wo: ctx.group(pack, &format!("{a}.wo"))?.into(),
                        w_decay: rows16(ctx, pack, share, format!("{a}.w_decay.weight"), [g.heads, dim], by(1))?,
                        w_beta: rows16(
                            ctx,
                            pack,
                            share,
                            format!("{a}.w_beta.weight"),
                            [g.heads * g.updates, dim],
                            by(g.updates),
                        )?,
                        conv_w,
                        a_log: part32(ctx, pack, share, format!("{a}.decay.A_log"), g.heads, by(1))?,
                        dt_bias: part32(ctx, pack, share, format!("{a}.decay.dt_bias"), g.heads, by(1))?,
                        o_norm: part32(ctx, pack, share, format!("{a}.o_norm.weight"), g.heads * g.value_dim, gate)?,
                    }))
                }
                MixerKind::Dsa => MixerWeights::Dsa(Box::new(dsa(ctx, pack, &a, cfg, share, &cfg.dsa, rd, wr)?)),
            };
            let ffn = match b.ffn {
                None => None,
                Some((FfnKind::Dense, s)) => {
                    let f = format!("layers.{s}");
                    Some(FfnWeights::Dense(Box::new(DenseWeights {
                        read: read(
                            ctx,
                            pack,
                            &format!("{f}.ffn_connection.reader.read_logit"),
                            &format!("{f}.ffn_norm.weight"),
                            dim,
                        )?,
                        write: write(pack, &format!("{f}.ffn_connection"))?,
                        w1: cut(ctx, pack, share, format!("{f}.ffn.ffn.w1"), share.dense_hidden())?,
                        w2: cut(ctx, pack, share, format!("{f}.ffn.ffn.w2"), share.ffn_out())?,
                    })))
                }
                // the source keeps the mixture under the mixer's sublayer
                Some((FfnKind::LatentMoe, _)) => {
                    let rd =
                        read(ctx, pack, &format!("{l}.ffn_connection.reader.read_logit"), &format!("{l}.ffn_norm.weight"), dim)?;
                    let sc = read(
                        ctx,
                        pack,
                        &format!("{l}.shortcut_moe_reader.read_logit"),
                        &format!("{l}.shortcut_moe_pre_norm.weight"),
                        dim,
                    )?;
                    Some(FfnWeights::Moe(Box::new(moe(
                        ctx,
                        pack,
                        &l,
                        cfg,
                        share,
                        rd,
                        write(pack, &format!("{l}.ffn_connection"))?,
                        Some(sc),
                    )?)))
                }
            };
            blocks.push(BlockWeights { mixer, ffn });
        }
        Ok(Self {
            embed: ctx.raw16(pack, "tok_embeddings.weight", "BF16", &[VOCAB, dim])?,
            blocks,
            final_read: read(ctx, pack, "wide_residual_readout.read_logit", "norm.weight", dim)?,
            head: cut(ctx, pack, share, "output".into(), share.head(VOCAB))?,
        })
    }
}

/// One sparse-attention layer's weights under `a` (`layers.<i>.attention` or `mtp_layers.0.attention`).
#[allow(clippy::too_many_arguments)]
fn dsa<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    a: &str,
    cfg: &NemoChonkConfig,
    share: &Share,
    d: &DsaShape,
    read: ReadWeights,
    write: WriteWeights,
) -> Result<DsaWeights, ModelError> {
    let i = format!("{a}.indexer");
    let iq = d.index_heads * d.index_dim;
    let dim = cfg.geom.dim;
    let scales = [iq, dim / inventory::SOURCE_SCALE_BLOCK];
    let f32w = |ctx: &mut LoadCtx<'p>, n: &str, w: usize| ctx.f32_from_bf16(pack, &format!("{i}.{n}"), &[w], false);
    let indexer = IndexerWeights {
        wq_b: ctx.raw16(pack, &format!("{i}.wq_b.weight"), "BF16", &[iq, dim])?,
        wq_b_scale: match cfg.fp8_linears {
            true => Some(ctx.f32_plain(pack, &format!("{i}.wq_b.qscale_weight"), &scales, false)?),
            false => None,
        },
        wk: ctx.raw16(pack, &format!("{i}.wk.weight"), "BF16", &[d.index_dim, dim])?,
        weights_proj: ctx.raw16(pack, &format!("{i}.weights_proj.weight"), "BF16", &[d.index_heads, dim])?,
        k_norm_w: f32w(ctx, "k_norm.weight", d.index_dim)?,
        k_norm_b: f32w(ctx, "k_norm.bias", d.index_dim)?,
        q_norm_w: f32w(ctx, "q_input_norm.weight", dim)?,
        q_norm_b: f32w(ctx, "q_input_norm.bias", dim)?,
    };
    Ok(DsaWeights {
        read,
        write,
        wq: cut(ctx, pack, share, format!("{a}.wq"), share.columns(Columns::AttnOut))?,
        wk: ctx.group(pack, &format!("{a}.wk"))?.into(),
        wv: ctx.group(pack, &format!("{a}.wv"))?.into(),
        wo: ctx.group(pack, &format!("{a}.wo"))?.into(),
        indexer,
    })
}

/// One latent mixture of experts under `l` (the mixer's sublayer, or `mtp_layers.0`).
#[allow(clippy::too_many_arguments)]
fn moe<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    l: &str,
    cfg: &NemoChonkConfig,
    share: &Share,
    read: ReadWeights,
    write: WriteWeights,
    shortcut_read: Option<ReadWeights>,
) -> Result<MoeWeights, ModelError> {
    let m = &cfg.moe;
    let mut expert_w1 = Vec::with_capacity(share.experts().len());
    let mut expert_w2 = Vec::with_capacity(share.experts().len());
    for e in share.experts() {
        expert_w1.push(ctx.group(pack, &format!("{l}.experts.{e}.w1"))?);
        expert_w2.push(ctx.group(pack, &format!("{l}.experts.{e}.w2"))?);
    }
    uniform(&expert_w1, &format!("{l}.experts.*.w1"))?;
    uniform(&expert_w2, &format!("{l}.experts.*.w2"))?;
    Ok(MoeWeights {
        read,
        write,
        gate: ctx.raw16(pack, &format!("{l}.gate.weight"), "BF16", &[m.experts, cfg.geom.dim])?,
        router_bias: ctx.f32_plain(pack, &format!("{l}.router_biases"), &[m.experts], false)?,
        down: ctx.group(pack, &format!("{l}.routed_expert_down_proj"))?.into(),
        up: ctx.group(pack, &format!("{l}.routed_expert_up_proj"))?.into(),
        expert_w1,
        expert_w2,
        expert_norm: ctx.f32_from_bf16(pack, &format!("{l}.routed_expert_norm.weight"), &[m.latent], false)?,
        shared_w1: ctx.group(pack, &format!("{l}.shared_experts.w1"))?.into(),
        shared_w2: cut(ctx, pack, share, format!("{l}.shared_experts.w2"), share.ffn_out())?,
        shortcut_read,
    })
}

/// The MTP block (`mtp_layers.0`, `mtp_linear`, `mtp_norm*`): one sparse-attention layer with its own indexer and one latent
/// mixture of experts on ONE residual stream. It has no connection scalars, so the `read` / `write` parts of its
/// [`DsaWeights`] and [`MoeWeights`] carry zero logits and only their norm weights mean anything: `attention.read.norm` =
/// `attention_norm`, `moe.read.norm` = `ffn_norm` (the shared expert's input), `moe.shortcut_read.norm` =
/// `shortcut_moe_pre_norm` (the routed input, `None` for a model without that shortcut). Loaded beside [`NemoChonkWeights`], never inside it.
pub struct MtpWeights {
    /// `mtp_linear`: EXL3, `2 * dim -> dim`.
    pub linear: Linear,
    /// f32 `[3072]`: `mtp_norm_e` (on the embedding row), `mtp_norm_h` (on the trunk's hidden row), `mtp_norm` (the output).
    pub norm_e: DevBuf,
    pub norm_h: DevBuf,
    pub norm_out: DevBuf,
    pub attention: DsaWeights,
    pub moe: MoeWeights,
}

impl MtpWeights {
    /// The MTP block of `pack`, or `None` when the configuration has none (a truncated pack). Run after
    /// [`NemoChonkWeights::load`] (which checks every tensor of the pack, these included) and before [`LoadCtx::finish`].
    pub fn load<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, cfg: &NemoChonkConfig) -> Result<Option<Self>, ModelError> {
        Self::load_share(ctx, pack, cfg, &Share::whole(cfg))
    }

    /// [`MtpWeights::load`] of what `share` names.
    pub fn load_share<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        cfg: &NemoChonkConfig,
        share: &Share,
    ) -> Result<Option<Self>, ModelError> {
        let Some(m) = &cfg.mtp else {
            return Ok(None);
        };
        let l = "mtp_layers.0";
        let dim = cfg.geom.dim;
        let none = |ctx: &mut LoadCtx<'p>, norm: &str| -> Result<ReadWeights, ModelError> {
            Ok(ReadWeights { logit: [0.0; STREAMS], norm: ctx.f32_from_bf16(pack, norm, &[dim], false)? })
        };
        let zero = || WriteWeights { write_logit: [0.0; STREAMS], retention_logit: [0.0; STREAMS] };
        let att_read = none(ctx, &format!("{l}.attention_norm.weight"))?;
        let attention = dsa(ctx, pack, &format!("{l}.attention"), cfg, share, &m.dsa, att_read, zero())?;
        let ffn = none(ctx, &format!("{l}.ffn_norm.weight"))?;
        let short = match m.shortcut {
            true => Some(none(ctx, &format!("{l}.shortcut_moe_pre_norm.weight"))?),
            false => None,
        };
        let moe = moe(ctx, pack, l, cfg, share, ffn, zero(), short)?;
        let f = |ctx: &mut LoadCtx<'p>, n: &str| ctx.f32_from_bf16(pack, n, &[dim], false);
        Ok(Some(Self {
            linear: ctx.group(pack, "mtp_linear")?.into(),
            norm_e: f(ctx, "mtp_norm_e.weight")?,
            norm_h: f(ctx, "mtp_norm_h.weight")?,
            norm_out: f(ctx, "mtp_norm.weight")?,
            attention,
            moe,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loadctx::LoadMode;

    /// Loads the seven-sublayer bring-up pack onto the device, in both load modes, when `NEMOCHONK_TRUNC7_PACK_GPU` names it (a
    /// GPU and about 4.4 GB of device memory; run under the build node's GPU lock).
    #[test]
    fn the_bring_up_pack_loads_when_present() {
        let Some(dir) = std::env::var_os("NEMOCHONK_TRUNC7_PACK_GPU") else {
            eprintln!("NEMOCHONK_TRUNC7_PACK_GPU is not set: not run");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = Pack::open(&dir).unwrap();
        for mode in [LoadMode::Pipeline, LoadMode::Serial] {
            let mut ctx = LoadCtx::new(mode);
            let w = NemoChonkWeights::load(&mut ctx, &pack, &cfg).unwrap();
            ctx.finish().unwrap();
            assert_eq!(w.blocks.len(), 4);
            assert_eq!((w.head.k, w.head.n), (cfg.geom.dim, VOCAB));
            let kinds: Vec<(bool, Option<bool>)> = w
                .blocks
                .iter()
                .map(|b| {
                    let moe = b.ffn.as_ref().map(|f| matches!(f, FfnWeights::Moe(_)));
                    (matches!(b.mixer, MixerWeights::Gdp(_)), moe)
                })
                .collect();
            // `M-M-M*E`: three Gated DeltaProduct mixers (two with a dense feed-forward), then attention with the mixture
            assert_eq!(kinds, [(true, Some(false)), (true, Some(false)), (true, None), (false, Some(true))]);
            let FfnWeights::Moe(m) = w.blocks[3].ffn.as_ref().unwrap() else { unreachable!() };
            assert_eq!((m.expert_w1.len(), m.expert_w1[0].k, m.expert_w1[0].n), (512, 768, 4096));
            assert!(w.final_read.logit.iter().all(|x| x.is_finite()));
        }
    }
}
