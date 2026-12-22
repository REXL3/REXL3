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
//!   `[16,896, 4]` BF16 buffer, taps as stored.
//! * A layer's 512 experts of one projection share one width and one codebook (the grouped expert kernels take them as one
//!   set); a pack that breaks this is refused by name.

use super::config::{FfnKind, MixerKind, NemoChonkConfig, DIM, STREAMS, VOCAB};
use super::inventory;
use crate::error::ModelError;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::DevBuf;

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
    pub wq: Exl3Weights,
    pub wk: Exl3Weights,
    pub wv: Exl3Weights,
    pub wo_gate: Exl3Weights,
    pub wo: Exl3Weights,
    /// BF16 `[24, 3072]`
    pub w_decay: DevBuf,
    /// BF16 `[72, 3072]`
    pub w_beta: DevBuf,
    /// BF16 `[16,896, 4]`: `q_conv1d | k_conv1d | v_conv1d` along the channels.
    pub conv_w: DevBuf,
    /// f32 `[24]`
    pub a_log: DevBuf,
    /// f32 `[24]`
    pub dt_bias: DevBuf,
    /// f32 `[1,536]`
    pub o_norm: DevBuf,
}

/// The lightning indexer of one sparse-attention layer, as stored except the LayerNorm parameters (f32).
pub struct IndexerWeights {
    /// BF16 `[512, 3072]` and its F32 block scales `[512, 96]` (one per 32 inputs), as the source stores them.
    pub wq_b: DevBuf,
    pub wq_b_scale: DevBuf,
    /// BF16 `[128, 3072]`
    pub wk: DevBuf,
    /// BF16 `[4, 3072]`
    pub weights_proj: DevBuf,
    /// f32 `[128]`
    pub k_norm_w: DevBuf,
    pub k_norm_b: DevBuf,
    /// f32 `[3072]`
    pub q_norm_w: DevBuf,
    pub q_norm_b: DevBuf,
}

pub struct DsaWeights {
    pub read: ReadWeights,
    pub write: WriteWeights,
    pub wq: Exl3Weights,
    pub wk: Exl3Weights,
    pub wv: Exl3Weights,
    pub wo: Exl3Weights,
    pub indexer: IndexerWeights,
}

pub enum MixerWeights {
    Gdp(Box<GdpWeights>),
    Dsa(Box<DsaWeights>),
}

pub struct DenseWeights {
    pub read: ReadWeights,
    pub write: WriteWeights,
    pub w1: Exl3Weights,
    pub w2: Exl3Weights,
}

pub struct MoeWeights {
    /// `ffn_connection.reader` and `ffn_norm` (the shared expert's input).
    pub read: ReadWeights,
    pub write: WriteWeights,
    /// BF16 `[512, 3072]`
    pub gate: DevBuf,
    /// f32 `[512]`
    pub router_bias: DevBuf,
    pub down: Exl3Weights,
    pub up: Exl3Weights,
    /// By expert id; one width and codebook per projection.
    pub expert_w1: Vec<Exl3Weights>,
    pub expert_w2: Vec<Exl3Weights>,
    /// f32 `[768]`
    pub expert_norm: DevBuf,
    pub shared_w1: Exl3Weights,
    pub shared_w2: Exl3Weights,
    /// `shortcut_moe_reader.read_logit` and `shortcut_moe_pre_norm` (the routed path's input).
    pub shortcut_read: ReadWeights,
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
    /// BF16 `[262,144, 3072]`
    pub embed: DevBuf,
    /// `cfg.blocks` in order: a truncated pack is a shorter list.
    pub blocks: Vec<BlockWeights>,
    /// `wide_residual_readout.read_logit` and `norm.weight`.
    pub final_read: ReadWeights,
    /// `output`: an EXL3 group, not tied to the embedding.
    pub head: Exl3Weights,
}

/// Three host f32 values from a stored BF16 `[3]`.
fn host3(pack: &Pack, name: &str) -> Result<[f32; STREAMS], ModelError> {
    let v = pack.f32_from_bf16(name, &[STREAMS], false)?;
    Ok([v[0], v[1], v[2]])
}

fn read<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, logit: &str, norm: &str) -> Result<ReadWeights, ModelError> {
    Ok(ReadWeights { logit: host3(pack, logit)?, norm: ctx.f32_from_bf16(pack, norm, &[DIM], false)? })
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

impl NemoChonkWeights {
    /// Check every tensor of `pack` against the layout of `cfg` (headers only), then declare every load into `ctx`; the bytes
    /// arrive when the caller runs [`LoadCtx::finish`].
    pub fn load<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        inventory::check_dir(&pack.ck.root, cfg).map_err(ModelError::Config)?;
        let g = &cfg.gdp;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for b in &cfg.blocks {
            let l = format!("layers.{}", b.mixer_sublayer);
            let a = format!("{l}.attention");
            let rd =
                read(ctx, pack, &format!("{l}.attention_connection.reader.read_logit"), &format!("{l}.attention_norm.weight"))?;
            let wr = write(pack, &format!("{l}.attention_connection"))?;
            let mixer = match b.mixer {
                MixerKind::Gdp => {
                    let (q, k, v) = (g.heads * g.key_dim, g.heads * g.updates * g.key_dim, g.heads * g.updates * g.value_dim);
                    let taps = g.conv_taps;
                    let conv = [
                        (format!("{a}.q_conv1d.weight"), q),
                        (format!("{a}.k_conv1d.weight"), k),
                        (format!("{a}.v_conv1d.weight"), v),
                    ];
                    for (n, ch) in &conv {
                        pack.entry(n, "BF16", &[*ch, taps])?;
                    }
                    let conv_w = ctx.computed((q + k + v) * taps * 2, move || {
                        let mut out = Vec::with_capacity((q + k + v) * taps * 2);
                        for (n, ch) in &conv {
                            out.extend(pack.bf16(n, &[*ch, taps])?.iter().flat_map(|x| x.to_le_bytes()));
                        }
                        Ok(out)
                    })?;
                    MixerWeights::Gdp(Box::new(GdpWeights {
                        read: rd,
                        write: wr,
                        wq: ctx.group(pack, &format!("{a}.wq"))?,
                        wk: ctx.group(pack, &format!("{a}.wk"))?,
                        wv: ctx.group(pack, &format!("{a}.wv"))?,
                        wo_gate: ctx.group(pack, &format!("{a}.wo_gate"))?,
                        wo: ctx.group(pack, &format!("{a}.wo"))?,
                        w_decay: ctx.raw16(pack, &format!("{a}.w_decay.weight"), "BF16", &[g.heads, DIM])?,
                        w_beta: ctx.raw16(pack, &format!("{a}.w_beta.weight"), "BF16", &[g.heads * g.updates, DIM])?,
                        conv_w,
                        a_log: ctx.f32_from_bf16(pack, &format!("{a}.decay.A_log"), &[g.heads], false)?,
                        dt_bias: ctx.f32_from_bf16(pack, &format!("{a}.decay.dt_bias"), &[g.heads], false)?,
                        o_norm: ctx.f32_from_bf16(pack, &format!("{a}.o_norm.weight"), &[g.heads * g.value_dim], false)?,
                    }))
                }
                MixerKind::Dsa => {
                    let d = &cfg.dsa;
                    let i = format!("{a}.indexer");
                    let iq = d.index_heads * d.index_dim;
                    let f32w =
                        |ctx: &mut LoadCtx<'p>, n: &str, w: usize| ctx.f32_from_bf16(pack, &format!("{i}.{n}"), &[w], false);
                    let indexer = IndexerWeights {
                        wq_b: ctx.raw16(pack, &format!("{i}.wq_b.weight"), "BF16", &[iq, DIM])?,
                        wq_b_scale: ctx.f32_plain(
                            pack,
                            &format!("{i}.wq_b.qscale_weight"),
                            &[iq, DIM / inventory::SOURCE_SCALE_BLOCK],
                            false,
                        )?,
                        wk: ctx.raw16(pack, &format!("{i}.wk.weight"), "BF16", &[d.index_dim, DIM])?,
                        weights_proj: ctx.raw16(pack, &format!("{i}.weights_proj.weight"), "BF16", &[d.index_heads, DIM])?,
                        k_norm_w: f32w(ctx, "k_norm.weight", d.index_dim)?,
                        k_norm_b: f32w(ctx, "k_norm.bias", d.index_dim)?,
                        q_norm_w: f32w(ctx, "q_input_norm.weight", DIM)?,
                        q_norm_b: f32w(ctx, "q_input_norm.bias", DIM)?,
                    };
                    MixerWeights::Dsa(Box::new(DsaWeights {
                        read: rd,
                        write: wr,
                        wq: ctx.group(pack, &format!("{a}.wq"))?,
                        wk: ctx.group(pack, &format!("{a}.wk"))?,
                        wv: ctx.group(pack, &format!("{a}.wv"))?,
                        wo: ctx.group(pack, &format!("{a}.wo"))?,
                        indexer,
                    }))
                }
            };
            let ffn = match b.ffn {
                None => None,
                Some((FfnKind::Dense, s)) => {
                    let f = format!("layers.{s}");
                    Some(FfnWeights::Dense(Box::new(DenseWeights {
                        read: read(ctx, pack, &format!("{f}.ffn_connection.reader.read_logit"), &format!("{f}.ffn_norm.weight"))?,
                        write: write(pack, &format!("{f}.ffn_connection"))?,
                        w1: ctx.group(pack, &format!("{f}.ffn.ffn.w1"))?,
                        w2: ctx.group(pack, &format!("{f}.ffn.ffn.w2"))?,
                    })))
                }
                // the source keeps the mixture under the mixer's sublayer
                Some((FfnKind::LatentMoe, _)) => {
                    let m = &cfg.moe;
                    let mut expert_w1 = Vec::with_capacity(m.experts);
                    let mut expert_w2 = Vec::with_capacity(m.experts);
                    for e in 0..m.experts {
                        expert_w1.push(ctx.group(pack, &format!("{l}.experts.{e}.w1"))?);
                        expert_w2.push(ctx.group(pack, &format!("{l}.experts.{e}.w2"))?);
                    }
                    uniform(&expert_w1, &format!("{l}.experts.*.w1"))?;
                    uniform(&expert_w2, &format!("{l}.experts.*.w2"))?;
                    Some(FfnWeights::Moe(Box::new(MoeWeights {
                        read: read(ctx, pack, &format!("{l}.ffn_connection.reader.read_logit"), &format!("{l}.ffn_norm.weight"))?,
                        write: write(pack, &format!("{l}.ffn_connection"))?,
                        gate: ctx.raw16(pack, &format!("{l}.gate.weight"), "BF16", &[m.experts, DIM])?,
                        router_bias: ctx.f32_plain(pack, &format!("{l}.router_biases"), &[m.experts], false)?,
                        down: ctx.group(pack, &format!("{l}.routed_expert_down_proj"))?,
                        up: ctx.group(pack, &format!("{l}.routed_expert_up_proj"))?,
                        expert_w1,
                        expert_w2,
                        expert_norm: ctx.f32_from_bf16(pack, &format!("{l}.routed_expert_norm.weight"), &[m.latent], false)?,
                        shared_w1: ctx.group(pack, &format!("{l}.shared_experts.w1"))?,
                        shared_w2: ctx.group(pack, &format!("{l}.shared_experts.w2"))?,
                        shortcut_read: read(
                            ctx,
                            pack,
                            &format!("{l}.shortcut_moe_reader.read_logit"),
                            &format!("{l}.shortcut_moe_pre_norm.weight"),
                        )?,
                    })))
                }
            };
            blocks.push(BlockWeights { mixer, ffn });
        }
        Ok(Self {
            embed: ctx.raw16(pack, "tok_embeddings.weight", "BF16", &[VOCAB, DIM])?,
            blocks,
            final_read: read(ctx, pack, "wide_residual_readout.read_logit", "norm.weight")?,
            head: ctx.group(pack, "output")?,
        })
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
            assert_eq!((w.head.k, w.head.n), (DIM, VOCAB));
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
