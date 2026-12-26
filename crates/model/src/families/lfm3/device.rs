//! CUDA device weight loader for LFM3-1.7B / LFM3-VL-2B EXL3 packs.
//!
//! Loads every text-trunk tensor of a validated pack ([`super::weights::Lfm3Weights`]):
//! 143 EXL3 groups (142 body linears + the untied `lm_head`), the BF16 `embed_tokens`
//! table, `embedding_norm`, and the 24 layers' plain BF16 norms / conv taps / QK norms /
//! attention output gates plus each layer's EXL3 FFN and operator linears.
//!
//! Every EXL3 group's `.mul1` marker is checked to be `0x83DCD12D` before assembly. The
//! vision tower and projector are plain BF16 and load through
//! [`super::vision::VisionDeviceWeights`], not here.

use super::config::Lfm3Config;
use super::weights::{Group, Lfm3Weights, Loc};
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::rt::DevBuf;
use gb_exl3::checkpoint;
use gb_exl3::{Bits, Codebook};

/// One attention layer's operator weights.
pub struct AttnWeights {
    /// EXL3 `self_attn.q_proj` (`k = 2048, n = 2048`).
    pub q_proj: Exl3Weights,
    /// EXL3 `self_attn.k_proj` (`k = 2048, n = 512`).
    pub k_proj: Exl3Weights,
    /// EXL3 `self_attn.v_proj` (`k = 2048, n = 512`).
    pub v_proj: Exl3Weights,
    /// EXL3 `self_attn.o_proj` (`k = 2048, n = 2048`).
    pub o_proj: Exl3Weights,
    /// BF16 `self_attn.q_norm.weight` `[128]` (raw gamma).
    pub q_norm: DevBuf,
    /// BF16 `self_attn.k_norm.weight` `[128]` (raw gamma).
    pub k_norm: DevBuf,
    /// BF16 `self_attn.gate_proj.weight` `[16, 2048]` (sigmoid per-head gate).
    pub gate_proj: DevBuf,
}

/// One short-convolution layer's operator weights.
pub struct ConvWeights {
    /// EXL3 `conv.in_proj` (`k = 2048, n = 6144`; `B | C | x`).
    pub in_proj: Exl3Weights,
    /// EXL3 `conv.out_proj` (`k = 2048, n = 2048`).
    pub out_proj: Exl3Weights,
    /// BF16 `conv.conv.weight` `[2048, 1, 7]` (depthwise taps, `conv_L_cache - 1 = 6`).
    pub conv: DevBuf,
}

/// A layer's mixer: short convolution or gated GQA attention.
pub enum LayerOp {
    Conv(ConvWeights),
    Attn(AttnWeights),
}

/// One layer's FFN linears (all EXL3; `w1`/`w3` `k = 2048, n = 7680`, `w2` `k = 7680, n = 2048`).
pub struct FfnWeights {
    pub w1: Exl3Weights,
    pub w3: Exl3Weights,
    pub w2: Exl3Weights,
}

/// One decoder layer's device weights.
pub struct LayerWeights {
    /// BF16 `operator_norm.weight` `[2048]`.
    pub operator_norm: DevBuf,
    /// BF16 `post_operator_norm.weight` `[2048]`.
    pub post_operator_norm: DevBuf,
    /// BF16 `ffn_norm.weight` `[2048]`.
    pub ffn_norm: DevBuf,
    /// BF16 `post_ffn_norm.weight` `[2048]`.
    pub post_ffn_norm: DevBuf,
    pub op: LayerOp,
    pub ffn: FfnWeights,
}

/// All device-resident weights of an LFM3 text trunk.
pub struct DeviceWeights {
    /// BF16 `embed_tokens.weight` `[128000, 2048]` (raw bits).
    pub embed: DevBuf,
    /// BF16 `embedding_norm.weight` `[2048]` (raw gamma).
    pub embedding_norm: DevBuf,
    /// EXL3 untied `lm_head` (`k = 2048, n = 128000`).
    pub lm_head: Exl3Weights,
    /// 24 layers, in order.
    pub layers: Vec<LayerWeights>,
    /// Total device bytes of every tensor loaded here.
    pub total_bytes: u64,
}

/// The checkpoint metadata record [`Exl3Weights::from_parts`] checks a group against.
fn exl3_meta(prefix: &str, k: usize, n: usize, bits: Bits, bytes: u64) -> checkpoint::Group {
    checkpoint::Group {
        prefix: prefix.into(),
        k,
        n,
        bits,
        codebook: Codebook::Mul1,
        in_scales: "suh".into(),
        out_scales: "svh".into(),
        bias: false,
        files: vec![],
        bytes,
    }
}

/// Read one plain BF16 tensor's bytes from its shard location and upload them verbatim.
fn upload_loc(loc: &Loc<'_>) -> Result<(DevBuf, u64), String> {
    let bytes = loc.read()?;
    let buf = DevBuf::from_slice(&bytes).map_err(|e| format!("{}: {e}", loc.name()))?;
    Ok((buf, bytes.len() as u64))
}

/// Read one EXL3 group (its `.mul1` marker checked) and assemble it into an `Exl3Weights`.
fn upload_group(g: &Group<'_>) -> Result<(Exl3Weights, u64), String> {
    if g.mul1.row.bytes() != 4 {
        return Err(format!("{}: .mul1 holds {} bytes, a scalar I32 holds 4", g.mul1.name(), g.mul1.row.bytes()));
    }
    let marker = g.mul1.read()?;
    if marker != super::inventory::MUL1_MARKER.to_le_bytes() {
        return Err(format!("{}: .mul1 does not hold the codebook marker", g.mul1.name()));
    }
    let bits = g.bits();
    let trellis_b = g.trellis.read()?;
    let suh_b = g.suh.read()?;
    let svh_b = g.svh.read()?;
    let total = (trellis_b.len() + suh_b.len() + svh_b.len()) as u64;
    let meta = exl3_meta(&format!("{}.trellis", g.trellis.name().trim_end_matches(".trellis")), g.k, g.n, bits, total);
    let trellis = DevBuf::from_slice(&trellis_b).map_err(|e| format!("{}: {e}", g.trellis.name()))?;
    let suh = DevBuf::from_slice(&suh_b).map_err(|e| format!("{}: {e}", g.suh.name()))?;
    let svh = DevBuf::from_slice(&svh_b).map_err(|e| format!("{}: {e}", g.svh.name()))?;
    let w = Exl3Weights::from_parts(&meta, trellis, suh, svh, None).map_err(|e| format!("{}: {e}", meta.prefix))?;
    Ok((w, total))
}

impl DeviceWeights {
    /// Load every text-trunk weight of a validated pack onto the active CUDA device.
    pub fn load(weights: &Lfm3Weights, cfg: &Lfm3Config) -> Result<Self, String> {
        let mut total = 0u64;

        let (embed, b) = upload_loc(&weights.embed()?)?;
        total += b;
        let (embedding_norm, b) = upload_loc(&weights.embedding_norm()?)?;
        total += b;
        let (lm_head, b) = upload_group(&weights.lm_head()?)?;
        total += b;

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let (operator_norm, b) = upload_loc(&weights.norm(l, "operator_norm")?)?;
            total += b;
            let (post_operator_norm, b) = upload_loc(&weights.norm(l, "post_operator_norm")?)?;
            total += b;
            let (ffn_norm, b) = upload_loc(&weights.norm(l, "ffn_norm")?)?;
            total += b;
            let (post_ffn_norm, b) = upload_loc(&weights.norm(l, "post_ffn_norm")?)?;
            total += b;

            let kind = cfg.layer_types[l].as_str();
            let op = match kind {
                "conv" => {
                    let (in_proj, b1) = upload_group(&weights.layer_group(l, "conv.in_proj")?)?;
                    let (out_proj, b2) = upload_group(&weights.layer_group(l, "conv.out_proj")?)?;
                    let (conv, b3) = upload_loc(&weights.conv_taps(l)?)?;
                    total += b1 + b2 + b3;
                    LayerOp::Conv(ConvWeights { in_proj, out_proj, conv })
                }
                "full_attention" | "sliding_attention" => {
                    let (q_proj, b1) = upload_group(&weights.layer_group(l, "self_attn.q_proj")?)?;
                    let (k_proj, b2) = upload_group(&weights.layer_group(l, "self_attn.k_proj")?)?;
                    let (v_proj, b3) = upload_group(&weights.layer_group(l, "self_attn.v_proj")?)?;
                    let (o_proj, b4) = upload_group(&weights.layer_group(l, "self_attn.o_proj")?)?;
                    let (q_norm, b5) = upload_loc(&weights.attn_qk_norm(l, "q")?)?;
                    let (k_norm, b6) = upload_loc(&weights.attn_qk_norm(l, "k")?)?;
                    let (gate_proj, b7) = upload_loc(&weights.attn_gate_proj(l)?)?;
                    total += b1 + b2 + b3 + b4 + b5 + b6 + b7;
                    LayerOp::Attn(AttnWeights { q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, gate_proj })
                }
                other => return Err(format!("layers.{l}: unknown layer type `{other}`")),
            };

            let (w1, b1) = upload_group(&weights.layer_group(l, "feed_forward.w1")?)?;
            let (w3, b2) = upload_group(&weights.layer_group(l, "feed_forward.w3")?)?;
            let (w2, b3) = upload_group(&weights.layer_group(l, "feed_forward.w2")?)?;
            total += b1 + b2 + b3;

            layers.push(LayerWeights {
                operator_norm,
                post_operator_norm,
                ffn_norm,
                post_ffn_norm,
                op,
                ffn: FfnWeights { w1, w3, w2 },
            });
        }

        Ok(Self { embed, embedding_norm, lm_head, layers, total_bytes: total })
    }

    /// Largest decode workspace `bytes` needed by any EXL3 linear of this trunk at `rows` rows (for the shared workspace buffer).
    pub fn exl3_workspace_bytes(&self, rows: usize) -> usize {
        let mut max = 0usize;
        let mut take = |w: &Exl3Weights| {
            max = max.max(w.workspace_bytes(rows));
        };
        take(&self.lm_head);
        for l in &self.layers {
            match &l.op {
                LayerOp::Conv(c) => {
                    take(&c.in_proj);
                    take(&c.out_proj);
                }
                LayerOp::Attn(a) => {
                    take(&a.q_proj);
                    take(&a.k_proj);
                    take(&a.v_proj);
                    take(&a.o_proj);
                }
            }
            take(&l.ffn.w1);
            take(&l.ffn.w3);
            take(&l.ffn.w2);
        }
        max
    }
}
