//! The Qwen3.8 vision tower on the GPU (spec in `docs/VISION.md`, reference ExLlamaV3's `Qwen3VLVisionModel`, MIT).
//!
//! `encode` turns one preprocessed image (`gb_vision::Preprocessed`) into the embeddings the language model consumes: one
//! bf16 row of `out_hidden` values per merged 2x2 block of patches. `out_hidden` is the language model's hidden width the
//! merger projects into: 5120 for the Qwen3.8 dense family (`OUT_HIDDEN`, the default of every entry point that does not
//! take it) and 2560 for Qwen3.8-Flash-Next (`declare_with_out_hidden` / `load_with_out_hidden`). The residual stream is fp32, the GEMMs run through the EXL3 prefill
//! path (reconstruct W_q, cuBLAS fp16 with fp32 accumulate, bias in the output rotation), attention is the bidirectional
//! head_dim-72 flash kernel. One image at a time: the output is deterministic for an image but, like every cuBLAS path, is not
//! row-invariant across batchings.

use crate::error::ModelError;
use crate::loadctx::{push_linear, LoadCtx};
use crate::pack::Pack;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::{glm_vision, vision as vis, DevBuf, Stream};
use gb_vision::{tables, Preprocessed};

pub const DEPTH: usize = 27;
pub const HIDDEN: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
/// MLP width as stored in EXL3 packs (the config says 4304; EXL3 pads it to a multiple of 128 with inert zeros).
pub const MLP: usize = 4352;
/// Unpadded MLP width in unquantized BF16/F16 vision towers (e.g. Qwen4-35B-A3B / Cyber-Frost-35B).
pub const MLP_RAW: usize = 4304;
pub const PATCH_IN: usize = 3 * 2 * 16 * 16;
pub const MERGE_IN: usize = HIDDEN * 4;
pub const OUT_HIDDEN: usize = 5120;
pub const POS_TABLE: usize = 2304;
pub const LN_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 10000.0;
const DENSE_CUBLAS_WS: usize = 32 << 20;

/// An image's encoder output on the device: bf16 `[tokens, out_hidden]`. Written once by the encoder and only read afterwards (by the
/// engine thread's prefill), so sharing it between the encoding thread and the engine thread is sound.
pub struct ImageFeatures {
    pub buf: DevBuf,
    pub tokens: usize,
}

// SAFETY: the buffer is immutable after encoding and device memory is not tied to a host thread.
unsafe impl Sync for ImageFeatures {}

enum VisionLinear {
    Exl3(Exl3Weights),
    /// Dense F16 weight `[n, k]` (`y = x @ w^T + b`), loaded from unquantized BF16 or F16 checkpoint tensors.
    Dense {
        w: DevBuf,
        b: Option<DevBuf>,
        k: usize,
        n: usize,
    },
}

impl VisionLinear {
    fn push_buffers<'a>(&'a self, v: &mut Vec<(String, &'a DevBuf)>, name: String) {
        match self {
            VisionLinear::Exl3(w) => push_linear(v, name, w),
            VisionLinear::Dense { w, b, .. } => {
                v.push((format!("{name}.weight"), w));
                if let Some(bias) = b {
                    v.push((format!("{name}.bias"), bias));
                }
            }
        }
    }

    fn scratch_bytes(&self, rows: usize) -> usize {
        match self {
            VisionLinear::Exl3(w) => w.prefill_scratch_bytes(rows),
            VisionLinear::Dense { .. } => DENSE_CUBLAS_WS,
        }
    }

    fn forward_f16(&self, x: &DevBuf, y: &mut DevBuf, rows: usize, pws: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        match self {
            VisionLinear::Exl3(w) => Ok(w.forward_prefill(x, y, rows, Dtype::F16, pws, st)?),
            VisionLinear::Dense { w, b, k, n } => {
                glm_vision::gemm(x, *k, w, y, *n, rows, *k, *n, false, pws, st)?;
                if let Some(bias) = b {
                    glm_vision::bias_add_f16(y, bias, *n, rows, st)?;
                }
                Ok(())
            }
        }
    }

    fn forward_f32(&self, x: &DevBuf, y: &mut DevBuf, rows: usize, pws: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        match self {
            VisionLinear::Exl3(w) => Ok(w.forward_prefill_io(x, y, rows, Dtype::F16, Dtype::F32, pws, st)?),
            VisionLinear::Dense { w, b, k, n } => {
                glm_vision::gemm(x, *k, w, y, *n, rows, *k, *n, true, pws, st)?;
                if let Some(bias) = b {
                    glm_vision::bias_add_f32(y, bias, *n, rows, st)?;
                }
                Ok(())
            }
        }
    }
}

struct Block {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    q: VisionLinear,
    k: VisionLinear,
    v: VisionLinear,
    proj: VisionLinear,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    fc1: VisionLinear,
    fc2: VisionLinear,
}

pub struct VisionTower {
    patch_w: DevBuf,
    patch_b: DevBuf,
    pos_table: DevBuf,
    blocks: Vec<Block>,
    merger_norm_w: DevBuf,
    merger_norm_b: DevBuf,
    merger_fc1: VisionLinear,
    merger_fc2: VisionLinear,
    /// MLP intermediate width (`MLP = 4352` for EXL3 padded towers, `MLP_RAW = 4304` for unquantized BF16/F16 towers).
    mlp_dim: usize,
    /// The language model's hidden width the merger writes: each output row has this many bf16 values.
    out_hidden: usize,
    /// Most patches one image may have (scratch is sized for it).
    pub max_patches: usize,
    // scratch
    xin: DevBuf,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    att: DevBuf,
    tmp: DevBuf,
    mlp: DevBuf,
    mout: DevBuf,
    idx: DevBuf,
    w: DevBuf,
    cs: DevBuf,
    pws: DevBuf,
    /// Weight bytes on the device.
    pub weight_bytes: usize,
}

fn lin<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    k: usize,
    n: usize,
    bytes: &mut usize,
) -> Result<Exl3Weights, ModelError> {
    let g = pack.group_meta(name)?;
    if (g.k, g.n) != (k, n) {
        return Err(ModelError::Config(format!("vision {name}: expected K={k} N={n}, found K={} N={}", g.k, g.n)));
    }
    // the tower's linears run the whole-width prefill path only
    crate::weights::refuse_half_width(&format!("vision {name}"), g, "the Qwen dense vision tower")?;
    let w = ctx.group(pack, name)?;
    *bytes += w.weight_bytes();
    Ok(w)
}

fn plain16<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    shape: &[usize],
    bytes: &mut usize,
) -> Result<DevBuf, ModelError> {
    let b = if pack.entry(name, "F16", shape).is_ok() {
        ctx.raw16(pack, name, "F16", shape)?
    } else {
        ctx.f16_from_bf16(pack, name, shape)?
    };
    *bytes += b.bytes();
    Ok(b)
}

fn dense_or_exl3<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    name: &str,
    k: usize,
    n: usize,
    bytes: &mut usize,
) -> Result<VisionLinear, ModelError> {
    if pack.has_group(name) {
        return Ok(VisionLinear::Exl3(lin(ctx, pack, name, k, n, bytes)?));
    }
    let wname = format!("{name}.weight");
    let bname = format!("{name}.bias");
    let w = plain16(ctx, pack, &wname, &[n, k], bytes)?;
    let b = if pack.ck.plain.contains_key(&bname) { Some(plain16(ctx, pack, &bname, &[n], bytes)?) } else { None };
    Ok(VisionLinear::Dense { w, b, k, n })
}

fn read_half_vec(pack: &Pack, name: &str, shape: &[usize]) -> Result<Vec<u16>, ModelError> {
    if pack.entry(name, "F16", shape).is_ok() {
        Ok(pack.f16(name, shape)?)
    } else {
        Ok(pack.f16_from_bf16(name, shape)?)
    }
}

fn load_qkv<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    prefix: &str,
    bytes: &mut usize,
) -> Result<(VisionLinear, VisionLinear, VisionLinear), ModelError> {
    let qname = format!("{prefix}attn.q_proj");
    if pack.has_group(&qname) || pack.ck.plain.contains_key(&format!("{qname}.weight")) {
        let q = dense_or_exl3(ctx, pack, &qname, HIDDEN, HIDDEN, bytes)?;
        let k = dense_or_exl3(ctx, pack, &format!("{prefix}attn.k_proj"), HIDDEN, HIDDEN, bytes)?;
        let v = dense_or_exl3(ctx, pack, &format!("{prefix}attn.v_proj"), HIDDEN, HIDDEN, bytes)?;
        return Ok((q, k, v));
    }
    // Fused unquantized QKV (`[3 * HIDDEN, HIDDEN]` + bias `[3 * HIDDEN]`): rows are contiguous [Q, K, V].
    let wname = format!("{prefix}attn.qkv.weight");
    let bname = format!("{prefix}attn.qkv.bias");
    if pack.entry(&wname, "F16", &[3 * HIDDEN, HIDDEN]).is_err() {
        pack.entry(&wname, "BF16", &[3 * HIDDEN, HIDDEN])?;
    }
    let has_bias = pack.ck.plain.contains_key(&bname);
    if has_bias && pack.entry(&bname, "F16", &[3 * HIDDEN]).is_err() {
        pack.entry(&bname, "BF16", &[3 * HIDDEN])?;
    }
    let slice_bytes = HIDDEN * HIDDEN * 2;
    let mut make_part = |part: usize| -> Result<VisionLinear, ModelError> {
        let wn = wname.clone();
        let w = ctx.computed(slice_bytes, move || {
            let all = read_half_vec(pack, &wn, &[3 * HIDDEN, HIDDEN])?;
            let off = part * HIDDEN * HIDDEN;
            Ok(all[off..off + HIDDEN * HIDDEN].iter().flat_map(|x| x.to_le_bytes()).collect())
        })?;
        *bytes += w.bytes();
        let b = if has_bias {
            let bn = bname.clone();
            let bb = ctx.computed(HIDDEN * 2, move || {
                let all = read_half_vec(pack, &bn, &[3 * HIDDEN])?;
                let off = part * HIDDEN;
                Ok(all[off..off + HIDDEN].iter().flat_map(|x| x.to_le_bytes()).collect())
            })?;
            *bytes += bb.bytes();
            Some(bb)
        } else {
            None
        };
        Ok(VisionLinear::Dense { w, b, k: HIDDEN, n: HIDDEN })
    };
    Ok((make_part(0)?, make_part(1)?, make_part(2)?))
}

/// The numbers the encoder is written for, checked against the pack's `config.json` so a different tower fails loudly. The
/// merger's output width is [`OUT_HIDDEN`] (the Qwen3.8 dense tower); [`check_config_with_out_hidden`] checks another.
pub fn check_config(config_json: &str) -> Result<(), ModelError> {
    check_config_with_out_hidden(config_json, OUT_HIDDEN)
}

/// [`check_config`] for a language model whose hidden width is `out_hidden` (2560 for Qwen3.8-Flash-Next): every other number is
/// the same, and `vision_config.out_hidden_size` must equal `out_hidden`.
pub fn check_config_with_out_hidden(config_json: &str, out_hidden: usize) -> Result<(), ModelError> {
    let v: serde_json::Value = serde_json::from_str(config_json).map_err(|e| ModelError::Config(format!("config.json: {e}")))?;
    let vc = v.get("vision_config").ok_or_else(|| ModelError::Config("config.json has no vision_config".into()))?;
    let get = |k: &str| vc.get(k).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let checks = [
        ("depth", DEPTH),
        ("hidden_size", HIDDEN),
        ("num_heads", HEADS),
        ("patch_size", 16),
        ("temporal_patch_size", 2),
        ("spatial_merge_size", 2),
        ("num_position_embeddings", POS_TABLE),
        ("out_hidden_size", out_hidden),
    ];
    for (k, want) in checks {
        if get(k) != want {
            return Err(ModelError::Config(format!("vision_config.{k} is {}, the encoder is written for {want}", get(k))));
        }
    }
    if vc.get("deepstack_visual_indexes").and_then(|d| d.as_array()).is_some_and(|d| !d.is_empty()) {
        return Err(ModelError::Config("this tower has DeepStack injections, which the encoder does not implement".into()));
    }
    Ok(())
}

impl VisionTower {
    /// Load the tower from the target pack in a pipeline of its own. `max_patches` bounds the image size (patches before the
    /// 2x2 merge). The output width is [`OUT_HIDDEN`] (5120); see [`VisionTower::load_with_out_hidden`].
    pub fn load(pack: &Pack, max_patches: usize) -> Result<Self, ModelError> {
        Self::load_with_out_hidden(pack, max_patches, OUT_HIDDEN)
    }

    /// [`VisionTower::load`] for a language model of hidden width `out_hidden` (2560 for Qwen3.8-Flash-Next): the merger writes
    /// rows of that width.
    pub fn load_with_out_hidden(pack: &Pack, max_patches: usize, out_hidden: usize) -> Result<Self, ModelError> {
        let mut ctx = LoadCtx::from_env();
        let t = Self::declare_with_out_hidden(&mut ctx, pack, max_patches, out_hidden)?;
        ctx.finish()?;
        Ok(t)
    }

    /// The width of the output rows (the language model's hidden size): 5120 for the Qwen3.8 dense tower, 2560 for Flash-Next.
    pub fn out_hidden(&self) -> usize {
        self.out_hidden
    }

    /// Every weight buffer of the tower (not its scratch), named and in a fixed order, for comparing two loads of one pack.
    pub fn weight_buffers(&self) -> Vec<(String, &DevBuf)> {
        let mut v: Vec<(String, &DevBuf)> =
            vec![("patch_w".into(), &self.patch_w), ("patch_b".into(), &self.patch_b), ("pos_table".into(), &self.pos_table)];
        for (i, b) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            v.push((format!("{p}.norm1_w"), &b.norm1_w));
            v.push((format!("{p}.norm1_b"), &b.norm1_b));
            v.push((format!("{p}.norm2_w"), &b.norm2_w));
            v.push((format!("{p}.norm2_b"), &b.norm2_b));
            for (n, w) in [("q", &b.q), ("k", &b.k), ("v", &b.v), ("proj", &b.proj), ("fc1", &b.fc1), ("fc2", &b.fc2)] {
                w.push_buffers(&mut v, format!("{p}.{n}"));
            }
        }
        v.push(("merger_norm_w".into(), &self.merger_norm_w));
        v.push(("merger_norm_b".into(), &self.merger_norm_b));
        self.merger_fc1.push_buffers(&mut v, "merger_fc1".into());
        self.merger_fc2.push_buffers(&mut v, "merger_fc2".into());
        v
    }

    /// Declare the tower's weights against `ctx` and allocate its scratch. The weight buffers hold nothing until
    /// `ctx.finish()` has run. The output width is [`OUT_HIDDEN`]; see [`VisionTower::declare_with_out_hidden`].
    pub fn declare<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, max_patches: usize) -> Result<Self, ModelError> {
        Self::declare_with_out_hidden(ctx, pack, max_patches, OUT_HIDDEN)
    }

    /// [`VisionTower::declare`] for a language model of hidden width `out_hidden`: the merger's second linear writes that width
    /// (its N dimension), and the fp32 staging buffer of the merger output is sized for it.
    pub fn declare_with_out_hidden<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        max_patches: usize,
        out_hidden: usize,
    ) -> Result<Self, ModelError> {
        if out_hidden == 0 {
            return Err(ModelError::Config("the vision tower's output width must be positive".into()));
        }
        if max_patches == 0 || max_patches % 4 != 0 {
            return Err(ModelError::Config("max_patches must be a positive multiple of 4".into()));
        }
        let mut bytes = 0usize;
        // [1152, 1536] -> [1536, 1152] so the GEMM reads it as [k, n]
        let patch_name = "model.visual.patch_embed.proj.weight";
        let patch_shape = [HIDDEN, 3, 2, 16, 16];
        if pack.entry(patch_name, "F16", &patch_shape).is_err() {
            pack.entry(patch_name, "BF16", &patch_shape)?;
        }
        let patch_w = ctx.computed(PATCH_IN * HIDDEN * 2, move || {
            let pw = read_half_vec(pack, patch_name, &patch_shape)?;
            let mut wt = vec![0u16; PATCH_IN * HIDDEN];
            let _t = gb_exl3::loadstats::timer(gb_exl3::loadstats::Stage::Convert, wt.len() as u64 * 2);
            for n in 0..HIDDEN {
                for k in 0..PATCH_IN {
                    wt[k * HIDDEN + n] = pw[n * PATCH_IN + k];
                }
            }
            Ok(wt.iter().flat_map(|x| x.to_le_bytes()).collect())
        })?;
        bytes += patch_w.bytes();
        let patch_b = plain16(ctx, pack, "model.visual.patch_embed.proj.bias", &[HIDDEN], &mut bytes)?;
        let pos_table = ctx.f32_from_bf16(pack, "model.visual.pos_embed.weight", &[POS_TABLE, HIDDEN], false)?;
        bytes += pos_table.bytes();
        let mlp_dim = if pack.has_group("model.visual.blocks.0.mlp.linear_fc1") { MLP } else { MLP_RAW };
        let mut blocks = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            let p = format!("model.visual.blocks.{i}.");
            let (q, k, v) = load_qkv(ctx, pack, &p, &mut bytes)?;
            blocks.push(Block {
                norm1_w: plain16(ctx, pack, &format!("{p}norm1.weight"), &[HIDDEN], &mut bytes)?,
                norm1_b: plain16(ctx, pack, &format!("{p}norm1.bias"), &[HIDDEN], &mut bytes)?,
                q,
                k,
                v,
                proj: dense_or_exl3(ctx, pack, &format!("{p}attn.proj"), HIDDEN, HIDDEN, &mut bytes)?,
                norm2_w: plain16(ctx, pack, &format!("{p}norm2.weight"), &[HIDDEN], &mut bytes)?,
                norm2_b: plain16(ctx, pack, &format!("{p}norm2.bias"), &[HIDDEN], &mut bytes)?,
                fc1: dense_or_exl3(ctx, pack, &format!("{p}mlp.linear_fc1"), HIDDEN, mlp_dim, &mut bytes)?,
                fc2: dense_or_exl3(ctx, pack, &format!("{p}mlp.linear_fc2"), mlp_dim, HIDDEN, &mut bytes)?,
            });
        }
        let merger_norm_w = plain16(ctx, pack, "model.visual.merger.norm.weight", &[HIDDEN], &mut bytes)?;
        let merger_norm_b = plain16(ctx, pack, "model.visual.merger.norm.bias", &[HIDDEN], &mut bytes)?;
        let merger_fc1 = dense_or_exl3(ctx, pack, "model.visual.merger.linear_fc1", MERGE_IN, MERGE_IN, &mut bytes)?;
        let merger_fc2 = dense_or_exl3(ctx, pack, "model.visual.merger.linear_fc2", MERGE_IN, out_hidden, &mut bytes)?;

        let p = max_patches;
        let b0 = &blocks[0];
        let pws_bytes = [b0.q.scratch_bytes(p), b0.fc1.scratch_bytes(p), b0.fc2.scratch_bytes(p)]
            .into_iter()
            .chain([merger_fc1.scratch_bytes(p / 4), merger_fc2.scratch_bytes(p / 4)])
            .max()
            .unwrap_or(0);
        let z = DevBuf::zeroed;
        Ok(Self {
            patch_w,
            patch_b,
            pos_table,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc2,
            mlp_dim,
            out_hidden,
            max_patches,
            xin: z(p * PATCH_IN * 2)?,
            x: z(p * HIDDEN * 4)?,
            h: z(p * HIDDEN * 2)?,
            q: z(p * HIDDEN * 2)?,
            k: z(p * HIDDEN * 2)?,
            v: z(p * HIDDEN * 2)?,
            att: z(p * HIDDEN * 2)?,
            tmp: z(p * HIDDEN * 2)?,
            mlp: z(p * MLP * 2)?,
            mout: z(p / 4 * out_hidden * 4)?,
            idx: z(p * 16)?,
            w: z(p * 16)?,
            cs: z(p * 72 * 4)?,
            pws: z(pws_bytes)?,
            weight_bytes: bytes,
        })
    }

    /// Device bytes of scratch beyond the weights (what admission must reserve while an image is encoded).
    pub fn scratch_bytes(&self) -> usize {
        [
            &self.xin, &self.x, &self.h, &self.q, &self.k, &self.v, &self.att, &self.tmp, &self.mlp, &self.mout, &self.idx,
            &self.w, &self.cs, &self.pws,
        ]
        .iter()
        .map(|b| b.bytes())
        .sum()
    }

    /// Encode one image into `out`: bf16 `[n_tokens, 5120]`, one row per merged block of 2x2 patches (the rows that replace the
    /// image's `<|image_pad|>` tokens). Runs on `st` without synchronising.
    pub fn encode(&mut self, pre: &Preprocessed, out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        self.encode_observed(pre, out, st, &mut |_, _, _| {})
    }

    /// [`VisionTower::encode`] that shows intermediate buffers to `obs(name, buffer, stream)` as they are produced, for
    /// comparison with the reference dumps (the observer must synchronise `stream` before reading). Names: `pos_embed`
    /// and `block_NN` (the fp32 residual stream `[P, 1152]` after the position embedding and after each block), and for
    /// block 0 `b00_norm1_out`, `b00_attn_out` (the output projection, fp16), `b00_norm2_out`, `b00_mlp_out` (fp16).
    pub fn encode_observed(
        &mut self,
        pre: &Preprocessed,
        out: &mut DevBuf,
        st: &Stream,
        obs: &mut dyn FnMut(&str, &DevBuf, &Stream),
    ) -> Result<(), ModelError> {
        let p = pre.n_patches();
        let (gh, gw) = (pre.grid.1, pre.grid.2);
        if p == 0 || p > self.max_patches || gh % 2 != 0 || gw % 2 != 0 || pre.patch_dim != PATCH_IN {
            return Err(ModelError::Request(format!(
                "image of {p} patches ({gh}x{gw}); the encoder takes up to {}",
                self.max_patches
            )));
        }
        let tokens = p / 4;
        let mlp_dim = self.mlp_dim;
        let out_hidden = self.out_hidden;
        if out.bytes() < tokens * out_hidden * 2 {
            return Err(ModelError::Request("output buffer too small for the image's embeddings".into()));
        }
        let (idx, w) = tables::pos_embed_plan(gh, gw);
        self.idx.upload(&idx)?;
        self.w.upload(&w)?;
        self.cs.upload(&tables::rope_cos_sin(gh, gw, ROPE_THETA))?;
        self.xin.upload(&pre.patches)?;

        let Self {
            patch_w,
            patch_b,
            pos_table,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc2,
            xin,
            x,
            h,
            q,
            k,
            v,
            att,
            tmp,
            mlp,
            mout,
            idx,
            w,
            cs,
            pws,
            ..
        } = self;
        // patch embedding (a GEMM over the 1536-wide patches) and the position embedding, in the fp32 stream
        vis::gemm_f16(xin, patch_w, x, p, PATCH_IN, HIDDEN, st)?;
        vis::pos_add(x, Some(patch_b), pos_table, idx, w, p, HIDDEN, st)?;
        obs("pos_embed", x, st);
        for (bi, b) in blocks.iter().enumerate() {
            vis::layernorm(x, true, &b.norm1_w, &b.norm1_b, h, p, HIDDEN, LN_EPS, st)?;
            if bi == 0 {
                obs("b00_norm1_out", h, st);
            }
            b.q.forward_f16(h, q, p, pws, st)?;
            b.k.forward_f16(h, k, p, pws, st)?;
            b.v.forward_f16(h, v, p, pws, st)?;
            vis::rope2d(q, k, cs, p, HEADS, st)?;
            vis::attention(q, k, v, att, p, HEADS, st)?;
            b.proj.forward_f16(att, tmp, p, pws, st)?;
            if bi == 0 {
                obs("b00_attn_out", tmp, st);
            }
            vis::add_f16(x, tmp, p * HIDDEN, st)?;
            vis::layernorm(x, true, &b.norm2_w, &b.norm2_b, h, p, HIDDEN, LN_EPS, st)?;
            if bi == 0 {
                obs("b00_norm2_out", h, st);
            }
            b.fc1.forward_f16(h, mlp, p, pws, st)?;
            vis::gelu_tanh(mlp, p * mlp_dim, st)?;
            b.fc2.forward_f16(mlp, tmp, p, pws, st)?;
            if bi == 0 {
                obs("b00_mlp_out", tmp, st);
            }
            vis::add_f16(x, tmp, p * HIDDEN, st)?;
            obs(&format!("block_{bi:02}"), x, st);
        }
        // merger: LayerNorm per patch, then 4 consecutive patches (one 2x2 block) are one 4608-wide row
        vis::layernorm(x, true, merger_norm_w, merger_norm_b, h, p, HIDDEN, LN_EPS, st)?;
        merger_fc1.forward_f16(h, mlp, tokens, pws, st)?;
        vis::gelu_tanh(mlp, tokens * MERGE_IN, st)?;
        merger_fc2.forward_f32(mlp, mout, tokens, pws, st)?;
        vis::f32_to_bf16(mout, out, tokens * out_hidden, st)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gb_exl3::checkpoint::{Checkpoint, Group};

    /// A tower linear stored at a half-integer width (odd k2) is refused when the tower is loaded, by its name and width, before anything
    /// is read or allocated: the tower's EXL3 linears run the whole-width prefill path only.
    #[test]
    fn a_half_width_tower_linear_is_refused_at_load_by_name_and_width() {
        let name = "model.visual.blocks.0.attn.q_proj";
        let mut ck = Checkpoint::default();
        let g = Group {
            prefix: name.into(),
            bits: gb_exl3::Bits::from_twice(5).unwrap(),
            codebook: gb_exl3::Codebook::Mul1,
            k: HIDDEN,
            n: HIDDEN,
            in_scales: "suh",
            out_scales: "svh",
            bias: false,
            files: vec!["model.safetensors".into()],
            bytes: 0,
        };
        ck.groups.insert(name.into(), g);
        let pack = Pack { ck };
        let mut ctx = LoadCtx::new(crate::loadctx::LoadMode::Serial);
        let mut bytes = 0usize;
        let msg = lin(&mut ctx, &pack, name, HIDDEN, HIDDEN, &mut bytes).err().expect("k2 = 5 must be refused").to_string();
        assert!(msg.contains(&format!("vision {name}: an EXL3 tensor at 2.5 bits per weight")), "{msg}");
        assert!(msg.contains("k2 = 5") && msg.contains("the Qwen dense vision tower") && msg.contains("(2 or 3 bits)"), "{msg}");
        assert_eq!(bytes, 0);
    }

    /// A dense Qwen3.8 config at a 2560-wide merger (the Qwen4-MoE / Flash-Next language width) is accepted, 5120 stays the
    /// default, and a config whose width or DeepStack injection the encoder does not implement is refused by name.
    #[test]
    fn the_tower_config_check_takes_the_language_models_output_width() {
        let cfg = |out: usize, deepstack: bool| {
            serde_json::json!({
                "vision_config": {
                    "depth": DEPTH, "hidden_size": HIDDEN, "num_heads": HEADS, "patch_size": 16,
                    "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": POS_TABLE,
                    "out_hidden_size": out, "deepstack_visual_indexes": if deepstack { serde_json::json!([5, 11]) } else { serde_json::json!([]) }
                }
            })
            .to_string()
        };
        check_config(&cfg(OUT_HIDDEN, false)).unwrap();
        check_config_with_out_hidden(&cfg(2560, false), 2560).unwrap();
        let e = check_config_with_out_hidden(&cfg(OUT_HIDDEN, false), 2560).unwrap_err().to_string();
        assert!(e.contains("vision_config.out_hidden_size is 5120") && e.contains("written for 2560"), "{e}");
        let e = check_config_with_out_hidden(&cfg(2560, true), 2560).unwrap_err().to_string();
        assert!(e.contains("DeepStack"), "{e}");
    }

    /// The unquantized-loading helpers ([`dense_or_exl3`], [`load_qkv`]) read a real F16/BF16 checkpoint, so these run on a device.
    /// No `rexl3_no_cuda` attribute: the stub build compiles them and they skip themselves.
    mod dense_and_fused_qkv {
        use super::super::*;
        use crate::loadctx::LoadMode;
        use serde_json::{json, Value};
        use std::path::PathBuf;

        const P: &str = "model.visual.blocks.0.";

        struct Tensor {
            name: String,
            dtype: &'static str,
            shape: Vec<usize>,
            data: Vec<u8>,
        }

        fn half(name: String, dtype: &'static str, shape: &[usize], bits: u16) -> Tensor {
            let n: usize = shape.iter().product();
            Tensor { name, dtype, shape: shape.to_vec(), data: std::iter::repeat_n(bits, n).flat_map(u16::to_le_bytes).collect() }
        }

        /// One tensor of `parts.len()` contiguous blocks of `per_part` values, block `i` filled with `parts[i]` (the fused-QKV
        /// layout), 1-D: `[3 * per_part]` (a fused bias).
        fn split(name: String, dtype: &'static str, per_part: usize, parts: [u16; 3]) -> Tensor {
            let data = parts.iter().flat_map(|&b| std::iter::repeat_n(b, per_part)).flat_map(u16::to_le_bytes).collect();
            Tensor { name, dtype, shape: vec![3 * per_part], data }
        }

        /// [`split`] as the fused weight `[3 * rows_per_part, k]`: each part's `rows_per_part` rows of `k` values.
        fn split_rows(name: String, dtype: &'static str, rows_per_part: usize, k: usize, parts: [u16; 3]) -> Tensor {
            Tensor { shape: vec![3 * rows_per_part, k], ..split(name, dtype, rows_per_part * k, parts) }
        }

        fn safetensors(tensors: &[Tensor]) -> Vec<u8> {
            let mut header = serde_json::Map::new();
            let mut data: Vec<u8> = Vec::new();
            for t in tensors {
                let lo = data.len();
                data.extend_from_slice(&t.data);
                header.insert(t.name.clone(), json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [lo, data.len()]}));
            }
            let h = serde_json::to_vec(&Value::Object(header)).unwrap();
            let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
            bytes.extend(h);
            bytes.extend(data);
            bytes
        }

        fn pack(tag: &str, tensors: &[Tensor]) -> (PathBuf, Pack) {
            let dir = std::env::temp_dir().join(format!("rexl3-vision-dense-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("model.safetensors"), safetensors(tensors)).unwrap();
            let pack = Pack::open(&dir).unwrap();
            (dir, pack)
        }

        fn gpu() -> bool {
            let ok = gb_cuda::device_available();
            if !ok {
                eprintln!("skipping: no CUDA device");
            }
            ok
        }

        fn bits_of(l: &VisionLinear) -> (Vec<u16>, Option<Vec<u16>>, usize, usize) {
            match l {
                VisionLinear::Dense { w, b, k, n } => {
                    (w.to_vec::<u16>().expect("d2h"), b.as_ref().map(|b| b.to_vec::<u16>().expect("d2h")), *k, *n)
                }
                VisionLinear::Exl3(_) => panic!("an unquantized tensor loaded as EXL3"),
            }
        }

        /// `got` is `len` copies of `want`. Compared word by word, so a mismatch reports one word and not a whole buffer.
        fn uniform(got: &[u16], len: usize, want: u16, what: &str) {
            assert_eq!(got.len(), len, "{what}: {} words, want {len}", got.len());
            if let Some((i, &g)) = got.iter().enumerate().find(|(_, &g)| g != want) {
                panic!("{what}: word {i} is {g:#06x}, want {want:#06x} in all {len} words");
            }
        }

        /// The fp16 word a bf16 checkpoint word is narrowed to (the loader's own conversion: bf16 is the high half of an f32).
        fn f16_of(bf16: u16) -> u16 {
            gb_exl3::f16::f64_to_f16(f32::from_bits((bf16 as u32) << 16) as f64)
        }

        /// A fused unquantized `qkv.weight` `[3 * HIDDEN, HIDDEN]` + `qkv.bias` `[3 * HIDDEN]` is split into Q, K and V in that
        /// order, each a dense `HIDDEN x HIDDEN` linear with its own bias rows, and the loaded bytes are counted.
        #[test]
        fn a_fused_bf16_qkv_splits_into_q_k_v_in_row_order() {
            if !gpu() {
                return;
            }
            let (w, b) = ([0x3f80u16, 0x4000, 0x4040], [0x3f00u16, 0x3f40, 0x3f60]);
            let dir = pack(
                "fused",
                &[
                    split_rows(format!("{P}attn.qkv.weight"), "BF16", HIDDEN, HIDDEN, w),
                    split(format!("{P}attn.qkv.bias"), "BF16", HIDDEN, b),
                ],
            );
            let (dir, pack) = dir;
            let mut ctx = LoadCtx::new(LoadMode::Serial);
            let mut bytes = 0usize;
            let (q, k, v) = load_qkv(&mut ctx, &pack, P, &mut bytes).unwrap();
            ctx.finish().unwrap();
            for (part, want_w, want_b) in
                [(q, f16_of(w[0]), f16_of(b[0])), (k, f16_of(w[1]), f16_of(b[1])), (v, f16_of(w[2]), f16_of(b[2]))]
            {
                let (got_w, got_b, kk, nn) = bits_of(&part);
                assert_eq!((kk, nn), (HIDDEN, HIDDEN));
                uniform(&got_w, HIDDEN * HIDDEN, want_w, "the fused weight split is contiguous [Q, K, V]");
                uniform(&got_b.expect("the fused bias is split with the weight"), HIDDEN, want_b, "the fused bias rows");
            }
            // every split linear's weight and bias is charged: 3 x HIDDEN^2 x 2 B + 3 x HIDDEN x 2 B
            assert_eq!(bytes, 3 * HIDDEN * HIDDEN * 2 + 3 * HIDDEN * 2);
            std::fs::remove_dir_all(dir).unwrap();
        }

        /// Separate unquantized `q_proj` / `k_proj` / `v_proj` tensors are read as they are, even when a fused tensor sits beside
        /// them: the split path is only for a tower that stores the fused layout.
        #[test]
        fn separate_q_proj_k_proj_v_proj_win_over_a_fused_tensor() {
            if !gpu() {
                return;
            }
            let (q_bits, k_bits, v_bits) = (0x3f80u16, 0x4000, 0x4040);
            let dir = pack(
                "separate",
                &[
                    half(format!("{P}attn.q_proj.weight"), "F16", &[HIDDEN, HIDDEN], q_bits),
                    half(format!("{P}attn.k_proj.weight"), "F16", &[HIDDEN, HIDDEN], k_bits),
                    half(format!("{P}attn.v_proj.weight"), "F16", &[HIDDEN, HIDDEN], v_bits),
                    split_rows(format!("{P}attn.qkv.weight"), "F16", HIDDEN, HIDDEN, [0x7c00; 3]),
                ],
            );
            let (dir, pack) = dir;
            let mut ctx = LoadCtx::new(LoadMode::Serial);
            let mut bytes = 0usize;
            let (q, k, v) = load_qkv(&mut ctx, &pack, P, &mut bytes).unwrap();
            ctx.finish().unwrap();
            for (part, want) in [(q, q_bits), (k, k_bits), (v, v_bits)] {
                let (got_w, got_b, _, _) = bits_of(&part);
                uniform(&got_w, HIDDEN * HIDDEN, want, "the separate projection, not the fused tensor");
                assert_eq!(got_b, None, "no bias tensor beside the separate projections");
            }
            assert_eq!(bytes, 3 * HIDDEN * HIDDEN * 2);
            std::fs::remove_dir_all(dir).unwrap();
        }

        /// A BF16 tower linear is narrowed to F16 on load, bias included; an F16 one is taken as stored; a linear with no bias
        /// tensor loads with no bias.
        #[test]
        fn bf16_and_f16_dense_linears_load_with_their_bias() {
            if !gpu() {
                return;
            }
            let dir = pack(
                "dense",
                &[
                    // bf16 1.0 -> f16 0x3c00, bf16 0.5 -> f16 0x3800
                    half(format!("{P}attn.proj.weight"), "BF16", &[HIDDEN, HIDDEN], 0x3f80),
                    half(format!("{P}attn.proj.bias"), "BF16", &[HIDDEN], 0x3f00),
                    // f16 2.0 stays 0x4000, with no bias at all
                    half(format!("{P}mlp.linear_fc1.weight"), "F16", &[MLP_RAW, HIDDEN], 0x4000),
                ],
            );
            let (dir, pack) = dir;
            let mut ctx = LoadCtx::new(LoadMode::Serial);
            let mut bytes = 0usize;
            let proj = dense_or_exl3(&mut ctx, &pack, &format!("{P}attn.proj"), HIDDEN, HIDDEN, &mut bytes).unwrap();
            let fc1 = dense_or_exl3(&mut ctx, &pack, &format!("{P}mlp.linear_fc1"), HIDDEN, MLP_RAW, &mut bytes).unwrap();
            ctx.finish().unwrap();
            let (w, b, k, n) = bits_of(&proj);
            assert_eq!((k, n), (HIDDEN, HIDDEN));
            uniform(&w, HIDDEN * HIDDEN, f16_of(0x3f80), "bf16 is narrowed to f16 bit-exactly");
            uniform(&b.expect("the bf16 bias"), HIDDEN, f16_of(0x3f00), "the bf16 bias is narrowed too");
            let (w, b, k, n) = bits_of(&fc1);
            assert_eq!((k, n), (HIDDEN, MLP_RAW), "the unpadded 4304-wide MLP is the unquantized tower's");
            uniform(&w, MLP_RAW * HIDDEN, 0x4000, "an f16 tensor is taken as stored");
            assert_eq!(b, None);
            assert_eq!(bytes, HIDDEN * HIDDEN * 2 + HIDDEN * 2 + MLP_RAW * HIDDEN * 2);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
