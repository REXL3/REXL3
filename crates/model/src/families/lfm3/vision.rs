//! LFM3-VL-2B's vision tower (`model.vision_tower.*`, 132 plain BF16 tensors) and multimodal projector
//! (`model.multi_modal_projector.*`, 6 plain BF16 tensors) as the family's image encoder.
//!
//! **Contract.** `docs/models/lfm3/INTERFACES.md` §2.2 (geometry), §3.5 (the 138 tensors, all plain BF16, never
//! quantized), §6.7 (the forward math). The reference is `modeling_lfm3_vl.py` under
//! `subagent_hf_lfm3_audit/lfm3_vl_2b/` (line numbers below are that file):
//!
//! * **Patchify** (`image_processing_lfm3_vl.py:161-190`): `pixel_values` is `[rows, 1536]` in merge-block-major
//!   order (block row, block column, row in block, column in block), inner order (channel, temporal, row, column),
//!   `patch_size = 16`, `temporal_patch_size = 2`, `merge_size = 2`; one frame (a still image) is repeated over the
//!   temporal axis; normalisation is `(x / 255 - 0.5) / 0.5` in float32 (`processor_config.json`).
//! * **Patchifier + top norm** (`:498-499`): `patchifier = Linear(1536, 1024, bias=False)`, then
//!   `embedding_norm = Lfm3VlRMSNorm(1024, eps=1e-5)` (raw gamma, `:64-69`).
//! * **14 layers** (`layer_types` at `:96` of `INTERFACES.md` §2.2; `config.rs` `VISION_LAYER_TYPES`):
//!   - 8 `conv` layers `[0,1,3,5,7,9,11,13]` (`Lfm3VlVisionConv2d`, `:308-351`): `in_proj 1024 -> 3072`
//!     (`chunk(3, dim=-1)` = `B, C, x`), `gated = B * x`, unshuffle the 2x2 merge blocks to the raster patch grid,
//!     depthwise 3x3 conv with padding 1 (`spatial_conv [1024, 1, 3, 3]`, 1024 groups, no bias), shuffle back,
//!     `out_proj(1024 -> 1024)` of `C * conv_out`.
//!   - 6 `full_attention` layers `[2,4,6,8,10,12]` (`Lfm3VlVisionAttention`, `:195-305`): `q_proj 1024 -> 1024`,
//!     `k_proj`/`v_proj` `1024 -> 512`; `q_layernorm`/`k_layernorm` RMSNorm(64, eps=1e-5, raw gamma) per head;
//!     axial 2D RoPE over the whole 64 dims (16 freqs per axis, `theta = 1e6`, pairs `d` and `d ^ 32`,
//!     `:86-155`); per-frame bidirectional GQA 16Q/8KV, `scale = 64^-0.5 = 0.125`; `out_proj 1024 -> 1024`.
//!     **No head gate** (unlike the text trunk) and no biases.
//!   - Every layer is **pre-norm only** (`Lfm3VlVisionLayer`, `:354-386`):
//!     `h = h + operator(operator_norm(h))`, then `h = h + feed_forward(ffn_norm(h))`, where `feed_forward` is
//!     SwiGLU `w2(silu(w1(x)) * w3(x))` (`Lfm3VlMLP`, `:75-83`), 1024 -> 2560 -> 1024, no biases. There is **no**
//!     post sandwich norm (the text trunk's `use_sandwich_norm` does not exist on the vision tower).
//! * **Projector** (`Lfm3VlMultiModalProjector`, `:515-537`): `LayerNorm(1024, eps=1e-6, weight + bias)` ->
//!   `reshape(-1, 4096)` (every 4 consecutive rows of the merge-block-major stream become one row; in flat
//!   memory that is the same buffer) -> `linear_1 [4096, 4096] + bias` -> exact GELU -> `linear_2 [2048, 4096] + bias`.
//!   The output row order is the merge order of the input rows: row `k` is the projector of tower rows
//!   `4k .. 4k + 4`.
//!
//! **Plain BF16 only.** Every linear is cuBLAS-class BF16 GEMM with fp32 accumulation
//! (`gb_cuda::mla_gated::bf16_linear`); the vision tensors are never EXL3-quantized or decoded
//! (`INTERFACES.md` §3.5 "Never quantize vision or projector in this bring-up"). The two linears with a bias
//! (projector `linear_1`, `linear_2`) add the bias in BF16 on the device (`gb_cuda::glue::copy_rows` of the bias
//! row followed by `gb_cuda::glue::add`, an fp32 add and one BF16 rounding, within a BF16 ulp of `nn.Linear` in
//! BF16).
//!
//! **What runs where.** The device path ([`Lfm3VisionTower::encode_batch`]) runs every step on the GPU: the
//! linears are `gb_cuda::mla_gated::bf16_linear` (cuBLAS tensor cores for `rows > 4`), the tower operators are
//! the `lfm3_ops` kernels (`vision_conv2d`, `vision_qk_axial_rope`, `vision_bidir_attn`, `rmsnorm`,
//! `layernorm_gelu`), and the residual add and SwiGLU are `gb_cuda::glue::add` / `gb_cuda::glue::swiglu`. The
//! projector's bias is tiled with `gb_cuda::glue::copy_rows` and added with `gb_cuda::glue::add` (fp32 add then
//! one BF16 rounding, within a BF16 ulp of the host reference's fp32-accumulate-then-add-bias). No host
//! round-trip happens inside the 14-layer loop or the projector. [`forward_cpu`] is the pure-Rust reference:
//! it calls the kernels' own host mirrors (`gb_cuda::lfm3_ops::cpu`) for every non-GEMM op, so it is bit-exact to
//! the device path on those ops and differs only by the GEMM accumulation order (a BF16 ulp).
//!
//! **Preprocessing.** [`Lfm3VisionPreprocessing`] is `gb_vision::Preprocessing` with LFM3-VL-2B's parameters under
//! its own family id, and [`patchify_rgb`] / [`patchify_rgb_frames`] turn RGB bytes into the exact
//! `[rows, 1536]` BF16 patch tensor. Through the engine's `gb_vision::Preprocessed` seam the tower reads
//! `Preprocessed.patches` (FP16 bits from the shared block-major layout) and rounds them to BF16.

use super::config::{Lfm3Config, PROJECTOR_HIDDEN_SIZE, PROJECTOR_LAYER_NORM_EPS};
use super::weights::{Lfm3Weights, Loc};
use crate::error::ModelError;
use crate::serve::{EncodedImage, FeatureBudget, ImageEncoder, LeasedFeatures};
use gb_cuda::glue;
use gb_cuda::lfm3_ops::{self, cpu as lops};
use gb_cuda::mla_gated;
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_vision::layout;
use std::collections::BTreeMap;
use std::sync::Arc;

pub use super::config::{
    VISION_CONV_KERNEL_SIZE, VISION_HEADS, VISION_HEAD_DIM, VISION_HIDDEN, VISION_INTERMEDIATE, VISION_IN_CHANNELS,
    VISION_KV_HEADS, VISION_LAYER_TYPES, VISION_NORM_EPS, VISION_PATCH_SIZE, VISION_ROPE_THETA, VISION_SPATIAL_MERGE_SIZE,
    VISION_TEMPORAL_PATCH_SIZE,
};

/// Width of one output feature row: the language model's hidden size (`text_config.hidden_size`).
pub const OUT_HIDDEN: usize = super::config::HIDDEN;
/// Patches folded per axis into one language token (`spatial_merge_size`, `downsample_factor`).
pub const MERGE: usize = VISION_SPATIAL_MERGE_SIZE;
/// Elements of one patch vector: `in_channels * temporal_patch_size * patch_size^2` (1536).
pub const PATCH_DIM: usize = VISION_IN_CHANNELS * VISION_TEMPORAL_PATCH_SIZE * VISION_PATCH_SIZE * VISION_PATCH_SIZE;
/// Width of one vision query row: `heads * head_dim` (1024).
pub const Q_DIM: usize = VISION_HEADS * VISION_HEAD_DIM;
/// Width of one vision K/V row: `kv_heads * head_dim` (512).
pub const KV_DIM: usize = VISION_KV_HEADS * VISION_HEAD_DIM;
/// The projector's input width after the 2x2 merge: `hidden * merge^2` (4096).
pub const PROJECTOR_IN: usize = VISION_HIDDEN * MERGE * MERGE;
/// `head_dim^-0.5` for `head_dim = 64`: exactly 1/8.
pub const ATTENTION_SCALE: f32 = 0.125;
/// Pixels per side of one language token: `patch_size * spatial_merge_size` (32).
pub const FACTOR: usize = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE_SIZE;
/// Pixels per side the preprocessor resizes to (the `smart_resize` factor `patch_size * merge_size`).
pub const PREPROCESS_FACTOR: usize = FACTOR;
/// `image_processor.size.shortest_edge` (`processor_config.json`).
pub const MIN_PIXELS: usize = 65_536;
/// `image_processor.size.longest_edge` (`processor_config.json`).
pub const MAX_PIXELS: usize = 16_777_216;
/// `image_processor.image_mean` / `image_std`: 0.5 for every channel.
pub const IMAGE_MEAN: f32 = 0.5;
/// See [`IMAGE_MEAN`].
pub const IMAGE_STD: f32 = 0.5;

// ----------------------------------------------------------------------------------------------------------- geometry

/// Which operator a vision layer runs (`vision_config.layer_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionLayerKind {
    /// Gated depthwise 3x3 convolution over the patch grid (`Lfm3VlVisionConv2d`).
    Conv,
    /// Per-frame bidirectional GQA with axial 2D RoPE (`Lfm3VlVisionAttention`).
    FullAttention,
}

/// Everything the tower and projector are shaped by. Read from the pack's `vision_config` /
/// projector fields ([`VisionGeometry::from_config`]); all values are pinned by `config.rs`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionGeometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    pub merge_size: usize,
    pub conv_kernel_size: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub layer_types: Vec<VisionLayerKind>,
    pub projector_hidden: usize,
    pub projector_ln_eps: f32,
    pub out_hidden: usize,
}

impl VisionGeometry {
    /// LFM3-VL-2B (`INTERFACES.md` §2.2): 14 layers `conv, conv, full_attention, ...`, hidden 1024, inter 2560,
    /// 16Q/8KV of 64, patch 16, temporal 2, merge 2, 3x3 conv, eps 1e-5, theta 1e6; projector 4096 -> 2048, eps 1e-6.
    pub fn lfm3_vl_2b() -> Self {
        Self {
            hidden: VISION_HIDDEN,
            intermediate: VISION_INTERMEDIATE,
            heads: VISION_HEADS,
            kv_heads: VISION_KV_HEADS,
            head_dim: VISION_HEAD_DIM,
            patch_size: VISION_PATCH_SIZE,
            temporal_patch_size: VISION_TEMPORAL_PATCH_SIZE,
            in_channels: VISION_IN_CHANNELS,
            merge_size: VISION_SPATIAL_MERGE_SIZE,
            conv_kernel_size: VISION_CONV_KERNEL_SIZE,
            norm_eps: VISION_NORM_EPS as f32,
            rope_theta: VISION_ROPE_THETA as f32,
            layer_types: VISION_LAYER_TYPES
                .iter()
                .map(|t| match *t {
                    "conv" => VisionLayerKind::Conv,
                    "full_attention" => VisionLayerKind::FullAttention,
                    other => panic!("VISION_LAYER_TYPES holds {other}"),
                })
                .collect(),
            projector_hidden: PROJECTOR_HIDDEN_SIZE,
            projector_ln_eps: PROJECTOR_LAYER_NORM_EPS as f32,
            out_hidden: OUT_HIDDEN,
        }
    }

    /// The geometry of a validated VL config (`config.rs` has already compared every field with the recipe; the
    /// checks here name the values the kernels cannot take, so a future vision checkpoint fails by name).
    pub fn from_config(cfg: &Lfm3Config) -> Result<Self, String> {
        let v = cfg.vision.as_ref().ok_or("config.json: no vision_config (this is not an LFM3-VL-2B pack)")?;
        let p = cfg.projector.as_ref().ok_or("config.json: no projector fields (this is not an LFM3-VL-2B pack)")?;
        if v.conv_kernel_size != VISION_CONV_KERNEL_SIZE {
            return Err(format!(
                "vision_config.conv_kernel_size is {}, the vision kernel is a 3x3 depthwise conv",
                v.conv_kernel_size
            ));
        }
        if v.head_dim != VISION_HEAD_DIM {
            return Err(format!("vision_config.head_dim is {}, the axial RoPE kernel is built for 64", v.head_dim));
        }
        if v.spatial_merge_size != MERGE || p.downsample_factor != MERGE {
            return Err(format!(
                "vision spatial_merge_size {} / downsample_factor {}: the projector merge is {MERGE}",
                v.spatial_merge_size, p.downsample_factor
            ));
        }
        if p.hidden_act != "gelu" {
            return Err(format!("projector_hidden_act is `{}`, the projector uses exact gelu", p.hidden_act));
        }
        if !p.bias {
            return Err("projector_bias is false, the projector linears carry a bias".into());
        }
        let mut layer_types = Vec::with_capacity(v.layer_types.len());
        for (i, t) in v.layer_types.iter().enumerate() {
            layer_types.push(match t.as_str() {
                "conv" => VisionLayerKind::Conv,
                "full_attention" => VisionLayerKind::FullAttention,
                other => return Err(format!("vision_config.layer_types[{i}] is `{other}`, not conv / full_attention")),
            });
        }
        Ok(Self {
            hidden: v.hidden,
            intermediate: v.intermediate,
            heads: v.heads,
            kv_heads: v.kv_heads,
            head_dim: v.head_dim,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            in_channels: v.in_channels,
            merge_size: v.spatial_merge_size,
            conv_kernel_size: v.conv_kernel_size,
            norm_eps: v.norm_eps as f32,
            rope_theta: v.rope_theta as f32,
            layer_types,
            projector_hidden: p.hidden_size,
            projector_ln_eps: p.layer_norm_eps as f32,
            out_hidden: cfg.hidden,
        })
    }

    /// Number of vision layers.
    pub fn layers(&self) -> usize {
        self.layer_types.len()
    }
    /// Elements of one patch vector.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
    /// Width of one query row.
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    /// Width of one K/V row.
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// `heads / kv_heads` (2 for LFM3-VL-2B).
    pub fn kv_groups(&self) -> usize {
        self.heads / self.kv_heads
    }
    /// Patches folded into one language token: `merge_size^2` (4).
    pub fn merge_area(&self) -> usize {
        self.merge_size * self.merge_size
    }
    /// Pixels per side of one language token: `patch_size * merge_size` (32).
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }
    /// `head_dim^-0.5`.
    pub fn attention_scale(&self) -> f32 {
        (self.head_dim as f32).powf(-0.5)
    }
    /// The projector's input width after the merge: `hidden * merge_size^2`.
    pub fn projector_in(&self) -> usize {
        self.hidden * self.merge_area()
    }
}

/// The patch grid of one frame: `height x width` patches (`grid_thw`'s `h, w` for a frame), both multiples of
/// the merge size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameShape {
    pub height: usize,
    pub width: usize,
}

impl FrameShape {
    /// Patches of the frame.
    pub fn patches(&self) -> usize {
        self.height * self.width
    }
}

/// One tower call's token layout: the frames, their row offsets, and every patch's `(h, w)` grid coordinate.
///
/// Tokens are in the merge-block-major order the preprocessor produces (`image_processing_lfm3_vl.py:180-190`)
/// and the kernels consume (`lfm3_ops::cpu::vision_conv2d_host` maps token `tl` to
/// `h = 2 * (tl / 4) / (w / 2) + (tl % 4) / 2`, `w = 2 * (tl / 4) % (w / 2) + tl % 2`):
/// block row, block column, row in block, column in block. `pos_h` / `pos_w` are those `(h, w)` coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionBatch {
    pub frames: Vec<FrameShape>,
    /// Token offset of each frame, `frames.len() + 1` entries.
    pub frame_off: Vec<i32>,
    pub frame_h: Vec<i32>,
    pub frame_w: Vec<i32>,
    pub pos_h: Vec<i32>,
    pub pos_w: Vec<i32>,
    /// Patch rows in the batch.
    pub rows: usize,
    /// Language tokens after the merge: `rows / merge_size^2`.
    pub merged: usize,
}

impl VisionBatch {
    /// Lay out `frames` (each a `height x width` patch grid). Fails by name on an empty batch, a grid that is not
    /// a positive multiple of the merge size, or a row count past `i32`.
    pub fn new(g: &VisionGeometry, frames: &[FrameShape]) -> Result<Self, String> {
        if frames.is_empty() {
            return Err("vision: an image has at least one frame".into());
        }
        let m = g.merge_size;
        let mut frame_off = Vec::with_capacity(frames.len() + 1);
        let mut frame_h = Vec::with_capacity(frames.len());
        let mut frame_w = Vec::with_capacity(frames.len());
        let mut pos_h = Vec::new();
        let mut pos_w = Vec::new();
        let mut rows = 0usize;
        frame_off.push(0i32);
        for (i, f) in frames.iter().enumerate() {
            if f.height == 0 || f.width == 0 || f.height % m != 0 || f.width % m != 0 {
                return Err(format!(
                    "vision: frame {i} patch grid {}x{} is not a positive multiple of the merge size {m}",
                    f.height, f.width
                ));
            }
            let (bh, bw) = (f.height / m, f.width / m);
            pos_h.reserve(f.patches());
            pos_w.reserve(f.patches());
            for blk in 0..bh * bw {
                let (gi, gj) = (blk / bw, blk % bw);
                for a in 0..m {
                    for b in 0..m {
                        pos_h.push((gi * m + a) as i32);
                        pos_w.push((gj * m + b) as i32);
                    }
                }
            }
            rows += f.patches();
            frame_off.push(i32::try_from(rows).map_err(|_| format!("vision: {rows} patch rows exceed i32"))?);
            frame_h.push(f.height as i32);
            frame_w.push(f.width as i32);
        }
        let area = g.merge_area();
        if rows % area != 0 {
            return Err(format!("vision: {rows} patch rows are not a multiple of the merge area {area}"));
        }
        Ok(Self { frames: frames.to_vec(), frame_off, frame_h, frame_w, pos_h, pos_w, rows, merged: rows / area })
    }
}

// -------------------------------------------------------------------------------------------------------- BF16 bits

/// f32 to bf16 bits, round to nearest even (`__float2bfloat16_rn`; the kernels' `f32_to_bf16`).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    lops::f32_to_bf16(x)
}

/// bf16 bits to f32 (exact).
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    lops::bf16_to_f32(b)
}

/// `bf16(a + b)` elementwise: the residual add of `Lfm3VlVisionLayer.forward` (`:384-385`), rounded the way the
/// reference's bf16 tensors round.
pub fn add_bf16(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter().zip(b).map(|(&x, &y)| f32_to_bf16(bf16_to_f32(x) + bf16_to_f32(y))).collect()
}

/// `a[i] = bf16(a[i] + b[i])` in place.
pub fn add_bf16_in_place(a: &mut [u16], b: &[u16]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x = f32_to_bf16(bf16_to_f32(*x) + bf16_to_f32(y));
    }
}

/// `bf16(silu(bf16(g)) * u)` elementwise: the SwiGLU activation of `Lfm3VlMLP.forward` (`:82-83`), where
/// `F.silu` on a bf16 tensor returns bf16 and the product is rounded to bf16.
pub fn silu_mul_bf16(g: &[u16], u: &[u16]) -> Vec<u16> {
    g.iter()
        .zip(u)
        .map(|(&gb, &ub)| {
            let x = bf16_to_f32(gb);
            let silu = bf16_to_f32(f32_to_bf16(x / (1.0 + (-x).exp())));
            f32_to_bf16(silu * bf16_to_f32(ub))
        })
        .collect()
}

/// The projection `y[r][j] = sum_i x[r][i] * w[j][i]` with fp32 accumulation and one bf16 rounding (bias added in
/// fp32 before the rounding), over BF16 bits: the CPU stand-in for `gb_cuda::mla_gated::bf16_linear` (the GEMM's
/// tile order differs, so the two agree to a bf16 ulp, not bit for bit).
pub fn linear_bf16_cpu(x: &[u16], rows: usize, k: usize, w: &[u16], n: usize, bias: Option<&[u16]>) -> Vec<u16> {
    assert_eq!(x.len(), rows * k, "x is [rows, k] bf16");
    assert_eq!(w.len(), n * k, "w is [n, k] bf16");
    let xf: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
    let wf: Vec<f32> = w.iter().map(|&b| bf16_to_f32(b)).collect();
    let bf: Option<Vec<f32>> = bias.map(|b| b.iter().map(|&v| bf16_to_f32(v)).collect());
    let mut out = vec![0u16; rows * n];
    for r in 0..rows {
        let xr = &xf[r * k..(r + 1) * k];
        for j in 0..n {
            let wr = &wf[j * k..(j + 1) * k];
            let mut acc = 0f32;
            for i in 0..k {
                acc += xr[i] * wr[i];
            }
            if let Some(b) = &bf {
                acc += b[j];
            }
            out[r * n + j] = f32_to_bf16(acc);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------- weights (host)

/// One vision-layer operator's plain BF16 tensors (bf16 bits, source `[out, in]` layout).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VisionOpHost {
    Conv {
        /// `layers.L.conv.in_proj.weight` `[3 * hidden, hidden]`.
        in_proj: Vec<u16>,
        /// `layers.L.conv.spatial_conv.weight` `[hidden, 1, 3, 3]` (flattened `[hidden, 3, 3]`).
        spatial_conv: Vec<u16>,
        /// `layers.L.conv.out_proj.weight` `[hidden, hidden]`.
        out_proj: Vec<u16>,
    },
    Attn {
        /// `layers.L.self_attn.q_proj.weight` `[q_dim, hidden]`.
        q_proj: Vec<u16>,
        /// `layers.L.self_attn.k_proj.weight` `[kv_dim, hidden]`.
        k_proj: Vec<u16>,
        /// `layers.L.self_attn.v_proj.weight` `[kv_dim, hidden]`.
        v_proj: Vec<u16>,
        /// `layers.L.self_attn.out_proj.weight` `[hidden, q_dim]`.
        out_proj: Vec<u16>,
        /// `layers.L.self_attn.q_layernorm.weight` `[head_dim]` (raw gamma).
        q_layernorm: Vec<u16>,
        /// `layers.L.self_attn.k_layernorm.weight` `[head_dim]` (raw gamma).
        k_layernorm: Vec<u16>,
    },
}

/// One vision layer's plain BF16 tensors: two pre-norms, the SwiGLU FFN and the operator. No post norms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionLayerHost {
    /// `layers.L.operator_norm.weight` `[hidden]`.
    pub operator_norm: Vec<u16>,
    /// `layers.L.ffn_norm.weight` `[hidden]`.
    pub ffn_norm: Vec<u16>,
    /// `layers.L.feed_forward.w1.weight` `[intermediate, hidden]`.
    pub w1: Vec<u16>,
    /// `layers.L.feed_forward.w2.weight` `[hidden, intermediate]`.
    pub w2: Vec<u16>,
    /// `layers.L.feed_forward.w3.weight` `[intermediate, hidden]`.
    pub w3: Vec<u16>,
    pub op: VisionOpHost,
}

/// The multimodal projector's six plain BF16 tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectorHost {
    /// `layer_norm.weight` `[hidden]`.
    pub layer_norm_weight: Vec<u16>,
    /// `layer_norm.bias` `[hidden]`.
    pub layer_norm_bias: Vec<u16>,
    /// `linear_1.weight` `[projector_hidden, hidden * 4]`.
    pub linear_1_weight: Vec<u16>,
    /// `linear_1.bias` `[projector_hidden]`.
    pub linear_1_bias: Vec<u16>,
    /// `linear_2.weight` `[out_hidden, projector_hidden]`.
    pub linear_2_weight: Vec<u16>,
    /// `linear_2.bias` `[out_hidden]`.
    pub linear_2_bias: Vec<u16>,
}

/// The tower's and projector's 138 plain BF16 tensors on the host (bf16 bits), for [`forward_cpu`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionHostWeights {
    /// `patchifier.weight` `[hidden, patch_dim]`.
    pub patchifier: Vec<u16>,
    /// `embedding_norm.weight` `[hidden]`.
    pub embedding_norm: Vec<u16>,
    pub layers: Vec<VisionLayerHost>,
    pub projector: ProjectorHost,
}

/// One tensor of the vision tower / projector: its name relative to the module prefix and its source shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionTensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

/// The 132 `model.vision_tower.*` tensors (`INTERFACES.md` §3.5), in the order the loader reads them.
///
/// Per layer: `operator_norm`, `ffn_norm`, `feed_forward.{w1,w2,w3}`, then the operator's (`conv.{in_proj,
/// spatial_conv,out_proj}` or `self_attn.{q_proj,k_proj,v_proj,out_proj,q_layernorm,k_layernorm}`).
pub fn tower_tensor_specs(g: &VisionGeometry) -> Vec<VisionTensorSpec> {
    let mut v = vec![
        VisionTensorSpec { name: "patchifier.weight".into(), shape: vec![g.hidden, g.patch_dim()] },
        VisionTensorSpec { name: "embedding_norm.weight".into(), shape: vec![g.hidden] },
    ];
    for (l, kind) in g.layer_types.iter().enumerate() {
        let p = format!("layers.{l}");
        v.push(VisionTensorSpec { name: format!("{p}.operator_norm.weight"), shape: vec![g.hidden] });
        v.push(VisionTensorSpec { name: format!("{p}.ffn_norm.weight"), shape: vec![g.hidden] });
        v.push(VisionTensorSpec { name: format!("{p}.feed_forward.w1.weight"), shape: vec![g.intermediate, g.hidden] });
        v.push(VisionTensorSpec { name: format!("{p}.feed_forward.w2.weight"), shape: vec![g.hidden, g.intermediate] });
        v.push(VisionTensorSpec { name: format!("{p}.feed_forward.w3.weight"), shape: vec![g.intermediate, g.hidden] });
        match kind {
            VisionLayerKind::Conv => {
                v.push(VisionTensorSpec { name: format!("{p}.conv.in_proj.weight"), shape: vec![3 * g.hidden, g.hidden] });
                v.push(VisionTensorSpec {
                    name: format!("{p}.conv.spatial_conv.weight"),
                    shape: vec![g.hidden, 1, g.conv_kernel_size, g.conv_kernel_size],
                });
                v.push(VisionTensorSpec { name: format!("{p}.conv.out_proj.weight"), shape: vec![g.hidden, g.hidden] });
            }
            VisionLayerKind::FullAttention => {
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.q_proj.weight"), shape: vec![g.q_dim(), g.hidden] });
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.k_proj.weight"), shape: vec![g.kv_dim(), g.hidden] });
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.v_proj.weight"), shape: vec![g.kv_dim(), g.hidden] });
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.out_proj.weight"), shape: vec![g.hidden, g.q_dim()] });
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.q_layernorm.weight"), shape: vec![g.head_dim] });
                v.push(VisionTensorSpec { name: format!("{p}.self_attn.k_layernorm.weight"), shape: vec![g.head_dim] });
            }
        }
    }
    v
}

/// The 6 `model.multi_modal_projector.*` tensors (`INTERFACES.md` §3.5).
pub fn projector_tensor_specs(g: &VisionGeometry) -> Vec<VisionTensorSpec> {
    vec![
        VisionTensorSpec { name: "layer_norm.weight".into(), shape: vec![g.hidden] },
        VisionTensorSpec { name: "layer_norm.bias".into(), shape: vec![g.hidden] },
        VisionTensorSpec { name: "linear_1.weight".into(), shape: vec![g.projector_hidden, g.projector_in()] },
        VisionTensorSpec { name: "linear_1.bias".into(), shape: vec![g.projector_hidden] },
        VisionTensorSpec { name: "linear_2.weight".into(), shape: vec![g.out_hidden, g.projector_hidden] },
        VisionTensorSpec { name: "linear_2.bias".into(), shape: vec![g.out_hidden] },
    ]
}

/// Read one plain BF16 tensor through its pack location, refusing a dtype or shape that is not the recipe's.
fn read_bf16(loc: &Loc<'_>, want: &[usize]) -> Result<Vec<u16>, String> {
    let row = loc.row;
    if row.dtype != "BF16" {
        return Err(format!("{}: dtype {} (the vision tower and projector are plain BF16)", loc.name(), row.dtype));
    }
    if row.shape != want {
        return Err(format!("{}: shape {:?}, the recipe wants {want:?}", loc.name(), row.shape));
    }
    let bytes = loc.read()?;
    let elems: usize = want.iter().product();
    if bytes.len() != elems * 2 {
        return Err(format!("{}: {} bytes for {elems} BF16 values", loc.name(), bytes.len()));
    }
    Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

impl VisionHostWeights {
    /// Read the tower's 132 and the projector's 6 tensors of a validated VL pack into host BF16 bits.
    pub fn load(g: &VisionGeometry, w: &Lfm3Weights) -> Result<Self, String> {
        let mut m = BTreeMap::new();
        for s in tower_tensor_specs(g) {
            m.insert(s.name.clone(), read_bf16(&w.vision(&s.name)?, &s.shape)?);
        }
        let proj_in = g.projector_in();
        let mut take = |n: &str| -> Result<Vec<u16>, String> {
            m.remove(n).ok_or_else(|| format!("model.vision_tower.{n}: missing from the recipe"))
        };
        let patchifier = take("patchifier.weight")?;
        let embedding_norm = take("embedding_norm.weight")?;
        let mut layers = Vec::with_capacity(g.layers());
        for (l, kind) in g.layer_types.iter().enumerate() {
            let operator_norm = take(&format!("layers.{l}.operator_norm.weight"))?;
            let ffn_norm = take(&format!("layers.{l}.ffn_norm.weight"))?;
            let w1 = take(&format!("layers.{l}.feed_forward.w1.weight"))?;
            let w2 = take(&format!("layers.{l}.feed_forward.w2.weight"))?;
            let w3 = take(&format!("layers.{l}.feed_forward.w3.weight"))?;
            let op = match kind {
                VisionLayerKind::Conv => VisionOpHost::Conv {
                    in_proj: take(&format!("layers.{l}.conv.in_proj.weight"))?,
                    spatial_conv: take(&format!("layers.{l}.conv.spatial_conv.weight"))?,
                    out_proj: take(&format!("layers.{l}.conv.out_proj.weight"))?,
                },
                VisionLayerKind::FullAttention => VisionOpHost::Attn {
                    q_proj: take(&format!("layers.{l}.self_attn.q_proj.weight"))?,
                    k_proj: take(&format!("layers.{l}.self_attn.k_proj.weight"))?,
                    v_proj: take(&format!("layers.{l}.self_attn.v_proj.weight"))?,
                    out_proj: take(&format!("layers.{l}.self_attn.out_proj.weight"))?,
                    q_layernorm: take(&format!("layers.{l}.self_attn.q_layernorm.weight"))?,
                    k_layernorm: take(&format!("layers.{l}.self_attn.k_layernorm.weight"))?,
                },
            };
            layers.push(VisionLayerHost { operator_norm, ffn_norm, w1, w2, w3, op });
        }
        let projector = ProjectorHost {
            layer_norm_weight: read_bf16(&w.projector("layer_norm.weight")?, &[g.hidden])?,
            layer_norm_bias: read_bf16(&w.projector("layer_norm.bias")?, &[g.hidden])?,
            linear_1_weight: read_bf16(&w.projector("linear_1.weight")?, &[g.projector_hidden, proj_in])?,
            linear_1_bias: read_bf16(&w.projector("linear_1.bias")?, &[g.projector_hidden])?,
            linear_2_weight: read_bf16(&w.projector("linear_2.weight")?, &[g.out_hidden, g.projector_hidden])?,
            linear_2_bias: read_bf16(&w.projector("linear_2.bias")?, &[g.out_hidden])?,
        };
        Ok(Self { patchifier, embedding_norm, layers, projector })
    }

    /// BF16 bytes of every tensor (the `model.vision_tower.*` + `model.multi_modal_projector.*` payload).
    pub fn bytes(&self) -> u64 {
        let n = |v: &Vec<u16>| v.len() as u64 * 2;
        let mut total = n(&self.patchifier) + n(&self.embedding_norm);
        for l in &self.layers {
            total += n(&l.operator_norm) + n(&l.ffn_norm) + n(&l.w1) + n(&l.w2) + n(&l.w3);
            total += match &l.op {
                VisionOpHost::Conv { in_proj, spatial_conv, out_proj } => n(in_proj) + n(spatial_conv) + n(out_proj),
                VisionOpHost::Attn { q_proj, k_proj, v_proj, out_proj, q_layernorm, k_layernorm } => {
                    n(q_proj) + n(k_proj) + n(v_proj) + n(out_proj) + n(q_layernorm) + n(k_layernorm)
                }
            };
        }
        let p = &self.projector;
        total
            + n(&p.layer_norm_weight)
            + n(&p.layer_norm_bias)
            + n(&p.linear_1_weight)
            + n(&p.linear_1_bias)
            + n(&p.linear_2_weight)
            + n(&p.linear_2_bias)
    }
}

// ----------------------------------------------------------------------------------------------- CPU forward

/// What [`forward_cpu`] returns: the tower's last hidden state and the projector's rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionCpuOutput {
    /// Tower output, bf16 `[rows, hidden]` (merge-block-major, before the projector).
    pub tower: Vec<u16>,
    /// Projector output, bf16 `[merged, out_hidden]`: the rows that replace the image's placeholder tokens.
    pub features: Vec<u16>,
    /// Language tokens (`rows / merge_size^2`).
    pub tokens: usize,
}

/// The projector on the host: `LayerNorm(hidden, eps)` -> `reshape(-1, hidden * merge^2)` -> `linear_1 + bias` ->
/// exact GELU -> `linear_2 + bias` (`modeling_lfm3_vl.py:532-537`), BF16 rounding at the reference's tensor
/// boundaries. `tower` is the tower's BF16 output `[rows, hidden]`; returns `[rows / 4, out_hidden]`.
pub fn projector_cpu(g: &VisionGeometry, p: &ProjectorHost, tower: &[u16]) -> Result<Vec<u16>, String> {
    let hidden = g.hidden;
    if tower.len() % (hidden * g.merge_area()) != 0 {
        return Err(format!(
            "projector: {} values are not a whole number of merged rows ({} x {})",
            tower.len(),
            g.merge_area(),
            hidden
        ));
    }
    let rows = tower.len() / hidden;
    let ln = lops::layernorm_gelu_host(tower, &p.layer_norm_weight, &p.layer_norm_bias, rows, hidden, g.projector_ln_eps, 0);
    let merged = rows / g.merge_area();
    // reshape(-1, hidden * merge^2): 4 consecutive rows of the flat buffer are one projector input row.
    let h1 = linear_bf16_cpu(&ln, merged, g.projector_in(), &p.linear_1_weight, g.projector_hidden, Some(&p.linear_1_bias));
    let act = lops::gelu_host(&h1, merged * g.projector_hidden);
    Ok(linear_bf16_cpu(&act, merged, g.projector_hidden, &p.linear_2_weight, g.out_hidden, Some(&p.linear_2_bias)))
}

/// The pure-Rust reference forward of the whole tower and projector (no device): `patches` is the
/// `[rows, patch_dim]` BF16 patch tensor in merge-block-major order, `frames` its patch grids.
///
/// Every non-GEMM op is the kernel's own host mirror (`gb_cuda::lfm3_ops::cpu`), so the result matches the device
/// path bit for bit there; the GEMMs use [`linear_bf16_cpu`] (fp32 accumulation, one bf16 rounding), which differs
/// from the GPU GEMM only by its accumulation order.
pub fn forward_cpu(
    g: &VisionGeometry,
    w: &VisionHostWeights,
    patches: &[u16],
    frames: &[FrameShape],
) -> Result<VisionCpuOutput, String> {
    let batch = VisionBatch::new(g, frames)?;
    let rows = batch.rows;
    let hidden = g.hidden;
    if patches.len() != rows * g.patch_dim() {
        return Err(format!("vision: {} patch values for {rows} rows of {}", patches.len(), g.patch_dim()));
    }
    if w.layers.len() != g.layers() {
        return Err(format!("vision: {} weight layers for a {}-layer geometry", w.layers.len(), g.layers()));
    }
    let eps = g.norm_eps;

    // Patchifier (no bias) + embedding_norm.
    let emb = linear_bf16_cpu(patches, rows, g.patch_dim(), &w.patchifier, hidden, None);
    let mut h = lops::rmsnorm_host(&emb, &w.embedding_norm, rows, hidden, eps);

    for (l, (lw, kind)) in w.layers.iter().zip(&g.layer_types).enumerate() {
        // operator_norm -> operator -> residual add (the layer's only norm before the operator: no sandwich norm).
        let xn = lops::rmsnorm_host(&h, &lw.operator_norm, rows, hidden, eps);
        let op = match (kind, &lw.op) {
            (VisionLayerKind::Conv, VisionOpHost::Conv { in_proj, spatial_conv, out_proj }) => {
                let bcx = linear_bf16_cpu(&xn, rows, hidden, in_proj, 3 * hidden, None);
                let conv = lops::vision_conv2d_host(
                    &bcx,
                    spatial_conv,
                    &batch.frame_off,
                    &batch.frame_h,
                    &batch.frame_w,
                    batch.frames.len(),
                    hidden,
                );
                linear_bf16_cpu(&conv, rows, hidden, out_proj, hidden, None)
            }
            (
                VisionLayerKind::FullAttention,
                VisionOpHost::Attn { q_proj, k_proj, v_proj, out_proj, q_layernorm, k_layernorm },
            ) => {
                let q = linear_bf16_cpu(&xn, rows, hidden, q_proj, g.q_dim(), None);
                let k = linear_bf16_cpu(&xn, rows, hidden, k_proj, g.kv_dim(), None);
                let v = linear_bf16_cpu(&xn, rows, hidden, v_proj, g.kv_dim(), None);
                let (qr, kr) = lops::vision_qk_axial_rope_host(
                    &q,
                    &k,
                    q_layernorm,
                    k_layernorm,
                    &batch.pos_h,
                    &batch.pos_w,
                    rows,
                    g.heads,
                    g.kv_heads,
                    g.head_dim,
                    eps,
                    g.rope_theta,
                );
                let attn = lops::vision_bidir_attn_host(
                    &qr,
                    &kr,
                    &v,
                    &batch.frame_off,
                    rows,
                    batch.frames.len(),
                    g.heads,
                    g.kv_heads,
                    g.head_dim,
                    g.attention_scale(),
                );
                linear_bf16_cpu(&attn, rows, g.q_dim(), out_proj, hidden, None)
            }
            _ => return Err(format!("vision: layer {l} weights do not match its layer type {kind:?}")),
        };
        add_bf16_in_place(&mut h, &op);

        // ffn_norm -> w2(silu(w1(x)) * w3(x)) -> residual add.
        let xn = lops::rmsnorm_host(&h, &lw.ffn_norm, rows, hidden, eps);
        let gate = linear_bf16_cpu(&xn, rows, hidden, &lw.w1, g.intermediate, None);
        let up = linear_bf16_cpu(&xn, rows, hidden, &lw.w3, g.intermediate, None);
        let act = silu_mul_bf16(&gate, &up);
        let ffn = linear_bf16_cpu(&act, rows, g.intermediate, &lw.w2, hidden, None);
        add_bf16_in_place(&mut h, &ffn);
    }

    let features = projector_cpu(g, &w.projector, &h)?;
    Ok(VisionCpuOutput { tower: h, features, tokens: batch.merged })
}

// ---------------------------------------------------------------------------------------------- weights (device)

/// One vision-layer operator's tensors on the device (BF16, source `[out, in]` layout).
pub enum VisionOpDevice {
    Conv { in_proj: DevBuf, spatial_conv: DevBuf, out_proj: DevBuf },
    Attn { q_proj: DevBuf, k_proj: DevBuf, v_proj: DevBuf, out_proj: DevBuf, q_layernorm: DevBuf, k_layernorm: DevBuf },
}

/// One vision layer's tensors on the device.
pub struct VisionLayerDevice {
    pub operator_norm: DevBuf,
    pub ffn_norm: DevBuf,
    pub w1: DevBuf,
    pub w2: DevBuf,
    pub w3: DevBuf,
    pub op: VisionOpDevice,
}

/// The projector's six tensors on the device.
pub struct ProjectorDevice {
    pub layer_norm_weight: DevBuf,
    pub layer_norm_bias: DevBuf,
    pub linear_1_weight: DevBuf,
    pub linear_1_bias: DevBuf,
    pub linear_2_weight: DevBuf,
    pub linear_2_bias: DevBuf,
}

/// The tower's and projector's 138 plain BF16 tensors on the device. Never EXL3: every tensor is the checkpoint's
/// BF16 bits, uploaded verbatim.
pub struct VisionDeviceWeights {
    pub patchifier: DevBuf,
    pub embedding_norm: DevBuf,
    pub layers: Vec<VisionLayerDevice>,
    pub projector: ProjectorDevice,
}

fn upload_bf16(v: &[u16]) -> Result<DevBuf, String> {
    DevBuf::from_slice(v).map_err(|e| format!("vision weight upload: {e}"))
}

impl VisionDeviceWeights {
    /// Read and upload the 138 tensors of a validated VL pack (one tensor's host bytes at a time, so the peak is
    /// the largest tensor, 32 MiB). The caller owns a device context; the copies are synchronous.
    pub fn load(g: &VisionGeometry, w: &Lfm3Weights) -> Result<Self, String> {
        let patchifier = upload_bf16(&read_bf16(&w.vision("patchifier.weight")?, &[g.hidden, g.patch_dim()])?)?;
        let embedding_norm = upload_bf16(&read_bf16(&w.vision("embedding_norm.weight")?, &[g.hidden])?)?;
        let mut layers = Vec::with_capacity(g.layers());
        for (l, kind) in g.layer_types.iter().enumerate() {
            let norm = |name: &str| -> Result<DevBuf, String> {
                upload_bf16(&read_bf16(&w.vision(&format!("layers.{l}.{name}"))?, &[g.hidden])?)
            };
            let operator_norm = norm("operator_norm.weight")?;
            let ffn_norm = norm("ffn_norm.weight")?;
            let w1 =
                upload_bf16(&read_bf16(&w.vision(&format!("layers.{l}.feed_forward.w1.weight"))?, &[g.intermediate, g.hidden])?)?;
            let w2 =
                upload_bf16(&read_bf16(&w.vision(&format!("layers.{l}.feed_forward.w2.weight"))?, &[g.hidden, g.intermediate])?)?;
            let w3 =
                upload_bf16(&read_bf16(&w.vision(&format!("layers.{l}.feed_forward.w3.weight"))?, &[g.intermediate, g.hidden])?)?;
            let op = match kind {
                VisionLayerKind::Conv => VisionOpDevice::Conv {
                    in_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.conv.in_proj.weight"))?,
                        &[3 * g.hidden, g.hidden],
                    )?)?,
                    spatial_conv: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.conv.spatial_conv.weight"))?,
                        &[g.hidden, 1, g.conv_kernel_size, g.conv_kernel_size],
                    )?)?,
                    out_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.conv.out_proj.weight"))?,
                        &[g.hidden, g.hidden],
                    )?)?,
                },
                VisionLayerKind::FullAttention => VisionOpDevice::Attn {
                    q_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.q_proj.weight"))?,
                        &[g.q_dim(), g.hidden],
                    )?)?,
                    k_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.k_proj.weight"))?,
                        &[g.kv_dim(), g.hidden],
                    )?)?,
                    v_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.v_proj.weight"))?,
                        &[g.kv_dim(), g.hidden],
                    )?)?,
                    out_proj: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.out_proj.weight"))?,
                        &[g.hidden, g.q_dim()],
                    )?)?,
                    q_layernorm: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.q_layernorm.weight"))?,
                        &[g.head_dim],
                    )?)?,
                    k_layernorm: upload_bf16(&read_bf16(
                        &w.vision(&format!("layers.{l}.self_attn.k_layernorm.weight"))?,
                        &[g.head_dim],
                    )?)?,
                },
            };
            layers.push(VisionLayerDevice { operator_norm, ffn_norm, w1, w2, w3, op });
        }
        let proj =
            |name: &str, shape: &[usize]| -> Result<DevBuf, String> { upload_bf16(&read_bf16(&w.projector(name)?, shape)?) };
        let projector = ProjectorDevice {
            layer_norm_weight: proj("layer_norm.weight", &[g.hidden])?,
            layer_norm_bias: proj("layer_norm.bias", &[g.hidden])?,
            linear_1_weight: proj("linear_1.weight", &[g.projector_hidden, g.projector_in()])?,
            linear_1_bias: proj("linear_1.bias", &[g.projector_hidden])?,
            linear_2_weight: proj("linear_2.weight", &[g.out_hidden, g.projector_hidden])?,
            linear_2_bias: proj("linear_2.bias", &[g.out_hidden])?,
        };
        Ok(Self { patchifier, embedding_norm, layers, projector })
    }

    /// Upload a host weight set (tests, and a caller that already holds the tensors).
    pub fn from_host(g: &VisionGeometry, h: &VisionHostWeights) -> Result<Self, String> {
        if h.layers.len() != g.layers() {
            return Err(format!("vision: {} weight layers for a {}-layer geometry", h.layers.len(), g.layers()));
        }
        let mut layers = Vec::with_capacity(h.layers.len());
        for lw in &h.layers {
            let op = match &lw.op {
                VisionOpHost::Conv { in_proj, spatial_conv, out_proj } => VisionOpDevice::Conv {
                    in_proj: upload_bf16(in_proj)?,
                    spatial_conv: upload_bf16(spatial_conv)?,
                    out_proj: upload_bf16(out_proj)?,
                },
                VisionOpHost::Attn { q_proj, k_proj, v_proj, out_proj, q_layernorm, k_layernorm } => VisionOpDevice::Attn {
                    q_proj: upload_bf16(q_proj)?,
                    k_proj: upload_bf16(k_proj)?,
                    v_proj: upload_bf16(v_proj)?,
                    out_proj: upload_bf16(out_proj)?,
                    q_layernorm: upload_bf16(q_layernorm)?,
                    k_layernorm: upload_bf16(k_layernorm)?,
                },
            };
            layers.push(VisionLayerDevice {
                operator_norm: upload_bf16(&lw.operator_norm)?,
                ffn_norm: upload_bf16(&lw.ffn_norm)?,
                w1: upload_bf16(&lw.w1)?,
                w2: upload_bf16(&lw.w2)?,
                w3: upload_bf16(&lw.w3)?,
                op,
            });
        }
        let p = &h.projector;
        let projector = ProjectorDevice {
            layer_norm_weight: upload_bf16(&p.layer_norm_weight)?,
            layer_norm_bias: upload_bf16(&p.layer_norm_bias)?,
            linear_1_weight: upload_bf16(&p.linear_1_weight)?,
            linear_1_bias: upload_bf16(&p.linear_1_bias)?,
            linear_2_weight: upload_bf16(&p.linear_2_weight)?,
            linear_2_bias: upload_bf16(&p.linear_2_bias)?,
        };
        Ok(Self { patchifier: upload_bf16(&h.patchifier)?, embedding_norm: upload_bf16(&h.embedding_norm)?, layers, projector })
    }

    /// Device bytes of the 138 tensors (328,412,672 + 50,348,032 = 378,760,704 for LFM3-VL-2B).
    pub fn bytes(&self) -> u64 {
        let mut total = (self.patchifier.bytes() + self.embedding_norm.bytes()) as u64;
        for l in &self.layers {
            total += (l.operator_norm.bytes() + l.ffn_norm.bytes() + l.w1.bytes() + l.w2.bytes() + l.w3.bytes()) as u64;
            total += match &l.op {
                VisionOpDevice::Conv { in_proj, spatial_conv, out_proj } => {
                    (in_proj.bytes() + spatial_conv.bytes() + out_proj.bytes()) as u64
                }
                VisionOpDevice::Attn { q_proj, k_proj, v_proj, out_proj, q_layernorm, k_layernorm } => {
                    (q_proj.bytes()
                        + k_proj.bytes()
                        + v_proj.bytes()
                        + out_proj.bytes()
                        + q_layernorm.bytes()
                        + k_layernorm.bytes()) as u64
                }
            };
        }
        let p = &self.projector;
        total
            + (p.layer_norm_weight.bytes()
                + p.layer_norm_bias.bytes()
                + p.linear_1_weight.bytes()
                + p.linear_1_bias.bytes()
                + p.linear_2_weight.bytes()
                + p.linear_2_bias.bytes()) as u64
    }
}

// ---------------------------------------------------------------------------------------------------- device tower

/// Scratch buffers of one tower call (`rows` patch rows), all zeroed on the tower's stream.
struct Scratch {
    x: DevBuf,
    xn: DevBuf,
    op: DevBuf,
    /// `[rows, max(3 * hidden, q_dim)]`: the conv `in_proj` output `bcx` and the attention `q` share it (layers are
    /// sequential). Also the patchifier's output before the first layer.
    wide: DevBuf,
    k: DevBuf,
    v: DevBuf,
    q_rot: DevBuf,
    k_rot: DevBuf,
    /// `[rows, intermediate]`: `w1`'s output / the SwiGLU activation.
    inter_a: DevBuf,
    /// `[rows, intermediate]`: `w3`'s output.
    inter_b: DevBuf,
    /// The operator's `out_proj` / the FFN's `w2` output `[rows, hidden]`.
    out: DevBuf,
}

impl Scratch {
    fn new(g: &VisionGeometry, rows: usize) -> Result<Self, CudaError> {
        let buf = |elems: usize| DevBuf::zeroed(elems * 2);
        let wide = g.q_dim().max(3 * g.hidden);
        Ok(Self {
            x: buf(rows * g.hidden)?,
            xn: buf(rows * g.hidden)?,
            op: buf(rows * g.hidden)?,
            wide: buf(rows * wide)?,
            k: buf(rows * g.kv_dim())?,
            v: buf(rows * g.kv_dim())?,
            q_rot: buf(rows * g.q_dim())?,
            k_rot: buf(rows * g.kv_dim())?,
            inter_a: buf(rows * g.intermediate)?,
            inter_b: buf(rows * g.intermediate)?,
            out: buf(rows * g.hidden)?,
        })
    }

    /// Bytes of one call's scratch for `rows` rows.
    pub fn bytes(g: &VisionGeometry, rows: usize) -> u64 {
        let wide = g.q_dim().max(3 * g.hidden);
        let elems = rows * (3 * g.hidden + wide + 2 * g.kv_dim() + g.q_dim() + g.kv_dim() + 2 * g.intermediate + g.hidden);
        (elems * 2) as u64
    }
}

/// LFM3-VL-2B's vision tower + projector on the GPU.
///
/// The linears are plain BF16 GEMMs (`gb_cuda::mla_gated::bf16_linear`, cuBLAS tensor cores for `rows > 4`) over
/// the checkpoint's BF16 weights; the per-layer operators are `gb_cuda::lfm3_ops` kernels and the residual add /
/// SwiGLU activation are `gb_cuda::glue::{add,swiglu}` launches on the same stream. The whole encode runs on the
/// GPU with no host readback; one final stream sync publishes the feature buffer to a consumer on another stream.
pub struct Lfm3VisionTower {
    geom: VisionGeometry,
    weights: VisionDeviceWeights,
    stream: Stream,
}

impl Lfm3VisionTower {
    /// Bind uploaded weights to a tower. `stream` is a handle on the default stream: the tower's `DevBuf::zeroed`
    /// clears and its kernel launches are ordered with it, and every host readback syncs first.
    pub fn new(geom: VisionGeometry, weights: VisionDeviceWeights) -> Result<Self, CudaError> {
        Ok(Self { geom, weights, stream: Stream::new()? })
    }

    /// Read and upload the 138 tensors of a validated VL pack and bind the tower.
    pub fn load(cfg: &Lfm3Config, w: &Lfm3Weights) -> Result<Self, ModelError> {
        let geom = VisionGeometry::from_config(cfg).map_err(ModelError::Config)?;
        let weights = VisionDeviceWeights::load(&geom, w).map_err(ModelError::Config)?;
        Self::new(geom, weights).map_err(ModelError::from)
    }

    pub fn geometry(&self) -> &VisionGeometry {
        &self.geom
    }

    /// Device bytes of the weights.
    pub fn weight_bytes(&self) -> u64 {
        self.weights.bytes()
    }

    /// Device bytes of the scratch a call on `rows` patch rows allocates (`Scratch::bytes`).
    pub fn scratch_bytes(&self, rows: usize) -> u64 {
        Scratch::bytes(&self.geom, rows)
    }

    /// Encode `patches` (BF16 `[rows, patch_dim]`, merge-block-major, the preprocessor's `pixel_values` layout) over
    /// `frames` into the projector's BF16 rows `[merged, out_hidden]`, resident on the device and complete on the
    /// stream when this returns (one stream sync after the final bias add).
    pub fn encode_batch(&mut self, patches: &[u16], frames: &[FrameShape]) -> Result<(DevBuf, VisionBatch), ModelError> {
        let g = self.geom.clone();
        let batch = VisionBatch::new(&g, frames).map_err(ModelError::Request)?;
        let rows = batch.rows;
        let hidden = g.hidden;
        if patches.len() != rows * g.patch_dim() {
            return Err(ModelError::Request(format!(
                "lfm3 vision: {} patch values for {rows} rows of {}",
                patches.len(),
                g.patch_dim()
            )));
        }
        if self.weights.layers.len() != g.layers() {
            return Err(ModelError::StateLost(format!(
                "lfm3 vision: {} weight layers for a {}-layer geometry",
                self.weights.layers.len(),
                g.layers()
            )));
        }
        let st = &self.stream;
        let eps = g.norm_eps;
        let theta = g.rope_theta;
        let n_frames = batch.frames.len();
        let mut s = Scratch::new(&g, rows)?;

        // Frame geometry and axial positions (i32 device buffers for the kernels).
        let frame_off = DevBuf::from_slice(&batch.frame_off)?;
        let frame_h = DevBuf::from_slice(&batch.frame_h)?;
        let frame_w = DevBuf::from_slice(&batch.frame_w)?;
        let pos_h = DevBuf::from_slice(&batch.pos_h)?;
        let pos_w = DevBuf::from_slice(&batch.pos_w)?;

        // 1. Patchifier (1536 -> 1024, no bias) into `wide`'s first `hidden` columns, then embedding_norm.
        let patches_dev = DevBuf::from_slice(patches)?;
        mla_gated::bf16_linear(&patches_dev, &self.weights.patchifier, &mut s.wide, rows, g.patch_dim(), hidden, st)?;
        drop(patches_dev);
        lfm3_ops::rmsnorm(&s.wide, &self.weights.embedding_norm, &mut s.x, rows, hidden, eps, st)?;

        // 2. The 14 layers on the device: `s.x` is the residual stream, every op is a kernel on `st` (no host
        //    readback between layers).
        for (l, kind) in g.layer_types.iter().enumerate() {
            let lw = &self.weights.layers[l];
            // operator_norm -> operator
            lfm3_ops::rmsnorm(&s.x, &lw.operator_norm, &mut s.xn, rows, hidden, eps, st)?;
            match (kind, &lw.op) {
                (VisionLayerKind::Conv, VisionOpDevice::Conv { in_proj, spatial_conv, out_proj }) => {
                    mla_gated::bf16_linear(&s.xn, in_proj, &mut s.wide, rows, hidden, 3 * hidden, st)?;
                    lfm3_ops::vision_conv2d(
                        &s.wide,
                        spatial_conv,
                        &mut s.op,
                        &frame_off,
                        &frame_h,
                        &frame_w,
                        rows,
                        n_frames,
                        hidden,
                        st,
                    )?;
                    mla_gated::bf16_linear(&s.op, out_proj, &mut s.out, rows, hidden, hidden, st)?;
                }
                (
                    VisionLayerKind::FullAttention,
                    VisionOpDevice::Attn { q_proj, k_proj, v_proj, out_proj, q_layernorm, k_layernorm },
                ) => {
                    mla_gated::bf16_linear(&s.xn, q_proj, &mut s.wide, rows, hidden, g.q_dim(), st)?;
                    mla_gated::bf16_linear(&s.xn, k_proj, &mut s.k, rows, hidden, g.kv_dim(), st)?;
                    mla_gated::bf16_linear(&s.xn, v_proj, &mut s.v, rows, hidden, g.kv_dim(), st)?;
                    lfm3_ops::vision_qk_axial_rope(
                        &s.wide,
                        &s.k,
                        q_layernorm,
                        k_layernorm,
                        &mut s.q_rot,
                        &mut s.k_rot,
                        &pos_h,
                        &pos_w,
                        rows,
                        g.heads,
                        g.kv_heads,
                        g.head_dim,
                        eps,
                        theta,
                        st,
                    )?;
                    lfm3_ops::vision_bidir_attn(
                        &s.q_rot,
                        &s.k_rot,
                        &s.v,
                        &mut s.op,
                        &frame_off,
                        rows,
                        n_frames,
                        g.heads,
                        g.kv_heads,
                        g.head_dim,
                        g.attention_scale(),
                        st,
                    )?;
                    mla_gated::bf16_linear(&s.op, out_proj, &mut s.out, rows, g.q_dim(), hidden, st)?;
                }
                _ => {
                    return Err(ModelError::Config(format!(
                        "lfm3 vision: layer {l} weights do not match its layer type {kind:?}"
                    )))
                }
            }
            // residual: x = bf16(x + op)
            unsafe { glue::add(s.x.ptr(), s.out.ptr(), s.x.ptr(), rows * hidden, st)? };

            // ffn_norm -> w2(silu(w1(x)) * w3(x)) -> residual add
            lfm3_ops::rmsnorm(&s.x, &lw.ffn_norm, &mut s.xn, rows, hidden, eps, st)?;
            mla_gated::bf16_linear(&s.xn, &lw.w1, &mut s.inter_a, rows, hidden, g.intermediate, st)?;
            mla_gated::bf16_linear(&s.xn, &lw.w3, &mut s.inter_b, rows, hidden, g.intermediate, st)?;
            // act = bf16(silu(gate) * up), written in place over `inter_a`
            unsafe { glue::swiglu(s.inter_a.ptr(), s.inter_b.ptr(), s.inter_a.ptr(), rows * g.intermediate, st)? };
            mla_gated::bf16_linear(&s.inter_a, &lw.w2, &mut s.out, rows, g.intermediate, hidden, st)?;
            // residual: x = bf16(x + ffn)
            unsafe { glue::add(s.x.ptr(), s.out.ptr(), s.x.ptr(), rows * hidden, st)? };
        }

        // 3. Projector: LayerNorm (eps 1e-6), merge reshape (the same flat buffer), linear_1 + bias, GELU,
        //    linear_2 + bias. `merged * projector_in == rows * hidden` and `merged * projector_hidden == rows * hidden * 2`.
        //    Scratch reuse: `s.op` / `s.x` each hold `rows * hidden` BF16 values, which is exactly one
        //    `[merged, projector_hidden]` tensor for LFM3-VL-2B (4096 = 4 * 1024); `s.k` holds `merged * out_hidden`.
        let p = &self.weights.projector;
        let merged = batch.merged;
        lfm3_ops::layernorm_gelu(
            &s.x,
            Some(&p.layer_norm_weight),
            Some(&p.layer_norm_bias),
            &mut s.op,
            rows,
            hidden,
            g.projector_ln_eps,
            0,
            st,
        )?;
        // s.op now holds the LayerNorm output as flat `[merged, projector_in]`: every merge_size^2 rows of 1024
        // are one projector input row (`reshape(-1, linear_1.in_features)`, modeling_lfm3_vl.py:533).
        let l1_elems = merged * g.projector_hidden;
        if s.x.bytes() < l1_elems * 2 || s.op.bytes() < l1_elems * 2 || s.wide.bytes() < l1_elems * 2 {
            return Err(ModelError::Config(format!(
                "lfm3 vision: projector [{} x {}] does not fit the per-row scratch",
                merged, g.projector_hidden
            )));
        }
        // linear_1 on tensor cores: [merged, projector_in] -> [merged, projector_hidden] in `s.x`.
        mla_gated::bf16_linear(&s.op, &p.linear_1_weight, &mut s.x, merged, g.projector_in(), g.projector_hidden, st)?;
        // bias added on device: tile the bias into `s.wide` with a zero source row stride, then bf16 add.
        unsafe {
            glue::copy_rows(p.linear_1_bias.ptr(), 0, s.wide.ptr(), g.projector_hidden, merged, g.projector_hidden, st)?;
        }
        unsafe { glue::add(s.x.ptr(), s.wide.ptr(), s.x.ptr(), l1_elems, st)? };
        // exact GELU over `[merged, projector_hidden]` into `s.op`.
        lfm3_ops::gelu(&s.x, &mut s.op, l1_elems, st)?;
        // linear_2 on tensor cores into the output feature buffer `[merged, out_hidden]`.
        let feat_elems = merged * g.out_hidden;
        if s.k.bytes() < feat_elems * 2 {
            return Err(ModelError::Config(format!(
                "lfm3 vision: projector output [{} x {}] does not fit the per-row scratch",
                merged, g.out_hidden
            )));
        }
        let mut features = DevBuf::zeroed(feat_elems * 2)?;
        mla_gated::bf16_linear(&s.op, &p.linear_2_weight, &mut features, merged, g.projector_hidden, g.out_hidden, st)?;
        unsafe {
            glue::copy_rows(p.linear_2_bias.ptr(), 0, s.k.ptr(), g.out_hidden, merged, g.out_hidden, st)?;
        }
        unsafe { glue::add(features.ptr(), s.k.ptr(), features.ptr(), feat_elems, st)? };
        // The features are handed to a consumer on the engine's (non-blocking) stream, so wait for the tower's
        // stream to finish the kernels above before returning (the one host sync of the whole encode).
        st.sync()?;
        Ok((features, batch))
    }
}

/// Encoded BF16 image features `[tokens, 2048]` resident on the device (immutable after encode), the payload of an
/// [`EncodedImage`] (`crate::serve::feature_ref::<Lfm3ImageFeatures>`).
pub struct Lfm3ImageFeatures {
    pub buf: DevBuf,
    pub tokens: usize,
    /// The merged token grid `(rows, columns)` (`tokens == rows * columns`).
    pub merged: (usize, usize),
}

// SAFETY: the features are immutable device rows once published and only read on the engine's CUDA stream (the same
// contract as the Qwen, GLM, MiniCPM and Inkling2 feature types).
unsafe impl Sync for Lfm3ImageFeatures {}

/// [`ImageEncoder`] wrapper publishing [`Lfm3VisionTower`] through `crate::serve::VisionService`.
pub struct Lfm3ImageEncoder {
    tower: Lfm3VisionTower,
    budget: Arc<FeatureBudget>,
}

impl Lfm3ImageEncoder {
    /// Wrap a loaded tower and the shared feature budget (the budget is charged `tokens * 2048 * 2` bytes per image).
    pub fn new(tower: Lfm3VisionTower, budget: Arc<FeatureBudget>) -> Self {
        Self { tower, budget }
    }

    /// Load the tower from a validated VL pack and wrap it.
    pub fn from_pack(cfg: &Lfm3Config, w: &Lfm3Weights, budget: Arc<FeatureBudget>) -> Result<Self, ModelError> {
        Ok(Self { tower: Lfm3VisionTower::load(cfg, w)?, budget })
    }

    /// The tower (its geometry and weight bytes, for the memory model).
    pub fn tower(&self) -> &Lfm3VisionTower {
        &self.tower
    }

    /// Encode pre-patchified rows directly (tests, and a caller with its own preprocessor): `patches` is BF16
    /// `[rows, patch_dim]` in merge-block-major order. Charges the budget and returns the feature buffer.
    pub fn encode_rows(&mut self, patches: &[u16], frames: &[FrameShape]) -> Result<EncodedImage, ModelError> {
        let g = self.tower.geometry().clone();
        let batch = VisionBatch::new(&g, frames).map_err(ModelError::Request)?;
        let tokens = batch.merged;
        let merged = (batch.frames.len() * (batch.frames[0].height / g.merge_size), batch.frames[0].width / g.merge_size);
        let bytes = tokens
            .checked_mul(g.out_hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| ModelError::Request("lfm3 image feature size overflow".into()))?;
        let permit =
            self.budget.acquire(bytes as u64).ok_or_else(|| ModelError::Busy("lfm3 image feature budget is exhausted".into()))?;
        let (buf, out) = self.tower.encode_batch(patches, frames)?;
        Ok(EncodedImage {
            tokens: out.merged,
            merged,
            features: Arc::new(LeasedFeatures::new(Lfm3ImageFeatures { buf, tokens: out.merged, merged }, permit)),
        })
    }
}

/// FP16 bits (the engine preprocessing's patch tensor) to BF16 bits: exact value through f32, then round to
/// nearest even. The reference casts the float32 pixels straight to BF16; the engine's preprocessing hands the
/// tower FP16 bits, one extra rounding.
pub fn f16_bits_to_bf16(h: u16) -> u16 {
    f32_to_bf16(gb_exl3::f16::f16_to_f64(h) as f32)
}

impl ImageEncoder for Lfm3ImageEncoder {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let g = self.tower.geometry().clone();
        let (t, gh, gw) = pre.grid;
        if t == 0 || gh == 0 || gw == 0 || gh % g.merge_size != 0 || gw % g.merge_size != 0 {
            return Err(ModelError::Request(format!(
                "lfm3 image: patch grid {t}x{gh}x{gw} is not a positive multiple of the merge size {}",
                g.merge_size
            )));
        }
        if pre.patch_dim != g.patch_dim() || pre.patches.len() != t * gh * gw * g.patch_dim() {
            return Err(ModelError::Request(format!(
                "lfm3 image: patch tensor of {} values with patch_dim {} does not match the tower geometry ({}, {})",
                pre.patches.len(),
                pre.patch_dim,
                g.patch_dim(),
                t * gh * gw * g.patch_dim()
            )));
        }
        let patches: Vec<u16> = pre.patches.iter().map(|&h| f16_bits_to_bf16(h)).collect();
        let frames = vec![FrameShape { height: gh, width: gw }; t];
        self.encode_rows(&patches, &frames)
    }
}

// ---------------------------------------------------------------------------------------------- preprocessing

/// LFM3-VL-2B's image preprocessing: `gb_vision::Preprocessing` with the pinned parameters
/// (`processor_config.json`: patch 16, temporal 2, merge 2, 65,536 .. 16,777,216 pixels, mean = std = 0.5) under
/// the family's own id (`"lfm3-vl"`). The numerically identical Qwen3.8 preprocessing is the implementation; only
/// the family name and cache id differ.
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm3VisionPreprocessing(pub gb_vision::Preprocessing);

impl Lfm3VisionPreprocessing {
    /// The pinned LFM3-VL-2B parameters.
    pub fn lfm3_vl_2b() -> Self {
        Self(gb_vision::Preprocessing {
            patch_size: VISION_PATCH_SIZE,
            temporal_patch_size: VISION_TEMPORAL_PATCH_SIZE,
            merge_size: VISION_SPATIAL_MERGE_SIZE,
            min_pixels: MIN_PIXELS,
            max_pixels: MAX_PIXELS,
            mean: [IMAGE_MEAN; 3],
            std: [IMAGE_STD; 3],
        })
    }
}

impl gb_vision::preprocessor::ImagePreprocessor for Lfm3VisionPreprocessing {
    fn family(&self) -> &'static str {
        "lfm3-vl"
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        format!(
            "lfm3-vl-v1:p{}m{}t{}:px{}-{}:mean{}:std{}",
            self.0.patch_size,
            self.0.merge_size,
            self.0.temporal_patch_size,
            self.0.min_pixels,
            self.0.max_pixels,
            bits(&self.0.mean),
            bits(&self.0.std)
        )
    }

    fn decode(&self, bytes: &[u8]) -> Result<gb_vision::Rgb, gb_vision::VisionError> {
        <gb_vision::Preprocessing as gb_vision::preprocessor::ImagePreprocessor>::decode(&self.0, bytes)
    }

    fn plan(&self, width: usize, height: usize) -> Result<gb_vision::preprocessor::ImagePlan, gb_vision::VisionError> {
        <gb_vision::Preprocessing as gb_vision::preprocessor::ImagePreprocessor>::plan(&self.0, width, height)
    }

    fn preprocess(&self, img: &gb_vision::Rgb) -> Result<gb_vision::Preprocessed, gb_vision::VisionError> {
        <gb_vision::Preprocessing as gb_vision::preprocessor::ImagePreprocessor>::preprocess(&self.0, img)
    }
}

/// The patch tensor element of one 8-bit sample: `(x * (1/255) - mean) / std` in float32, rounded to BF16
/// (`processor_config.json` `rescale_factor` 1/255, `image_mean` / `image_std` 0.5). The same expression
/// `gb_vision::Preprocessing::normalise` evaluates before its FP16 cast.
fn normalise_byte(v: u8, mean: f32, std: f32) -> u16 {
    let rescale = (1.0f64 / 255.0) as f32;
    f32_to_bf16(((v as f32) * rescale - mean) / std)
}

/// The 3 x 256 table of [`normalise_byte`] for a channel-constant mean / std.
fn patch_lut(mean: f32, std: f32) -> [[u16; 256]; 3] {
    std::array::from_fn(|_| std::array::from_fn(|v| normalise_byte(v as u8, mean, std)))
}

/// Patchify one tubelet (`temporal_patch_size` RGB frames, or a single frame repeated over the temporal axis) into
/// LFM3-VL-2B's `pixel_values` (`image_processing_lfm3_vl.py:161-190`):
/// `[grid_h * grid_w, in_channels * temporal_patch_size * patch_size^2]` BF16 bits, patches block-major over the
/// `merge_size x merge_size` blocks (block row, block column, row in block, column in block), inner order
/// (channel, temporal, row, column). `frames` are RGB frames of `width x height` bytes, at most
/// `temporal_patch_size` (a shorter tubelet repeats its last frame, as the image processor's `expand` over the
/// temporal axis does for a still image). `width` and `height` must be multiples of `patch_size * merge_size` (32).
pub fn patchify_rgb_tubelet(frames: &[&[u8]], width: usize, height: usize) -> Result<Vec<u16>, ModelError> {
    let g = VisionGeometry::lfm3_vl_2b();
    let (ps, m, t) = (g.patch_size, g.merge_size, g.temporal_patch_size);
    let factor = g.factor();
    if frames.is_empty() || frames.len() > t {
        return Err(ModelError::Request(format!("lfm3 patchify: a tubelet is 1..={t} frames, got {}", frames.len())));
    }
    if width == 0 || height == 0 || width % factor != 0 || height % factor != 0 {
        return Err(ModelError::Request(format!(
            "lfm3 patchify: {width}x{height} is not a positive multiple of {factor} (patch {ps} x merge {m})"
        )));
    }
    for f in frames {
        if f.len() != width * height * 3 {
            return Err(ModelError::Request(format!("lfm3 patchify: a frame of {} bytes is not {width}x{height} RGB", f.len())));
        }
    }
    let lut = patch_lut(IMAGE_MEAN, IMAGE_STD);
    let patch_dim = g.patch_dim();
    let (gh, gw) = (height / ps, width / ps);
    let (bh, bw) = (gh / m, gw / m);
    let mut out = vec![0u16; gh * gw * patch_dim];
    let mut o = 0usize;
    for blk_r in 0..bh {
        for blk_c in 0..bw {
            for a in 0..m {
                for b in 0..m {
                    let py = (blk_r * m + a) * ps;
                    let px = (blk_c * m + b) * ps;
                    for c in 0..g.in_channels {
                        for ti in 0..t {
                            let src = frames[ti.min(frames.len() - 1)];
                            for r in 0..ps {
                                let row = (py + r) * width;
                                for col in 0..ps {
                                    let at = (row + px + col) * 3 + c;
                                    out[o] = lut[c][src[at] as usize];
                                    o += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Split `frames` (an image's or video's frames, all `width x height` RGB bytes) into tubelets of
/// `temporal_patch_size` frames — an odd count repeats the last frame, as the video processor does — and patchify
/// each with [`patchify_rgb_tubelet`]. One `[grid_h * grid_w, 1536]` BF16 tensor per tubelet, in order; every
/// tubelet covers the same patch grid.
pub fn patchify_rgb_frames(frames: &[&[u8]], width: usize, height: usize) -> Result<Vec<Vec<u16>>, ModelError> {
    let t = VISION_TEMPORAL_PATCH_SIZE;
    if frames.is_empty() {
        return Err(ModelError::Request("lfm3 patchify: at least one frame".into()));
    }
    let mut out = Vec::with_capacity(frames.len().div_ceil(t));
    let mut i = 0usize;
    while i < frames.len() {
        let end = (i + t).min(frames.len());
        let mut tube: Vec<&[u8]> = frames[i..end].to_vec();
        while tube.len() < t {
            tube.push(*tube.last().expect("non-empty tubelet"));
        }
        out.push(patchify_rgb_tubelet(&tube, width, height)?);
        i += t;
    }
    Ok(out)
}

/// Patchify one resized RGB still frame (`[width x height]` RGB bytes, after `smart_resize`) into LFM3-VL-2B's
/// `pixel_values` BF16 `[grid_h * grid_w, 1536]` (the single frame repeated over the temporal axis). Runs
/// `gb_vision::layout::patchify` over the same expression as [`normalise_byte`]; identical bytes to
/// `patchify_rgb_tubelet(&[rgb], width, height)`.
pub fn patchify_rgb(rgb: &[u8], width: usize, height: usize, workers: usize) -> Result<Vec<u16>, ModelError> {
    let g = VisionGeometry::lfm3_vl_2b();
    let factor = g.factor();
    if width == 0 || height == 0 || width % factor != 0 || height % factor != 0 || rgb.len() != width * height * 3 {
        return Err(ModelError::Request(format!(
            "lfm3 patchify: {width}x{height} ({} bytes) is not a positive multiple of {factor} RGB",
            rgb.len()
        )));
    }
    let shape = layout::Shape { patch: g.patch_size, merge: g.merge_size, temporal: g.temporal_patch_size };
    Ok(layout::patchify(rgb, width, height, &patch_lut(IMAGE_MEAN, IMAGE_STD), shape, workers.max(1)))
}

// ---------------------------------------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::super::config::tests::real_vl;
    use super::super::inventory::tests::synthetic_main;
    use super::super::inventory::TensorRow;
    use super::*;
    use std::path::Path;

    /// The tiny geometry the CPU tests run: head_dim stays 64 (the axial RoPE mirror is built for 64), one head,
    /// 3 layers exercising both operators, a 2x2 merge and a 2-pixel patch (patch_dim 24).
    fn tiny() -> VisionGeometry {
        VisionGeometry {
            hidden: 64,
            intermediate: 96,
            heads: 1,
            kv_heads: 1,
            head_dim: 64,
            patch_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            merge_size: 2,
            conv_kernel_size: 3,
            norm_eps: 1e-5,
            rope_theta: 1e6,
            layer_types: vec![VisionLayerKind::Conv, VisionLayerKind::FullAttention, VisionLayerKind::Conv],
            projector_hidden: 128,
            projector_ln_eps: 1e-6,
            out_hidden: 32,
        }
    }

    /// Deterministic small weights: norms are 1.0 with a small slope, linears are hash-valued in [-0.05, 0.05].
    fn synthetic_host(g: &VisionGeometry) -> VisionHostWeights {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || -> u16 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            f32_to_bf16((u - 0.5) * 0.1)
        };
        let lin = |n: usize, next: &mut dyn FnMut() -> u16| -> Vec<u16> { (0..n).map(|_| next()).collect() };
        let norm = |n: usize, next: &mut dyn FnMut() -> u16| -> Vec<u16> {
            (0..n).map(|i| f32_to_bf16(1.0 + 0.01 * i as f32 + 0.001 * bf16_to_f32(next()))).collect()
        };
        let hidden = g.hidden;
        let inter = g.intermediate;
        let mut layers = Vec::new();
        for kind in &g.layer_types {
            let (w1, w2, w3) = (lin(inter * hidden, &mut next), lin(hidden * inter, &mut next), lin(inter * hidden, &mut next));
            let op = match kind {
                VisionLayerKind::Conv => VisionOpHost::Conv {
                    in_proj: lin(3 * hidden * hidden, &mut next),
                    spatial_conv: lin(hidden * 9, &mut next),
                    out_proj: lin(hidden * hidden, &mut next),
                },
                VisionLayerKind::FullAttention => VisionOpHost::Attn {
                    q_proj: lin(g.q_dim() * hidden, &mut next),
                    k_proj: lin(g.kv_dim() * hidden, &mut next),
                    v_proj: lin(g.kv_dim() * hidden, &mut next),
                    out_proj: lin(hidden * g.q_dim(), &mut next),
                    q_layernorm: norm(g.head_dim, &mut next),
                    k_layernorm: norm(g.head_dim, &mut next),
                },
            };
            layers.push(VisionLayerHost {
                operator_norm: norm(hidden, &mut next),
                ffn_norm: norm(hidden, &mut next),
                w1,
                w2,
                w3,
                op,
            });
        }
        VisionHostWeights {
            patchifier: lin(hidden * g.patch_dim(), &mut next),
            embedding_norm: norm(hidden, &mut next),
            layers,
            projector: ProjectorHost {
                layer_norm_weight: norm(hidden, &mut next),
                layer_norm_bias: lin(hidden, &mut next),
                linear_1_weight: lin(g.projector_hidden * g.projector_in(), &mut next),
                linear_1_bias: lin(g.projector_hidden, &mut next),
                linear_2_weight: lin(g.out_hidden * g.projector_hidden, &mut next),
                linear_2_bias: lin(g.out_hidden, &mut next),
            },
        }
    }

    #[test]
    fn the_vision_geometry_reads_the_pinned_vl_config() {
        let g = VisionGeometry::from_config(&real_vl()).unwrap();
        assert_eq!(g, VisionGeometry::lfm3_vl_2b());
        assert_eq!(g, VisionGeometry::lfm3_vl_2b());
        assert_eq!((g.hidden, g.intermediate, g.layers()), (1024, 2560, 14));
        assert_eq!((g.heads, g.kv_heads, g.head_dim, g.kv_groups()), (16, 8, 64, 2));
        assert_eq!((g.patch_size, g.temporal_patch_size, g.in_channels, g.merge_size), (16, 2, 3, 2));
        assert_eq!((g.patch_dim(), g.q_dim(), g.kv_dim(), g.projector_in()), (1536, 1024, 512, 4096));
        assert_eq!(g.factor(), 32);
        assert_eq!(g.attention_scale(), 0.125);
        assert_eq!((g.norm_eps, g.rope_theta, g.projector_ln_eps), (1e-5, 1e6, 1e-6));
        assert_eq!((g.projector_hidden, g.out_hidden), (4096, 2048));
        let conv: Vec<usize> =
            g.layer_types.iter().enumerate().filter(|(_, k)| **k == VisionLayerKind::Conv).map(|(i, _)| i).collect();
        let attn: Vec<usize> =
            g.layer_types.iter().enumerate().filter(|(_, k)| **k == VisionLayerKind::FullAttention).map(|(i, _)| i).collect();
        assert_eq!(conv, vec![0, 1, 3, 5, 7, 9, 11, 13]);
        assert_eq!(attn, vec![2, 4, 6, 8, 10, 12]);
        // a text-only config has no vision tower
        let text = super::super::config::tests::real();
        assert!(VisionGeometry::from_config(&text).unwrap_err().contains("no vision_config"));
    }

    #[test]
    fn the_138_tensors_are_the_tower_and_the_projector_and_resolve_in_a_vl_pack() {
        let g = VisionGeometry::lfm3_vl_2b();
        let tower = tower_tensor_specs(&g);
        let proj = projector_tensor_specs(&g);
        assert_eq!(tower.len(), 132);
        assert_eq!(proj.len(), 6);
        // names and shapes spot-checked against INTERFACES.md §3.5 and the safetensors header.
        let find = |n: &str| tower.iter().chain(proj.iter()).find(|s| s.name == n).unwrap_or_else(|| panic!("{n}")).shape.clone();
        assert_eq!(find("patchifier.weight"), vec![1024, 1536]);
        assert_eq!(find("embedding_norm.weight"), vec![1024]);
        assert_eq!(find("layers.0.operator_norm.weight"), vec![1024]);
        assert_eq!(find("layers.0.ffn_norm.weight"), vec![1024]);
        assert_eq!(find("layers.0.conv.in_proj.weight"), vec![3072, 1024]);
        assert_eq!(find("layers.0.conv.spatial_conv.weight"), vec![1024, 1, 3, 3]);
        assert_eq!(find("layers.0.conv.out_proj.weight"), vec![1024, 1024]);
        assert_eq!(find("layers.2.self_attn.q_proj.weight"), vec![1024, 1024]);
        assert_eq!(find("layers.2.self_attn.k_proj.weight"), vec![512, 1024]);
        assert_eq!(find("layers.2.self_attn.v_proj.weight"), vec![512, 1024]);
        assert_eq!(find("layers.2.self_attn.out_proj.weight"), vec![1024, 1024]);
        assert_eq!(find("layers.2.self_attn.q_layernorm.weight"), vec![64]);
        assert_eq!(find("layers.2.self_attn.k_layernorm.weight"), vec![64]);
        assert_eq!(find("layers.13.feed_forward.w1.weight"), vec![2560, 1024]);
        assert_eq!(find("layers.13.feed_forward.w2.weight"), vec![1024, 2560]);
        assert_eq!(find("layers.13.feed_forward.w3.weight"), vec![2560, 1024]);
        assert_eq!(find("layer_norm.weight"), vec![1024]);
        assert_eq!(find("layer_norm.bias"), vec![1024]);
        assert_eq!(find("linear_1.weight"), vec![4096, 4096]);
        assert_eq!(find("linear_1.bias"), vec![4096]);
        assert_eq!(find("linear_2.weight"), vec![2048, 4096]);
        assert_eq!(find("linear_2.bias"), vec![2048]);
        // no tensor appears twice, and the conv layers carry no attention names (and vice versa)
        let all: Vec<&str> = tower.iter().chain(proj.iter()).map(|s| s.name.as_str()).collect();
        let uniq: std::collections::BTreeSet<&str> = all.iter().copied().collect();
        assert_eq!(uniq.len(), 138);
        for l in [2, 4, 6, 8, 10, 12] {
            assert!(tower.iter().any(|s| s.name == format!("layers.{l}.self_attn.q_proj.weight")));
            assert!(!tower.iter().any(|s| s.name == format!("layers.{l}.conv.in_proj.weight")));
        }
        for l in [0, 1, 3, 5, 7, 9, 11, 13] {
            assert!(tower.iter().any(|s| s.name == format!("layers.{l}.conv.spatial_conv.weight")));
            assert!(!tower.iter().any(|s| s.name == format!("layers.{l}.self_attn.q_proj.weight")));
        }
        // every one resolves through the pack binder of a VL pack (`model.vision_tower.*` / `model.multi_modal_projector.*`)
        let cfg = real_vl();
        let w = Lfm3Weights::new(&cfg, Path::new("."), vec![synthetic_main(&cfg, 16)]).unwrap();
        for s in &tower {
            let loc = w.vision(&s.name).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(loc.name(), format!("model.vision_tower.{}", s.name));
            assert_eq!(loc.row.shape, s.shape, "{}", s.name);
            assert_eq!(loc.row.dtype, "BF16");
        }
        for s in &proj {
            let loc = w.projector(&s.name).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(loc.name(), format!("model.multi_modal_projector.{}", s.name));
            assert_eq!(loc.row.shape, s.shape, "{}", s.name);
        }
        assert_eq!(
            w.plain("model.vision_tower.layers.2.conv.in_proj.weight").unwrap_err(),
            "model.vision_tower.layers.2.conv.in_proj.weight: not in the pack"
        );

        // The committed safetensors header of LiquidAI/LFM3-VL-2B @ f0d0e1df: the 132 + 6 tensors are exactly
        // these names, shapes and dtype (no tensor missing, none extra).
        let header: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/lfm3/lfm3_vl_2b_header.json"
        )))
        .unwrap();
        let all_tensors = header["model.safetensors"].as_object().unwrap();
        let mut from_header: Vec<(String, Vec<usize>, String)> = Vec::new();
        for (name, e) in all_tensors {
            for prefix in ["model.vision_tower.", "model.multi_modal_projector."] {
                if let Some(rel) = name.strip_prefix(prefix) {
                    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                    from_header.push((rel.to_string(), shape, e["dtype"].as_str().unwrap().to_string()));
                }
            }
        }
        assert_eq!(from_header.len(), 138);
        assert_eq!(from_header.iter().filter(|(_, _, d)| d == "BF16").count(), 138, "every vision/projector tensor is BF16");
        let mut spec_set: Vec<(String, Vec<usize>)> =
            tower.iter().chain(proj.iter()).map(|s| (s.name.clone(), s.shape.clone())).collect();
        let mut header_set: Vec<(String, Vec<usize>)> = from_header.into_iter().map(|(n, sh, _)| (n, sh)).collect();
        spec_set.sort();
        header_set.sort();
        assert_eq!(spec_set, header_set, "the specs are exactly the header's vision tower + projector tensors");
    }

    #[test]
    fn the_vision_payload_bytes_are_the_interfaces_census() {
        let g = VisionGeometry::lfm3_vl_2b();
        let bytes: u64 = tower_tensor_specs(&g).iter().map(|s| s.shape.iter().product::<usize>() as u64 * 2).sum();
        let pbytes: u64 = projector_tensor_specs(&g).iter().map(|s| s.shape.iter().product::<usize>() as u64 * 2).sum();
        assert_eq!(bytes, 328_412_672);
        assert_eq!(pbytes, 50_348_032);
        assert_eq!(bytes + pbytes, 378_760_704);
    }

    #[test]
    fn a_read_refuses_a_non_bf16_dtype_or_a_wrong_shape() {
        let dir = std::env::temp_dir().join(format!("rexl3-lfm3-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.bin");
        let payload: [u8; 4] = [0x00, 0x3f, 0x00, 0xc0]; // 0x3f00 = 0.5, 0xc000 = -2.0 in bf16
        std::fs::write(&path, payload).unwrap();
        let row = TensorRow { name: "x.weight".into(), dtype: "BF16".into(), shape: vec![2], begin: 0, end: 4 };
        let loc = Loc { path: &path, data_start: 0, row: &row };
        let got = read_bf16(&loc, &[2]).unwrap();
        assert_eq!(got, vec![0x3f00u16, 0xc000u16]);
        assert_eq!(bf16_to_f32(got[0]), 0.5);
        assert_eq!(bf16_to_f32(got[1]), -2.0);
        assert!(read_bf16(&loc, &[4]).unwrap_err().contains("shape"));
        let f16row = TensorRow { dtype: "F16".into(), ..row.clone() };
        let floc = Loc { path: &path, data_start: 0, row: &f16row };
        assert!(read_bf16(&floc, &[2]).unwrap_err().contains("plain BF16"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_batch_maps_merge_blocks_to_their_patch_coordinates() {
        let g = VisionGeometry::lfm3_vl_2b();
        // frame 0: 4x6 patches (2x3 merge blocks), frame 1: 2x2 patches (1 block)
        let b = VisionBatch::new(&g, &[FrameShape { height: 4, width: 6 }, FrameShape { height: 2, width: 2 }]).unwrap();
        assert_eq!(b.rows, 24 + 4);
        assert_eq!(b.merged, 6 + 1);
        assert_eq!(b.frame_off, vec![0, 24, 28]);
        assert_eq!(b.frame_h, vec![4, 2]);
        assert_eq!(b.frame_w, vec![6, 2]);
        // block (0,1) of frame 0 is token 4..8 -> patches (0,2), (0,3), (1,2), (1,3)
        assert_eq!(&b.pos_h[4..8], &[0, 0, 1, 1]);
        assert_eq!(&b.pos_w[4..8], &[2, 3, 2, 3]);
        // block (1,0) is token 12..16 -> patches (2,0), (2,1), (3,0), (3,1)
        assert_eq!(&b.pos_h[12..16], &[2, 2, 3, 3]);
        assert_eq!(&b.pos_w[12..16], &[0, 1, 0, 1]);
        // frame 1's single block starts at 24: (0,0), (0,1), (1,0), (1,1)
        assert_eq!(&b.pos_h[24..28], &[0, 0, 1, 1]);
        assert_eq!(&b.pos_w[24..28], &[0, 1, 0, 1]);
        // the same mapping the conv kernel's host mirror derives from tl: h = 2*gi + a, w = 2*gj + b
        for tl in 0..24usize {
            let (blk, a, b2) = (tl / 4, (tl % 4) / 2, tl % 2);
            let (gi, gj) = (blk / 3, blk % 3);
            assert_eq!((b.pos_h[tl] as usize, b.pos_w[tl] as usize), (2 * gi + a, 2 * gj + b2), "token {tl}");
        }
        assert!(VisionBatch::new(&g, &[]).unwrap_err().contains("at least one frame"));
        assert!(VisionBatch::new(&g, &[FrameShape { height: 3, width: 2 }]).unwrap_err().contains("not a positive multiple"));
        assert!(VisionBatch::new(&g, &[FrameShape { height: 0, width: 2 }]).unwrap_err().contains("not a positive multiple"));
    }

    #[test]
    fn patchify_is_block_major_with_channel_temporal_row_col_inner_order() {
        // 32x32 -> 2x2 patches of 16 pixels = 1 merge block: token 0..4 = (a,b) = (0,0), (0,1), (1,0), (1,1),
        // token (a, b) covers the 16x16 pixel block at (py, px) = (16 * a, 16 * b).
        let (ps, w, h) = (16usize, 32usize, 32usize);
        let mut rgb = vec![0u8; w * h * 3];
        for (i, v) in rgb.iter_mut().enumerate() {
            *v = (i * 7 + 3) as u8;
        }
        let frames = patchify_rgb_tubelet(&[&rgb], w, h).unwrap();
        assert_eq!(frames.len(), 4 * 1536);
        let one = patchify_rgb(&rgb, w, h, 1).unwrap();
        assert_eq!(one, frames, "the shared layout and the tubelet loop agree on a still frame");
        assert_eq!(patchify_rgb_frames(&[&rgb], w, h).unwrap(), vec![frames.clone()]);
        // inner order: index = ((c * 2 + t) * 16 + r) * 16 + col, and t = 0 and t = 1 are the same frame
        let expects = |tok: usize, c: usize, _ti: usize, r: usize, col: usize| -> u16 {
            let (a, b) = ((tok % 4) / 2, tok % 2);
            let (py, px) = (ps * a + r, ps * b + col);
            let byte = rgb[(py * w + px) * 3 + c];
            normalise_byte(byte, IMAGE_MEAN, IMAGE_STD)
        };
        for tok in 0..4 {
            for c in 0..3 {
                for ti in 0..2 {
                    for r in [0usize, 5, 15] {
                        for col in [0usize, 7, 15] {
                            let i = tok * 1536 + ((c * 2 + ti) * 16 + r) * 16 + col;
                            assert_eq!(frames[i], expects(tok, c, ti, r, col), "tok {tok} c {c} t {ti} r {r} col {col}");
                        }
                    }
                }
            }
        }
        // two frames: ti selects the frame
        let mut rgb2 = rgb.clone();
        for (i, v) in rgb2.iter_mut().enumerate() {
            *v = (i * 3 + 11) as u8;
        }
        let tube = patchify_rgb_tubelet(&[&rgb, &rgb2], w, h).unwrap();
        assert_eq!(tube.len(), 4 * 1536);
        for tok in 0..4 {
            let (a, b) = ((tok % 4) / 2, tok % 2);
            let at = ((ps * a) * w + ps * b) * 3;
            let i0 = tok * 1536; // c=0, t=0, r=0, col=0
            let i1 = tok * 1536 + 256; // c=0, t=1 (one 16x16 plane)
            assert_eq!(tube[i0], normalise_byte(rgb[at], IMAGE_MEAN, IMAGE_STD));
            assert_eq!(tube[i1], normalise_byte(rgb2[at], IMAGE_MEAN, IMAGE_STD));
        }
        // a video of frames splits into two-frame tubelets; an odd count repeats the last frame
        let tubes = patchify_rgb_frames(&[&rgb, &rgb2, &rgb], w, h).unwrap();
        assert_eq!(tubes.len(), 2);
        assert_eq!(tubes[0], tube);
        assert_eq!(tubes[1], patchify_rgb_tubelet(&[&rgb, &rgb], w, h).unwrap());
        assert!(patchify_rgb_tubelet(&[&rgb, &rgb2, &rgb], w, h).unwrap_err().to_string().contains("1..=2 frames"));
        assert!(patchify_rgb_tubelet(&[&rgb], 30, 32).unwrap_err().to_string().contains("multiple of 32"));
        assert!(patchify_rgb(&rgb, 32, 30, 1).is_err());
        assert!(patchify_rgb_tubelet(&[&rgb[..10]], w, h).unwrap_err().to_string().contains("RGB"));
    }

    #[test]
    fn the_axial_rope_mirror_matches_the_reference_recomposition_formula() {
        // modeling_lfm3_vl.py:107-134 + 144-155: inv_freq = 1/(1e6^(arange(0,32,2)/32)) (16 per axis);
        // h and w freqs concatenated and doubled; split-half rotate over the whole 64 dims.
        let head_dim = 64usize;
        let half = head_dim / 2;
        let theta = 1e6f32;
        let inv: Vec<f32> = (0..16).map(|k| 1.0 / theta.powf((2 * k) as f32 / 32.0)).collect();
        let (ph, pw) = (3i32, 7i32);
        let mut cos = vec![1f32; head_dim];
        let mut sin = vec![0f32; head_dim];
        for d in 0..half {
            let ang = if d < 16 { ph as f32 * inv[d] } else { pw as f32 * inv[d - 16] };
            cos[d] = ang.cos();
            sin[d] = ang.sin();
        }
        for d in 0..half {
            cos[half + d] = cos[d];
            sin[half + d] = sin[d];
        }
        let gamma = vec![f32_to_bf16(1.0); head_dim];
        let x: Vec<u16> = (0..head_dim).map(|d| f32_to_bf16(0.1 * (d as f32) - 2.0)).collect();
        let q_in: Vec<u16> = x.clone();
        let k_in: Vec<u16> = x.clone();
        let (q_out, k_out) =
            lops::vision_qk_axial_rope_host(&q_in, &k_in, &gamma, &gamma, &[ph], &[pw], 1, 1, 1, head_dim, 1e-5, theta);
        assert_eq!(q_out, k_out);
        // RMSNorm (raw gamma = 1): x * rsqrt(mean(x^2) + eps)
        let xf: Vec<f32> = x.iter().map(|&b| bf16_to_f32(b)).collect();
        let inv_rms = 1.0 / ((xf.iter().map(|v| v * v).sum::<f32>() / head_dim as f32) + 1e-5).sqrt();
        let nrm: Vec<f32> = xf.iter().map(|v| v * inv_rms).collect();
        for d in 0..head_dim {
            let partner = nrm[d ^ half];
            let r = if d < half { nrm[d] * cos[d] - partner * sin[d] } else { nrm[d] * cos[d] + partner * sin[d] };
            assert_eq!(q_out[d], f32_to_bf16(r), "dim {d}");
        }
    }

    #[test]
    fn bf16_residual_and_swiglu_round_like_the_reference_tensors() {
        let a = [f32_to_bf16(1.0), f32_to_bf16(-0.75)];
        let b = [f32_to_bf16(0.1), f32_to_bf16(0.25)];
        let s = add_bf16(&a, &b);
        assert_eq!(s[0], f32_to_bf16(1.1));
        assert_eq!(s[1], f32_to_bf16(-0.5));
        let mut t = a.to_vec();
        add_bf16_in_place(&mut t, &b);
        assert_eq!(t, s);
        // silu(1.0) = 0.7310586 -> bf16, times u=2 -> bf16
        let g = [f32_to_bf16(1.0), f32_to_bf16(-2.0)];
        let u = [f32_to_bf16(2.0), f32_to_bf16(1.0)];
        let out = silu_mul_bf16(&g, &u);
        let silu = |x: f32| x / (1.0 + (-x).exp());
        assert_eq!(out[0], f32_to_bf16(bf16_to_f32(f32_to_bf16(silu(1.0))) * 2.0));
        assert_eq!(out[1], f32_to_bf16(bf16_to_f32(f32_to_bf16(silu(-2.0))) * 1.0));
        // the linear's bias is added in fp32 before the single rounding
        let x = [f32_to_bf16(1.0), f32_to_bf16(1.0)];
        let w = [f32_to_bf16(1.0), f32_to_bf16(1.0), f32_to_bf16(2.0), f32_to_bf16(-1.0)];
        let bias = [f32_to_bf16(0.5), f32_to_bf16(1.0)];
        assert_eq!(linear_bf16_cpu(&x, 1, 2, &w, 2, Some(&bias)), vec![f32_to_bf16(2.5), f32_to_bf16(2.0)]);
    }

    #[test]
    fn forward_cpu_on_a_tiny_tower_is_finite_deterministic_and_the_right_shape() {
        let g = tiny();
        let w = synthetic_host(&g);
        let frames = [FrameShape { height: 4, width: 4 }, FrameShape { height: 2, width: 6 }];
        let batch = VisionBatch::new(&g, &frames).unwrap();
        assert_eq!((batch.rows, batch.merged), (16 + 12, 4 + 3));
        let mut patches = vec![0u16; batch.rows * g.patch_dim()];
        for (i, p) in patches.iter_mut().enumerate() {
            *p = f32_to_bf16((((i * 37) % 101) as f32 / 101.0 - 0.5) * 0.2);
        }
        let out = forward_cpu(&g, &w, &patches, &frames).unwrap();
        assert_eq!(out.tokens, batch.merged);
        assert_eq!(out.tower.len(), batch.rows * g.hidden);
        assert_eq!(out.features.len(), batch.merged * g.out_hidden);
        assert!(out.tower.iter().all(|&b| bf16_to_f32(b).is_finite()), "the tower output is finite");
        assert!(out.features.iter().any(|&b| b != 0), "the projector produced non-zero rows");
        let again = forward_cpu(&g, &w, &patches, &frames).unwrap();
        assert_eq!(again, out, "the CPU reference is deterministic");
        // the frame count does not change a frame's own output... except through the shared batch, which is per frame:
        // a single frame of the same shape gives the same rows for those tokens (the conv and attention are per frame).
        let out0 = forward_cpu(&g, &w, &patches[..16 * g.patch_dim()], &frames[..1]).unwrap();
        assert_eq!(out0.features.len(), 4 * g.out_hidden);
        assert!(out0.features.iter().any(|&b| b != 0));
        // a wrong patch count and a wrong layer count are named errors
        assert!(forward_cpu(&g, &w, &patches[..3], &frames).unwrap_err().contains("patch values"));
        let mut short = w.clone();
        short.layers.pop();
        assert!(forward_cpu(&g, &short, &patches, &frames).unwrap_err().contains("weight layers"));
    }

    #[test]
    fn forward_cpu_with_a_wide_geometry_matches_the_constants_the_device_path_bakes_in() {
        // The 1024-wide shapes (no device): one 2x2 block, heads 16 / kv 8, inter 2560, a 4096 -> 2048 projector.
        // This is a structural smoke test of the shapes at the real widths (linear k % 256 == 0 for the GPU GEMM).
        let g = VisionGeometry::lfm3_vl_2b();
        for k in
            [g.patch_dim(), g.hidden, g.intermediate, g.projector_in(), g.projector_hidden, g.out_hidden, g.q_dim(), g.kv_dim()]
        {
            assert_eq!(k % 256, 0, "{k} is a multiple of 256 for bf16_linear");
        }
        assert_eq!(tower_tensor_specs(&g).len(), 132);
        // the projector's reshape: LayerNorm output is flat [rows, hidden] and every 4 rows are one [4096] input row
        assert_eq!(g.merge_area() * g.hidden, g.projector_in());
        // one call's scratch: 4 hidden-width buffers (x, xn, op, out), the wide buffer (max(3 * hidden, q_dim)),
        // three kv-width (k, v, k_rot), one q-width (q_rot) and two intermediate-width (inter_a, inter_b), bf16
        assert_eq!(
            Scratch::bytes(&g, 1),
            (4 * g.hidden + (3 * g.hidden).max(g.q_dim()) + 3 * g.kv_dim() + g.q_dim() + 2 * g.intermediate) as u64 * 2
        );
        assert_eq!(Scratch::bytes(&g, 1), 29_696, "14,848 bf16 values per patch row");
    }

    /// The memory model prices exactly the scratch the tower allocates: `memory::vision_scratch_bytes` at
    /// `tokens * merge^2` patch rows is `vision::Scratch::bytes` of the same row count, to the byte.
    #[test]
    fn the_memory_model_prices_the_scratch_the_tower_allocates() {
        let c = real_vl();
        let g = VisionGeometry::lfm3_vl_2b();
        for tokens in [64usize, 256, 1024, 4096] {
            let rows = tokens * g.merge_area();
            assert_eq!(
                super::super::memory::vision_scratch_bytes(&c, tokens),
                Scratch::bytes(&g, rows),
                "{tokens} tokens ({rows} patch rows)"
            );
        }
        assert_eq!(super::super::memory::vision_scratch_bytes(&c, 4096), 486_539_264);
        assert_eq!(super::super::memory::vision_scratch_bytes(&c, 4096), Scratch::bytes(&g, 16_384));
        assert_eq!(Scratch::bytes(&g, 16_384), 16_384 * 29_696);
    }

    #[test]
    fn the_preprocessing_family_is_lfm3_and_its_id_is_its_own() {
        use gb_vision::preprocessor::ImagePreprocessor;
        let p = Lfm3VisionPreprocessing::lfm3_vl_2b();
        assert_eq!(p.family(), "lfm3-vl");
        assert!(p.id().starts_with("lfm3-vl-v1:p16m2t2:px65536-16777216:"));
        assert_eq!(p.0.patch_size, 16);
        assert_eq!(p.0.temporal_patch_size, 2);
        assert_eq!(p.0.merge_size, 2);
        assert_eq!((p.0.min_pixels, p.0.max_pixels), (65_536, 16_777_216));
        assert_eq!((p.0.mean, p.0.std), ([0.5; 3], [0.5; 3]));
        // A 32x32 image is below the 65,536-pixel minimum, so `smart_resize` raises it to 256x256: 16x16 patches,
        // 64 merged tokens.
        let img = gb_vision::Rgb { width: 32, height: 32, data: vec![128u8; 32 * 32 * 3] };
        let plan = p.plan(32, 32).unwrap();
        assert_eq!((plan.grid, plan.tokens, plan.canvas), ((1, 16, 16), 64, (256, 256)));
        let pre = p.preprocess(&img).unwrap();
        assert_eq!((pre.grid, pre.patch_dim, pre.patches.len()), ((1, 16, 16), 1536, 256 * 1536));
        // byte-identical patch tensor to the shared Qwen3.8 preprocessing (same parameters, same layout)
        let q = gb_vision::Preprocessing::qwen38();
        let qpre = <gb_vision::Preprocessing as ImagePreprocessor>::preprocess(&q, &img).unwrap();
        assert_eq!((qpre.grid, &qpre.patches), (pre.grid, &pre.patches));
        // the preprocessing's FP16 patches rounded to BF16 are what patchify_rgb produces on the 256x256 canvas
        // (within the FP16 intermediate's extra rounding)
        let bf16: Vec<u16> = pre.patches.iter().map(|&h| f16_bits_to_bf16(h)).collect();
        let direct = patchify_rgb(&vec![128u8; 256 * 256 * 3], 256, 256, 1).unwrap();
        assert_eq!(direct.len(), bf16.len());
        // 128/255 normalises to 0.003921569, a tie for BF16 rounding: the FP16 intermediate can land one BF16 ulp
        // away from the direct float32 -> BF16 rounding, never more.
        let worst = bf16.iter().zip(&direct).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
        assert!(worst <= 1, "the fp16 intermediate moved a value by {worst} bf16 ulps");
    }
}
