//! The Muse-Glimmer BF16 vision tower (`MuseGlimmerVisionModel` + adapter + projection + `perception_emb_norm`), its
//! per-image geometry (window partition, bilinear position resampling taps, axial 2-D RoPE positions, pixel shuffle), the
//! device buffers it owns, and its exact byte pricing for the memory model.
//!
//! One `encode` uploads the preprocessed patches and a few small int32/float32 metadata arrays, then runs every stage on
//! the GPU stream with no CPU round-trips: patch embedding (cuBLAS BF16->FP32) -> bilinear position add -> `ln_pre` ->
//! window gather -> 50 ViT layers (pre-norm, q/k/v, axial 2-D RoPE, bidirectional segment flash attention, `proj` +
//! residual, pre-norm, `fc1` + exact-erf GELU, `fc2` + residual) -> inverse window gather -> `ln_post` -> pixel shuffle
//! (channel-major `[N, 6144]`) -> adapter (`gelu(fc2(gelu(fc1(x))))`, no bias) -> `vision_projection` (`4096 -> 6656`,
//! no bias) -> weightless RMSNorm (`perception_emb_norm`, eps 1e-5) -> BF16 features `[N, 6656]`.

use super::config::{self, VisionConfig, VisionLayerType};
use super::inventory;
use crate::error::ModelError;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use gb_cuda::muse_glimmer::vision as mgvis;
use gb_cuda::rt::{DevBuf, HostStage, Stream};

/// Patches merged into one language-model token (`2 x 2`).
pub const PATCHES_PER_TOKEN: usize = config::VISION_MERGE * config::VISION_MERGE;
/// Most language-model tokens one image may occupy (the processor's cap and the tower scratch's token budget).
pub const MAX_IMAGE_TOKENS: usize = 4096;
/// Values of one raw patch (`2 x 3 x 14 x 14`).
pub const PATCH_DIM: usize = config::VISION_PATCH_DIM;
/// Feature width of one merged token (the language model's hidden width).
pub const OUT_HIDDEN: usize = config::HIDDEN;
/// Bytes of one merged token's BF16 features.
pub const FEATURE_ROW_BYTES: usize = OUT_HIDDEN * 2;

/// The effective per-image token cap: the requested budget, at most the processor's 4,096.
pub fn image_token_cap(_cfg: &config::MuseGlimmerConfig, requested: usize) -> usize {
    requested.clamp(1, MAX_IMAGE_TOKENS)
}

/// BF16 bytes of every vision weight tensor of a multimodal pack (sum of the 809 tensor sizes).
pub fn weight_bytes() -> u64 {
    inventory::vision_recipe().iter().map(|p| p.shape.iter().map(|&d| d as u64).product::<u64>() * 2).sum()
}

/// Bytes of feature storage for one image of at most `tokens` merged tokens.
pub fn feature_bytes(tokens: usize) -> u64 {
    tokens as u64 * FEATURE_ROW_BYTES as u64
}

/// The named device scratch buffers of one tower, sized for `max_patches` patches: `(name, bytes)`. [`scratch_bytes`]
/// sums the same list, so the memory model and the allocation cannot drift apart.
pub fn scratch_items(max_patches: usize) -> Vec<(&'static str, u64)> {
    let p = max_patches as u64;
    let n = p / PATCHES_PER_TOKEN as u64;
    let h = config::VISION_HIDDEN as u64;
    let inter = config::VISION_INTERMEDIATE as u64;
    vec![
        ("patches", p * PATCH_DIM as u64 * 2),
        ("gemm_f32", p * inter.max(config::VISION_OUT_HIDDEN as u64) * 4),
        ("h", p * h * 2),
        ("hw", p * h * 2),
        ("xn", p * h * 2),
        ("q", p * h * 2),
        ("k", p * h * 2),
        ("v", p * h * 2),
        ("attn", p * h * 2),
        ("fc1", p * inter * 2),
        ("x6144", n * 6144 * 2),
        ("adapter4096", n * 4096 * 2),
        ("win_index", p * 4),
        ("inv_index", p * 4),
        ("pos0", p * 4),
        ("pos1", p * 4),
        ("taps", p * 16),
        ("tap_weights", p * 16),
        ("shuffle", p * 4),
        ("cu_full", 1024),
        ("cu_window", 1024),
        ("inv_freq", 96),
        ("gemm_ws", mgvis::GEMM_WORKSPACE as u64),
        ("attn_ws", mgvis::ATTENTION_WS_BYTES as u64),
        ("attn_counter", 64),
        ("attn_prob", mgvis::ATTENTION_PROB_BYTES as u64),
    ]
}

/// Bytes the tower's scratch buffers occupy for `max_patches` patches.
pub fn scratch_bytes(max_patches: usize) -> u64 {
    scratch_items(max_patches).iter().map(|x| x.1).sum()
}

/// Per-axis bilinear taps and weights into a `side`-entry table for `index` on an axis of `size`, half-pixel centres
/// (`align_corners=False`, zero padding), in float32 as `vision_utils._interpolation_axis_taps_weights` computes them.
fn axis_taps(index: usize, size: usize, side: usize) -> ([i32; 2], [f32; 2]) {
    let idx = index as f32;
    let size = size as f32;
    let src = (idx + 0.5f32) * (side as f32) / size - 0.5f32;
    let fl = src.floor();
    let mut taps = [0i32; 2];
    let mut w = [0f32; 2];
    for j in 0..2usize {
        let raw = fl as i64 + j as i64;
        let dist = (src - fl - j as f32).abs();
        let mut ww = (1.0f32 - dist).max(0.0f32);
        if raw < 0 || raw > (side as i64 - 1) {
            ww = 0.0;
        }
        taps[j] = raw.clamp(0, side as i64 - 1) as i32;
        w[j] = ww;
    }
    (taps, w)
}

/// Everything about one image's patch grid `(gh, gw)` the tower kernels need.
#[derive(Debug, PartialEq)]
pub struct VisionGeometry {
    pub gh: usize,
    pub gw: usize,
    pub patches: usize,
    pub merged: usize,
    /// Window permutation: window-order row `pos` holds raster patch `window_index[pos]` (window side 32 patches).
    pub window_index: Vec<i32>,
    /// Inverse permutation: raster patch `r` sits at window-order row `inv_index[r]`.
    pub inv_index: Vec<i32>,
    /// Segment offsets of the windowed attention in window order (`windows + 1` entries).
    pub cu_window: Vec<i32>,
    /// Segment offsets of the global attention: `[0, P]`.
    pub cu_full: Vec<i32>,
    /// RoPE position axes `(w + 1, h + 1)` in window order (`position_ids.flip(-1) + 1`, gathered by `window_index`).
    pub pos0: Vec<i32>,
    pub pos1: Vec<i32>,
    /// Bilinear position resampling taps (4 per raster patch) into the flattened 32x32 table.
    pub taps: Vec<i32>,
    /// Bilinear position resampling weights (float32, 4 per raster patch).
    pub tap_weights: Vec<f32>,
    /// Pixel-shuffle source row per output row and merge sub-position (`4 * merged` raster indices).
    pub shuffle: Vec<i32>,
    /// Axial RoPE frequencies: 24 values `theta^(-2k/96)` (48 dims per axis).
    pub inv_freq: Vec<f32>,
}

/// Window side in patches: `448 / 14 = 32` (`window_size = 448`, `spatial_merge_size = 1` in the window partition).
pub const WINDOW_PATCHES: usize = 32;

impl VisionGeometry {
    pub fn new(gh: usize, gw: usize) -> Self {
        let patches = gh * gw;
        let merged = patches / PATCHES_PER_TOKEN;
        let mut window_index = Vec::with_capacity(patches);
        let mut cu_window = vec![0i32];
        for r0 in (0..gh).step_by(WINDOW_PATCHES) {
            let rh = WINDOW_PATCHES.min(gh - r0);
            for c0 in (0..gw).step_by(WINDOW_PATCHES) {
                let cw = WINDOW_PATCHES.min(gw - c0);
                for r in r0..r0 + rh {
                    for c in c0..c0 + cw {
                        window_index.push((r * gw + c) as i32);
                    }
                }
                cu_window.push(window_index.len() as i32);
            }
        }
        let mut inv_index = vec![0i32; patches];
        for (pos, &r) in window_index.iter().enumerate() {
            inv_index[r as usize] = pos as i32;
        }
        let mut pos0 = Vec::with_capacity(patches);
        let mut pos1 = Vec::with_capacity(patches);
        for &r in &window_index {
            let (h, w) = (r as usize / gw, r as usize % gw);
            pos0.push(w as i32 + 1);
            pos1.push(h as i32 + 1);
        }
        let side = config::VISION_POS_SIDE;
        let mut taps = Vec::with_capacity(patches * 4);
        let mut tap_weights = Vec::with_capacity(patches * 4);
        for within in 0..patches {
            // the transpose the upstream passes (`grid_thw[:, [0, 2, 1]]`): heights = gw, widths = gh, merge 1
            let (row, col) = (within / gh, within % gh);
            let (ht, hw) = axis_taps(row, gw, side);
            let (wt, ww) = axis_taps(col, gh, side);
            // oracle flatten: (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
            // -> h0w0, h0w1, h1w0, h1w1 (h outer, w inner)
            for i in 0..2 {
                for j in 0..2 {
                    taps.push(ht[i] * side as i32 + wt[j]);
                    tap_weights.push(hw[i] * ww[j]);
                }
            }
        }
        let mut shuffle = Vec::with_capacity(patches);
        for br in 0..gh / 2 {
            for bc in 0..gw / 2 {
                for mr in 0..2 {
                    for mc in 0..2 {
                        shuffle.push(((br * 2 + mr) * gw + bc * 2 + mc) as i32);
                    }
                }
            }
        }
        // The upstream rotary buffer is created float32 but a `.to(bfloat16)` of the model (the reference oracle and the
        // bf16 tower both) casts buffers too; forward upcasts it back to float32. The axial frequencies therefore carry
        // the BF16-rounded values (e.g. 10000^(-1/24) = 0.6796875), and the kernel multiplies by those exact floats.
        let inv_freq: Vec<f32> = (0..24)
            .map(|k| {
                let v = 1.0f32 / config::VISION_ROPE_THETA.powf((2 * k) as f64 / 48.0) as f32;
                let b = gb_vision::f32_to_bf16_bits(v);
                f32::from_bits((b as u32) << 16)
            })
            .collect();
        Self {
            gh,
            gw,
            patches,
            merged,
            window_index,
            inv_index,
            cu_window,
            cu_full: vec![0, patches as i32],
            pos0,
            pos1,
            taps,
            tap_weights,
            shuffle,
            inv_freq,
        }
    }
}

/// One vision layer's BF16 weights.
pub struct VisionLayer {
    pub norm1_w: DevBuf,
    pub norm1_b: DevBuf,
    pub norm2_w: DevBuf,
    pub norm2_b: DevBuf,
    pub q_w: DevBuf,
    pub q_b: DevBuf,
    pub k_w: DevBuf,
    pub k_b: DevBuf,
    pub v_w: DevBuf,
    pub v_b: DevBuf,
    pub proj_w: DevBuf,
    pub proj_b: DevBuf,
    pub fc1_w: DevBuf,
    pub fc1_b: DevBuf,
    pub fc2_w: DevBuf,
    pub fc2_b: DevBuf,
}

/// Every BF16 weight the vision tower, adapter, projection use (809 tensors), with its total byte count.
pub struct MuseGlimmerVisionWeights {
    pub patch_w: DevBuf,
    pub pos_table: DevBuf,
    pub ln_pre_w: DevBuf,
    pub ln_pre_b: DevBuf,
    pub layers: Vec<VisionLayer>,
    pub ln_post_w: DevBuf,
    pub ln_post_b: DevBuf,
    pub adapter_fc1: DevBuf,
    pub adapter_fc2: DevBuf,
    pub projection: DevBuf,
    pub bytes: usize,
}

impl MuseGlimmerVisionWeights {
    /// Read every vision tensor of `pack` and upload it in a pipeline of its own.
    pub fn load(pack: &Pack, cfg: &VisionConfig, progress: impl FnMut(usize, usize)) -> Result<Self, ModelError> {
        let mut ctx = LoadCtx::from_env();
        let w = Self::declare(&mut ctx, pack, cfg, progress)?;
        ctx.finish()?;
        Ok(w)
    }

    pub fn declare<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        cfg: &VisionConfig,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self, ModelError> {
        let h = cfg.hidden;
        let inter = cfg.intermediate;
        let mut bytes = 0usize;
        let mut get = |ctx: &mut LoadCtx<'p>, name: &str, shape: &[usize], bytes: &mut usize| -> Result<DevBuf, ModelError> {
            let b = ctx.raw16(pack, name, "BF16", shape)?;
            *bytes += b.bytes();
            Ok(b)
        };
        let tower = "model.vision_tower";
        let patch_w = get(ctx, inventory::VISION_PATCH_EMBED, &[h, config::VISION_PATCH_DIM], &mut bytes)?;
        let pos_table =
            get(ctx, inventory::VISION_POS_TABLE, &[config::VISION_POS_SIDE * config::VISION_POS_SIDE, h], &mut bytes)?;
        let ln_pre_w = get(ctx, &format!("{tower}.ln_pre.weight"), &[h], &mut bytes)?;
        let ln_pre_b = get(ctx, &format!("{tower}.ln_pre.bias"), &[h], &mut bytes)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("{tower}.layers.{l}.");
            let lay = VisionLayer {
                norm1_w: get(ctx, &format!("{p}norm1.weight"), &[h], &mut bytes)?,
                norm1_b: get(ctx, &format!("{p}norm1.bias"), &[h], &mut bytes)?,
                norm2_w: get(ctx, &format!("{p}norm2.weight"), &[h], &mut bytes)?,
                norm2_b: get(ctx, &format!("{p}norm2.bias"), &[h], &mut bytes)?,
                q_w: get(ctx, &format!("{p}attn.q_proj.weight"), &[h, h], &mut bytes)?,
                q_b: get(ctx, &format!("{p}attn.q_proj.bias"), &[h], &mut bytes)?,
                k_w: get(ctx, &format!("{p}attn.k_proj.weight"), &[h, h], &mut bytes)?,
                k_b: get(ctx, &format!("{p}attn.k_proj.bias"), &[h], &mut bytes)?,
                v_w: get(ctx, &format!("{p}attn.v_proj.weight"), &[h, h], &mut bytes)?,
                v_b: get(ctx, &format!("{p}attn.v_proj.bias"), &[h], &mut bytes)?,
                proj_w: get(ctx, &format!("{p}attn.proj.weight"), &[h, h], &mut bytes)?,
                proj_b: get(ctx, &format!("{p}attn.proj.bias"), &[h], &mut bytes)?,
                fc1_w: get(ctx, &format!("{p}mlp.fc1.weight"), &[inter, h], &mut bytes)?,
                fc1_b: get(ctx, &format!("{p}mlp.fc1.bias"), &[inter], &mut bytes)?,
                fc2_w: get(ctx, &format!("{p}mlp.fc2.weight"), &[h, inter], &mut bytes)?,
                fc2_b: get(ctx, &format!("{p}mlp.fc2.bias"), &[h], &mut bytes)?,
            };
            layers.push(lay);
            progress(l + 1, cfg.layers);
        }
        let ln_post_w = get(ctx, &format!("{tower}.ln_post.weight"), &[h], &mut bytes)?;
        let ln_post_b = get(ctx, &format!("{tower}.ln_post.bias"), &[h], &mut bytes)?;
        let adapter_fc1 =
            get(ctx, inventory::VISION_ADAPTER_FC1, &[config::VISION_PROJECTOR_HIDDEN, config::VISION_OUT_HIDDEN], &mut bytes)?;
        let adapter_fc2 = get(
            ctx,
            inventory::VISION_ADAPTER_FC2,
            &[config::VISION_PROJECTOR_HIDDEN, config::VISION_PROJECTOR_HIDDEN],
            &mut bytes,
        )?;
        let projection = get(ctx, inventory::VISION_PROJECTION, &[config::HIDDEN, config::VISION_PROJECTOR_HIDDEN], &mut bytes)?;
        Ok(Self {
            patch_w,
            pos_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1,
            adapter_fc2,
            projection,
            bytes,
        })
    }
}

struct Scratch {
    patches: DevBuf,
    gemm_f32: DevBuf,
    h: DevBuf,
    hw: DevBuf,
    xn: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    attn: DevBuf,
    fc1: DevBuf,
    x6144: DevBuf,
    adapter4096: DevBuf,
    win_index: DevBuf,
    inv_index: DevBuf,
    pos0: DevBuf,
    pos1: DevBuf,
    taps: DevBuf,
    tap_weights: DevBuf,
    shuffle: DevBuf,
    cu_full: DevBuf,
    cu_window: DevBuf,
    inv_freq: DevBuf,
    gemm_ws: DevBuf,
    attn_ws: DevBuf,
    attn_counter: DevBuf,
    attn_prob: DevBuf,
}

impl Scratch {
    fn new(max_patches: usize) -> Result<Self, ModelError> {
        let items = scratch_items(max_patches);
        let mut it = items.iter();
        let mut next = || -> Result<DevBuf, ModelError> {
            let (_, bytes) = it.next().ok_or_else(|| ModelError::Config("muse vision scratch list short".into()))?;
            DevBuf::zeroed_view(*bytes as usize).map_err(ModelError::from)
        };
        let s = Self {
            patches: next()?,
            gemm_f32: next()?,
            h: next()?,
            hw: next()?,
            xn: next()?,
            q: next()?,
            k: next()?,
            v: next()?,
            attn: next()?,
            fc1: next()?,
            x6144: next()?,
            adapter4096: next()?,
            win_index: next()?,
            inv_index: next()?,
            pos0: next()?,
            pos1: next()?,
            taps: next()?,
            tap_weights: next()?,
            shuffle: next()?,
            cu_full: next()?,
            cu_window: next()?,
            inv_freq: next()?,
            gemm_ws: next()?,
            attn_ws: next()?,
            attn_counter: next()?,
            attn_prob: next()?,
        };
        Ok(s)
    }
}

/// The vision tower on the GPU: the 809 BF16 weights and scratch sized for `max_patches`, running a whole image through
/// all 50 layers + adapter + projection + `perception_emb_norm` on one stream.
pub struct MuseGlimmerVisionTower {
    pub weights: MuseGlimmerVisionWeights,
    pub max_patches: usize,
    layer_types: Vec<VisionLayerType>,
    scratch: Scratch,
}

impl MuseGlimmerVisionTower {
    /// Wrap loaded weights for images of at most `max_patches` patches (scratch allocated and zeroed here).
    pub fn new(weights: MuseGlimmerVisionWeights, cfg: &VisionConfig, max_patches: usize) -> Result<Self, ModelError> {
        if weights.bytes as u64 != weight_bytes() {
            return Err(ModelError::Config(format!(
                "muse vision weights: loaded {} bytes, the recipe prices {}",
                weights.bytes,
                weight_bytes()
            )));
        }
        let scratch = Scratch::new(max_patches)?;
        Ok(Self { weights, max_patches, layer_types: cfg.layer_types.clone(), scratch })
    }

    /// Encode one still image's preprocessed BF16 patches (`[gh*gw, 1176]`) into `out` (`[gh*gw/4, 6656]` BF16, already
    /// RMS-normalised), leaving the stream drained. Every stage runs on `st`; only patches and metadata are uploaded.
    pub fn encode(&mut self, patches: &[u16], grid: (usize, usize), out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        let (gh, gw) = grid;
        if gh == 0 || gw == 0 || gh % 2 != 0 || gw % 2 != 0 {
            return Err(ModelError::Request(format!("muse vision: grid {gh}x{gw} is not a positive even patch grid")));
        }
        let geo = VisionGeometry::new(gh, gw);
        let p = geo.patches;
        if p > self.max_patches {
            return Err(ModelError::Request(format!(
                "muse vision: image of {p} patches exceeds the tower's {}-patch scratch",
                self.max_patches
            )));
        }
        if patches.len() != p * PATCH_DIM {
            return Err(ModelError::Request(format!(
                "muse vision: {} patch values, expected {p} patches of {PATCH_DIM}",
                patches.len()
            )));
        }
        let n = geo.merged;
        if out.bytes() < n * FEATURE_ROW_BYTES {
            return Err(ModelError::Config(format!(
                "muse vision: output buffer {} bytes, need {}",
                out.bytes(),
                n * FEATURE_ROW_BYTES
            )));
        }
        let w = &self.weights;
        let g = &mut self.scratch;
        let h = config::VISION_HIDDEN;
        let inter = config::VISION_INTERMEDIATE;
        let eps = config::VISION_LN_EPS as f32;

        // Upload patches + per-image metadata (all small except the patches).
        let mut stage = HostStage::new();
        stage.upload(&mut g.patches, patches, st)?;
        stage.upload(&mut g.win_index, &geo.window_index, st)?;
        stage.upload(&mut g.inv_index, &geo.inv_index, st)?;
        stage.upload(&mut g.pos0, &geo.pos0, st)?;
        stage.upload(&mut g.pos1, &geo.pos1, st)?;
        stage.upload(&mut g.taps, &geo.taps, st)?;
        stage.upload(&mut g.tap_weights, &geo.tap_weights, st)?;
        stage.upload(&mut g.shuffle, &geo.shuffle, st)?;
        stage.upload(&mut g.cu_full, &geo.cu_full, st)?;
        stage.upload(&mut g.cu_window, &geo.cu_window, st)?;
        stage.upload(&mut g.inv_freq, &geo.inv_freq, st)?;
        let nwin = geo.cu_window.len() - 1;

        use mgvis as mv;
        // 1. patch embedding -> + bilinear position table -> ln_pre -> window gather
        mv::gemm(&g.patches, PATCH_DIM, &w.patch_w, &mut g.gemm_f32, h, p, PATCH_DIM, h, &mut g.gemm_ws, st)?;
        mv::pos_add(&g.gemm_f32, &w.pos_table, &g.taps, &g.tap_weights, &mut g.h, p, st)?;
        mv::layernorm(&g.h, &w.ln_pre_w, &w.ln_pre_b, &mut g.xn, p, h, eps, st)?;
        mv::gather(&g.xn, &g.win_index, &mut g.hw, p, h, st)?;

        // 2. 50 layers in window order
        for (i, l) in w.layers.iter().enumerate() {
            let full = self.layer_types[i] == VisionLayerType::FullAttention;
            mv::layernorm(&g.hw, &l.norm1_w, &l.norm1_b, &mut g.xn, p, h, eps, st)?;
            mv::gemm(&g.xn, h, &l.q_w, &mut g.gemm_f32, h, p, h, h, &mut g.gemm_ws, st)?;
            mv::bias_round(&g.gemm_f32, Some(&l.q_b), &mut g.q, p, h, st)?;
            mv::gemm(&g.xn, h, &l.k_w, &mut g.gemm_f32, h, p, h, h, &mut g.gemm_ws, st)?;
            mv::bias_round(&g.gemm_f32, Some(&l.k_b), &mut g.k, p, h, st)?;
            mv::gemm(&g.xn, h, &l.v_w, &mut g.gemm_f32, h, p, h, h, &mut g.gemm_ws, st)?;
            mv::bias_round(&g.gemm_f32, Some(&l.v_b), &mut g.v, p, h, st)?;
            mv::rope(&mut g.q, &mut g.k, &g.pos0, &g.pos1, &g.inv_freq, p, mv::HEADS, st)?;
            if full && p > 2048 && (p % 16) != 0 {
                mv::attention_tail(
                    &g.q,
                    &g.k,
                    &g.v,
                    &mut g.attn,
                    &g.cu_full,
                    p,
                    &mut g.attn_ws,
                    &mut g.attn_prob,
                    &mut g.gemm_ws,
                    st,
                )?;
            } else if full {
                mv::attention(&g.q, &g.k, &g.v, &mut g.attn, &g.cu_full, 1, p, &mut g.attn_ws, &mut g.attn_counter, st)?;
            } else {
                mv::attention(&g.q, &g.k, &g.v, &mut g.attn, &g.cu_window, nwin, p, &mut g.attn_ws, &mut g.attn_counter, st)?;
            }
            mv::gemm(&g.attn, h, &l.proj_w, &mut g.gemm_f32, h, p, h, h, &mut g.gemm_ws, st)?;
            mv::bias_round_resid(&g.gemm_f32, Some(&l.proj_b), &mut g.hw, p, h, st)?;
            mv::layernorm(&g.hw, &l.norm2_w, &l.norm2_b, &mut g.xn, p, h, eps, st)?;
            mv::gemm(&g.xn, h, &l.fc1_w, &mut g.gemm_f32, inter, p, h, inter, &mut g.gemm_ws, st)?;
            mv::fc1_gelu(&g.gemm_f32, Some(&l.fc1_b), &mut g.fc1, p, inter, st)?;
            mv::gemm(&g.fc1, inter, &l.fc2_w, &mut g.gemm_f32, h, p, inter, h, &mut g.gemm_ws, st)?;
            mv::bias_round_resid(&g.gemm_f32, Some(&l.fc2_b), &mut g.hw, p, h, st)?;
        }

        // 3. inverse window gather -> ln_post -> pixel shuffle (channel-major [N, 6144])
        mv::gather(&g.hw, &g.inv_index, &mut g.h, p, h, st)?;
        mv::layernorm(&g.h, &w.ln_post_w, &w.ln_post_b, &mut g.xn, p, h, eps, st)?;
        mv::pixel_shuffle(&g.xn, &g.shuffle, &mut g.x6144, n, h, st)?;

        // 4. adapter gelu(fc2(gelu(fc1(x)))) -> projection -> weightless RMSNorm
        mv::gemm(&g.x6144, 6144, &w.adapter_fc1, &mut g.gemm_f32, 4096, n, 6144, 4096, &mut g.gemm_ws, st)?;
        mv::fc1_gelu(&g.gemm_f32, None, &mut g.adapter4096, n, 4096, st)?;
        mv::gemm(&g.adapter4096, 4096, &w.adapter_fc2, &mut g.gemm_f32, 4096, n, 4096, 4096, &mut g.gemm_ws, st)?;
        mv::fc1_gelu(&g.gemm_f32, None, &mut g.adapter4096, n, 4096, st)?;
        mv::gemm(&g.adapter4096, 4096, &w.projection, &mut g.gemm_f32, OUT_HIDDEN, n, 4096, OUT_HIDDEN, &mut g.gemm_ws, st)?;
        mv::bias_round(&g.gemm_f32, None, &mut g.fc1, n, OUT_HIDDEN, st)?;
        mv::rmsnorm_noscale(&g.fc1, out, n, OUT_HIDDEN, mgvis::RMS_EPS, st)?;
        stage.sync(st)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_partition_matches_the_oracle_on_rectangular_grids() {
        // grid 68x34 (ocr_480x960), window side 32: cu = [0,1024,1088,2112,2176,2304,2312]
        let g = VisionGeometry::new(68, 34);
        assert_eq!(g.cu_window, vec![0, 1024, 1088, 2112, 2176, 2304, 2312]);
        assert_eq!(g.cu_full, vec![0, 2312]);
        assert_eq!(g.window_index.len(), 2312);
        assert_eq!(&g.window_index[..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&g.window_index[2312 - 4..], &[2276, 2277, 2310, 2311]);
        // grid 40x80 (wide_1120x560): cu = [0,1024,2048,2560,2816,3072,3200]
        let w = VisionGeometry::new(40, 80);
        assert_eq!(w.cu_window, vec![0, 1024, 2048, 2560, 2816, 3072, 3200]);
        assert_eq!(w.merged, 800);
        // inverse permutation round-trip and shuffle order
        for (r, &pos) in w.inv_index.iter().enumerate() {
            assert_eq!(w.window_index[pos as usize] as usize, r);
        }
        let sq = VisionGeometry::new(16, 16);
        assert_eq!(sq.shuffle[..8], [0, 1, 16, 17, 2, 3, 18, 19]);
        assert_eq!(sq.pos0[0], 1);
        assert_eq!(sq.pos1[16], 2);
    }

    #[test]
    fn bilinear_position_taps_match_the_reference_helper_layout() {
        // grid 68x34 (passed to the helper transposed as [1, 34, 68]) — same values as the oracle probe:
        // patch 0 -> indices [0,0,0,0] weights [0,0,0,0.7137]; patch 34 -> [15,16,15,16] weights [0,0,0.2569,0.7137]
        let g = VisionGeometry::new(68, 34);
        assert_eq!(&g.taps[0..4], &[0, 0, 0, 0]);
        assert!((g.tap_weights[3] - 0.7137).abs() < 1e-4, "{}", g.tap_weights[3]);
        assert_eq!(&g.taps[34 * 4..34 * 4 + 4], &[15, 16, 15, 16]);
        assert!((g.tap_weights[34 * 4 + 2] - 0.2569).abs() < 1e-4);
        assert!((g.tap_weights[34 * 4 + 3] - 0.7137).abs() < 1e-4);
        let g2 = VisionGeometry::new(20, 40);
        assert_eq!(&g2.taps[0..4], &[0, 1, 0, 1]);
        assert_eq!(&g2.taps[40 * 4..40 * 4 + 4], &[32, 33, 64, 65]);
        assert!((g2.tap_weights[40 * 4] - 0.35).abs() < 1e-4);
        assert!((g2.tap_weights[40 * 4 + 1] - 0.15).abs() < 1e-4);
    }

    #[test]
    fn the_vision_recipe_prices_the_staged_shard() {
        // 809 BF16 tensors; exact sum from the 13-shard header
        let items = scratch_items(MAX_IMAGE_TOKENS * PATCHES_PER_TOKEN);
        assert_eq!(items.len(), 26);
        assert!(weight_bytes() > 3_500_000_000 && weight_bytes() < 3_900_000_000, "{}", weight_bytes());
        // features: 4096 tokens x 6656 x 2 bytes = 52 MiB
        assert_eq!(feature_bytes(MAX_IMAGE_TOKENS), 4096 * 6656 * 2);
        assert_eq!(
            scratch_bytes(0),
            mgvis::GEMM_WORKSPACE as u64 + 96 + 2048 + mgvis::ATTENTION_WS_BYTES as u64 + 64 + mgvis::ATTENTION_PROB_BYTES as u64
        );
    }
}
