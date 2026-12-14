//! Inkling-2-Mini 23-layer ViT vision tower (`model.visual.*`) and `ImageEncoder` bridge.
//!
//! Follows `vision.py` (`InklingVisionTower`) step for step: patch embedding (no bias) -> bilinear interpolation of the learned
//! `[G, G]` position grid at each patch's native position -> class token (`class + cls_position`) -> `ln_pre` -> 23 pre-norm blocks,
//! each with 2-D RoPE, full (non-windowed) self-attention over the image's own tokens, LayerScale (`ls_*.gamma`) and an exact-GELU
//! MLP -> 2x2 spatial merge in `(my, mx, channel)` order -> `proj_in` -> GELU -> `proj_out`.
//!
//! The EXL3 / BF16 linears run on the GPU (`linear_rows`, chunked by `MAX_DECODE_ROWS`). The per-token ops (LayerNorm, linear bias,
//! RoPE, attention, GELU, residuals) run on the host in f32, rounded to bf16 at every tensor boundary the way the reference's bf16
//! tensors round. Supports both plain BF16 (`vision_bits = None`) and EXL3-quantized (`vision_bits = Some(b)`) towers.
//!
//! The tower's stream is non-blocking, as the model's is, so nothing it reads is written on the legacy default stream: inputs go
//! up through a [`HostStage`] on the tower's stream and buffers are zeroed on it. The features are synchronised on that stream
//! before [`Inkling2VisionTower::encode_patches`] returns, so the model's stream, which reads them only after they are handed
//! over, finds them complete.

use super::config::Inkling2Config;
use super::device::{DeviceLinear, VisionDeviceWeights};
use crate::error::ModelError;
use crate::serve::{EncodedImage, FeatureBudget, ImageEncoder, LeasedFeatures};
use gb_cuda::exl3_linear::{linear_workspace_bytes, Dtype, MAX_DECODE_ROWS};
use gb_cuda::inkling2_loop;
use gb_cuda::rt::{Block, CudaError, DevBuf, HostStage, Stream};
use std::sync::Arc;

/// Encoded BF16 image features `[tokens, 2304]` resident on the GPU (immutable after encode).
pub struct Inkling2ImageFeatures {
    pub buf: DevBuf,
    pub tokens: usize,
}
// SAFETY: features are read-only once published and only read on the engine's CUDA stream.
unsafe impl Sync for Inkling2ImageFeatures {}

/// Host copies (bf16 -> f32) of one block's small tensors.
struct HostBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ls1: Vec<f32>,
    ls2: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    out_b: Vec<f32>,
    fc_b: Vec<f32>,
    proj_b: Vec<f32>,
}

/// Host copies of the tower's small tensors, read once at construction.
struct HostVision {
    /// `class_embedding + cls_position_embedding` (bf16-rounded, as the reference's sum).
    class_tok: Vec<f32>,
    /// Learned position grid `[G, G, hidden]`.
    pos_grid: Vec<f32>,
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    blocks: Vec<HostBlock>,
}

fn load_host(w: &VisionDeviceWeights) -> Result<HostVision, CudaError> {
    let get = |d: &DevBuf| -> Result<Vec<f32>, CudaError> {
        Ok(d.to_vec::<u16>()?.into_iter().map(inkling2_loop::bf16_to_f32).collect())
    };
    let class_emb = get(&w.class_embedding)?;
    let cls_pos = get(&w.cls_position_embedding)?;
    let class_tok = class_emb.iter().zip(&cls_pos).map(|(a, b)| inkling2_loop::rbf(a + b)).collect();
    let blocks = w
        .blocks
        .iter()
        .map(|b| -> Result<HostBlock, CudaError> {
            Ok(HostBlock {
                ln1_w: get(&b.ln_1_w)?,
                ln1_b: get(&b.ln_1_b)?,
                ln2_w: get(&b.ln_2_w)?,
                ln2_b: get(&b.ln_2_b)?,
                ls1: get(&b.ls_1_gamma)?,
                ls2: get(&b.ls_2_gamma)?,
                q_b: get(&b.q_bias)?,
                k_b: get(&b.k_bias)?,
                v_b: get(&b.v_bias)?,
                out_b: get(&b.out_bias)?,
                fc_b: get(&b.c_fc_bias)?,
                proj_b: get(&b.c_proj_bias)?,
            })
        })
        .collect::<Result<Vec<_>, CudaError>>()?;
    Ok(HostVision {
        class_tok,
        pos_grid: get(&w.position_embedding)?,
        ln_pre_w: get(&w.ln_pre_w)?,
        ln_pre_b: get(&w.ln_pre_b)?,
        blocks,
    })
}

/// GPU-resident Inkling-2-Mini 23-layer vision tower + projector (`proj_in` + `proj_out`).
pub struct Inkling2VisionTower {
    cfg: Inkling2Config,
    weights: VisionDeviceWeights,
    host: HostVision,
    stream: Stream,
    /// The host bytes of the copies queued on `stream`, kept until its next sync ([`HostStage`]).
    stage: HostStage,
    ws: DevBuf,
}

impl Inkling2VisionTower {
    pub fn new(cfg: Inkling2Config, weights: VisionDeviceWeights) -> Result<Self, CudaError> {
        let vc = &cfg.vision;
        let stream = Stream::new_nonblocking()?;
        let ws_bytes = linear_workspace_bytes(1024, vc.projection_hidden_dim, vc.projection_hidden_dim, 8).max(1 << 20);
        let ws = zeroed_on(ws_bytes, &stream)?;
        let host = load_host(&weights)?;
        // the weights went up on the legacy default stream, which `stream` (non-blocking) does not wait for, and the workspace's
        // zeroing is on `stream`: settle both once, at boot
        gb_cuda::rt::device_sync()?;
        Ok(Self { cfg, weights, host, stream, stage: HostStage::new(), ws })
    }

    /// Encode preprocessed native patches (`[gh * gw, 3 * patch^2]` BF16, row-major over the `gh x gw` native patch grid) into
    /// `[(gh / 2) * (gw / 2), 2304]` BF16 rows. `gh` and `gw` must be multiples of the adapter merge (2).
    pub fn encode_patches(&mut self, patches_bf16: &[u16], gh: usize, gw: usize) -> Result<(DevBuf, usize), CudaError> {
        let vc = &self.cfg.vision;
        let vh = vc.hidden;
        let vi = vc.intermediate();
        let pd = vc.projection_hidden_dim;
        let heads = vc.heads;
        let hd = vh / heads;
        let half = hd / 2;
        let patch_dim = 3 * vc.native_patch_size * vc.native_patch_size;
        let merge = vc.adapter_merge_size;
        let eps = vc.layer_norm_eps as f32;
        let grid_side = vc.posemb_grid_size;
        let lm_hidden = self.cfg.hidden;
        let p = gh * gw;
        let n = p + 1; // cls first, then the patches row-major
        let (mh, mw) = (gh / merge, gw / merge);
        let n_merged = mh * mw;

        // The EXL3 linears run their decode kernel in chunks of `MAX_DECODE_ROWS` rows (`linear_rows`), so the workspace covers one chunk
        // at every bit width the linears can carry, and grows only when a chunk needs more.
        let widest = vh.max(vi).max(pd).max(lm_hidden);
        let chunk_rows = n.min(MAX_DECODE_ROWS);
        let mut need_ws = 0usize;
        for bits in 1..=8 {
            need_ws = need_ws.max(linear_workspace_bytes(chunk_rows, widest, widest, bits));
        }
        if self.ws.bytes() < need_ws.max(1 << 20) {
            self.ws = zeroed_on(need_ws.max(1 << 20), &self.stream)?;
        }

        // 1. Patch linear embedding on the GPU: `[p, patch_dim] -> [p, vh]` (no bias).
        let patches_dev = upload_on(&mut self.stage, patches_bf16, &self.stream)?;
        let mut emb = zeroed_on(p * vh * 2, &self.stream)?;
        inkling2_loop::bf16_linear(
            &patches_dev,
            &self.weights.patch_embedding_w,
            None,
            &mut emb,
            p,
            patch_dim,
            vh,
            &self.stream,
        )?;
        self.stage.sync(&self.stream)?;
        let emb_bits: Vec<u16> = emb.to_vec()?;

        // 2. Host embedding: bilinear position interpolation, class token, ln_pre.
        let host = &self.host;
        let g = grid_side;
        let mut hidden = vec![0f32; n * vh];
        hidden[..vh].copy_from_slice(&host.class_tok);
        for y in 0..gh {
            let wy = interp_weights(y, gh, g);
            for x in 0..gw {
                let wx = interp_weights(x, gw, g);
                let idx = y * gw + x;
                let mut pos = vec![0f32; vh];
                for &(i, wi) in &wy {
                    for &(j, wj) in &wx {
                        let w = wi * wj;
                        let base = (i * g + j) * vh;
                        for (acc, src) in pos.iter_mut().zip(&host.pos_grid[base..base + vh]) {
                            *acc += w * src;
                        }
                    }
                }
                let row = &mut hidden[(1 + idx) * vh..(2 + idx) * vh];
                for d in 0..vh {
                    let e = inkling2_loop::bf16_to_f32(emb_bits[idx * vh + d]);
                    row[d] = inkling2_loop::rbf(inkling2_loop::rbf(e) + inkling2_loop::rbf(pos[d]));
                }
            }
        }
        let mut x = layer_norm(&hidden, n, vh, &host.ln_pre_w, &host.ln_pre_b, eps);

        // 2-D rotary tables. Positions are (row + 1, col + 1) for patches and (0, 0) for the class token. The first `half/2` pairs
        // rotate by `col * freq`, the last `half/2` by `row * freq` (`vision.py` `_rotary`: `cat(x * f, y * f)`).
        let freqs: Vec<f32> = (0..hd / 4).map(|k| (1.0 / 10000f64.powf((4 * k) as f64 / hd as f64)) as f32).collect();
        let mut cos = vec![1f32; n * half];
        let mut sin = vec![0f32; n * half];
        for t in 1..n {
            let idx = t - 1;
            let py = (idx / gw + 1) as f32;
            let px = (idx % gw + 1) as f32;
            for k in 0..half {
                let ang = if k < half / 2 { px * freqs[k] } else { py * freqs[k - half / 2] };
                cos[t * half + k] = ang.cos();
                sin[t * half + k] = ang.sin();
            }
        }

        // 3. 23 blocks. Linears on the GPU, everything else on the host.
        let weights = &self.weights;
        let ws = &mut self.ws;
        let st = &self.stream;
        let stage = &mut self.stage;
        for (blk, hb) in weights.blocks.iter().zip(host.blocks.iter()) {
            let xn = layer_norm(&x, n, vh, &hb.ln1_w, &hb.ln1_b, eps);
            let xn_dev = upload(stage, &xn, st)?;
            let mut q = project(&blk.q_proj, &xn_dev, n, vh, Some(&hb.q_b), ws, stage, st)?;
            let mut k = project(&blk.k_proj, &xn_dev, n, vh, Some(&hb.k_b), ws, stage, st)?;
            let v = project(&blk.v_proj, &xn_dev, n, vh, Some(&hb.v_b), ws, stage, st)?;
            drop(xn_dev);
            rope(&mut q, n, heads, hd, half, &cos, &sin);
            rope(&mut k, n, heads, hd, half, &cos, &sin);
            let attn = attention(&q, &k, &v, n, heads, hd);
            let attn_dev = upload(stage, &attn, st)?;
            let o = project(&blk.out_proj, &attn_dev, n, vh, Some(&hb.out_b), ws, stage, st)?;
            drop(attn_dev);
            for i in 0..n * vh {
                x[i] = inkling2_loop::rbf(x[i] + inkling2_loop::rbf(inkling2_loop::rbf(o[i]) * hb.ls1[i % vh]));
            }
            let ln2 = layer_norm(&x, n, vh, &hb.ln2_w, &hb.ln2_b, eps);
            let ln2_dev = upload(stage, &ln2, st)?;
            let fc = project(&blk.c_fc, &ln2_dev, n, vi, Some(&hb.fc_b), ws, stage, st)?;
            drop(ln2_dev);
            let act: Vec<f32> = fc.iter().map(|&v| inkling2_loop::rbf(gelu(v))).collect();
            let act_dev = upload(stage, &act, st)?;
            let mlp = project(&blk.c_proj, &act_dev, n, vh, Some(&hb.proj_b), ws, stage, st)?;
            drop(act_dev);
            for i in 0..n * vh {
                x[i] = inkling2_loop::rbf(x[i] + inkling2_loop::rbf(inkling2_loop::rbf(mlp[i]) * hb.ls2[i % vh]));
            }
        }

        // 4. 2x2 spatial merge (`_pool`): cell (ci, cj) holds the patches (ci*2+my, cj*2+mx) concatenated in (my, mx, channel) order.
        let mut pooled = vec![0f32; n_merged * pd];
        for ci in 0..mh {
            for cj in 0..mw {
                let cell = ci * mw + cj;
                for my in 0..merge {
                    for mx in 0..merge {
                        let py = ci * merge + my;
                        let px = cj * merge + mx;
                        let t = 1 + py * gw + px;
                        let dst = cell * pd + (my * merge + mx) * vh;
                        pooled[dst..dst + vh].copy_from_slice(&x[t * vh..(t + 1) * vh]);
                    }
                }
            }
        }
        let pooled_dev = upload(stage, &pooled, st)?;
        let mid = project(&weights.proj_in, &pooled_dev, n_merged, pd, None, ws, stage, st)?;
        drop(pooled_dev);
        let act: Vec<f32> = mid.iter().map(|&v| inkling2_loop::rbf(gelu(v))).collect();
        let act_dev = upload(stage, &act, st)?;
        let out = project(&weights.proj_out, &act_dev, n_merged, lm_hidden, None, ws, stage, st)?;
        drop(act_dev);
        let out_dev = upload(stage, &out, st)?;
        // the features are complete before they are handed over: the model reads them on its own stream, which does not wait
        // for this one
        stage.sync(st)?;
        Ok((out_dev, n_merged))
    }
}

/// [`ImageEncoder`] wrapper publishing [`Inkling2VisionTower`] through [`crate::serve::VisionService`].
pub struct Inkling2ImageEncoder {
    tower: Inkling2VisionTower,
    budget: Arc<FeatureBudget>,
}

impl Inkling2ImageEncoder {
    pub fn new(tower: Inkling2VisionTower, budget: Arc<FeatureBudget>) -> Self {
        Self { tower, budget }
    }
}

impl ImageEncoder for Inkling2ImageEncoder {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let merge = self.tower.cfg.vision.adapter_merge_size;
        let patch_dim = 3 * self.tower.cfg.vision.native_patch_size * self.tower.cfg.vision.native_patch_size;
        let (gh, gw) = (pre.grid.1, pre.grid.2);
        if gh == 0
            || gw == 0
            || gh % merge != 0
            || gw % merge != 0
            || pre.patch_dim != patch_dim
            || pre.patches.len() != gh * gw * patch_dim
        {
            return Err(ModelError::Request(format!(
                "inkling2 image: native patch grid {gh}x{gw} (patch_dim {}) does not match the tower geometry",
                pre.patch_dim
            )));
        }
        let tokens = (gh / merge) * (gw / merge);
        let bytes = tokens
            .checked_mul(self.tower.cfg.hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| ModelError::Request("inkling2 image feature size overflow".into()))?;
        let permit = self
            .budget
            .acquire(bytes as u64)
            .ok_or_else(|| ModelError::Busy("inkling2 image feature budget is exhausted".into()))?;
        let patches_u16: Vec<u16> = pre.patches.iter().map(|&h| f16_to_bf16(h)).collect();
        let (buf, out_tokens) = self.tower.encode_patches(&patches_u16, gh, gw)?;
        Ok(EncodedImage {
            tokens: out_tokens,
            merged: (gh / merge, gw / merge),
            features: Arc::new(LeasedFeatures::new(Inkling2ImageFeatures { buf, tokens: out_tokens }, permit)),
        })
    }
}

/// One linear over `rows` rows. The EXL3 decode kernel takes at most [`MAX_DECODE_ROWS`] rows per launch, so `forward_chunked` loops the
/// image's patch rows through it in chunks (a `forward_bf16` call with more rows is refused with `cudaErrorInvalidValue`, which surfaced
/// as HTTP 500 on the first real image). A plain BF16 linear takes any row count.
fn linear_rows(
    lin: &DeviceLinear,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    match lin {
        DeviceLinear::Exl3(w) => w.forward_chunked(x, y, rows, Dtype::BF16, Dtype::BF16, ws, st),
        DeviceLinear::Bf16 { .. } => lin.forward_bf16(x, y, rows, ws, st),
    }
}

/// `y = round(lin(x) + bias)` for `x` on the device (`[rows, in]`), returned on the host (`[rows, n_out]`).
#[allow(clippy::too_many_arguments)]
fn project(
    lin: &DeviceLinear,
    x: &DevBuf,
    rows: usize,
    n_out: usize,
    bias: Option<&[f32]>,
    ws: &mut DevBuf,
    stage: &mut HostStage,
    st: &Stream,
) -> Result<Vec<f32>, CudaError> {
    let mut y = zeroed_on(rows * n_out * 2, st)?;
    linear_rows(lin, x, &mut y, rows, ws, st)?;
    // the stream has run the copies `stage` queued for `x`: release their bytes
    stage.sync(st)?;
    let mut out: Vec<f32> = y.to_vec::<u16>()?.into_iter().map(inkling2_loop::bf16_to_f32).collect();
    if let Some(b) = bias {
        for row in out.chunks_mut(n_out) {
            for (o, bb) in row.iter_mut().zip(b) {
                *o = inkling2_loop::rbf(*o + *bb);
            }
        }
    }
    Ok(out)
}

/// Host f32 `[rows, dim]` (bf16-rounded) -> device bf16 buffer, written in the order of `st`.
fn upload(stage: &mut HostStage, v: &[f32], st: &Stream) -> Result<DevBuf, CudaError> {
    let bits: Vec<u16> = v.iter().map(|&x| inkling2_loop::f32_to_bf16(x)).collect();
    upload_on(stage, &bits, st)
}

/// A new device buffer (a view of a block of its own, as `DevBuf::from_slice` makes) holding `v`, copied in the order of `st`
/// through `stage`: a kernel launched on `st` afterwards reads these bytes.
fn upload_on<T: Copy>(stage: &mut HostStage, v: &[T], st: &Stream) -> Result<DevBuf, CudaError> {
    let bytes = std::mem::size_of_val(v);
    let mut b = DevBuf::view(&Arc::new(Block::alloc(bytes.max(1))?), 0, bytes);
    stage.upload(&mut b, v, st)?;
    Ok(b)
}

/// A new zeroed device buffer (a view of a block of its own, as `DevBuf::zeroed_view` makes), zeroed in the order of `st`.
fn zeroed_on(bytes: usize, st: &Stream) -> Result<DevBuf, CudaError> {
    let mut b = DevBuf::view(&Arc::new(Block::alloc(bytes.max(1))?), 0, bytes);
    b.memset_async(0, st)?;
    Ok(b)
}

/// `torch.nn.functional.layer_norm` over the last dim, bf16-rounded output.
fn layer_norm(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for d in 0..dim {
            out[r * dim + d] = inkling2_loop::rbf((row[d] - mean) * inv * w[d] + b[d]);
        }
    }
    out
}

/// Exact GELU (`F.gelu` default): `0.5 x (1 + erf(x / sqrt 2))`.
fn gelu(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// `erf` (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7).
fn erf(x: f64) -> f64 {
    let s = x.signum();
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t;
    s * (1.0 - poly * (-a * a).exp())
}

/// Bilinear weights of a native patch index `index` among `target` patches, over a `size`-entry axis of the position grid
/// (`vision.py` `_position_embeddings.weights`): triangular kernel, normalised to sum to 1. Only the nonzero entries are returned.
fn interp_weights(index: usize, target: usize, size: usize) -> Vec<(usize, f32)> {
    let center = (size as f32 / target as f32) * (index as f32 + 0.5);
    let mut out = Vec::with_capacity(2);
    let mut total = 0f32;
    for i in 0..size {
        let w = (1.0 - (i as f32 + 0.5 - center).abs()).max(0.0);
        if w > 0.0 {
            out.push((i, w));
            total += w;
        }
    }
    for e in out.iter_mut() {
        e.1 /= total;
    }
    out
}

/// 2-D rotary embedding on `[n, heads * hd]` rows, pairs `(2q, 2q+1)` per head, bf16-rounded (`vision.py` `_rotary`).
fn rope(buf: &mut [f32], n: usize, heads: usize, hd: usize, half: usize, cos: &[f32], sin: &[f32]) {
    let stride = heads * hd;
    for t in 0..n {
        for h in 0..heads {
            for q in 0..half {
                let base = t * stride + h * hd + 2 * q;
                let (e, o) = (buf[base], buf[base + 1]);
                let (c, s) = (cos[t * half + q], sin[t * half + q]);
                buf[base] = inkling2_loop::rbf(e * c - o * s);
                buf[base + 1] = inkling2_loop::rbf(e * s + o * c);
            }
        }
    }
}

/// Full self-attention over the `n` tokens of one image, one thread per head (`F.scaled_dot_product_attention`, no mask).
fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let stride = heads * hd;
    let scale = (hd as f32).powf(-0.5);
    let per_head: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..heads).map(|h| s.spawn(move || head_attention(q, k, v, n, stride, h, hd, scale))).collect();
        handles.into_iter().map(|t| t.join().expect("vision attention thread panicked")).collect()
    });
    let mut out = vec![0f32; n * stride];
    for (h, res) in per_head.iter().enumerate() {
        for t in 0..n {
            out[t * stride + h * hd..t * stride + (h + 1) * hd].copy_from_slice(&res[t * hd..(t + 1) * hd]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn head_attention(q: &[f32], k: &[f32], v: &[f32], n: usize, stride: usize, h: usize, hd: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0f32; n * hd];
    let mut scores = vec![0f32; n];
    for i in 0..n {
        let qi = &q[i * stride + h * hd..i * stride + (h + 1) * hd];
        let mut maxv = f32::NEG_INFINITY;
        for j in 0..n {
            let kj = &k[j * stride + h * hd..j * stride + (h + 1) * hd];
            let s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
            scores[j] = s;
            if s > maxv {
                maxv = s;
            }
        }
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - maxv).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        let o = &mut out[i * hd..(i + 1) * hd];
        for j in 0..n {
            let w = scores[j] * inv;
            let vj = &v[j * stride + h * hd..j * stride + (h + 1) * hd];
            for (od, vd) in o.iter_mut().zip(vj) {
                *od += w * vd;
            }
        }
    }
    out
}

/// Convert an IEEE-754 binary16 bit pattern to an IEEE-754 bfloat16 bit pattern.
fn f16_to_bf16(h: u16) -> u16 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut f = frac;
            let mut e = -14i32;
            while (f & 0x400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    inkling2_loop::f32_to_bf16(f32::from_bits(bits))
}
