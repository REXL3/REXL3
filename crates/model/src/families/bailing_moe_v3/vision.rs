//! The Ling-3.2 vision path on the host: the image-token layout of a prompt, the positions it implies, and the host reference of the
//! `qwen3_moe_vit` tower and the `linear_proj` projector ([`HostVision`], op for op as Track Q's `forward.py`). The reference is the
//! parity oracle of the device tower (`vision_device`) and, only under the explicit `REXL3_LING32_HOST_VISION=1` opt-in, the
//! encoder the server runs when the device refuses the tower (`vision_serve::BailingEncoder` fails closed otherwise).
//! The tower is bound from the pack's 333 bf16 tensors (`bind.rs::vision_tower`).
//!
//! Prompt layout (`processing_bailingmm2.py` L541-567, `chat_template.jinja`): each image is `<|vision_start|>`, then one
//! `<|image_pad|>` per merged token, then `<|vision_end|>`, then whatever the processor appends (a newline in the reference;
//! the caller passes that as token ids, since the tokenizer is not this module's concern). An image of patch grid `(t, h, w)`
//! (before the 2 x 2 merge) takes `t * (h / 2) * (w / 2)` tokens.

use super::config::{ImageTokens, VisionConfig};
use super::rope;

/// The `FamilyPlan::vision` tower name: the device tower of `vision_serve` (the shared `qwen3_moe_vit` kernels over the pack's tensors).
pub const TOWER: &str = "vision_bailing_vl";

/// Language-model tokens of one image: `t * (h / merge) * (w / merge)`.
pub fn llm_tokens(grid: [usize; 3], merge: usize) -> Result<usize, String> {
    let [t, h, w] = grid;
    if merge == 0 || t == 0 || h == 0 || w == 0 || h % merge != 0 || w % merge != 0 {
        return Err(format!("image grid {grid:?} is not a whole number of {merge} x {merge} merged blocks"));
    }
    Ok(t * (h / merge) * (w / merge))
}

/// Expand each image placeholder (one `<|image_pad|>` per image) into its run of pads. `grids[i]` sizes the `i`-th image; each
/// `<|image_pad|>` is replaced by `llm_tokens(grid)` copies, and `trailing` (the processor's tokens) follows each
/// `<|vision_end|>` that closes an image. Multi-image prompts are the same operation, one placeholder per image.
pub fn expand_image_pads(
    prompt: &[u32],
    grids: &[[usize; 3]],
    tokens: &ImageTokens,
    merge: usize,
    trailing: &[u32],
) -> Result<Vec<u32>, String> {
    let placeholders = prompt.iter().filter(|&&x| x == tokens.image).count();
    if placeholders != grids.len() {
        return Err(format!("the prompt has {placeholders} image placeholder(s) and {} image(s)", grids.len()));
    }
    let mut out = Vec::with_capacity(prompt.len());
    let mut next = 0usize;
    let mut prev_was_placeholder = false;
    for &id in prompt {
        if id == tokens.image {
            let n = llm_tokens(grids[next], merge)?;
            out.extend(std::iter::repeat_n(tokens.image, n));
            next += 1;
        } else {
            out.push(id);
            if id == tokens.vision_end && prev_was_placeholder {
                out.extend_from_slice(trailing);
            }
        }
        prev_was_placeholder = id == tokens.image;
    }
    Ok(out)
}

/// The `(T, H, W)` position of every token of an expanded prompt and the rope delta (see `rope::get_rope_index`).
pub fn prompt_positions(
    expanded: &[u32],
    grids: &[[usize; 3]],
    tokens: &ImageTokens,
    merge: usize,
) -> Result<(Vec<[i64; 3]>, i64), String> {
    rope::get_rope_index(expanded, grids, tokens.image, tokens.vision_start, merge)
}

/// Bytes of one image's features handed to the language model: `tokens x out_hidden` bf16.
pub fn feature_bytes(tokens: usize, out_hidden: usize) -> u64 {
    tokens as u64 * out_hidden as u64 * 2
}

/// The largest image the processor produces, in language-model tokens: `max_pixels` (4,194,304) over 16-pixel patches, merged 2 x 2
/// (`preprocessor_config.json`). The server's per-image cap (`--max-image-tokens`) cannot exceed it.
pub const MAX_IMAGE_TOKENS: usize = 4_194_304 / (16 * 16) / 4;

/// Elements of the 333 bf16 tensors the binder places (`bind.rs::vision_tower`): the tower (patch Conv3d, learned grid, 27 blocks,
/// merger norm) and the projector (two Linears with biases). Exact from the config alone.
pub fn weight_elements(v: &VisionConfig, text_hidden: usize) -> u64 {
    let (d, m, t) = (v.hidden as u64, v.intermediate as u64, text_hidden as u64);
    let patch = d * v.patch_in() as u64 + d;
    let grid = v.num_position_embeddings as u64 * d;
    // per block: two LayerNorms (w, b), qkv (w, b), proj (w, b), fc1 (w, b), fc2 (w, b)
    let block = 4 * d + (3 * d * d + 3 * d) + (d * d + d) + (m * d + m) + (d * m + d);
    let merger = 2 * d;
    let projector = (t * v.merged_width() as u64 + t) + (t * t + t);
    patch + grid + v.depth as u64 * block + merger + projector
}

/// Bytes of the vision weights on the device (bf16, placed at 256-byte boundaries by the plan; the bytes are the tensors').
pub fn weight_bytes(v: &VisionConfig, text_hidden: usize) -> u64 {
    2 * weight_elements(v, text_hidden)
}

/// The encoder's working buffers for an image of up to `max_patches` patches, one encoder: the layout the tower's GPU encoder
/// allocates (patches, the fp32 residual, normed and qkv activations, attention and MLP activations, the resampled position grid,
/// per-patch 2-D RoPE tables and the merged features before the projector). Named like the allocations (a GPU test compares them).
pub fn scratch_items(v: &VisionConfig, max_patches: usize, text_hidden: usize) -> Vec<(&'static str, u64)> {
    let p = max_patches as u64;
    let d = v.hidden as u64;
    let merged = p / (v.spatial_merge_size as u64).pow(2);
    vec![
        ("patches", p * v.patch_in() as u64 * 2),
        ("residual", p * d * 4),
        ("normed", p * d * 2),
        ("qkv", p * 3 * d * 2),
        ("attention", p * d * 2),
        ("mlp", p * v.intermediate as u64 * 2),
        ("pos_embed", p * d * 2),
        ("rope", p * (v.head_dim() as u64 / 2) * 4 * 2),
        ("merged", merged * v.merged_width() as u64 * 2),
        ("projector_hidden", merged * text_hidden as u64 * 2),
    ]
}

/// The sum of [`scratch_items`].
pub fn scratch_bytes(v: &VisionConfig, max_patches: usize, text_hidden: usize) -> u64 {
    scratch_items(v, max_patches, text_hidden).iter().map(|i| i.1).sum()
}

/// Bytes of the device tower's own copy of the weights (`vision_device::DeviceTower`): every GEMM matrix in fp16 (the MLP padded to a
/// multiple of 32 rows and columns for the GEMM's fast path, the padding zero), its bias in fp32, and every norm's gain and bias in fp32.
/// The bf16 tensors the binder places on the device stay where they are; this copy is what the encoder reads, held for the life of the
/// process, so the memory plan prices it with the scratch (`memory.rs`).
pub fn device_weight_bytes(v: &VisionConfig, text_hidden: usize) -> u64 {
    let (h, ph) = (v.hidden as u64, text_hidden as u64);
    let mp = (v.intermediate as u64).div_ceil(32) * 32;
    // an n x k linear: fp16 weights and an fp32 bias; a LayerNorm: fp32 gain and bias
    let linear = |n: u64, k: u64| n * k * 2 + n * 4;
    let norm = |n: u64| n * 4 * 2;
    let block = 2 * norm(h) + 3 * linear(h, h) + linear(h, h) + linear(mp, h) + linear(h, mp);
    linear(h, v.patch_in() as u64) + v.depth as u64 * block + norm(h) + linear(ph, v.merged_width() as u64) + linear(ph, ph)
}

// ---------------------------------------------------------------------------------------------------------------------
// The host reference encoder: `vision_tower_forward` of Track Q's `bailing_moe_v3_vl/forward.py`, op for op, in f32. It is the
// parity oracle for the GPU encoder (`ling32_harness`'s fixture check compares it with Track Q's exported fixtures, and
// `tests/bailing_ling32_device_tower.rs` with the device tower) and the reference the GPU encoder is written against. It is
// O(patches^2) per frame, so it is a reference, not a serving path.
// ---------------------------------------------------------------------------------------------------------------------

/// LayerNorm epsilon of every vision norm (`VISION_EPS` in the reference).
pub const LN_EPS: f32 = 1e-6;

/// One pre-norm block of the tower. Weights are row-major `[out, in]` (PyTorch's layout), f32.
#[derive(Clone, Debug, PartialEq)]
pub struct HostBlock {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

/// The tower and the projector on the host.
#[derive(Clone, Debug, PartialEq)]
pub struct HostVision {
    pub cfg: VisionConfig,
    /// The text hidden size the projector maps to.
    pub text_hidden: usize,
    /// `patch_embed.proj.weight` as `[hidden, patch_in]` (the Conv3d kernel flattened in `(C, T, P, P)` order).
    pub patch_w: Vec<f32>,
    pub patch_b: Vec<f32>,
    /// `pos_embed.weight` `[num_position_embeddings, hidden]`.
    pub pos: Vec<f32>,
    pub blocks: Vec<HostBlock>,
    pub merger_norm_w: Vec<f32>,
    pub merger_norm_b: Vec<f32>,
    /// `linear_proj.0` `[text, merged_width]` and `linear_proj.2` `[text, text]`, with their biases.
    pub proj0_w: Vec<f32>,
    pub proj0_b: Vec<f32>,
    pub proj2_w: Vec<f32>,
    pub proj2_b: Vec<f32>,
}

/// The encoder's outputs for `tokens = sum(t * h * w) / merge^2` language-model tokens: the merger features
/// `[tokens, merged_width]` and the projector's `[tokens, text_hidden]`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionOut {
    pub tokens: usize,
    pub vision_out: Vec<f32>,
    pub projector_out: Vec<f32>,
}

/// `y[r, o] = sum_i x[r, i] * w[o, i] (+ b[o])`, `i` ascending: `F.linear` in f32.
fn linear(x: &[f32], rows: usize, inp: usize, w: &[f32], out: usize, b: Option<&[f32]>) -> Vec<f32> {
    let mut y = vec![0f32; rows * out];
    for r in 0..rows {
        let xr = &x[r * inp..(r + 1) * inp];
        for o in 0..out {
            let wr = &w[o * inp..(o + 1) * inp];
            let mut acc = 0f32;
            for (a, c) in xr.iter().zip(wr) {
                acc += a * c;
            }
            y[r * out + o] = match b {
                Some(b) => acc + b[o],
                None => acc,
            };
        }
    }
    y
}

/// LayerNorm over the last axis of `[rows, d]`, biased variance, `LN_EPS`.
fn layer_norm(x: &[f32], rows: usize, d: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; rows * d];
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let mean = xr.iter().sum::<f32>() / d as f32;
        let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for i in 0..d {
            y[r * d + i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
    y
}

/// `gelu_pytorch_tanh`: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` (the tower's MLP activation).
pub fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0f32 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

/// The exact GELU `0.5 x (1 + erf(x / sqrt 2))` (`F.gelu`, the projector's activation).
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f64(x as f64 / std::f64::consts::SQRT_2) as f32)
}

/// `erf` in f64: the Maclaurin series for `|x| < 3`, and `sign * (1 - erfc)` from the continued fraction beyond.
fn erf_f64(x: f64) -> f64 {
    if x.abs() < 3.0 {
        let x2 = x * x;
        let mut t = x; // x^(2n+1) / n!
        let mut sum = 0.0f64;
        for n in 0..200u32 {
            let term = t / (2 * n + 1) as f64;
            sum += if n % 2 == 0 { term } else { -term };
            if term.abs() < 1e-18 {
                break;
            }
            t *= x2 / (n + 1) as f64;
        }
        return sum * 2.0 / std::f64::consts::PI.sqrt();
    }
    let ax = x.abs();
    let mut f = ax;
    for k in (1..=60).rev() {
        f = ax + (k as f64 / 2.0) / f;
    }
    let erfc = (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * f);
    x.signum() * (1.0 - erfc)
}

/// `torch.linspace(0, end, n)` in f32 (torch's two-sided fill: the second half counts down from `end`).
fn torch_linspace(end: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![0.0];
    }
    let step = end / (n - 1) as f32;
    let half = n / 2;
    (0..n).map(|i| if i < half { step * i as f32 } else { end - step * (n - 1 - i) as f32 }).collect()
}

/// `_fast_pos_embed`: the learned `side x side` grid bilinearly resampled onto each `(t, h, w)` patch grid, in merge-block token
/// order (`(h/m, w/m, m, m)`), repeated for every frame. Returns `[tokens * merge^2, d]` rows.
pub(super) fn fast_pos_embed(pos: &[f32], d: usize, side: usize, grid: &[[usize; 3]], merge: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for &[t, h, w] in grid {
        let hi = torch_linspace((side - 1) as f32, h);
        let wi = torch_linspace((side - 1) as f32, w);
        let mut combined = vec![0f32; h * w * d];
        for (yy, &hy) in hi.iter().enumerate() {
            let hf = hy as usize;
            let hc = (hf + 1).min(side - 1);
            let dh = hy - hf as f32;
            for (xx, &wx) in wi.iter().enumerate() {
                let wf = wx as usize;
                let wc = (wf + 1).min(side - 1);
                let dw = wx - wf as f32;
                let w11 = dh * dw;
                let w10 = dh - w11;
                let w01 = dw - w11;
                let w00 = 1.0 - dh - w01;
                let dst = (yy * w + xx) * d;
                for (hh, ww, wt) in [(hf, wf, w00), (hf, wc, w01), (hc, wf, w10), (hc, wc, w11)] {
                    let src = (hh * side + ww) * d;
                    for i in 0..d {
                        combined[dst + i] += pos[src + i] * wt;
                    }
                }
            }
        }
        for _ in 0..t {
            for bh in 0..h / merge {
                for bw in 0..w / merge {
                    for mh in 0..merge {
                        for mw in 0..merge {
                            let at = ((bh * merge + mh) * w + (bw * merge + mw)) * d;
                            out.extend_from_slice(&combined[at..at + d]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// `_vision_rope`: 2-D rotary tables of width `head_dim` (theta 10000) in merge-block token order, `[tokens, head_dim]` for cos and
/// for sin. Column `j` of the `head_dim / 2` frequency block takes the row position for the first half of the rotary frequencies and
/// the column position for the second; the block is then duplicated (`cat([c, c])`).
pub(super) fn vision_rope(grid: &[[usize; 3]], merge: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let rotary = head_dim / 2;
    let nfreq = rotary / 2;
    let inv: Vec<f32> = (0..nfreq).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / rotary as f32)).collect();
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    for &[t, h, w] in grid {
        let mut pos = Vec::with_capacity(h * w);
        for bh in 0..h / merge {
            for bw in 0..w / merge {
                for mh in 0..merge {
                    for mw in 0..merge {
                        pos.push((bh * merge + mh, bw * merge + mw));
                    }
                }
            }
        }
        for _ in 0..t {
            for &(hp, wp) in &pos {
                for j in 0..head_dim {
                    let base = j % rotary;
                    let (p, k) = if base < nfreq { (hp, base) } else { (wp, base - nfreq) };
                    let a = p as f32 * inv[k];
                    cos.push(a.cos());
                    sin.push(a.sin());
                }
            }
        }
    }
    (cos, sin)
}

/// `[x, y] -> [-y, x]` on each head's `head_dim` (`rotate_half`), applied in place to `v` of `[tokens, heads, head_dim]`.
fn rope_heads(v: &mut [f32], cos: &[f32], sin: &[f32], tokens: usize, heads: usize, hd: usize) {
    let half = hd / 2;
    for n in 0..tokens {
        for h in 0..heads {
            let at = (n * heads + h) * hd;
            let src: Vec<f32> = v[at..at + hd].to_vec();
            for j in 0..hd {
                let rot = if j < half { -src[j + half] } else { src[j - half] };
                v[at + j] = src[j] * cos[n * hd + j] + rot * sin[n * hd + j];
            }
        }
    }
}

impl HostVision {
    /// Build the host tower from named f32 tensors (the pack's names: `model.visual.*` and `linear_proj.*`). `get` returns the
    /// row-major values of a tensor, or `None` if it is absent. Every shape is checked against `cfg`.
    pub fn from_tensors(cfg: &VisionConfig, text_hidden: usize, get: &dyn Fn(&str) -> Option<Vec<f32>>) -> Result<Self, String> {
        let (d, mlp, pin) = (cfg.hidden, cfg.intermediate, cfg.patch_in());
        let mw = cfg.merged_width();
        let p = "model.visual.";
        let take = |name: String, len: usize| -> Result<Vec<f32>, String> {
            let v = get(&name).ok_or_else(|| format!("missing tensor {name}"))?;
            if v.len() != len {
                return Err(format!("tensor {name} has {} values, expected {len}", v.len()));
            }
            Ok(v)
        };
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let b = format!("{p}blocks.{i}.");
            blocks.push(HostBlock {
                norm1_w: take(format!("{b}norm1.weight"), d)?,
                norm1_b: take(format!("{b}norm1.bias"), d)?,
                qkv_w: take(format!("{b}attn.qkv.weight"), 3 * d * d)?,
                qkv_b: take(format!("{b}attn.qkv.bias"), 3 * d)?,
                proj_w: take(format!("{b}attn.proj.weight"), d * d)?,
                proj_b: take(format!("{b}attn.proj.bias"), d)?,
                norm2_w: take(format!("{b}norm2.weight"), d)?,
                norm2_b: take(format!("{b}norm2.bias"), d)?,
                fc1_w: take(format!("{b}mlp.linear_fc1.weight"), mlp * d)?,
                fc1_b: take(format!("{b}mlp.linear_fc1.bias"), mlp)?,
                fc2_w: take(format!("{b}mlp.linear_fc2.weight"), d * mlp)?,
                fc2_b: take(format!("{b}mlp.linear_fc2.bias"), d)?,
            });
        }
        Ok(Self {
            cfg: cfg.clone(),
            text_hidden,
            patch_w: take(format!("{p}patch_embed.proj.weight"), d * pin)?,
            patch_b: take(format!("{p}patch_embed.proj.bias"), d)?,
            pos: take(format!("{p}pos_embed.weight"), cfg.num_position_embeddings * d)?,
            blocks,
            merger_norm_w: take(format!("{p}merger.norm.weight"), d)?,
            merger_norm_b: take(format!("{p}merger.norm.bias"), d)?,
            proj0_w: take("linear_proj.0.weight".into(), text_hidden * mw)?,
            proj0_b: take("linear_proj.0.bias".into(), text_hidden)?,
            proj2_w: take("linear_proj.2.weight".into(), text_hidden * text_hidden)?,
            proj2_b: take("linear_proj.2.bias".into(), text_hidden)?,
        })
    }

    /// Run the tower and projector on `pixels` (`[sum(t*h*w), patch_in]`, the processor's block-major patch order) for the
    /// images `grid` (`[t, h, w]` patch grids, one per image or frame group). Every frame is its own full-attention block.
    pub fn forward(&self, pixels: &[f32], grid: &[[usize; 3]]) -> Result<VisionOut, String> {
        let cfg = &self.cfg;
        let (d, heads, hd, merge) = (cfg.hidden, cfg.heads, cfg.head_dim(), cfg.spatial_merge_size);
        for g in grid {
            if g.iter().any(|&x| x == 0) || g[1] % merge != 0 || g[2] % merge != 0 {
                return Err(format!("image grid {g:?} is not a whole number of {merge} x {merge} merged blocks"));
            }
        }
        let patches: usize = grid.iter().map(|g| g[0] * g[1] * g[2]).sum();
        let pin = cfg.patch_in();
        if pixels.len() != patches * pin {
            return Err(format!("pixel values: {} for {patches} patches of {pin}", pixels.len()));
        }
        let mut hidden = linear(pixels, patches, pin, &self.patch_w, d, Some(&self.patch_b));
        let pe = fast_pos_embed(&self.pos, d, cfg.position_grid(), grid, merge);
        for (h, p) in hidden.iter_mut().zip(&pe) {
            *h += p;
        }
        let (cos, sin) = vision_rope(grid, merge, hd);
        let seg: Vec<usize> = grid.iter().flat_map(|&[t, h, w]| std::iter::repeat_n(h * w, t)).collect();
        let scale = (hd as f32).powf(-0.5);
        for blk in &self.blocks {
            let n1 = layer_norm(&hidden, patches, d, &blk.norm1_w, &blk.norm1_b);
            let qkv = linear(&n1, patches, d, &blk.qkv_w, 3 * d, Some(&blk.qkv_b));
            let mut q = vec![0f32; patches * d];
            let mut k = vec![0f32; patches * d];
            let mut v = vec![0f32; patches * d];
            for n in 0..patches {
                let row = &qkv[n * 3 * d..(n + 1) * 3 * d];
                q[n * d..(n + 1) * d].copy_from_slice(&row[..d]);
                k[n * d..(n + 1) * d].copy_from_slice(&row[d..2 * d]);
                v[n * d..(n + 1) * d].copy_from_slice(&row[2 * d..]);
            }
            rope_heads(&mut q, &cos, &sin, patches, heads, hd);
            rope_heads(&mut k, &cos, &sin, patches, heads, hd);
            let mut attn = vec![0f32; patches * d];
            let mut start = 0usize;
            for &len in &seg {
                for h in 0..heads {
                    for i in start..start + len {
                        let qi = &q[(i * heads + h) * hd..(i * heads + h + 1) * hd];
                        let score = |j: usize| -> f32 {
                            let kj = &k[(j * heads + h) * hd..(j * heads + h + 1) * hd];
                            qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale
                        };
                        let mut m = f32::NEG_INFINITY;
                        for j in start..start + len {
                            m = m.max(score(j));
                        }
                        let mut l = 0f32;
                        let mut acc = vec![0f32; hd];
                        for j in start..start + len {
                            let e = (score(j) - m).exp();
                            l += e;
                            let vj = &v[(j * heads + h) * hd..(j * heads + h + 1) * hd];
                            for (a, x) in acc.iter_mut().zip(vj) {
                                *a += e * x;
                            }
                        }
                        let out = &mut attn[i * d + h * hd..i * d + (h + 1) * hd];
                        for (o, a) in out.iter_mut().zip(&acc) {
                            *o = a / l;
                        }
                    }
                }
                start += len;
            }
            let proj = linear(&attn, patches, d, &blk.proj_w, d, Some(&blk.proj_b));
            for (h, p) in hidden.iter_mut().zip(&proj) {
                *h += p;
            }
            let n2 = layer_norm(&hidden, patches, d, &blk.norm2_w, &blk.norm2_b);
            let mut act = linear(&n2, patches, d, &blk.fc1_w, cfg.intermediate, Some(&blk.fc1_b));
            for a in act.iter_mut() {
                *a = gelu_tanh(*a);
            }
            let mlp = linear(&act, patches, cfg.intermediate, &blk.fc2_w, d, Some(&blk.fc2_b));
            for (h, p) in hidden.iter_mut().zip(&mlp) {
                *h += p;
            }
        }
        let merged = layer_norm(&hidden, patches, d, &self.merger_norm_w, &self.merger_norm_b);
        // [patches, d] -> [tokens, merge^2 * d]: consecutive merge^2 tokens in merge-block order are one merged token
        let mw = cfg.merged_width();
        let tokens = patches / (merge * merge);
        let p0 = linear(&merged, tokens, mw, &self.proj0_w, self.text_hidden, Some(&self.proj0_b));
        let p0 = p0.into_iter().map(gelu_exact).collect::<Vec<f32>>();
        let projector_out = linear(&p0, tokens, self.text_hidden, &self.proj2_w, self.text_hidden, Some(&self.proj2_b));
        Ok(VisionOut { tokens, vision_out: merged, projector_out })
    }
}

/// `merge_multimodal_embeds`: write `image_embeds` (row-major, `hidden` per row) into the rows of `embeds` whose token id is
/// `image_token`, in order. Returns the number of rows written; a count mismatch is an error.
pub fn scatter_image_rows(
    ids: &[u32],
    embeds: &mut [f32],
    hidden: usize,
    image_embeds: &[f32],
    image_token: u32,
) -> Result<usize, String> {
    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == image_token).map(|(i, _)| i).collect();
    if image_embeds.len() != slots.len() * hidden {
        return Err(format!(
            "placeholder count mismatch: {} tokens of id {image_token} vs {} embedding rows",
            slots.len(),
            image_embeds.len() / hidden.max(1)
        ));
    }
    for (k, &pos) in slots.iter().enumerate() {
        embeds[pos * hidden..(pos + 1) * hidden].copy_from_slice(&image_embeds[k * hidden..(k + 1) * hidden]);
    }
    Ok(slots.len())
}

// ---------------------------------------------------------------------------------------------------------------------
// The image runs of a prompt: the rows each prefill call writes from the encoder over the placeholder rows, the 3-D
// positions the trunk rotates those rows by, and the encoder's output as the bf16 rows the embedding dtype takes. Host code
// only; the device side (`model::BailingModel::prefill_piece_mm`) copies what these return into the residual stream.
// ---------------------------------------------------------------------------------------------------------------------

/// One image's placeholder run in an expanded prompt: its first row and its length in language-model tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceholderRun {
    pub start: usize,
    pub tokens: usize,
}

/// The part of one placeholder run that a prefill call writes: image `image` (an index into the prompt's runs), call row `row`,
/// `rows` rows, starting at feature row `first` of that image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterRun {
    pub image: usize,
    pub row: usize,
    pub rows: usize,
    pub first: usize,
}

/// The parts of the runs that fall inside `chunk` (prompt rows), in prompt order, with their rows relative to the chunk. A run
/// cut by the chunk's edge contributes the rows it has inside it; the feature rows it skips are the ones earlier calls wrote.
pub fn scatter_runs(runs: &[PlaceholderRun], chunk: std::ops::Range<usize>) -> Vec<ScatterRun> {
    runs.iter()
        .enumerate()
        .filter_map(|(image, r)| {
            let lo = r.start.max(chunk.start);
            let hi = (r.start + r.tokens).min(chunk.end);
            (lo < hi).then(|| ScatterRun { image, row: lo - chunk.start, rows: hi - lo, first: lo - r.start })
        })
        .collect()
}

/// The `(T, H, W)` position of every row of an expanded prompt, flattened to `[rows, 3]` as the trunk's `rope3` takes them, and the
/// rope delta of the generated tokens (`rope::get_rope_index`). `grids[i]` is image `i`'s `(t, h, w)` patch grid in prompt order.
pub fn prompt_rope3(ids: &[u32], grids: &[[usize; 3]], tokens: &ImageTokens, merge: usize) -> Result<(Vec<i32>, i64), String> {
    let (pos, delta) = rope::get_rope_index(ids, grids, tokens.image, tokens.vision_start, merge)?;
    let mut flat = Vec::with_capacity(pos.len() * 3);
    for p in pos {
        for axis in p {
            flat.push(i32::try_from(axis).map_err(|_| format!("rope position {axis} does not fit an i32"))?);
        }
    }
    Ok((flat, delta))
}

/// bf16 bits of an f32, rounded to nearest even (what `torch.bfloat16` does). A NaN stays a quiet NaN.
pub fn f32_to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// The f32 of a bf16 bit pattern (exact).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// The f32 of an fp16 bit pattern (exact; subnormals and infinities included).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 if m == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// One image's projector output (`[tokens, hidden]`) as bf16 bits, row-major: the rows a prefill writes over the image's placeholder
/// run. The encoder's features for this family (`EncodedImage::features`). `permit` is the share of the server's image-feature
/// budget the rows hold until the image is dropped (`None` outside the server's encoder: tests, the host reference). Not `Clone`:
/// a permit is not duplicated, it moves with the rows it holds.
#[derive(Debug)]
pub struct ProjectedImage {
    pub tokens: usize,
    pub hidden: usize,
    pub bf16: Vec<u16>,
    pub permit: Option<crate::serve::FeaturePermit>,
}

impl PartialEq for ProjectedImage {
    fn eq(&self, other: &Self) -> bool {
        self.tokens == other.tokens && self.hidden == other.hidden && self.bf16 == other.bf16
    }
}

impl ProjectedImage {
    /// From f32 rows (`tokens * hidden` values), rounded to bf16.
    pub fn from_f32(tokens: usize, hidden: usize, rows: &[f32]) -> Result<Self, String> {
        if rows.len() != tokens * hidden {
            return Err(format!("projector rows: {} values for {tokens} tokens of {hidden}", rows.len()));
        }
        Ok(Self { tokens, hidden, bf16: rows.iter().map(|&x| f32_to_bf16(x)).collect(), permit: None })
    }

    /// The rows holding `permit`, their share of the image-feature budget until they are dropped.
    pub fn with_permit(mut self, permit: crate::serve::FeaturePermit) -> Self {
        self.permit = Some(permit);
        self
    }

    /// Feature row `i` (`hidden` bf16 values).
    pub fn row(&self, i: usize) -> &[u16] {
        &self.bf16[i * self.hidden..(i + 1) * self.hidden]
    }
}

/// Deterministic synthetic weights of the right shapes, for layout and parity-harness tests (not for model quality). Values
/// are uniform in `[-0.05, 0.05)` from a 64-bit LCG; norm gains are near 1.
pub fn synthetic(cfg: &VisionConfig, text_hidden: usize, seed: u64) -> HostVision {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut gen = |n: usize, base: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / ((1u64 << 31) as f32);
                base + (u * 2.0 - 1.0) * 0.05
            })
            .collect()
    };
    let (d, mlp, pin, mw) = (cfg.hidden, cfg.intermediate, cfg.patch_in(), cfg.merged_width());
    let blocks = (0..cfg.depth)
        .map(|_| HostBlock {
            norm1_w: gen(d, 1.0),
            norm1_b: gen(d, 0.0),
            qkv_w: gen(3 * d * d, 0.0),
            qkv_b: gen(3 * d, 0.0),
            proj_w: gen(d * d, 0.0),
            proj_b: gen(d, 0.0),
            norm2_w: gen(d, 1.0),
            norm2_b: gen(d, 0.0),
            fc1_w: gen(mlp * d, 0.0),
            fc1_b: gen(mlp, 0.0),
            fc2_w: gen(d * mlp, 0.0),
            fc2_b: gen(d, 0.0),
        })
        .collect();
    HostVision {
        cfg: cfg.clone(),
        text_hidden,
        patch_w: gen(d * pin, 0.0),
        patch_b: gen(d, 0.0),
        pos: gen(cfg.num_position_embeddings * d, 0.0),
        blocks,
        merger_norm_w: gen(d, 1.0),
        merger_norm_b: gen(d, 0.0),
        proj0_w: gen(text_hidden * mw, 0.0),
        proj0_b: gen(text_hidden, 0.0),
        proj2_w: gen(text_hidden * text_hidden, 0.0),
        proj2_b: gen(text_hidden, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOK: ImageTokens =
        ImageTokens { image: 157157, video: 156909, vision_start: 157158, vision_end: 157159, video_start: Some(157160) };

    #[test]
    fn an_image_takes_a_quarter_of_its_patches() {
        // the reference's 448 x 336 -> 320 x 448 image: grid (1, 20, 28) -> 140 tokens (`processing` L551)
        assert_eq!(llm_tokens([1, 20, 28], 2), Ok(140));
        // a two-frame grid (a video's temporal patch pairs frames): t * h * w / 4
        assert_eq!(llm_tokens([2, 4, 6], 2), Ok(12));
        assert!(llm_tokens([1, 3, 4], 2).is_err());
        assert!(llm_tokens([0, 4, 4], 2).is_err());
    }

    #[test]
    fn a_single_image_expands_to_its_pads_inside_the_wrapper() {
        let prompt = [10u32, 157158, 157157, 157159, 11];
        let out = expand_image_pads(&prompt, &[[1, 4, 6]], &TOK, 2, &[]).unwrap();
        // 6 tokens of pad between the wrapper
        assert_eq!(out.len(), 1 + 1 + 6 + 1 + 1);
        assert_eq!(out[1], 157158);
        assert!(out[2..8].iter().all(|&x| x == 157157));
        assert_eq!(out[8], 157159);
        assert_eq!(out[9], 11);
    }

    #[test]
    fn multi_image_prompts_expand_each_placeholder_with_its_own_grid_and_the_trailing_tokens() {
        // two images, the processor's newline (id 999 here) after each close
        let prompt = [10u32, 157158, 157157, 157159, 11, 157158, 157157, 157159, 12];
        let out = expand_image_pads(&prompt, &[[1, 4, 4], [1, 6, 4]], &TOK, 2, &[999]).unwrap();
        let pads = out.iter().filter(|&&x| x == 157157).count();
        assert_eq!(pads, 4 + 6);
        assert_eq!(out.iter().filter(|&&x| x == 999).count(), 2);
        // the second image's wrapper follows the first's newline
        let second = out.iter().rposition(|&x| x == 157158).unwrap();
        assert_eq!(out[second - 1], 11);
    }

    #[test]
    fn a_placeholder_count_that_disagrees_with_the_grids_is_refused() {
        let prompt = [10u32, 157157, 11];
        assert!(expand_image_pads(&prompt, &[], &TOK, 2, &[]).unwrap_err().contains("placeholder"));
        assert!(expand_image_pads(&prompt, &[[1, 2, 2], [1, 2, 2]], &TOK, 2, &[]).unwrap_err().contains("placeholder"));
    }

    #[test]
    fn the_expanded_prompt_positions_match_the_reference_runs() {
        // case A of the reference without its closing wrapper: text, one (1 x 4 x 6) image, text
        let prompt = [10u32, 11, 157158, 157157, 12, 13];
        let grids = [[1usize, 4, 6]];
        let expanded = expand_image_pads(&prompt, &grids, &TOK, 2, &[]).unwrap();
        let (pos, delta) = prompt_positions(&expanded, &grids, &TOK, 2).unwrap();
        // 2 text, vision start, 6 pads, 2 text
        assert_eq!(pos.len(), 2 + 1 + 6 + 2);
        assert_eq!(pos[2], [2, 2, 2], "the vision start is text");
        assert_eq!(pos[3], [3, 3, 2], "the first pad: temporal base 3, H centred at 0, W centred at -1");
        assert_eq!(pos[9], [4, 4, 4], "text resumes at the block's temporal maximum + 1");
        assert_eq!(pos[10], [5, 5, 5]);
        assert_eq!(delta, -5, "next position = 11 + (-5) = 6");
    }

    #[test]
    fn feature_bytes_is_tokens_by_the_text_width_in_bf16() {
        assert_eq!(feature_bytes(140, 2560), 140 * 2560 * 2);
    }

    fn air_vision() -> VisionConfig {
        VisionConfig {
            depth: 27,
            hidden: 1152,
            intermediate: 4304,
            heads: 16,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 2304,
            out_hidden_size: 4096,
        }
    }

    #[test]
    fn the_vision_weights_are_the_checkpoint_bytes_exactly() {
        let v = air_vision();
        // the parent's group totals (`PHASE_A1_REPORT.md` §7): the ViT incl. patch, pos and merger, and the projector
        assert_eq!(weight_elements(&v, 2560) - 18_355_200, 415_893_744);
        assert_eq!(18_355_200u64, (2560u64 * 4608 + 2560) + (2560 * 2560 + 2560));
        assert_eq!(weight_elements(&v, 2560), 434_248_944);
        assert_eq!(weight_bytes(&v, 2560), 868_497_888, "the report's bf16 total for the 333 tensors");
        assert_eq!(MAX_IMAGE_TOKENS, 4096);
    }

    #[test]
    fn the_device_copy_is_fp16_gemms_with_fp32_biases_and_norms() {
        // every linear: fp16 weights and an fp32 bias; every norm: fp32 gain and bias; the MLP padded 4304 -> 4320 both ways. Counted by hand
        // from the shapes (the Ling-3.2-Air tower: 27 blocks, 1152 wide, projector 2560): 825.9 MiB, the same order as the 828.4 MiB bf16 region
        let v = air_vision();
        assert_eq!(device_weight_bytes(&v, 2560), 865_991_296);
        // the tiny tower of the parity tests: 2 blocks of 288 with a 100-wide MLP (padded to 128), projector 64
        let t = VisionConfig {
            depth: 2,
            hidden: 288,
            intermediate: 100,
            heads: 4,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 16,
            out_hidden_size: 64,
        };
        assert_eq!(device_weight_bytes(&t, 64), 2_688_128);
    }

    #[test]
    fn the_encoder_scratch_scales_with_the_patch_count_and_the_features_with_the_tokens() {
        let v = air_vision();
        let at_max = scratch_bytes(&v, 4096 * 4, 2560);
        let at_half = scratch_bytes(&v, 4096 * 2, 2560);
        assert!(at_max > at_half && at_max < 2 * at_half + 1, "linear in patches (the rope and merged terms share the rounding)");
        // the largest image: 16,384 patches, 4,096 tokens, 20 MiB of features
        assert_eq!(feature_bytes(MAX_IMAGE_TOKENS, 2560), 4096 * 2560 * 2);
        let names: Vec<&str> = scratch_items(&v, 16_384, 2560).iter().map(|i| i.0).collect();
        assert_eq!(names.len(), names.iter().collect::<std::collections::BTreeSet<_>>().len(), "names are unique");
    }
}

#[cfg(test)]
mod encoder_tests {
    use super::*;

    /// A small tower with the Ling-3.2 structure: 2 blocks, 2 heads, 4 x 4 learned grid, 2 x 2 merge, patch 2 x 2 x 2 x 3.
    fn tiny() -> VisionConfig {
        VisionConfig {
            depth: 2,
            hidden: 16,
            intermediate: 24,
            heads: 2,
            in_channels: 3,
            patch_size: 2,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 16,
            out_hidden_size: 32,
        }
    }

    /// Deterministic pixel rows for `patches` patches of `patch_in` values each.
    fn pixels(patches: usize, patch_in: usize, seed: u32) -> Vec<f32> {
        (0..patches * patch_in)
            .map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 997) as f32 / 997.0 - 0.5)
            .collect()
    }

    #[test]
    fn erf_and_the_two_gelus_match_their_reference_values() {
        assert!(erf_f64(0.0).abs() < 1e-17);
        assert!((erf_f64(1.0) - 0.842_700_792_949_714_9).abs() < 1e-14);
        assert!((erf_f64(0.5) - 0.520_499_877_813_046_5).abs() < 1e-14);
        assert!((erf_f64(-2.0) + 0.995_322_265_018_952_7).abs() < 1e-13);
        assert!((erf_f64(3.5) - 0.999_999_256_901_627_6).abs() < 1e-13, "the continued fraction branch");
        assert!((gelu_exact(1.0) - 0.841_344_746_068_542_9).abs() < 1e-6);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-5, "tanh GELU at 1");
        assert_eq!(gelu_exact(0.0), 0.0);
    }

    #[test]
    fn linspace_has_exact_endpoints_and_torch_spacing() {
        let v = torch_linspace(47.0, 4);
        assert_eq!(v.len(), 4);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[3], 47.0);
        assert!((v[1] - 47.0 / 3.0).abs() < 1e-5 && (v[2] - 94.0 / 3.0).abs() < 1e-5);
        assert_eq!(torch_linspace(47.0, 1), vec![0.0]);
    }

    #[test]
    fn the_first_token_of_a_grid_has_the_identity_rope() {
        let (cos, sin) = vision_rope(&[[1, 2, 2]], 2, 8);
        assert!(cos[..8].iter().all(|&c| c == 1.0), "cos at position (0, 0)");
        assert!(sin[..8].iter().all(|&s| s == 0.0), "sin at position (0, 0)");
        assert_eq!(cos.len(), 4 * 8, "one row per token (2 x 2 patches)");
    }

    #[test]
    fn the_bilinear_position_embed_reproduces_the_grid_at_its_own_size() {
        // a 4 x 4 grid onto a 4 x 4 learned grid is the identity: the first merge block's first token is grid cell (0, 0)
        let cfg = tiny();
        let pos: Vec<f32> = (0..16 * cfg.hidden).map(|i| i as f32).collect();
        let out = fast_pos_embed(&pos, cfg.hidden, 4, &[[1, 4, 4]], 2);
        assert_eq!(&out[..cfg.hidden], &pos[..cfg.hidden], "token 0 is cell (0, 0)");
        // token 1 in merge-block order is cell (0, 1): the second token of the first block
        assert_eq!(&out[cfg.hidden..2 * cfg.hidden], &pos[cfg.hidden..2 * cfg.hidden]);
        // token 4 starts the second merge block: cell (0, 2)
        assert_eq!(&out[4 * cfg.hidden..5 * cfg.hidden], &pos[2 * cfg.hidden..3 * cfg.hidden]);
    }

    #[test]
    fn a_forward_has_one_token_per_merge_block_and_the_projector_width() {
        let cfg = tiny();
        let w = synthetic(&cfg, 12, 7);
        let grid = [[1usize, 4, 4]];
        let out = w.forward(&pixels(16, cfg.patch_in(), 1), &grid).unwrap();
        assert_eq!(out.tokens, 4);
        assert_eq!(out.vision_out.len(), 4 * cfg.merged_width());
        assert_eq!(out.projector_out.len(), 4 * 12);
        assert!(out.projector_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_two_image_prompt_equals_each_image_run_alone_bit_for_bit() {
        // every frame is its own full-attention block and every row is independent of the others, so the joint run is the
        // concatenation of the separate runs (this is what makes the multi-image scatter order well defined)
        let cfg = tiny();
        let w = synthetic(&cfg, 12, 11);
        let a = pixels(16, cfg.patch_in(), 3);
        let b = pixels(16, cfg.patch_in(), 9);
        let joint: Vec<f32> = a.iter().chain(&b).copied().collect();
        let both = w.forward(&joint, &[[1, 4, 4], [1, 4, 4]]).unwrap();
        let ra = w.forward(&a, &[[1, 4, 4]]).unwrap();
        let rb = w.forward(&b, &[[1, 4, 4]]).unwrap();
        assert_eq!(both.tokens, 8);
        assert_eq!(&both.vision_out[..ra.vision_out.len()], &ra.vision_out[..]);
        assert_eq!(&both.vision_out[ra.vision_out.len()..], &rb.vision_out[..]);
        assert_eq!(&both.projector_out[..ra.projector_out.len()], &ra.projector_out[..]);
        assert_eq!(&both.projector_out[ra.projector_out.len()..], &rb.projector_out[..]);
    }

    #[test]
    fn a_two_frame_grid_equals_two_one_frame_grids() {
        // the temporal patch pairs frames in the data; the tower sees t identical copies of the spatial layout, one block per frame
        let cfg = tiny();
        let w = synthetic(&cfg, 12, 5);
        let frame = pixels(4, cfg.patch_in(), 21);
        let video: Vec<f32> = frame.iter().chain(&frame).copied().collect();
        let v = w.forward(&video, &[[2, 2, 2]]).unwrap();
        let one = w.forward(&frame, &[[1, 2, 2]]).unwrap();
        assert_eq!(v.tokens, 2);
        assert_eq!(&v.projector_out[..one.projector_out.len()], &one.projector_out[..]);
        assert_eq!(&v.projector_out[one.projector_out.len()..], &one.projector_out[..]);
    }

    #[test]
    fn a_grid_that_is_not_whole_merge_blocks_or_short_pixels_are_refused() {
        let cfg = tiny();
        let w = synthetic(&cfg, 12, 2);
        assert!(w.forward(&pixels(3, cfg.patch_in(), 0), &[[1, 1, 3]]).is_err());
        assert!(w.forward(&pixels(15, cfg.patch_in(), 0), &[[1, 4, 4]]).is_err());
    }

    #[test]
    fn scatter_writes_rows_in_order_and_refuses_a_count_mismatch() {
        let ids = [5u32, 9, 9, 7, 9];
        let mut embeds = vec![0.0f32; 5 * 2];
        let img = [1.0f32, 1.5, 2.0, 2.5, 3.0, 3.5];
        assert_eq!(scatter_image_rows(&ids, &mut embeds, 2, &img, 9).unwrap(), 3);
        assert_eq!(&embeds[2..4], &[1.0, 1.5]);
        assert_eq!(&embeds[4..6], &[2.0, 2.5]);
        assert_eq!(&embeds[8..10], &[3.0, 3.5]);
        assert_eq!(&embeds[0..2], &[0.0, 0.0], "non-image rows are untouched");
        assert!(scatter_image_rows(&ids, &mut embeds, 2, &img[..4], 9).is_err());
    }

    #[test]
    fn from_tensors_names_the_first_missing_or_mis_shaped_tensor() {
        let cfg = tiny();
        let w = synthetic(&cfg, 12, 3);
        let mut table: std::collections::BTreeMap<String, Vec<f32>> = Default::default();
        let mut put = |k: &str, v: &[f32]| {
            table.insert(k.to_string(), v.to_vec());
        };
        put("model.visual.patch_embed.proj.weight", &w.patch_w);
        put("model.visual.patch_embed.proj.bias", &w.patch_b);
        put("model.visual.pos_embed.weight", &w.pos);
        put("model.visual.merger.norm.weight", &w.merger_norm_w);
        put("model.visual.merger.norm.bias", &w.merger_norm_b);
        put("linear_proj.0.weight", &w.proj0_w);
        put("linear_proj.0.bias", &w.proj0_b);
        put("linear_proj.2.weight", &w.proj2_w);
        put("linear_proj.2.bias", &w.proj2_b);
        for (i, b) in w.blocks.iter().enumerate() {
            let p = format!("model.visual.blocks.{i}.");
            put(&format!("{p}norm1.weight"), &b.norm1_w);
            put(&format!("{p}norm1.bias"), &b.norm1_b);
            put(&format!("{p}attn.qkv.weight"), &b.qkv_w);
            put(&format!("{p}attn.qkv.bias"), &b.qkv_b);
            put(&format!("{p}attn.proj.weight"), &b.proj_w);
            put(&format!("{p}attn.proj.bias"), &b.proj_b);
            put(&format!("{p}norm2.weight"), &b.norm2_w);
            put(&format!("{p}norm2.bias"), &b.norm2_b);
            put(&format!("{p}mlp.linear_fc1.weight"), &b.fc1_w);
            put(&format!("{p}mlp.linear_fc1.bias"), &b.fc1_b);
            put(&format!("{p}mlp.linear_fc2.weight"), &b.fc2_w);
            put(&format!("{p}mlp.linear_fc2.bias"), &b.fc2_b);
        }
        let rebuilt = HostVision::from_tensors(&cfg, 12, &|n| table.get(n).cloned()).unwrap();
        assert_eq!(rebuilt, w, "every tensor round-trips through the name table");
        table.remove("model.visual.blocks.1.mlp.linear_fc2.bias");
        let e = HostVision::from_tensors(&cfg, 12, &|n| table.get(n).cloned()).unwrap_err();
        assert!(e.contains("blocks.1.mlp.linear_fc2.bias"), "{e}");
        table.insert("model.visual.blocks.1.mlp.linear_fc2.bias".into(), vec![0.0; 3]);
        let e = HostVision::from_tensors(&cfg, 12, &|n| table.get(n).cloned()).unwrap_err();
        assert!(e.contains("expected"), "{e}");
    }
}

#[cfg(test)]
mod multimodal_tests {
    use super::*;

    const TOK: ImageTokens =
        ImageTokens { image: 157157, video: 156909, vision_start: 157158, vision_end: 157159, video_start: Some(157160) };

    /// The tiny tower of `encoder_tests` (2 blocks, 16 wide, 2 heads, 2 x 2 x 2 x 3 patches, a 4 x 4 grid, 2 x 2 merge).
    fn tiny() -> VisionConfig {
        VisionConfig {
            depth: 2,
            hidden: 16,
            intermediate: 24,
            heads: 2,
            in_channels: 3,
            patch_size: 2,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            num_position_embeddings: 16,
            out_hidden_size: 32,
        }
    }

    const TEXT: usize = 12;

    /// Deterministic pixel values that fp16 holds exactly (multiples of 1/64 in `[-0.5, 0.5)`), `patches * patch_in` of them.
    fn pixels(patches: usize, patch_in: usize, seed: u32) -> Vec<f32> {
        (0..patches * patch_in)
            .map(|i| ((((i as u32).wrapping_mul(2654435761).wrapping_add(seed)) >> 8) % 64) as f32 / 64.0 - 0.5)
            .collect()
    }

    #[test]
    fn fp16_and_bf16_conversions_are_exact_and_the_bf16_rounding_is_to_nearest_even() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24), "the smallest subnormal");
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert!((f16_to_f32(gb_vision::f32_to_f16_bits(0.3)) - 0.3).abs() < 1e-3, "fp16 rounds 0.3 to 11 bits");
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        // a tie between 0x3f80 and 0x3f81 goes to the even 0x3f80; a tie between 0x3f81 and 0x3f82 goes to 0x3f82
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 0x3f82);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(f32::NAN), 0x7fc0);
    }

    #[test]
    fn scatter_runs_cut_each_run_at_the_chunk_edges_and_cover_every_placeholder_once() {
        let runs = [PlaceholderRun { start: 3, tokens: 4 }, PlaceholderRun { start: 9, tokens: 2 }];
        let at = |c: std::ops::Range<usize>| scatter_runs(&runs, c);
        assert_eq!(at(0..4), vec![ScatterRun { image: 0, row: 3, rows: 1, first: 0 }]);
        assert_eq!(
            at(4..10),
            vec![ScatterRun { image: 0, row: 0, rows: 3, first: 1 }, ScatterRun { image: 1, row: 5, rows: 1, first: 0 }]
        );
        assert_eq!(
            at(5..6),
            vec![ScatterRun { image: 0, row: 0, rows: 1, first: 2 }],
            "the middle of a run keeps its feature offset"
        );
        assert!(at(11..20).is_empty());
        // over any partition of the prompt the parts add up to the runs, and each feature row is written once
        for piece in [1usize, 2, 3, 5, 18] {
            let mut seen: Vec<(usize, usize)> = Vec::new();
            for c0 in (0..18).step_by(piece) {
                for s in at(c0..(c0 + piece).min(18)) {
                    for k in 0..s.rows {
                        seen.push((s.image, s.first + k));
                    }
                }
            }
            seen.sort();
            let want: Vec<(usize, usize)> = (0..4).map(|f| (0, f)).chain((0..2).map(|f| (1, f))).collect();
            assert_eq!(seen, want, "piece {piece}");
        }
    }

    #[test]
    fn a_text_prompt_has_one_dimensional_positions_and_no_delta() {
        let (flat, delta) = prompt_rope3(&[10, 11, 12], &[], &TOK, 2).unwrap();
        assert_eq!(flat, vec![0, 0, 0, 1, 1, 1, 2, 2, 2]);
        assert_eq!(delta, 0);
    }

    /// A two-image prompt (images of 4 and 6 LM tokens, with text around them) expanded the way the server expands it, and the
    /// pixels of each image. Returns `(ids, grids, runs)`.
    fn two_image_prompt() -> (Vec<u32>, Vec<[usize; 3]>, Vec<PlaceholderRun>) {
        let ids = vec![
            10,
            11,
            TOK.vision_start,
            157157,
            157157,
            157157,
            157157,
            TOK.vision_end,
            12,
            TOK.vision_start,
            157157,
            157157,
            157157,
            157157,
            157157,
            157157,
            TOK.vision_end,
            13,
        ];
        let grids = vec![[1usize, 4, 4], [1, 4, 6]];
        let runs = vec![PlaceholderRun { start: 3, tokens: 4 }, PlaceholderRun { start: 10, tokens: 6 }];
        (ids, grids, runs)
    }

    #[test]
    fn a_two_image_prompt_expands_to_its_runs_positions_and_delta() {
        let (ids, grids, runs) = two_image_prompt();
        // the runs the prompt carries are the ones the plan names
        for r in &runs {
            assert!(ids[r.start - 1] == TOK.vision_start && ids[r.start..r.start + r.tokens].iter().all(|&t| t == TOK.image));
        }
        let (flat, delta) = prompt_rope3(&ids, &grids, &TOK, 2).unwrap();
        assert_eq!(flat.len(), 3 * ids.len());
        // the second image's temporal base continues after the first image's block: it is strictly above the first's maximum
        let at = |i: usize| [flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]];
        let first_max = (3..7).map(|i| at(i).into_iter().max().unwrap()).max().unwrap();
        assert!((10..16).all(|i| at(i)[0] > first_max), "the second image's T is past the first image's maximum");
        // the generated tokens continue at the prompt's maximum + 1 (the delta is that minus the prompt length)
        let overall = (0..ids.len()).map(|i| at(i).into_iter().max().unwrap()).max().unwrap() as i64;
        assert_eq!(delta, overall + 1 - ids.len() as i64);
        assert!(prompt_rope3(&ids, &grids[..1], &TOK, 2).is_err(), "one grid for two runs is refused");
    }

    /// The rows an assembled prompt takes: the table's rows for text, the features of each image for its run, and the whole
    /// prompt's rows built in one scatter or piece by piece (the backend's prefill pieces) must agree bit for bit.
    #[test]
    fn a_prompt_assembled_in_pieces_equals_the_whole_prompt_assembly_and_takes_each_images_projected_rows() {
        let cfg = tiny();
        let tower = synthetic(&cfg, TEXT, 9);
        let (ids, grids, runs) = two_image_prompt();
        let (pa, pb) = (pixels(16, cfg.patch_in(), 3), pixels(24, cfg.patch_in(), 5));
        let a = tower.forward(&pa, &grids[..1]).unwrap();
        let b = tower.forward(&pb, &grids[1..]).unwrap();
        // the joint run of the two images is the two runs one after the other (the order the feature list is kept in)
        let joint = tower.forward(&[pa.clone(), pb.clone()].concat(), &grids).unwrap();
        assert_eq!(&joint.projector_out[..a.projector_out.len()], &a.projector_out[..]);
        assert_eq!(&joint.projector_out[a.projector_out.len()..], &b.projector_out[..]);
        let feats = [
            ProjectedImage::from_f32(a.tokens, TEXT, &a.projector_out).unwrap(),
            ProjectedImage::from_f32(b.tokens, TEXT, &b.projector_out).unwrap(),
        ];
        // a table of bf16-exact rows
        let vocab = 32usize;
        let table: Vec<f32> = (0..vocab * TEXT).map(|i| bf16_to_f32(f32_to_bf16((i as f32 * 0.37).sin()))).collect();
        let gather = |lo: usize, hi: usize| -> Vec<f32> {
            ids[lo..hi].iter().flat_map(|&t| table[(t as usize % vocab) * TEXT..][..TEXT].to_vec()).collect()
        };
        let place = |rows: &mut [f32], lo: usize, hi: usize| {
            for s in scatter_runs(&runs, lo..hi) {
                for k in 0..s.rows {
                    let f = feats[s.image].row(s.first + k);
                    let at = (s.row + k) * TEXT;
                    for (d, &v) in rows[at..at + TEXT].iter_mut().zip(f) {
                        *d = bf16_to_f32(v);
                    }
                }
            }
        };
        let mut whole = gather(0, ids.len());
        place(&mut whole, 0, ids.len());
        // every image row is the projected row of its run; every text row is the table's row
        for (i, &t) in ids.iter().enumerate() {
            let row = &whole[i * TEXT..(i + 1) * TEXT];
            if t == 157157 {
                let (k, r) = runs.iter().enumerate().find(|(_, r)| i >= r.start && i < r.start + r.tokens).unwrap();
                let want = feats[k].row(i - r.start);
                assert!(row.iter().zip(want).all(|(x, &b)| x.to_bits() == bf16_to_f32(b).to_bits()), "row {i}");
            } else {
                assert_eq!(row, &table[(t as usize % vocab) * TEXT..][..TEXT], "text row {i}");
            }
        }
        // the same prompt in pieces of 5, 4 and 18 rows, each piece assembled on its own
        for piece in [5usize, 4, 18] {
            let mut assembled = Vec::new();
            for lo in (0..ids.len()).step_by(piece) {
                let hi = (lo + piece).min(ids.len());
                let mut rows = gather(lo, hi);
                place(&mut rows, lo, hi);
                assembled.extend(rows);
            }
            assert!(assembled.iter().zip(&whole).all(|(x, y)| x.to_bits() == y.to_bits()), "pieces of {piece} rows");
            assert_eq!(assembled.len(), whole.len());
        }
    }
}
