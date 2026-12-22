//! The Ling-3.2-Air vision tower and projector on the device: the graph of `vision.rs`'s f32 reference (`qwen3_moe_vit` 27 x 1152, then
//! `linear_proj`), run with the shared vision kernels.
//!
//! Numerics: an fp32 residual stream, fp16 GEMM operands and activations with fp32 accumulation, fp32 LayerNorm and softmax statistics
//! (the MiniCPM-V tower's regime, `gb_cuda::mcv_vision`). The GEMMs are `mcv_vision::gemm` over the checkpoint's `[out, in]` matrices
//! with fp32 bias epilogues (the residual adds in place); the 2-D rotary and the attention are the Qwen tower's head-dim-72 kernels
//! (`gb_cuda::vision`). The interpolated position rows and the rotary angles are computed on the host by the reference's own functions
//! and uploaded per image. The MLP's 4304 is padded to 4320 with zero rows of `linear_fc1` and zero columns of `linear_fc2`, so the
//! down projection takes the GEMM's fast path; GELU(0) = 0, so the padding adds nothing.
//!
//! One still image a call (`t = 1`): the whole image is one attention segment, as in the reference.

use super::vision::{fast_pos_embed, vision_rope, HostVision, LN_EPS};
use crate::error::ModelError;
use gb_cuda::mcv_vision::{self as mcv, Epi};
use gb_cuda::vision as vis;
use gb_cuda::{rt, CudaError, DevBuf, Stream};

/// A linear on the device: fp16 `[n, k]` (padded rows and columns are zero) and fp32 bias `[n]`.
struct DevLinear {
    w: DevBuf,
    b: DevBuf,
    n: usize,
    k: usize,
}

struct DevNorm {
    w: DevBuf,
    b: DevBuf,
}

struct DevBlock {
    norm1: DevNorm,
    norm2: DevNorm,
    q: DevLinear,
    k: DevLinear,
    v: DevLinear,
    proj: DevLinear,
    fc1: DevLinear,
    fc2: DevLinear,
}

/// Scratch for images of up to `patches` patches. Allocated once at boot for the server's token cap
/// ([`DeviceTower::reserve_workspace`]), and grown only if a caller asks for more (a cap smaller than an image the encoder
/// accepted, which the preprocessor's own ceiling rules out in service).
struct Workspace {
    patches: usize,
    xin: DevBuf,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    att: DevBuf,
    mlp: DevBuf,
    y16: DevBuf,
    out32: DevBuf,
    cs: DevBuf,
}

/// The tower and projector on the device, with a stream of its own.
///
/// The encoder runs on whichever request thread takes the service, so the tower binds the calling thread to the device it was built on
/// before every launch ([`DeviceTower::forward`]); the device is recorded at construction.
pub struct DeviceTower {
    /// The tower's shape (the config of the checkpoint).
    cfg: crate::families::bailing_moe_v3::config::VisionConfig,
    /// The projector's output width: the language model's hidden size.
    text_hidden: usize,
    /// The position table `[num_position_embeddings, hidden]` (host): each image's interpolated rows are computed from it on the host.
    pos: Vec<f32>,
    patch: DevLinear,
    blocks: Vec<DevBlock>,
    merger_norm: DevNorm,
    proj0: DevLinear,
    proj2: DevLinear,
    inter_pad: usize,
    st: Stream,
    /// The device the weights, the stream and the workspace were allocated on (`cudaGetDevice` when the tower was built).
    device_id: i32,
    ws: Option<Workspace>,
    weight_bytes: usize,
}

/// `n` rounded up to the GEMM's fast path (a multiple of 32).
fn pad32(n: usize) -> usize {
    n.div_ceil(32) * 32
}

fn f16_bits(v: f32, what: &str) -> Result<u16, String> {
    if !v.is_finite() || v.abs() > 65504.0 {
        return Err(format!("{what}: value {v} does not fit fp16"));
    }
    Ok(gb_exl3::f16::f64_to_f16(v as f64))
}

/// Rows `[r0, r0 + n)` of the `[d_out, k]` matrix `w` (bias `b`, `d_out` long) as a device linear padded to `n_pad` rows and `k_pad`
/// columns. A window past the matrix's rows, or a padded size too small for it, is refused by name (the boot then fails closed with
/// `--no-vision` or the `REXL3_LING32_HOST_VISION=1` opt-in named; nothing panics). Returns the linear and its device bytes.
fn dev_linear(
    w: &[f32],
    b: &[f32],
    k: usize,
    r0: usize,
    n: usize,
    n_pad: usize,
    k_pad: usize,
    what: &str,
) -> Result<(DevLinear, usize), String> {
    let d_out = b.len();
    if w.len() != d_out * k || r0 + n > d_out || n > n_pad || k > k_pad {
        return Err(format!(
            "{what}: rows {r0}..{} of a {d_out} x {k} linear do not fit a {n_pad} x {k_pad} padded device linear",
            r0 + n
        ));
    }
    let mut dev = vec![0u16; n_pad * k_pad];
    for r in 0..n {
        let src = &w[(r0 + r) * k..(r0 + r + 1) * k];
        for (c, &v) in src.iter().enumerate() {
            dev[r * k_pad + c] = f16_bits(v, what)?;
        }
    }
    let mut bias = vec![0f32; n_pad];
    bias[..n].copy_from_slice(&b[r0..r0 + n]);
    let bytes = dev.len() * 2 + bias.len() * 4;
    let wd = DevBuf::from_slice(&dev).map_err(|e| format!("{what}: {e}"))?;
    let bd = DevBuf::from_slice(&bias).map_err(|e| format!("{what}: {e}"))?;
    Ok((DevLinear { w: wd, b: bd, n: n_pad, k: k_pad }, bytes))
}

/// `r`'s value, its byte count added to `bytes`.
fn take<T>(r: (T, usize), bytes: &mut usize) -> T {
    *bytes += r.1;
    r.0
}

fn dev_norm(w: &[f32], b: &[f32], what: &str) -> Result<(DevNorm, usize), String> {
    let wd = DevBuf::from_slice(w).map_err(|e| format!("{what}: {e}"))?;
    let bd = DevBuf::from_slice(b).map_err(|e| format!("{what}: {e}"))?;
    Ok((DevNorm { w: wd, b: bd }, (w.len() + b.len()) * 4))
}

impl DeviceTower {
    /// Upload `t`'s weights. Refuses (by name) shapes the kernels do not take: head_dim other than 72, widths that are not multiples of
    /// 32, a merge other than 2, and no device on this thread.
    pub fn new(t: &HostVision) -> Result<Self, String> {
        let cfg = t.cfg.clone();
        let ph = t.text_hidden;
        if cfg.head_dim() != vis::HEAD_DIM {
            return Err(format!("head_dim {} (the device attention takes {})", cfg.head_dim(), vis::HEAD_DIM));
        }
        let (h, pin, mw) = (cfg.hidden, cfg.patch_in(), cfg.merged_width());
        if h % 32 != 0 || pin % 32 != 0 || ph % 32 != 0 || cfg.spatial_merge_size != 2 {
            return Err(format!("hidden {h} / patch {pin} / projector {ph} / merge {}", cfg.spatial_merge_size));
        }
        // the weights, the stream and the workspace are allocated on this thread's current device: record it for `forward`
        let device_id = rt::current_device().map_err(|e| format!("device: {e}"))?;
        let inter_pad = pad32(cfg.intermediate);
        let mut bytes = 0usize;
        let patch = take(dev_linear(&t.patch_w, &t.patch_b, pin, 0, h, h, pin, "patch_embed")?, &mut bytes);
        let mut blocks = Vec::with_capacity(t.blocks.len());
        for (i, b) in t.blocks.iter().enumerate() {
            let w = |s: &str| format!("blocks.{i}.{s}");
            let by = &mut bytes;
            blocks.push(DevBlock {
                norm1: take(dev_norm(&b.norm1_w, &b.norm1_b, &w("norm1"))?, by),
                norm2: take(dev_norm(&b.norm2_w, &b.norm2_b, &w("norm2"))?, by),
                q: take(dev_linear(&b.qkv_w, &b.qkv_b, h, 0, h, h, h, &w("attn.qkv"))?, by),
                k: take(dev_linear(&b.qkv_w, &b.qkv_b, h, h, h, h, h, &w("attn.qkv"))?, by),
                v: take(dev_linear(&b.qkv_w, &b.qkv_b, h, 2 * h, h, h, h, &w("attn.qkv"))?, by),
                proj: take(dev_linear(&b.proj_w, &b.proj_b, h, 0, h, h, h, &w("attn.proj"))?, by),
                fc1: take(dev_linear(&b.fc1_w, &b.fc1_b, h, 0, cfg.intermediate, inter_pad, h, &w("mlp.linear_fc1"))?, by),
                fc2: take(dev_linear(&b.fc2_w, &b.fc2_b, cfg.intermediate, 0, h, h, inter_pad, &w("mlp.linear_fc2"))?, by),
            });
        }
        let merger_norm = take(dev_norm(&t.merger_norm_w, &t.merger_norm_b, "merger.norm")?, &mut bytes);
        let proj0 = take(dev_linear(&t.proj0_w, &t.proj0_b, mw, 0, ph, ph, mw, "linear_proj.0")?, &mut bytes);
        let proj2 = take(dev_linear(&t.proj2_w, &t.proj2_b, ph, 0, ph, ph, ph, "linear_proj.2")?, &mut bytes);
        debug_assert_eq!(bytes as u64, super::vision::device_weight_bytes(&cfg, ph));
        let st = Stream::new_nonblocking().map_err(|e| format!("stream: {e}"))?;
        Ok(Self {
            cfg,
            text_hidden: ph,
            pos: t.pos.clone(),
            patch,
            blocks,
            merger_norm,
            proj0,
            proj2,
            inter_pad,
            st,
            device_id,
            ws: None,
            weight_bytes: bytes,
        })
    }

    /// Device bytes the weights hold (fp16 matrices, fp32 biases and norms).
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Allocate the encoder's workspace for images of up to `patches` patches now, at the boot, instead of on the first request
    /// that carries an image. The memory plan prices this workspace (`vision::scratch_items`, part of
    /// `MemoryProfile::vision_reserve_bytes`), so allocating it lazily would take device memory the plan had given to the KV pool
    /// and grow it with the largest image the server happened to see.
    pub fn reserve_workspace(&mut self, patches: usize) -> Result<(), ModelError> {
        self.workspace(patches)
    }

    fn workspace(&mut self, p: usize) -> Result<(), ModelError> {
        if self.ws.as_ref().is_some_and(|w| w.patches >= p) {
            return Ok(());
        }
        let (h, tokens) = (self.cfg.hidden, p / 4);
        let (pin, ph) = (self.cfg.patch_in(), self.text_hidden);
        self.ws = None;
        self.ws = Some(Workspace {
            patches: p,
            xin: DevBuf::alloc(p * pin * 2)?,
            x: DevBuf::alloc(p * h * 4)?,
            h: DevBuf::alloc(p * h * 2)?,
            q: DevBuf::alloc(p * h * 2)?,
            k: DevBuf::alloc(p * h * 2)?,
            v: DevBuf::alloc(p * h * 2)?,
            att: DevBuf::alloc(p * h * 2)?,
            mlp: DevBuf::alloc(p * self.inter_pad * 2)?,
            y16: DevBuf::alloc(tokens * ph * 2)?,
            out32: DevBuf::alloc(tokens * ph * 4)?,
            cs: DevBuf::alloc(p * vis::HEAD_DIM * 4)?,
        });
        Ok(())
    }

    /// The projector's output `[tokens, text_hidden]` (f32, host) of one still image: `patches` are its fp16 patch rows
    /// `[gh * gw, patch_dim]` in the processor's block-major order, `gh` and `gw` even. A non-finite output is an error
    /// ([`ModelError::Numeric`]), and the stream is drained on every path, so no launch of this call outlives it.
    pub fn forward(&mut self, patches: &[u16], gh: usize, gw: usize) -> Result<Vec<f32>, ModelError> {
        let (h, pin, merge, hd) = (self.cfg.hidden, self.cfg.patch_in(), self.cfg.spatial_merge_size, self.cfg.head_dim());
        let p = gh * gw;
        if p == 0 || gh % merge != 0 || gw % merge != 0 || patches.len() != p * pin {
            return Err(ModelError::Request(format!(
                "device vision tower: {} patch values for a {gh}x{gw} grid of {pin} a patch",
                patches.len()
            )));
        }
        let (ph, tokens) = (self.text_hidden, p / (merge * merge));
        let grid = [[1, gh, gw]];
        let pos = fast_pos_embed(&self.pos, h, self.cfg.position_grid(), &grid, merge);
        let (cos, sin) = vision_rope(&grid, merge, hd);
        // the kernel's tables: per patch the first half of its cos row then of its sin row (the full row repeats the half)
        let half = hd / 2;
        let mut cs = Vec::with_capacity(p * vis::HEAD_DIM);
        for i in 0..p {
            cs.extend_from_slice(&cos[i * hd..i * hd + half]);
            cs.extend_from_slice(&sin[i * hd..i * hd + half]);
        }
        // CUDA's current device is per host thread, and this thread may be any request thread: bind it to the tower's device before the
        // workspace is (re)allocated or anything is launched.
        rt::set_device(self.device_id).map_err(ModelError::Cuda)?;
        self.workspace(p)?;
        let Self { patch, blocks, merger_norm, proj0, proj2, inter_pad, st, ws, cfg, .. } = self;
        let ws = ws.as_mut().expect("workspace");
        let launch = Launch { hidden: h, heads: cfg.heads, patch, blocks, merger_norm, proj0, proj2, ip: *inter_pad, st: &*st };
        let launched = launch_image(&launch, ws, patches, &pos, &cs, p);
        // Drain the stream on every path. A launch that failed part-way leaves the ones before it in flight, and they still read and write
        // the workspace, which the next call may replace: nothing may outlive this call.
        let drained = st.sync();
        launched.map_err(ModelError::Cuda)?;
        drained.map_err(ModelError::Cuda)?;
        let mut out = vec![0f32; tokens * ph];
        ws.out32.download_range(0, &mut out).map_err(ModelError::Cuda)?;
        ensure_finite(&out)?;
        Ok(out)
    }
}

/// What one image's launches read: the tower's weights, and the stream they queue on.
struct Launch<'a> {
    hidden: usize,
    heads: usize,
    patch: &'a DevLinear,
    blocks: &'a [DevBlock],
    merger_norm: &'a DevNorm,
    proj0: &'a DevLinear,
    proj2: &'a DevLinear,
    /// The MLP width padded to the GEMM's fast path.
    ip: usize,
    st: &'a Stream,
}

/// Queues the tower and the projector for `p` patches on `l.st`; the projector's output is left in `ws.out32`. Nothing here
/// synchronises: [`DeviceTower::forward`] drains the stream whether this returns `Ok` or not.
fn launch_image(l: &Launch<'_>, ws: &mut Workspace, patches: &[u16], pos: &[f32], cs: &[f32], p: usize) -> Result<(), CudaError> {
    let (h, heads, st) = (l.hidden, l.heads, l.st);
    let tokens = p / 4;
    let gemm = |epi: Epi, a: &DevBuf, w: &DevLinear, c: &mut DevBuf, m: usize| {
        mcv::gemm(epi, a, &w.w, Some(&w.b), c, 0, m, w.n, w.k, w.n, st)
    };
    mcv::h2d(&mut ws.xin, patches, st)?;
    mcv::h2d(&mut ws.cs, cs, st)?;
    // x = pos + (patches @ W^T + b): the position rows first, then the patch embedding added in place (fp32)
    mcv::h2d(&mut ws.x, pos, st)?;
    gemm(Epi::BiasAddF32, &ws.xin, l.patch, &mut ws.x, p)?;
    for b in l.blocks {
        mcv::layernorm(&ws.x, &b.norm1.w, &b.norm1.b, &mut ws.h, p, h, LN_EPS, st)?;
        gemm(Epi::BiasF16, &ws.h, &b.q, &mut ws.q, p)?;
        gemm(Epi::BiasF16, &ws.h, &b.k, &mut ws.k, p)?;
        gemm(Epi::BiasF16, &ws.h, &b.v, &mut ws.v, p)?;
        vis::rope2d(&mut ws.q, &mut ws.k, &ws.cs, p, heads, st)?;
        vis::attention(&ws.q, &ws.k, &ws.v, &mut ws.att, p, heads, st)?;
        gemm(Epi::BiasAddF32, &ws.att, &b.proj, &mut ws.x, p)?;
        mcv::layernorm(&ws.x, &b.norm2.w, &b.norm2.b, &mut ws.h, p, h, LN_EPS, st)?;
        debug_assert_eq!(b.fc1.n, l.ip);
        gemm(Epi::BiasGeluTanhF16, &ws.h, &b.fc1, &mut ws.mlp, p)?;
        gemm(Epi::BiasAddF32, &ws.mlp, &b.fc2, &mut ws.x, p)?;
    }
    // merger.norm per patch; 4 consecutive patches (one 2 x 2 block, block-major) are one `4 * hidden` row of the projector
    mcv::layernorm(&ws.x, &l.merger_norm.w, &l.merger_norm.b, &mut ws.h, p, h, LN_EPS, st)?;
    gemm(Epi::BiasGeluF16, &ws.h, l.proj0, &mut ws.y16, tokens)?;
    gemm(Epi::StoreF32, &ws.y16, l.proj2, &mut ws.out32, tokens)?;
    Ok(())
}

/// `Err` (`ModelError::Numeric`) naming the first non-finite element of a tower output. An activation past fp16's 65504 turns into inf in
/// the fp16 stages, and the norms after it turn inf into NaN: neither may reach the language model as image features.
pub(super) fn ensure_finite(out: &[f32]) -> Result<(), ModelError> {
    match out.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(ModelError::Numeric(format!(
            "vision tower output: element {i} of {} is not finite (an fp16 activation overflowed, or the input had non-finite values)",
            out.len()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_output_passes() {
        assert!(ensure_finite(&[0.0, -1.5, 65504.0, f32::MIN_POSITIVE]).is_ok());
        assert!(ensure_finite(&[]).is_ok());
    }

    #[test]
    fn non_finite_output_is_refused_at_its_first_element() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            match ensure_finite(&[1.0, 2.0, bad, f32::NAN]) {
                Err(ModelError::Numeric(m)) => assert!(m.contains("element 2 of 4"), "{m}"),
                other => panic!("expected a Numeric refusal, got {other:?}"),
            }
        }
    }

    #[test]
    fn refused_windows_and_weights_are_errors_not_panics() {
        // a 4 x 3 linear with a 4-row bias
        let w = vec![0.5f32; 4 * 3];
        let b = vec![0.0f32; 4];
        assert!(dev_linear(&w, &b, 3, 2, 4, 4, 3, "window").is_err());
        assert!(dev_linear(&w, &b, 3, 0, 4, 2, 3, "rows").is_err());
        assert!(dev_linear(&w, &b, 3, 0, 4, 4, 2, "cols").is_err());
        let mut bad = w.clone();
        bad[5] = f32::NAN;
        assert!(dev_linear(&bad, &b, 3, 0, 4, 4, 3, "weight").is_err());
        let mut big = w.clone();
        big[0] = 70000.0;
        assert!(dev_linear(&big, &b, 3, 0, 4, 4, 3, "range").is_err());
    }
}
