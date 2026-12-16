//! CUDA device weight loader for Inkling-2-Mini packs (multi-shard or single-shard EXL3 + optional DSpark sidecar + vision tower).
//!
//! Every EXL3 group validates its `.mul1` marker (`0x83DCD12D`) on load and constructs a [`gb_cuda::exl3_linear::Exl3Weights`]
//! supporting all 11 widths in `Bits::ALL_TWICE` (including half-integer `1.5`, `2.5`, `3.5` via `Exl3Weights::forward_any`).

use super::config::Inkling2Config;
use super::inventory::{SidecarMode, MUL1_MARKER};
use super::weights::{Group, Inkling2Weights, Linear, Loc};
use gb_cuda::arena::Arena;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::inkling2_loop;
use gb_cuda::loader::{Loader, Options as LoadOptions, Report as LoadReport, Xform};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_exl3::{checkpoint, Bits, Codebook};
use std::path::Path;

/// A linear weight on the device: either a quantized EXL3 group (any width in `Bits::ALL_TWICE`) or a plain BF16 `[n, k]` weight.
pub enum DeviceLinear {
    Exl3(Exl3Weights),
    Bf16 { weight: DevBuf, k: usize, n: usize },
}

impl DeviceLinear {
    pub fn k(&self) -> usize {
        match self {
            DeviceLinear::Exl3(w) => w.k,
            DeviceLinear::Bf16 { k, .. } => *k,
        }
    }

    pub fn n(&self) -> usize {
        match self {
            DeviceLinear::Exl3(w) => w.n,
            DeviceLinear::Bf16 { n, .. } => *n,
        }
    }

    /// Run `y = x @ W^T` in BF16 (supports both all-11-width EXL3 and plain BF16 linears).
    pub fn forward_bf16(&self, x: &DevBuf, y: &mut DevBuf, rows: usize, ws: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
        match self {
            DeviceLinear::Exl3(w) => w.forward_any(x, y, rows, Dtype::BF16, Dtype::BF16, ws, st),
            DeviceLinear::Bf16 { weight, k, n } => inkling2_loop::bf16_linear(x, weight, None, y, rows, *k, *n, st),
        }
    }
}

/// Static (`weight [C, 4]`) or dynamic (`static_w [4, C]`, `weight_proj [kv_heads*4, H]`) K/V short convolution weights.
pub enum KvSconvWeights {
    Static { weight: DevBuf },
    Dynamic { static_w: DevBuf, weight_proj: DevBuf },
}

/// Rank-64 message-gate controller (`down [64, 4608]`, `forget [2304, 64]`, `gain [2304, 64]`, all BF16).
pub struct ControllerWeights {
    pub down: DevBuf,
    pub forget: DevBuf,
    pub gain: DevBuf,
}

/// Core-layer cross-pass controllers (`attn`, `k`, `v`, `mlp`).
pub struct LoopControllers {
    pub attn: ControllerWeights,
    pub k: ControllerWeights,
    pub v: ControllerWeights,
    pub mlp: ControllerWeights,
}

/// Attention pre-norm: single `attn_norm` on sliding layers, three `{q,k,v}_input_norm` on full layers.
pub enum AttnNormWeights {
    Sliding { attn_norm: DevBuf },
    Full { q_norm: DevBuf, k_norm: DevBuf, v_norm: DevBuf },
}

/// One physical layer's device weights (24 physical layers in total).
pub struct LayerDeviceWeights {
    pub is_full: bool,
    pub attn_norm: AttnNormWeights,
    pub mlp_norm: DevBuf,
    pub attn_sconv: DevBuf,
    pub mlp_sconv: DevBuf,
    pub k_sconv: KvSconvWeights,
    pub v_sconv: KvSconvWeights,
    pub wq_du: Exl3Weights,
    pub wk_dv: Exl3Weights,
    pub wv_dv: Exl3Weights,
    pub wo_ud: Exl3Weights,
    pub gate_attn: Exl3Weights,
    pub wr_du: Exl3Weights,
    pub q_l2_clip: DevBuf,
    pub rel_l2_clip: DevBuf,
    pub attn_sink_proj: DevBuf,
    pub rel_logits_proj: DevBuf,
    pub router_weight: DevBuf,
    pub router_bias: DevBuf,
    pub experts_gate: Vec<Exl3Weights>,
    pub experts_up: Vec<Exl3Weights>,
    pub experts_down: Vec<Exl3Weights>,
    /// Device pointer tables for the zero-sync decode MoE ([`super::moe_fast`]); `None` if the layer does not fit the kernel.
    pub fast_moe: Option<gb_cuda::inkling2_moe::Tables>,
    pub controllers: Option<LoopControllers>,
}

/// Block-attention-residual and cross-pass message queries (all F32).
pub struct AttnResDeviceWeights {
    /// Length 24: `None` for layer 0, `Some([H])` for sliding, `Some([3, H])` for full layers.
    pub attn_queries: Vec<Option<DevBuf>>,
    /// Length 24: `[H]` per layer.
    pub mlp_queries: Vec<DevBuf>,
    /// Final residual query `[H]`.
    pub output_query: DevBuf,
    /// Per core layer `j in 0..12`, stacked `[4, H]` F32 query = `[queries[2j], kv[2j], kv[2j+1], queries[2j+1]]`.
    pub core_message_queries: Vec<DevBuf>,
}

/// One DSpark dense layer on device (3 layers total).
pub struct DsparkLayerWeights {
    pub dflare_norm: DevBuf,
    pub input_layernorm: DevBuf,
    pub post_attention_layernorm: DevBuf,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub k_norm_ctx: DevBuf,
    pub q_proj: DeviceLinear,
    pub k_proj: DeviceLinear,
    pub v_proj: DeviceLinear,
    pub o_proj: DeviceLinear,
    pub k_proj_ctx: DeviceLinear,
    pub v_proj_ctx: DeviceLinear,
    pub gate_proj: DeviceLinear,
    pub up_proj: DeviceLinear,
    pub down_proj: DeviceLinear,
}

/// Complete DSpark MTP sidecar on device (`mtp.safetensors`).
pub struct DsparkDeviceWeights {
    pub mode: SidecarMode,
    pub layers: Vec<DsparkLayerWeights>,
    /// Pre-computed rows of `softmax(fuse_weight)` in BF16: 4 rows `[4]` (3 layers + markov_head).
    pub fuse_alpha_rows: Vec<DevBuf>,
    pub mask_embed: DevBuf,
    pub norm: DevBuf,
    pub markov_dflare_norm: DevBuf,
    /// Always plain BF16 `[vocab, markov_rank]` embedding lookup table.
    pub markov_w1: DevBuf,
    /// Dequantized or plain BF16 `[3R, 2R + 2H]` for `gb_inkling2_mtp_rnn_step` (loaded as `DeviceLinear` + optional plain copy).
    pub rnn_proj: DeviceLinear,
    pub rnn_proj_bias: DevBuf,
    pub hidden_out: DeviceLinear,
    pub hidden_out_bias: DevBuf,
}

/// One ViT transformer block on device (23 blocks total).
pub struct VisionBlockWeights {
    pub ln_1_w: DevBuf,
    pub ln_1_b: DevBuf,
    pub ln_2_w: DevBuf,
    pub ln_2_b: DevBuf,
    pub ls_1_gamma: DevBuf,
    pub ls_2_gamma: DevBuf,
    pub q_proj: DeviceLinear,
    pub q_bias: DevBuf,
    pub k_proj: DeviceLinear,
    pub k_bias: DevBuf,
    pub v_proj: DeviceLinear,
    pub v_bias: DevBuf,
    pub out_proj: DeviceLinear,
    pub out_bias: DevBuf,
    pub c_fc: DeviceLinear,
    pub c_fc_bias: DevBuf,
    pub c_proj: DeviceLinear,
    pub c_proj_bias: DevBuf,
}

/// Complete vision tower on device (`model.visual.*`).
pub struct VisionDeviceWeights {
    pub class_embedding: DevBuf,
    pub cls_position_embedding: DevBuf,
    pub patch_embedding_w: DevBuf,
    pub position_embedding: DevBuf,
    pub ln_pre_w: DevBuf,
    pub ln_pre_b: DevBuf,
    pub blocks: Vec<VisionBlockWeights>,
    pub proj_in: DeviceLinear,
    pub proj_out: DeviceLinear,
}

/// All device-resident weights for an Inkling-2-Mini model pack.
pub struct DeviceWeights {
    pub embed: DevBuf,
    pub embed_norm: DevBuf,
    pub norm: DevBuf,
    pub unembed: Exl3Weights,
    pub attn_res: AttnResDeviceWeights,
    pub layers: Vec<LayerDeviceWeights>,
    pub dspark: Option<DsparkDeviceWeights>,
    pub vision: Option<VisionDeviceWeights>,
    pub total_bytes: u64,
}

/// Weight tensors are carved from arena blocks of this many bytes instead of one `cudaMalloc` each: a 14 GiB pack has about
/// 28,600 EXL3 buffers, and each separate allocation is rounded up to the driver's granule. A tensor larger than half a block
/// gets a block of its own (`Arena::alloc`), so the slack is the unused tail of the last block, at most this many bytes.
pub const WEIGHT_BLOCK_BYTES: usize = 64 << 20;

/// Carve a view of `v`'s bytes out of `arena` (256-byte aligned) and copy `v` into it. The copy is the same synchronous
/// host-to-device copy `DevBuf::from_slice` made.
fn carve<T: Copy>(arena: &Arena, v: &[T]) -> Result<DevBuf, CudaError> {
    let mut buf = arena.alloc(std::mem::size_of_val(v))?;
    buf.upload(v)?;
    Ok(buf)
}

/// A declared weight load: views carved from one arena, their file bytes registered with the pipelined loader
/// (`gb_cuda::loader`: span reads over a few threads, `O_DIRECT` on a cold page cache, the next read overlapping the previous
/// copy) and copied by [`Load::run`] in one pass. Small tensors the load computes on the host (the stacked message queries, the
/// drafter's fuse rows) are still copied at once with [`carve`].
struct Load {
    arena: std::sync::Arc<Arena>,
    loader: std::cell::RefCell<Loader<'static>>,
}

impl Load {
    fn new(arena: std::sync::Arc<Arena>) -> Self {
        Self { arena, loader: std::cell::RefCell::new(Loader::new()) }
    }

    /// A view of `len` bytes for `loc`'s payload, its copy registered.
    fn file_view(&self, loc: &Loc<'_>, len: usize) -> Result<DevBuf, String> {
        let buf = self.arena.alloc(len).map_err(|e| format!("{}: arena: {e}", loc.name()))?;
        if len > 0 {
            let mut ld = self.loader.borrow_mut();
            let f = ld.file(loc.path);
            ld.copy_file(&buf, f, loc.data_start + loc.row.begin, len, Xform::None)
                .map_err(|e| format!("{}: {e}", loc.name()))?;
        }
        Ok(buf)
    }

    /// Require `want` at `loc`'s payload, checked inside the loader's reads (`Loader::check_file`).
    fn check(&self, loc: &Loc<'_>, want: &[u8]) -> Result<(), String> {
        let mut ld = self.loader.borrow_mut();
        let f = ld.file(loc.path);
        ld.check_file(f, loc.data_start + loc.row.begin, want, loc.name().to_string()).map_err(|e| format!("{}: {e}", loc.name()))
    }

    /// Run every registered copy (and check); on return the weights are on the device.
    fn run(self) -> Result<LoadReport, String> {
        self.loader.into_inner().run(&LoadOptions::from_env()).map_err(|e| format!("weight load: {e}"))
    }
}

/// A GPU view for a tensor's raw bytes from its shard, carved from the load's arena (copied when the load runs).
fn upload_loc(arena: &Load, loc: Loc<'_>) -> Result<(DevBuf, u64), String> {
    let len = loc.row.bytes() as usize;
    let buf = arena.file_view(&loc, len)?;
    Ok((buf, len as u64))
}

/// The checkpoint record an assembled EXL3 layer is checked against (`Exl3Weights::from_parts`): scales `suh`/`svh`,
/// mul1 codebook.
fn exl3_meta(prefix: &str, k: usize, n: usize, bits: Bits, bytes: u64) -> checkpoint::Group {
    checkpoint::Group {
        prefix: prefix.into(),
        k,
        n,
        bits,
        codebook: Codebook::Mul1,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes,
    }
}

/// Carve the trellis, `suh` and `svh` of an EXL3 layer out of `arena` and assemble the layer. `names` labels each part in errors.
fn exl3_carved(arena: &Arena, meta: &checkpoint::Group, names: [&str; 3], parts: [&[u8]; 3]) -> Result<Exl3Weights, String> {
    let [tn, sn, vn] = names;
    let [tp, sp, vp] = parts;
    let trellis = carve(arena, tp).map_err(|e| format!("{tn}: {e}"))?;
    let suh = carve(arena, sp).map_err(|e| format!("{sn}: {e}"))?;
    let svh = carve(arena, vp).map_err(|e| format!("{vn}: {e}"))?;
    Exl3Weights::from_parts(meta, trellis, suh, svh, None).map_err(|e| format!("{}: {e}", meta.prefix))
}

/// Build an `Exl3Weights` from a validated `Group`: its trellis, `suh` and `svh` views registered with the load (raw bytes, as
/// the serial upload copied them), and `.mul1 == 0x83DCD12D` checked inside the load's reads.
fn upload_group(arena: &Load, g: Group<'_>) -> Result<(Exl3Weights, u64), String> {
    if g.mul1.row.bytes() != 4 {
        return Err(format!("{}: .mul1 holds {} bytes, a scalar I32 holds 4", g.mul1.name(), g.mul1.row.bytes()));
    }
    arena.check(&g.mul1, &MUL1_MARKER.to_le_bytes())?;
    let bits = Bits::from_twice(g.twice).ok_or_else(|| format!("{}: unsupported width twice={}", g.trellis.name(), g.twice))?;
    let (tl, sl, vl) = (g.trellis.row.bytes() as usize, g.suh.row.bytes() as usize, g.svh.row.bytes() as usize);
    let total = (tl + sl + vl) as u64;
    let meta = exl3_meta(g.trellis.name(), g.k, g.n, bits, total);
    let trellis = arena.file_view(&g.trellis, tl)?;
    let suh = arena.file_view(&g.suh, sl)?;
    let svh = arena.file_view(&g.svh, vl)?;
    let w = Exl3Weights::from_parts(&meta, trellis, suh, svh, None).map_err(|e| format!("{}: {e}", meta.prefix))?;
    Ok((w, total))
}

fn upload_linear(arena: &Load, lin: Linear<'_>) -> Result<(DeviceLinear, u64), String> {
    match lin {
        Linear::Exl3(g) => {
            let (w, b) = upload_group(arena, g)?;
            Ok((DeviceLinear::Exl3(w), b))
        }
        Linear::Bf16(loc) => {
            if loc.row.shape.len() != 2 {
                return Err(format!("{}: expected 2D weight, got {:?}", loc.name(), loc.row.shape));
            }
            let (n, k) = (loc.row.shape[0], loc.row.shape[1]);
            let (weight, b) = upload_loc(arena, loc)?;
            Ok((DeviceLinear::Bf16 { weight, k, n }, b))
        }
    }
}

/// Stack `[queries[2j], kv[2j], kv[2j+1], queries[2j+1]]` per core layer `j in 0..12` (exact `sglang_inkling2_loop.py:39-41` order).
pub fn stack_core_message_queries(queries_f32: &[f32], kv_queries_f32: &[f32], hidden: usize) -> Result<Vec<Vec<f32>>, String> {
    if queries_f32.len() != 24 * hidden || kv_queries_f32.len() != 24 * hidden {
        return Err(format!(
            "middle_cycle_cross_pass queries length mismatch: got ({}, {}), expected {}",
            queries_f32.len(),
            kv_queries_f32.len(),
            24 * hidden
        ));
    }
    let mut out = Vec::with_capacity(12);
    for j in 0..12 {
        let mut row = Vec::with_capacity(4 * hidden);
        row.extend_from_slice(&queries_f32[(2 * j) * hidden..(2 * j + 1) * hidden]);
        row.extend_from_slice(&kv_queries_f32[(2 * j) * hidden..(2 * j + 1) * hidden]);
        row.extend_from_slice(&kv_queries_f32[(2 * j + 1) * hidden..(2 * j + 2) * hidden]);
        row.extend_from_slice(&queries_f32[(2 * j + 1) * hidden..(2 * j + 2) * hidden]);
        out.push(row);
    }
    Ok(out)
}

/// Compute `softmax(fuse_weight[row, :])` in F32 and round to BF16 (`u16`) as `_mix_rmsnorm` expects.
pub fn compute_fuse_alpha_rows(fuse_weight_bf16_bytes: &[u8]) -> Result<Vec<Vec<u16>>, String> {
    if fuse_weight_bf16_bytes.len() != 4 * 4 * 2 {
        return Err(format!("fuse_weight expected 32 bytes ([4,4] BF16), got {}", fuse_weight_bf16_bytes.len()));
    }
    let mut rows = Vec::with_capacity(4);
    for r in 0..4 {
        let mut vals = [0f32; 4];
        let mut mx = f32::NEG_INFINITY;
        for c in 0..4 {
            let off = (r * 4 + c) * 2;
            let bits = u16::from_le_bytes([fuse_weight_bf16_bytes[off], fuse_weight_bf16_bytes[off + 1]]);
            let v = inkling2_loop::bf16_to_f32(bits);
            vals[c] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0f32;
        for v in &mut vals {
            *v = (*v - mx).exp();
            sum += *v;
        }
        let bf: Vec<u16> = vals.iter().map(|&v| inkling2_loop::f32_to_bf16(v / sum)).collect();
        rows.push(bf);
    }
    Ok(rows)
}

fn bytes_to_f32(bytes: &[u8], name: &str) -> Result<Vec<f32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("{name}: byte length {} not divisible by 4", bytes.len()));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Evict safetensors shard pages from the Linux OS page cache after upload (no-op on macOS / non-Linux).
pub fn evict_page_cache(dir: &Path, files: &[&str]) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        for f in files {
            if let Ok(file) = std::fs::File::open(dir.join(f)) {
                unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (dir, files);
    }
}

impl DeviceWeights {
    /// Load every validated weight tensor of `weights` onto the active CUDA device.
    pub fn load(dir: &Path, weights: &Inkling2Weights, load_dspark: bool, load_vision: bool) -> Result<Self, String> {
        let cfg: &Inkling2Config = weights.config();
        let arena = Load::new(Arena::new(WEIGHT_BLOCK_BYTES));
        let mut total_bytes = 0u64;

        let (embed, b) = upload_loc(&arena, weights.embed()?)?;
        total_bytes += b;
        let (embed_norm, b) = upload_loc(&arena, weights.trunk("embed_norm.weight")?)?;
        total_bytes += b;
        let (norm, b) = upload_loc(&arena, weights.trunk("norm.weight")?)?;
        total_bytes += b;
        let (unembed, b) = upload_group(&arena, weights.unembed()?)?;
        total_bytes += b;

        let mut attn_queries = Vec::with_capacity(cfg.layers);
        attn_queries.push(None);
        for l in 1..cfg.layers {
            let (q, b) = upload_loc(&arena, weights.attn_res_attn_query(l)?)?;
            total_bytes += b;
            attn_queries.push(Some(q));
        }
        let mut mlp_queries = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let (q, b) = upload_loc(&arena, weights.attn_res_mlp_query(l)?)?;
            total_bytes += b;
            mlp_queries.push(q);
        }
        let (output_query, b) = upload_loc(&arena, weights.attn_res_output_query()?)?;
        total_bytes += b;

        let q_raw = bytes_to_f32(&weights.middle_cycle_cross_pass_queries()?.read()?, "middle_cycle_cross_pass_queries")?;
        let kv_raw = bytes_to_f32(&weights.middle_cycle_cross_pass_kv_queries()?.read()?, "middle_cycle_cross_pass_kv_queries")?;
        let stacked = stack_core_message_queries(&q_raw, &kv_raw, cfg.hidden)?;
        let mut core_message_queries = Vec::with_capacity(12);
        for (j, row) in stacked.iter().enumerate() {
            let buf = carve(&arena.arena, row).map_err(|e| format!("core_message_queries[{j}]: {e}"))?;
            total_bytes += buf.bytes() as u64;
            core_message_queries.push(buf);
        }
        let attn_res = AttnResDeviceWeights { attn_queries, mlp_queries, output_query, core_message_queries };

        let full_set = cfg.full_attention_layers();
        let lc = &cfg.loop_config;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let is_full = full_set.contains(&l);
            let attn_norm = if is_full {
                let (q_norm, b1) = upload_loc(&arena, weights.input_norm(l, "q")?)?;
                let (k_norm, b2) = upload_loc(&arena, weights.input_norm(l, "k")?)?;
                let (v_norm, b3) = upload_loc(&arena, weights.input_norm(l, "v")?)?;
                total_bytes += b1 + b2 + b3;
                AttnNormWeights::Full { q_norm, k_norm, v_norm }
            } else {
                let (attn_norm, b1) = upload_loc(&arena, weights.attn_norm(l)?)?;
                total_bytes += b1;
                AttnNormWeights::Sliding { attn_norm }
            };
            let (mlp_norm, b) = upload_loc(&arena, weights.mlp_norm(l)?)?;
            total_bytes += b;
            let (attn_sconv, b) = upload_loc(&arena, weights.attn_sconv(l)?)?;
            total_bytes += b;
            let (mlp_sconv, b) = upload_loc(&arena, weights.mlp_sconv(l)?)?;
            total_bytes += b;

            let k_locs = weights.kv_sconv(l, "k")?;
            let k_sconv = if is_full {
                let (static_w, b1) = upload_loc(&arena, k_locs[0])?;
                let (weight_proj, b2) = upload_loc(&arena, k_locs[1])?;
                total_bytes += b1 + b2;
                KvSconvWeights::Dynamic { static_w, weight_proj }
            } else {
                let (weight, b1) = upload_loc(&arena, k_locs[0])?;
                total_bytes += b1;
                KvSconvWeights::Static { weight }
            };
            let v_locs = weights.kv_sconv(l, "v")?;
            let v_sconv = if is_full {
                let (static_w, b1) = upload_loc(&arena, v_locs[0])?;
                let (weight_proj, b2) = upload_loc(&arena, v_locs[1])?;
                total_bytes += b1 + b2;
                KvSconvWeights::Dynamic { static_w, weight_proj }
            } else {
                let (weight, b1) = upload_loc(&arena, v_locs[0])?;
                total_bytes += b1;
                KvSconvWeights::Static { weight }
            };

            let (wq_du, b) = upload_group(&arena, weights.attn_group(l, "wq_du")?)?;
            total_bytes += b;
            let (wk_dv, b) = upload_group(&arena, weights.attn_group(l, "wk_dv")?)?;
            total_bytes += b;
            let (wv_dv, b) = upload_group(&arena, weights.attn_group(l, "wv_dv")?)?;
            total_bytes += b;
            let (wo_ud, b) = upload_group(&arena, weights.attn_group(l, "wo_ud")?)?;
            total_bytes += b;
            let (gate_attn, b) = upload_group(&arena, weights.attn_group(l, "gate_attn")?)?;
            total_bytes += b;
            let (wr_du, b) = upload_group(&arena, weights.attn_group(l, "wr_du")?)?;
            total_bytes += b;

            let (q_l2_clip, b) = upload_loc(&arena, weights.q_l2_clip(l)?)?;
            total_bytes += b;
            let (rel_l2_clip, b) = upload_loc(&arena, weights.rel_l2_clip(l)?)?;
            total_bytes += b;
            let (attn_sink_proj, b) = upload_loc(&arena, weights.attn_sink_proj(l)?)?;
            total_bytes += b;
            let (rel_logits_proj, b) = upload_loc(&arena, weights.rel_logits_proj(l)?)?;
            total_bytes += b;

            let (rw_loc, rb_loc) = weights.router(l)?;
            let (router_weight, b1) = upload_loc(&arena, rw_loc)?;
            let (router_bias, b2) = upload_loc(&arena, rb_loc)?;
            total_bytes += b1 + b2;

            let mut experts_gate = Vec::with_capacity(cfg.experts);
            let mut experts_up = Vec::with_capacity(cfg.experts);
            let mut experts_down = Vec::with_capacity(cfg.experts);
            for e in 0..cfg.experts {
                let (eg, b1) = upload_group(&arena, weights.expert_projection(l, e, "gate_proj")?)?;
                let (eu, b2) = upload_group(&arena, weights.expert_projection(l, e, "up_proj")?)?;
                let (ed, b3) = upload_group(&arena, weights.expert_projection(l, e, "down_proj")?)?;
                total_bytes += b1 + b2 + b3;
                experts_gate.push(eg);
                experts_up.push(eu);
                experts_down.push(ed);
            }

            let controllers = if l >= lc.core_start && l < lc.core_end {
                let mut load_ctrl = |which: &str| -> Result<ControllerWeights, String> {
                    let (down, b1) = upload_loc(&arena, weights.controller(l, which, "down")?)?;
                    let (forget, b2) = upload_loc(&arena, weights.controller(l, which, "forget")?)?;
                    let (gain, b3) = upload_loc(&arena, weights.controller(l, which, "gain")?)?;
                    total_bytes += b1 + b2 + b3;
                    Ok(ControllerWeights { down, forget, gain })
                };
                Some(LoopControllers { attn: load_ctrl("attn")?, k: load_ctrl("k")?, v: load_ctrl("v")?, mlp: load_ctrl("mlp")? })
            } else {
                None
            };

            let mut lw = LayerDeviceWeights {
                is_full,
                attn_norm,
                mlp_norm,
                attn_sconv,
                mlp_sconv,
                k_sconv,
                v_sconv,
                wq_du,
                wk_dv,
                wv_dv,
                wo_ud,
                gate_attn,
                wr_du,
                q_l2_clip,
                rel_l2_clip,
                attn_sink_proj,
                rel_logits_proj,
                router_weight,
                router_bias,
                experts_gate,
                experts_up,
                experts_down,
                fast_moe: None,
                controllers,
            };
            lw.fast_moe = match super::moe_fast::build_tables(&lw) {
                Ok(t) => Some(t),
                Err(e) => {
                    eprintln!("inkling2 layer {}: zero-sync MoE tables unavailable ({e}); grouped MoE path only", layers.len());
                    None
                }
            };
            layers.push(lw);
        }

        let dspark = if load_dspark {
            if let Some(mode) = weights.sidecar_mode() {
                let (ds, b) = load_dspark_weights(&arena, weights, mode)?;
                total_bytes += b;
                Some(ds)
            } else {
                None
            }
        } else {
            None
        };

        let vision = if load_vision {
            let (vs, b) = load_vision_weights(&arena, weights)?;
            total_bytes += b;
            Some(vs)
        } else {
            None
        };

        let mut files = weights.main_files();
        if load_dspark && weights.sidecar_mode().is_some() {
            files.push(super::SIDECAR);
        }
        // every registered copy (and the .mul1 checks) runs here, in one pipelined pass over the shards
        let report = arena.run()?;
        eprintln!(
            "rexl3 event=weights_loaded family=inkling2_loop bytes={} seconds={:.3} gbps={:.2} spans={} direct_spans={} workers={}",
            report.bytes,
            report.seconds,
            report.bytes as f64 / report.seconds.max(1e-9) / 1e9,
            report.spans,
            report.direct_spans,
            report.workers
        );
        evict_page_cache(dir, &files);

        Ok(Self { embed, embed_norm, norm, unembed, attn_res, layers, dspark, vision, total_bytes })
    }
}

fn load_dspark_weights(arena: &Load, weights: &Inkling2Weights, mode: SidecarMode) -> Result<(DsparkDeviceWeights, u64), String> {
    let m = &weights.config().mtp;
    let mut total = 0u64;
    let mut layers = Vec::with_capacity(m.layers);
    for l in 0..m.layers {
        let p = format!("layers.{l}");
        let (dflare_norm, b) = upload_loc(arena, weights.sidecar_tensor(&format!("{p}.dflare_norm.weight"))?)?;
        total += b;
        let (input_layernorm, b) = upload_loc(arena, weights.sidecar_tensor(&format!("{p}.input_layernorm.weight"))?)?;
        total += b;
        let (post_attention_layernorm, b) =
            upload_loc(arena, weights.sidecar_tensor(&format!("{p}.post_attention_layernorm.weight"))?)?;
        total += b;
        let (q_norm, b) = upload_loc(arena, weights.sidecar_tensor(&format!("{p}.self_attn.q_norm.weight"))?)?;
        total += b;
        let (k_norm, b) = upload_loc(arena, weights.sidecar_tensor(&format!("{p}.self_attn.k_norm.weight"))?)?;
        total += b;
        let (k_norm_ctx, b) = upload_loc(arena, weights.sidecar_tensor(&format!("{p}.self_attn.k_norm_ctx.weight"))?)?;
        total += b;
        let (q_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.q_proj"))?)?;
        total += b;
        let (k_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.k_proj"))?)?;
        total += b;
        let (v_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.v_proj"))?)?;
        total += b;
        let (o_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.o_proj"))?)?;
        total += b;
        let (k_proj_ctx, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.k_proj_ctx"))?)?;
        total += b;
        let (v_proj_ctx, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.self_attn.v_proj_ctx"))?)?;
        total += b;
        let (gate_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.mlp.gate_proj"))?)?;
        total += b;
        let (up_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.mlp.up_proj"))?)?;
        total += b;
        let (down_proj, b) = upload_linear(arena, weights.sidecar_linear(&format!("{p}.mlp.down_proj"))?)?;
        total += b;
        layers.push(DsparkLayerWeights {
            dflare_norm,
            input_layernorm,
            post_attention_layernorm,
            q_norm,
            k_norm,
            k_norm_ctx,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            k_proj_ctx,
            v_proj_ctx,
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    let fuse_bytes = weights.sidecar_tensor("fuse_weight")?.read()?;
    let alpha_rows_host = compute_fuse_alpha_rows(&fuse_bytes)?;
    let mut fuse_alpha_rows = Vec::with_capacity(4);
    for (r, row) in alpha_rows_host.iter().enumerate() {
        let buf = carve(&arena.arena, row).map_err(|e| format!("fuse_alpha_rows[{r}]: {e}"))?;
        total += buf.bytes() as u64;
        fuse_alpha_rows.push(buf);
    }
    let (mask_embed, b) = upload_loc(arena, weights.sidecar_tensor("mask_embed")?)?;
    total += b;
    let (norm, b) = upload_loc(arena, weights.sidecar_tensor("norm.weight")?)?;
    total += b;
    let (markov_dflare_norm, b) = upload_loc(arena, weights.sidecar_tensor("markov_head.dflare_norm.weight")?)?;
    total += b;
    let (markov_w1, b) = upload_loc(arena, weights.sidecar_tensor("markov_head.markov_w1.weight")?)?;
    total += b;
    let (rnn_proj, b) = upload_linear(arena, weights.sidecar_linear("markov_head.rnn_proj")?)?;
    total += b;
    let (rnn_proj_bias, b) = upload_loc(arena, weights.sidecar_tensor("markov_head.rnn_proj.bias")?)?;
    total += b;
    let (hidden_out, b) = upload_linear(arena, weights.sidecar_linear("markov_head.hidden_out")?)?;
    total += b;
    let (hidden_out_bias, b) = upload_loc(arena, weights.sidecar_tensor("markov_head.hidden_out.bias")?)?;
    total += b;

    Ok((
        DsparkDeviceWeights {
            mode,
            layers,
            fuse_alpha_rows,
            mask_embed,
            norm,
            markov_dflare_norm,
            markov_w1,
            rnn_proj,
            rnn_proj_bias,
            hidden_out,
            hidden_out_bias,
        },
        total,
    ))
}

fn load_vision_weights(arena: &Load, weights: &Inkling2Weights) -> Result<(VisionDeviceWeights, u64), String> {
    let vc = &weights.config().vision;
    let mut total = 0u64;
    let (class_embedding, b) = upload_loc(arena, weights.vision("backbone.embeddings.class_embedding")?)?;
    total += b;
    let (cls_position_embedding, b) = upload_loc(arena, weights.vision("backbone.embeddings.cls_position_embedding")?)?;
    total += b;
    let (patch_embedding_w, b) = upload_loc(arena, weights.vision("backbone.embeddings.patch_embedding.weight")?)?;
    total += b;
    let (position_embedding, b) = upload_loc(arena, weights.vision("backbone.embeddings.position_embedding")?)?;
    total += b;
    let (ln_pre_w, b) = upload_loc(arena, weights.vision("backbone.ln_pre.weight")?)?;
    total += b;
    let (ln_pre_b, b) = upload_loc(arena, weights.vision("backbone.ln_pre.bias")?)?;
    total += b;

    let mut blocks = Vec::with_capacity(vc.layers);
    for l in 0..vc.layers {
        let p = format!("backbone.layers.{l}");
        let (ln_1_w, b) = upload_loc(arena, weights.vision(&format!("{p}.ln_1.weight"))?)?;
        total += b;
        let (ln_1_b, b) = upload_loc(arena, weights.vision(&format!("{p}.ln_1.bias"))?)?;
        total += b;
        let (ln_2_w, b) = upload_loc(arena, weights.vision(&format!("{p}.ln_2.weight"))?)?;
        total += b;
        let (ln_2_b, b) = upload_loc(arena, weights.vision(&format!("{p}.ln_2.bias"))?)?;
        total += b;
        let (ls_1_gamma, b) = upload_loc(arena, weights.vision(&format!("{p}.ls_1.gamma"))?)?;
        total += b;
        let (ls_2_gamma, b) = upload_loc(arena, weights.vision(&format!("{p}.ls_2.gamma"))?)?;
        total += b;
        let (q_proj, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.self_attn.q_proj"))?)?;
        total += b;
        let (q_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.self_attn.q_proj.bias"))?)?;
        total += b;
        let (k_proj, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.self_attn.k_proj"))?)?;
        total += b;
        let (k_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.self_attn.k_proj.bias"))?)?;
        total += b;
        let (v_proj, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.self_attn.v_proj"))?)?;
        total += b;
        let (v_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.self_attn.v_proj.bias"))?)?;
        total += b;
        let (out_proj, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.self_attn.out_proj"))?)?;
        total += b;
        let (out_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.self_attn.out_proj.bias"))?)?;
        total += b;
        let (c_fc, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.mlp.c_fc"))?)?;
        total += b;
        let (c_fc_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.mlp.c_fc.bias"))?)?;
        total += b;
        let (c_proj, b) = upload_linear(arena, weights.vision_linear(&format!("{p}.mlp.c_proj"))?)?;
        total += b;
        let (c_proj_bias, b) = upload_loc(arena, weights.vision(&format!("{p}.mlp.c_proj.bias"))?)?;
        total += b;
        blocks.push(VisionBlockWeights {
            ln_1_w,
            ln_1_b,
            ln_2_w,
            ln_2_b,
            ls_1_gamma,
            ls_2_gamma,
            q_proj,
            q_bias,
            k_proj,
            k_bias,
            v_proj,
            v_bias,
            out_proj,
            out_bias,
            c_fc,
            c_fc_bias,
            c_proj,
            c_proj_bias,
        });
    }
    let (proj_in, b) = upload_linear(arena, weights.vision_linear("proj_in")?)?;
    total += b;
    let (proj_out, b) = upload_linear(arena, weights.vision_linear("proj_out")?)?;
    total += b;

    Ok((
        VisionDeviceWeights {
            class_embedding,
            cls_position_embedding,
            patch_embedding_w,
            position_embedding,
            ln_pre_w,
            ln_pre_b,
            blocks,
            proj_in,
            proj_out,
        },
        total,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_message_queries_stack_in_q_k_v_mlp_order() {
        let h = 4;
        let queries: Vec<f32> = (0..24 * h).map(|i| i as f32).collect();
        let kv: Vec<f32> = (0..24 * h).map(|i| 1000.0 + i as f32).collect();
        let stacked = stack_core_message_queries(&queries, &kv, h).unwrap();
        assert_eq!(stacked.len(), 12);
        // Core layer j=0: [queries[0], kv[0], kv[1], queries[1]]
        assert_eq!(&stacked[0][0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&stacked[0][4..8], &[1000.0, 1001.0, 1002.0, 1003.0]);
        assert_eq!(&stacked[0][8..12], &[1004.0, 1005.0, 1006.0, 1007.0]);
        assert_eq!(&stacked[0][12..16], &[4.0, 5.0, 6.0, 7.0]);
    }

    /// Weight buffers carved from an arena are 256-byte aligned, disjoint, hold exactly their bytes, and share blocks. A
    /// host-backed arena (pageable blocks, no CUDA) gives the same views, so this runs in stub builds too.
    #[test]
    fn carved_weights_are_aligned_disjoint_round_trip_and_share_blocks() {
        use gb_cuda::arena::{BlockKind, ALIGN};
        let arena = Arena::with_kind(1 << 20, BlockKind::PageableHost);
        // (address, bytes, the bytes it must hold) for every buffer; the owners stay alive until the end
        let mut seen: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut owners: Vec<Exl3Weights> = Vec::new();
        let (k, n) = (256usize, 128usize);
        // one EXL3 layer per width: 1.5, 2.5 and 3.5 bits (odd k2) and 8 bits
        for (i, twice) in [3u8, 5, 7, 16].into_iter().enumerate() {
            let bits = Bits::from_twice(twice).unwrap();
            let k2 = twice as usize;
            let trellis: Vec<u8> = (0..(k / 16) * (n / 16) * 16 * k2).map(|b| (b * 7 + i) as u8).collect();
            let suh: Vec<u8> = (0..k * 2).map(|b| (b * 3 + i) as u8).collect();
            let svh: Vec<u8> = (0..n * 2).map(|b| (b * 5 + i) as u8).collect();
            let total = (trellis.len() + suh.len() + svh.len()) as u64;
            let meta = exl3_meta(&format!("test.{i}"), k, n, bits, total);
            let w = exl3_carved(&arena, &meta, ["t", "s", "v"], [&trellis[..], &suh[..], &svh[..]]).unwrap();
            for ((_, b), src) in w.buffers().into_iter().zip([trellis, suh, svh]) {
                seen.push((b.ptr() as usize, src));
            }
            owners.push(w);
        }
        // a plain BF16 norm (odd element count) and an empty tensor
        let norm: Vec<u8> = (0..2 * 4609).map(|b| (b % 251) as u8).collect();
        let plain = carve(&arena, &norm[..]).unwrap();
        seen.push((plain.ptr() as usize, norm));
        let empty = carve(&arena, &[] as &[u8]).unwrap();
        seen.push((empty.ptr() as usize, Vec::new()));

        let mut spans: Vec<(usize, usize)> = Vec::new();
        for &(lo, ref src) in &seen {
            assert_eq!(lo % ALIGN, 0, "a {}-byte weight buffer is not {ALIGN}-aligned", src.len());
            if !src.is_empty() {
                let hi = lo + src.len();
                assert!(spans.iter().all(|&(l, h)| hi <= l || h <= lo), "weight buffers overlap");
                spans.push((lo, hi));
            }
            let got = unsafe { std::slice::from_raw_parts(lo as *const u8, src.len()) };
            assert_eq!(got, &src[..], "a weight buffer does not hold its bytes");
        }
        let bytes: usize = seen.iter().map(|(_, s)| s.len()).sum();
        assert_eq!(arena.block_count(), 1, "the weights of this test fit one block");
        let padding = arena.used_bytes() - bytes;
        assert!(padding < ALIGN * seen.len(), "carving padded {padding} bytes for {} buffers", seen.len());
        drop((owners, plain, empty));
    }

    #[test]
    fn fuse_alpha_rows_are_softmax_normalized_bf16() {
        let zeros = vec![0u8; 32];
        let rows = compute_fuse_alpha_rows(&zeros).unwrap();
        assert_eq!(rows.len(), 4);
        for row in rows {
            let s: f32 = row.iter().map(|&b| inkling2_loop::bf16_to_f32(b)).sum();
            assert!((s - 1.0).abs() < 1e-3, "uniform softmax sum={s}");
        }
    }
}
