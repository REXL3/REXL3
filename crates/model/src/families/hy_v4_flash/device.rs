//! CUDA device weights, state, and scratch for HY4-Flash.

/// Split `[heads, 192 + 256, 512]` KV-B rows into absorbed UK and transposed UV.
pub fn pack_kv_b(rows: &[u16], heads: usize) -> (Vec<u16>, Vec<u16>) {
    assert_eq!(rows.len(), heads * 448 * 512);
    let mut uk = vec![0u16; heads * 192 * 512];
    let mut uvt = vec![0u16; heads * 512 * 256];
    for h in 0..heads {
        for d in 0..192 {
            let src = &rows[(h * 448 + d) * 512..][..512];
            uk[(h * 192 + d) * 512..(h * 192 + d + 1) * 512].copy_from_slice(src);
        }
        for n in 0..256 {
            for c in 0..512 {
                uvt[(h * 512 + c) * 256 + n] = rows[(h * 448 + 192 + n) * 512 + c];
            }
        }
    }
    (uk, uvt)
}

use super::config::HyV4FlashConfig;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::moe::{MoeDims, MoeExperts, MoeRouter};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_exl3::checkpoint::{Checkpoint, Entry};
use std::sync::atomic::{AtomicBool, Ordering};

/// Rows at which a dense EXL3 linear takes the pinned tensor-core prefill GEMM instead of the chunked decode GEMV (G4.1).
const PINNED_PREFILL_MIN_ROWS: usize = 128;
static PINNED_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);
static GLM_P2_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// Whether a prefill chunk of a dense EXL3 linear runs the fused `glm_p2` tensor-core GEMM: the chunk has at least
/// `PINNED_PREFILL_MIN_ROWS` rows, the layer is a shape/format `glm_p2::supported` takes, and the scratch holds the
/// rotated input (`workspace_bytes(rows, k)`). Otherwise the pinned/chunked path runs, so the scratch never overflows.
fn glm_p2_route(rows: usize, supported: bool, have: usize, need: usize) -> bool {
    rows >= PINNED_PREFILL_MIN_ROWS && supported && have >= need
}

fn warn_glm_p2_fallback(e: &CudaError) {
    if !GLM_P2_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("hy4: fused glm_p2 EXL3 prefill failed ({e}); that chunk runs the pinned prefill path instead");
    }
}

/// Whether a chunk of a dense EXL3 linear runs the pinned prefill GEMM: the gate is on, the chunk has at least
/// `PINNED_PREFILL_MIN_ROWS` rows, and the scratch holds the pinned layout (`have` >= `need`, with `need` =
/// `Exl3Weights::prefill_scratch_bytes(rows)`). Otherwise the chunked path runs, so the scratch never overflows.
fn pinned_prefill_route(rows: usize, enabled: bool, have: usize, need: usize) -> bool {
    enabled && rows >= PINNED_PREFILL_MIN_ROWS && have >= need
}

fn warn_pinned_fallback(e: &CudaError) {
    if !PINNED_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        eprintln!("hy4: pinned EXL3 prefill failed ({e}); that chunk runs the chunked decode GEMV instead");
    }
}

fn cuda(e: CudaError) -> String {
    e.to_string()
}
fn entry<'a>(ck: &'a Checkpoint, name: &str) -> Result<&'a Entry, String> {
    ck.plain.get(name).ok_or_else(|| format!("{name} is not in the pack"))
}
fn bytes(ck: &Checkpoint, name: &str) -> Result<Vec<u8>, String> {
    let e = entry(ck, name)?;
    ck.read_tensor(e).map_err(|e| format!("{name}: {e}"))
}
fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}
fn as_f32(ck: &Checkpoint, name: &str) -> Result<Vec<f32>, String> {
    let e = entry(ck, name)?;
    let b = ck.read_tensor(e).map_err(|e| e.to_string())?;
    Ok(match e.dtype.as_str() {
        "F32" => f32s(&b),
        "BF16" => u16s(&b).into_iter().map(super::engram::bf16_to_f32).collect(),
        "F16" => u16s(&b).into_iter().map(|v| gb_exl3::f16::f16_to_f64(v) as f32).collect(),
        d => return Err(format!("{name}: cannot widen {d} to F32")),
    })
}
fn as_f16(ck: &Checkpoint, name: &str) -> Result<Vec<u16>, String> {
    let e = entry(ck, name)?;
    let b = ck.read_tensor(e).map_err(|e| e.to_string())?;
    Ok(match e.dtype.as_str() {
        "F16" | "BF16" if e.dtype == "F16" => u16s(&b),
        "BF16" => u16s(&b).into_iter().map(|v| gb_exl3::f16::f64_to_f16(super::engram::bf16_to_f32(v) as f64)).collect(),
        d => return Err(format!("{name}: cannot convert {d} to F16")),
    })
}
fn dev_f32(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = as_f32(ck, name)?;
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 4).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}
fn dev_bf16(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = u16s(&bytes(ck, name)?);
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 2).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}
fn dev_f16(ck: &Checkpoint, name: &str) -> Result<DevBuf, String> {
    let v = as_f16(ck, name)?;
    if let Some(arena) = gb_cuda::arena::current() {
        let mut b = arena.alloc(v.len() * 2).map_err(cuda)?;
        b.upload(&v).map_err(cuda)?;
        Ok(b)
    } else {
        DevBuf::from_slice(&v).map_err(cuda)
    }
}

#[derive(Debug)]
pub enum Linear {
    Exl3(Exl3Weights),
    Bf16(DevBuf),
}
impl Linear {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        if ck.groups.contains_key(prefix) {
            let loaded = ck.load_group(prefix).map_err(|e| format!("{prefix}: {e}"))?;
            Exl3Weights::from_loaded(&loaded).map(Self::Exl3).map_err(cuda)
        } else {
            dev_bf16(ck, &format!("{prefix}.weight")).map(Self::Bf16)
        }
    }
    pub fn k(&self) -> usize {
        match self {
            Self::Exl3(w) => w.k,
            Self::Bf16(_) => 0,
        }
    }
    pub fn n(&self) -> usize {
        match self {
            Self::Exl3(w) => w.n,
            Self::Bf16(_) => 0,
        }
    }
    pub fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        k: usize,
        n: usize,
        f32_out: bool,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), String> {
        match self {
            Self::Exl3(w) => {
                if (w.k, w.n) != (k, n) {
                    return Err(format!("EXL3 shape {}x{} != {k}x{n}", w.k, w.n));
                }
                // Fused dense EXL3 prefill: one input-rotation kernel plus one tensor-core GEMM that decodes the trellis
                // straight into the MMA's B fragments, in the single-chain K order (`Variant::Chain`, bit-exact with the pinned
                // path). Shapes/formats outside `glm_p2` (e.g. `kv_a` N=576 or half-bit tensors) and chunks whose scratch
                // is too small fall through to the pinned/chunked path. The GEMM's epilogue stores F16, BF16 or F32, so an
                // f32 output takes the same path with `Dtype::F32` (bit-exact with the chunked path's f32 write-back).
                if glm_p2_route(rows, gb_cuda::glm_p2::supported(w), ws.bytes(), gb_cuda::glm_p2::workspace_bytes(rows, w.k)) {
                    let out_dtype = if f32_out { Dtype::F32 } else { Dtype::F16 };
                    match gb_cuda::glm_p2::linear_variant(
                        w,
                        x,
                        y,
                        rows,
                        Dtype::F16,
                        out_dtype,
                        ws,
                        gb_cuda::glm_p2::Variant::Chain,
                        0,
                        st,
                    ) {
                        Ok(()) => return Ok(()),
                        Err(e) => warn_glm_p2_fallback(&e),
                    }
                }
                // G4.1: a prefill chunk runs the pinned cuBLASLt GEMM when its scratch fits `ws`; f32 outputs keep the chunked
                // path because the pinned entry takes one activation dtype for x and y. An error falls through to the chunked path.
                if !f32_out && pinned_prefill_route(rows, true, ws.bytes(), w.prefill_scratch_bytes(rows)) {
                    match w.forward_prefill_pinned_any(x, y, rows, Dtype::F16, ws, st) {
                        Ok(()) => return Ok(()),
                        Err(e) => warn_pinned_fallback(&e),
                    }
                }
                let dt = if f32_out { Dtype::F32 } else { Dtype::F16 };
                w.forward_chunked(x, y, rows, Dtype::F16, dt, ws, st).map_err(cuda)
            }
            Self::Bf16(w) => gb_cuda::bf16_linear::forward_gemv(x, w, y, rows, k, n, f32_out, st).map_err(cuda),
        }
    }
}

#[derive(Debug)]
pub struct GatedMlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub intermediate: usize,
}
impl GatedMlp {
    fn load(ck: &Checkpoint, prefix: &str, intermediate: usize) -> Result<Self, String> {
        Ok(Self {
            gate: Linear::load(ck, &format!("{prefix}.gate_proj"))?,
            up: Linear::load(ck, &format!("{prefix}.up_proj"))?,
            down: Linear::load(ck, &format!("{prefix}.down_proj"))?,
            intermediate,
        })
    }
}

#[derive(Debug)]
pub struct HcWeights {
    pub fn_: DevBuf,
    pub base: DevBuf,
    pub scale: DevBuf,
    pub norm: DevBuf,
}
impl HcWeights {
    fn load(ck: &Checkpoint, prefix: &str, norm: &str) -> Result<Self, String> {
        Ok(Self {
            fn_: dev_f32(ck, &format!("{prefix}.hc_fn"))?,
            base: dev_f32(ck, &format!("{prefix}.hc_base"))?,
            scale: dev_f32(ck, &format!("{prefix}.hc_scale"))?,
            norm: dev_f32(ck, norm)?,
        })
    }
}

#[derive(Debug)]
pub struct IndexerWeights {
    pub query: DevBuf,
    pub token: DevBuf,
    pub token_norm: DevBuf,
    pub head: DevBuf,
    pub gate: DevBuf,
    pub value: DevBuf,
    pub key_norm: DevBuf,
    pub ape: DevBuf,
}
impl IndexerWeights {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            query: dev_f16(ck, &format!("{prefix}.query_projection.weight"))?,
            token: dev_f16(ck, &format!("{prefix}.token_key_projection.weight"))?,
            token_norm: dev_f16(ck, &format!("{prefix}.token_key_norm.weight"))?,
            head: dev_f16(ck, &format!("{prefix}.head_weight_projection.weight"))?,
            gate: dev_f32(ck, &format!("{prefix}.key_gate_projection.weight"))?,
            value: dev_f32(ck, &format!("{prefix}.key_value_projection.weight"))?,
            key_norm: dev_f32(ck, &format!("{prefix}.key_norm.weight"))?,
            ape: dev_f32(ck, &format!("{prefix}.intra_group_ape"))?,
        })
    }
}

#[derive(Debug)]
pub struct AttentionWeights {
    pub heads: usize,
    pub sparse: bool,
    pub q_a: Linear,
    pub q_a_norm: DevBuf,
    pub q_b: Linear,
    pub kv_a: Linear,
    pub kv_norm: DevBuf,
    pub uk: DevBuf,
    pub uvt: DevBuf,
    pub gate: Linear,
    pub o: Linear,
    pub sinks: DevBuf,
    pub post_norm: DevBuf,
    pub indexer: Option<IndexerWeights>,
}
impl AttentionWeights {
    fn load(ck: &Checkpoint, prefix: &str, heads: usize, sparse: bool) -> Result<Self, String> {
        let packed = u16s(&bytes(ck, &format!("{prefix}.kv_b_proj.weight"))?);
        let (uk, uvt) = pack_kv_b(&packed, heads);
        Ok(Self {
            heads,
            sparse,
            q_a: Linear::load(ck, &format!("{prefix}.q_a_proj"))?,
            q_a_norm: dev_f32(ck, &format!("{prefix}.q_a_layernorm.weight"))?,
            q_b: Linear::load(ck, &format!("{prefix}.q_b_proj"))?,
            kv_a: Linear::load(ck, &format!("{prefix}.kv_a_proj_with_mqa"))?,
            kv_norm: dev_f32(ck, &format!("{prefix}.kv_a_layernorm.weight"))?,
            uk: {
                if let Some(arena) = gb_cuda::arena::current() {
                    let mut b = arena.alloc(uk.len() * 2).map_err(cuda)?;
                    b.upload(&uk).map_err(cuda)?;
                    b
                } else {
                    DevBuf::from_slice(&uk).map_err(cuda)?
                }
            },
            uvt: {
                if let Some(arena) = gb_cuda::arena::current() {
                    let mut b = arena.alloc(uvt.len() * 2).map_err(cuda)?;
                    b.upload(&uvt).map_err(cuda)?;
                    b
                } else {
                    DevBuf::from_slice(&uvt).map_err(cuda)?
                }
            },
            gate: Linear::load(ck, &format!("{prefix}.linear_gate"))?,
            o: Linear::load(ck, &format!("{prefix}.o_proj"))?,
            sinks: dev_f32(ck, &format!("{prefix}.learnable_sink_param"))?,
            post_norm: dev_f32(ck, &format!("{prefix}.post_proj_norm.weight"))?,
            indexer: sparse.then(|| IndexerWeights::load(ck, &format!("{prefix}.compressed_indexer"))).transpose()?,
        })
    }
}

#[derive(Debug)]
pub struct EngramWeights {
    pub key: DevBuf,
    pub key_bias: DevBuf,
    pub value: DevBuf,
    pub value_bias: DevBuf,
    pub norm_key: DevBuf,
    pub norm_query: DevBuf,
    pub pre: DevBuf,
    pub per: DevBuf,
    pub lookup: Vec<i32>,
    pub lookup_norms: Box<[[f32; 96]; 16]>,
}
impl EngramWeights {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self, String> {
        let mut key = Vec::new();
        let mut key_bias = Vec::new();
        let mut nk = Vec::new();
        let mut nq = Vec::new();
        let mut per = Vec::new();
        for c in 0..4 {
            key.extend(bytes(ck, &format!("{prefix}.key_projs.{c}.weight"))?);
            key_bias.extend(bytes(ck, &format!("{prefix}.key_projs.{c}.bias"))?);
            nk.extend(as_f32(ck, &format!("{prefix}.norm_key.{c}.weight"))?);
            nq.extend(as_f32(ck, &format!("{prefix}.norm_query.{c}.weight"))?);
            per.extend(bytes(ck, &format!("{prefix}.unified_per_hc_scales.{c}"))?);
        }
        let mut lookup_norms = Box::new([[0.0f32; 96]; 16]);
        for h in 0..16 {
            lookup_norms[h].copy_from_slice(&as_f32(ck, &format!("{prefix}.lookup_per_head_norms.{h}.weight"))?);
        }
        let raw = bytes(ck, &format!("{prefix}.lookup_table"))?;
        let lookup = raw.chunks_exact(4).map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
        Ok(Self {
            key: DevBuf::from_slice(&u16s(&key)).map_err(cuda)?,
            key_bias: DevBuf::from_slice(&u16s(&key_bias)).map_err(cuda)?,
            value: dev_bf16(ck, &format!("{prefix}.value_proj.weight"))?,
            value_bias: dev_bf16(ck, &format!("{prefix}.value_proj.bias"))?,
            norm_key: DevBuf::from_slice(&nk).map_err(cuda)?,
            norm_query: DevBuf::from_slice(&nq).map_err(cuda)?,
            pre: dev_bf16(ck, &format!("{prefix}.unified_pre_gamma"))?,
            per: DevBuf::from_slice(&u16s(&per)).map_err(cuda)?,
            lookup,
            lookup_norms,
        })
    }
}

pub enum FfnWeights {
    Dense {
        mlp: GatedMlp,
        post_norm: DevBuf,
    },
    Moe {
        router: MoeRouter,
        router_bias: DevBuf,
        experts: MoeExperts,
        shared: GatedMlp,
        latent_down: Linear,
        latent_up: Linear,
        combine_norm: DevBuf,
    },
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub attention: AttentionWeights,
    pub ffn: FfnWeights,
    pub engram: Option<EngramWeights>,
}

#[derive(Debug)]
pub struct DflyLayer {
    pub input_norm: DevBuf,
    pub post_norm: DevBuf,
    pub attention: AttentionWeights,
    pub mlp: GatedMlp,
}
/// The DFly confidence head (`model.dfly_layers.confidence_head.proj`): `sigmoid(weight . h + bias)` over one trunk row, both
/// bf16. Optional: a checkpoint without it drafts without confidences.
#[derive(Debug)]
pub struct ConfidenceHead {
    pub weight: DevBuf,
    pub bias: DevBuf,
}

/// The DFly correction head: DFly2.0 (`Hy4.0`) corrects each draft's hidden state before the shared `lm_head`,
/// while DFly2.1 (`Hy4.1-flash`) adds a low-rank logit correction to the `lm_head` logits instead.
#[derive(Debug)]
pub enum DraftCorrection {
    Hidden {
        hidden_norm: DevBuf,
        embed_norm: DevBuf,
        correction: GatedMlp,
    },
    Logit {
        hidden_norm: DevBuf,
        embed_norm: DevBuf,
        gate_proj: Linear,
        up_proj: Linear,
        down_proj: Linear,
        out_proj: Linear,
        slot_scale: DevBuf,
        rank: usize,
        intermediate: usize,
        num_slots: usize,
    },
}

#[derive(Debug)]
pub struct DflyWeights {
    pub layers: Vec<DflyLayer>,
    pub final_norm: DevBuf,
    pub enorm: DevBuf,
    pub hnorm: DevBuf,
    pub eh: Linear,
    pub fusion_gate: DevBuf,
    pub fusion_gate1: Option<DevBuf>,
    pub fusion_gate2: Option<DevBuf>,
    pub correction: DraftCorrection,
    pub confidence: Option<ConfidenceHead>,
}

/// Whether the confidence head's entries have the layout the kernel reads: a bf16 `[1, hidden]` weight and a bf16 `[1]` bias.
fn confidence_head_layout_ok(weight: &Entry, bias: &Entry, hidden: usize) -> bool {
    weight.dtype == "BF16" && weight.shape == [1, hidden] && bias.dtype == "BF16" && bias.shape == [1]
}

/// The confidence head, when the checkpoint carries it. Half a head, or one with the wrong layout, is an error and never a
/// silent drop. `input_width` is `hidden` for DFly2.0 or `hidden + logit_correction_rank` when the head also reads the
/// low-rank logit-correction vector (DFly2.1 `confidence_head_with_lc`).
fn load_confidence_head(ck: &Checkpoint, input_width: usize) -> Result<Option<ConfidenceHead>, String> {
    const WEIGHT: &str = "model.dfly_layers.confidence_head.proj.weight";
    const BIAS: &str = "model.dfly_layers.confidence_head.proj.bias";
    match (ck.plain.get(WEIGHT), ck.plain.get(BIAS)) {
        (None, None) => Ok(None),
        (Some(w), Some(b)) if confidence_head_layout_ok(w, b, input_width) => {
            Ok(Some(ConfidenceHead { weight: dev_bf16(ck, WEIGHT)?, bias: dev_bf16(ck, BIAS)? }))
        }
        (w, b) => Err(format!(
            "{WEIGHT} and {BIAS} must be a bf16 [1, {input_width}] weight and a bf16 [1] bias; the pack has {:?} and {:?}",
            w.map(|e| (e.dtype.clone(), e.shape.clone())),
            b.map(|e| (e.dtype.clone(), e.shape.clone()))
        )),
    }
}

/// A plain bf16 draft vector (`mtp_fusion.gate1` / `gate2`) validated against the hidden width.
fn load_draft_gate(ck: &Checkpoint, name: &str, hidden: usize) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if e.dtype != "BF16" || e.shape != [hidden] {
        return Err(format!("{name} must be BF16 [{hidden}], got {} {:?}", e.dtype, e.shape));
    }
    dev_bf16(ck, name)
}

/// Whether the logit-correction slot scales have the layout the kernel reads: a bf16 vector of one entry per slot.
fn slot_scale_layout_ok(entry: &Entry, slots: usize) -> bool {
    entry.dtype == "BF16" && entry.shape == [slots]
}

/// The logit-correction slot scales (`model.dfly_layers.logit_correction.slot_scale`), validated before loading: the kernel
/// indexes one bf16 scale per draft slot, so a wrong dtype or length is an error naming the tensor, never a silent read.
fn load_slot_scale(ck: &Checkpoint, name: &str, slots: usize) -> Result<DevBuf, String> {
    let e = entry(ck, name)?;
    if !slot_scale_layout_ok(e, slots) {
        return Err(format!("{name} must be BF16 [{slots}], got {} {:?}", e.dtype, e.shape));
    }
    dev_bf16(ck, name)
}

/// Restores the thread-local weight arena when a model load returns, normally or through an early `?` error.
struct CurrentArenaGuard {
    previous: Option<std::sync::Arc<gb_cuda::arena::Arena>>,
}

impl CurrentArenaGuard {
    fn install(arena: std::sync::Arc<gb_cuda::arena::Arena>) -> Self {
        let previous = gb_cuda::arena::current();
        gb_cuda::arena::set_current(Some(arena));
        Self { previous }
    }
}

impl Drop for CurrentArenaGuard {
    fn drop(&mut self) {
        gb_cuda::arena::set_current(self.previous.take());
    }
}

pub struct DeviceWeights {
    pub embed: DevBuf,
    pub final_norm: DevBuf,
    pub hc_fn: DevBuf,
    pub hc_base: DevBuf,
    pub hc_scale: DevBuf,
    pub lm_head: Exl3Weights,
    pub layers: Vec<LayerWeights>,
    pub dfly: DflyWeights,
}

impl DeviceWeights {
    pub fn load(model_dir: &std::path::Path, ck: &Checkpoint, cfg: &HyV4FlashConfig) -> Result<Self, String> {
        gb_cuda::exl3_linear::prefill_init().map_err(cuda)?;
        evict_safetensors_page_cache(model_dir);
        let arena = gb_cuda::arena::Arena::new(64 << 20);
        let _arena_guard = CurrentArenaGuard::install(arena);
        let embed = dev_bf16(ck, "model.embed_tokens.weight")?;
        let final_norm = dev_f32(ck, "model.norm.weight")?;
        let lm_head = Exl3Weights::from_loaded(&ck.load_group("lm_head").map_err(|e| e.to_string())?).map_err(cuda)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("model.layers.{l}");
            let sparse = cfg.layer_types[l] == "deepseek_sparse_attention";
            let heads = if sparse { cfg.heads } else { cfg.swa_heads };
            let attention = AttentionWeights::load(ck, &format!("{p}.self_attn"), heads, sparse)?;
            let ffn = if l == 0 {
                FfnWeights::Dense {
                    mlp: GatedMlp::load(ck, &format!("{p}.mlp"), cfg.dense_intermediate)?,
                    post_norm: dev_f32(ck, &format!("{p}.mlp.post_fc2_norm.weight"))?,
                }
            } else {
                let dims = MoeDims {
                    hidden: cfg.moe.latent,
                    inter: cfg.moe.intermediate,
                    experts: cfg.moe.experts,
                    topk: cfg.moe.top_k,
                    scale: cfg.moe.scaling as f32,
                    limit: cfg.moe.swiglu_limit as f32,
                };
                let gate = as_f16(ck, &format!("{p}.mlp.gate.weight"))?;
                let bias = as_f32(ck, &format!("{p}.mlp.gate.e_score_correction_bias"))?;
                let router = MoeRouter::new(&gate, &bias, cfg.hidden, cfg.moe.top_k, cfg.moe.scaling as f32).map_err(cuda)?;
                let router_bias = DevBuf::from_slice(&bias).map_err(cuda)?;
                let mut gs = Vec::with_capacity(cfg.moe.experts);
                let mut us = Vec::with_capacity(cfg.moe.experts);
                let mut ds = Vec::with_capacity(cfg.moe.experts);
                for e in 0..cfg.moe.experts {
                    let ep = format!("{p}.mlp.experts.{e}");
                    gs.push(ck.load_group(&format!("{ep}.gate_proj")).map_err(|e| e.to_string())?);
                    us.push(ck.load_group(&format!("{ep}.up_proj")).map_err(|e| e.to_string())?);
                    ds.push(ck.load_group(&format!("{ep}.down_proj")).map_err(|e| e.to_string())?);
                }
                let experts = MoeExperts::from_groups(&gs, &us, &ds, dims).map_err(cuda)?;
                FfnWeights::Moe {
                    router,
                    router_bias,
                    experts,
                    shared: GatedMlp::load(ck, &format!("{p}.mlp.shared_experts"), cfg.moe.intermediate)?,
                    latent_down: Linear::load(ck, &format!("{p}.mlp.routed_expert_down_proj"))?,
                    latent_up: Linear::load(ck, &format!("{p}.mlp.routed_expert_up_proj"))?,
                    combine_norm: dev_f32(ck, &format!("{p}.mlp.combine_output_norm.weight"))?,
                }
            };
            let engram = cfg
                .engram
                .zero_based_layers()
                .contains(&l)
                .then(|| EngramWeights::load(ck, &format!("{p}.engram_layer")))
                .transpose()?;
            layers.push(LayerWeights {
                attn_hc: HcWeights::load(ck, &format!("{p}.hc_attn_layer.hc_pre"), &format!("{p}.input_layernorm.weight"))?,
                mlp_hc: HcWeights::load(
                    ck,
                    &format!("{p}.hc_mlp_layer.hc_pre"),
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                attention,
                ffn,
                engram,
            });
            evict_safetensors_page_cache(model_dir);
            #[cfg(target_os = "linux")]
            unsafe {
                libc::malloc_trim(0);
            }
            if let Some(host) = crate::hostmem::MemInfo::read() {
                let host_avail = host.available as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!("hy4 load layer {l}/42: host_avail={:.2} GiB", host_avail);
                if host.available < super::memory::MEM_AVAILABLE_FLOOR_BYTES {
                    return Err(format!("Unified memory safety floor reached at layer {l}: only {:.2} GiB available (< 2.50 GiB floor); stop unrelated GPU/TTS services or reduce max_model_len", host_avail));
                }
            } else {
                eprintln!("hy4 load layer {l}/42: host_avail=0.00 GiB");
            }
        }
        let mut draft = Vec::new();
        for j in 0..cfg.dfly.layers {
            let p = format!("model.dfly_layers.{j}");
            let mut attention = AttentionWeights::load(ck, &format!("{p}.self_attn"), cfg.heads, false)?;
            attention.sparse = true; // aliases the target's sparse Q4 cache; has no indexer of its own
            draft.push(DflyLayer {
                input_norm: dev_f32(ck, &format!("{p}.input_layernorm.weight"))?,
                post_norm: dev_f32(ck, &format!("{p}.post_attention_layernorm.weight"))?,
                attention,
                mlp: GatedMlp::load(ck, &format!("{p}.mlp"), 3 * cfg.hidden)?,
            });
        }
        let (fusion_gate1, fusion_gate2) = if cfg.dfly.has_fuse012() {
            (
                Some(load_draft_gate(ck, "model.dfly_layers.mtp_fusion.gate1", cfg.hidden)?),
                Some(load_draft_gate(ck, "model.dfly_layers.mtp_fusion.gate2", cfg.hidden)?),
            )
        } else {
            (None, None)
        };
        let correction = if cfg.dfly.enable_logit_correction {
            let p = "model.dfly_layers.logit_correction";
            DraftCorrection::Logit {
                hidden_norm: dev_f32(ck, &format!("{p}.hidden_norm.weight"))?,
                embed_norm: dev_f32(ck, &format!("{p}.embed_norm.weight"))?,
                gate_proj: Linear::load(ck, &format!("{p}.gate_proj"))?,
                up_proj: Linear::load(ck, &format!("{p}.up_proj"))?,
                down_proj: Linear::load(ck, &format!("{p}.down_proj"))?,
                out_proj: Linear::load(ck, &format!("{p}.out_proj"))?,
                slot_scale: load_slot_scale(ck, &format!("{p}.slot_scale"), cfg.dfly.logit_correction_num_slots)?,
                rank: cfg.dfly.logit_correction_rank,
                intermediate: cfg.dfly.logit_correction_intermediate_size,
                num_slots: cfg.dfly.logit_correction_num_slots,
            }
        } else {
            DraftCorrection::Hidden {
                hidden_norm: dev_f32(ck, "model.dfly_layers.hidden_correction.hidden_norm.weight")?,
                embed_norm: dev_f32(ck, "model.dfly_layers.hidden_correction.embed_norm.weight")?,
                correction: GatedMlp::load(ck, "model.dfly_layers.hidden_correction", cfg.hidden)?,
            }
        };
        let conf_input = if cfg.dfly.confidence_head_with_lc { cfg.hidden + cfg.dfly.logit_correction_rank } else { cfg.hidden };
        let dfly = DflyWeights {
            layers: draft,
            final_norm: dev_f32(ck, "model.dfly_layers.final_norm.weight")?,
            enorm: dev_f32(ck, "model.dfly_layers.mtp_fusion.enorm.weight")?,
            hnorm: dev_f32(ck, "model.dfly_layers.mtp_fusion.hnorm.weight")?,
            eh: Linear::load(ck, "model.dfly_layers.mtp_fusion.eh_proj")?,
            fusion_gate: dev_bf16(ck, "model.dfly_layers.mtp_fusion.gate")?,
            fusion_gate1,
            fusion_gate2,
            correction,
            confidence: load_confidence_head(ck, conf_input)?,
        };
        Ok(Self {
            embed,
            final_norm,
            hc_fn: dev_f32(ck, "model.hc_head.hc_head_fn")?,
            hc_base: dev_f32(ck, "model.hc_head.hc_head_base")?,
            hc_scale: dev_f32(ck, "model.hc_head.hc_head_scale")?,
            lm_head,
            layers,
            dfly,
        })
    }
}

#[cfg(target_os = "linux")]
fn evict_safetensors_page_cache(model_dir: &std::path::Path) {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    if let Ok(rd) = std::fs::read_dir(model_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.ends_with(".safetensors") {
                if let Ok(f) = File::open(&path) {
                    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                    unsafe {
                        if len > 0 {
                            let ptr = libc::mmap(
                                std::ptr::null_mut(),
                                len as usize,
                                libc::PROT_READ,
                                libc::MAP_PRIVATE,
                                f.as_raw_fd(),
                                0,
                            );
                            if ptr != libc::MAP_FAILED {
                                libc::madvise(ptr, len as usize, libc::MADV_DONTNEED);
                                libc::munmap(ptr, len as usize);
                            }
                        }
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_safetensors_page_cache(_model_dir: &std::path::Path) {}
#[cfg(test)]
mod tests {
    #[test]
    fn pinned_prefill_route_needs_128_rows_the_gate_and_a_fitting_scratch() {
        use super::pinned_prefill_route;
        assert!(pinned_prefill_route(128, true, 64 << 20, 40 << 20));
        assert!(pinned_prefill_route(512, true, 64 << 20, 64 << 20), "an exact fit is a fit");
        assert!(!pinned_prefill_route(127, true, 64 << 20, 40 << 20), "decode-sized chunks keep the GEMV");
        assert!(!pinned_prefill_route(512, false, 64 << 20, 40 << 20), "a disabled gate keeps the GEMV");
        assert!(!pinned_prefill_route(512, true, 64 << 20, (64 << 20) + 1), "a scratch that would overflow keeps the GEMV");
    }

    #[test]
    fn glm_p2_route_gates_on_128_rows_support_and_scratch() {
        use super::glm_p2_route;
        assert!(glm_p2_route(128, true, 1 << 20, 1 << 20));
        assert!(!glm_p2_route(127, true, 1 << 20, 1 << 20), "decode-sized chunks keep the GEMV");
        assert!(!glm_p2_route(512, false, 1 << 20, 1 << 20), "an unsupported shape (kv_a N=576, odd k2) falls through");
        assert!(!glm_p2_route(512, true, (1 << 20) - 1, 1 << 20), "a short scratch falls through");
    }

    #[test]
    fn confidence_head_layout_is_a_bf16_row_and_a_bf16_bias() {
        use super::confidence_head_layout_ok;
        use gb_exl3::checkpoint::Entry;
        let e = |dtype: &str, shape: &[usize]| Entry {
            file: String::new(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            offsets: (0, 0),
        };
        assert!(confidence_head_layout_ok(&e("BF16", &[1, 3072]), &e("BF16", &[1]), 3072));
        assert!(!confidence_head_layout_ok(&e("F32", &[1, 3072]), &e("BF16", &[1]), 3072), "the kernel reads a bf16 row");
        assert!(
            !confidence_head_layout_ok(&e("BF16", &[1, 3071]), &e("BF16", &[1]), 3072),
            "a short row is not the hidden width"
        );
        assert!(!confidence_head_layout_ok(&e("BF16", &[1, 3072]), &e("BF16", &[2]), 3072), "a two-entry bias is not the head");
    }

    #[test]
    fn slot_scale_layout_is_a_bf16_vector_of_one_entry_per_slot() {
        use super::slot_scale_layout_ok;
        use gb_exl3::checkpoint::Entry;
        let e = |dtype: &str, shape: &[usize]| Entry {
            file: String::new(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            offsets: (0, 0),
        };
        assert!(slot_scale_layout_ok(&e("BF16", &[7]), 7));
        assert!(!slot_scale_layout_ok(&e("F32", &[7]), 7), "the kernel reads bf16 scales");
        assert!(!slot_scale_layout_ok(&e("BF16", &[6]), 7), "a short vector misses the last slot");
        assert!(!slot_scale_layout_ok(&e("BF16", &[7, 1]), 7), "the kernel reads one flat vector of slots");
    }

    #[test]
    fn current_arena_guard_clears_the_tls_arena_on_return_and_on_early_error() {
        use super::CurrentArenaGuard;
        gb_cuda::arena::set_current(None);
        let guard = CurrentArenaGuard::install(gb_cuda::arena::Arena::new(1 << 20));
        assert!(gb_cuda::arena::current().is_some(), "install sets the thread-local arena");
        drop(guard);
        assert!(gb_cuda::arena::current().is_none(), "dropping the guard clears the arena");

        fn fails(arena: std::sync::Arc<gb_cuda::arena::Arena>) -> Result<(), String> {
            let _guard = CurrentArenaGuard::install(arena);
            Err("early error".to_string())?;
            Ok(())
        }
        assert_eq!(fails(gb_cuda::arena::Arena::new(1 << 20)).unwrap_err(), "early error");
        assert!(gb_cuda::arena::current().is_none(), "an early `?` return clears the arena too");
    }

    #[test]
    fn kv_b_packing_preserves_every_sparse_and_swa_value() {
        for heads in [32usize, 64] {
            let rows: Vec<u16> = (0..heads * 448 * 512).map(|i| i as u16).collect();
            let (uk, uvt) = super::pack_kv_b(&rows, heads);
            assert_eq!(uk.len(), heads * 192 * 512);
            assert_eq!(uvt.len(), heads * 512 * 256);
            for h in [0, heads - 1] {
                for (d, c) in [(0, 0), (191, 511)] {
                    assert_eq!(uk[(h * 192 + d) * 512 + c], rows[(h * 448 + d) * 512 + c]);
                }
                for (n, c) in [(0, 0), (255, 511)] {
                    assert_eq!(uvt[(h * 512 + c) * 256 + n], rows[(h * 448 + 192 + n) * 512 + c]);
                }
            }
        }
    }
}
