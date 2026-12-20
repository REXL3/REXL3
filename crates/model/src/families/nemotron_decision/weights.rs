//! The checkpoint's weights: its tensor layout, checked as a closed world, and the loader.
//!
//! `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` is one `model.safetensors` of 924 tensors (the test fixture
//! `testdata/nemotron_decision/model.safetensors.header.json` is its header). Per projection `P` of a layer
//! (`model.layers.<N>.self_attn.{q,k,v,o}_proj`, `model.layers.<N>.mlp.{gate,up,down}_proj`) it holds one of:
//!
//! - **FP8** (99 projections): `P.weight` `F8_E4M3 [out, in]`, `P.weight_scale` `F32 []`, `P.input_scale` `F32 []`;
//! - **NVFP4** (139 projections): `P.weight` `U8 [out, in / 2]` (two E2M1 codes a byte, the even input in the low
//!   nibble), `P.weight_scale` `F8_E4M3 [out, in / 16]`, `P.weight_scale_2` `F32 []`, `P.input_scale` `F32 []`;
//! - **BF16** (the BF16 checkpoint): `P.weight` `BF16 [out, in]` and nothing else.
//!
//! The embedding, the head and the 69 RMSNorm gains are BF16.
//!
//! [`plan_weights`] refuses a checkpoint that is not exactly that: a tensor that is missing, has another dtype or shape,
//! disagrees with `config.json`'s `quantization_config.quantized_layers`, or is not one the model reads. Nothing is
//! loaded before the whole plan stands.
//!
//! # What is kept
//!
//! A projection's weights are kept as the checkpoint's own quantized values, exactly: an FP8 weight is its E4M3 value,
//! an NVFP4 weight is its E2M1 value times its block's E4M3 scale (six significant bits at most). Both are exactly
//! representable in bf16 and in fp16, so the bf16 matrix [`Projection::weights`] loses nothing and the tensor-core GEMM
//! multiplies the stored values. The per-tensor scale (`weight_scale`, `weight_scale_2`) is not folded into the matrix,
//! which would round every weight a second time: it is one fp32 factor on the GEMM's output, together with the
//! activation quantizer's `input_scale` ([`Projection::out_scale`]).

use super::config::{MixedQuantization, NemotronDecisionConfig, QuantizedProjection};
use crate::pack::Pack;
use gb_cuda::decision_glue::ActQuant;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The seven projections of a layer, in the order the forward and the plan index them.
pub const PROJECTIONS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
pub const Q_PROJ: usize = 0;
pub const K_PROJ: usize = 1;
pub const V_PROJ: usize = 2;
pub const O_PROJ: usize = 3;
pub const GATE_PROJ: usize = 4;
pub const UP_PROJ: usize = 5;
pub const DOWN_PROJ: usize = 6;

pub const EMBEDDING: &str = "model.embed_tokens.weight";
pub const HEAD: &str = "lm_head.weight";
pub const FINAL_NORM: &str = "model.norm.weight";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionShape {
    pub output: usize,
    pub input: usize,
}

impl ProjectionShape {
    pub fn for_projection(cfg: &NemotronDecisionConfig, projection: &str) -> Option<Self> {
        let hidden = cfg.hidden;
        let q = cfg.heads * cfg.head_dim;
        let kv = cfg.kv_heads * cfg.head_dim;
        let inter = cfg.intermediate;
        match projection {
            "self_attn.q_proj" => Some(Self { output: q, input: hidden }),
            "self_attn.k_proj" | "self_attn.v_proj" => Some(Self { output: kv, input: hidden }),
            "self_attn.o_proj" => Some(Self { output: hidden, input: q }),
            "mlp.gate_proj" | "mlp.up_proj" => Some(Self { output: inter, input: hidden }),
            "mlp.down_proj" => Some(Self { output: hidden, input: inter }),
            _ => None,
        }
    }
}

/// One validated tensor entry of the mixed-precision map of `config.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionTensor {
    pub layer: usize,
    pub projection: String,
    pub algorithm: QuantizedProjection,
    pub shape: ProjectionShape,
}

/// Parse `model.layers.<N>.<projection>` and attach the shape the family expects.
pub fn projection_tensor(
    cfg: &NemotronDecisionConfig,
    name: &str,
    algorithm: QuantizedProjection,
) -> Result<ProjectionTensor, String> {
    let rest =
        name.strip_prefix("model.layers.").ok_or_else(|| format!("quantized tensor {name:?} is not under model.layers"))?;
    let (layer_text, projection) =
        rest.split_once('.').ok_or_else(|| format!("quantized tensor {name:?} does not name a projection"))?;
    let layer: usize = layer_text.parse().map_err(|_| format!("quantized tensor {name:?} has a non-integer layer"))?;
    if layer >= cfg.layers {
        return Err(format!("quantized tensor {name:?}: layer {layer} is outside {} layers", cfg.layers));
    }
    let shape = ProjectionShape::for_projection(cfg, projection)
        .ok_or_else(|| format!("quantized tensor {name:?}: projection {projection:?} is not built"))?;
    Ok(ProjectionTensor { layer, projection: projection.to_string(), algorithm, shape })
}

/// Validate the mixed map of `config.json` and return it keyed `(layer, projection)`. A projection the map leaves out
/// stays BF16; no unknown or out-of-range tensor is accepted.
pub fn validate_mixed_quantization(
    cfg: &NemotronDecisionConfig,
    quant: &MixedQuantization,
) -> Result<BTreeMap<(usize, String), ProjectionTensor>, String> {
    if quant.quant_method != "modelopt" {
        return Err(format!("quantization_config.quant_method {:?}: only modelopt is built", quant.quant_method));
    }
    if quant.quant_algo != "MIXED_PRECISION" {
        return Err(format!("quantization_config.quant_algo {:?}: only MIXED_PRECISION is built", quant.quant_algo));
    }
    let mut out = BTreeMap::new();
    let mut errs = Vec::new();
    for (name, &algorithm) in &quant.layers {
        match projection_tensor(cfg, name, algorithm) {
            Ok(t) => {
                if let QuantizedProjection::Nvfp4 { group_size } = algorithm {
                    if group_size != 16 {
                        errs.push(format!("quantized tensor {name:?}: NVFP4 group_size {group_size}: only 16 is built"));
                    }
                }
                if out.insert((t.layer, t.projection.clone()), t).is_some() {
                    errs.push(format!("duplicate quantized tensor {name:?}"));
                }
            }
            Err(e) => errs.push(e),
        }
    }
    if errs.is_empty() {
        Ok(out)
    } else {
        Err(errs.join("; "))
    }
}

/// The two RMSNorm gains of a layer.
pub fn layer_norm_tensor_names(layer: usize) -> [String; 2] {
    [format!("model.layers.{layer}.input_layernorm.weight"), format!("model.layers.{layer}.post_attention_layernorm.weight")]
}

// ------------------------------------------------------------------------------------------------------------ checkpoint

/// Where one tensor's bytes are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub file: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the tensor's data in `file`.
    pub start: u64,
    pub len: u64,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// The tensors of a checkpoint directory: every `*.safetensors` file in it (the NVFP4 release is one file, the BF16
/// release four shards), each tensor's dtype, shape and byte range checked against its file.
#[derive(Clone, Debug, Default)]
pub struct Checkpoint {
    pub tensors: BTreeMap<String, TensorEntry>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("{}: no .safetensors file", dir.display()));
        }
        let mut ck = Checkpoint::default();
        for file in files {
            let (header_bytes, data_bytes, tensors) =
                gb_exl3::checkpoint::read_header_checked(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            ck.add_header(&file, header_bytes, data_bytes, &tensors)?;
        }
        Ok(ck)
    }

    /// Add the tensors of one file's header: `header_bytes` is the length of its JSON, `data_bytes` what follows it.
    pub fn add_header(
        &mut self,
        file: &Path,
        header_bytes: u64,
        data_bytes: u64,
        tensors: &BTreeMap<String, Value>,
    ) -> Result<(), String> {
        for (name, v) in tensors {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{name}: no dtype"))?.to_string();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("{name}: no shape"))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(|| format!("{name}: a dimension is not an integer")))
                .collect::<Result<_, _>>()?;
            let offsets = v
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("{name}: no data_offsets"))?;
            let (a, b) = (offsets[0].as_u64(), offsets[1].as_u64());
            let (Some(a), Some(b)) = (a, b) else {
                return Err(format!("{name}: data_offsets are not integers"));
            };
            let elem = dtype_bytes(&dtype).ok_or_else(|| format!("{name}: unknown dtype {dtype}"))?;
            let want = shape
                .iter()
                .try_fold(elem, |n, &d| n.checked_mul(d as u64))
                .ok_or_else(|| format!("{name}: shape {shape:?} overflows"))?;
            if b < a || b > data_bytes || b - a != want {
                return Err(format!("{name}: bytes {a}..{b} of {data_bytes} do not hold {dtype} {shape:?} ({want} bytes)"));
            }
            let entry = TensorEntry { file: file.to_path_buf(), dtype, shape, start: 8 + header_bytes + a, len: b - a };
            if self.tensors.insert(name.clone(), entry).is_some() {
                return Err(format!("{name}: in more than one file"));
            }
        }
        Ok(())
    }

    pub fn entry(&self, name: &str) -> Result<&TensorEntry, String> {
        self.tensors.get(name).ok_or_else(|| format!("{name}: missing"))
    }

    /// The tensor's bytes as stored.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let e = self.entry(name)?;
        let ctx = |err: std::io::Error| format!("{name}: {}: {err}", e.file.display());
        let mut f = std::fs::File::open(&e.file).map_err(ctx)?;
        f.seek(SeekFrom::Start(e.start)).map_err(ctx)?;
        let mut bytes = vec![0u8; e.len as usize];
        f.read_exact(&mut bytes).map_err(ctx)?;
        Ok(bytes)
    }

    /// A scalar `F32 []` tensor's value.
    pub fn scalar_f32(&self, name: &str) -> Result<f32, String> {
        let e = self.entry(name)?;
        if e.dtype != "F32" || !e.shape.is_empty() {
            return Err(format!("{name}: a scale must be F32 [], not {} {:?}", e.dtype, e.shape));
        }
        let b = self.read(name)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

// ------------------------------------------------------------------------------------------------------------------ plan

/// How a projection's weights are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Fp8,
    Nvfp4,
    Bf16,
}

impl Encoding {
    pub fn name(self) -> &'static str {
        match self {
            Encoding::Fp8 => "FP8",
            Encoding::Nvfp4 => "NVFP4",
            Encoding::Bf16 => "BF16",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionPlan {
    pub layer: usize,
    /// Index into [`PROJECTIONS`].
    pub projection: usize,
    /// `model.layers.<layer>.<projection>`.
    pub base: String,
    pub shape: ProjectionShape,
    pub encoding: Encoding,
}

/// The checked layout of a checkpoint: every projection in `(layer, PROJECTIONS)` order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    pub projections: Vec<ProjectionPlan>,
}

impl WeightPlan {
    pub fn projection(&self, layer: usize, projection: usize) -> &ProjectionPlan {
        &self.projections[layer * PROJECTIONS.len() + projection]
    }

    /// `(FP8, NVFP4, BF16)` projection counts.
    pub fn counts(&self) -> (usize, usize, usize) {
        let n = |e: Encoding| self.projections.iter().filter(|p| p.encoding == e).count();
        (n(Encoding::Fp8), n(Encoding::Nvfp4), n(Encoding::Bf16))
    }

    /// Bytes of the weights as the device holds them: every projection, the embedding and the head as bf16, the gains
    /// as fp32.
    pub fn device_bytes(&self, cfg: &NemotronDecisionConfig) -> u64 {
        let projections: u64 = self.projections.iter().map(|p| (p.shape.output * p.shape.input * 2) as u64).sum();
        projections + 2 * (cfg.vocab * cfg.hidden * 2) as u64 + ((2 * cfg.layers + 1) * cfg.hidden * 4) as u64
    }
}

/// Check the checkpoint against the model: every tensor the forward reads is there with the dtype and shape of its
/// encoding, the encodings agree with `config.json`'s quantization map, and the checkpoint holds nothing else. Every
/// problem is named; nothing is read but the index.
pub fn plan_weights(cfg: &NemotronDecisionConfig, ck: &Checkpoint) -> Result<WeightPlan, String> {
    let declared = match &cfg.quantization {
        Some(q) => validate_mixed_quantization(cfg, q)?,
        None => BTreeMap::new(),
    };
    let mut errs: Vec<String> = Vec::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    let want = |name: &str, dtype: &str, shape: &[usize], errs: &mut Vec<String>, used: &mut BTreeSet<String>| {
        used.insert(name.to_string());
        match ck.tensors.get(name) {
            None => errs.push(format!("{name}: missing ({dtype} {shape:?})")),
            Some(e) if e.dtype != dtype || e.shape != shape => {
                errs.push(format!("{name}: {} {:?}, not {dtype} {shape:?}", e.dtype, e.shape));
            }
            Some(_) => {}
        }
    };
    want(EMBEDDING, "BF16", &[cfg.vocab, cfg.hidden], &mut errs, &mut used);
    want(HEAD, "BF16", &[cfg.vocab, cfg.hidden], &mut errs, &mut used);
    want(FINAL_NORM, "BF16", &[cfg.hidden], &mut errs, &mut used);
    let mut projections = Vec::with_capacity(cfg.layers * PROJECTIONS.len());
    for layer in 0..cfg.layers {
        for name in layer_norm_tensor_names(layer) {
            want(&name, "BF16", &[cfg.hidden], &mut errs, &mut used);
        }
        for (index, projection) in PROJECTIONS.iter().enumerate() {
            let base = format!("model.layers.{layer}.{projection}");
            let shape = ProjectionShape::for_projection(cfg, projection).expect("PROJECTIONS are the shapes this function knows");
            let weight = format!("{base}.weight");
            let stored = ck.tensors.get(&weight).map(|e| e.dtype.as_str());
            let encoding = match stored {
                Some("F8_E4M3") => Encoding::Fp8,
                Some("U8") => Encoding::Nvfp4,
                Some("BF16") => Encoding::Bf16,
                Some(other) => {
                    errs.push(format!("{weight}: dtype {other} is neither FP8 (F8_E4M3), NVFP4 (U8) nor BF16"));
                    used.insert(weight);
                    continue;
                }
                None => {
                    errs.push(format!("{weight}: missing"));
                    continue;
                }
            };
            match encoding {
                Encoding::Fp8 => {
                    want(&weight, "F8_E4M3", &[shape.output, shape.input], &mut errs, &mut used);
                    want(&format!("{base}.weight_scale"), "F32", &[], &mut errs, &mut used);
                    want(&format!("{base}.input_scale"), "F32", &[], &mut errs, &mut used);
                }
                Encoding::Nvfp4 => {
                    if shape.input % 16 != 0 {
                        errs.push(format!("{base}: NVFP4 needs an input width that is a multiple of 16, not {}", shape.input));
                    }
                    want(&weight, "U8", &[shape.output, shape.input / 2], &mut errs, &mut used);
                    want(&format!("{base}.weight_scale"), "F8_E4M3", &[shape.output, shape.input / 16], &mut errs, &mut used);
                    want(&format!("{base}.weight_scale_2"), "F32", &[], &mut errs, &mut used);
                    want(&format!("{base}.input_scale"), "F32", &[], &mut errs, &mut used);
                }
                Encoding::Bf16 => want(&weight, "BF16", &[shape.output, shape.input], &mut errs, &mut used),
            }
            // the tensors and config.json must tell the same story
            let said = declared.get(&(layer, projection.to_string())).map(|t| t.algorithm);
            let agrees = matches!(
                (encoding, said),
                (Encoding::Fp8, Some(QuantizedProjection::Fp8))
                    | (Encoding::Nvfp4, Some(QuantizedProjection::Nvfp4 { .. }))
                    | (Encoding::Bf16, None)
            );
            if !agrees {
                let said = match said {
                    Some(QuantizedProjection::Fp8) => "FP8",
                    Some(QuantizedProjection::Nvfp4 { .. }) => "NVFP4",
                    None => "unquantized",
                };
                errs.push(format!("{base}: stored as {}, but config.json's quantized_layers says {said}", encoding.name()));
            }
            projections.push(ProjectionPlan { layer, projection: index, base, shape, encoding });
        }
    }
    let extra: Vec<&String> = ck.tensors.keys().filter(|name| !used.contains(*name)).collect();
    if !extra.is_empty() {
        let shown: Vec<&str> = extra.iter().take(8).map(|s| s.as_str()).collect();
        errs.push(format!("{} tensors the model does not read, e.g. {}", extra.len(), shown.join(", ")));
    }
    if errs.is_empty() {
        Ok(WeightPlan { projections })
    } else {
        let more = errs.len().saturating_sub(12);
        let mut shown = errs.into_iter().take(12).collect::<Vec<_>>().join("; ");
        if more > 0 {
            shown.push_str(&format!("; and {more} more"));
        }
        Err(format!("the checkpoint is not the Nemotron Decision layout: {shown}"))
    }
}

// ---------------------------------------------------------------------------------------------------------------- decode

/// One loaded projection. `weights` is `[output, input]` bf16 bits, row major (the checkpoint's `[out, in]`), holding
/// the stored quantized values exactly; the projection is
/// `y = out_scale() * (quantize(x) @ weights^T)` with `quantize` = [`Projection::act`].
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    pub output: usize,
    pub input: usize,
    /// Dense bf16 weights `[output, input]` for the ModelOpt/BF16 loader; empty when `exl3` is the projection.
    pub weights: Vec<u16>,
    /// The weight's per-tensor scale (`weight_scale` of FP8, `weight_scale_2` of NVFP4, 1 for BF16). An EXL3 projection
    /// has already folded the true weight scale into its trellis, so this is 1 there.
    pub weight_scale: f32,
    pub act: ActQuant,
    /// The host representation of an EXL3 linear, when this projection comes from a pack.
    pub exl3: Option<HostExl3>,
}

/// An EXL3 linear as the CPU reference reads it: the packed trellis and scales of `gb_exl3::checkpoint::LoadedGroup`.
/// The forward is `gb_exl3::forward` over the activation-quantized input; dense host twins remain the exact reference
/// for the ModelOpt/BF16 checkpoint, while this is the corresponding CPU oracle for a pack.
#[derive(Clone, Debug, PartialEq)]
pub struct HostExl3 {
    pub trellis: Vec<i16>,
    pub kt: usize,
    pub nt: usize,
    pub bits: gb_exl3::Bits,
    pub codebook: gb_exl3::Codebook,
    pub suh: Vec<f64>,
    pub svh: Vec<f64>,
}

impl HostExl3 {
    pub fn from_loaded(g: &gb_exl3::checkpoint::LoadedGroup) -> Result<Self, String> {
        if g.bias.is_some() {
            return Err(format!("{}: an EXL3 bias is not part of the Nemotron Decision recipe", g.group.prefix));
        }
        Ok(Self {
            trellis: g.trellis.clone(),
            kt: g.kt,
            nt: g.nt,
            bits: g.group.bits,
            codebook: g.group.codebook,
            suh: g.suh.clone(),
            svh: g.svh.clone(),
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.nt * 16, self.kt * 16)
    }

    /// `x @ W` of the EXL3 linear, `x` already activation-quantized fp32 `[rows, input]`, as fp32 `[rows, output]`.
    /// The f64 reference is evaluated in small row chunks so the host oracle does not copy a whole read into f64.
    pub fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        let (output, input) = self.shape();
        if x.len() != rows * input {
            return Err(format!("EXL3 [{output}, {input}]: {} input values for {rows} rows", x.len()));
        }
        let table = gb_exl3::codebook(self.codebook);
        let mut out = vec![0f32; rows * output];
        const ROWS_AT_ONCE: usize = 8;
        for r0 in (0..rows).step_by(ROWS_AT_ONCE) {
            let m = (rows - r0).min(ROWS_AT_ONCE);
            let x64: Vec<f64> = x[r0 * input..(r0 + m) * input].iter().map(|&v| v as f64).collect();
            let y = gb_exl3::forward(&x64, m, &self.trellis, self.kt, self.nt, self.bits, &table, &self.suh, &self.svh, None);
            for (dst, v) in out[r0 * output..(r0 + m) * output].iter_mut().zip(y) {
                *dst = v as f32;
            }
        }
        Ok(out)
    }
}

impl Projection {
    /// The one fp32 factor on the GEMM's output: the activation quantizer's scale times the weight's.
    pub fn out_scale(&self) -> f32 {
        self.act.factor() * self.weight_scale
    }
}

/// bf16 bits of an fp32 value that bf16 holds exactly; `None` for one it would round.
fn exact_bf16(x: f32) -> Option<u16> {
    let bits = x.to_bits();
    (bits & 0xffff == 0).then_some((bits >> 16) as u16)
}

/// The bf16 bits of every E4M3 code (`float8_e4m3fn`): four significant bits, exact. The two NaN codes map to `None`.
fn e4m3_table() -> [Option<u16>; 256] {
    let mut t = [None; 256];
    for (code, slot) in t.iter_mut().enumerate() {
        let v = gb_cuda::fp8_linear::e4m3_to_f32(code as u8);
        *slot = if v.is_nan() { None } else { Some(exact_bf16(v).expect("an E4M3 value has four significant bits")) };
    }
    t
}

/// Run `f(start, chunk)` over disjoint chunks of whole rows of `out` on the machine's cores. `f` returns the first
/// problem of its chunk.
fn for_rows<F>(out: &mut [u16], row: usize, f: F) -> Result<(), String>
where
    F: Fn(usize, &mut [u16]) -> Result<(), String> + Sync,
{
    let rows = out.len() / row.max(1);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = out
            .chunks_mut(per * row)
            .enumerate()
            .map(|(i, chunk)| {
                let f = &f;
                scope.spawn(move || f(i * per, chunk))
            })
            .collect();
        handles.into_iter().try_for_each(|h| h.join().map_err(|_| "a weight decode thread panicked".to_string())?)
    })
}

/// FP8 weights `[output, input]` E4M3 bytes to their exact bf16 values. A NaN code is refused by position.
pub fn decode_fp8(name: &str, bytes: &[u8], output: usize, input: usize) -> Result<Vec<u16>, String> {
    if bytes.len() != output * input {
        return Err(format!("{name}: {} bytes for FP8 [{output}, {input}]", bytes.len()));
    }
    let table = e4m3_table();
    let mut out = vec![0u16; bytes.len()];
    for_rows(&mut out, input, |row0, chunk| {
        let src = &bytes[row0 * input..row0 * input + chunk.len()];
        for (i, (dst, &code)) in chunk.iter_mut().zip(src).enumerate() {
            *dst = table[code as usize]
                .ok_or_else(|| format!("{name}: element {} is the E4M3 NaN code 0x{code:02x}", row0 * input + i))?;
        }
        Ok(())
    })?;
    Ok(out)
}

/// NVFP4 weights to their exact bf16 values: `codes` `[output, input / 2]` (two E2M1 codes a byte, the even input in the
/// low nibble), `scales` `[output, input / 16]` E4M3 (one per 16 inputs of a row). A value is `e2m1 * scale`, at most
/// six significant bits. A NaN or negative block scale is refused by position (the format's block scales are unsigned).
pub fn decode_nvfp4(name: &str, codes: &[u8], scales: &[u8], output: usize, input: usize) -> Result<Vec<u16>, String> {
    if input % 16 != 0 || codes.len() != output * input / 2 || scales.len() != output * input / 16 {
        return Err(format!("{name}: {} code bytes and {} scales for NVFP4 [{output}, {input}]", codes.len(), scales.len()));
    }
    let e4m3 = e4m3_table();
    let mut out = vec![0u16; output * input];
    for_rows(&mut out, input, |row0, chunk| {
        for (r, dst_row) in chunk.chunks_exact_mut(input).enumerate() {
            let row = row0 + r;
            let row_codes = &codes[row * input / 2..(row + 1) * input / 2];
            let row_scales = &scales[row * input / 16..(row + 1) * input / 16];
            for (block, (dst, &s)) in dst_row.chunks_exact_mut(16).zip(row_scales).enumerate() {
                let scale = match e4m3[s as usize] {
                    Some(bits) if s & 0x80 == 0 => gb_cuda::num::bf16_to_f32(bits),
                    _ => {
                        return Err(format!(
                            "{name}: block scale 0x{s:02x} of row {row}, block {block} is not a finite nonnegative E4M3 value"
                        ))
                    }
                };
                let block_codes = &row_codes[block * 8..block * 8 + 8];
                for (pair, &byte) in dst.chunks_exact_mut(2).zip(block_codes) {
                    let lo = gb_cuda::fp4_linear::e2m1_to_f32(byte & 0x0f) * scale;
                    let hi = gb_cuda::fp4_linear::e2m1_to_f32(byte >> 4) * scale;
                    pair[0] = exact_bf16(lo).ok_or_else(|| format!("{name}: {lo} is not exact in bf16"))?;
                    pair[1] = exact_bf16(hi).ok_or_else(|| format!("{name}: {hi} is not exact in bf16"))?;
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

fn bf16_bits(name: &str, bytes: &[u8], elems: usize) -> Result<Vec<u16>, String> {
    if bytes.len() != elems * 2 {
        return Err(format!("{name}: {} bytes for {elems} bf16 values", bytes.len()));
    }
    Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

fn positive_scale(name: &str, value: f32) -> Result<f32, String> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!("{name}: scale {value} is not finite and positive"))
    }
}

/// Read and decode one planned projection.
pub fn load_projection(ck: &Checkpoint, plan: &ProjectionPlan) -> Result<Projection, String> {
    let (output, input) = (plan.shape.output, plan.shape.input);
    let base = &plan.base;
    let weight = format!("{base}.weight");
    let scale = |suffix: &str| -> Result<f32, String> {
        let name = format!("{base}.{suffix}");
        positive_scale(&name, ck.scalar_f32(&name)?)
    };
    let (weights, weight_scale, act) = match plan.encoding {
        Encoding::Fp8 => {
            let w = decode_fp8(&weight, &ck.read(&weight)?, output, input)?;
            (w, scale("weight_scale")?, ActQuant::Fp8 { input_scale: scale("input_scale")? })
        }
        Encoding::Nvfp4 => {
            let scales = format!("{base}.weight_scale");
            let w = decode_nvfp4(&weight, &ck.read(&weight)?, &ck.read(&scales)?, output, input)?;
            (w, scale("weight_scale_2")?, ActQuant::Nvfp4 { input_scale: scale("input_scale")? })
        }
        Encoding::Bf16 => (bf16_bits(&weight, &ck.read(&weight)?, output * input)?, 1.0, ActQuant::Plain),
    };
    act.validate().map_err(|e| format!("{base}: {e}"))?;
    let p = Projection { output, input, weights, weight_scale, act, exl3: None };
    if !p.out_scale().is_finite() || p.out_scale() <= 0.0 {
        return Err(format!("{base}: the output scale {} is not finite and positive", p.out_scale()));
    }
    Ok(p)
}

/// Which RMSNorm a gain belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormId {
    /// `input_layernorm` of a layer: before attention.
    Input(usize),
    /// `post_attention_layernorm` of a layer: before the MLP.
    PostAttention(usize),
    /// `model.norm`: before the head.
    Final,
}

impl NormId {
    pub fn tensor(self) -> String {
        match self {
            NormId::Input(l) => layer_norm_tensor_names(l)[0].clone(),
            NormId::PostAttention(l) => layer_norm_tensor_names(l)[1].clone(),
            NormId::Final => FINAL_NORM.to_string(),
        }
    }

    /// A dense index: `2 * layer`, `2 * layer + 1`, and `2 * layers` for the final norm.
    pub fn index(self, layers: usize) -> usize {
        match self {
            NormId::Input(l) => 2 * l,
            NormId::PostAttention(l) => 2 * l + 1,
            NormId::Final => 2 * layers,
        }
    }
}

/// Where the loader hands each tensor, one at a time, so a device sink can upload it and drop the host copy before the
/// next is read (the weights are 15.8 GiB as bf16).
pub trait WeightSink {
    /// `[vocab, hidden]` bf16 bits.
    fn embedding(&mut self, table: Vec<u16>) -> Result<(), String>;
    /// `[vocab, hidden]` bf16 bits.
    fn head(&mut self, weights: Vec<u16>) -> Result<(), String>;
    /// The EXL3 head of a pack. Dense-only sinks use the default refusal; the host and device pack paths implement it.
    fn head_exl3(&mut self, weights: HostExl3) -> Result<(), String> {
        let _ = weights;
        Err("this weight sink does not take an EXL3 head".into())
    }
    /// `[hidden]` fp32 (a bf16 gain widened, exactly).
    fn norm(&mut self, which: NormId, gain: Vec<f32>) -> Result<(), String>;
    /// `projection` indexes [`PROJECTIONS`].
    fn projection(&mut self, layer: usize, projection: usize, weights: Projection) -> Result<(), String>;
}

/// Load every tensor of a planned checkpoint into `sink`, in file-independent model order: the embedding, each layer's
/// gains and projections, the final gain, the head.
pub fn load_weights(
    cfg: &NemotronDecisionConfig,
    ck: &Checkpoint,
    plan: &WeightPlan,
    sink: &mut dyn WeightSink,
) -> Result<(), String> {
    let gain = |which: NormId| -> Result<Vec<f32>, String> {
        let name = which.tensor();
        let bits = bf16_bits(&name, &ck.read(&name)?, cfg.hidden)?;
        let gain: Vec<f32> = bits.into_iter().map(gb_cuda::num::bf16_to_f32).collect();
        if gain.iter().any(|g| !g.is_finite()) {
            return Err(format!("{name}: a gain is not finite"));
        }
        Ok(gain)
    };
    sink.embedding(bf16_bits(EMBEDDING, &ck.read(EMBEDDING)?, cfg.vocab * cfg.hidden)?)?;
    for layer in 0..cfg.layers {
        sink.norm(NormId::Input(layer), gain(NormId::Input(layer))?)?;
        sink.norm(NormId::PostAttention(layer), gain(NormId::PostAttention(layer))?)?;
        for projection in 0..PROJECTIONS.len() {
            sink.projection(layer, projection, load_projection(ck, plan.projection(layer, projection))?)?;
        }
    }
    sink.norm(NormId::Final, gain(NormId::Final)?)?;
    sink.head(bf16_bits(HEAD, &ck.read(HEAD)?, cfg.vocab * cfg.hidden)?)
}

/// The tensor map of an EXL3 pack scan: plain tensors plus every accepted group's four parts.
fn pack_tensors(pack: &Pack) -> crate::pack_layout::Tensors {
    let mut out = crate::pack_layout::Tensors::new();
    for (name, e) in &pack.ck.plain {
        out.insert(name.clone(), (e.dtype.clone(), e.shape.clone()));
    }
    for prefix in pack.ck.groups.keys() {
        for part in ["trellis", "suh", "svh", "mul1"] {
            let name = format!("{prefix}.{part}");
            if let Some(e) = pack.ck.part(&name) {
                out.insert(name, (e.dtype.clone(), e.shape.clone()));
            }
        }
    }
    out
}

/// Check an EXL3 pack as this family's closed world before a tensor is read.
pub fn validate_exl3_pack(cfg: &NemotronDecisionConfig, pack: &Pack) -> Result<(), String> {
    let layout = super::inventory::layout(cfg);
    let (errors, _) = layout.check(&pack_tensors(pack));
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("the pack is not the Nemotron Decision layout: {}", errors.join("; ")))
    }
}

/// Load an EXL3 pack into `sink`, in the same model order as [`load_weights`]. Every trunk projection and the head is
/// a `gb_exl3` group; the embedding and norms are the layout's BF16 tensors. Activation quantizers come from
/// `quantization_config.decision_activation`, which `config` has already checked for completeness.
pub fn load_exl3_weights(cfg: &NemotronDecisionConfig, dir: &Path, sink: &mut dyn WeightSink) -> Result<(), String> {
    if !cfg.exl3 {
        return Err("load_exl3_weights on a checkpoint that is not an EXL3 pack".into());
    }
    let pack = Pack::open(dir).map_err(|e| e.to_string())?;
    validate_exl3_pack(cfg, &pack)?;
    let activation = cfg
        .decision_activation
        .as_ref()
        .ok_or_else(|| "config.json: an EXL3 decision pack needs quantization_config.decision_activation".to_string())?;
    let pack_err = |e: crate::pack::PackError| e.to_string();
    sink.embedding(pack.bf16(EMBEDDING, &[cfg.vocab, cfg.hidden]).map_err(pack_err)?)?;
    let gain = |which: NormId| -> Result<Vec<f32>, String> {
        let name = which.tensor();
        let gain = pack.f32_from_bf16(&name, &[cfg.hidden], false).map_err(pack_err)?;
        if gain.iter().any(|g| !g.is_finite()) {
            return Err(format!("{name}: a gain is not finite"));
        }
        Ok(gain)
    };
    for layer in 0..cfg.layers {
        sink.norm(NormId::Input(layer), gain(NormId::Input(layer))?)?;
        sink.norm(NormId::PostAttention(layer), gain(NormId::PostAttention(layer))?)?;
        for projection in 0..PROJECTIONS.len() {
            let base = format!("model.layers.{layer}.{}", PROJECTIONS[projection]);
            let shape = ProjectionShape::for_projection(cfg, PROJECTIONS[projection]).expect("PROJECTIONS are known");
            let loaded = pack.group(&base).map_err(pack_err)?;
            let exl3 = HostExl3::from_loaded(&loaded)?;
            if exl3.shape() != (shape.output, shape.input) {
                return Err(format!("{base}: EXL3 shape {:?}, not [{}, {}]", exl3.shape(), shape.output, shape.input));
            }
            let act = *activation
                .projections
                .get(&base)
                .ok_or_else(|| format!("config.json: decision_activation is missing {base}"))?;
            sink.projection(
                layer,
                projection,
                Projection {
                    output: shape.output,
                    input: shape.input,
                    weights: Vec::new(),
                    weight_scale: 1.0,
                    act,
                    exl3: Some(exl3),
                },
            )?;
        }
    }
    sink.norm(NormId::Final, gain(NormId::Final)?)?;
    let loaded = pack.group("lm_head").map_err(pack_err)?;
    let head = HostExl3::from_loaded(&loaded)?;
    if head.shape() != (cfg.vocab, cfg.hidden) {
        return Err(format!("lm_head: EXL3 shape {:?}, not [{}, {}]", head.shape(), cfg.vocab, cfg.hidden));
    }
    sink.head_exl3(head)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::families::nemotron_decision::config::tests::{reference_config, CONFIG_JSON_MINIMAL};

    /// The published checkpoint's `model.safetensors` header (its JSON, bytes `8 .. 8 + N` of the file).
    pub const HEADER_JSON: &str = include_str!("../../../../../testdata/nemotron_decision/model.safetensors.header.json");
    /// Bytes of tensor data the published file holds after its header.
    pub const DATA_BYTES: u64 = 7_089_989_488;

    /// The published checkpoint's index, with no file behind it: enough for every layout check.
    pub fn reference_checkpoint() -> Checkpoint {
        let tensors: BTreeMap<String, Value> = serde_json::from_str(HEADER_JSON).unwrap();
        let mut ck = Checkpoint::default();
        ck.add_header(Path::new("model.safetensors"), HEADER_JSON.len() as u64, DATA_BYTES, &tensors).unwrap();
        ck
    }

    fn minimal() -> (NemotronDecisionConfig, MixedQuantization) {
        let root: Value = serde_json::from_str(CONFIG_JSON_MINIMAL).unwrap();
        let c = NemotronDecisionConfig::from_json(&root).unwrap();
        (c.clone(), c.quantization.clone().unwrap())
    }

    #[test]
    fn projection_shapes_are_the_checkpoint_trunk_shapes() {
        let (c, _) = minimal();
        assert_eq!(ProjectionShape::for_projection(&c, "self_attn.q_proj"), Some(ProjectionShape { output: 4096, input: 4096 }));
        assert_eq!(ProjectionShape::for_projection(&c, "self_attn.k_proj"), Some(ProjectionShape { output: 1024, input: 4096 }));
        assert_eq!(ProjectionShape::for_projection(&c, "self_attn.o_proj"), Some(ProjectionShape { output: 4096, input: 4096 }));
        assert_eq!(ProjectionShape::for_projection(&c, "mlp.gate_proj"), Some(ProjectionShape { output: 14336, input: 4096 }));
        assert_eq!(ProjectionShape::for_projection(&c, "mlp.down_proj"), Some(ProjectionShape { output: 4096, input: 14336 }));
    }

    #[test]
    fn mixed_quantization_entries_are_validated_and_keyed_for_the_loader() {
        let (c, q) = minimal();
        let map = validate_mixed_quantization(&c, &q).unwrap();
        let t = &map[&(0, "self_attn.q_proj".to_string())];
        assert_eq!(t.algorithm, QuantizedProjection::Fp8);
        assert_eq!(t.shape, ProjectionShape { output: 4096, input: 4096 });
        let t = &map[&(0, "mlp.gate_proj".to_string())];
        assert_eq!(t.algorithm, QuantizedProjection::Nvfp4 { group_size: 16 });
    }

    #[test]
    fn unknown_layers_projections_and_group_sizes_are_refused() {
        let (c, mut q) = minimal();
        q.layers.insert("model.layers.99.self_attn.q_proj".into(), QuantizedProjection::Fp8);
        q.layers.insert("model.layers.0.self_attn.rotary_emb".into(), QuantizedProjection::Fp8);
        q.layers.insert("model.layers.1.mlp.up_proj".into(), QuantizedProjection::Nvfp4 { group_size: 32 });
        let e = validate_mixed_quantization(&c, &q).unwrap_err();
        assert!(e.contains("outside 34 layers"), "{e}");
        assert!(e.contains("not built"), "{e}");
        assert!(e.contains("group_size 32"), "{e}");
    }

    #[test]
    fn the_published_checkpoint_is_exactly_the_planned_layout() {
        let cfg = reference_config();
        let ck = reference_checkpoint();
        assert_eq!(ck.tensors.len(), 924);
        let plan = plan_weights(&cfg, &ck).unwrap();
        assert_eq!(plan.projections.len(), 34 * 7);
        assert_eq!(plan.counts(), (99, 139, 0), "99 FP8 and 139 NVFP4 projections, as the model card says");
        // the two encodings, at the tensors the header gives them
        let q0 = plan.projection(0, Q_PROJ);
        assert_eq!(
            (q0.base.as_str(), q0.encoding, q0.shape),
            ("model.layers.0.self_attn.q_proj", Encoding::Fp8, ProjectionShape { output: 4096, input: 4096 })
        );
        let g4 = plan.projection(4, GATE_PROJ);
        assert_eq!((g4.encoding, g4.shape), (Encoding::Nvfp4, ProjectionShape { output: 14336, input: 4096 }));
        assert_eq!(ck.entry("model.layers.4.mlp.gate_proj.weight").unwrap().shape, vec![14336, 2048]);
        assert_eq!(ck.entry("model.layers.4.mlp.gate_proj.weight_scale").unwrap().shape, vec![14336, 256]);
        // every tensor of the file is one the plan reads: the scale counts are the encodings'
        let count = |suffix: &str| ck.tensors.keys().filter(|k| k.ends_with(suffix)).count();
        assert_eq!((count(".input_scale"), count(".weight_scale_2"), count(".weight_scale")), (238, 139, 238));
        // 8.49 billion parameters before quantization (the model card's figure); 15.8 GiB as the device holds them
        let params: u64 =
            plan.projections.iter().map(|p| (p.shape.output * p.shape.input) as u64).sum::<u64>() + 2 * 131072 * 4096 + 69 * 4096;
        assert_eq!(params, 8_489_553_920);
        assert_eq!(plan.device_bytes(&cfg), 16_979_673_088, "15.8 GiB");
    }

    #[test]
    fn a_checkpoint_that_is_not_the_layout_is_refused_by_name() {
        let cfg = reference_config();
        let base = reference_checkpoint();
        // a missing scale
        let mut ck = base.clone();
        ck.tensors.remove("model.layers.3.self_attn.v_proj.input_scale");
        assert!(plan_weights(&cfg, &ck).unwrap_err().contains("model.layers.3.self_attn.v_proj.input_scale: missing"));
        // a wrong shape
        let mut ck = base.clone();
        ck.tensors.get_mut("model.layers.4.mlp.gate_proj.weight_scale").unwrap().shape = vec![14336, 128];
        assert!(plan_weights(&cfg, &ck)
            .unwrap_err()
            .contains("gate_proj.weight_scale: F8_E4M3 [14336, 128], not F8_E4M3 [14336, 256]"));
        // a tensor the model does not read
        let mut ck = base.clone();
        let extra = ck.tensors["model.norm.weight"].clone();
        ck.tensors.insert("model.layers.0.self_attn.q_proj.bias".into(), extra);
        let e = plan_weights(&cfg, &ck).unwrap_err();
        assert!(e.contains("1 tensors the model does not read") && e.contains("q_proj.bias"), "{e}");
        // the tensors and config.json disagree about a projection's encoding
        let mut other = cfg.clone();
        other
            .quantization
            .as_mut()
            .unwrap()
            .layers
            .insert("model.layers.0.self_attn.q_proj".into(), QuantizedProjection::Nvfp4 { group_size: 16 });
        let e = plan_weights(&other, &base).unwrap_err();
        assert!(
            e.contains("model.layers.0.self_attn.q_proj: stored as FP8, but config.json's quantized_layers says NVFP4"),
            "{e}"
        );
        // a config with no quantization map expects BF16 projections, and names every one that is not (a capped list)
        let mut plain = cfg.clone();
        plain.quantization = None;
        let e = plan_weights(&plain, &base).unwrap_err();
        assert!(e.contains("says unquantized") && e.contains("more"), "{e}");
    }

    #[test]
    fn header_entries_are_checked_against_their_bytes() {
        let entry = |dtype: &str, shape: &[usize], a: u64, b: u64| -> BTreeMap<String, Value> {
            BTreeMap::from([("t".to_string(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [a, b]}))])
        };
        let add = |t: &BTreeMap<String, Value>| Checkpoint::default().add_header(Path::new("f.safetensors"), 16, 100, t);
        assert!(add(&entry("BF16", &[2, 3], 0, 12)).is_ok());
        assert!(add(&entry("BF16", &[2, 3], 0, 10)).unwrap_err().contains("do not hold"));
        assert!(add(&entry("BF16", &[2, 3], 90, 102)).unwrap_err().contains("do not hold"));
        assert!(add(&entry("F8_E4M3", &[4], 0, 4)).is_ok());
        assert!(add(&entry("Q7", &[4], 0, 4)).unwrap_err().contains("unknown dtype"));
        // a scalar is `[]`: one element
        let mut ck = Checkpoint::default();
        ck.add_header(Path::new("f.safetensors"), 16, 100, &entry("F32", &[], 8, 12)).unwrap();
        assert_eq!((ck.tensors["t"].start, ck.tensors["t"].len), (8 + 16 + 8, 4));
        assert!(ck
            .add_header(Path::new("g.safetensors"), 16, 100, &entry("F32", &[], 8, 12))
            .unwrap_err()
            .contains("more than one file"));
    }

    #[test]
    fn fp8_and_nvfp4_weights_decode_to_their_exact_values() {
        // E4M3: 0x38 is 1.0, 0xb8 -1.0, 0x7e 448, 0x01 2^-9, 0x00 zero
        let w = decode_fp8("w", &[0x38, 0xb8, 0x7e, 0x01, 0x00, 0x40], 2, 3).unwrap();
        let f: Vec<f32> = w.iter().map(|&b| gb_cuda::num::bf16_to_f32(b)).collect();
        assert_eq!(f, vec![1.0, -1.0, 448.0, 0.001953125, 0.0, 2.0]);
        assert!(decode_fp8("w", &[0x38, 0x7f], 1, 2).unwrap_err().contains("element 1 is the E4M3 NaN code"));
        assert!(decode_fp8("w", &[0x38], 1, 2).is_err());

        // one row of 32 inputs: two blocks, scales 1.0 (0x38) and 0.5 (0x30); code nibbles 1..=7 are .5, 1, 1.5, 2, 3, 4, 6
        let codes: Vec<u8> = vec![0x21, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f, 0x21, 0x43, 0x65, 0x07, 0, 0, 0, 0];
        let w = decode_nvfp4("w", &codes, &[0x38, 0x30], 1, 32).unwrap();
        let f: Vec<f32> = w.iter().map(|&b| gb_cuda::num::bf16_to_f32(b)).collect();
        // the low nibble is the even input
        assert_eq!(f[..16], [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]);
        assert_eq!(f[16..24], [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 0.0]);
        assert!(f[24..].iter().all(|&v| v == 0.0));
        // every E2M1 x E4M3 product is exact in bf16: the decoder would refuse one that is not
        for scale in 0u8..0x7f {
            let all_codes: Vec<u8> = vec![0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];
            let w = decode_nvfp4("w", &all_codes, &[scale], 1, 16).unwrap();
            let s = gb_cuda::fp8_linear::e4m3_to_f32(scale);
            for (i, &bits) in w.iter().enumerate() {
                assert_eq!(gb_cuda::num::bf16_to_f32(bits), gb_cuda::fp4_linear::e2m1_to_f32(i as u8) * s);
            }
        }
        assert!(decode_nvfp4("w", &[0; 8], &[0x7f], 1, 16).unwrap_err().contains("block scale 0x7f"));
        assert!(decode_nvfp4("w", &[0; 8], &[0xb8], 1, 16).unwrap_err().contains("not a finite nonnegative"));
        assert!(decode_nvfp4("w", &[0; 8], &[0x38], 1, 24).is_err());
    }

    #[test]
    fn the_decoders_agree_with_the_quantizers_host_oracle() {
        // `gb_quant::lowp::nvfp4` is not a dependency of this crate; its arithmetic is `(e2m1 * scale) * factor`, and this
        // loader keeps the first product and applies the factor to the GEMM's output: the same value, rounded once less.
        let codes: Vec<u8> = (0..64u32).map(|i| (i * 37 % 256) as u8).collect();
        let scales: Vec<u8> = vec![0x38, 0x41, 0x2a, 0x55, 0x10, 0x63, 0x07, 0x39];
        let w = decode_nvfp4("w", &codes, &scales, 2, 64).unwrap();
        for (i, &bits) in w.iter().enumerate() {
            let byte = codes[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            let want = gb_cuda::fp4_linear::e2m1_to_f32(nib) * gb_cuda::fp8_linear::e4m3_to_f32(scales[i / 16]);
            assert_eq!(gb_cuda::num::bf16_to_f32(bits), want, "element {i}");
        }
    }

    #[test]
    fn norm_ids_name_the_checkpoints_tensors() {
        assert_eq!(NormId::Input(3).tensor(), "model.layers.3.input_layernorm.weight");
        assert_eq!(NormId::PostAttention(3).tensor(), "model.layers.3.post_attention_layernorm.weight");
        assert_eq!(NormId::Final.tensor(), "model.norm.weight");
        assert_eq!((NormId::Input(3).index(34), NormId::PostAttention(3).index(34), NormId::Final.index(34)), (6, 7, 68));
    }
}
