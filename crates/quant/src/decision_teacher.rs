//! The Nemotron Decision capture teacher.
//!
//! This is the decision family's layer-at-a-time source forward and capture pass. It is deliberately separate from
//! `teacher`: Nemotron Decision is dense rather than Qwen3.5-MoE, its attention is bidirectional, its RoPE is the
//! checkpoint's YaRN/Llama-4 construction, and every ModelOpt projection input is quantized to fp16 before the GEMM
//! exactly as serving does. The capture contract is unchanged: each qmap accumulates H = sum x^T x through the same
//! pairwise tree as `teacher`, and the prefix stream advances through freshly quantized weights.
//!
//! The source checkpoint is read in its published form. FP8/NVFP4 projection weights are decoded to their dense fp32
//! equivalents (`crate::nemotron_decision`); BF16 projections (the published layer-0 attention weights) are read as
//! they are. Activation scales are never weight factors: they only select the runtime input quantizer.

use crate::capture::Counts;
use crate::core::dev::{binary, transpose, upload, Bin, Gpu, Mat, QuantError, Result};
use crate::core::{self, Options, OutScales};
use crate::nemotron_decision::{decode_fp8_host, decode_nvfp4_host};
use crate::pack::Part;
use crate::source::{scalar_f32, Source};
use crate::teacher::config::Target;
use crate::teacher::run::RunConfig;
use crate::teacher::{ops, Capture, Hessians, Rows};
use gb_cuda::decision_glue::{self, ActQuant};
use gb_cuda::rt::DevBuf;
use gb_exl3::{codebook, Codebook};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

fn shape(msg: String) -> QuantError {
    QuantError::Shape(msg)
}

fn io(e: std::io::Error) -> QuantError {
    QuantError::Shape(e.to_string())
}

/// Decision projection order, matching the serving family's `PROJECTIONS`.
pub const PROJECTIONS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// The capture/input-statistic group names. They deliberately mirror the inventory's reader groups: q/k/v share the
/// attention input, gate/up share the MLP input, and every projection whose input is produced inside the layer is its
/// own group.
pub fn qmap_name(layer: usize, projection: usize) -> String {
    let p = format!("model.layers.{layer}");
    match projection {
        0..=2 => format!("{p}.self_attn.input"),
        3 => format!("{p}.self_attn.o_proj.input"),
        4 | 5 => format!("{p}.mlp.input"),
        _ => format!("{p}.mlp.down_proj.input"),
    }
}

/// The head's input-statistic group.
pub const HEAD_QMAP: &str = "lm_head.input";

/// Serving geometry of one calibration row. Accurate rows have one question tail and full bidirectional attention;
/// packed fast rows have a shared state and two or more disjoint question tails. Positions restart after the shared
/// state exactly as `PackedMask` in serving, while attention uses the two `state_sees_own_question` ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionRowLayout {
    pub len: usize,
    pub shared: usize,
    pub attention_shared: usize,
    pub tail_lengths: Vec<usize>,
    pub packed: bool,
    pub positions: Vec<i32>,
    pub tail_start: Vec<i32>,
    pub tail_end: Vec<i32>,
    pub readouts: Vec<usize>,
}

impl DecisionRowLayout {
    pub fn new(len: usize, shared: usize, tail_lengths: Vec<usize>, packed: bool) -> Result<Self> {
        if len == 0 || shared == 0 || shared > len || tail_lengths.is_empty() {
            return Err(shape(format!("decision row layout len={len} shared={shared} tails={tail_lengths:?}")));
        }
        if shared + tail_lengths.iter().sum::<usize>() != len {
            return Err(shape(format!(
                "decision row layout len={len}, shared={shared}, tails={tail_lengths:?}: lengths do not add up"
            )));
        }
        let attention_shared = if packed { shared } else { len };
        let mut positions = Vec::with_capacity(len);
        let mut tail_start = vec![attention_shared as i32; len];
        let mut tail_end = vec![attention_shared as i32; len];
        let mut readouts = Vec::new();
        if packed {
            positions.extend(0..shared);
            let mut start = shared;
            for &tail in &tail_lengths {
                if tail == 0 {
                    return Err(shape(format!("decision row layout has an empty question tail: {tail_lengths:?}")));
                }
                positions.extend(shared..shared + tail);
                for row in start..start + tail {
                    tail_start[row] = start as i32;
                    tail_end[row] = (start + tail) as i32;
                }
                readouts.push(start + tail - 1);
                start += tail;
            }
        } else {
            if tail_lengths.len() != 1 {
                return Err(shape(format!("accurate decision row has {} question tails, expected one", tail_lengths.len())));
            }
            positions.extend(0..len);
            readouts.push(len - 1);
        }
        let positions = positions.into_iter().map(|x| x as i32).collect::<Vec<_>>();
        Ok(Self { len, shared, attention_shared, tail_lengths, packed, positions, tail_start, tail_end, readouts })
    }
}

fn protocol_token_ids(model: &Path) -> Result<(i32, i32)> {
    let decision: Value = serde_json::from_slice(&std::fs::read(model.join("decision.json")).map_err(io)?)
        .map_err(|e| shape(format!("decision.json: {e}")))?;
    let state_end = decision
        .get("state_end_token_id")
        .and_then(Value::as_i64)
        .ok_or_else(|| shape("decision.json: missing state_end_token_id".into()))?;
    let readout = decision
        .get("readout_token_id")
        .and_then(Value::as_i64)
        .ok_or_else(|| shape("decision.json: missing readout_token_id".into()))?;
    Ok((
        i32::try_from(state_end).map_err(|_| shape(format!("state_end_token_id {state_end}")))?,
        i32::try_from(readout).map_err(|_| shape(format!("readout_token_id {readout}")))?,
    ))
}

/// Infer `(shared, question-tail lengths, packed)` from protocol tokens. This is a compatibility path for v1 rows;
/// v2 rows carry the layout explicitly and are checked against this inference.
fn infer_row_layout(tokens: &[i32], state_end: i32, readout: i32) -> Result<(usize, Vec<usize>, bool)> {
    let state: Vec<usize> = tokens.iter().enumerate().filter_map(|(i, &x)| (x == state_end).then_some(i)).collect();
    if state.len() != 1 {
        return Err(shape(format!("decision calibration row has {} state-end tokens, expected one", state.len())));
    }
    let shared = state[0] + 1;
    let readouts: Vec<usize> = tokens.iter().enumerate().filter_map(|(i, &x)| (x == readout).then_some(i)).collect();
    if readouts.is_empty() {
        return Err(shape("decision calibration row has no readout token".into()));
    }
    if readouts.len() == 1 {
        if readouts[0] + 1 != tokens.len() {
            return Err(shape(format!(
                "accurate decision calibration row readout at {}, row length {}",
                readouts[0],
                tokens.len()
            )));
        }
        if tokens.len() <= shared {
            return Err(shape("accurate decision calibration row has no question tail".into()));
        }
        return Ok((shared, vec![tokens.len() - shared], false));
    }
    let mut tails = Vec::new();
    let mut start = shared;
    for &r in &readouts {
        if r < start {
            return Err(shape(format!(
                "packed decision calibration row readout at {r} overlaps the previous tail (start {start})"
            )));
        }
        tails.push(r + 1 - start);
        start = r + 1;
    }
    if start != tokens.len() {
        return Err(shape(format!(
            "packed decision calibration row has {} trailing tokens after its last readout",
            tokens.len() - start
        )));
    }
    Ok((shared, tails, true))
}

fn validate_layout_tokens(tokens: &[i32], layout: &DecisionRowLayout, state_end: i32, readout: i32) -> Result<()> {
    if tokens.len() != layout.len {
        return Err(shape(format!("decision row layout length {} for {} tokens", layout.len, tokens.len())));
    }
    if tokens[layout.shared - 1] != state_end {
        return Err(shape(format!(
            "decision row shared-state end token {} at {}, expected {state_end}",
            tokens[layout.shared - 1],
            layout.shared - 1
        )));
    }
    if tokens.iter().filter(|&&x| x == state_end).count() != 1 {
        return Err(shape("decision row has embedded state-end tokens outside the shared-state boundary".into()));
    }
    for &r in &layout.readouts {
        if tokens[r] != readout {
            return Err(shape(format!("decision row readout position {r} has token {}, expected {readout}", tokens[r])));
        }
    }
    if tokens.iter().filter(|&&x| x == readout).count() != layout.readouts.len() {
        return Err(shape(format!(
            "decision row has {} readout tokens, layout has {}",
            tokens.iter().filter(|&&x| x == readout).count(),
            layout.readouts.len()
        )));
    }
    Ok(())
}

fn tensor_i64(src: &Source, name: &str) -> Result<Option<Vec<i64>>> {
    if !src.names().any(|x| x == name) {
        return Ok(None);
    }
    let raw = src.raw(name).map_err(io)?;
    if raw.dtype != "I64" {
        return Err(shape(format!("{name}: dtype {}, expected I64", raw.dtype)));
    }
    if raw.bytes.len() % 8 != 0 {
        return Err(shape(format!("{name}: {} bytes, not an I64 tensor", raw.bytes.len())));
    }
    Ok(Some(raw.bytes.chunks_exact(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect()))
}

fn token_id_in_vocab(tokenizer: &Value, label: &str) -> Option<u64> {
    let vocab = tokenizer.get("model").and_then(|m| m.get("vocab")).unwrap_or(tokenizer);
    vocab.get(label).and_then(Value::as_u64).or_else(|| {
        tokenizer
            .get("added_tokens")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().find(|x| x.get("content").and_then(Value::as_str) == Some(label)))
            .and_then(|x| x.get("id"))
            .and_then(Value::as_u64)
    })
}

/// Answer-code token ids from the checkpoint's decision labels and tokenizer vocab. v2 calibration rows carry the
/// exact ids as a tensor; this fallback keeps v1 rows usable. Plain-text lookup is valid here because serving treats
/// label encoding failure as a hard validation error.
fn answer_ids_from_checkpoint(model: &Path) -> Result<Vec<u32>> {
    let decision: Value = serde_json::from_slice(&std::fs::read(model.join("decision.json")).map_err(io)?)
        .map_err(|e| shape(format!("decision.json: {e}")))?;
    let tokenizer: Value = serde_json::from_slice(&std::fs::read(model.join("tokenizer.json")).map_err(io)?)
        .map_err(|e| shape(format!("tokenizer.json: {e}")))?;
    let mut out = Vec::new();
    for kind in ["choice", "score", "noul"] {
        let labels = decision
            .get("labels")
            .and_then(|x| x.get(kind))
            .and_then(Value::as_array)
            .ok_or_else(|| shape(format!("decision.json labels.{kind}: missing")))?;
        let mut seen = Vec::new();
        for label in labels {
            let label = label.as_str().ok_or_else(|| shape(format!("decision.json labels.{kind}: non-string label")))?;
            let id = token_id_in_vocab(&tokenizer, label)
                .ok_or_else(|| shape(format!("tokenizer has no exact single-token vocab entry for decision label {label:?}")))?;
            if seen.contains(&id) {
                return Err(shape(format!("decision labels of {kind} share token id {id}")));
            }
            seen.push(id);
            out.push(u32::try_from(id).map_err(|_| shape(format!("decision label token id {id}")))?);
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Per-row serving layouts plus the answer-code ids needed for lm_head output sensitivity.
pub struct DecisionRows {
    pub layouts: Vec<DecisionRowLayout>,
    pub answer_token_ids: Vec<u32>,
}

impl DecisionRows {
    pub fn load(rows_file: &Path, rows: &[Vec<i32>], model: &Path, vocab: usize) -> Result<Self> {
        let (state_end, readout) = protocol_token_ids(model)?;
        let src = Source::open(rows_file).map_err(io)?;
        let layout_names = ["row_shared", "row_tail_count", "row_tail_lengths", "row_packed"];
        let present: Vec<bool> = layout_names.iter().map(|n| src.names().any(|x| x.as_str() == *n)).collect();
        let mut layouts = Vec::with_capacity(rows.len());
        if present.iter().all(|x| *x) {
            let shared0 = tensor_i64(&src, "row_shared")?.unwrap();
            let counts = tensor_i64(&src, "row_tail_count")?.unwrap();
            let tail0 = tensor_i64(&src, "row_tail_lengths")?.unwrap();
            let packed0 = tensor_i64(&src, "row_packed")?.unwrap();
            let file_rows = src.raw("input_ids").map_err(io)?.shape[0];
            if shared0.len() != file_rows || counts.len() != file_rows || packed0.len() != file_rows {
                return Err(shape(format!(
                    "row layout tensor lengths shared={} counts={} packed={} for {} input rows",
                    shared0.len(),
                    counts.len(),
                    packed0.len(),
                    file_rows
                )));
            }
            if rows.len() > file_rows {
                return Err(shape(format!("{} cropped rows from a rows file of {file_rows}", rows.len())));
            }
            let mut at = 0usize;
            for (i, tokens) in rows.iter().enumerate() {
                let count = usize::try_from(counts[i]).map_err(|_| shape(format!("row {i}: negative tail count")))?;
                if at + count > tail0.len() {
                    return Err(shape(format!("row {i}: row_tail_lengths ends at {}, need {}", tail0.len(), at + count)));
                }
                let shared = usize::try_from(shared0[i]).map_err(|_| shape(format!("row {i}: negative shared length")))?;
                let mut tails = Vec::new();
                for x in &tail0[at..at + count] {
                    tails.push(usize::try_from(*x).map_err(|_| shape(format!("row {i}: negative tail length")))?);
                }
                at += count;
                let packed = packed0[i] != 0;
                let (inferred_shared, inferred_tails, inferred_packed) = infer_row_layout(tokens, state_end, readout)?;
                if (shared, tails.as_slice()) != (inferred_shared, inferred_tails.as_slice()) {
                    return Err(shape(format!(
                        "row {i}: explicit layout shared={shared}, tails={tails:?}, inferred shared={inferred_shared}, tails={inferred_tails:?}"
                    )));
                }
                if packed != inferred_packed && !(packed && inferred_tails.len() == 1) {
                    return Err(shape(format!(
                        "row {i}: explicit packed={packed}, inferred packed={inferred_packed} from protocol tokens"
                    )));
                }
                let layout = DecisionRowLayout::new(tokens.len(), shared, tails, packed)?;
                validate_layout_tokens(tokens, &layout, state_end, readout)?;
                layouts.push(layout);
            }
            if at != tail0.len() && rows.len() == file_rows {
                return Err(shape(format!("row_tail_lengths has {} entries, rows consume {at}", tail0.len())));
            }
        } else if present.iter().any(|x| *x) {
            return Err(shape(format!(
                "partial row-layout tensors in calibration rows: present flags {:?} for {:?}",
                present.iter().map(|x| u8::from(*x)).collect::<Vec<_>>(),
                layout_names
            )));
        } else {
            for tokens in rows {
                let (shared, tails, packed) = infer_row_layout(tokens, state_end, readout)?;
                let layout = DecisionRowLayout::new(tokens.len(), shared, tails, packed)?;
                validate_layout_tokens(tokens, &layout, state_end, readout)?;
                layouts.push(layout);
            }
        }
        let answer_token_ids = match tensor_i64(&src, "answer_token_ids")? {
            Some(ids) => {
                let mut out = Vec::with_capacity(ids.len());
                for id in ids {
                    out.push(u32::try_from(id).map_err(|_| shape(format!("negative answer token id {id}")))?);
                }
                out
            }
            None => answer_ids_from_checkpoint(model)?,
        };
        if answer_token_ids.is_empty() || answer_token_ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err(shape("answer token ids must be nonempty, sorted and distinct".into()));
        }
        if answer_token_ids.iter().any(|&x| x as usize >= vocab) {
            return Err(shape(format!(
                "answer token id {} outside lm_head vocab {vocab}",
                answer_token_ids.iter().copied().max().unwrap_or(0)
            )));
        }
        Ok(Self { layouts, answer_token_ids })
    }
}

/// Host geometry of one length-grouped batch, in the same order as its flattened hidden-state rows.
pub struct DecisionBatchLayout {
    pub positions: Vec<i32>,
    pub tail_start: Vec<i32>,
    pub tail_end: Vec<i32>,
    pub shared: Vec<i32>,
    pub readout_indices: Vec<i32>,
}

impl DecisionBatchLayout {
    pub fn new(batch: &crate::teacher::Batch, layouts: &[DecisionRowLayout]) -> Result<Self> {
        let mut positions = Vec::with_capacity(batch.rows * batch.len);
        let mut tail_start = Vec::with_capacity(batch.rows * batch.len);
        let mut tail_end = Vec::with_capacity(batch.rows * batch.len);
        let mut shared = Vec::with_capacity(batch.rows);
        let mut readout_indices = Vec::new();
        for (row, &source_row) in batch.row_indices.iter().enumerate() {
            let layout = layouts.get(source_row).ok_or_else(|| shape(format!("batch references row {source_row}")))?;
            if layout.len != batch.len {
                return Err(shape(format!(
                    "batch row {row} (source row {source_row}) length {} in a length-{} batch",
                    layout.len, batch.len
                )));
            }
            positions.extend_from_slice(&layout.positions);
            tail_start.extend_from_slice(&layout.tail_start);
            tail_end.extend_from_slice(&layout.tail_end);
            shared.push(layout.attention_shared as i32);
            readout_indices.extend(layout.readouts.iter().map(|&x| (row * batch.len + x) as i32));
        }
        Ok(Self { positions, tail_start, tail_end, shared, readout_indices })
    }
}

/// Device copies of one batch's serving geometry.
pub struct DecisionBatchDevice {
    pub positions_host: Vec<i32>,
    pub positions: DevBuf,
    pub tail_start: DevBuf,
    pub tail_end: DevBuf,
    pub shared: DevBuf,
    pub readout_indices: DevBuf,
    pub readout_count: usize,
}

impl DecisionBatchDevice {
    pub fn upload(host: &DecisionBatchLayout) -> Result<Self> {
        Ok(Self {
            positions_host: host.positions.clone(),
            positions: upload(&host.positions)?,
            tail_start: upload(&host.tail_start)?,
            tail_end: upload(&host.tail_end)?,
            shared: upload(&host.shared)?,
            readout_indices: upload(&host.readout_indices)?,
            readout_count: host.readout_indices.len(),
        })
    }
}

/// Checkpoint geometry and YaRN parameters needed by the teacher forward.
#[derive(Clone, Debug)]
pub struct DecisionConfig {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f64,
    pub theta: f64,
    pub factor: f64,
    pub original_positions: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention_factor: f64,
    pub llama4_beta: f64,
}

fn num(v: &Value, key: &str) -> Result<f64> {
    v.get(key).and_then(Value::as_f64).ok_or_else(|| shape(format!("config.json: no numeric {key}")))
}

fn usize_at(v: &Value, key: &str) -> Result<usize> {
    let x = num(v, key)?;
    if x < 0.0 || x.fract() != 0.0 {
        return Err(shape(format!("config.json: {key} is not an integer")));
    }
    Ok(x as usize)
}

fn yarn_mscale(factor: f64, scale: f64) -> f64 {
    if factor <= 1.0 {
        1.0
    } else {
        0.1 * scale * factor.ln() + 1.0
    }
}

impl DecisionConfig {
    pub fn load(model: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(model.join("config.json")).map_err(io)?;
        let v: Value = serde_json::from_str(&text).map_err(|e| shape(format!("config.json: {e}")))?;
        let arch = v.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).unwrap_or("");
        if arch != "NemotronForDecision" {
            return Err(shape(format!("config.json: architecture {arch:?} is not NemotronForDecision")));
        }
        let rope = v.get("rope_parameters").ok_or_else(|| shape("config.json: no rope_parameters".into()))?;
        if rope.get("rope_type").and_then(Value::as_str) != Some("yarn") {
            return Err(shape("config.json: rope_parameters.rope_type is not yarn".into()));
        }
        let factor = num(rope, "factor")?;
        let mscale = num(rope, "mscale")?;
        let mscale_all = num(rope, "mscale_all_dim")?;
        let cfg = Self {
            layers: usize_at(&v, "num_hidden_layers")?,
            hidden: usize_at(&v, "hidden_size")?,
            intermediate: usize_at(&v, "intermediate_size")?,
            q_heads: usize_at(&v, "num_attention_heads")?,
            kv_heads: usize_at(&v, "num_key_value_heads")?,
            head_dim: usize_at(&v, "head_dim")?,
            vocab: usize_at(&v, "vocab_size")?,
            eps: num(&v, "rms_norm_eps")?,
            theta: num(rope, "rope_theta")?,
            factor,
            original_positions: usize_at(rope, "original_max_position_embeddings")?,
            beta_fast: num(rope, "beta_fast")?,
            beta_slow: num(rope, "beta_slow")?,
            attention_factor: yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all),
            llama4_beta: num(rope, "llama_4_scaling_beta")?,
        };
        if cfg.layers == 0
            || cfg.hidden == 0
            || cfg.intermediate == 0
            || cfg.q_heads == 0
            || cfg.kv_heads == 0
            || cfg.q_heads % cfg.kv_heads != 0
            || cfg.head_dim == 0
            || cfg.head_dim % 2 != 0
            || cfg.q_heads * cfg.head_dim != cfg.hidden
        {
            return Err(shape(format!("config.json: unsupported decision geometry {cfg:?}")));
        }
        Ok(cfg)
    }

    fn correction_dim(&self, rotations: f64) -> f64 {
        (self.head_dim as f64 * (self.original_positions as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln())
            / (2.0 * self.theta.ln())
    }

    /// The inverse frequencies in the reference's fp32 arithmetic, copied operation for operation from
    /// `gb_model::families::nemotron_decision::yarn::inverse_frequencies_f32`.
    pub fn inverse_frequencies_f32(&self) -> Vec<f32> {
        let dim = self.head_dim;
        let low = self.correction_dim(self.beta_fast).floor().max(0.0) as usize;
        let high = self.correction_dim(self.beta_slow).ceil().min((dim - 1) as f64) as usize;
        let (min, mut max) = (low as f32, high as f32);
        if low == high {
            max += 0.001;
        }
        let (base, factor) = (self.theta as f32, self.factor as f32);
        (0..dim / 2)
            .map(|i| {
                let pos_freq = base.powf((2 * i) as f32 / dim as f32);
                let extrapolation = 1.0f32 / pos_freq;
                let interpolation = 1.0f32 / (factor * pos_freq);
                let ramp = ((i as f32 - min) / (max - min)).clamp(0.0, 1.0);
                let extrapolation_factor = 1.0f32 - ramp;
                interpolation * (1.0f32 - extrapolation_factor) + extrapolation * extrapolation_factor
            })
            .collect()
    }

    /// `[positions][head_dim / 2]` serving tables: fp32 angles, fp32 trig times YaRN's attention factor, bf16-rounded
    /// and widened exactly, as the reference casts them to the model dtype.
    pub fn rope_tables(&self, positions: usize) -> (Vec<f32>, Vec<f32>) {
        let inv = self.inverse_frequencies_f32();
        let half = inv.len();
        let factor = self.attention_factor as f32;
        let mut cos = vec![0.0f32; positions * half];
        let mut sin = vec![0.0f32; positions * half];
        for pos in 0..positions {
            for (i, &w) in inv.iter().enumerate() {
                let angle = pos as f32 * w;
                cos[pos * half + i] = gb_cuda::num::round_bf16(angle.cos() * factor);
                sin[pos * half + i] = gb_cuda::num::round_bf16(angle.sin() * factor);
            }
        }
        (cos, sin)
    }

    /// The bf16-rounded Llama-4 query gain of one position.
    pub fn query_gain(&self, position: usize) -> f32 {
        let beta = self.llama4_beta as f32;
        let original = self.original_positions as f32;
        let bucket = (position as f32 / original).floor();
        gb_cuda::num::round_bf16(1.0f32 + beta * (1.0f32 + bucket).ln())
    }
}

/// One dense decoded projection on the device, with the input quantizer serving uses for it.
pub struct DecisionProjection {
    pub key: String,
    pub weight: Mat,
    pub act: ActQuant,
}

/// One source layer (or a layer whose projections are quantized-prefix overrides) on the device.
pub struct DecisionLayer {
    pub index: usize,
    pub input_norm: Mat,
    pub post_norm: Mat,
    pub projections: Vec<DecisionProjection>,
}

impl DecisionLayer {
    fn projection(&self, projection: usize) -> &DecisionProjection {
        &self.projections[projection]
    }
}

/// The decision teacher: geometry, source tensors and serving RoPE tables.
pub struct DecisionTeacher {
    pub cfg: DecisionConfig,
    pub src: Source,
    cos: DevBuf,
    sin: DevBuf,
}

fn decode_dense(src: &Source, base: &str, output: usize, input: usize) -> Result<Vec<f32>> {
    let weight = format!("{base}.weight");
    match src.dtype(&weight).ok_or_else(|| shape(format!("{weight}: missing")))? {
        "F8_E4M3" => {
            let ws = scalar_f32(src, &format!("{base}.weight_scale")).map_err(io)?;
            let is = scalar_f32(src, &format!("{base}.input_scale")).map_err(io)?;
            if ws <= 0.0 || is <= 0.0 {
                return Err(shape(format!("{base}: non-positive ModelOpt scale")));
            }
            let w = src.raw(&weight).map_err(io)?;
            decode_fp8_host(&w.bytes, ws, output, input).map_err(|e| shape(format!("{weight}: {e}")))
        }
        "U8" => {
            let ws = src.raw(&format!("{base}.weight_scale")).map_err(io)?;
            let ws2 = scalar_f32(src, &format!("{base}.weight_scale_2")).map_err(io)?;
            let is = scalar_f32(src, &format!("{base}.input_scale")).map_err(io)?;
            if ws2 <= 0.0 || is <= 0.0 {
                return Err(shape(format!("{base}: non-positive ModelOpt scale")));
            }
            if ws.dtype != "F8_E4M3" {
                return Err(shape(format!("{base}.weight_scale: {}, not F8_E4M3", ws.dtype)));
            }
            let w = src.raw(&weight).map_err(io)?;
            decode_nvfp4_host(&w.bytes, &ws.bytes, ws2, output, input).map_err(|e| shape(format!("{weight}: {e}")))
        }
        "BF16" | "F16" | "F32" => src.f32(&weight).map_err(io),
        d => Err(shape(format!("{weight}: dtype {d} is not a decision projection"))),
    }
}

fn act_of(src: &Source, base: &str) -> Result<ActQuant> {
    let weight = format!("{base}.weight");
    match src.dtype(&weight).ok_or_else(|| shape(format!("{weight}: missing")))? {
        "F8_E4M3" => {
            let input_scale = scalar_f32(src, &format!("{base}.input_scale")).map_err(io)?;
            ActQuant::Fp8 { input_scale }.validate().map_err(shape)?;
            Ok(ActQuant::Fp8 { input_scale })
        }
        "U8" => {
            let input_scale = scalar_f32(src, &format!("{base}.input_scale")).map_err(io)?;
            ActQuant::Nvfp4 { input_scale }.validate().map_err(shape)?;
            Ok(ActQuant::Nvfp4 { input_scale })
        }
        _ => Ok(ActQuant::Plain),
    }
}

impl DecisionTeacher {
    pub fn open(model: &Path, positions: usize) -> Result<Self> {
        let cfg = DecisionConfig::load(model)?;
        let src = Source::open(model).map_err(io)?;
        let positions = positions.max(1);
        let (cos, sin) = cfg.rope_tables(positions);
        Ok(Self { cfg, src, cos: upload(&cos)?, sin: upload(&sin)? })
    }

    /// The seven capture targets of one layer.
    pub fn targets(&self, layer: usize) -> Vec<Target> {
        let p = format!("model.layers.{layer}");
        let (h, inter, q, kv, hd) =
            (self.cfg.hidden, self.cfg.intermediate, self.cfg.q_heads, self.cfg.kv_heads, self.cfg.head_dim);
        [
            ("self_attn.q_proj", "attention", q * hd, h),
            ("self_attn.k_proj", "attention", kv * hd, h),
            ("self_attn.v_proj", "attention", kv * hd, h),
            ("self_attn.o_proj", "attention", h, q * hd),
            ("mlp.gate_proj", "mlp", inter, h),
            ("mlp.up_proj", "mlp", inter, h),
            ("mlp.down_proj", "mlp", h, inter),
        ]
        .into_iter()
        .enumerate()
        .map(|(projection, (suffix, role, out_features, in_features))| Target {
            key: format!("{p}.{suffix}"),
            layer,
            role: role.into(),
            out_features,
            in_features,
            group: qmap_name(layer, projection),
            expert: None,
        })
        .collect()
    }

    /// The lm_head target captured when every layer is captured.
    pub fn head_target(&self) -> Target {
        Target {
            key: "lm_head".into(),
            layer: self.cfg.layers,
            role: "head".into(),
            out_features: self.cfg.vocab,
            in_features: self.cfg.hidden,
            group: HEAD_QMAP.into(),
            expert: None,
        }
    }

    /// The source weight of a target, (out x in) fp32 row-major on the host.
    pub fn target_weight(&self, t: &Target) -> Result<Vec<f32>> {
        let w = decode_dense(&self.src, &t.key, t.out_features, t.in_features)?;
        if w.len() != t.out_features * t.in_features {
            return Err(shape(format!("{}.weight: {} values for {} x {}", t.key, w.len(), t.out_features, t.in_features)));
        }
        Ok(w)
    }

    /// One layer's decoded dense weights. `overrides` is keyed by `<projection>.weight` and supplies the quantized
    /// prefix's dequantized fp32 projection instead of the source tensor.
    pub fn load_layer(&self, _g: &Gpu, layer: usize, mut overrides: BTreeMap<String, Mat>) -> Result<DecisionLayer> {
        if layer >= self.cfg.layers {
            return Err(shape(format!("layer {layer} of {}", self.cfg.layers)));
        }
        let p = format!("model.layers.{layer}");
        let load_norm = |name: &str| -> Result<Mat> {
            let v = self.src.f32(&format!("{p}.{name}")).map_err(io)?;
            if v.len() != self.cfg.hidden {
                return Err(shape(format!("{p}.{name}: {} values, not {}", v.len(), self.cfg.hidden)));
            }
            Mat::from_host(&v, 1, self.cfg.hidden)
        };
        let input_norm = load_norm("input_layernorm.weight")?;
        let post_norm = load_norm("post_attention_layernorm.weight")?;
        let mut projections = Vec::with_capacity(PROJECTIONS.len());
        for suffix in PROJECTIONS {
            let key = format!("{p}.{suffix}");
            let act = act_of(&self.src, &key)?;
            let wname = format!("{key}.weight");
            let weight = match overrides.remove(&wname) {
                Some(w) => w,
                None => {
                    let (output, input) = self.projection_shape(layer, suffix)?;
                    let v = decode_dense(&self.src, &key, output, input)?;
                    if v.len() != output * input {
                        return Err(shape(format!("{wname}: {} values for {output} x {input}", v.len())));
                    }
                    Mat::from_host(&v, output, input)?
                }
            };
            projections.push(DecisionProjection { key, weight, act });
        }
        if let Some(k) = overrides.keys().next() {
            return Err(shape(format!("override {k} is not a projection of layer {layer}")));
        }
        Ok(DecisionLayer { index: layer, input_norm, post_norm, projections })
    }

    fn projection_shape(&self, _layer: usize, suffix: &str) -> Result<(usize, usize)> {
        let (h, inter, q, kv, hd) =
            (self.cfg.hidden, self.cfg.intermediate, self.cfg.q_heads, self.cfg.kv_heads, self.cfg.head_dim);
        Ok(match suffix {
            "self_attn.q_proj" => (q * hd, h),
            "self_attn.k_proj" | "self_attn.v_proj" => (kv * hd, h),
            "self_attn.o_proj" => (h, q * hd),
            "mlp.gate_proj" | "mlp.up_proj" => (inter, h),
            "mlp.down_proj" => (h, inter),
            _ => return Err(shape(format!("unknown decision projection {suffix}"))),
        })
    }

    /// The embedding of each batch (rows * len x hidden).
    pub fn embed(&self, g: &Gpu, batches: &[crate::teacher::Batch]) -> Result<Vec<Mat>> {
        let name = "model.embed_tokens.weight";
        let raw = self.src.raw(name).map_err(io)?;
        if raw.dtype != "BF16" || raw.shape != [self.cfg.vocab, self.cfg.hidden] {
            return Err(shape(format!(
                "{name}: {} {:?}, expected BF16 [{}, {}]",
                raw.dtype, raw.shape, self.cfg.vocab, self.cfg.hidden
            )));
        }
        let table = DevBuf::from_slice(&raw.bytes)?;
        let mut out = Vec::new();
        for b in batches {
            let ids = upload(&b.ids)?;
            let m = Mat::alloc(b.ids.len(), self.cfg.hidden)?;
            ops::embed_bf16(g, m.ptr(), table.ptr() as *const u16, ids.ptr() as *const i32, b.ids.len(), self.cfg.hidden)?;
            g.sync()?;
            out.push(m);
        }
        Ok(out)
    }

    /// The final norm gain on the device.
    pub fn final_norm(&self) -> Result<Mat> {
        let v = self.src.f32("model.norm.weight").map_err(io)?;
        if v.len() != self.cfg.hidden {
            return Err(shape(format!("model.norm.weight: {} values, not {}", v.len(), self.cfg.hidden)));
        }
        Mat::from_host(&v, 1, self.cfg.hidden)
    }

    /// The activation function's quantized fp16 input rounded back to fp32. This is what both the capture Hessian and
    /// the projection GEMM consume: the statistic is of the operand the runtime linear actually sees.
    pub fn quantized_input(&self, g: &Gpu, x: &Mat, act: ActQuant) -> Result<Mat> {
        let n = x.rows * x.cols;
        let mut y16 = DevBuf::alloc(n * 2)?;
        decision_glue::act_quant(&x.buf, &mut y16, x.rows, x.cols, act, &g.stream)
            .map_err(|e| shape(format!("activation quantizer: {e}")))?;
        let y = Mat::alloc(x.rows, x.cols)?;
        ops::f16_to_f32(g, y.ptr(), y16.ptr() as *const u16, n)?;
        g.sync()?;
        Ok(y)
    }

    fn rms(&self, g: &Gpu, x: &Mat, w: &Mat) -> Result<Mat> {
        let out = Mat::alloc(x.rows, x.cols)?;
        ops::rmsnorm_plain(g, out.ptr(), x.cols, x.ptr(), x.cols, w.ptr(), x.rows, x.cols, self.cfg.eps as f32)?;
        Ok(out)
    }

    fn linear(&self, g: &Gpu, x: &Mat, w: &Mat) -> Result<Mat> {
        if x.cols != w.cols {
            return Err(shape(format!("linear input width {} for a weight of width {}", x.cols, w.cols)));
        }
        let y = Mat::alloc(x.rows, w.rows)?;
        unsafe { ops::linear(g, x.ptr(), x.rows, x.cols, w.ptr(), w.rows, y.ptr())? };
        Ok(y)
    }

    fn scaled_linear(&self, g: &Gpu, xq: &Mat, p: &DecisionProjection) -> Result<Mat> {
        let y = self.linear(g, xq, &p.weight)?;
        crate::core::dev::mul_scalar(g, y.ptr(), y.ptr(), y.len(), p.act.factor() as f32)?;
        Ok(y)
    }

    fn rope(&self, g: &Gpu, q: &mut Mat, k: &mut Mat, rows: usize, len: usize, layout: &DecisionBatchDevice) -> Result<()> {
        if layout.positions_host.len() != rows * len {
            return Err(shape(format!("rope layout has {} positions for {rows} x {len}", layout.positions_host.len())));
        }
        let gains: Vec<f32> = layout.positions_host.iter().map(|&pos| self.cfg.query_gain(pos as usize)).collect();
        let gains = upload(&gains)?;
        let (hd, nq, nkv) = (self.cfg.head_dim, self.cfg.q_heads, self.cfg.kv_heads);
        ops::rope_table(
            g,
            q.ptr(),
            rows * len * nq,
            len,
            nq,
            hd,
            layout.positions.ptr() as *const i32,
            self.cos.ptr() as *const f32,
            self.sin.ptr() as *const f32,
            gains.ptr() as *const f32,
        )?;
        ops::rope_table(
            g,
            k.ptr(),
            rows * len * nkv,
            len,
            nkv,
            hd,
            layout.positions.ptr() as *const i32,
            self.cos.ptr() as *const f32,
            self.sin.ptr() as *const f32,
            std::ptr::null(),
        )?;
        Ok(())
    }

    /// The attention block's O-projection output. Capture mode records the shared attention-input operand once and the
    /// O-projection input after activation quantization.
    fn attention(
        &self,
        g: &Gpu,
        h: &Mat,
        layer: &DecisionLayer,
        rows: usize,
        len: usize,
        layout: &DecisionBatchDevice,
        mut cap: Option<&mut Capture>,
    ) -> Result<Mat> {
        let q_act = layer.projection(0).act;
        if layer.projection(1).act != q_act || layer.projection(2).act != q_act {
            return Err(shape(format!(
                "model.layers.{}.self_attn: q/k/v activation quantizers disagree ({:?}, {:?}, {:?})",
                layer.index,
                q_act,
                layer.projection(1).act,
                layer.projection(2).act,
            )));
        }
        let x = self.rms(g, h, &layer.input_norm)?;
        let qx = self.quantized_input(g, &x, q_act)?;
        if let Some(c) = cap.as_deref_mut() {
            c.add(g, &qmap_name(layer.index, 0), qx.ptr(), qx.rows, qx.cols)?;
        }
        let mut q = self.scaled_linear(g, &qx, layer.projection(0))?;
        let mut k = self.scaled_linear(g, &qx, layer.projection(1))?;
        let v = self.scaled_linear(g, &qx, layer.projection(2))?;
        self.rope(g, &mut q, &mut k, rows, len, layout)?;
        let a = Mat::alloc(h.rows, self.cfg.hidden)?;
        let scale = 1.0 / (self.cfg.head_dim as f64).sqrt();
        ops::decision_attn_f64(
            g,
            a.ptr(),
            q.ptr(),
            k.ptr(),
            v.ptr(),
            layout.shared.ptr() as *const i32,
            layout.tail_start.ptr() as *const i32,
            layout.tail_end.ptr() as *const i32,
            [rows, len, self.cfg.q_heads, self.cfg.kv_heads, self.cfg.head_dim],
            scale,
        )?;
        let ax = self.quantized_input(g, &a, layer.projection(3).act)?;
        if let Some(c) = cap {
            c.add(g, &qmap_name(layer.index, 3), ax.ptr(), ax.rows, ax.cols)?;
        }
        self.scaled_linear(g, &ax, layer.projection(3))
    }

    /// The MLP's down-projection output when `need_output`; capture mode still computes the hidden activation because
    /// that is the captured down-projection input, but can skip the expensive down GEMM when only capturing.
    fn mlp(
        &self,
        g: &Gpu,
        h: &Mat,
        layer: &DecisionLayer,
        need_output: bool,
        mut cap: Option<&mut Capture>,
    ) -> Result<Option<Mat>> {
        let g_act = layer.projection(4).act;
        if layer.projection(5).act != g_act {
            return Err(shape(format!(
                "model.layers.{}.mlp: gate/up activation quantizers disagree ({:?}, {:?})",
                layer.index,
                g_act,
                layer.projection(5).act,
            )));
        }
        let x = self.rms(g, h, &layer.post_norm)?;
        let xq = self.quantized_input(g, &x, g_act)?;
        if let Some(c) = cap.as_deref_mut() {
            c.add(g, &qmap_name(layer.index, 4), xq.ptr(), xq.rows, xq.cols)?;
        }
        let gate = self.scaled_linear(g, &xq, layer.projection(4))?;
        let up = self.scaled_linear(g, &xq, layer.projection(5))?;
        let hid = Mat::alloc(x.rows, self.cfg.intermediate)?;
        ops::silu_mul(
            g,
            hid.ptr(),
            self.cfg.intermediate,
            gate.ptr(),
            self.cfg.intermediate,
            up.ptr(),
            self.cfg.intermediate,
            x.rows,
            self.cfg.intermediate,
        )?;
        let dx = self.quantized_input(g, &hid, layer.projection(6).act)?;
        if let Some(c) = cap {
            c.add(g, &qmap_name(layer.index, 6), dx.ptr(), dx.rows, dx.cols)?;
        }
        if !need_output {
            return Ok(None);
        }
        self.scaled_linear(g, &dx, layer.projection(6)).map(Some)
    }

    fn add(&self, g: &Gpu, a: &Mat, b: &Mat) -> Result<Mat> {
        if (a.rows, a.cols) != (b.rows, b.cols) {
            return Err(shape(format!("residual of {} x {} and {} x {}", a.rows, a.cols, b.rows, b.cols)));
        }
        let out = Mat::alloc(a.rows, a.cols)?;
        binary(g, out.ptr(), a.cols, a.ptr(), a.cols, b.ptr(), b.cols, a.rows, a.cols, Bin::Add)?;
        Ok(out)
    }

    /// Source-forward layer from `h`, recording every capture statistic.
    pub fn capture_layer(
        &self,
        g: &Gpu,
        h: &Mat,
        layer: &DecisionLayer,
        rows: usize,
        len: usize,
        layout: &DecisionBatchDevice,
        cap: &mut Capture,
    ) -> Result<()> {
        let attn = self.attention(g, h, layer, rows, len, layout, Some(cap))?;
        let h1 = self.add(g, h, &attn)?;
        self.mlp(g, &h1, layer, false, Some(cap))?;
        Ok(())
    }

    /// Advance-forward layer from `h`: real residuals, no capture and no routing approximation (the model is dense).
    pub fn forward_layer(
        &self,
        g: &Gpu,
        h: &Mat,
        layer: &DecisionLayer,
        rows: usize,
        len: usize,
        layout: &DecisionBatchDevice,
    ) -> Result<Mat> {
        let attn = self.attention(g, h, layer, rows, len, layout, None)?;
        let h1 = self.add(g, h, &attn)?;
        let down = self.mlp(g, &h1, layer, true, None)?.ok_or_else(|| shape("internal: MLP output missing".into()))?;
        self.add(g, &h1, &down)
    }

    /// Capture lm_head's input statistic from the completed quantized-prefix trunk stream. Serving reads the head
    /// only at `<SPECIAL_100>` readout rows, so the statistic gathers exactly those rows rather than every prompt row.
    pub fn capture_head_input(&self, g: &Gpu, h: &Mat, layout: &DecisionBatchDevice, cap: &mut Capture) -> Result<()> {
        if layout.readout_count == 0 {
            return Err(shape("decision batch has no lm_head readout positions".into()));
        }
        let picked = Mat::alloc(layout.readout_count, h.cols)?;
        ops::gather_rows(g, picked.ptr(), h.ptr(), layout.readout_indices.ptr() as *const i32, layout.readout_count, h.cols)?;
        let norm = self.final_norm()?;
        let x = self.rms(g, &picked, &norm)?;
        let xq = self.quantized_input(g, &x, ActQuant::Plain)?;
        cap.add(g, HEAD_QMAP, xq.ptr(), xq.rows, xq.cols)
    }
}

fn pad(v: &[f32], rows: usize, cols: usize, rp: usize, cp: usize) -> Vec<f32> {
    if (rows, cols) == (rp, cp) {
        return v.to_vec();
    }
    let mut out = vec![0f32; rp * cp];
    for i in 0..rows {
        out[i * cp..i * cp + cols].copy_from_slice(&v[i * cols..(i + 1) * cols]);
    }
    out
}

/// A quantized decision projection decoded back to dense fp32, ready as a prefix override.
pub struct DecisionQuantized {
    pub key: String,
    pub weight: Mat,
}

/// Quantizes one captured decision layer against its Hessians and decodes the projections for the prefix stream.
/// This is the dense specialization of `teacher::prefix::quantize_layer` (same preparation, padding, sign streams,
/// output scales and dequantization).
pub fn quantize_decision_layer(
    g: &mut Gpu,
    t: &DecisionTeacher,
    l: usize,
    hess: &Hessians,
    bits: f64,
    seed: u64,
) -> Result<Vec<DecisionQuantized>> {
    let specs = t.targets(l);
    let table = codebook(Codebook::Mul1);
    let mut opts = Options::parity(bits);
    opts.out_scales = OutScales::Always;
    let mut order: Vec<String> = Vec::new();
    let mut by_q: BTreeMap<String, Vec<Target>> = BTreeMap::new();
    for s in specs {
        let e = by_q.entry(s.group.clone()).or_default();
        if e.is_empty() {
            order.push(s.group.clone());
        }
        e.push(s);
    }
    let mut out = Vec::new();
    for q in order {
        let (k0, h, count) = hess.get(&q).ok_or_else(|| QuantError::Shape(format!("no captured H for {q}")))?;
        let k = k0.div_ceil(128) * 128;
        let hp = pad(h, *k0, *k0, k, k);
        let prep = core::prepare(g, Some(&hp), k, *count, &core::signs_named(seed, &format!("su:{q}"), k), &opts)?;
        for s in &by_q[&q] {
            let w = t.target_weight(s)?;
            let (o0, i0) = (s.out_features, s.in_features);
            if w.len() != o0 * i0 || i0 != *k0 {
                return Err(QuantError::Shape(format!("{}: {} values for {o0} x {i0} (H k = {k0})", s.key, w.len())));
            }
            let mut wt = vec![0f32; i0 * o0];
            for o in 0..o0 {
                for i in 0..i0 {
                    wt[i * o0 + o] = w[o * i0 + i];
                }
            }
            let n = o0.div_ceil(128) * 128;
            let wt = pad(&wt, i0, o0, k, n);
            let r = core::quantize(
                g,
                &prep,
                &core::Tensor { weight: &wt, k, n, out_sensitivity: None },
                &core::signs_named(seed, &format!("sv:{}", s.key), n),
                &opts,
            )?;
            let weight = dequant_decision(g, &r, k, n, i0, o0, &table)?;
            out.push(DecisionQuantized { key: s.key.clone(), weight });
        }
    }
    Ok(out)
}

/// Decode a stored EXL3 tensor back to its dense `(out x in)` fp32 matrix, using the prefix module's exact W_r layout.
fn dequant_decision(g: &Gpu, o: &core::Output, k: usize, n: usize, inp: usize, out: usize, table: &[u16]) -> Result<Mat> {
    let wr = Mat::from_host(&crate::teacher::prefix::decode_wr(&o.states, k, n, table), k, n)?;
    let su: Vec<f32> = o.suh.iter().map(|h| gb_exl3::f16::f16_to_f64(*h) as f32).collect();
    let sv: Vec<f32> = o.svh.iter().map(|h| gb_exl3::f16::f16_to_f64(*h) as f32).collect();
    let q = core::reconstruct(g, &wr, &su, &sv)?;
    let t = transpose(g, &q)?;
    if (inp, out) == (k, n) {
        return Ok(t);
    }
    let c = Mat::alloc(out, inp)?;
    crate::core::dev::copy2d(g, c.ptr(), inp, t.ptr(), k, out, inp)?;
    g.sync()?;
    Ok(c)
}

/// Write one capture module (`m<N>/hessians.safetensors`, `m<N>/capture.json`) in exactly the folder format the
/// encode stage consumes. Dense decision layers have no routing counts; `readers` is the bridge from qmap to linear key.
fn write_module(
    dir: &Path,
    hess: &Hessians,
    counts: &Counts,
    module: usize,
    readers: &BTreeMap<String, Vec<String>>,
    output_sensitivity: Option<Value>,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(io)?;
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> =
        hess.iter().map(|(q, (k, h, _))| (q.clone(), vec![*k, *k], h.clone())).collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let parts: Vec<Part> = entries
        .iter()
        .map(|(q, shape, v)| Part { name: q.clone(), dtype: "F32", shape: shape.clone(), bytes: bytemuck_f32(v) })
        .collect();
    crate::pack::write_safetensors(&dir.join("hessians.safetensors"), &parts, None).map_err(io)?;
    let qm: Map<String, Value> = counts
        .rows
        .iter()
        .map(|(q, (r, d))| (q.clone(), json!({"count": r, "dropped": d, "k": hess.get(q).map(|x| x.0)})))
        .collect();
    let mut info = json!({
        "module": module,
        "qmaps": qm,
        "routing_counts": Value::Null,
        "readers": readers,
        "prefix": "quantized",
        "route": "rust",
    });
    if let Some(sensitivity) = output_sensitivity {
        info.as_object_mut().expect("capture info object").insert("output_sensitivity".into(), sensitivity);
    }
    std::fs::write(dir.join("capture.json"), serde_json::to_string_pretty(&info).map_err(|e| shape(e.to_string()))?).map_err(io)
}

fn bytemuck_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The qmap -> linear-key readers of one layer's capture module.
fn layer_readers(t: &DecisionTeacher, layer: usize, hess: &Hessians) -> BTreeMap<String, Vec<String>> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for target in t.targets(layer) {
        if hess.contains_key(&target.group) {
            out.entry(target.group).or_default().push(target.key);
        }
    }
    out
}

/// Run a Nemotron Decision capture. `cfg` is the same CLI configuration as the Qwen teacher uses; `--oracle` is not
/// implemented for this family and is refused rather than silently ignored.
pub fn run(cfg: &RunConfig) -> Result<Value> {
    if cfg.oracle.is_some() {
        return Err(shape("NemotronForDecision capture has no converter oracle (--oracle is Qwen3.5-only)".into()));
    }
    let rows = Rows::load(&cfg.rows, cfg.cal_rows, cfg.cal_cols)?;
    let max_len = rows.ids.iter().map(Vec::len).max().unwrap_or(1);
    let batches = rows.batches(cfg.batch_rows * max_len);
    if batches.is_empty() {
        return Err(shape("no calibration rows".into()));
    }
    let t = DecisionTeacher::open(&cfg.model, max_len)?;
    if cfg.layers > t.cfg.layers {
        return Err(shape(format!("--layers {} past the model's {} layers", cfg.layers, t.cfg.layers)));
    }
    let decision_rows = DecisionRows::load(&cfg.rows, &rows.ids, &cfg.model, t.cfg.vocab)?;
    let mut g = Gpu::new(cfg.mode)?;
    let batch_layouts_host =
        batches.iter().map(|b| DecisionBatchLayout::new(b, &decision_rows.layouts)).collect::<Result<Vec<_>>>()?;
    let batch_layouts = batch_layouts_host.iter().map(DecisionBatchDevice::upload).collect::<Result<Vec<_>>>()?;
    let mut hq = t.embed(&g, &batches)?;
    let mut reports = Vec::new();
    for l in 0..cfg.layers {
        let tl = t.load_layer(&g, l, BTreeMap::new())?;
        let mut cap = Capture::default();
        for ((b, h), layout) in batches.iter().zip(&hq).zip(&batch_layouts) {
            t.capture_layer(&g, h, &tl, b.rows, b.len, layout, &mut cap)?;
        }
        let counts = cap.counts.clone();
        let hess = cap.finish(&g)?;
        let module = l + 1;
        write_module(&cfg.out.join(format!("m{module}")), &hess, &counts, module, &layer_readers(&t, l, &hess), None)?;
        reports.push(json!({
            "module": module,
            "kind": "decision",
            "targets": t.targets(l).iter().map(|t| json!({"key": t.key, "qmap": t.group, "out": t.out_features, "in": t.in_features})).collect::<Vec<_>>(),
            "qmaps": hess.len(),
            "rows": hess.values().map(|v| v.2).sum::<u64>(),
        }));
        drop(tl);
        // The stream normally advances only while another decoder layer remains. For a complete capture it also
        // advances after the final layer, because that final trunk state is the lm_head input statistic.
        let need_head = cfg.layers == t.cfg.layers;
        if l + 1 < cfg.layers || need_head {
            let quantized = quantize_decision_layer(&mut g, &t, l, &hess, cfg.bits, l as u64 + 1)?;
            let mut ov = BTreeMap::new();
            for q in quantized {
                ov.insert(format!("{}.weight", q.key), q.weight);
            }
            let ql = t.load_layer(&g, l, ov)?;
            for (i, b) in batches.iter().enumerate() {
                hq[i] = t.forward_layer(&g, &hq[i], &ql, b.rows, b.len, &batch_layouts[i])?;
            }
        }
    }
    if cfg.layers == t.cfg.layers {
        let mut cap = Capture::default();
        for (h, layout) in hq.iter().zip(&batch_layouts) {
            t.capture_head_input(&g, h, layout, &mut cap)?;
        }
        let counts = cap.counts.clone();
        let expected_head_rows = batch_layouts.iter().map(|x| x.readout_count as u64).sum::<u64>();
        let captured_head_rows = counts.rows.get(HEAD_QMAP).map(|x| x.0).unwrap_or(0);
        if captured_head_rows != expected_head_rows {
            return Err(shape(format!(
                "lm_head readout capture row count mismatch: captured {captured_head_rows}, layouts have {expected_head_rows} readout tokens"
            )));
        }
        let hess = cap.finish(&g)?;
        let module = t.cfg.layers + 1;
        let readers = BTreeMap::from([(HEAD_QMAP.to_string(), vec!["lm_head".to_string()])]);
        let sensitivity = json!({
            "lm_head": {"kind": "answer_token_ids", "token_ids": decision_rows.answer_token_ids.clone()}
        });
        write_module(&cfg.out.join(format!("m{module}")), &hess, &counts, module, &readers, Some(sensitivity))?;
        reports.push(json!({"module": module, "kind": "head", "targets": [{"key": "lm_head", "qmap": HEAD_QMAP}],
                            "qmaps": hess.len(), "rows": hess.values().map(|v| v.2).sum::<u64>(),
                            "readout_rows": expected_head_rows, "answer_token_ids": decision_rows.answer_token_ids.len()}));
    }
    Ok(json!({
        "architecture": "NemotronForDecision",
        "model": cfg.model,
        "rows": rows.ids.len(),
        "prompt_positions": rows.ids.iter().map(Vec::len).sum::<usize>(),
        "readout_positions": decision_rows.layouts.iter().map(|x| x.readouts.len()).sum::<usize>(),
        "packed_rows": decision_rows.layouts.iter().filter(|x| x.packed).count(),
        "answer_token_ids": decision_rows.answer_token_ids.len(),
        "batches": batches.len(),
        "bits": cfg.bits,
        "modules": reports,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_groups_match_the_serving_readers() {
        assert_eq!(qmap_name(3, 0), "model.layers.3.self_attn.input");
        assert_eq!(qmap_name(3, 1), "model.layers.3.self_attn.input");
        assert_eq!(qmap_name(3, 2), "model.layers.3.self_attn.input");
        assert_eq!(qmap_name(3, 3), "model.layers.3.self_attn.o_proj.input");
        assert_eq!(qmap_name(3, 4), "model.layers.3.mlp.input");
        assert_eq!(qmap_name(3, 5), "model.layers.3.mlp.input");
        assert_eq!(qmap_name(3, 6), "model.layers.3.mlp.down_proj.input");
    }

    #[test]
    fn yarn_gain_is_one_before_the_original_context() {
        let mut cfg = DecisionConfig {
            layers: 1,
            hidden: 128,
            intermediate: 128,
            q_heads: 1,
            kv_heads: 1,
            head_dim: 128,
            vocab: 128,
            eps: 1e-5,
            theta: 5000000.0,
            factor: 16.0,
            original_positions: 16384,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
            llama4_beta: 0.1,
        };
        assert_eq!(cfg.query_gain(0), 1.0);
        assert_eq!(cfg.query_gain(16383), 1.0);
        assert!(cfg.query_gain(16384) > 1.0);
        cfg.llama4_beta = 0.0;
        assert_eq!(cfg.query_gain(1 << 20), 1.0);
    }

    #[test]
    fn target_shapes_are_the_checkpoint_geometry() {
        let cfg = DecisionConfig {
            layers: 34,
            hidden: 4096,
            intermediate: 14336,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            vocab: 131072,
            eps: 1e-5,
            theta: 5000000.0,
            factor: 16.0,
            original_positions: 16384,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.0,
            llama4_beta: 0.1,
        };
        assert_eq!((cfg.q_heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim), (4096, 1024));
        assert_eq!(cfg.hidden % 128, 0);
        assert_eq!(cfg.intermediate % 128, 0);
    }

    #[test]
    fn yarn_mscale_returns_one_for_unit_or_smaller_factor() {
        assert_eq!(yarn_mscale(1.0, 1.0), 1.0);
        assert_eq!(yarn_mscale(0.5, 1.0), 1.0);
        assert!((yarn_mscale(16.0, 1.0) - (0.1 * 16.0f64.ln() + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn row_layout_matches_the_serving_packed_mask_and_positions() {
        let layout = DecisionRowLayout::new(8, 3, vec![2, 3], true).unwrap();
        assert_eq!(layout.positions, vec![0, 1, 2, 3, 4, 3, 4, 5], "question positions restart after the state");
        assert_eq!(layout.tail_start, vec![3, 3, 3, 3, 3, 5, 5, 5]);
        assert_eq!(layout.tail_end, vec![3, 3, 3, 5, 5, 8, 8, 8]);
        assert_eq!(layout.readouts, vec![4, 7]);
        assert_eq!(layout.attention_shared, 3);

        let tokens = vec![11, 12, 101, 21, 100, 31, 32, 100];
        assert_eq!(infer_row_layout(&tokens, 101, 100).unwrap(), (3, vec![2, 3], true));
        validate_layout_tokens(&tokens, &layout, 101, 100).unwrap();

        let accurate = DecisionRowLayout::new(6, 3, vec![3], false).unwrap();
        assert_eq!(accurate.positions, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(accurate.attention_shared, 6);
        assert_eq!(accurate.tail_start, vec![6; 6]);
        assert_eq!(accurate.tail_end, vec![6; 6]);
        assert_eq!(accurate.readouts, vec![5]);
    }

    #[test]
    fn batch_readout_indices_are_exactly_the_question_readout_rows() {
        let layout = DecisionRowLayout::new(8, 3, vec![2, 3], true).unwrap();
        let batch = crate::teacher::Batch { rows: 1, len: 8, ids: vec![0; 8], row_indices: vec![0] };
        let host = DecisionBatchLayout::new(&batch, &[layout]).unwrap();
        assert_eq!(host.readout_indices, vec![4, 7]);
        assert_eq!(host.readout_indices.len(), 2, "one lm_head row per question readout, not per prompt token");
    }

    fn uniform(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                0.2 * (((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0)
            })
            .collect()
    }

    #[test]
    fn capture_attention_matches_the_serving_two_range_kernel_reference() {
        let Some(g) = crate::core::ldlq::tests::device() else { return };
        let (len, qh, kvh, hd) = (8usize, 4usize, 2usize, 32usize);
        let layout = DecisionRowLayout::new(len, 3, vec![2, 3], true).unwrap();
        let batch = crate::teacher::Batch { rows: 1, len, ids: vec![0; len], row_indices: vec![0] };
        let host = DecisionBatchLayout::new(&batch, std::slice::from_ref(&layout)).unwrap();
        let device = DecisionBatchDevice::upload(&host).unwrap();
        let (qw, kw) = (qh * hd, kvh * hd);
        let q = uniform(11, len * qw);
        let k = uniform(23, len * kw);
        let v = uniform(37, len * kw);
        let qd = upload(&q).unwrap();
        let kd = upload(&k).unwrap();
        let vd = upload(&v).unwrap();
        let out = DevBuf::alloc(len * qw * 4).unwrap();
        ops::decision_attn_f64(
            &g,
            out.ptr() as *mut f32,
            qd.ptr() as *const f32,
            kd.ptr() as *const f32,
            vd.ptr() as *const f32,
            device.shared.ptr() as *const i32,
            device.tail_start.ptr() as *const i32,
            device.tail_end.ptr() as *const i32,
            [1, len, qh, kvh, hd],
            1.0 / (hd as f64).sqrt(),
        )
        .unwrap();
        let got = crate::core::dev::download::<f32>(&g, &out, len * qw).unwrap();
        let tail_start: Vec<u32> = layout.tail_start.iter().map(|&x| x as u32).collect();
        let tail_end: Vec<u32> = layout.tail_end.iter().map(|&x| x as u32).collect();
        let want = gb_cuda::decision_attn::attention_host(&q, &k, &v, 3, &tail_start, &tail_end, qh, kvh, hd).unwrap();
        let max_diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_diff < 2e-5, "capture attention differs from serving by up to {max_diff}");

        let mut k2 = k.clone();
        let mut v2 = v.clone();
        for row in 3..5 {
            for x in &mut k2[row * kw..(row + 1) * kw] {
                *x += 0.31;
            }
            for x in &mut v2[row * kw..(row + 1) * kw] {
                *x -= 0.17;
            }
        }
        let kd2 = upload(&k2).unwrap();
        let vd2 = upload(&v2).unwrap();
        let out2 = DevBuf::alloc(len * qw * 4).unwrap();
        ops::decision_attn_f64(
            &g,
            out2.ptr() as *mut f32,
            qd.ptr() as *const f32,
            kd2.ptr() as *const f32,
            vd2.ptr() as *const f32,
            device.shared.ptr() as *const i32,
            device.tail_start.ptr() as *const i32,
            device.tail_end.ptr() as *const i32,
            [1, len, qh, kvh, hd],
            1.0 / (hd as f64).sqrt(),
        )
        .unwrap();
        let got2 = crate::core::dev::download::<f32>(&g, &out2, len * qw).unwrap();
        for row in [0usize, 1, 2, 5, 6, 7] {
            assert_eq!(
                &got[row * qw..(row + 1) * qw],
                &got2[row * qw..(row + 1) * qw],
                "row {row} does not attend the first question and must be bitwise unchanged"
            );
        }
    }
}
