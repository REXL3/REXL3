//! The Nemotron Decision forward: one bidirectional prefill, written once.
//!
//! [`forward`] is the model as a straight-line program over named activation buffers ([`Slot`]): 34 times (RMSNorm, the
//! Q/K/V projections, YaRN RoPE, bidirectional attention, the output projection, RMSNorm, the gated SiLU MLP), then the
//! final RMSNorm and the head on the readout rows only. It is generic over [`TrunkOps`], the nine operations it is made
//! of, and has two implementations:
//!
//! - [`HostOps`]: every operation is the host twin of its kernel (`gb_cuda::decision_glue`, `decision_attn`,
//!   `decision_rope`). This is the CPU reference: it runs the unit tests of this family, real weights and all, and is
//!   what a device run is compared with;
//! - `device::CudaOps`: the same operations as kernel launches.
//!
//! Because the layer loop is shared, a CPU test of [`forward`] tests the program the device runs; what stays to prove on
//! a GB10 is each kernel against its twin.
//!
//! # The arithmetic
//!
//! The residual stream and every activation between operations are fp32. A projection is the checkpoint's quantized
//! arithmetic: its input is quantized as the checkpoint was trained (`ActQuant`: FP8 or NVFP4 activations under the
//! projection's `input_scale`), multiplied by the stored quantized weights with fp32 accumulation, and scaled once by
//! `input_scale * weight_scale`. The reference servers (vLLM, SGLang) keep activations in bf16 between projections
//! where this keeps fp32, so the two agree to bf16 rounding, not bit for bit.

use super::mask::RowKeys;
use super::weights::{
    NormId, Projection, WeightSink, DOWN_PROJ, GATE_PROJ, K_PROJ, O_PROJ, PROJECTIONS, Q_PROJ, UP_PROJ, V_PROJ,
};
use gb_cuda::{decision_attn, decision_glue, decision_rope};

/// The shapes of a decision trunk. The served checkpoint is `(34, 4096, 14336, 32, 8, 128, 131072)`; the CPU fixtures
/// of this family use small ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
}

impl Geometry {
    pub fn of(cfg: &super::config::NemotronDecisionConfig) -> Self {
        Self {
            layers: cfg.layers,
            hidden: cfg.hidden,
            intermediate: cfg.intermediate,
            q_heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            vocab: cfg.vocab,
            eps: cfg.rms_norm_eps as f32,
        }
    }

    pub fn q_width(&self) -> usize {
        self.q_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The width of a slot's rows.
    pub fn width(&self, slot: Slot) -> usize {
        match slot {
            Slot::H | Slot::X | Slot::Y => self.hidden,
            Slot::Q | Slot::A => self.q_width(),
            Slot::K | Slot::V => self.kv_width(),
            Slot::G | Slot::U => self.intermediate,
        }
    }

    /// `(output, input)` of a projection, by its index in [`PROJECTIONS`].
    pub fn projection_shape(&self, projection: usize) -> (usize, usize) {
        match projection {
            Q_PROJ => (self.q_width(), self.hidden),
            K_PROJ | V_PROJ => (self.kv_width(), self.hidden),
            O_PROJ => (self.hidden, self.q_width()),
            GATE_PROJ | UP_PROJ => (self.intermediate, self.hidden),
            _ => (self.hidden, self.intermediate),
        }
    }

    /// Bytes of the activation buffers one row of a read holds on the device: the nine fp32 slots and the fp16 staging
    /// row of the widest projection input.
    pub fn row_bytes(&self) -> u64 {
        let f32_elems: usize = Slot::ALL.iter().map(|&s| self.width(s)).sum();
        let widest = self.hidden.max(self.q_width()).max(self.intermediate);
        (f32_elems * 4 + widest * 2) as u64
    }

    /// Refuse shapes the operations cannot run: the quantizer works on blocks of 16 inputs, the attention kernel's
    /// lanes divide the head width, and query heads are whole groups of KV heads.
    pub fn check(&self) -> Result<(), String> {
        let mut errs = Vec::new();
        if self.layers == 0 || self.vocab == 0 {
            errs.push("no layers or an empty vocabulary".to_string());
        }
        for (name, n) in
            [("hidden_size", self.hidden), ("intermediate_size", self.intermediate), ("heads x head_dim", self.q_width())]
        {
            if n == 0 || n % decision_glue::QBLOCK != 0 {
                errs.push(format!("{name} {n} is not a positive multiple of {}", decision_glue::QBLOCK));
            }
        }
        if self.head_dim == 0 || self.head_dim % 32 != 0 {
            errs.push(format!("head_dim {} is not a positive multiple of 32", self.head_dim));
        }
        if self.kv_heads == 0 || self.q_heads % self.kv_heads.max(1) != 0 {
            errs.push(format!("{} attention heads are not whole groups of {} KV heads", self.q_heads, self.kv_heads));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            errs.push(format!("rms_norm_eps {} is not finite and positive", self.eps));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("; "))
        }
    }
}

/// The activation buffers of a read, `[rows, width]` fp32 each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// The residual stream.
    H,
    /// A normed copy of it: the input of the next projections.
    X,
    Q,
    K,
    V,
    /// The attention output, `[rows, heads * head_dim]`.
    A,
    /// A projection's output on its way into the residual stream.
    Y,
    /// The MLP's gate, then `silu(gate) * up`.
    G,
    U,
}

impl Slot {
    pub const ALL: [Slot; 9] = [Slot::H, Slot::X, Slot::Q, Slot::K, Slot::V, Slot::A, Slot::Y, Slot::G, Slot::U];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// One read: the prompt of a complete prefill with its attention geometry and the rows to read out.
#[derive(Clone, Copy, Debug)]
pub struct Read<'a> {
    pub tokens: &'a [u32],
    /// The RoPE position of every row (`mask::PackedMask::positions`, or `0..rows`).
    pub positions: &'a [i32],
    /// The Llama-4 query gain of every row (`yarn::query_gains`).
    pub gains: &'a [f32],
    pub keys: &'a RowKeys,
    /// The rows whose full-vocabulary logits are returned, in this order.
    pub readouts: &'a [usize],
}

impl Read<'_> {
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The checks every [`TrunkOps`] may rely on: one position, gain and key range per row, ids inside the vocabulary,
    /// readouts inside the rows.
    pub fn check(&self, g: &Geometry, table_rows: usize) -> Result<(), String> {
        let rows = self.rows();
        if rows == 0 {
            return Err("an empty decision read".into());
        }
        if self.positions.len() != rows || self.gains.len() != rows || self.keys.rows() != rows {
            return Err(format!(
                "a decision read of {rows} rows has {} positions, {} gains and {} key ranges",
                self.positions.len(),
                self.gains.len(),
                self.keys.rows()
            ));
        }
        self.keys.validate()?;
        if let Some(t) = self.tokens.iter().find(|&&t| t as usize >= g.vocab) {
            return Err(format!("token id {t} is outside the vocabulary of {}", g.vocab));
        }
        if let Some(p) = self.positions.iter().find(|&&p| p < 0 || p as usize >= table_rows) {
            return Err(format!("position {p} is outside the {table_rows} rows of the RoPE tables"));
        }
        if self.gains.iter().any(|g| !g.is_finite()) {
            return Err("a query gain is not finite".into());
        }
        if self.readouts.is_empty() || self.readouts.iter().any(|&r| r >= rows) {
            return Err(format!("readout rows {:?} of a {rows}-row read", self.readouts));
        }
        Ok(())
    }
}

/// The operations the forward is made of. Every one acts on whole slots of the read begun last.
pub trait TrunkOps {
    fn geometry(&self) -> Geometry;
    /// Whether an earlier failure left the operations unusable (a fatal device error): the backend then reports the
    /// failure as fatal and the server stops instead of serving from a device in an unknown state.
    fn poisoned(&self) -> bool {
        false
    }
    /// Take a checked read: size the slots for its rows and keep its positions, gains and key ranges.
    fn begin(&mut self, read: &Read<'_>) -> Result<(), String>;
    /// `H = embedding[tokens]`.
    fn embed(&mut self) -> Result<(), String>;
    /// `dst = rmsnorm(src) * gain`.
    fn norm(&mut self, which: NormId, src: Slot, dst: Slot) -> Result<(), String>;
    /// `dst = out_scale * (quantize(src) @ W^T)` for projection `projection` of `layer`.
    fn project(&mut self, layer: usize, projection: usize, src: Slot, dst: Slot) -> Result<(), String>;
    /// `H += out_scale * (quantize(src) @ W^T)`, through `Y`.
    fn project_into_residual(&mut self, layer: usize, projection: usize, src: Slot) -> Result<(), String>;
    /// Rotate `Q` and `K` by the read's positions; multiply `Q` by the read's gains.
    fn rope(&mut self) -> Result<(), String>;
    /// `A = attention(Q, K, V)` under the read's key ranges.
    fn attention(&mut self) -> Result<(), String>;
    /// `G = silu(G) * U`.
    fn swiglu(&mut self) -> Result<(), String>;
    /// The final RMSNorm and the head on the read's readout rows of `H`: `[readouts][vocab]`.
    fn readout(&mut self) -> Result<Vec<Vec<f32>>, String>;
}

/// The model: one complete bidirectional prefill of `read`, returning the full-vocabulary logits of its readout rows.
pub fn forward<O: TrunkOps>(ops: &mut O, read: &Read<'_>) -> Result<Vec<Vec<f32>>, String> {
    let layers = ops.geometry().layers;
    ops.begin(read)?;
    ops.embed()?;
    for layer in 0..layers {
        ops.norm(NormId::Input(layer), Slot::H, Slot::X)?;
        ops.project(layer, Q_PROJ, Slot::X, Slot::Q)?;
        ops.project(layer, K_PROJ, Slot::X, Slot::K)?;
        ops.project(layer, V_PROJ, Slot::X, Slot::V)?;
        ops.rope()?;
        ops.attention()?;
        ops.project_into_residual(layer, O_PROJ, Slot::A)?;
        ops.norm(NormId::PostAttention(layer), Slot::H, Slot::X)?;
        ops.project(layer, GATE_PROJ, Slot::X, Slot::G)?;
        ops.project(layer, UP_PROJ, Slot::X, Slot::U)?;
        ops.swiglu()?;
        ops.project_into_residual(layer, DOWN_PROJ, Slot::G)?;
    }
    ops.readout()
}

// ------------------------------------------------------------------------------------------------------------- host ops

/// The weights on the host, as the loader hands them over.
#[derive(Clone, Debug, Default)]
pub struct HostWeights {
    pub embedding: Vec<u16>,
    pub head: Vec<u16>,
    /// The host representation of an EXL3 head, when the checkpoint is a pack.
    pub head_exl3: Option<super::weights::HostExl3>,
    /// By [`NormId::index`].
    pub norms: Vec<Vec<f32>>,
    /// By `layer * 7 + projection`.
    pub projections: Vec<Option<Projection>>,
}

impl HostWeights {
    pub fn new(g: &Geometry) -> Self {
        Self {
            embedding: Vec::new(),
            head: Vec::new(),
            head_exl3: None,
            norms: vec![Vec::new(); 2 * g.layers + 1],
            projections: vec![None; g.layers * PROJECTIONS.len()],
        }
    }

    /// Every tensor arrived with the shape the geometry gives it.
    pub fn check(&self, g: &Geometry) -> Result<(), String> {
        if self.embedding.len() != g.vocab * g.hidden {
            return Err(format!("the embedding holds {} values, not {}", self.embedding.len(), g.vocab * g.hidden));
        }
        let head_ok = match &self.head_exl3 {
            Some(h) => h.shape() == (g.vocab, g.hidden),
            None => self.head.len() == g.vocab * g.hidden,
        };
        if !head_ok {
            return Err(format!("the head does not hold [{}, {}]", g.vocab, g.hidden));
        }
        if let Some(i) = self.norms.iter().position(|n| n.len() != g.hidden) {
            return Err(format!("RMSNorm gain {i} holds {} values, not {}", self.norms[i].len(), g.hidden));
        }
        for layer in 0..g.layers {
            for projection in 0..PROJECTIONS.len() {
                let (output, input) = g.projection_shape(projection);
                match &self.projections[layer * PROJECTIONS.len() + projection] {
                    Some(p)
                        if (p.output, p.input) == (output, input)
                            && (p.exl3.as_ref().is_some_and(|x| x.shape() == (output, input))
                                || (p.exl3.is_none() && p.weights.len() == output * input)) => {}
                    Some(p) => {
                        return Err(format!(
                            "layer {layer} {}: [{}, {}], not [{output}, {input}]",
                            PROJECTIONS[projection], p.output, p.input
                        ))
                    }
                    None => return Err(format!("layer {layer} {}: not loaded", PROJECTIONS[projection])),
                }
            }
        }
        Ok(())
    }
}

/// A sink that keeps what it is given, checking each tensor's size as it arrives.
pub struct HostSink<'a> {
    pub geometry: &'a Geometry,
    pub weights: &'a mut HostWeights,
}

impl WeightSink for HostSink<'_> {
    fn embedding(&mut self, table: Vec<u16>) -> Result<(), String> {
        self.weights.embedding = table;
        Ok(())
    }
    fn head(&mut self, weights: Vec<u16>) -> Result<(), String> {
        self.weights.head = weights;
        Ok(())
    }
    fn head_exl3(&mut self, weights: super::weights::HostExl3) -> Result<(), String> {
        self.weights.head_exl3 = Some(weights);
        Ok(())
    }
    fn norm(&mut self, which: NormId, gain: Vec<f32>) -> Result<(), String> {
        self.weights.norms[which.index(self.geometry.layers)] = gain;
        Ok(())
    }
    fn projection(&mut self, layer: usize, projection: usize, weights: Projection) -> Result<(), String> {
        self.weights.projections[layer * PROJECTIONS.len() + projection] = Some(weights);
        Ok(())
    }
}

/// The CPU reference: the forward's operations as the host twins of the device kernels.
pub struct HostOps {
    geometry: Geometry,
    weights: HostWeights,
    cos: Vec<f32>,
    sin: Vec<f32>,
    slots: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    positions: Vec<i32>,
    gains: Vec<f32>,
    keys: RowKeys,
    readouts: Vec<u32>,
}

impl HostOps {
    /// `cos` and `sin` are the RoPE tables, `[table rows][head_dim / 2]` (`yarn::rope_tables`).
    pub fn new(geometry: Geometry, weights: HostWeights, cos: Vec<f32>, sin: Vec<f32>) -> Result<Self, String> {
        geometry.check()?;
        weights.check(&geometry)?;
        let half = geometry.head_dim / 2;
        if cos.is_empty() || cos.len() != sin.len() || cos.len() % half != 0 {
            return Err("the RoPE tables are not [positions][head_dim / 2]".into());
        }
        Ok(Self {
            geometry,
            weights,
            cos,
            sin,
            slots: vec![Vec::new(); Slot::ALL.len()],
            tokens: Vec::new(),
            positions: Vec::new(),
            gains: Vec::new(),
            keys: RowKeys::full(1),
            readouts: Vec::new(),
        })
    }

    pub fn table_rows(&self) -> usize {
        self.cos.len() / (self.geometry.head_dim / 2)
    }

    /// A slot's values after the last operation that wrote it (the tests read intermediate activations).
    pub fn slot(&self, slot: Slot) -> &[f32] {
        &self.slots[slot.index()]
    }

    fn projection(&self, layer: usize, projection: usize) -> &Projection {
        self.weights.projections[layer * PROJECTIONS.len() + projection].as_ref().expect("checked at construction")
    }

    /// `quantize(src) @ W^T`, before the output scale.
    fn gemm(&self, layer: usize, projection: usize, src: Slot) -> (Vec<f32>, f32) {
        let p = self.projection(layer, projection);
        let quantized = decision_glue::act_quant_values(&self.slots[src.index()], p.act);
        let rows = quantized.len() / p.input;
        let y = match &p.exl3 {
            Some(x) => x.forward(&quantized, rows).expect("the host projection shape was checked"),
            None => decision_glue::linear_host(&quantized, &p.weights, p.input, p.output),
        };
        (y, p.out_scale())
    }
}

impl TrunkOps for HostOps {
    fn geometry(&self) -> Geometry {
        self.geometry
    }

    fn begin(&mut self, read: &Read<'_>) -> Result<(), String> {
        read.check(&self.geometry, self.table_rows())?;
        self.tokens = read.tokens.to_vec();
        self.positions = read.positions.to_vec();
        self.gains = read.gains.to_vec();
        self.keys = read.keys.clone();
        self.readouts = read.readouts.iter().map(|&r| r as u32).collect();
        for slot in Slot::ALL {
            self.slots[slot.index()] = vec![0.0; read.rows() * self.geometry.width(slot)];
        }
        Ok(())
    }

    fn embed(&mut self) -> Result<(), String> {
        self.slots[Slot::H.index()] = decision_glue::embed_host(&self.weights.embedding, &self.tokens, self.geometry.hidden);
        Ok(())
    }

    fn norm(&mut self, which: NormId, src: Slot, dst: Slot) -> Result<(), String> {
        let gain = &self.weights.norms[which.index(self.geometry.layers)];
        self.slots[dst.index()] =
            decision_glue::rmsnorm_host(&self.slots[src.index()], gain, self.geometry.hidden, self.geometry.eps);
        Ok(())
    }

    fn project(&mut self, layer: usize, projection: usize, src: Slot, dst: Slot) -> Result<(), String> {
        let (mut y, scale) = self.gemm(layer, projection, src);
        decision_glue::scale_host(&mut y, scale);
        self.slots[dst.index()] = y;
        Ok(())
    }

    fn project_into_residual(&mut self, layer: usize, projection: usize, src: Slot) -> Result<(), String> {
        let (y, scale) = self.gemm(layer, projection, src);
        decision_glue::axpy_host(&mut self.slots[Slot::H.index()], &y, scale);
        self.slots[Slot::Y.index()] = y;
        Ok(())
    }

    fn rope(&mut self) -> Result<(), String> {
        let g = self.geometry;
        decision_rope::rope_host(
            &mut self.slots[Slot::Q.index()],
            g.q_heads,
            g.head_dim,
            &self.positions,
            Some(&self.gains),
            &self.cos,
            &self.sin,
        )?;
        decision_rope::rope_host(
            &mut self.slots[Slot::K.index()],
            g.kv_heads,
            g.head_dim,
            &self.positions,
            None,
            &self.cos,
            &self.sin,
        )
    }

    fn attention(&mut self) -> Result<(), String> {
        let g = self.geometry;
        self.slots[Slot::A.index()] = decision_attn::attention_host(
            &self.slots[Slot::Q.index()],
            &self.slots[Slot::K.index()],
            &self.slots[Slot::V.index()],
            self.keys.shared as usize,
            &self.keys.tail_start,
            &self.keys.tail_end,
            g.q_heads,
            g.kv_heads,
            g.head_dim,
        )?;
        Ok(())
    }

    fn swiglu(&mut self) -> Result<(), String> {
        let (gate, up) = {
            let (lo, hi) = self.slots.split_at_mut(Slot::U.index());
            (&mut lo[Slot::G.index()], &hi[0])
        };
        decision_glue::swiglu_host(gate, up);
        Ok(())
    }

    fn readout(&mut self) -> Result<Vec<Vec<f32>>, String> {
        let g = self.geometry;
        let rows = decision_glue::gather_host(&self.slots[Slot::H.index()], &self.readouts, g.hidden);
        let normed = decision_glue::rmsnorm_host(&rows, &self.weights.norms[NormId::Final.index(g.layers)], g.hidden, g.eps);
        let quantized = decision_glue::act_quant_values(&normed, decision_glue::ActQuant::Plain);
        let rows_out = quantized.len() / g.hidden;
        let logits = match &self.weights.head_exl3 {
            Some(h) => h.forward(&quantized, rows_out)?,
            None => decision_glue::linear_host(&quantized, &self.weights.head, g.hidden, g.vocab),
        };
        Ok(logits.chunks_exact(g.vocab).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::mask::PackedMask;
    use super::super::yarn;
    use super::*;
    use crate::families::nemotron_decision::config::YarnRope;
    use gb_cuda::decision_glue::ActQuant;
    use gb_cuda::num::f32_to_bf16;

    /// A small trunk: 2 layers, hidden 32, 4 query heads over 2 KV heads of 32 (so the query width is 128), MLP 64.
    pub fn tiny_geometry() -> Geometry {
        Geometry { layers: 2, hidden: 32, intermediate: 64, q_heads: 4, kv_heads: 2, head_dim: 32, vocab: 48, eps: 1e-5 }
    }

    pub fn tiny_rope() -> YarnRope {
        YarnRope {
            theta: 10_000.0,
            factor: 4.0,
            original_max_position_embeddings: 16,
            beta_fast: 32.0,
            beta_slow: 1.0,
            llama_4_scaling_beta: 0.1,
            mscale: 1.0,
            mscale_all_dim: 1.0,
        }
    }

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }
    }

    /// Weights in the checkpoint's three encodings: the projections of layer 0 FP8, of layer 1 NVFP4 (as quantized
    /// values on their grids), the embedding, the head and the gains bf16. `plain` makes every projection BF16 instead.
    pub fn tiny_weights(g: &Geometry, seed: u64, plain: bool) -> HostWeights {
        let mut next = rng(seed);
        let mut w = HostWeights::new(g);
        w.embedding = (0..g.vocab * g.hidden).map(|_| f32_to_bf16(next() * 0.8)).collect();
        w.head = (0..g.vocab * g.hidden).map(|_| f32_to_bf16(next() * 0.3)).collect();
        for n in w.norms.iter_mut() {
            *n = (0..g.hidden).map(|_| gb_cuda::num::round_bf16(1.0 + next() * 0.2)).collect();
        }
        for layer in 0..g.layers {
            for projection in 0..PROJECTIONS.len() {
                let (output, input) = g.projection_shape(projection);
                let p = if plain {
                    Projection {
                        output,
                        input,
                        weights: (0..output * input).map(|_| f32_to_bf16(next() * 0.15)).collect(),
                        weight_scale: 1.0,
                        act: ActQuant::Plain,
                        exl3: None,
                    }
                } else if layer == 0 {
                    // FP8: E4M3 values, a per-tensor weight scale and a static input scale
                    let weights = (0..output * input).map(|_| f32_to_bf16(decision_glue::e4m3_rne(next() * 40.0))).collect();
                    Projection {
                        output,
                        input,
                        weights,
                        weight_scale: 0.004,
                        act: ActQuant::Fp8 { input_scale: 0.02 },
                        exl3: None,
                    }
                } else {
                    // NVFP4: E2M1 values times an E4M3 block scale, a per-tensor scale and a static input scale
                    let weights = (0..output * input)
                        .map(|i| f32_to_bf16(decision_glue::e2m1_rne(next() * 6.0) * [0.5f32, 1.0, 0.75, 1.25][(i / 16) % 4]))
                        .collect();
                    Projection {
                        output,
                        input,
                        weights,
                        weight_scale: 0.03,
                        act: ActQuant::Nvfp4 { input_scale: 0.01 },
                        exl3: None,
                    }
                };
                w.projections[layer * PROJECTIONS.len() + projection] = Some(p);
            }
        }
        w
    }

    pub fn tiny_ops(seed: u64, plain: bool) -> HostOps {
        let g = tiny_geometry();
        let (cos, sin) = yarn::rope_tables(&tiny_rope(), g.head_dim, 64).unwrap();
        HostOps::new(g, tiny_weights(&g, seed, plain), cos, sin).unwrap()
    }

    /// Run one read through the host forward.
    pub fn run(ops: &mut HostOps, tokens: &[u32], positions: &[i32], keys: &RowKeys, readouts: &[usize]) -> Vec<Vec<f32>> {
        let gains = yarn::query_gains(&tiny_rope(), positions);
        forward(ops, &Read { tokens, positions, gains: &gains, keys, readouts }).unwrap()
    }

    fn full(ops: &mut HostOps, tokens: &[u32]) -> Vec<f32> {
        let positions: Vec<i32> = (0..tokens.len() as i32).collect();
        run(ops, tokens, &positions, &RowKeys::full(tokens.len()), &[tokens.len() - 1]).remove(0)
    }

    #[test]
    fn the_served_geometry_checks_and_prices_a_row() {
        let cfg = crate::families::nemotron_decision::config::tests::reference_config();
        let g = Geometry::of(&cfg);
        g.check().unwrap();
        assert_eq!((g.q_width(), g.kv_width(), g.eps), (4096, 1024, 1e-5));
        assert_eq!(g.projection_shape(DOWN_PROJ), (4096, 14336));
        // five slots of 4096, two of 1024, two of 14336, all fp32, and 14336 fp16 values of staging
        assert_eq!(g.row_bytes(), (5 * 4096 + 2 * 1024 + 2 * 14336) * 4 + 14336 * 2);
        assert_eq!(g.row_bytes(), 233_472);
        assert!(Geometry { head_dim: 48, ..g }.check().unwrap_err().contains("head_dim 48"));
        assert!(Geometry { q_heads: 6, kv_heads: 4, ..g }.check().is_err());
        assert!(Geometry { hidden: 4100, ..g }.check().unwrap_err().contains("hidden_size 4100"));
        tiny_geometry().check().unwrap();
    }

    #[test]
    fn the_forward_is_deterministic_and_finite_in_every_encoding() {
        let tokens: Vec<u32> = vec![3, 17, 5, 40, 22, 9, 31];
        for plain in [false, true] {
            let mut ops = tiny_ops(7, plain);
            let a = full(&mut ops, &tokens);
            assert_eq!(a.len(), 48);
            assert!(a.iter().all(|v| v.is_finite()), "plain {plain}");
            assert!(a.iter().any(|&v| v.abs() > 1e-3), "the logits are not all zero");
            assert_eq!(full(&mut ops, &tokens), a, "the same read gives the same bits");
            assert_eq!(full(&mut tiny_ops(7, plain), &tokens), a);
        }
        assert_ne!(full(&mut tiny_ops(7, false), &tokens), full(&mut tiny_ops(8, false), &tokens), "other weights, other logits");
    }

    #[test]
    fn attention_is_bidirectional_a_later_token_changes_an_earlier_rows_logits() {
        let mut ops = tiny_ops(11, false);
        let read_row0 = |ops: &mut HostOps, tokens: &[u32]| {
            let positions: Vec<i32> = (0..tokens.len() as i32).collect();
            run(ops, tokens, &positions, &RowKeys::full(tokens.len()), &[0]).remove(0)
        };
        let a = read_row0(&mut ops, &[3, 17, 5, 40]);
        let b = read_row0(&mut ops, &[3, 17, 5, 41]);
        assert_ne!(a, b, "row 0 must see the last token: the model is not causal");
    }

    #[test]
    fn the_order_of_the_tokens_matters_through_rope() {
        let mut ops = tiny_ops(13, false);
        assert_ne!(full(&mut ops, &[3, 17, 5, 40]), full(&mut ops, &[17, 3, 5, 40]));
    }

    /// The property the fast layout is built on: packed behind one state, every question gets exactly the logits it
    /// gets packed alone behind that state. Another question in the read changes nothing.
    #[test]
    fn a_packed_question_reads_the_state_and_itself_only() {
        let mut ops = tiny_ops(17, false);
        let state: Vec<u32> = vec![3, 17, 5, 40, 22];
        let (qa, qb, qc): (Vec<u32>, Vec<u32>, Vec<u32>) = (vec![9, 31, 2], vec![44, 7, 12, 30], vec![6, 1]);
        let packed = |ops: &mut HostOps, tails: &[&Vec<u32>]| {
            let layout: Vec<usize> = std::iter::once(state.len()).chain(tails.iter().map(|t| t.len())).collect();
            let m = PackedMask::new(layout).unwrap();
            let tokens: Vec<u32> = state.iter().chain(tails.iter().flat_map(|t| t.iter())).copied().collect();
            let positions: Vec<i32> = m.positions.iter().map(|&p| p as i32).collect();
            run(ops, &tokens, &positions, &m.row_keys(), &m.readout_positions)
        };
        let all = packed(&mut ops, &[&qa, &qb, &qc]);
        assert_eq!(all.len(), 3);
        for (i, tail) in [&qa, &qb, &qc].into_iter().enumerate() {
            assert_eq!(packed(&mut ops, &[tail])[0], all[i], "question {i} packed alone");
        }
        // and in another order
        let swapped = packed(&mut ops, &[&qc, &qa]);
        assert_eq!((&swapped[0], &swapped[1]), (&all[2], &all[0]));
        // a question does read the state: another state, other logits
        let mut other = state.clone();
        other[1] = 18;
        let layout = vec![other.len(), qa.len()];
        let m = PackedMask::new(layout).unwrap();
        let tokens: Vec<u32> = other.iter().chain(qa.iter()).copied().collect();
        let positions: Vec<i32> = m.positions.iter().map(|&p| p as i32).collect();
        assert_ne!(run(&mut ops, &tokens, &positions, &m.row_keys(), &m.readout_positions)[0], all[0]);
    }

    /// The two layouts are different functions: in the accurate read the state rows see the question, in the packed
    /// read they do not, so one question's logits differ between them (the model card says so of the real model).
    #[test]
    fn the_packed_layout_is_not_the_accurate_layout() {
        let mut ops = tiny_ops(19, false);
        let state: Vec<u32> = vec![3, 17, 5, 40, 22];
        let question: Vec<u32> = vec![9, 31, 2];
        let tokens: Vec<u32> = state.iter().chain(&question).copied().collect();
        let accurate = full(&mut ops, &tokens);
        let m = PackedMask::new(vec![state.len(), question.len()]).unwrap();
        let positions: Vec<i32> = m.positions.iter().map(|&p| p as i32).collect();
        // one question: the packed positions are 0..rows, as in the accurate read; only the mask differs
        assert_eq!(positions, (0..tokens.len() as i32).collect::<Vec<_>>());
        let fast = run(&mut ops, &tokens, &positions, &m.row_keys(), &m.readout_positions).remove(0);
        assert_ne!(fast, accurate);
    }

    /// One layer, written out with nothing but the definitions: f64 softmax attention over all rows, the quantizer's
    /// own value function, `x @ W^T`. The shared program must give the same hidden state.
    #[test]
    fn one_layer_matches_the_definition_written_out_longhand() {
        let g = Geometry { layers: 1, ..tiny_geometry() };
        let w = tiny_weights(&g, 23, false);
        let (cos, sin) = yarn::rope_tables(&tiny_rope(), g.head_dim, 64).unwrap();
        let mut ops = HostOps::new(g, w.clone(), cos.clone(), sin.clone()).unwrap();
        let tokens: Vec<u32> = vec![3, 17, 5, 40, 22];
        let rows = tokens.len();
        let positions: Vec<i32> = (0..rows as i32).collect();
        let gains = vec![1.0f32; rows];
        let logits = forward(
            &mut ops,
            &Read { tokens: &tokens, positions: &positions, gains: &gains, keys: &RowKeys::full(rows), readouts: &[rows - 1] },
        )
        .unwrap();

        let f = |b: u16| gb_cuda::num::bf16_to_f32(b) as f64;
        let rms = |x: &[f64], gain: &[f32]| -> Vec<f64> {
            x.chunks(g.hidden)
                .flat_map(|r| {
                    let inv = 1.0 / (r.iter().map(|v| v * v).sum::<f64>() / g.hidden as f64 + 1e-5f32 as f64).sqrt();
                    r.iter().zip(gain).map(move |(v, &w)| v * inv * w as f64).collect::<Vec<_>>()
                })
                .collect()
        };
        let project = |x: &[f64], p: &Projection| -> Vec<f64> {
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let q = decision_glue::act_quant_values(&x32, p.act);
            q.chunks(p.input)
                .flat_map(|xr| {
                    p.weights
                        .chunks(p.input)
                        .map(|wr| xr.iter().zip(wr).map(|(&a, &b)| a as f64 * f(b)).sum::<f64>() * p.out_scale() as f64)
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let proj = |i: usize| w.projections[i].as_ref().unwrap();
        let mut h: Vec<f64> = tokens
            .iter()
            .flat_map(|&t| (0..g.hidden).map(move |c| (t as usize, c)))
            .map(|(t, c)| f(w.embedding[t * g.hidden + c]))
            .collect();
        let x = rms(&h, &w.norms[0]);
        let (mut q, mut k, v) = (project(&x, proj(Q_PROJ)), project(&x, proj(K_PROJ)), project(&x, proj(V_PROJ)));
        let half = g.head_dim / 2;
        let rotate = |t: &mut [f64], heads: usize| {
            for r in 0..rows {
                for hd in 0..heads {
                    let at = (r * heads + hd) * g.head_dim;
                    for j in 0..half {
                        let (c, s) = (cos[r * half + j] as f64, sin[r * half + j] as f64);
                        let (a, b) = (t[at + j], t[at + j + half]);
                        t[at + j] = a * c - b * s;
                        t[at + j + half] = b * c + a * s;
                    }
                }
            }
        };
        rotate(&mut q, g.q_heads);
        rotate(&mut k, g.kv_heads);
        let mut a = vec![0.0f64; rows * g.q_width()];
        for r in 0..rows {
            for hd in 0..g.q_heads {
                let kv = hd / (g.q_heads / g.kv_heads);
                let s: Vec<f64> = (0..rows)
                    .map(|key| {
                        (0..g.head_dim)
                            .map(|d| q[(r * g.q_heads + hd) * g.head_dim + d] * k[(key * g.kv_heads + kv) * g.head_dim + d])
                            .sum::<f64>()
                            / (g.head_dim as f64).sqrt()
                    })
                    .collect();
                let peak = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - peak).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..g.head_dim {
                    a[(r * g.q_heads + hd) * g.head_dim + d] =
                        (0..rows).map(|key| e[key] * v[(key * g.kv_heads + kv) * g.head_dim + d]).sum::<f64>() / z;
                }
            }
        }
        for (h, y) in h.iter_mut().zip(project(&a, proj(O_PROJ))) {
            *h += y;
        }
        let x = rms(&h, &w.norms[1]);
        let (gate, up) = (project(&x, proj(GATE_PROJ)), project(&x, proj(UP_PROJ)));
        let act: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        for (h, y) in h.iter_mut().zip(project(&act, proj(DOWN_PROJ))) {
            *h += y;
        }
        // the hidden state the program left in H
        for (i, (&got, &want)) in ops.slot(Slot::H).iter().zip(&h).enumerate() {
            assert!((got as f64 - want).abs() <= 2e-4 * (1.0 + want.abs()), "hidden {i}: {got} vs {want}");
        }
        // and the head on the last row
        let last = rms(&h[(rows - 1) * g.hidden..], &w.norms[2]);
        for (t, &got) in logits[0].iter().enumerate() {
            let want: f64 = (0..g.hidden).map(|c| last[c] * f(w.head[t * g.hidden + c])).sum();
            assert!((got as f64 - want).abs() <= 2e-3 * (1.0 + want.abs()), "logit {t}: {got} vs {want}");
        }
    }

    /// The loader on a real file: a checkpoint written in the published layout (FP8 projections with their two scalar
    /// scales, NVFP4 projections as packed E2M1 codes with E4M3 block scales and two scalar scales, BF16 embedding, head
    /// and gains) is checked, read and decoded back to exactly the weights it was written from, and the forward over
    /// the loaded weights gives the bits of the forward over the originals.
    #[test]
    fn a_checkpoint_file_in_the_published_layout_loads_to_the_weights_it_holds() {
        use crate::families::nemotron_decision::config::tests::reference_config;
        use crate::families::nemotron_decision::config::{MixedQuantization, NemotronDecisionConfig, QuantizedProjection};
        use crate::families::nemotron_decision::weights::{self, Checkpoint, Encoding};

        let g = tiny_geometry();
        let original = tiny_weights(&g, 31, false);
        let value = |bits: u16| gb_cuda::num::bf16_to_f32(bits);
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let bf16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|b| b.to_le_bytes()).collect() };
        tensors.push((weights::EMBEDDING.into(), "BF16", vec![g.vocab, g.hidden], bf16(&original.embedding)));
        tensors.push((weights::HEAD.into(), "BF16", vec![g.vocab, g.hidden], bf16(&original.head)));
        let gain = |which: NormId| -> Vec<u8> {
            original.norms[which.index(g.layers)].iter().flat_map(|&v| gb_cuda::num::f32_to_bf16(v).to_le_bytes()).collect()
        };
        tensors.push((NormId::Final.tensor(), "BF16", vec![g.hidden], gain(NormId::Final)));
        let mut quantized = std::collections::BTreeMap::new();
        for layer in 0..g.layers {
            for which in [NormId::Input(layer), NormId::PostAttention(layer)] {
                tensors.push((which.tensor(), "BF16", vec![g.hidden], gain(which)));
            }
            for (index, name) in PROJECTIONS.iter().enumerate() {
                let p = original.projections[layer * PROJECTIONS.len() + index].as_ref().unwrap();
                let base = format!("model.layers.{layer}.{name}");
                let scalar = |v: f32| v.to_le_bytes().to_vec();
                match p.act {
                    ActQuant::Fp8 { input_scale } => {
                        let codes: Vec<u8> = p.weights.iter().map(|&b| gb_cuda::fp8_linear::e4m3_from_f32(value(b))).collect();
                        tensors.push((format!("{base}.weight"), "F8_E4M3", vec![p.output, p.input], codes));
                        tensors.push((format!("{base}.weight_scale"), "F32", vec![], scalar(p.weight_scale)));
                        tensors.push((format!("{base}.input_scale"), "F32", vec![], scalar(input_scale)));
                        quantized.insert(base, QuantizedProjection::Fp8);
                    }
                    ActQuant::Nvfp4 { input_scale } => {
                        // the block scale of block b is the one `tiny_weights` multiplied by; a code is the E2M1 value over it
                        let scale_of = |block: usize| [0.5f32, 1.0, 0.75, 1.25][block % 4];
                        let nibble = |v: f32| {
                            (0u8..16)
                                .find(|&n| gb_cuda::fp4_linear::e2m1_to_f32(n).to_bits() == v.to_bits())
                                .expect("an E2M1 value")
                        };
                        let mut codes = Vec::with_capacity(p.weights.len() / 2);
                        for (pair, w) in p.weights.chunks_exact(2).enumerate() {
                            let s = scale_of(pair / 8);
                            codes.push(nibble(value(w[0]) / s) | (nibble(value(w[1]) / s) << 4));
                        }
                        let scales: Vec<u8> =
                            (0..p.weights.len() / 16).map(|b| gb_cuda::fp8_linear::e4m3_from_f32(scale_of(b))).collect();
                        tensors.push((format!("{base}.weight"), "U8", vec![p.output, p.input / 2], codes));
                        tensors.push((format!("{base}.weight_scale"), "F8_E4M3", vec![p.output, p.input / 16], scales));
                        tensors.push((format!("{base}.weight_scale_2"), "F32", vec![], scalar(p.weight_scale)));
                        tensors.push((format!("{base}.input_scale"), "F32", vec![], scalar(input_scale)));
                        quantized.insert(base, QuantizedProjection::Nvfp4 { group_size: 16 });
                    }
                    ActQuant::Plain => unreachable!("tiny_weights(plain = false) quantizes every projection"),
                }
            }
        }
        // one safetensors file: the header's length, the header, the data
        let (mut entries, mut data) = (Vec::new(), Vec::new());
        for (name, dtype, shape, bytes) in &tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
                dims.join(","),
                data.len()
            ));
        }
        let mut header = format!("{{\"__metadata__\":{{\"format\":\"pt\"}},{}}}", entries.join(","));
        while header.len() % 8 != 0 {
            header.push(' ');
        }
        let dir = std::env::temp_dir().join(format!("rexl3-nemotron-decision-checkpoint-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();

        let cfg = NemotronDecisionConfig {
            hidden: g.hidden,
            layers: g.layers,
            intermediate: g.intermediate,
            heads: g.q_heads,
            kv_heads: g.kv_heads,
            head_dim: g.head_dim,
            vocab: g.vocab,
            quantization: Some(MixedQuantization {
                quant_method: "modelopt".into(),
                quant_algo: "MIXED_PRECISION".into(),
                layers: quantized,
                ignore: vec![],
            }),
            ..reference_config()
        };
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(ck.tensors.len(), tensors.len());
        let plan = weights::plan_weights(&cfg, &ck).unwrap();
        assert_eq!(plan.counts(), (7, 7, 0), "layer 0 is FP8, layer 1 NVFP4");
        assert_eq!(
            (plan.projection(0, Q_PROJ).encoding, plan.projection(1, DOWN_PROJ).encoding),
            (Encoding::Fp8, Encoding::Nvfp4)
        );
        let mut loaded = HostWeights::new(&g);
        weights::load_weights(&cfg, &ck, &plan, &mut HostSink { geometry: &g, weights: &mut loaded }).unwrap();
        loaded.check(&g).unwrap();
        assert_eq!(loaded.embedding, original.embedding);
        assert_eq!(loaded.head, original.head);
        assert_eq!(loaded.norms, original.norms);
        assert_eq!(
            loaded.projections, original.projections,
            "every projection: its exact weights, its scale and its activation quantizer"
        );

        // and the forward over what was loaded is the forward over what was written
        let (cos, sin) = yarn::rope_tables(&tiny_rope(), g.head_dim, 64).unwrap();
        let mut from_file = HostOps::new(g, loaded, cos.clone(), sin.clone()).unwrap();
        let mut from_memory = HostOps::new(g, original, cos, sin).unwrap();
        let tokens: Vec<u32> = vec![3, 17, 5, 40, 22, 9];
        assert_eq!(full(&mut from_file, &tokens), full(&mut from_memory, &tokens));

        // a file that is not the layout is refused before anything is loaded: here, one scale short
        let mut broken = ck.clone();
        broken.tensors.remove("model.layers.1.mlp.up_proj.weight_scale_2");
        assert!(weights::plan_weights(&cfg, &broken).unwrap_err().contains("model.layers.1.mlp.up_proj.weight_scale_2: missing"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn malformed_reads_are_refused_before_any_operation() {
        let mut ops = tiny_ops(29, false);
        let keys = RowKeys::full(3);
        let ok = Read { tokens: &[1, 2, 3], positions: &[0, 1, 2], gains: &[1.0; 3], keys: &keys, readouts: &[2] };
        forward(&mut ops, &ok).unwrap();
        let e = |r: Read<'_>, ops: &mut HostOps| forward(ops, &r).unwrap_err();
        assert!(e(Read { tokens: &[1, 2, 48], ..ok }, &mut ops).contains("outside the vocabulary"));
        assert!(e(Read { positions: &[0, 1, 64], ..ok }, &mut ops).contains("RoPE tables"));
        assert!(e(Read { positions: &[0, 1], ..ok }, &mut ops).contains("3 rows"));
        assert!(e(Read { readouts: &[3], ..ok }, &mut ops).contains("readout rows"));
        assert!(e(Read { readouts: &[], ..ok }, &mut ops).contains("readout rows"));
        assert!(e(Read { gains: &[1.0, f32::NAN, 1.0], ..ok }, &mut ops).contains("gain"));
        assert!(e(Read { tokens: &[], positions: &[], gains: &[], ..ok }, &mut ops).contains("empty"));
        // weights that do not match the geometry are refused when the operations are built
        let g = tiny_geometry();
        let mut w = tiny_weights(&g, 1, false);
        w.projections[3] = None;
        let (cos, sin) = yarn::rope_tables(&tiny_rope(), g.head_dim, 8).unwrap();
        assert!(HostOps::new(g, w, cos, sin).err().unwrap().contains("self_attn.o_proj: not loaded"));
    }
}
