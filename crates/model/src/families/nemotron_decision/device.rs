//! The forward's operations on the device: [`CudaOps`], the kernel-launching twin of `trunk::HostOps`.
//!
//! Each operation is the kernel whose host twin `HostOps` calls, on device buffers with the same names
//! (`trunk::Slot`): `gb_cuda::decision_glue` for the embedding, RMSNorm, the activation quantizer, the output scale, the
//! residual add, SwiGLU and the readout gather; `gb_cuda::decision_rope` and `gb_cuda::decision_attn`; and
//! `gb_cuda::bf16_linear::forward` (`csrc/dsv4_bf16.cu`, the tensor-core GEMM other families already serve with) for
//! every projection and the head.
//!
//! **This file has not run on a device.** It compiles into the CPU stub build, where every allocation fails and so no
//! launch can be reached; its kernels are new or newly used at these shapes. That is why the family's device components
//! stay outside `family::BUILT_COMPONENTS`: the GB10 gate (`tools/swarm_decision/README.md`) is what moves them.
//!
//! # Memory
//!
//! The weights are bf16 on the device, 15.8 GiB. A read's activations are the nine fp32 slots and one fp16 staging
//! buffer, `trunk::Geometry::row_bytes` (233,472 bytes) a row, allocated once for the longest read the plan admits
//! ([`CudaOps::reserve`]) and reused: nothing is allocated per request but the readout's logits when a read has more
//! readouts than any before it.

use super::mask::RowKeys;
use super::trunk::{Geometry, Read, Slot, TrunkOps};
use super::weights::{HostExl3, NormId, Projection, WeightSink, PROJECTIONS};
use gb_cuda::decision_glue::{self, ActQuant};
use gb_cuda::exl3_linear::{prefill_scratch_bytes, Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::{bf16_linear, decision_attn, decision_rope, CudaError, DevBuf, Stream};

/// Rows one GEMM launch carries: the launcher takes fewer than 65,536, and a row's bits do not depend on the rows beside
/// it, so a longer read is cut into launches of this many.
pub const GEMM_ROWS: usize = 32_768;

/// One projection or the head on the device: dense bf16 for the ModelOpt/BF16 checkpoint, or the repository's EXL3
/// kernels for a pack.
enum DeviceLinear {
    Dense { weights: DevBuf, output: usize, input: usize },
    Exl3(Exl3Weights),
}

impl DeviceLinear {
    /// `(output, input)`.
    fn shape(&self) -> (usize, usize) {
        match self {
            DeviceLinear::Dense { output, input, .. } => (*output, *input),
            DeviceLinear::Exl3(w) => (w.n, w.k),
        }
    }
}

struct DeviceProjection {
    linear: DeviceLinear,
    act: ActQuant,
    out_scale: f32,
}

/// Rows of one pinned-prefill EXL3 chunk. The kernel is row-invariant, so chunking a long read is not a change of
/// function; the bound caps the transient reconstructed-weight and fp32-output scratch of the widest projection.
pub const EXL3_PREFILL_ROWS: usize = 4096;

/// Reads of at most this many rows run the EXL3 decode kernel (in 128-row chunks); longer reads the pinned prefill.
/// The decode kernel scans the trellis once per chunk (~bits/16 bytes a weight, 0.5 at 4bpw); the prefill reads the
/// trellis once, writes the fp16 reconstruction and reads it back for the GEMM (~4.5 bytes a weight at 4bpw), so the
/// traffic break-even of a 4bpw linear sits near 9 chunks — 1152 rows — before either kernel's compute-bound end.
pub const DECODE_CROSSOVER_ROWS: usize = 1024;

fn cuda(what: &str) -> impl Fn(CudaError) -> String + '_ {
    move |e| format!("nemotron_decision: {what}: {e}")
}

/// The device half of the loader: every tensor is uploaded as it arrives and its host copy dropped.
pub struct DeviceWeights {
    geometry: Geometry,
    embedding: Option<DevBuf>,
    head: Option<DeviceLinear>,
    norms: Vec<Option<DevBuf>>,
    projections: Vec<Option<DeviceProjection>>,
    bytes: u64,
}

impl DeviceWeights {
    pub fn new(geometry: Geometry) -> Self {
        Self {
            geometry,
            embedding: None,
            head: None,
            norms: (0..2 * geometry.layers + 1).map(|_| None).collect(),
            projections: (0..geometry.layers * PROJECTIONS.len()).map(|_| None).collect(),
            bytes: 0,
        }
    }

    /// Bytes uploaded so far.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn upload<T: Copy>(&mut self, what: &str, values: &[T]) -> Result<DevBuf, String> {
        let buf = DevBuf::from_slice(values).map_err(cuda(what))?;
        self.bytes += std::mem::size_of_val(values) as u64;
        Ok(buf)
    }

    fn table(&mut self, what: &str, values: Vec<u16>) -> Result<DevBuf, String> {
        let want = self.geometry.vocab * self.geometry.hidden;
        if values.len() != want {
            return Err(format!("nemotron_decision: {what} holds {} values, not {want}", values.len()));
        }
        self.upload(what, &values)
    }

    /// Upload one host-read EXL3 group as the device kernel's trellis and fp16 scales. The host copy is dropped by the
    /// caller when this returns; `bytes` is the resident device footprint, not the host representation's.
    fn upload_exl3(&mut self, name: &str, x: &HostExl3) -> Result<DeviceLinear, String> {
        let (n, k) = x.shape();
        let group = gb_exl3::checkpoint::Group {
            prefix: name.into(),
            bits: x.bits,
            codebook: x.codebook,
            k,
            n,
            in_scales: "suh",
            out_scales: "svh",
            bias: false,
            files: Vec::new(),
            bytes: 0,
        };
        let trellis = DevBuf::from_slice(&x.trellis).map_err(cuda(name))?;
        let suh: Vec<u16> = x.suh.iter().map(|&v| gb_exl3::f16::f64_to_f16(v)).collect();
        let svh: Vec<u16> = x.svh.iter().map(|&v| gb_exl3::f16::f64_to_f16(v)).collect();
        let suh = DevBuf::from_slice(&suh).map_err(cuda(name))?;
        let svh = DevBuf::from_slice(&svh).map_err(cuda(name))?;
        self.bytes += (trellis.bytes() + suh.bytes() + svh.bytes()) as u64;
        let w = Exl3Weights::from_parts(&group, trellis, suh, svh, None).map_err(cuda(name))?;
        Ok(DeviceLinear::Exl3(w))
    }
}

impl WeightSink for DeviceWeights {
    fn embedding(&mut self, table: Vec<u16>) -> Result<(), String> {
        self.embedding = Some(self.table("the embedding", table)?);
        Ok(())
    }

    fn head(&mut self, weights: Vec<u16>) -> Result<(), String> {
        let weights = self.table("the head", weights)?;
        self.head = Some(DeviceLinear::Dense { weights, output: self.geometry.vocab, input: self.geometry.hidden });
        Ok(())
    }

    fn head_exl3(&mut self, weights: HostExl3) -> Result<(), String> {
        if weights.shape() != (self.geometry.vocab, self.geometry.hidden) {
            return Err(format!(
                "nemotron_decision: the head is EXL3 {:?}, not [{}, {}]",
                weights.shape(),
                self.geometry.vocab,
                self.geometry.hidden
            ));
        }
        self.head = Some(self.upload_exl3("lm_head", &weights)?);
        Ok(())
    }

    fn norm(&mut self, which: NormId, gain: Vec<f32>) -> Result<(), String> {
        if gain.len() != self.geometry.hidden {
            return Err(format!(
                "nemotron_decision: {} holds {} values, not {}",
                which.tensor(),
                gain.len(),
                self.geometry.hidden
            ));
        }
        let at = which.index(self.geometry.layers);
        self.norms[at] = Some(self.upload(&which.tensor(), &gain)?);
        Ok(())
    }

    fn projection(&mut self, layer: usize, projection: usize, p: Projection) -> Result<(), String> {
        let name = format!("model.layers.{layer}.{}", PROJECTIONS[projection]);
        let (output, input) = self.geometry.projection_shape(projection);
        if (p.output, p.input) != (output, input) {
            return Err(format!("nemotron_decision: {name} is [{}, {}], not [{output}, {input}]", p.output, p.input));
        }
        let linear = match (&p.exl3, p.weights.len()) {
            (Some(x), 0) => {
                if x.shape() != (output, input) {
                    return Err(format!("nemotron_decision: {name} is EXL3 {:?}, not [{output}, {input}]", x.shape()));
                }
                self.upload_exl3(&name, x)?
            }
            (None, len) if len == output * input => {
                // the tensor-core GEMM's tiles: 64 inputs, 32 outputs
                if input % 64 != 0 || output % 32 != 0 {
                    return Err(format!(
                        "nemotron_decision: {name} [{output}, {input}] is not a shape the tensor-core GEMM tiles"
                    ));
                }
                DeviceLinear::Dense { weights: self.upload(&name, &p.weights)?, output, input }
            }
            (Some(_), _) => return Err(format!("nemotron_decision: {name} carries both dense and EXL3 weights")),
            (None, len) => return Err(format!("nemotron_decision: {name} holds {len} weights, not {}", output * input)),
        };
        self.projections[layer * PROJECTIONS.len() + projection] =
            Some(DeviceProjection { linear, act: p.act, out_scale: p.out_scale() });
        Ok(())
    }
}

/// The forward's operations as kernel launches on one stream.
pub struct CudaOps {
    geometry: Geometry,
    st: Stream,
    embedding: DevBuf,
    head: DeviceLinear,
    norms: Vec<DevBuf>,
    projections: Vec<DeviceProjection>,
    cos: DevBuf,
    sin: DevBuf,
    table_rows: usize,
    weight_bytes: u64,
    /// Rows the slots hold.
    capacity: usize,
    slots: Vec<DevBuf>,
    /// fp16 `[capacity, widest projection input]`: the quantized operand of the GEMM in flight.
    stage: DevBuf,
    /// EXL3 prefill/decode scratch, empty for a dense checkpoint.
    exl3_scratch: DevBuf,
    ids: DevBuf,
    positions: DevBuf,
    gains: DevBuf,
    tail_start: DevBuf,
    tail_end: DevBuf,
    /// The readout's buffers, for `readout_capacity` rows: gathered hidden rows, their norm, the logits.
    readout_capacity: usize,
    picked: DevBuf,
    picked_normed: DevBuf,
    logits: DevBuf,
    readout_ids: DevBuf,
    // the read in flight
    rows: usize,
    shared: usize,
    readouts: usize,
    /// A CUDA error after which the device's state is not to be trusted.
    poisoned: bool,
}

impl CudaOps {
    /// Take the uploaded weights and the RoPE tables (`yarn::rope_tables`, `[table_rows][head_dim / 2]` each).
    pub fn new(weights: DeviceWeights, cos: &[f32], sin: &[f32]) -> Result<Self, String> {
        let geometry = weights.geometry;
        geometry.check()?;
        if (geometry.q_heads, geometry.kv_heads, geometry.head_dim)
            != (decision_attn::Q_HEADS, decision_attn::KV_HEADS, decision_attn::HEAD_DIM)
        {
            return Err(format!(
                "nemotron_decision: the attention and RoPE kernels are built for {} heads over {} KV heads of {}, not {} over {} of {}",
                decision_attn::Q_HEADS,
                decision_attn::KV_HEADS,
                decision_attn::HEAD_DIM,
                geometry.q_heads,
                geometry.kv_heads,
                geometry.head_dim
            ));
        }
        if geometry.hidden % 64 != 0 || geometry.vocab % 32 != 0 {
            return Err(format!(
                "nemotron_decision: the head [{}, {}] is not a shape the tensor-core GEMM tiles",
                geometry.vocab, geometry.hidden
            ));
        }
        let half = geometry.head_dim / 2;
        if cos.is_empty() || cos.len() != sin.len() || cos.len() % half != 0 {
            return Err("nemotron_decision: the RoPE tables are not [positions][head_dim / 2]".into());
        }
        let mut weight_bytes = weights.bytes;
        let missing = |what: &str| format!("nemotron_decision: {what} was not loaded");
        let embedding = weights.embedding.ok_or_else(|| missing("the embedding"))?;
        let head = weights.head.ok_or_else(|| missing("the head"))?;
        let norms = weights
            .norms
            .into_iter()
            .enumerate()
            .map(|(i, n)| n.ok_or_else(|| missing(&format!("RMSNorm gain {i}"))))
            .collect::<Result<Vec<_>, _>>()?;
        let projections = weights
            .projections
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                p.ok_or_else(|| missing(&format!("layer {} {}", i / PROJECTIONS.len(), PROJECTIONS[i % PROJECTIONS.len()])))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let st = Stream::new().map_err(cuda("the stream"))?;
        let cos_dev = DevBuf::from_slice(cos).map_err(cuda("the RoPE cos table"))?;
        let sin_dev = DevBuf::from_slice(sin).map_err(cuda("the RoPE sin table"))?;
        weight_bytes += 2 * std::mem::size_of_val(cos) as u64;
        let empty = || DevBuf::zeroed(16).map_err(cuda("an empty buffer"));
        let mut ops = Self {
            geometry,
            st,
            embedding,
            head,
            norms,
            projections,
            cos: cos_dev,
            sin: sin_dev,
            table_rows: cos.len() / half,
            weight_bytes,
            capacity: 0,
            slots: Vec::new(),
            stage: empty()?,
            exl3_scratch: empty()?,
            ids: empty()?,
            positions: empty()?,
            gains: empty()?,
            tail_start: empty()?,
            tail_end: empty()?,
            readout_capacity: 0,
            picked: empty()?,
            picked_normed: empty()?,
            logits: empty()?,
            readout_ids: empty()?,
            rows: 0,
            shared: 0,
            readouts: 0,
            poisoned: false,
        };
        for _ in Slot::ALL {
            ops.slots.push(empty()?);
        }
        Ok(ops)
    }

    /// Bytes of weights and tables on the device.
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn table_rows(&self) -> usize {
        self.table_rows
    }

    /// Rows the activation buffers hold now.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Allocate the activation buffers of a read of `rows` rows (and keep them): the boot calls this with the longest
    /// read the plan admits, so a request never waits for, or fails in, an allocation of them.
    pub fn reserve(&mut self, rows: usize) -> Result<(), String> {
        if rows <= self.capacity {
            return Ok(());
        }
        let g = self.geometry;
        let widest = g.hidden.max(g.q_width()).max(g.intermediate);
        let alloc = |bytes: usize, what: &str| DevBuf::zeroed(bytes.max(16)).map_err(cuda(what));
        // drop the old buffers before the new ones are asked for
        self.capacity = 0;
        for slot in Slot::ALL {
            self.slots[slot.index()] = alloc(16, "an activation slot")?;
        }
        for slot in Slot::ALL {
            self.slots[slot.index()] = alloc(rows * g.width(slot) * 4, "an activation slot")?;
        }
        self.stage = alloc(rows * widest * 2, "the quantized-activation staging buffer")?;
        self.ids = alloc(rows * 4, "the token ids")?;
        self.positions = alloc(rows * 4, "the positions")?;
        self.gains = alloc(rows * 4, "the query gains")?;
        self.tail_start = alloc(rows * 4, "the key ranges")?;
        self.tail_end = alloc(rows * 4, "the key ranges")?;
        // the EXL3 scratch covers the bigger of what either path of any EXL3 linear can ask for at this capacity:
        // the pinned prefill's chunk reconstruction and fp32 output, or the decode kernel's 128-row workspace
        let mut need = 0usize;
        let mut scan = |w: &Exl3Weights| {
            need = need.max(w.workspace_bytes(MAX_DECODE_ROWS));
            if rows > DECODE_CROSSOVER_ROWS {
                need = need.max(prefill_scratch_bytes(rows.min(EXL3_PREFILL_ROWS), w.k, w.n));
            }
        };
        for p in &self.projections {
            if let DeviceLinear::Exl3(w) = &p.linear {
                scan(w);
            }
        }
        // the head's readout always takes the decode kernel (a reconstruction of its width would dwarf the readout
        // GEMM), so only its decode workspace shapes the scratch — not the pinned prefill's
        if let DeviceLinear::Exl3(w) = &self.head {
            need = need.max(w.workspace_bytes(MAX_DECODE_ROWS));
        }
        // a block-backed view, not a plain allocation: the prefill path cuts its W_q reconstruction out of the
        // scratch with `subview`, which only a view into a block supports
        self.exl3_scratch = DevBuf::zeroed_view(need.max(16)).map_err(cuda("the EXL3 scratch"))?;
        self.capacity = rows;
        Ok(())
    }

    fn reserve_readouts(&mut self, n: usize) -> Result<(), String> {
        if n <= self.readout_capacity {
            return Ok(());
        }
        let g = self.geometry;
        let alloc = |bytes: usize, what: &str| DevBuf::zeroed(bytes.max(16)).map_err(cuda(what));
        self.readout_capacity = 0;
        self.logits = alloc(16, "the readout logits")?;
        self.picked = alloc(n * g.hidden * 4, "the readout rows")?;
        self.picked_normed = alloc(n * g.hidden * 4, "the readout rows")?;
        self.readout_ids = alloc(n * 4, "the readout row indices")?;
        self.logits = alloc(n * g.vocab * 4, "the readout logits")?;
        self.readout_capacity = n;
        Ok(())
    }

    /// Record a CUDA error: a fatal one poisons the device for every later call.
    fn fail(&mut self, what: &str, e: CudaError) -> String {
        if e.is_fatal() {
            self.poisoned = true;
        }
        format!("nemotron_decision: {what}: {e}")
    }

    /// `dst = quantize(src) @ W^T` as fp32, before the output scale. The quantizer runs once into the staging buffer
    /// (its rounding is row-invariant), then the GEMM in row chunks: [`GEMM_ROWS`] of the dense tensor-core kernel, or
    /// the EXL3 kernels — the pinned-prefill reconstruct-and-GEMM in chunks of [`EXL3_PREFILL_ROWS`] when `prefill` is
    /// set and the read is long, the decode kernel in chunks of [`MAX_DECODE_ROWS`] otherwise (the head's readout,
    /// whose EXL3 reconstruction would be a GiB of scratch for one small GEMM, always takes the decode path).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        st: &Stream,
        stage: &mut DevBuf,
        scratch: &mut DevBuf,
        src: &DevBuf,
        linear: &DeviceLinear,
        dst: &mut DevBuf,
        rows: usize,
        act: ActQuant,
        prefill: bool,
    ) -> Result<(), CudaError> {
        let (output, input) = linear.shape();
        decision_glue::act_quant(src, stage, rows, input, act, st)?;
        match linear {
            DeviceLinear::Dense { weights, .. } => {
                let mut done = 0usize;
                while done < rows {
                    let m = (rows - done).min(GEMM_ROWS);
                    let x = stage.slice(done * input * 2, m * input * 2);
                    let mut y = dst.slice(done * output * 4, m * output * 4);
                    bf16_linear::forward(&x, weights, &mut y, m, input, output, true, st)?;
                    done += m;
                }
            }
            DeviceLinear::Exl3(w) => {
                let chunk = if prefill && rows > DECODE_CROSSOVER_ROWS { EXL3_PREFILL_ROWS } else { MAX_DECODE_ROWS };
                let mut done = 0usize;
                while done < rows {
                    let m = (rows - done).min(chunk);
                    let x = stage.slice(done * input * 2, m * input * 2);
                    let mut y = dst.slice(done * output * 4, m * output * 4);
                    if chunk == EXL3_PREFILL_ROWS {
                        w.forward_prefill_pinned_any_io(&x, &mut y, m, Dtype::F16, Dtype::F32, scratch, st)?;
                    } else {
                        w.forward_any(&x, &mut y, m, Dtype::F16, Dtype::F32, scratch, st)?;
                    }
                    done += m;
                }
            }
        }
        Ok(())
    }

    /// Borrow two distinct slots, the first shared and the second mutable.
    fn pair(slots: &mut [DevBuf], src: Slot, dst: Slot) -> (&DevBuf, &mut DevBuf) {
        assert_ne!(src, dst, "an operation reads and writes distinct slots");
        let (s, d) = (src.index(), dst.index());
        if s < d {
            let (lo, hi) = slots.split_at_mut(d);
            (&lo[s], &mut hi[0])
        } else {
            let (lo, hi) = slots.split_at_mut(s);
            (&hi[0], &mut lo[d])
        }
    }
}

impl TrunkOps for CudaOps {
    fn geometry(&self) -> Geometry {
        self.geometry
    }

    fn poisoned(&self) -> bool {
        self.poisoned
    }

    fn begin(&mut self, read: &Read<'_>) -> Result<(), String> {
        if self.poisoned {
            return Err("nemotron_decision: the device failed earlier; no read can run".into());
        }
        read.check(&self.geometry, self.table_rows)?;
        let rows = read.rows();
        self.reserve(rows)?;
        self.reserve_readouts(read.readouts.len())?;
        let RowKeys { shared, tail_start, tail_end } = read.keys;
        decision_attn::check_ranges(rows, *shared as usize, tail_start, tail_end)?;
        let readout_ids: Vec<u32> = read.readouts.iter().map(|&r| r as u32).collect();
        let up = (|| -> Result<(), CudaError> {
            self.ids.upload(read.tokens)?;
            self.positions.upload(read.positions)?;
            self.gains.upload(read.gains)?;
            self.tail_start.upload(tail_start)?;
            self.tail_end.upload(tail_end)?;
            self.readout_ids.upload(&readout_ids)
        })();
        up.map_err(|e| self.fail("uploading a read", e))?;
        self.rows = rows;
        self.shared = *shared as usize;
        self.readouts = read.readouts.len();
        Ok(())
    }

    fn embed(&mut self) -> Result<(), String> {
        let g = self.geometry;
        decision_glue::embed(&self.embedding, &self.ids, &mut self.slots[Slot::H.index()], self.rows, g.hidden, g.vocab, &self.st)
            .map_err(|e| self.fail("the embedding gather", e))
    }

    fn norm(&mut self, which: NormId, src: Slot, dst: Slot) -> Result<(), String> {
        let g = self.geometry;
        let gain = &self.norms[which.index(g.layers)];
        let (x, out) = Self::pair(&mut self.slots, src, dst);
        decision_glue::rmsnorm(x, gain, out, self.rows, g.hidden, g.eps, &self.st).map_err(|e| self.fail("RMSNorm", e))
    }

    fn project(&mut self, layer: usize, projection: usize, src: Slot, dst: Slot) -> Result<(), String> {
        let rows = self.rows;
        let st = &self.st;
        let stage = &mut self.stage;
        let scratch = &mut self.exl3_scratch;
        let p = &self.projections[layer * PROJECTIONS.len() + projection];
        let output = p.linear.shape().0;
        let out_scale = p.out_scale;
        let act = p.act;
        let (x, y) = Self::pair(&mut self.slots, src, dst);
        let run = Self::gemm(st, stage, scratch, x, &p.linear, y, rows, act, true)
            .and_then(|()| decision_glue::scale(y, rows * output, out_scale, st));
        run.map_err(|e| self.fail(PROJECTIONS[projection], e))
    }

    fn project_into_residual(&mut self, layer: usize, projection: usize, src: Slot) -> Result<(), String> {
        let rows = self.rows;
        let st = &self.st;
        let stage = &mut self.stage;
        let scratch = &mut self.exl3_scratch;
        let p = &self.projections[layer * PROJECTIONS.len() + projection];
        let output = p.linear.shape().0;
        let out_scale = p.out_scale;
        let act = p.act;
        let linear = &p.linear;
        let run = {
            let (x, y) = Self::pair(&mut self.slots, src, Slot::Y);
            Self::gemm(st, stage, scratch, x, linear, y, rows, act, true)
        }
        .and_then(|()| {
            let (y, h) = Self::pair(&mut self.slots, Slot::Y, Slot::H);
            decision_glue::axpy(h, y, rows * output, out_scale, st)
        });
        run.map_err(|e| self.fail(PROJECTIONS[projection], e))
    }

    fn rope(&mut self) -> Result<(), String> {
        let (lo, hi) = self.slots.split_at_mut(Slot::K.index());
        decision_rope::rope(
            &mut lo[Slot::Q.index()],
            &mut hi[0],
            &self.positions,
            &self.gains,
            &self.cos,
            &self.sin,
            self.rows,
            self.table_rows,
            &self.st,
        )
        .map_err(|e| self.fail("RoPE", e))
    }

    fn attention(&mut self) -> Result<(), String> {
        // Q, K, V are slots 2, 3, 4 and A is slot 5
        let (lo, hi) = self.slots.split_at_mut(Slot::A.index());
        decision_attn::attention(
            &lo[Slot::Q.index()],
            &lo[Slot::K.index()],
            &lo[Slot::V.index()],
            &self.tail_start,
            &self.tail_end,
            &mut hi[0],
            self.rows,
            self.shared,
            &self.st,
        )
        .map_err(|e| self.fail("attention", e))
    }

    fn swiglu(&mut self) -> Result<(), String> {
        let n = self.rows * self.geometry.intermediate;
        let (u, gate) = Self::pair(&mut self.slots, Slot::U, Slot::G);
        decision_glue::swiglu(gate, u, n, &self.st).map_err(|e| self.fail("SwiGLU", e))
    }

    fn readout(&mut self) -> Result<Vec<Vec<f32>>, String> {
        let g = self.geometry;
        let n = self.readouts;
        let run = (|| -> Result<Vec<f32>, CudaError> {
            decision_glue::gather(
                &self.slots[Slot::H.index()],
                &self.readout_ids,
                &mut self.picked,
                self.rows,
                n,
                g.hidden,
                &self.st,
            )?;
            decision_glue::rmsnorm(
                &self.picked,
                &self.norms[NormId::Final.index(g.layers)],
                &mut self.picked_normed,
                n,
                g.hidden,
                g.eps,
                &self.st,
            )?;
            let st = &self.st;
            let head = &self.head;
            let stage = &mut self.stage;
            let scratch = &mut self.exl3_scratch;
            Self::gemm(st, stage, scratch, &self.picked_normed, head, &mut self.logits, n, ActQuant::Plain, false)?;
            self.st.sync()?;
            let mut host = vec![0.0f32; n * g.vocab];
            self.logits.download(&mut host)?;
            Ok(host)
        })();
        let host = run.map_err(|e| self.fail("the readout", e))?;
        Ok(host.chunks_exact(g.vocab).map(<[f32]>::to_vec).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gemm_launch_stays_under_the_launchers_row_limit() {
        // `bf16_linear::forward` refuses 65,536 rows and more; the widest read is 131,072 rows
        assert!(GEMM_ROWS <= 65_535);
        assert_eq!(131_072usize.div_ceil(GEMM_ROWS), 4);
    }

    #[test]
    fn a_build_without_a_device_refuses_the_first_upload_by_name() {
        if gb_cuda::device_available() {
            return;
        }
        let g =
            Geometry { layers: 1, hidden: 64, intermediate: 64, q_heads: 32, kv_heads: 8, head_dim: 128, vocab: 32, eps: 1e-5 };
        let mut w = DeviceWeights::new(g);
        let e = w.embedding(vec![0u16; 32 * 64]).unwrap_err();
        assert!(e.contains("the embedding") && e.contains("CUDA error"), "{e}");
        assert!(w.embedding(vec![0u16; 5]).unwrap_err().contains("holds 5 values"));
        assert_eq!(w.bytes(), 0);
    }

    #[test]
    fn the_slot_pair_borrow_takes_either_order() {
        // the index arithmetic only: stand-in buffers cannot be allocated without a device
        for (src, dst) in [
            (Slot::H, Slot::X),
            (Slot::X, Slot::Q),
            (Slot::G, Slot::Y),
            (Slot::U, Slot::G),
            (Slot::Y, Slot::H),
            (Slot::A, Slot::Y),
        ] {
            assert_ne!(src.index(), dst.index());
            assert!(src.index() < Slot::ALL.len() && dst.index() < Slot::ALL.len());
        }
        assert_eq!((Slot::Q.index(), Slot::K.index(), Slot::V.index(), Slot::A.index()), (2, 3, 4, 5));
        assert_eq!((Slot::G.index(), Slot::U.index()), (7, 8));
    }
}
