//! Streamed vision-linear weights: EXL3 (1 to 8 bits, the `gb_exl3` checkpoint layout) and dense BF16 or F16, decoded one tensor at a time
//! into fp16.
//!
//! Why this exists. The MiniCPM-V vision loader decoded every EXL3 group to dense float64 up front and held them until the load returned:
//! 549.6 M values x 8 bytes = 4.40 GB of host RAM at peak. Here each linear is decoded and handed to the caller before the next one is read,
//! so the host peak is one tensor's raw form, one 128-column float64 strip ([`gb_exl3::decode_strip`]) and one fp16 output buffer, however
//! many linears the tower has.
//!
//! Exactness. [`gb_exl3::decode_strip`] is the same arithmetic in the same order as [`gb_exl3::decode_weight`] for its columns, and the fp16
//! conversion is per element. So a streamed linear has the bits of decoding the whole matrix and converting it. The tests check that on
//! every bit width, and check the peak on a stream of 170 linears.
//!
//! Layout. A decoded linear is the checkpoint's `[out, in]` matrix (`y = x W^T`), row-major fp16, the transpose of the EXL3 `[in, out]`
//! decode. Dense tensors are already in that layout.

use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::{Bits, Codebook};

use crate::error::ModelError;

/// The largest finite fp16 value. A decoded or converted magnitude above it becomes infinite, so the loader refuses the tensor.
pub const FP16_MAX: f32 = 65504.0;

/// The two 16-bit float formats a dense vision linear ships in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfDtype {
    Bf16,
    F16,
}

impl HalfDtype {
    /// The safetensors dtype name, `"BF16"` or `"F16"`; any other dtype is `None`.
    pub fn from_safetensors(name: &str) -> Option<Self> {
        match name {
            "BF16" => Some(HalfDtype::Bf16),
            "F16" => Some(HalfDtype::F16),
            _ => None,
        }
    }

    /// One value as f32 (exact for both formats).
    pub fn to_f32(self, h: u16) -> f32 {
        match self {
            HalfDtype::Bf16 => f32::from_bits((h as u32) << 16),
            HalfDtype::F16 => gb_exl3::f16::f16_to_f64(h) as f32,
        }
    }

    /// One value as fp16 bits, rounded to nearest even. A BF16 value outside fp16's range becomes infinite here, and the streamer refuses it.
    pub fn to_f16(self, h: u16) -> u16 {
        match self {
            HalfDtype::Bf16 => gb_exl3::f16::f64_to_f16(self.to_f32(h) as f64),
            HalfDtype::F16 => h,
        }
    }
}

/// What the fp16 conversion of a stream did, over every tensor converted so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConvertReport {
    pub tensors: usize,
    pub elements: u64,
    /// Elements whose magnitude exceeds fp16's largest finite value. Any of them refuses its tensor.
    pub overflow: u64,
    /// Non-zero elements that became fp16 zero (below half of the smallest subnormal).
    pub flushed_to_zero: u64,
    /// Elements that became fp16 subnormals (below 2^-14 in magnitude: reduced precision).
    pub subnormal: u64,
    /// The largest magnitude seen.
    pub max_abs: f32,
}

impl ConvertReport {
    fn begin_tensor(&mut self, elements: usize) {
        self.tensors += 1;
        self.elements += elements as u64;
    }

    fn value(&mut self, v: f32) {
        let a = v.abs();
        if a > self.max_abs {
            self.max_abs = a;
        }
        if a > FP16_MAX {
            self.overflow += 1;
        } else if a != 0.0 && a < 5.960_464_5e-8 * 0.5 {
            self.flushed_to_zero += 1;
        } else if a != 0.0 && a < 6.103_515_6e-5 {
            self.subnormal += 1;
        }
    }
}

/// One EXL3 linear as the checkpoint stores it: the trellis, the input and output sign-scale vectors and the codebook.
#[derive(Clone, Debug, PartialEq)]
pub struct Exl3Tensor {
    pub bits: Bits,
    pub codebook: Codebook,
    /// Trellis tiles along the input (K) and output (N) sizes: the padded sizes are `16 kt` and `16 nt`, multiples of 128.
    pub kt: usize,
    pub nt: usize,
    /// int16 `[kt, nt, 16 * bits]`, row-major.
    pub trellis: Vec<i16>,
    /// `suh` (length `16 kt`) and `svh` (length `16 nt`), as f64.
    pub suh: Vec<f64>,
    pub svh: Vec<f64>,
}

impl From<LoadedGroup> for Exl3Tensor {
    /// A group as `gb_exl3::checkpoint::Checkpoint::load_group` reads it. The group's bias, if any, is the caller's: it is not decoded here.
    fn from(g: LoadedGroup) -> Self {
        Exl3Tensor {
            bits: g.group.bits,
            codebook: g.group.codebook,
            kt: g.kt,
            nt: g.nt,
            trellis: g.trellis,
            suh: g.suh,
            svh: g.svh,
        }
    }
}

/// One vision linear in its checkpoint form, before decoding. `out` and `inp` are the active sizes of the logical `[out, in]` weight.
#[derive(Clone, Debug, PartialEq)]
pub enum RawLinear {
    Exl3 { name: String, out: usize, inp: usize, tensor: Exl3Tensor },
    Dense { name: String, out: usize, inp: usize, dtype: HalfDtype, bits: Vec<u16> },
}

impl RawLinear {
    pub fn name(&self) -> &str {
        match self {
            RawLinear::Exl3 { name, .. } | RawLinear::Dense { name, .. } => name,
        }
    }

    /// The active `(out, in)` shape.
    pub fn shape(&self) -> (usize, usize) {
        match self {
            RawLinear::Exl3 { out, inp, .. } | RawLinear::Dense { out, inp, .. } => (*out, *inp),
        }
    }
}

/// A decoded linear: the fp16 bits of its `[out, inp]` weight, row-major, borrowed from the streamer until the next decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedLinear<'a> {
    pub name: &'a str,
    pub out: usize,
    pub inp: usize,
    pub fp16: &'a [u16],
}

/// Decodes linears into one reusable fp16 buffer, with the codebook tables built once per codebook.
#[derive(Debug, Default)]
pub struct VisionWeightStreamer {
    tables: Vec<(Codebook, Vec<u16>)>,
    out: Vec<u16>,
    report: ConvertReport,
}

impl VisionWeightStreamer {
    pub fn new() -> Self {
        Self::default()
    }

    /// What the conversions so far did.
    pub fn report(&self) -> &ConvertReport {
        &self.report
    }

    /// Bytes the streamer keeps between linears: the output buffer and the codebook tables. A decode adds one raw linear and one strip.
    pub fn held_bytes(&self) -> usize {
        self.out.capacity() * 2 + self.tables.iter().map(|(_, t)| t.len() * 2).sum::<usize>()
    }

    /// Decode one linear. The result borrows the output buffer, which the next decode reuses.
    pub fn decode<'a>(&'a mut self, raw: &'a RawLinear) -> Result<DecodedLinear<'a>, ModelError> {
        let name = raw.name();
        let (out, inp) = raw.shape();
        match raw {
            RawLinear::Exl3 { tensor, .. } => self.decode_exl3(name, out, inp, tensor)?,
            RawLinear::Dense { dtype, bits, .. } => self.decode_dense(name, out, inp, *dtype, bits)?,
        }
        Ok(DecodedLinear { name, out, inp, fp16: &self.out })
    }

    fn table_index(&mut self, codebook: Codebook) -> usize {
        if let Some(i) = self.tables.iter().position(|(c, _)| *c == codebook) {
            return i;
        }
        self.tables.push((codebook, gb_exl3::codebook(codebook)));
        self.tables.len() - 1
    }

    fn decode_exl3(&mut self, name: &str, out: usize, inp: usize, t: &Exl3Tensor) -> Result<(), ModelError> {
        let (kp, np) = (16 * t.kt, 16 * t.nt);
        let fits = out >= 1
            && inp >= 1
            && kp % 128 == 0
            && np % 128 == 0
            && out <= np
            && inp <= kp
            && t.trellis.len() == t.kt * t.nt * t.bits.tile_words()
            && t.suh.len() == kp
            && t.svh.len() == np;
        if !fits {
            return Err(ModelError::Config(format!(
                "{name}: EXL3 linear [out {out}, in {inp}] does not fit its trellis ({} int16 words for [{} x {} x {}]) and scales (suh {}, svh {}) of padded sizes [in {kp}, out {np}] (multiples of 128)",
                t.trellis.len(),
                t.kt,
                t.nt,
                t.bits.tile_words(),
                t.suh.len(),
                t.svh.len()
            )));
        }
        let idx = self.table_index(t.codebook);
        let table = self.tables[idx].1.as_slice();
        let before = self.report.overflow;
        self.out.clear();
        self.out.resize(out * inp, 0);
        self.report.begin_tensor(out * inp);
        for strip in 0..np / 128 {
            let n0 = strip * 128;
            if n0 >= out {
                break;
            }
            // the strip's 128 output columns of the effective weight, [in, 128] (`gb_exl3`'s `decode_strip`, bit for bit its columns)
            let w = gb_exl3::decode_strip(&t.trellis, t.kt, t.nt, t.bits, table, &t.suh, &t.svh, strip);
            for c in 0..128.min(out - n0) {
                for k in 0..inp {
                    let v = w[k * 128 + c];
                    self.report.value(v as f32);
                    // the checkpoint's [out, in] layout: row n, column k
                    self.out[(n0 + c) * inp + k] = gb_exl3::f16::f64_to_f16(v);
                }
            }
        }
        self.refuse_overflow(name, before)
    }

    fn decode_dense(&mut self, name: &str, out: usize, inp: usize, dtype: HalfDtype, bits: &[u16]) -> Result<(), ModelError> {
        if out == 0 || inp == 0 || bits.len() != out * inp {
            return Err(ModelError::Config(format!("{name}: {} halfwords for a [{out}, {inp}] {dtype:?} tensor", bits.len())));
        }
        let before = self.report.overflow;
        self.out.clear();
        self.report.begin_tensor(out * inp);
        for &h in bits {
            self.report.value(dtype.to_f32(h));
            self.out.push(dtype.to_f16(h));
        }
        self.refuse_overflow(name, before)
    }

    fn refuse_overflow(&self, name: &str, before: u64) -> Result<(), ModelError> {
        let n = self.report.overflow - before;
        if n == 0 {
            return Ok(());
        }
        Err(ModelError::Config(format!(
            "{name}: {n} values beyond fp16's range (|x| > {FP16_MAX}); they would load as infinity, so the tensor is refused"
        )))
    }
}

/// Decode a lazy sequence of linears through `streamer`, handing each one to `consume` before the next raw linear is read. Each raw
/// linear is dropped at the end of its turn, so the host holds one at a time. Returns the streamer's report.
pub fn stream_linears<I, F>(streamer: &mut VisionWeightStreamer, linears: I, mut consume: F) -> Result<ConvertReport, ModelError>
where
    I: IntoIterator<Item = Result<RawLinear, ModelError>>,
    F: FnMut(DecodedLinear<'_>) -> Result<(), ModelError>,
{
    for raw in linears {
        let raw = raw?;
        let view = streamer.decode(&raw)?;
        consume(view)?;
    }
    Ok(streamer.report().clone())
}
