//! The routed experts of one MoE layer: from the source shards and a capture folder to pack files and a report.
//!
//! **Input statistics.** A MoE layer of this model has five distinct inputs ([`Stat`]); the routed experts use three
//! of them. They are read by name from a capture folder in the layout `rexl3-quant capture` writes
//! (`hessians.safetensors` with one F32 `[k, k]` tensor per name, `capture.json` with the row counts and the layer's
//! routing counts), so whichever teacher produced the folder, the conversion is the same.
//!
//! **Output.** One EXL3 group per expert and projection, under the names the engine's MoE families already bind:
//! `model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.{suh,svh,trellis,mul1}`, written in runs of
//! experts per file, plus `layers-{L}-experts.json`: what was encoded from which statistic, every expert's row count,
//! and the SHA-256 of each file.
//!
//! **Cold experts.** An expert with fewer rows than the floor is never encoded from its own statistic silently: the
//! job either stops ([`ColdPolicy::Refuse`]) or uses the layer's pooled statistic and says so per expert.

use super::coverage::{ColdPolicy, Coverage};
use super::experts::{check_layer, read_expert, Linear};
use super::roles::{Geometry, TILE};
use crate::pack::{write_safetensors, Part};
use crate::source::Source;
use gb_exl3::Bits;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// The inputs of a MoE layer's linears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stat {
    /// the layer's full-width input: the latent down projection, the shared expert's gate and up, the router
    Full,
    /// the latent the routed experts read: every routed expert's gate and up
    LatentIn,
    /// expert E's own activation: its down projection
    ExpertAct(usize),
    /// every routed expert's activations together: the stand-in for a cold expert's own
    ExpertActPooled,
    /// the combined latent output of the routed experts: the latent up projection
    LatentOut,
    /// the shared expert's activation: its down projection
    SharedAct,
}

impl Stat {
    /// The statistic's name in a capture folder.
    pub fn name(&self) -> String {
        match self {
            Stat::Full => "full".into(),
            Stat::LatentIn => "latent_in".into(),
            Stat::ExpertAct(e) => format!("expert_act.{e}"),
            Stat::ExpertActPooled => "expert_act.pooled".into(),
            Stat::LatentOut => "latent_out".into(),
            Stat::SharedAct => "shared_act".into(),
        }
    }

    /// The input width this statistic must have.
    pub fn width(&self, g: &Geometry) -> usize {
        match self {
            Stat::Full => g.hidden,
            Stat::LatentIn | Stat::LatentOut => g.latent,
            Stat::ExpertAct(_) | Stat::ExpertActPooled | Stat::SharedAct => g.expert_inter,
        }
    }
}

/// The sum of `x^T x` over `rows` input rows, `[k, k]` row-major.
pub struct InputStat {
    pub k: usize,
    pub rows: u64,
    pub h_sum: Vec<f32>,
}

#[derive(Debug)]
pub enum LayerError {
    Io(io::Error),
    /// the source or the job does not fit the model's geometry
    Shape(String),
    /// a statistic is missing or malformed
    Stat(String),
    /// experts under the floor, with the policy set to refuse
    Cold {
        layer: usize,
        floor: u64,
        experts: Vec<usize>,
    },
    /// the encoder refused a tensor
    Encode {
        key: String,
        reason: String,
    },
}

impl fmt::Display for LayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayerError::Io(e) => write!(f, "{e}"),
            LayerError::Shape(m) | LayerError::Stat(m) => write!(f, "{m}"),
            LayerError::Cold { layer, floor, experts } => write!(
                f,
                "layer {layer}: {} expert(s) have fewer than {floor} calibration rows (first: {:?}); add calibration rows or choose the pooled policy",
                experts.len(),
                &experts[..experts.len().min(8)]
            ),
            LayerError::Encode { key, reason } => write!(f, "{key}: {reason}"),
        }
    }
}

impl std::error::Error for LayerError {}

impl From<io::Error> for LayerError {
    fn from(e: io::Error) -> Self {
        LayerError::Io(e)
    }
}

/// Where a layer's input statistics come from.
pub trait StatSource {
    fn stat(&self, stat: Stat, g: &Geometry) -> Result<InputStat, LayerError>;
    /// Rows routed to each expert.
    fn routing(&self) -> Result<Vec<u64>, LayerError>;
}

/// A capture folder: `hessians.safetensors` and `capture.json`.
pub struct CaptureDir {
    dir: PathBuf,
    h: Source,
    info: Value,
}

impl CaptureDir {
    pub fn open(dir: &Path) -> Result<CaptureDir, LayerError> {
        let h = Source::open(&dir.join("hessians.safetensors"))?;
        let text = std::fs::read_to_string(dir.join("capture.json"))?;
        let info = serde_json::from_str(&text).map_err(|e| LayerError::Stat(format!("{}: capture.json: {e}", dir.display())))?;
        Ok(CaptureDir { dir: dir.to_path_buf(), h, info })
    }
}

impl StatSource for CaptureDir {
    fn stat(&self, stat: Stat, g: &Geometry) -> Result<InputStat, LayerError> {
        let (name, k) = (stat.name(), stat.width(g));
        let miss = |what: &str| LayerError::Stat(format!("{}: statistic `{name}`: {what}", self.dir.display()));
        match self.h.shape(&name) {
            Some(s) if s == [k, k] => {}
            Some(s) => return Err(miss(&format!("is {s:?}, expected [{k}, {k}]"))),
            None => return Err(miss("not in hessians.safetensors")),
        }
        let rows = self.info["qmaps"][&name]["count"].as_u64().ok_or_else(|| miss("no row count in capture.json"))?;
        let h_sum = self.h.f32(&name)?;
        if let Some(i) = h_sum.iter().position(|v| !v.is_finite()) {
            return Err(miss(&format!("element {i} is not finite")));
        }
        Ok(InputStat { k, rows, h_sum })
    }

    fn routing(&self) -> Result<Vec<u64>, LayerError> {
        let a = self.info["routing_counts"]
            .as_array()
            .ok_or_else(|| LayerError::Stat(format!("{}: capture.json has no routing_counts", self.dir.display())))?;
        a.iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| LayerError::Stat(format!("{}: a routing count is not a number", self.dir.display())))
            })
            .collect()
    }
}

/// The stored parts of one quantized linear.
pub struct Encoded {
    pub bits: Bits,
    /// fp16 bits, `[k]`
    pub suh: Vec<u16>,
    /// fp16 bits, `[n]`
    pub svh: Vec<u16>,
    /// `[k / 16, n / 16, 16 * bits]`
    pub trellis: Vec<i16>,
    /// the encoder's own error figure for this tensor, when it has one
    pub proxy_err: Option<f64>,
}

/// What turns a weight and its input statistic into stored parts. The device core ([`CoreEncoder`]) is the production
/// implementation; tests supply a host stand-in.
pub trait Encoder {
    /// The per-statistic state shared by every tensor fed that input.
    type Prepared;
    fn prepare(&mut self, label: &str, stat: &InputStat) -> Result<Self::Prepared, String>;
    fn encode(&mut self, prep: &Self::Prepared, key: &str, w: &Linear) -> Result<Encoded, String>;
    /// The settings that decide the output (width, seed, options), for the report.
    fn describe(&self) -> Value;
    /// Sets the width the following encodes use. An encoder with a fixed width refuses.
    fn set_bits(&mut self, bits: f64) -> Result<(), String> {
        Err(format!("this encoder has a fixed width (asked for {bits})"))
    }
}

/// The quantizer's device core at one width. Needs a GPU: a stub build returns an error from `prepare`.
pub struct CoreEncoder {
    pub gpu: crate::core::dev::Gpu,
    pub opts: crate::core::Options,
    pub seed: u64,
}

impl Encoder for CoreEncoder {
    type Prepared = crate::core::Prepared;

    fn prepare(&mut self, label: &str, stat: &InputStat) -> Result<Self::Prepared, String> {
        let su = crate::core::signs_named(self.seed, &format!("su:{label}"), stat.k);
        crate::core::prepare(&self.gpu, Some(&stat.h_sum), stat.k, stat.rows, &su, &self.opts).map_err(|e| e.to_string())
    }

    fn encode(&mut self, prep: &Self::Prepared, key: &str, w: &Linear) -> Result<Encoded, String> {
        let sv = crate::core::signs_named(self.seed, &format!("sv:{key}"), w.n);
        let t = crate::core::Tensor { weight: &w.w, k: w.k, n: w.n, out_sensitivity: None };
        let r = crate::core::quantize(&mut self.gpu, prep, &t, &sv, &self.opts).map_err(|e| e.to_string())?;
        let bits = self.opts.bits().map_err(|e| e.to_string())?;
        Ok(Encoded { bits, suh: r.suh, svh: r.svh, trellis: r.trellis, proxy_err: Some(r.proxy_err) })
    }

    fn describe(&self) -> Value {
        json!({"encoder": "core", "bits": self.opts.k, "seed": self.seed, "energy_order": self.opts.energy_order,
               "refit": self.opts.refit, "refit_guard": self.opts.refit_guard})
    }

    fn set_bits(&mut self, bits: f64) -> Result<(), String> {
        if crate::core::bits_of(bits).is_none() {
            return Err(format!("unsupported width {bits}"));
        }
        self.opts.k = bits;
        Ok(())
    }
}

/// One layer's job.
pub struct LayerJob<'a> {
    pub source: &'a Source,
    pub geometry: &'a Geometry,
    pub layer: usize,
    /// experts with fewer rows than this are cold
    pub floor: u64,
    pub policy: ColdPolicy,
    /// experts per output file (at least 1)
    pub experts_per_file: usize,
    pub out_dir: &'a Path,
    /// recorded in every file's metadata and in the report (the source checkpoint's revision)
    pub source_revision: &'a str,
}

/// The pack prefix of expert `e` of `layer`.
pub fn expert_prefix(layer: usize, e: usize) -> String {
    format!("model.layers.{layer}.mlp.experts.{e}.")
}

/// The name of the file holding experts `e0..e1` of `layer`.
pub fn file_name(layer: usize, e0: usize, e1: usize) -> String {
    format!("layers-{layer:02}-experts-{e0:03}-{:03}.safetensors", e1 - 1)
}

pub(super) fn parts_of(key: &str, w: &Linear, enc: &Encoded) -> Result<[Part; 4], LayerError> {
    let words = (w.k / 16) * (w.n / 16) * enc.bits.tile_words();
    if enc.suh.len() != w.k || enc.svh.len() != w.n || enc.trellis.len() != words {
        return Err(LayerError::Encode {
            key: key.to_string(),
            reason: format!(
                "the encoder returned {} / {} / {} values for a {} x {} linear",
                enc.suh.len(),
                enc.svh.len(),
                enc.trellis.len(),
                w.k,
                w.n
            ),
        });
    }
    Ok([
        Part::f16(format!("{key}.suh"), vec![w.k], &enc.suh),
        Part::f16(format!("{key}.svh"), vec![w.n], &enc.svh),
        Part::i16(format!("{key}.trellis"), vec![w.k / 16, w.n / 16, enc.bits.tile_words()], &enc.trellis),
        Part::i32_scalar(format!("{key}.mul1"), crate::core::MUL1_MARKER),
    ])
}

pub(super) fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    io::copy(&mut f, &mut h)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Converts the routed experts of one layer and writes its files and report. Returns the report.
pub fn convert_experts<E: Encoder>(job: &LayerJob, stats: &dyn StatSource, enc: &mut E) -> Result<Value, LayerError> {
    let (g, layer) = (job.geometry, job.layer);
    if job.experts_per_file == 0 {
        return Err(LayerError::Shape("experts_per_file must be at least 1".into()));
    }
    for (what, d) in [("latent", g.latent), ("expert intermediate", g.expert_inter)] {
        if d % TILE != 0 {
            return Err(LayerError::Shape(format!(
                "the {what} width {d} is not a multiple of {TILE}: the format cannot hold these experts"
            )));
        }
    }
    check_layer(job.source, layer, g)?;
    let coverage = Coverage::new(stats.routing()?, g.experts).map_err(LayerError::Stat)?;
    let cold = coverage.cold(job.floor);
    if !cold.is_empty() && job.policy == ColdPolicy::Refuse {
        return Err(LayerError::Cold { layer, floor: job.floor, experts: cold });
    }
    std::fs::create_dir_all(job.out_dir)?;
    let stem = format!("model.layers.{layer}.mlp.experts");
    let encode_err = |key: &str| {
        let key = key.to_string();
        move |reason: String| LayerError::Encode { key, reason }
    };
    let latent_in = stats.stat(Stat::LatentIn, g)?;
    let prep_in = enc.prepare(&format!("{stem}/{}", Stat::LatentIn.name()), &latent_in).map_err(encode_err(&stem))?;
    drop(latent_in);
    // the pooled statistic is prepared once, and only when a cold expert needs it
    let mut prep_pooled: Option<E::Prepared> = None;
    let mut meta = Map::new();
    meta.insert("format".into(), json!("rexl3-quant hy_v4_flash routed experts"));
    meta.insert("source_revision".into(), json!(job.source_revision));
    meta.insert("layer".into(), json!(layer.to_string()));
    let (mut files, mut experts) = (Vec::new(), Vec::new());
    let mut e0 = 0usize;
    while e0 < g.experts {
        let e1 = (e0 + job.experts_per_file).min(g.experts);
        let mut parts: Vec<Part> = Vec::with_capacity((e1 - e0) * 12);
        for e in e0..e1 {
            let x = read_expert(job.source, layer, e, g)?;
            let p = expert_prefix(layer, e);
            let is_cold = cold.binary_search(&e).is_ok();
            let (gate_key, up_key, down_key) = (format!("{p}gate_proj"), format!("{p}up_proj"), format!("{p}down_proj"));
            let gate = enc.encode(&prep_in, &gate_key, &x.gate).map_err(encode_err(&gate_key))?;
            let up = enc.encode(&prep_in, &up_key, &x.up).map_err(encode_err(&up_key))?;
            let down = if is_cold {
                if prep_pooled.is_none() {
                    let s = stats.stat(Stat::ExpertActPooled, g)?;
                    prep_pooled =
                        Some(enc.prepare(&format!("{stem}/{}", Stat::ExpertActPooled.name()), &s).map_err(encode_err(&stem))?);
                }
                match &prep_pooled {
                    Some(pp) => enc.encode(pp, &down_key, &x.down).map_err(encode_err(&down_key))?,
                    // set in the branch above
                    None => return Err(LayerError::Stat(format!("layer {layer}: the pooled statistic was not prepared"))),
                }
            } else {
                let s = stats.stat(Stat::ExpertAct(e), g)?;
                let own = enc.prepare(&format!("{stem}/{}", Stat::ExpertAct(e).name()), &s).map_err(encode_err(&down_key))?;
                enc.encode(&own, &down_key, &x.down).map_err(encode_err(&down_key))?
            };
            experts.push(json!({
                "expert": e, "rows": coverage.rows[e], "down_statistic": if is_cold { Stat::ExpertActPooled.name() } else { Stat::ExpertAct(e).name() },
                "proxy_err": {"gate": gate.proxy_err, "up": up.proxy_err, "down": down.proxy_err},
            }));
            parts.extend(parts_of(&gate_key, &x.gate, &gate)?);
            parts.extend(parts_of(&up_key, &x.up, &up)?);
            parts.extend(parts_of(&down_key, &x.down, &down)?);
        }
        let name = file_name(layer, e0, e1);
        let path = job.out_dir.join(&name);
        let mut m = meta.clone();
        m.insert("experts".into(), json!(format!("{e0}-{}", e1 - 1)));
        write_safetensors(&path, &parts, Some(m))?;
        files.push(json!({"file": name, "experts": [e0, e1 - 1], "bytes": std::fs::metadata(&path)?.len(), "sha256": sha256_file(&path)?}));
        e0 = e1;
    }
    let report = json!({
        "model_type": "hy_v4_flash", "layer": layer, "source_revision": job.source_revision, "encoder": enc.describe(),
        "gate_up_statistic": Stat::LatentIn.name(), "cold_policy": match job.policy { ColdPolicy::Refuse => "refuse", ColdPolicy::Pooled => "pooled" },
        "coverage": coverage.report(job.floor), "files": files, "experts": experts,
    });
    let text = serde_json::to_string_pretty(&report).map_err(|e| LayerError::Io(io::Error::other(e)))?;
    std::fs::write(job.out_dir.join(format!("layers-{layer:02}-experts.json")), text + "\n")?;
    Ok(report)
}
