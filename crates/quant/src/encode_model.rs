//! The whole-model encode stage (`rexl3-quant encode`): every linear an allocation gives a width, from the source checkpoint,
//! the inventory (`crate::inventory`) and a capture folder (`crate::capture_folder`), into a layout-neutral parts store that
//! the pack writer reads. Nothing here knows a model family: a linear is found by its inventory key, its weight by the
//! inventory's source (a tensor of its own, or a run of rows of a stacked expert tensor), and its input statistic by the
//! capture's `readers`, whichever route made the capture.
//!
//! **The parts store** (`OUT/`):
//! - `parts/<key>.safetensors`: the linear's four stored parts (`<key>.trellis`, `.suh`, `.svh`, `.mul1`), at the inventory's
//!   padded shape;
//! - `parts/<key>.json` (schema [`PART_SCHEMA`]): its width, shape, where its weight and its statistic came from, the encoder's
//!   error figure, the seconds it took, the SHA-256 of the safetensors file and the [`Plan::fingerprint`] it was made under;
//! - `encode.json` (schema [`MANIFEST_SCHEMA`]): the inputs (the source headers', the inventory's, the allocation's and the
//!   capture's identities), the settings, and when the run finishes, what was encoded, resumed and kept, with the seconds per
//!   shape and width.
//!
//! **Resumable per tensor.** A part is written to a temporary name and renamed, then its record; a rerun of the same command
//! skips every linear whose record matches the plan and whose file has the recorded SHA-256. A run against an `OUT` made from
//! other inputs is refused by naming what changed.
//!
//! **Statistics.** A linear is encoded against its own qmap's H. One with fewer rows than the floor (default: its input width,
//! the rank a full H needs) is refused unless `--cold pooled` (which uses the sum of the statistics of every routed expert's
//! down projection of the same unit for a routed down projection, and still refuses any other or a pool below the floor) or
//! `--cold shrink` (which shrinks a routed expert's own statistic toward its layer-input prior for gate/up or its unit's
//! pooled expert activations for down, requiring that prior to meet the row floor, and still refuses any other linear). The
//! shrink prior includes the expert's own calibration rows, so those rows count twice; the effect is small. A linear the
//! capture has no statistic for (the head, when the capture covered the decoder layers only) is refused unless
//! `--missing-statistic identity`, which encodes it against the identity (every input weighs the same, the plain weight error).
//! Every record says which statistic it used.
//!
//! **Batched.** The linears of one qmap at one width and one shape share a prepared statistic and go to the encoder together
//! ([`Encoder::encode_batch`]); the device encoder quantizes them one at a time on main (`core::quantize`), and the batched
//! core (`core::quantize_batch`, bit for bit the same outputs) takes this call's place when it lands.

use crate::alloc::{Allocation, Choice};
use crate::inventory::{Inventory, Slice, Unit};
use crate::pack::{write_safetensors, Part};
use crate::source::Source;
use gb_exl3::Bits;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const MANIFEST_SCHEMA: &str = "rexl3.encode.v1";
pub const PART_SCHEMA: &str = "rexl3.encode-part.v1";
/// Both dimensions of a stored linear are zero-padded to multiples of this.
pub const PAD: usize = 128;

/// A weight in quantizer orientation: `k x n` (in x out), row-major fp32, zero-padded to multiples of [`PAD`].
pub struct Weight {
    pub k: usize,
    pub n: usize,
    pub w: Vec<f32>,
}

/// An input statistic: the sum of `x^T x` over `rows` rows (`[k, k]`). A linear without one is given the identity over one
/// row (every input weighs the same); `None` is the core's own uncalibrated fallback, which it refuses today.
pub struct Stat {
    pub k: usize,
    pub rows: u64,
    pub h_sum: Option<Vec<f32>>,
}

/// The stored parts of one linear.
pub struct Encoded {
    pub bits: Bits,
    /// fp16 bits, `[k]`
    pub suh: Vec<u16>,
    /// fp16 bits, `[n]`
    pub svh: Vec<u16>,
    /// `[k / 16, n / 16, 16 x bits]`
    pub trellis: Vec<i16>,
    pub proxy_err: Option<f64>,
}

/// What turns weights and their input statistic into stored parts. [`CoreEncoder`] is the device core; tests use a host
/// stand-in.
pub trait Encoder {
    type Prepared;
    /// The state shared by every linear fed `stat` at `bits`. `label` names the statistic (its input signs' stream).
    fn prepare(&mut self, label: &str, stat: &Stat, bits: f64) -> Result<Self::Prepared, String>;
    /// Linears of one shape that share `prep`, in order: `(key, weight)`.
    fn encode_batch(&mut self, prep: &Self::Prepared, items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String>;
    /// The settings that decide the output, recorded in every part and the manifest.
    fn describe(&self) -> Value;
}

/// The quantizer's device core. Needs a GPU: a build without CUDA returns an error from `prepare`.
pub struct CoreEncoder {
    pub gpu: crate::core::dev::Gpu,
    pub seed: u64,
    /// Diagonal regularisation of the statistic, forwarded to `core::Options` (`--sigma-reg`).
    pub sigma_reg: f64,
    /// Refuse a refit that makes the proxy error worse, forwarded to `core::Options` (`--refit-guard`).
    pub refit_guard: bool,
}

impl CoreEncoder {
    pub fn new(gpu: crate::core::dev::Gpu, seed: u64) -> Self {
        let o = crate::core::Options::new(4.0);
        Self { gpu, seed, sigma_reg: o.sigma_reg, refit_guard: o.refit_guard }
    }

    fn options(&self, bits: f64) -> Result<crate::core::Options, String> {
        if !self.sigma_reg.is_finite() || self.sigma_reg < 0.0 {
            return Err(format!("sigma_reg {} must be finite and non-negative", self.sigma_reg));
        }
        let mut o = crate::core::Options::new(bits);
        o.sigma_reg = self.sigma_reg;
        o.refit_guard = self.refit_guard;
        Ok(o)
    }
}

fn core_description(seed: u64, sigma_reg: f64, refit_guard: bool) -> Value {
    let mut o = crate::core::Options::new(4.0);
    o.sigma_reg = sigma_reg;
    o.refit_guard = refit_guard;
    json!({"encoder": "core", "seed": seed, "energy_order": o.energy_order, "refit": o.refit, "refit_guard": o.refit_guard,
           "sigma_reg": o.sigma_reg})
}

impl Encoder for CoreEncoder {
    type Prepared = crate::core::Prepared;

    fn prepare(&mut self, label: &str, stat: &Stat, bits: f64) -> Result<Self::Prepared, String> {
        let su = crate::core::signs_named(self.seed, &format!("su:{label}"), stat.k);
        let opts = self.options(bits)?;
        crate::core::prepare(&self.gpu, stat.h_sum.as_deref(), stat.k, stat.rows, &su, &opts).map_err(|e| e.to_string())
    }

    fn encode_batch(&mut self, prep: &Self::Prepared, items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
        let opts = self.options(bits)?;
        let b = opts.bits().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(items.len());
        // one at a time: `core::quantize_batch` (same outputs, one batched rounding pass per shape) replaces this loop
        for (key, w) in items {
            let sv = crate::core::signs_named(self.seed, &format!("sv:{key}"), w.n);
            let t = crate::core::Tensor { weight: &w.w, k: w.k, n: w.n, out_sensitivity: None };
            let r = crate::core::quantize(&mut self.gpu, prep, &t, &sv, &opts).map_err(|e| e.to_string())?;
            out.push(Encoded { bits: b, suh: r.suh, svh: r.svh, trellis: r.trellis, proxy_err: Some(r.proxy_err) });
        }
        Ok(out)
    }

    fn describe(&self) -> Value {
        core_description(self.seed, self.sigma_reg, self.refit_guard)
    }
}

/// What to do with a linear whose statistic has fewer rows than the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cold {
    Refuse,
    /// a routed expert's down projection takes its unit's pooled statistic; any other linear is still refused
    Pooled,
    /// a routed expert's statistic shrinks toward its layer-input (gate/up) or pooled-activation (down) prior when that prior
    /// meets the row floor; any other linear is still refused
    Shrink,
}

/// What to do with a linear the capture has no statistic for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Missing {
    Refuse,
    /// encode without a statistic
    Identity,
}

/// The settings of a run that are not its inputs.
#[derive(Clone, Debug)]
pub struct Settings {
    /// rows under which a statistic is cold; `None`: the linear's input width
    pub floor: Option<u64>,
    pub cold: Cold,
    pub missing: Missing,
    /// stop after this many newly encoded linears (the rest stay for a rerun)
    pub limit: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { floor: None, cold: Cold::Refuse, missing: Missing::Refuse, limit: None }
    }
}

impl Settings {
    fn json(&self) -> Value {
        json!({
            "floor": self.floor.map(|f| json!(f)).unwrap_or(json!("input width")),
            "cold": match self.cold { Cold::Refuse => "refuse", Cold::Pooled => "pooled", Cold::Shrink => "shrink" },
            "missing_statistic": match self.missing { Missing::Refuse => "refuse", Missing::Identity => "identity" },
        })
    }
}

/// Where a linear's statistic comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum StatRef {
    /// its own qmap in module `module`
    Own { module: u64, qmap: String, rows: u64 },
    /// the sum of these qmaps of module `module` (a routed unit's down projections)
    Pooled { module: u64, qmaps: Vec<String>, rows: u64 },
    /// its own qmap shrunk toward a stronger prior: `H_own + alpha * H_prior`, treated as `floor` rows
    Shrunk {
        module: u64,
        qmap: String,
        rows: u64,
        /// `layer_input` for a routed gate/up projection, `pooled_mid` for a routed down projection
        prior_kind: String,
        prior_qmaps: Vec<String>,
        prior_rows: u64,
        alpha: f64,
        floor: u64,
    },
    /// none
    Identity,
}

impl StatRef {
    fn json(&self) -> Value {
        match self {
            StatRef::Own { module, qmap, rows } => json!({"kind": "own", "module": module, "qmap": qmap, "rows": rows}),
            StatRef::Pooled { module, qmaps, rows } => {
                json!({"kind": "pooled", "module": module, "qmaps": qmaps.len(), "first": qmaps.first(), "rows": rows})
            }
            StatRef::Shrunk { module, qmap, rows, prior_kind, prior_qmaps, prior_rows, alpha, floor } => json!({
                "kind": "shrunk", "module": module, "qmap": qmap, "rows": rows, "prior": prior_kind,
                "prior_qmaps": prior_qmaps.len(), "prior_first": prior_qmaps.first(), "prior_rows": prior_rows,
                "alpha": alpha, "effective_rows": floor,
            }),
            StatRef::Identity => json!({"kind": "identity"}),
        }
    }
    fn label(&self, key: &str) -> String {
        match self {
            StatRef::Own { qmap, .. } => qmap.clone(),
            StatRef::Pooled { qmaps, .. } => format!("pooled:{}", qmaps.first().map(String::as_str).unwrap_or("")),
            // every expert's qmap shrinks by its own alpha; gate and up of one expert still share their one input qmap
            StatRef::Shrunk { qmap, .. } => format!("shrunk:{qmap}"),
            StatRef::Identity => format!("identity:{key}"),
        }
    }
    fn module(&self) -> Option<u64> {
        match self {
            StatRef::Own { module, .. } | StatRef::Pooled { module, .. } | StatRef::Shrunk { module, .. } => Some(*module),
            StatRef::Identity => None,
        }
    }
}

/// One linear to encode.
#[derive(Clone, Debug)]
pub struct Task {
    pub key: String,
    /// stored (padded) input and output widths
    pub k: usize,
    pub n: usize,
    /// the source weight's own widths
    pub k0: usize,
    pub n0: usize,
    pub bits: f64,
    pub weight: WeightRef,
    pub stat: StatRef,
}

/// Where a linear's weight is in the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WeightRef {
    /// `<key>.weight`, `[n0, k0]`
    Tensor(String),
    /// rows of one expert of a stacked tensor
    Slice(Slice),
}

/// Every linear of a run, with its source and its statistic, and the linears kept.
pub struct Plan {
    pub tasks: Vec<Task>,
    pub kept: Vec<String>,
    /// the identity of the inputs (written to the manifest)
    pub inputs: Value,
}

fn pad(x: usize) -> usize {
    x.div_ceil(PAD) * PAD
}

fn sha256_bytes(b: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(b))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// The source's identity: every tensor's name, dtype and shape and the byte size of its file set (the headers, not the data).
fn source_identity(src: &Source) -> String {
    let mut h = Sha256::new();
    for n in src.names() {
        h.update(format!(
            "{n}\t{}\t{:?}\t{}\n",
            src.dtype(n).unwrap_or(""),
            src.shape(n).unwrap_or(&[]),
            src.bytes(n).unwrap_or(0)
        ));
    }
    format!("sha256:{:x}", h.finalize())
}

/// A capture module: its `capture.json` and where its H are.
struct Module {
    dir: PathBuf,
    info: Value,
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The capture's statistic of every linear key, by its `readers`, and the capture's identity (each module's `capture.json`
/// bytes and the size of its `hessians.safetensors`).
/// A capture's modules, each linear key's (module, qmap), and the capture's identity.
type CaptureIndex = (BTreeMap<u64, Module>, BTreeMap<String, (u64, String)>, String);

fn capture_index(dir: &Path) -> Result<CaptureIndex, String> {
    let mut modules = BTreeMap::new();
    let mut by_key: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut id = Sha256::new();
    for (m, mdir) in crate::capture_folder::modules(dir)? {
        let path = mdir.join("capture.json");
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        id.update(m.to_le_bytes());
        id.update(&bytes);
        let hs = mdir.join("hessians.safetensors");
        id.update(std::fs::metadata(&hs).map_err(|e| format!("{}: {e}", hs.display()))?.len().to_le_bytes());
        let info: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if info.get("shard").is_some() {
            return Err(format!("{}: a shard of a capture; join the shards first (rexl3-quant capture-merge)", mdir.display()));
        }
        let readers = info["readers"]
            .as_object()
            .ok_or_else(|| format!("{}: no `readers` (which linears read each qmap)", path.display()))?;
        for (q, keys) in readers {
            for k in keys.as_array().into_iter().flatten().filter_map(Value::as_str) {
                if let Some((m0, q0)) = by_key.insert(k.to_string(), (m, q.clone())) {
                    return Err(format!("{k}: read from qmap {q0} of module {m0} and qmap {q} of module {m}"));
                }
            }
        }
        modules.insert(m, Module { dir: mdir, info });
    }
    Ok((modules, by_key, format!("sha256:{:x}", id.finalize())))
}

fn qmap_rows(m: &Module, q: &str) -> Option<u64> {
    m.info["qmaps"][q]["count"].as_u64()
}

/// Plans a run: every linear of the inventory with a width in the allocation, its weight and its statistic.
pub fn plan(
    src: &Source,
    inv: &Inventory,
    inv_sha256: &str,
    alloc: &Allocation,
    capture: Option<&Path>,
    s: &Settings,
) -> Result<Plan, String> {
    let gaps = alloc.coverage(inv);
    if !gaps.is_empty() {
        return Err(format!("the allocation does not match the inventory: {} problem(s), first: {}", gaps.len(), gaps[0]));
    }
    if !alloc.settings.is_empty() {
        return Err(format!(
            "the allocation carries stage settings ({}); the encode stage applies none, so it would not make the pack the allocation describes",
            alloc.settings.keys().cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    let (modules, by_key, capture_id) = match capture {
        Some(d) => capture_index(d)?,
        None => (BTreeMap::new(), BTreeMap::new(), "none".to_string()),
    };
    // a routed unit's down projections, for the pooled statistic and shrinkage activation prior; and its gate/up
    // projections' layer-input prior for `--cold shrink`
    let mut unit_downs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut expert_inputs: BTreeMap<String, String> = BTreeMap::new();
    for u in &inv.units {
        if let Unit::Routed { name, experts, .. } = u {
            let base = name.strip_suffix(".experts").unwrap_or(name);
            let layer_input = format!("{base}.input");
            let downs: Vec<String> = experts.iter().map(|e| e[2].key.clone()).collect();
            for e in experts {
                expert_inputs.insert(e[0].key.clone(), layer_input.clone());
                expert_inputs.insert(e[1].key.clone(), layer_input.clone());
            }
            for d in &downs {
                unit_downs.insert(d.clone(), downs.clone());
            }
        }
    }
    let (mut tasks, mut kept, mut problems) = (Vec::new(), Vec::new(), Vec::new());
    for u in &inv.units {
        for l in u.linears() {
            let bits = match alloc.choices.get(&l.key) {
                Some(Choice::Bits(b)) => *b,
                _ => {
                    kept.push(l.key.clone());
                    continue;
                }
            };
            let n0 = inv.padded.get(&l.key).map(|p| p.rows).unwrap_or(l.outputs);
            let weight = match inv.sources.get(&l.key) {
                // a tied head: the whole embedding table, a tensor of its own
                Some(sl) if src.shape(&sl.tensor) == Some(&[n0, l.inputs][..]) => WeightRef::Tensor(sl.tensor.clone()),
                Some(sl) => {
                    if sl.part.is_some() || !matches!(sl.format.as_str(), "bf16" | "f16" | "f32") {
                        problems.push(format!(
                            "{}: its weight is {} rows of {} stored {} — this stage reads BF16, F16 and F32 stacked experts with a fixed row order",
                            l.key,
                            sl.rows.1 - sl.rows.0,
                            sl.tensor,
                            sl.format
                        ));
                        continue;
                    }
                    WeightRef::Slice(sl.clone())
                }
                None => {
                    let t = format!("{}.weight", l.key);
                    match src.shape(&t) {
                        Some(sh) if sh == [n0, l.inputs] => WeightRef::Tensor(t),
                        Some(sh) => {
                            problems.push(format!("{t}: shape {sh:?}, the inventory says [{n0}, {}]", l.inputs));
                            continue;
                        }
                        None => {
                            problems.push(format!("{t}: not in the source"));
                            continue;
                        }
                    }
                }
            };
            let floor = s.floor.unwrap_or(l.inputs as u64);
            let own = by_key.get(&l.key).map(|(m, q)| (*m, q.clone(), qmap_rows(&modules[m], q).unwrap_or(0)));
            let stat = match own {
                Some((module, qmap, rows)) if rows >= floor && rows > 0 => StatRef::Own { module, qmap, rows },
                Some((module, qmap, rows)) => match s.cold {
                    Cold::Pooled => match unit_downs.get(&l.key) {
                        Some(downs) => {
                            let mut qmaps: Vec<String> = downs
                                .iter()
                                .filter_map(|d| by_key.get(d))
                                .filter(|(m, _)| *m == module)
                                .map(|(_, q)| q.clone())
                                .collect::<BTreeSet<_>>()
                                .into_iter()
                                .collect();
                            qmaps.sort();
                            let rows: u64 = qmaps.iter().filter_map(|q| qmap_rows(&modules[&module], q)).sum();
                            if rows < floor {
                                problems.push(format!("{}: cold ({rows} pooled rows, floor {floor})", l.key));
                                continue;
                            }
                            StatRef::Pooled { module, qmaps, rows }
                        }
                        None => {
                            problems.push(format!(
                                "{}: cold: qmap {qmap} has {rows} rows, under the floor of {floor} (add calibration rows, lower --floor, or --cold pooled for routed down projections)",
                                l.key
                            ));
                            continue;
                        }
                    },
                    Cold::Shrink => {
                        let prior = if let Some(downs) = unit_downs.get(&l.key) {
                            let qmaps: Vec<String> = downs
                                .iter()
                                .filter_map(|d| by_key.get(d))
                                .filter(|(m, _)| *m == module)
                                .map(|(_, q)| q.clone())
                                .collect::<BTreeSet<_>>()
                                .into_iter()
                                .collect();
                            let prior_rows: u64 = qmaps.iter().filter_map(|q| qmap_rows(&modules[&module], q)).sum();
                            Some(("pooled_mid", qmaps, prior_rows))
                        } else if let Some(input) = expert_inputs.get(&l.key) {
                            modules[&module].info["qmaps"]
                                .get(input)
                                .filter(|entry| entry.get("k").and_then(Value::as_u64).is_none_or(|k| k == l.inputs as u64))
                                .map(|_| ("layer_input", vec![input.clone()], qmap_rows(&modules[&module], input).unwrap_or(0)))
                        } else {
                            None
                        };
                        match prior {
                            Some((prior_kind, prior_qmaps, prior_rows))
                                if floor > rows && !prior_qmaps.is_empty() && prior_rows >= floor =>
                            {
                                let pseudo = floor - rows;
                                let alpha = pseudo as f64 / prior_rows as f64;
                                StatRef::Shrunk {
                                    module,
                                    qmap,
                                    rows,
                                    prior_kind: prior_kind.into(),
                                    prior_qmaps,
                                    prior_rows,
                                    alpha,
                                    floor,
                                }
                            }
                            Some((prior_kind, prior_qmaps, prior_rows)) if !prior_qmaps.is_empty() && floor > rows => {
                                problems.push(format!(
                                    "{}: cold: {prior_kind} prior has {prior_rows} rows, under the floor of {floor}",
                                    l.key
                                ));
                                continue;
                            }
                            _ if floor == 0 => {
                                problems.push(format!("{}: cold: qmap {qmap} has {rows} rows (cannot shrink to floor 0)", l.key));
                                continue;
                            }
                            _ => {
                                problems.push(format!(
                                    "{}: cold: qmap {qmap} has {rows} rows, under the floor of {floor} (no layer-input or pooled-expert prior statistic)",
                                    l.key
                                ));
                                continue;
                            }
                        }
                    }
                    Cold::Refuse => {
                        problems.push(format!(
                            "{}: cold: qmap {qmap} has {rows} rows, under the floor of {floor} (add calibration rows, lower --floor, --cold pooled for routed down projections, or --cold shrink for routed experts)",
                            l.key
                        ));
                        continue;
                    }
                },
                None if s.missing == Missing::Identity => StatRef::Identity,
                None => {
                    problems.push(format!(
                        "{}: the capture has no statistic for it (capture it, or --missing-statistic identity to encode it without one)",
                        l.key
                    ));
                    continue;
                }
            };
            tasks.push(Task { key: l.key.clone(), k: pad(l.inputs), n: pad(l.outputs), k0: l.inputs, n0, bits, weight, stat });
        }
    }
    if !problems.is_empty() {
        let shown = problems.iter().take(8).cloned().collect::<Vec<_>>().join("; ");
        return Err(format!(
            "{} linear(s) cannot be encoded: {shown}{}",
            problems.len(),
            if problems.len() > 8 { "; ..." } else { "" }
        ));
    }
    let inputs = json!({
        "source": {"dir": src.dir.display().to_string(), "headers_sha256": source_identity(src)},
        "inventory_sha256": inv_sha256,
        "allocation": {"policy": alloc.policy, "sha256": alloc.sha256()},
        "capture_sha256": capture_id,
    });
    Ok(Plan { tasks, kept, inputs })
}

impl Plan {
    /// What a part made for `t` must agree with to be reused: its width, shapes, weight, statistic, and the encoder's settings.
    pub fn fingerprint(t: &Task, encoder: &Value) -> String {
        let v = json!({"key": t.key, "bits": t.bits, "k": t.k, "n": t.n, "weight": format!("{:?}", t.weight), "stat": t.stat.json(),
                       "encoder": encoder});
        sha256_bytes(serde_json::to_string(&v).expect("json").as_bytes())
    }
}

/// The weight of `t`, transposed to `k x n` and zero-padded.
pub fn read_weight(src: &Source, t: &Task) -> Result<Weight, String> {
    let io = |e: std::io::Error| format!("{}: {e}", t.key);
    let rows: Vec<f32> = match &t.weight {
        WeightRef::Tensor(name) => src.f32(name).map_err(io)?,
        WeightRef::Slice(sl) => {
            let raw = src.raw_rows(&sl.tensor, sl.index, 1).map_err(io)?;
            let (r, c) = (raw.shape[1], raw.shape.get(2).copied().unwrap_or(1));
            if sl.rows.1 > r || c != t.k0 || sl.rows.1 - sl.rows.0 != t.n0 {
                return Err(format!(
                    "{}: rows {:?} of {} ([{r}, {c}] an expert) do not make [{}, {}]",
                    t.key, sl.rows, sl.tensor, t.n0, t.k0
                ));
            }
            let all = raw.to_f32().map_err(io)?;
            all[sl.rows.0 * c..sl.rows.1 * c].to_vec()
        }
    };
    if rows.len() != t.n0 * t.k0 {
        return Err(format!("{}: {} values, expected {} x {}", t.key, rows.len(), t.n0, t.k0));
    }
    let mut w = vec![0f32; t.k * t.n];
    for o in 0..t.n0 {
        for i in 0..t.k0 {
            w[i * t.n + o] = rows[o * t.k0 + i];
        }
    }
    Ok(Weight { k: t.k, n: t.n, w })
}

/// One qmap's H of a linear of `k0` inputs.
fn qmap_h<'a>(modules_h: &'a BTreeMap<String, Vec<f32>>, q: &str, k0: usize) -> Result<&'a Vec<f32>, String> {
    let h = modules_h.get(q).ok_or_else(|| format!("qmap {q}: not in hessians.safetensors"))?;
    if h.len() != k0 * k0 {
        return Err(format!("qmap {q}: {} values, a linear of {k0} inputs needs [{k0}, {k0}]", h.len()));
    }
    if let Some(i) = h.iter().position(|v| !v.is_finite()) {
        return Err(format!("qmap {q}: element {i} is not finite"));
    }
    Ok(h)
}

/// The sum of these qmaps, in the order given: zeros, then each matrix added element-wise. The same loop a fresh
/// `read_stat` uses, so a cached sum is bit-identical to summing again.
fn sum_qmaps(modules_h: &BTreeMap<String, Vec<f32>>, qmaps: &[String], k0: usize) -> Result<Vec<f32>, String> {
    let mut sum = vec![0f32; k0 * k0];
    for q in qmaps {
        for (s, v) in sum.iter_mut().zip(qmap_h(modules_h, q, k0)?) {
            *s += *v;
        }
    }
    Ok(sum)
}

/// The statistic of `stat` for a linear of `k0` inputs, padded to `k`. `cached_prior` is the already-summed shrink prior
/// of `k0 * k0` values, when `run` has one for this unit and width.
fn read_stat(
    modules_h: &BTreeMap<String, Vec<f32>>,
    stat: &StatRef,
    k0: usize,
    k: usize,
    cached_prior: Option<&[f32]>,
) -> Result<Stat, String> {
    let padded = |h: &[f32]| {
        let mut out = vec![0f32; k * k];
        for i in 0..k0 {
            out[i * k..i * k + k0].copy_from_slice(&h[i * k0..i * k0 + k0]);
        }
        out
    };
    match stat {
        StatRef::Own { qmap, rows, .. } => Ok(Stat { k, rows: *rows, h_sum: Some(padded(qmap_h(modules_h, qmap, k0)?)) }),
        StatRef::Pooled { qmaps, rows, .. } => {
            let sum = sum_qmaps(modules_h, qmaps, k0)?;
            Ok(Stat { k, rows: *rows, h_sum: Some(padded(&sum)) })
        }
        StatRef::Shrunk { qmap, prior_qmaps, alpha, floor, .. } => {
            let mut h = qmap_h(modules_h, qmap, k0)?.clone();
            let owned;
            let prior = match cached_prior {
                Some(p) => {
                    if p.len() != k0 * k0 {
                        return Err(format!(
                            "cached shrink prior: {} values, a linear of {k0} inputs needs [{k0}, {k0}]",
                            p.len()
                        ));
                    }
                    p
                }
                None => {
                    owned = sum_qmaps(modules_h, prior_qmaps, k0)?;
                    &owned
                }
            };
            let a = *alpha as f32;
            for (h, p) in h.iter_mut().zip(prior) {
                *h += a * *p;
            }
            Ok(Stat { k, rows: *floor, h_sum: Some(padded(&h)) })
        }
        // no statistic: every input weighs the same (H = I over one row), so the rounding minimises the plain weight error
        StatRef::Identity => {
            let mut h = vec![0f32; k * k];
            for i in 0..k0 {
                h[i * k + i] = 1.0;
            }
            Ok(Stat { k, rows: 1, h_sum: Some(h) })
        }
    }
}

/// The part file and record of `key` in `out`. Keys are dotted module paths; a `/` never occurs in one.
pub fn part_paths(out: &Path, key: &str) -> (PathBuf, PathBuf) {
    let d = out.join("parts");
    (d.join(format!("{key}.safetensors")), d.join(format!("{key}.json")))
}

/// Whether the part of `t` in `out` is complete and was made under `fingerprint`.
fn reusable(out: &Path, t: &Task, fingerprint: &str) -> bool {
    let (file, rec) = part_paths(out, &t.key);
    let Ok(r) = read_json(&rec) else { return false };
    r["fingerprint"] == fingerprint && sha256_file(&file).is_ok_and(|s| r["file_sha256"] == s)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_part(out: &Path, t: &Task, enc: &Encoded, fingerprint: &str, seconds: f64, encoder: &Value) -> Result<(), String> {
    let words = (t.k / 16) * (t.n / 16) * enc.bits.tile_words();
    if enc.suh.len() != t.k || enc.svh.len() != t.n || enc.trellis.len() != words {
        return Err(format!(
            "{}: the encoder returned {} / {} / {} values for a {} x {} linear at {} bits",
            t.key,
            enc.suh.len(),
            enc.svh.len(),
            enc.trellis.len(),
            t.k,
            t.n,
            t.bits
        ));
    }
    let parts = [
        Part::i16(format!("{}.trellis", t.key), vec![t.k / 16, t.n / 16, enc.bits.tile_words()], &enc.trellis),
        Part::f16(format!("{}.suh", t.key), vec![t.k], &enc.suh),
        Part::f16(format!("{}.svh", t.key), vec![t.n], &enc.svh),
        Part::i32_scalar(format!("{}.mul1", t.key), crate::core::MUL1_MARKER),
    ];
    let (file, rec) = part_paths(out, &t.key);
    let tmp = file.with_extension("safetensors.tmp");
    write_safetensors(&tmp, &parts, None).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &file).map_err(|e| format!("{}: {e}", file.display()))?;
    let record = json!({
        "schema": PART_SCHEMA, "key": t.key, "bits": t.bits, "k": t.k, "n": t.n, "source_shape": [t.n0, t.k0],
        "weight": match &t.weight { WeightRef::Tensor(n) => json!({"tensor": n}),
                                    WeightRef::Slice(s) => json!({"tensor": s.tensor, "index": s.index, "rows": [s.rows.0, s.rows.1]}) },
        "statistic": t.stat.json(), "proxy_err": enc.proxy_err, "seconds": seconds, "encoder": encoder,
        "fingerprint": fingerprint, "file_sha256": sha256_file(&file)?,
    });
    write_atomic(&rec, (serde_json::to_string_pretty(&record).expect("json") + "\n").as_bytes())
}

/// What a run did.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Summary {
    pub encoded: usize,
    pub resumed: usize,
    pub kept: usize,
    pub remaining: usize,
    /// `(k, n, bits)` -> (linears encoded in this run, seconds)
    pub per_shape: BTreeMap<String, (usize, f64)>,
}

/// Runs `plan` into `out` with `enc`, resuming from what `out` already holds.
pub fn run<E: Encoder>(
    src: &Source,
    plan: &Plan,
    capture: Option<&Path>,
    out: &Path,
    s: &Settings,
    enc: &mut E,
) -> Result<Summary, String> {
    std::fs::create_dir_all(out.join("parts")).map_err(|e| format!("{}: {e}", out.display()))?;
    let encoder = enc.describe();
    let manifest_path = out.join("encode.json");
    let head = json!({"schema": MANIFEST_SCHEMA, "inputs": plan.inputs, "settings": s.json(), "encoder": encoder});
    if let Ok(old) = read_json(&manifest_path) {
        let mut diffs = vec![];
        for k in ["inputs", "settings", "encoder"] {
            if old[k] != head[k] {
                diffs.push(format!("{k}: {} -> {}", old[k], head[k]));
            }
        }
        if !diffs.is_empty() {
            return Err(format!(
                "{}: made from other inputs ({}); use a new output folder",
                manifest_path.display(),
                diffs.join("; ")
            ));
        }
    }
    write_atomic(&manifest_path, (serde_json::to_string_pretty(&head).expect("json") + "\n").as_bytes())?;
    let modules = match capture {
        Some(d) => crate::capture_folder::modules(d)?,
        None => BTreeMap::new(),
    };
    // groups: (module or none, statistic label, bits, k, n), in module order; within a statistic, one prepare
    let mut groups: BTreeMap<(u64, String, u64), Vec<&Task>> = BTreeMap::new();
    let mut sum = Summary { kept: plan.kept.len(), ..Summary::default() };
    for t in &plan.tasks {
        if reusable(out, t, &Plan::fingerprint(t, &encoder)) {
            sum.resumed += 1;
            continue;
        }
        // the statistics of one module are read once; linears without one come last
        let m = t.stat.module().unwrap_or(u64::MAX);
        groups.entry((m, t.stat.label(&t.key), t.bits.to_bits())).or_default().push(t);
    }
    let mut loaded: Option<(u64, BTreeMap<String, Vec<f32>>)> = None;
    // Summed `--cold shrink` priors of the module in `loaded`, keyed by prior kind, prior qmaps and input width, so each
    // unit's down prior is summed once and reused for every cold expert of that unit.
    let mut shrink_priors: BTreeMap<(String, Vec<String>, usize), Vec<f32>> = BTreeMap::new();
    let mut budget = s.limit.unwrap_or(usize::MAX);
    for ((m, label, _), tasks) in &groups {
        if budget == 0 {
            sum.remaining += tasks.len();
            continue;
        }
        let m = *m;
        if m != u64::MAX && loaded.as_ref().map(|(lm, _)| *lm) != Some(m) {
            let dir = modules.get(&m).ok_or_else(|| format!("capture module {m} is gone"))?;
            loaded = Some((m, crate::capture_folder::hessians(dir)?));
            shrink_priors.clear();
        }
        let empty = BTreeMap::new();
        let hs = loaded.as_ref().filter(|(lm, _)| *lm == m).map(|(_, h)| h).unwrap_or(&empty);
        let first = tasks[0];
        let cached_prior = if let StatRef::Shrunk { prior_kind, prior_qmaps, .. } = &first.stat {
            let key = (prior_kind.clone(), prior_qmaps.clone(), first.k0);
            if !shrink_priors.contains_key(&key) {
                let prior = sum_qmaps(hs, prior_qmaps, first.k0).map_err(|e| format!("{}: {e}", first.key))?;
                shrink_priors.insert(key.clone(), prior);
            }
            shrink_priors.get(&key).map(Vec::as_slice)
        } else {
            None
        };
        let stat = read_stat(hs, &first.stat, first.k0, first.k, cached_prior).map_err(|e| format!("{}: {e}", first.key))?;
        let prep = enc.prepare(label, &stat, first.bits).map_err(|e| format!("{label}: {e}"))?;
        drop(stat);
        // one batch per shape
        let mut by_shape: BTreeMap<(usize, usize), Vec<&Task>> = BTreeMap::new();
        for t in tasks {
            if t.k != first.k {
                return Err(format!("{}: {} inputs, its statistic {label} has {}", t.key, t.k, first.k));
            }
            by_shape.entry((t.k, t.n)).or_default().push(t);
        }
        for ((k, n), ts) in by_shape {
            let take = ts.len().min(budget);
            sum.remaining += ts.len() - take;
            let ts = &ts[..take];
            if ts.is_empty() {
                continue;
            }
            let weights: Vec<Weight> = ts.iter().map(|t| read_weight(src, t)).collect::<Result<_, _>>()?;
            let items: Vec<(&str, &Weight)> = ts.iter().map(|t| t.key.as_str()).zip(weights.iter()).collect();
            let t0 = Instant::now();
            let outs = enc.encode_batch(&prep, &items, ts[0].bits).map_err(|e| format!("{label}: {e}"))?;
            let secs = t0.elapsed().as_secs_f64();
            if outs.len() != ts.len() {
                return Err(format!("{label}: the encoder returned {} outputs for {} linears", outs.len(), ts.len()));
            }
            for (t, e) in ts.iter().zip(&outs) {
                write_part(out, t, e, &Plan::fingerprint(t, &encoder), secs / ts.len() as f64, &encoder)?;
            }
            let cell = sum.per_shape.entry(format!("{k}x{n}@{}", ts[0].bits)).or_default();
            cell.0 += ts.len();
            cell.1 += secs;
            sum.encoded += ts.len();
            budget -= ts.len();
        }
    }
    let mut done = head;
    done["summary"] = json!({
        "linears": plan.tasks.len(), "encoded": sum.encoded, "resumed": sum.resumed, "kept": sum.kept, "remaining": sum.remaining,
        "complete": sum.remaining == 0,
        "per_shape": sum.per_shape.iter().map(|(k, (c, t))| (k.clone(), json!({"linears": c, "seconds": t, "seconds_each": t / *c as f64}))).collect::<serde_json::Map<_, _>>(),
    });
    write_atomic(&manifest_path, (serde_json::to_string_pretty(&done).expect("json") + "\n").as_bytes())?;
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::parse_widths;
    use crate::capture_folder;

    /// A host stand-in: deterministic parts from the weight (the trellis words hold the weight's first values, the scales its
    /// row sums), so a test sees which weight and which statistic reached which part.
    struct HostEncoder {
        calls: Vec<(String, usize)>,
        prepared: Vec<(String, u64, bool)>,
    }

    impl Encoder for HostEncoder {
        type Prepared = (String, u64);
        fn prepare(&mut self, label: &str, stat: &Stat, _bits: f64) -> Result<(String, u64), String> {
            self.prepared.push((label.to_string(), stat.rows, stat.h_sum.is_some()));
            Ok((label.to_string(), stat.rows))
        }
        fn encode_batch(&mut self, _p: &(String, u64), items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
            self.calls.push((items[0].0.to_string(), items.len()));
            let b = crate::core::bits_of(bits).unwrap();
            Ok(items
                .iter()
                .map(|(_, w)| Encoded {
                    bits: b,
                    suh: (0..w.k).map(|i| w.w[i * w.n].to_bits() as u16).collect(),
                    svh: vec![0x3c00; w.n],
                    trellis: (0..(w.k / 16) * (w.n / 16) * b.tile_words()).map(|i| (w.w[i % w.w.len()] * 100.0) as i16).collect(),
                    proxy_err: Some(0.0),
                })
                .collect())
        }
        fn describe(&self) -> Value {
            json!({"encoder": "host-test"})
        }
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rexl3-encode-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn bf16(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    /// A toy checkpoint: one attention group (q, k at 128 -> 128), stacked experts (2 experts, I = 128, H = 128), a head of 200
    /// rows (padded to 256), a vision linear; and a capture of one module with every statistic but the head's.
    fn toy(tag: &str, expert1_rows: u64) -> (PathBuf, PathBuf) {
        let d = tmp(tag);
        let model = d.join("model");
        std::fs::create_dir_all(&model).unwrap();
        let val =
            |seed: f32, n: usize| -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.37 + seed).sin() * 4.0).round() / 4.0).collect() };
        let parts = vec![
            Part {
                name: "m.layers.0.self_attn.q_proj.weight".into(),
                dtype: "BF16",
                shape: vec![128, 128],
                bytes: bf16(&val(1.0, 128 * 128)),
            },
            Part {
                name: "m.layers.0.self_attn.k_proj.weight".into(),
                dtype: "BF16",
                shape: vec![128, 128],
                bytes: bf16(&val(2.0, 128 * 128)),
            },
            Part {
                name: "m.layers.0.mlp.experts.gate_up_proj".into(),
                dtype: "BF16",
                shape: vec![2, 256, 128],
                bytes: bf16(&val(3.0, 2 * 256 * 128)),
            },
            Part {
                name: "m.layers.0.mlp.experts.down_proj".into(),
                dtype: "BF16",
                shape: vec![2, 128, 128],
                bytes: bf16(&val(4.0, 2 * 128 * 128)),
            },
            Part { name: "m.layers.0.mlp.gate.weight".into(), dtype: "BF16", shape: vec![2, 128], bytes: bf16(&val(5.0, 256)) },
            Part { name: "m.norm.weight".into(), dtype: "BF16", shape: vec![128], bytes: bf16(&val(6.0, 128)) },
            Part { name: "lm_head.weight".into(), dtype: "BF16", shape: vec![200, 128], bytes: bf16(&val(7.0, 200 * 128)) },
            Part {
                name: "m.visual.blocks.0.attn.q_proj.weight".into(),
                dtype: "BF16",
                shape: vec![128, 128],
                bytes: bf16(&val(8.0, 128 * 128)),
            },
        ];
        write_safetensors(&model.join("model.safetensors"), &parts, None).unwrap();
        std::fs::write(model.join("config.json"), r#"{"model_type": "toy", "num_experts": 2}"#).unwrap();
        let cap = d.join("capture");
        let m1 = cap.join("m1");
        std::fs::create_dir_all(&m1).unwrap();
        let eye = |s: f32| -> Vec<f32> { (0..128 * 128).map(|i| if i / 128 == i % 128 { s } else { 0.01 }).collect() };
        let hs = vec![
            Part::f32(String::from("m.layers.0.self_attn.input"), vec![128, 128], &eye(1.0)),
            Part::f32(String::from("m.layers.0.mlp.experts.input"), vec![128, 128], &eye(2.0)),
            Part::f32(String::from("m.layers.0.mlp.experts.0.mid"), vec![128, 128], &eye(3.0)),
            Part::f32(String::from("m.layers.0.mlp.experts.1.mid"), vec![128, 128], &eye(4.0)),
        ];
        write_safetensors(&m1.join("hessians.safetensors"), &hs, None).unwrap();
        let info = json!({
            "module": 1, "prefix": "quantized", "route": "rust",
            "qmaps": {"m.layers.0.self_attn.input": {"count": 500, "dropped": 0, "k": 128},
                      "m.layers.0.mlp.experts.input": {"count": 500, "dropped": 0, "k": 128},
                      "m.layers.0.mlp.experts.0.mid": {"count": 300, "dropped": 0, "k": 128},
                      "m.layers.0.mlp.experts.1.mid": {"count": expert1_rows, "dropped": 0, "k": 128}},
            "routing_counts": [300, expert1_rows],
            "readers": {"m.layers.0.self_attn.input": ["m.layers.0.self_attn.q_proj", "m.layers.0.self_attn.k_proj"],
                        "m.layers.0.mlp.experts.input": ["m.layers.0.mlp.experts.0.gate_proj", "m.layers.0.mlp.experts.0.up_proj",
                                                         "m.layers.0.mlp.experts.1.gate_proj", "m.layers.0.mlp.experts.1.up_proj"],
                        "m.layers.0.mlp.experts.0.mid": ["m.layers.0.mlp.experts.0.down_proj"],
                        "m.layers.0.mlp.experts.1.mid": ["m.layers.0.mlp.experts.1.down_proj"]},
        });
        std::fs::write(m1.join("capture.json"), info.to_string()).unwrap();
        assert_eq!(capture_folder::modules(&cap).unwrap().len(), 1);
        (model, cap)
    }

    /// A checkpoint with a tied head: the head's task reads the embedding table, padded like any head.
    #[test]
    fn a_tied_head_is_encoded_from_the_embedding_table() {
        let d = std::env::temp_dir().join(format!("rexl3-encode-tied-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let table: Vec<u8> = vec![0; 200 * 128 * 2];
        let part = Part { name: "model.embed_tokens.weight".into(), dtype: "BF16", shape: vec![200, 128], bytes: table };
        write_safetensors(&d.join("model.safetensors"), &[part], None).unwrap();
        std::fs::write(d.join("config.json"), r#"{"model_type": "toy", "tie_word_embeddings": true}"#).unwrap();
        let inv = crate::inventory::inventory(&d).unwrap();
        let alloc = Allocation::uniform(&inv, &parse_widths("head=6").unwrap()).unwrap();
        let p = plan(&Source::open(&d).unwrap(), &inv, "sha256:inv", &alloc, None, &settings()).unwrap();
        assert_eq!(p.tasks.len(), 1);
        let t = &p.tasks[0];
        assert_eq!((t.key.as_str(), t.k, t.n, t.n0), ("lm_head", 128, 256, 200));
        assert_eq!(t.weight, WeightRef::Tensor("model.embed_tokens.weight".into()));
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn settings() -> Settings {
        Settings { floor: None, cold: Cold::Refuse, missing: Missing::Identity, limit: None }
    }

    fn setup(tag: &str, rows: u64) -> (Source, Inventory, Allocation, PathBuf, PathBuf) {
        let (model, cap) = toy(tag, rows);
        let inv = crate::inventory::inventory(&model).unwrap();
        let alloc = Allocation::uniform(&inv, &parse_widths("attention=4,expert=3,head=6").unwrap()).unwrap();
        let out = model.parent().unwrap().join("out");
        (Source::open(&model).unwrap(), inv, alloc, cap, out)
    }

    #[test]
    fn every_allocated_linear_is_encoded_against_its_own_statistic_and_the_kept_ones_are_not() {
        let (src, inv, alloc, cap, out) = setup("all", 200);
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &settings()).unwrap();
        // q, k, 2 x 3 experts, the head; the vision linear is kept
        assert_eq!(p.tasks.len(), 9);
        assert_eq!(p.kept, ["m.visual.blocks.0.attn.q_proj"]);
        let head = p.tasks.iter().find(|t| t.key == "lm_head").unwrap();
        assert_eq!((head.k, head.n, head.n0, head.stat.clone()), (128, 256, 200, StatRef::Identity));
        let mut enc = HostEncoder { calls: vec![], prepared: vec![] };
        let s = run(&src, &p, Some(&cap), &out, &settings(), &mut enc).unwrap();
        assert_eq!((s.encoded, s.resumed, s.kept, s.remaining), (9, 0, 1, 0));
        // one prepare per statistic: attention input, experts input, two expert mids, the head's none
        assert_eq!(enc.prepared.len(), 5, "{:?}", enc.prepared);
        assert!(enc.prepared.contains(&("identity:lm_head".into(), 1, true)));
        // the four gate/up projections of one statistic and shape go to the encoder as one batch
        assert!(enc.calls.contains(&("m.layers.0.mlp.experts.0.gate_proj".into(), 4)), "{:?}", enc.calls);
        // an expert's gate is rows 0..128 of its stacked gate_up, transposed: the part carries those values
        let part = Source::open(&part_paths(&out, "m.layers.0.mlp.experts.1.up_proj").0).unwrap();
        assert_eq!(part.shape("m.layers.0.mlp.experts.1.up_proj.trellis").unwrap(), [8, 8, 48]);
        let stacked = src.raw_rows("m.layers.0.mlp.experts.gate_up_proj", 1, 1).unwrap().to_f32().unwrap();
        let tr = part.raw("m.layers.0.mlp.experts.1.up_proj.trellis").unwrap();
        let first = i16::from_le_bytes([tr.bytes[0], tr.bytes[1]]);
        assert_eq!(first, (stacked[128 * 128] * 100.0) as i16, "up = the second half of the expert's rows, element (0, 0)");
        // the head is padded to 256 outputs and its record says it had no statistic
        let rec = read_json(&part_paths(&out, "lm_head").1).unwrap();
        assert_eq!(
            (rec["n"].clone(), rec["source_shape"].clone(), rec["statistic"]["kind"].clone()),
            (json!(256), json!([200, 128]), json!("identity"))
        );
        let m = read_json(&out.join("encode.json")).unwrap();
        assert_eq!(m["summary"]["complete"], true);
        assert_eq!(m["summary"]["per_shape"]["128x128@3"]["linears"], 6);
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_rerun_resumes_per_tensor_and_redoes_a_damaged_part() {
        let (src, inv, alloc, cap, out) = setup("resume", 200);
        let s = settings();
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &s).unwrap();
        let mut enc = HostEncoder { calls: vec![], prepared: vec![] };
        let first = run(&src, &p, Some(&cap), &out, &s, &mut enc).unwrap();
        assert_eq!(first.encoded, 9);
        let again = run(&src, &p, Some(&cap), &out, &s, &mut enc).unwrap();
        assert_eq!((again.encoded, again.resumed), (0, 9));
        // a part whose bytes changed is encoded again; the others are kept
        let (f, _) = part_paths(&out, "m.layers.0.self_attn.k_proj");
        let mut b = std::fs::read(&f).unwrap();
        let last = b.len() - 1;
        b[last] ^= 1;
        std::fs::write(&f, b).unwrap();
        let third = run(&src, &p, Some(&cap), &out, &s, &mut enc).unwrap();
        assert_eq!((third.encoded, third.resumed), (1, 8));
        // another allocation into the same folder is refused, naming what changed
        let other = Allocation::uniform(&inv, &parse_widths("attention=5,expert=3,head=6").unwrap()).unwrap();
        let p2 = plan(&src, &inv, "sha256:inv", &other, Some(&cap), &s).unwrap();
        assert!(run(&src, &p2, Some(&cap), &out, &s, &mut enc).unwrap_err().contains("allocation"));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_limited_run_stops_and_the_next_finishes() {
        let (src, inv, alloc, cap, out) = setup("limit", 200);
        let s = Settings { limit: Some(3), ..settings() };
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &s).unwrap();
        let mut enc = HostEncoder { calls: vec![], prepared: vec![] };
        let a = run(&src, &p, Some(&cap), &out, &s, &mut enc).unwrap();
        assert_eq!((a.encoded, a.remaining), (3, 6));
        assert_eq!(read_json(&out.join("encode.json")).unwrap()["summary"]["complete"], false);
        let b = run(&src, &p, Some(&cap), &out, &s, &mut enc).unwrap();
        assert_eq!((b.encoded, b.resumed, b.remaining), (3, 3, 3));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn cold_and_missing_statistics_are_refused_unless_a_policy_says_otherwise() {
        // expert 1 saw 20 rows: under the floor of its 128 inputs
        let (src, inv, alloc, cap, out) = setup("cold", 20);
        let refuse = Settings { missing: Missing::Refuse, ..settings() };
        let e = plan(&src, &inv, "i", &alloc, Some(&cap), &refuse).err().unwrap();
        assert!(e.contains("experts.1.down_proj: cold: qmap m.layers.0.mlp.experts.1.mid has 20 rows"), "{e}");
        assert!(e.contains("lm_head: the capture has no statistic"), "{e}");
        let pooled = Settings { cold: Cold::Pooled, ..settings() };
        let p = plan(&src, &inv, "i", &alloc, Some(&cap), &pooled).unwrap();
        let t = p.tasks.iter().find(|t| t.key.ends_with("experts.1.down_proj")).unwrap();
        assert_eq!(
            t.stat,
            StatRef::Pooled {
                module: 1,
                qmaps: vec!["m.layers.0.mlp.experts.0.mid".into(), "m.layers.0.mlp.experts.1.mid".into()],
                rows: 320
            }
        );
        let mut enc = HostEncoder { calls: vec![], prepared: vec![] };
        run(&src, &p, Some(&cap), &out, &pooled, &mut enc).unwrap();
        assert_eq!(read_json(&part_paths(&out, "m.layers.0.mlp.experts.1.down_proj").1).unwrap()["statistic"]["kind"], "pooled");
        // a lower floor takes the thin statistic as it is
        let low = Settings { floor: Some(16), ..settings() };
        let p = plan(&src, &inv, "i", &alloc, Some(&cap), &low).unwrap();
        assert!(matches!(
            p.tasks.iter().find(|t| t.key.ends_with("experts.1.down_proj")).unwrap().stat,
            StatRef::Own { rows: 20, .. }
        ));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn an_allocation_that_does_not_match_or_carries_settings_is_refused() {
        let (src, inv, mut alloc, cap, out) = setup("mismatch", 200);
        alloc.choices.remove("lm_head");
        assert!(plan(&src, &inv, "i", &alloc, Some(&cap), &settings()).err().unwrap().contains("lm_head: no choice"));
        alloc.choices.insert("lm_head".into(), Choice::Bits(6.0));
        alloc.settings.insert("some.stage".into(), 1.0);
        assert!(plan(&src, &inv, "i", &alloc, Some(&cap), &settings()).err().unwrap().contains("stage settings"));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    /// A host encoder that captures the exact prepared H matrices and emulates `CoreEncoder::describe` for tuning tests.
    struct InspectEncoder {
        prepared: BTreeMap<String, (u64, Vec<f32>)>,
        calls: Vec<(String, usize)>,
        seed: u64,
        sigma_reg: f64,
        refit_guard: bool,
    }

    impl InspectEncoder {
        fn new(seed: u64, sigma_reg: f64, refit_guard: bool) -> Self {
            Self { prepared: BTreeMap::new(), calls: vec![], seed, sigma_reg, refit_guard }
        }
    }

    impl Encoder for InspectEncoder {
        type Prepared = String;
        fn prepare(&mut self, label: &str, stat: &Stat, _bits: f64) -> Result<String, String> {
            self.prepared.insert(label.into(), (stat.rows, stat.h_sum.clone().unwrap_or_default()));
            Ok(label.into())
        }
        fn encode_batch(&mut self, _p: &String, items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
            self.calls.push((items[0].0.to_string(), items.len()));
            let b = crate::core::bits_of(bits).unwrap();
            Ok(items
                .iter()
                .map(|(_, w)| Encoded {
                    bits: b,
                    suh: vec![0x3c00; w.k],
                    svh: vec![0x3c00; w.n],
                    trellis: vec![0; (w.k / 16) * (w.n / 16) * b.tile_words()],
                    proxy_err: Some(0.0),
                })
                .collect())
        }
        fn describe(&self) -> Value {
            core_description(self.seed, self.sigma_reg, self.refit_guard)
        }
    }

    fn write_routed_capture(
        cap: &Path,
        attn_rows: u64,
        layer_input: Option<(u64, usize)>,
        e0_in: u64,
        e1_in: u64,
        e0_mid: u64,
        e1_mid: u64,
    ) {
        let _ = std::fs::remove_dir_all(cap);
        let m1 = cap.join("m1");
        std::fs::create_dir_all(&m1).unwrap();
        let eye = |s: f32| -> Vec<f32> { (0..128 * 128).map(|i| if i / 128 == i % 128 { s } else { 0.01 }).collect() };
        let mut hs = vec![
            Part::f32("m.layers.0.self_attn.input".into(), vec![128, 128], &eye(1.0)),
            Part::f32("m.layers.0.mlp.experts.0.input".into(), vec![128, 128], &eye(2.0)),
            Part::f32("m.layers.0.mlp.experts.1.input".into(), vec![128, 128], &eye(5.0)),
            Part::f32("m.layers.0.mlp.experts.0.mid".into(), vec![128, 128], &eye(3.0)),
            Part::f32("m.layers.0.mlp.experts.1.mid".into(), vec![128, 128], &eye(4.0)),
        ];
        let mut qmaps = serde_json::Map::new();
        qmaps.insert("m.layers.0.self_attn.input".into(), json!({"count": attn_rows, "dropped": 0, "k": 128}));
        qmaps.insert("m.layers.0.mlp.experts.0.input".into(), json!({"count": e0_in, "dropped": 0, "k": 128}));
        qmaps.insert("m.layers.0.mlp.experts.1.input".into(), json!({"count": e1_in, "dropped": 0, "k": 128}));
        qmaps.insert("m.layers.0.mlp.experts.0.mid".into(), json!({"count": e0_mid, "dropped": 0, "k": 128}));
        qmaps.insert("m.layers.0.mlp.experts.1.mid".into(), json!({"count": e1_mid, "dropped": 0, "k": 128}));
        let mut readers = serde_json::Map::new();
        readers
            .insert("m.layers.0.self_attn.input".into(), json!(["m.layers.0.self_attn.q_proj", "m.layers.0.self_attn.k_proj"]));
        readers.insert(
            "m.layers.0.mlp.experts.0.input".into(),
            json!(["m.layers.0.mlp.experts.0.gate_proj", "m.layers.0.mlp.experts.0.up_proj"]),
        );
        readers.insert(
            "m.layers.0.mlp.experts.1.input".into(),
            json!(["m.layers.0.mlp.experts.1.gate_proj", "m.layers.0.mlp.experts.1.up_proj"]),
        );
        readers.insert("m.layers.0.mlp.experts.0.mid".into(), json!(["m.layers.0.mlp.experts.0.down_proj"]));
        readers.insert("m.layers.0.mlp.experts.1.mid".into(), json!(["m.layers.0.mlp.experts.1.down_proj"]));
        if let Some((rows, k)) = layer_input {
            let h = (0..k * k).map(|i| if i / k == i % k { 10.0f32 } else { 0.01 }).collect::<Vec<_>>();
            hs.push(Part::f32("m.layers.0.mlp.input".into(), vec![k, k], &h));
            qmaps.insert("m.layers.0.mlp.input".into(), json!({"count": rows, "dropped": 0, "k": k}));
            readers.insert("m.layers.0.mlp.input".into(), json!([]));
        }
        write_safetensors(&m1.join("hessians.safetensors"), &hs, None).unwrap();
        let info = json!({
            "module": 1, "prefix": "quantized", "route": "generic",
            "qmaps": qmaps,
            "routing_counts": [e0_mid, e1_mid],
            "readers": readers,
        });
        std::fs::write(m1.join("capture.json"), info.to_string()).unwrap();
    }

    #[test]
    fn cold_pooled_is_unchanged_refusing_under_floor_pools_and_gate_up() {
        let (src, inv, alloc, cap, out) = setup("pooled-unchanged", 20);
        // pooled down rows = 60 + 20 = 80 < floor 128: must still refuse
        write_routed_capture(&cap, 500, Some((1024, 128)), 300, 300, 60, 20);
        let pooled = Settings { cold: Cold::Pooled, ..settings() };
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &pooled).err().unwrap();
        assert!(err.contains("experts.0.down_proj: cold (80 pooled rows, floor 128)"), "{err}");
        assert!(err.contains("experts.1.down_proj: cold (80 pooled rows, floor 128)"), "{err}");

        // pooled down rows >= floor (320 >= 128), but expert 1 gate/up is cold (20 < 128):
        // `--cold pooled` must still cover routed down projections only and refuse gate/up
        write_routed_capture(&cap, 500, Some((1024, 128)), 300, 20, 300, 20);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &pooled).err().unwrap();
        assert!(err.contains("experts.1.gate_proj: cold"), "{err}");
        assert!(err.contains("experts.1.up_proj: cold"), "{err}");
        assert!(!err.contains("experts.1.down_proj"), "{err}");

        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn cold_shrink_refuses_priors_below_floor_and_non_routed_cold_linears() {
        let (src, inv, alloc, cap, out) = setup("shrink-refuse", 20);
        let shrink = Settings { cold: Cold::Shrink, ..settings() };

        // 1-row pooled_mid prior (1 + 0 = 1 < 128) and 1-row layer_input prior (< 128): must refuse both
        write_routed_capture(&cap, 500, Some((1, 128)), 300, 0, 1, 0);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &shrink).err().unwrap();
        assert!(err.contains("experts.1.gate_proj: cold: layer_input prior has 1 rows, under the floor of 128"), "{err}");
        assert!(err.contains("experts.1.down_proj: cold: pooled_mid prior has 1 rows, under the floor of 128"), "{err}");

        // 127-row priors (one row under floor 128): still refused
        write_routed_capture(&cap, 500, Some((127, 128)), 300, 20, 100, 27);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &shrink).err().unwrap();
        assert!(err.contains("experts.1.gate_proj: cold: layer_input prior has 127 rows, under the floor of 128"), "{err}");
        assert!(err.contains("experts.1.down_proj: cold: pooled_mid prior has 127 rows, under the floor of 128"), "{err}");

        // Missing layer_input prior for cold gate/up: refused
        write_routed_capture(&cap, 500, None, 300, 20, 300, 20);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &shrink).err().unwrap();
        assert!(err.contains("experts.1.gate_proj: cold") && err.contains("no layer-input"), "{err}");

        // Wrong-width layer_input prior (k = 64 != 128): refused
        write_routed_capture(&cap, 500, Some((1024, 64)), 300, 20, 300, 20);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &shrink).err().unwrap();
        assert!(err.contains("experts.1.gate_proj: cold") && err.contains("no layer-input"), "{err}");

        // Non-routed linear (attention) under floor: refused even with `--cold shrink`
        write_routed_capture(&cap, 20, Some((1024, 128)), 300, 20, 300, 20);
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &shrink).err().unwrap();
        assert!(err.contains("self_attn.q_proj: cold"), "{err}");

        // Zero-row statistic with `--floor 0`: refused (never divides by zero)
        write_routed_capture(&cap, 500, Some((1024, 128)), 300, 300, 300, 0);
        let zero_floor = Settings { floor: Some(0), cold: Cold::Shrink, ..settings() };
        let err = plan(&src, &inv, "i", &alloc, Some(&cap), &zero_floor).err().unwrap();
        assert!(err.contains("experts.1.down_proj: cold") && err.contains("floor 0"), "{err}");

        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn cold_shrink_combines_own_and_prior_for_gate_up_and_down() {
        let (src, inv, alloc, cap, out) = setup("shrink-ok", 20);
        // Expert 0 is hot (300 >= 128); expert 1 is cold (20 < 128) on both input and mid.
        // Priors satisfy the floor: layer_input = 1024 >= 128, pooled_mid = 300 + 20 = 320 >= 128.
        write_routed_capture(&cap, 500, Some((1024, 128)), 300, 20, 300, 20);
        let shrink = Settings { cold: Cold::Shrink, ..settings() };
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &shrink).unwrap();

        // Hot expert stays Own
        let e0_gate = p.tasks.iter().find(|t| t.key.ends_with("experts.0.gate_proj")).unwrap();
        assert!(matches!(e0_gate.stat, StatRef::Own { rows: 300, .. }));

        // Cold gate/up shrink toward layer_input
        let input_alpha = (128.0 - 20.0) / 1024.0;
        for proj in ["experts.1.gate_proj", "experts.1.up_proj"] {
            let t = p.tasks.iter().find(|t| t.key.ends_with(proj)).unwrap();
            assert_eq!(
                t.stat,
                StatRef::Shrunk {
                    module: 1,
                    qmap: "m.layers.0.mlp.experts.1.input".into(),
                    rows: 20,
                    prior_kind: "layer_input".into(),
                    prior_qmaps: vec!["m.layers.0.mlp.input".into()],
                    prior_rows: 1024,
                    alpha: input_alpha,
                    floor: 128,
                }
            );
        }

        // Cold down shrinks toward pooled_mid
        let mid_alpha = (128.0 - 20.0) / 320.0;
        let down = p.tasks.iter().find(|t| t.key.ends_with("experts.1.down_proj")).unwrap();
        assert_eq!(
            down.stat,
            StatRef::Shrunk {
                module: 1,
                qmap: "m.layers.0.mlp.experts.1.mid".into(),
                rows: 20,
                prior_kind: "pooled_mid".into(),
                prior_qmaps: vec!["m.layers.0.mlp.experts.0.mid".into(), "m.layers.0.mlp.experts.1.mid".into()],
                prior_rows: 320,
                alpha: mid_alpha,
                floor: 128,
            }
        );

        let mut enc = InspectEncoder::new(0, 0.025, false);
        let summary = run(&src, &p, Some(&cap), &out, &shrink, &mut enc).unwrap();
        assert_eq!(summary.encoded, 9);

        // gate and up of expert 1 share one prepared shrunk statistic and one encode_batch call
        assert!(enc.calls.contains(&("m.layers.0.mlp.experts.1.gate_proj".into(), 2)), "{:?}", enc.calls);
        let (in_rows, in_h) = enc.prepared.get("shrunk:m.layers.0.mlp.experts.1.input").unwrap();
        assert_eq!(*in_rows, 128);
        // own diag = 5.0, layer_input diag = 10.0
        assert!((in_h[0] - (5.0 + input_alpha as f32 * 10.0)).abs() < 1e-5, "got {}", in_h[0]);

        let (mid_rows, mid_h) = enc.prepared.get("shrunk:m.layers.0.mlp.experts.1.mid").unwrap();
        assert_eq!(*mid_rows, 128);
        // own diag = 4.0, pooled_mid diag = 3.0 + 4.0 = 7.0
        assert!((mid_h[0] - (4.0 + mid_alpha as f32 * 7.0)).abs() < 1e-5, "got {}", mid_h[0]);

        let rec = read_json(&part_paths(&out, &down.key).1).unwrap();
        assert_eq!(rec["statistic"]["kind"], "shrunk");
        assert_eq!(rec["statistic"]["prior"], "pooled_mid");
        assert_eq!(rec["statistic"]["effective_rows"], 128);
        assert_eq!(rec["statistic"]["alpha"], json!(mid_alpha));
        let manifest = read_json(&out.join("encode.json")).unwrap();
        assert_eq!(manifest["settings"], json!({"floor": "input width", "cold": "shrink", "missing_statistic": "identity"}));

        // Boundary case: prior_rows == floor (128 == 128) and zero-row cold expert (rows == 0)
        write_routed_capture(&cap, 500, Some((128, 128)), 300, 0, 128, 0);
        let p_boundary = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &shrink).unwrap();
        let e1_down = p_boundary.tasks.iter().find(|t| t.key.ends_with("experts.1.down_proj")).unwrap();
        assert_eq!(
            e1_down.stat,
            StatRef::Shrunk {
                module: 1,
                qmap: "m.layers.0.mlp.experts.1.mid".into(),
                rows: 0,
                prior_kind: "pooled_mid".into(),
                prior_qmaps: vec!["m.layers.0.mlp.experts.0.mid".into(), "m.layers.0.mlp.experts.1.mid".into()],
                prior_rows: 128,
                alpha: 1.0,
                floor: 128,
            }
        );

        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn cached_shrink_prior_matches_a_fresh_sum_bit_for_bit_across_two_cold_downs() {
        let (src, inv, alloc, cap, out) = setup("shrink-prior-cache", 20);
        // Both experts are cold on down (80 and 70 < 128); the pooled prior has 150 rows, at least the floor.
        write_routed_capture(&cap, 500, Some((1024, 128)), 300, 300, 80, 70);
        let shrink = Settings { cold: Cold::Shrink, ..settings() };
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &shrink).unwrap();
        let downs: Vec<&Task> =
            p.tasks.iter().filter(|t| t.key.ends_with("down_proj") && matches!(t.stat, StatRef::Shrunk { .. })).collect();
        assert_eq!(downs.len(), 2, "{:?}", downs.iter().map(|t| &t.key).collect::<Vec<_>>());
        let prior_qmaps = match &downs[0].stat {
            StatRef::Shrunk { prior_qmaps, .. } => prior_qmaps.clone(),
            other => panic!("expected shrunk down, got {other:?}"),
        };
        assert_eq!(
            prior_qmaps,
            match &downs[1].stat {
                StatRef::Shrunk { prior_qmaps, .. } => prior_qmaps.clone(),
                other => panic!("expected shrunk down, got {other:?}"),
            }
        );

        let hs = crate::capture_folder::hessians(&cap.join("m1")).unwrap();
        let fresh_prior = sum_qmaps(&hs, &prior_qmaps, downs[0].k0).unwrap();
        let mut enc = InspectEncoder::new(0, 0.025, false);
        run(&src, &p, Some(&cap), &out, &shrink, &mut enc).unwrap();

        for t in &downs {
            let fresh = read_stat(&hs, &t.stat, t.k0, t.k, None).unwrap();
            let cached = read_stat(&hs, &t.stat, t.k0, t.k, Some(&fresh_prior)).unwrap();
            let run_h = &enc.prepared.get(&t.stat.label(&t.key)).unwrap().1;
            let fresh_h = fresh.h_sum.as_ref().unwrap();
            let cached_h = cached.h_sum.as_ref().unwrap();
            assert_eq!(fresh_h.len(), cached_h.len());
            assert_eq!(fresh_h.len(), run_h.len());
            for i in 0..fresh_h.len() {
                assert_eq!(fresh_h[i].to_bits(), cached_h[i].to_bits(), "{} cached vs fresh at {i}", t.key);
                assert_eq!(fresh_h[i].to_bits(), run_h[i].to_bits(), "{} run vs fresh at {i}", t.key);
            }
        }
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn partly_finished_encode_resumes_and_encoder_tuning_is_in_encoder_description() {
        let (src, inv, alloc, cap, out) = setup("resume-compat", 200);
        let first_settings = Settings { limit: Some(3), ..settings() };
        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &first_settings).unwrap();

        // Simulate a partly finished encode folder created before this change:
        // `settings` has ONLY floor, cold, missing_statistic; `encoder` already holds sigma_reg and refit_guard.
        let mut default_enc = InspectEncoder::new(0, 0.025, false);
        assert_eq!(
            default_enc.describe(),
            json!({"encoder": "core", "seed": 0, "energy_order": true, "refit": true, "refit_guard": false, "sigma_reg": 0.025})
        );
        let part1 = run(&src, &p, Some(&cap), &out, &first_settings, &mut default_enc).unwrap();
        assert_eq!((part1.encoded, part1.remaining), (3, 6));

        let manifest = read_json(&out.join("encode.json")).unwrap();
        let keys: BTreeSet<&str> = manifest["settings"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, BTreeSet::from(["cold", "floor", "missing_statistic"]));
        assert!(manifest["settings"].get("sigma_reg").is_none());
        assert!(manifest["settings"].get("refit_guard").is_none());
        assert_eq!(manifest["encoder"]["sigma_reg"], 0.025);
        assert_eq!(manifest["encoder"]["refit_guard"], false);

        // Resuming the partly finished folder with default tuning succeeds and completes the remaining 6 linears
        let resume_settings = settings();
        let part2 = run(&src, &p, Some(&cap), &out, &resume_settings, &mut default_enc).unwrap();
        assert_eq!((part2.encoded, part2.resumed, part2.remaining), (6, 3, 0));

        // Changing sigma_reg or refit_guard is refused against the existing folder (via `encoder`) and alters the fingerprint
        let mut tuned_sigma = InspectEncoder::new(0, 0.125, false);
        let err = run(&src, &p, Some(&cap), &out, &resume_settings, &mut tuned_sigma).unwrap_err();
        assert!(err.contains("encoder:"), "{err}");
        let mut tuned_guard = InspectEncoder::new(0, 0.025, true);
        let err = run(&src, &p, Some(&cap), &out, &resume_settings, &mut tuned_guard).unwrap_err();
        assert!(err.contains("encoder:"), "{err}");

        let t0 = &p.tasks[0];
        let fp_default = Plan::fingerprint(t0, &default_enc.describe());
        assert_ne!(fp_default, Plan::fingerprint(t0, &tuned_sigma.describe()));
        assert_ne!(fp_default, Plan::fingerprint(t0, &tuned_guard.describe()));

        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }
}
