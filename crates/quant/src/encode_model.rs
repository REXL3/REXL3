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
//! the rank a full H needs) is refused unless `--cold pooled`, which uses the sum of the statistics of every routed expert's
//! down projection of the same unit for a routed down projection, and still refuses any other. A linear the capture has no
//! statistic for (the head, when the capture covered the decoder layers only) is refused unless `--missing-statistic identity`,
//! which encodes it against the identity (every input weighs the same, the plain weight error). Every record says which
//! statistic it used.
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
    /// One value per padded output channel; `None` weighs every output channel alike.
    pub out_sensitivity: Option<Vec<f32>>,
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
    /// Whether output-channel scales were used, when the encoder reports it.
    pub apply_out_scales: Option<bool>,
    /// The sensitivity/output-energy correlation ratio that auto output scaling tested, when present.
    pub out_scales_ratio: Option<f64>,
    /// Whether the refit result was kept, when the encoder reports it.
    pub refit_kept: Option<bool>,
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
    pub sigma_reg: Option<f64>,
    pub refit_guard: Option<bool>,
}

impl CoreEncoder {
    fn options(&self, bits: f64) -> crate::core::Options {
        let mut o = crate::core::Options::new(bits);
        if let Some(v) = self.sigma_reg {
            o.sigma_reg = v;
        }
        if let Some(v) = self.refit_guard {
            o.refit_guard = v;
        }
        o
    }
}

impl Encoder for CoreEncoder {
    type Prepared = crate::core::Prepared;

    fn prepare(&mut self, label: &str, stat: &Stat, bits: f64) -> Result<Self::Prepared, String> {
        let su = crate::core::signs_named(self.seed, &format!("su:{label}"), stat.k);
        let opts = self.options(bits);
        crate::core::prepare(&self.gpu, stat.h_sum.as_deref(), stat.k, stat.rows, &su, &opts).map_err(|e| e.to_string())
    }

    fn encode_batch(&mut self, prep: &Self::Prepared, items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
        let opts = self.options(bits);
        let b = opts.bits().map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(items.len());
        // one at a time: `core::quantize_batch` (same outputs, one batched rounding pass per shape) replaces this loop
        for (key, w) in items {
            let sv = crate::core::signs_named(self.seed, &format!("sv:{key}"), w.n);
            let t = crate::core::Tensor { weight: &w.w, k: w.k, n: w.n, out_sensitivity: w.out_sensitivity.as_deref() };
            let r = crate::core::quantize(&mut self.gpu, prep, &t, &sv, &opts).map_err(|e| e.to_string())?;
            out.push(Encoded {
                bits: b,
                suh: r.suh,
                svh: r.svh,
                trellis: r.trellis,
                proxy_err: Some(r.proxy_err),
                apply_out_scales: Some(r.apply_out_scales),
                out_scales_ratio: r.out_scales_ratio,
                refit_kept: Some(r.refit_kept),
            });
        }
        Ok(out)
    }

    fn describe(&self) -> Value {
        let o = self.options(4.0);
        json!({"encoder": "core", "seed": self.seed, "energy_order": o.energy_order, "refit": o.refit, "refit_guard": o.refit_guard,
               "sigma_reg": o.sigma_reg})
    }
}

/// What to do with a linear whose statistic has fewer rows than the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cold {
    Refuse,
    /// a routed expert's down projection takes its unit's pooled statistic; any other linear is still refused
    Pooled,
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
    /// override the encoder's Hessian damping (None: the core default)
    pub sigma_reg: Option<f64>,
    /// override the encoder's refit guard (None: the core default, off)
    pub refit_guard: Option<bool>,
}

impl Settings {
    fn json(&self) -> Value {
        let mut v = json!({
            "floor": self.floor.map(|f| json!(f)).unwrap_or(json!("input width")),
            "cold": match self.cold { Cold::Refuse => "refuse", Cold::Pooled => "pooled" },
            "missing_statistic": match self.missing { Missing::Refuse => "refuse", Missing::Identity => "identity" },
        });
        if let Some(x) = self.sigma_reg {
            v.as_object_mut().expect("settings object").insert("sigma_reg".into(), json!(x));
        }
        if let Some(x) = self.refit_guard {
            v.as_object_mut().expect("settings object").insert("refit_guard".into(), json!(x));
        }
        v
    }
}

/// Where a linear's statistic comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StatRef {
    /// its own qmap in module `module`
    Own { module: u64, qmap: String, rows: u64 },
    /// the sum of these qmaps of module `module` (a routed unit's down projections)
    Pooled { module: u64, qmaps: Vec<String>, rows: u64 },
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
            StatRef::Identity => json!({"kind": "identity"}),
        }
    }
    fn label(&self, key: &str) -> String {
        match self {
            StatRef::Own { qmap, .. } => qmap.clone(),
            StatRef::Pooled { qmaps, .. } => format!("pooled:{}", qmaps.first().map(String::as_str).unwrap_or("")),
            StatRef::Identity => format!("identity:{key}"),
        }
    }
    fn module(&self) -> Option<u64> {
        match self {
            StatRef::Own { module, .. } | StatRef::Pooled { module, .. } => Some(*module),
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
    /// Output rows singled out by the capture's output-sensitivity annotation, in source row numbering.
    pub output_sensitivity: Option<Vec<u32>>,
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

/// Token/output-row ids singled out by a capture module's `output_sensitivity` annotation. The accepted capture
/// form is either `{"kind": ..., "token_ids": [...]}` or a bare array; any other annotation is an error rather than
/// silently ignored.
fn output_sensitivity_ids(m: &Module, key: &str, outputs: usize) -> Result<Option<Vec<u32>>, String> {
    let Some(v) = m.info.get("output_sensitivity").and_then(|x| x.get(key)) else { return Ok(None) };
    let ids = if v.is_array() {
        v.as_array().expect("array")
    } else {
        match v.get("kind").and_then(Value::as_str) {
            Some("answer_token_ids") | None => {}
            Some(kind) => return Err(format!("{key}: unsupported output_sensitivity kind {kind:?}")),
        }
        v.get("token_ids").and_then(Value::as_array).ok_or_else(|| format!("{key}: output_sensitivity has no token_ids array"))?
    };
    let mut out = Vec::with_capacity(ids.len());
    for x in ids {
        let id = x.as_u64().ok_or_else(|| format!("{key}: output_sensitivity token id {x} is not an integer"))?;
        if id >= outputs as u64 {
            return Err(format!("{key}: output_sensitivity token id {id} outside its {outputs} output rows"));
        }
        out.push(u32::try_from(id).map_err(|_| format!("{key}: output_sensitivity token id {id}"))?);
    }
    out.sort_unstable();
    if out.is_empty() || out.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("{key}: output_sensitivity token ids must be nonempty and distinct"));
    }
    Ok(Some(out))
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
    // a routed unit's down projections, for the pooled statistic
    let mut unit_downs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for u in &inv.units {
        if let Unit::Routed { experts, .. } = u {
            let downs: Vec<String> = experts.iter().map(|e| e[2].key.clone()).collect();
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
                    let dense_lowp = crate::source::modelopt_dense_dims(src, &l.key);
                    match (src.shape(&t), dense_lowp) {
                        (_, Some((out, inp))) if (out, inp) == (n0, l.inputs) => WeightRef::Tensor(t),
                        (Some(sh), _) if sh == [n0, l.inputs] => WeightRef::Tensor(t),
                        (Some(sh), _) => {
                            problems.push(format!("{t}: shape {sh:?}, the inventory says [{n0}, {}]", l.inputs));
                            continue;
                        }
                        (None, _) => {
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
                Some((module, qmap, rows)) => match (s.cold, unit_downs.get(&l.key)) {
                    (Cold::Pooled, Some(downs)) => {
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
                    _ => {
                        problems.push(format!(
                            "{}: cold: qmap {qmap} has {rows} rows, under the floor of {floor} (add calibration rows, lower --floor, or --cold pooled for routed down projections)",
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
            let output_sensitivity = match stat.module() {
                Some(m) => output_sensitivity_ids(&modules[&m], &l.key, l.outputs)?,
                None => None,
            };
            tasks.push(Task {
                key: l.key.clone(),
                k: pad(l.inputs),
                n: pad(l.outputs),
                k0: l.inputs,
                n0,
                bits,
                weight,
                stat,
                output_sensitivity,
            });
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
                       "output_sensitivity": t.output_sensitivity.clone(), "encoder": encoder});
        sha256_bytes(serde_json::to_string(&v).expect("json").as_bytes())
    }
}

/// The weight of `t`, transposed to `k x n` and zero-padded.
pub fn read_weight(src: &Source, t: &Task) -> Result<Weight, String> {
    let io = |e: std::io::Error| format!("{}: {e}", t.key);
    let rows: Vec<f32> = match &t.weight {
        WeightRef::Tensor(name) => match src.dtype(name) {
            Some("BF16") | Some("F16") | Some("F32") => src.f32(name).map_err(io)?,
            Some("F8_E4M3") | Some("U8") => {
                let base = name.strip_suffix(".weight").unwrap_or(&t.key);
                crate::source::modelopt_dense(src, base, t.n0, t.k0).map_err(io)?.data
            }
            other => return Err(format!("{}: source dtype {other:?} is not BF16, F16, F32 or dense ModelOpt FP8/NVFP4", t.key)),
        },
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
    let out_sensitivity = t.output_sensitivity.as_ref().map(|ids| {
        let mut v = vec![0f32; t.n];
        for &id in ids {
            v[id as usize] = 1.0;
        }
        v
    });
    Ok(Weight { k: t.k, n: t.n, w, out_sensitivity })
}

/// The statistic of `stat` for a linear of `k0` inputs, padded to `k`.
fn read_stat(modules_h: &BTreeMap<String, Vec<f32>>, stat: &StatRef, k0: usize, k: usize) -> Result<Stat, String> {
    let padded = |h: &[f32]| {
        let mut out = vec![0f32; k * k];
        for i in 0..k0 {
            out[i * k..i * k + k0].copy_from_slice(&h[i * k0..i * k0 + k0]);
        }
        out
    };
    let get = |q: &str| -> Result<&Vec<f32>, String> {
        let h = modules_h.get(q).ok_or_else(|| format!("qmap {q}: not in hessians.safetensors"))?;
        if h.len() != k0 * k0 {
            return Err(format!("qmap {q}: {} values, a linear of {k0} inputs needs [{k0}, {k0}]", h.len()));
        }
        if let Some(i) = h.iter().position(|v| !v.is_finite()) {
            return Err(format!("qmap {q}: element {i} is not finite"));
        }
        Ok(h)
    };
    match stat {
        StatRef::Own { qmap, rows, .. } => Ok(Stat { k, rows: *rows, h_sum: Some(padded(get(qmap)?)) }),
        StatRef::Pooled { qmaps, rows, .. } => {
            let mut sum = vec![0f32; k0 * k0];
            for q in qmaps {
                for (s, v) in sum.iter_mut().zip(get(q)?) {
                    *s += *v;
                }
            }
            Ok(Stat { k, rows: *rows, h_sum: Some(padded(&sum)) })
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
        "statistic": t.stat.json(), "proxy_err": enc.proxy_err, "apply_out_scales": enc.apply_out_scales,
        "out_scales_ratio": enc.out_scales_ratio, "refit_kept": enc.refit_kept, "seconds": seconds, "encoder": encoder,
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
        }
        let empty = BTreeMap::new();
        let hs = loaded.as_ref().filter(|(lm, _)| *lm == m).map(|(_, h)| h).unwrap_or(&empty);
        let first = tasks[0];
        let stat = read_stat(hs, &first.stat, first.k0, first.k).map_err(|e| format!("{}: {e}", first.key))?;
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
                    apply_out_scales: None,
                    out_scales_ratio: None,
                    refit_kept: None,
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

    fn settings() -> Settings {
        Settings { floor: None, cold: Cold::Refuse, missing: Missing::Identity, limit: None, sigma_reg: None, refit_guard: None }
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
    fn capture_output_sensitivity_reaches_the_weight_encoder_as_sparse_output_rows() {
        let (src, inv, alloc, cap, out) = setup("sensitivity", 200);
        let m1 = cap.join("m1");
        let mut hs = capture_folder::hessians(&m1).unwrap();
        hs.insert("lm_head.input".into(), (0..128 * 128).map(|i| if i / 128 == i % 128 { 5.0 } else { 0.01 }).collect());
        let hp: Vec<Part> = hs.iter().map(|(q, h)| Part::f32(q.clone(), vec![128, 128], h)).collect();
        write_safetensors(&m1.join("hessians.safetensors"), &hp, None).unwrap();
        let cj = m1.join("capture.json");
        let mut info: Value = serde_json::from_str(&std::fs::read_to_string(&cj).unwrap()).unwrap();
        info["qmaps"]["lm_head.input"] = json!({"count": 500, "dropped": 0, "k": 128});
        info["readers"]["lm_head.input"] = json!(["lm_head"]);
        info["output_sensitivity"] = json!({"lm_head": {"kind": "answer_token_ids", "token_ids": [5, 17]}});
        std::fs::write(&cj, info.to_string()).unwrap();

        let p = plan(&src, &inv, "sha256:inv", &alloc, Some(&cap), &settings()).unwrap();
        let head = p.tasks.iter().find(|t| t.key == "lm_head").unwrap();
        assert!(matches!(head.stat, StatRef::Own { module: 1, .. }));
        assert_eq!(head.output_sensitivity, Some(vec![5, 17]));
        let w = read_weight(&src, head).unwrap();
        let sensitivity = w.out_sensitivity.as_ref().unwrap();
        assert_eq!(sensitivity.len(), 256);
        assert_eq!(sensitivity.iter().filter(|&&x| x == 1.0).count(), 2);
        assert_eq!((sensitivity[5], sensitivity[17], sensitivity[6], sensitivity[255]), (1.0, 1.0, 0.0, 0.0));
        let mut changed = head.clone();
        changed.output_sensitivity = Some(vec![6, 17]);
        assert_ne!(Plan::fingerprint(head, &json!({"encoder": "x"})), Plan::fingerprint(&changed, &json!({"encoder": "x"})));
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
}
