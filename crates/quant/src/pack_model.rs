//! The pack writer (`rexl3-quant pack`): a servable pack from the source checkpoint, the encode stage's parts store
//! (`crate::encode_model`) and the family's pack layout (`rexl3-serve --pack-layout --model SRC`, schema
//! [`LAYOUT_SCHEMA`]). The layout is the family's own declaration, the one its loader's closed-world check reads, so the pack
//! holds exactly the tensors the loader binds, in its order:
//!
//! - an `exl3` entry: the linear's four parts from the parts store, checked against the layout's `k` and `n` and a width the
//!   layout lists;
//! - a `stored` entry: the source tensor of that name, checked against the layout's shape, written in the layout's `write` dtype
//!   (as stored when it names none). A floating-point conversion rounds once to nearest; a value it cannot hold (out of range)
//!   is refused by name, and the values it rounds are counted in the report;
//! - an `exl3_or_stored` entry: the parts when the store has them, the source's `<name>.weight` otherwise.
//!
//! A part the layout does not declare is refused (an allocation and a family that disagree are an error, not a smaller pack).
//! The folder gets `config.json` (the source's, with a `quantization_config` naming `quant_method: exl3` and what the
//! quantizer did), the shards and `model.safetensors.index.json`, the side files the source has (the chat template, the
//! tokenizer, the generation, processor and preprocessor configs) copied as they are, and `rexl3-pack.json`: the inputs'
//! identities, each shard's SHA-256 and the conversion counts. Its name ends in [`crate::PACK_SUFFIX`].

use crate::encode_model::{part_paths, MANIFEST_SCHEMA, PART_SCHEMA};
use crate::source::{dtype_bytes, Source};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const LAYOUT_SCHEMA: &str = "rexl3.pack-layout.v1";
pub const REPORT_SCHEMA: &str = "rexl3.pack.v1";
/// The files a pack carries from the source when the source has them, as they are.
pub const SIDE_FILES: [&str; 10] = [
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "decision.json",
    "decision_template.jinja",
];
/// The shard size a pack is split at, unless told otherwise.
pub const SHARD_BYTES: u64 = 8 << 30;

/// One tensor of a layout.
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    Exl3 { name: String, role: String, k: usize, n: usize },
    Stored { name: String, role: String, shape: Vec<usize>, dtypes: Vec<String>, write: Option<String> },
    Exl3OrStored { name: String, role: String, k: usize, n: usize },
}

/// A family's pack layout, as exported.
#[derive(Clone, Debug)]
pub struct Layout {
    pub family: String,
    pub sha256: String,
    pub bits: Vec<usize>,
    pub entries: Vec<Entry>,
}

impl Layout {
    pub fn parse(v: &Value) -> Result<Layout, String> {
        if v["schema"] != LAYOUT_SCHEMA {
            return Err(format!("layout: schema {}, this build reads {LAYOUT_SCHEMA}", v["schema"]));
        }
        let s =
            |e: &Value, k: &str| e[k].as_str().map(str::to_string).ok_or_else(|| format!("layout: an entry has no `{k}`: {e}"));
        let u =
            |e: &Value, k: &str| e[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("layout: an entry has no `{k}`: {e}"));
        let mut entries = Vec::new();
        for e in v["tensors"].as_array().ok_or("layout: no `tensors`")? {
            let (name, role) = (s(e, "name")?, e["role"].as_str().unwrap_or("").to_string());
            entries.push(match e["kind"].as_str() {
                Some("exl3") => Entry::Exl3 { name, role, k: u(e, "k")?, n: u(e, "n")? },
                Some("exl3_or_stored") => Entry::Exl3OrStored { name, role, k: u(e, "k")?, n: u(e, "n")? },
                Some("stored") => Entry::Stored {
                    name,
                    role,
                    shape: e["shape"]
                        .as_array()
                        .ok_or("layout: a stored entry has no shape")?
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect(),
                    dtypes: e["dtypes"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect(),
                    write: e["write"].as_str().map(str::to_string),
                },
                k => return Err(format!("layout: {name}: kind {k:?} is not one this build writes")),
            });
        }
        let bits = v["exl3"]["trellis"]["bits"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .map(|b| b as usize)
            .collect::<Vec<_>>();
        if bits.is_empty() {
            return Err("layout: no `exl3.trellis.bits`".into());
        }
        Ok(Layout {
            family: v["family"].as_str().unwrap_or("").to_string(),
            sha256: v["sha256"].as_str().unwrap_or("").to_string(),
            bits,
            entries,
        })
    }
}

/// Where a tensor of the pack comes from.
#[derive(Clone, Debug)]
enum From {
    /// a part file of the store, and the tensor in it
    Part(PathBuf, String),
    /// a source tensor, converted to `dtype` (`None`: as stored)
    Source(String, Option<String>),
}

#[derive(Clone, Debug)]
struct Planned {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: u64,
    from: From,
}

/// What a pack writer is told.
pub struct Job<'a> {
    pub source: &'a Source,
    pub source_dir: &'a Path,
    pub layout: &'a Layout,
    pub parts: &'a Path,
    /// the pack folder's parent
    pub out: &'a Path,
    /// the pack's name, without the suffix (added)
    pub name: &'a str,
    pub shard_bytes: u64,
}

/// The pack's folder name: `name` with [`crate::PACK_SUFFIX`] (not doubled).
pub fn folder_name(name: &str) -> String {
    if name.ends_with(crate::PACK_SUFFIX) {
        name.to_string()
    } else {
        format!("{name}{}", crate::PACK_SUFFIX)
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// The tensors of the pack and the widths of its linears, checked against the layout, the store and the source; or every
/// problem, by name. Reads headers and part records only.
/// An EXL3 linear of the pack: key, role, k, n, bits.
type Linear = (String, String, usize, usize, usize);

fn plan(job: &Job) -> Result<(Vec<Planned>, Vec<Linear>), Vec<String>> {
    let (src, l) = (job.source, job.layout);
    let mut out = Vec::new();
    let mut linears = Vec::new();
    let mut problems = Vec::new();
    let mut declared = std::collections::BTreeSet::new();
    let mut exl3 = |name: &str, role: &str, k: usize, n: usize, out: &mut Vec<Planned>, problems: &mut Vec<String>| -> bool {
        let (file, rec) = part_paths(job.parts, name);
        if !file.is_file() {
            return false;
        }
        let r = match read_json(&rec) {
            Ok(r) if r["schema"] == PART_SCHEMA => r,
            Ok(_) | Err(_) => {
                problems.push(format!("{name}: the part has no record (an interrupted encode: run it again)"));
                return true;
            }
        };
        let part = match Source::open(&file) {
            Ok(p) => p,
            Err(e) => {
                problems.push(format!("{name}: {e}"));
                return true;
            }
        };
        let tr = part.shape(&format!("{name}.trellis")).unwrap_or(&[]).to_vec();
        let bits = tr.get(2).map(|d| d / 16).unwrap_or(0);
        if tr.len() != 3 || tr[0] * 16 != k || tr[1] * 16 != n || tr[2] % 16 != 0 || !l.bits.contains(&bits) {
            problems.push(format!(
                "{name}: the part's trellis is {tr:?}; the layout needs [{}, {}, 16 x bits] with bits in {:?}",
                k / 16,
                n / 16,
                l.bits
            ));
            return true;
        }
        if r["file_sha256"].as_str() != sha256_file(&file).ok().as_deref() {
            problems.push(format!("{name}: the part's file is not the one its record names"));
            return true;
        }
        for (suffix, dtype, shape) in
            [("trellis", "I16", tr.clone()), ("suh", "F16", vec![k]), ("svh", "F16", vec![n]), ("mul1", "I32", vec![])]
        {
            let t = format!("{name}.{suffix}");
            match (part.dtype(&t), part.shape(&t)) {
                (Some(d), Some(s)) if d == dtype && s == shape.as_slice() => {}
                (d, s) => {
                    problems.push(format!("{t}: {d:?} {s:?} in the part, the layout needs {dtype} {shape:?}"));
                    continue;
                }
            }
            let bytes = part.bytes(&t).unwrap_or(0);
            out.push(Planned { name: t.clone(), dtype: dtype.into(), shape, bytes, from: From::Part(file.clone(), t) });
        }
        linears.push((name.to_string(), role.to_string(), k, n, bits));
        true
    };
    for e in &l.entries {
        match e {
            Entry::Exl3 { name, role, k, n } => {
                declared.insert(name.clone());
                if !exl3(name, role, *k, *n, &mut out, &mut problems) {
                    problems
                        .push(format!("{name}: no part in the store (the allocation kept it, or the encode has not reached it)"));
                }
            }
            Entry::Exl3OrStored { name, role, k, n } => {
                declared.insert(name.clone());
                if !exl3(name, role, *k, *n, &mut out, &mut problems) {
                    let w = format!("{name}.weight");
                    match (src.dtype(&w), src.shape(&w)) {
                        (Some(d), Some(s)) if matches!(d, "BF16" | "F16" | "F32") && s == [*n, *k] => out.push(Planned {
                            name: w.clone(),
                            dtype: d.into(),
                            shape: s.to_vec(),
                            bytes: src.bytes(&w).unwrap_or(0),
                            from: From::Source(w, None),
                        }),
                        (d, s) => problems.push(format!("{w}: {d:?} {s:?} in the source, the layout needs a float [{n}, {k}]")),
                    }
                }
            }
            Entry::Stored { name, shape, dtypes, write, .. } => match (src.dtype(name), src.shape(name)) {
                (Some(d), Some(s)) if s == shape.as_slice() => {
                    let to = write.clone().unwrap_or_else(|| d.to_string());
                    let float = |x: &str| matches!(x, "BF16" | "F16" | "F32");
                    if !dtypes.contains(&to) {
                        problems.push(format!("{name}: would be written {to}, the layout accepts {dtypes:?}"));
                    } else if to != d && !(float(d) && float(&to)) {
                        problems.push(format!("{name}: {d} in the source cannot be written {to}"));
                    } else {
                        let n: u64 = shape.iter().map(|&x| x as u64).product();
                        out.push(Planned {
                            name: name.clone(),
                            dtype: to.clone(),
                            shape: shape.clone(),
                            bytes: n * dtype_bytes(&to).unwrap_or(0) as u64,
                            from: From::Source(name.clone(), (to != d).then_some(to)),
                        });
                    }
                }
                (Some(_), Some(s)) => problems.push(format!("{name}: shape {s:?} in the source, the layout needs {shape:?}")),
                _ => problems.push(format!("{name}: not in the source")),
            },
        }
    }
    // a part for a linear the layout does not declare: the allocation encoded what the family does not bind
    if let Ok(rd) = std::fs::read_dir(job.parts.join("parts")) {
        let mut extra: Vec<String> = rd
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|f| f.strip_suffix(".safetensors").map(str::to_string))
            .filter(|k| !declared.contains(k))
            .collect();
        extra.sort();
        for k in extra.iter().take(5) {
            problems.push(format!("{k}: encoded, but the {} layout does not declare it as an EXL3 linear", l.family));
        }
        if extra.len() > 5 {
            problems.push(format!("... and {} more parts outside the layout", extra.len() - 5));
        }
    }
    if problems.is_empty() {
        Ok((out, linears))
    } else {
        Err(problems)
    }
}

/// The problems of a plan, the first ten named.
fn problems(e: Vec<String>) -> String {
    let more = if e.len() > 10 { format!("; ... and {} more", e.len() - 10) } else { String::new() };
    format!("{} problem(s): {}{more}", e.len(), e[..e.len().min(10)].join("; "))
}

/// What [`check`] and [`write`] found.
pub struct Checked {
    pub tensors: usize,
    pub bytes: u64,
    pub linears: usize,
}

/// Checks that a pack can be written (every declared tensor has its part or its source tensor, in a form the layout accepts),
/// reading headers and records only.
pub fn check(job: &Job) -> Result<Checked, String> {
    let (p, l) = plan(job).map_err(problems)?;
    Ok(Checked { tensors: p.len(), bytes: p.iter().map(|t| t.bytes).sum(), linears: l.len() })
}

/// A float tensor's values in `to`, rounded once to nearest; the count of values rounded, or why it cannot be held.
fn convert(raw: &crate::source::Raw, to: &str, name: &str) -> Result<(Vec<u8>, u64), String> {
    let v = raw.to_f32().map_err(|e| format!("{name}: {e}"))?;
    let mut rounded = 0u64;
    let mut out = Vec::with_capacity(v.len() * dtype_bytes(to).unwrap_or(4));
    for (i, x) in v.iter().enumerate() {
        let x = *x as f64;
        let (bits, back) = match to {
            "F16" => {
                let h = gb_exl3::f16::f64_to_f16(x);
                (h, gb_exl3::f16::f16_to_f64(h))
            }
            "BF16" => {
                let h = gb_exl3::f16::f64_to_bf16(x);
                (h, f32::from_bits((h as u32) << 16) as f64)
            }
            "F32" => {
                out.extend_from_slice(&(x as f32).to_le_bytes());
                continue;
            }
            _ => return Err(format!("{name}: cannot write {to}")),
        };
        if x.is_finite() && !back.is_finite() {
            return Err(format!("{name}: element {i} ({x}) is out of the range of {to}"));
        }
        if back != x && !(x.is_nan() && back.is_nan()) {
            rounded += 1;
        }
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok((out, rounded))
}

fn shard_name(i: usize, n: usize) -> String {
    format!("model-{:05}-of-{:05}.safetensors", i + 1, n)
}

/// The facts of the pack's `quantization_config`: what the family reads (`quant_method`) and what the quantizer did.
fn quantization_config(linears: &[Linear], parts: &Path, layout: &Layout) -> Value {
    let (mut bits_sum, mut params) = (0f64, 0f64);
    let mut head = None;
    for (_, role, k, n, b) in linears {
        bits_sum += (*k * *n * *b) as f64;
        params += (*k * *n) as f64;
        if role == "head" {
            head = Some(*b);
        }
    }
    let manifest = read_json(&parts.join("encode.json")).unwrap_or(Value::Null);
    let mut q = json!({
        "quant_method": "exl3",
        "version": env!("CARGO_PKG_VERSION"),
        "bits": if params > 0.0 { (bits_sum / params * 100.0).round() / 100.0 } else { 0.0 },
        "codebook": "mul1",
        "quantizer": {
            "tool": "rexl3-quant",
            "version": env!("CARGO_PKG_VERSION"),
            "encoder": manifest["encoder"],
            "allocation": manifest["inputs"]["allocation"],
            "layout_sha256": layout.sha256,
        },
    });
    if let Some(h) = head {
        q["head_bits"] = json!(h);
    }
    q
}

/// Nemotron Decision's activation quantizers, carried forward from the ModelOpt source after the source's scale
/// tensors themselves are dropped. The EXL3 weight no longer says whether the checkpoint trained that projection for
/// FP8 or NVFP4 activation quantization, so the pack records the mode and static input scale of every linear by name.
fn decision_activation(job: &Job) -> Result<Option<Value>, String> {
    if job.layout.family != "nemotron_decision" {
        return Ok(None);
    }
    let scalar = |name: &str| -> Result<f32, String> {
        let v = job.source.f32(name).map_err(|e| format!("{name}: {e}"))?;
        match v.as_slice() {
            [x] if x.is_finite() && *x > 0.0 => Ok(*x),
            _ => Err(format!("{name}: not one positive finite scalar")),
        }
    };
    let mut projections = Map::new();
    for e in &job.layout.entries {
        let Entry::Exl3 { name, role, .. } = e else { continue };
        if !matches!(role.as_str(), "attention" | "mlp" | "head") {
            continue;
        }
        let mut one = Map::new();
        if role == "head" {
            one.insert("mode".into(), json!("plain"));
        } else {
            let weight = format!("{name}.weight");
            match job.source.dtype(&weight).ok_or_else(|| format!("{weight}: missing"))? {
                "F8_E4M3" => {
                    one.insert("mode".into(), json!("fp8"));
                    one.insert("input_scale".into(), json!(scalar(&format!("{name}.input_scale"))?));
                }
                "U8" => {
                    one.insert("mode".into(), json!("nvfp4"));
                    one.insert("input_scale".into(), json!(scalar(&format!("{name}.input_scale"))?));
                }
                "BF16" | "F16" | "F32" => {
                    one.insert("mode".into(), json!("plain"));
                }
                d => return Err(format!("{weight}: dtype {d} is not a decision source projection")),
            }
        }
        projections.insert(name.clone(), Value::Object(one));
    }
    if projections.is_empty() {
        return Err("nemotron_decision layout: no linear projections for decision_activation".into());
    }
    Ok(Some(json!({"version": 1, "projections": projections})))
}

/// Writes the pack. Returns its folder.
pub fn write(job: &Job) -> Result<PathBuf, String> {
    let manifest = read_json(&job.parts.join("encode.json"))?;
    if manifest["schema"] != MANIFEST_SCHEMA || manifest["summary"]["complete"] != true {
        return Err(format!("{}: the encode is not complete (run it to the end first)", job.parts.display()));
    }
    let (planned, linears) = plan(job).map_err(problems)?;
    let dir = job.out.join(folder_name(job.name));
    if dir.exists() {
        return Err(format!("{}: exists; a pack is written once (remove it or choose another name)", dir.display()));
    }
    let tmp = job.out.join(format!(".{}.partial", folder_name(job.name)));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    // shards in layout order, each up to the shard size (a tensor larger than it gets a shard of its own)
    let mut shards: Vec<Vec<&Planned>> = vec![vec![]];
    let mut size = 0u64;
    for t in &planned {
        if size > 0 && size + t.bytes > job.shard_bytes {
            shards.push(vec![]);
            size = 0;
        }
        shards.last_mut().expect("one shard").push(t);
        size += t.bytes;
    }
    let mut weight_map = Map::new();
    let mut files = Vec::new();
    let mut rounded = Map::new();
    let total: u64 = planned.iter().map(|t| t.bytes).sum();
    for (i, shard) in shards.iter().enumerate() {
        let fname = shard_name(i, shards.len());
        let mut header = Map::new();
        let mut off = 0u64;
        for t in shard {
            header.insert(t.name.clone(), json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + t.bytes]}));
            off += t.bytes;
            weight_map.insert(t.name.clone(), json!(fname));
        }
        let mut h = serde_json::to_vec(&Value::Object(header)).expect("json");
        while h.len() % 8 != 0 {
            h.push(b' ');
        }
        let path = tmp.join(&fname);
        let mut f = BufWriter::new(std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?);
        let w = |f: &mut BufWriter<std::fs::File>, b: &[u8]| f.write_all(b).map_err(|e| format!("{}: {e}", path.display()));
        w(&mut f, &(h.len() as u64).to_le_bytes())?;
        w(&mut f, &h)?;
        for t in shard {
            let bytes = match &t.from {
                From::Part(file, name) => Source::open(file).and_then(|p| p.raw(name)).map_err(|e| format!("{name}: {e}"))?.bytes,
                From::Source(name, None) => job.source.raw(name).map_err(|e| format!("{name}: {e}"))?.bytes,
                From::Source(name, Some(to)) => {
                    let raw = job.source.raw(name).map_err(|e| format!("{name}: {e}"))?;
                    let (b, r) = convert(&raw, to, name)?;
                    if r > 0 {
                        rounded
                            .insert(name.clone(), json!({"to": to, "rounded": r, "of": b.len() / dtype_bytes(to).unwrap_or(2)}));
                    }
                    b
                }
            };
            if bytes.len() as u64 != t.bytes {
                return Err(format!("{}: {} bytes, planned {}", t.name, bytes.len(), t.bytes));
            }
            w(&mut f, &bytes)?;
        }
        f.flush().map_err(|e| format!("{}: {e}", path.display()))?;
        drop(f);
        files.push(json!({"file": fname, "bytes": std::fs::metadata(&path).map_err(|e| e.to_string())?.len(), "sha256": sha256_file(&path)?}));
    }
    let index = json!({"metadata": {"total_size": total}, "weight_map": weight_map});
    std::fs::write(tmp.join("model.safetensors.index.json"), serde_json::to_string_pretty(&index).expect("json") + "\n")
        .map_err(|e| e.to_string())?;
    // config.json: the source's, with the quantization the pack holds
    let mut config = read_json(&job.source_dir.join("config.json"))?;
    let obj = config.as_object_mut().ok_or("config.json is not an object")?;
    let mut qc = quantization_config(&linears, job.parts, job.layout);
    if let Some(da) = decision_activation(job)? {
        qc["decision_activation"] = da;
    }
    obj.insert("quantization_config".into(), qc);
    std::fs::write(tmp.join("config.json"), serde_json::to_string_pretty(&config).expect("json") + "\n")
        .map_err(|e| e.to_string())?;
    let mut side = Vec::new();
    for f in SIDE_FILES {
        let p = job.source_dir.join(f);
        if p.is_file() {
            std::fs::copy(&p, tmp.join(f)).map_err(|e| format!("{}: {e}", p.display()))?;
            side.push(json!({"file": f, "sha256": sha256_file(&p)?}));
        }
    }
    let report = json!({
        "schema": REPORT_SCHEMA,
        "name": folder_name(job.name),
        "family": job.layout.family,
        "layout_sha256": job.layout.sha256,
        "encode": {"inputs": manifest["inputs"], "settings": manifest["settings"], "encoder": manifest["encoder"]},
        "source_config_sha256": sha256_file(&job.source_dir.join("config.json"))?,
        "linears": linears.len(),
        "tensors": planned.len(),
        "bytes": total,
        "shards": files,
        "side_files": side,
        "rounded_conversions": rounded,
    });
    std::fs::write(tmp.join("rexl3-pack.json"), serde_json::to_string_pretty(&report).expect("json") + "\n")
        .map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{write_safetensors, Part};

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rexl3-packw-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn bf16(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    /// A layout of one EXL3 linear (`a.q`, 128 -> 256), the head (128 -> 256), a router stored F16 from a BF16 source, a norm
    /// as stored, and a tower tensor as stored.
    fn layout() -> Value {
        json!({
            "schema": LAYOUT_SCHEMA, "family": "toy", "sha256": "sha256:layout",
            "exl3": {"trellis": {"bits": [1, 2, 3, 4, 5, 6, 7, 8]}},
            "tensors": [
                {"name": "a.q", "kind": "exl3", "role": "attention", "k": 128, "n": 256},
                {"name": "lm_head", "kind": "exl3", "role": "head", "k": 128, "n": 256},
                {"name": "a.gate.weight", "kind": "stored", "role": "router", "shape": [4, 128], "dtypes": ["F16"], "write": "F16"},
                {"name": "a.norm.weight", "kind": "stored", "role": "norm", "shape": [128], "dtypes": ["BF16"], "write": "BF16"},
                {"name": "visual.fc.weight", "kind": "stored", "role": "vision", "shape": [8, 8], "dtypes": ["BF16"], "write": "BF16"},
            ],
        })
    }

    /// The source checkpoint, and a complete parts store with `a.q` at 4 bits and the head at 6.
    fn fixture(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
        let d = tmp(tag);
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let gate: Vec<f32> = (0..512).map(|i| (i as f32 - 256.0) / 64.0).collect();
        write_safetensors(
            &src.join("model.safetensors"),
            &[
                Part { name: "a.q.weight".into(), dtype: "BF16", shape: vec![256, 128], bytes: bf16(&vec![0.5; 256 * 128]) },
                Part { name: "lm_head.weight".into(), dtype: "BF16", shape: vec![256, 128], bytes: bf16(&vec![0.25; 256 * 128]) },
                Part { name: "a.gate.weight".into(), dtype: "BF16", shape: vec![4, 128], bytes: bf16(&gate) },
                Part { name: "a.norm.weight".into(), dtype: "BF16", shape: vec![128], bytes: bf16(&[1.0; 128]) },
                Part { name: "visual.fc.weight".into(), dtype: "BF16", shape: vec![8, 8], bytes: bf16(&[2.0; 64]) },
            ],
            None,
        )
        .unwrap();
        std::fs::write(src.join("config.json"), r#"{"model_type": "toy", "architectures": ["Toy"]}"#).unwrap();
        std::fs::write(src.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(src.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let parts = d.join("parts");
        std::fs::create_dir_all(parts.join("parts")).unwrap();
        for (key, bits) in [("a.q", 4usize), ("lm_head", 6)] {
            write_part(&parts, key, 128, 256, bits);
        }
        std::fs::write(
            parts.join("encode.json"),
            json!({"schema": MANIFEST_SCHEMA, "inputs": {"allocation": {"policy": "uniform-by-role", "sha256": "sha256:a"}},
                   "settings": {}, "encoder": {"encoder": "host-test"}, "summary": {"complete": true}})
            .to_string(),
        )
        .unwrap();
        (src, parts, d.join("packs"))
    }

    fn write_part(parts: &Path, key: &str, k: usize, n: usize, bits: usize) {
        let (file, rec) = part_paths(parts, key);
        write_safetensors(
            &file,
            &[
                Part::i16(format!("{key}.trellis"), vec![k / 16, n / 16, 16 * bits], &vec![7; (k / 16) * (n / 16) * 16 * bits]),
                Part::f16(format!("{key}.suh"), vec![k], &vec![0x3c00; k]),
                Part::f16(format!("{key}.svh"), vec![n], &vec![0x3c00; n]),
                Part::i32_scalar(format!("{key}.mul1"), crate::core::MUL1_MARKER),
            ],
            None,
        )
        .unwrap();
        std::fs::write(rec, json!({"schema": PART_SCHEMA, "key": key, "file_sha256": sha256_file(&file).unwrap()}).to_string())
            .unwrap();
    }

    fn job<'a>(src: &'a Source, sdir: &'a Path, l: &'a Layout, parts: &'a Path, out: &'a Path, shard: u64) -> Job<'a> {
        Job { source: src, source_dir: sdir, layout: l, parts, out, name: "Toy-EXL3", shard_bytes: shard }
    }

    #[test]
    fn a_pack_holds_exactly_the_layouts_tensors_in_its_dtypes_with_its_config_and_side_files() {
        let (sdir, parts, out) = fixture("write");
        let (src, l) = (Source::open(&sdir).unwrap(), Layout::parse(&layout()).unwrap());
        // a small shard size: the pack is split, every tensor in one shard and the index naming it
        let dir = write(&job(&src, &sdir, &l, &parts, &out, 40_000)).unwrap();
        assert_eq!(dir.file_name().unwrap().to_str().unwrap(), "Toy-EXL3-SAGE-REXL3");
        let pack = Source::open(&dir).unwrap();
        let names: Vec<&String> = pack.names().collect();
        assert_eq!(names.len(), 4 + 4 + 3);
        assert_eq!(pack.dtype("a.gate.weight"), Some("F16"));
        assert_eq!(pack.dtype("visual.fc.weight"), Some("BF16"));
        assert_eq!(pack.shape("lm_head.trellis").unwrap(), [8, 16, 96]);
        // the router went BF16 -> F16 exactly (its values are multiples of 1/64 in range)
        let g = pack.raw("a.gate.weight").unwrap().to_f32().unwrap();
        assert_eq!(g[0], -4.0);
        let index = read_json(&dir.join("model.safetensors.index.json")).unwrap();
        assert_eq!(index["weight_map"].as_object().unwrap().len(), 11);
        let shards: std::collections::BTreeSet<&str> =
            index["weight_map"].as_object().unwrap().values().filter_map(Value::as_str).collect();
        assert!(shards.len() > 1, "{shards:?}");
        let cfg = read_json(&dir.join("config.json")).unwrap();
        assert_eq!(cfg["quantization_config"]["quant_method"], "exl3");
        assert_eq!(cfg["quantization_config"]["bits"], 5.0);
        assert_eq!(cfg["quantization_config"]["head_bits"], 6);
        assert_eq!(cfg["model_type"], "toy");
        assert!(dir.join("tokenizer.json").is_file() && dir.join("chat_template.jinja").is_file());
        let rep = read_json(&dir.join("rexl3-pack.json")).unwrap();
        assert_eq!((rep["linears"].clone(), rep["rounded_conversions"].clone()), (json!(2), json!({})));
        // a pack is written once
        assert!(write(&job(&src, &sdir, &l, &parts, &out, 40_000)).unwrap_err().contains("exists"));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_missing_part_a_part_outside_the_layout_and_a_wrong_shape_are_refused_by_name() {
        let (sdir, parts, out) = fixture("refuse");
        let (src, l) = (Source::open(&sdir).unwrap(), Layout::parse(&layout()).unwrap());
        let j = job(&src, &sdir, &l, &parts, &out, SHARD_BYTES);
        assert_eq!(check(&j).unwrap().linears, 2);
        std::fs::remove_file(part_paths(&parts, "lm_head").0).unwrap();
        write_part(&parts, "visual.fc", 128, 128, 4);
        write_part(&parts, "a.q", 128, 128, 4);
        let e = check(&j).err().unwrap();
        assert!(e.contains("lm_head: no part in the store"), "{e}");
        assert!(e.contains("visual.fc: encoded, but the toy layout does not declare it"), "{e}");
        assert!(e.contains("a.q: the part's trellis is [8, 8, 64]"), "{e}");
        // a part whose bytes are not the record's is refused too
        write_part(&parts, "a.q", 128, 256, 4);
        let (f, _) = part_paths(&parts, "a.q");
        let mut b = std::fs::read(&f).unwrap();
        let last = b.len() - 1;
        b[last] ^= 1;
        std::fs::write(&f, b).unwrap();
        assert!(check(&j).err().unwrap().contains("a.q: the part's file is not the one its record names"));
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn an_incomplete_encode_and_an_unrepresentable_conversion_are_refused() {
        let (sdir, parts, out) = fixture("incomplete");
        let (src, l) = (Source::open(&sdir).unwrap(), Layout::parse(&layout()).unwrap());
        let mut m = read_json(&parts.join("encode.json")).unwrap();
        m["summary"]["complete"] = json!(false);
        std::fs::write(parts.join("encode.json"), m.to_string()).unwrap();
        assert!(write(&job(&src, &sdir, &l, &parts, &out, SHARD_BYTES)).unwrap_err().contains("not complete"));
        // F16 cannot hold 1e6; a value it rounds is counted
        let raw = crate::source::Raw {
            dtype: "F32".into(),
            shape: vec![3],
            bytes: [1e6f32, 0.1, 1.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        assert!(convert(&raw, "F16", "x").unwrap_err().contains("out of the range of F16"));
        let raw = crate::source::Raw {
            dtype: "F32".into(),
            shape: vec![2],
            bytes: [0.1f32, 1.0].iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        assert_eq!(convert(&raw, "F16", "x").unwrap().1, 1);
        std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    }

    #[test]
    fn the_suffix_is_added_once_and_a_layout_of_another_schema_is_refused() {
        assert_eq!(folder_name("M-EXL3-6bpw"), "M-EXL3-6bpw-SAGE-REXL3");
        assert_eq!(folder_name("M-SAGE-REXL3"), "M-SAGE-REXL3");
        let mut v = layout();
        v["schema"] = json!("other");
        assert!(Layout::parse(&v).unwrap_err().contains("schema"));
        let mut v = layout();
        v["tensors"][0]["kind"] = json!("mystery");
        assert!(Layout::parse(&v).unwrap_err().contains("mystery"));
    }
}
