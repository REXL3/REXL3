//! Byte-exact in-place EXL3 pack splicing, selective hard-link copy, and SHA-256 pack auditing
//! (`rexl3-quant splice` and `rexl3-quant audit`).
//!
//! Enables partial re-quantization / targeted layer polish: replace individual quantized tensor groups
//! (`.suh`, `.svh`, `.trellis` and the codebook marker) from `rexl3-quant tensor` outputs inside an existing multi-shard pack
//! with strict dtype, shape, and byte-length checks, without re-encoding or re-packing unmodified tensors.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

impl TensorMeta {
    pub fn nbytes(&self) -> u64 {
        self.end - self.start
    }
}

/// One safetensors header: `(data_base_offset, name -> meta)`.
pub fn read_header(path: &Path) -> Result<(u64, BTreeMap<String, TensorMeta>), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    let mut lenb = [0u8; 8];
    f.read_exact(&mut lenb).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(lenb);
    if n > size.saturating_sub(8) {
        return Err(format!("{}: a header of {n} bytes in a file of {size}", path.display()));
    }
    let data = size - 8 - n;
    let mut hdr = vec![0u8; n as usize];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&hdr).map_err(|e| format!("{}: {e}", path.display()))?;
    let obj = v.as_object().ok_or_else(|| format!("{}: header is not an object", path.display()))?;
    let mut out = BTreeMap::new();
    for (k, tv) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = tv.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{k}: no dtype"))?.to_string();
        let shape: Vec<usize> = tv
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{k}: no shape"))?
            .iter()
            .map(|x| x.as_u64().map(|d| d as usize).ok_or_else(|| format!("{k}: a dimension is not a size")))
            .collect::<Result<_, _>>()?;
        let offs = tv.get("data_offsets").and_then(Value::as_array).ok_or_else(|| format!("{k}: no data_offsets"))?;
        let start = offs.first().and_then(Value::as_u64).ok_or_else(|| format!("{k}: bad start"))?;
        let end = offs.get(1).and_then(Value::as_u64).ok_or_else(|| format!("{k}: bad end"))?;
        if start > end || end > data {
            return Err(format!("{}: {k}: data offsets [{start}, {end}] in {data} bytes of data", path.display()));
        }
        out.insert(k.clone(), TensorMeta { dtype, shape, start, end });
    }
    Ok((8 + n, out))
}

/// An indexed safetensors pack (sharded via `model.safetensors.index.json` or single `model.safetensors`).
pub struct Pack {
    pub dir: PathBuf,
    pub shards: BTreeMap<String, (u64, BTreeMap<String, TensorMeta>)>,
    pub tensors: BTreeMap<String, (String, TensorMeta)>,
}

impl Pack {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let idx = dir.join("model.safetensors.index.json");
        let shard_names: Vec<String> = if idx.exists() {
            let v: Value =
                serde_json::from_str(&std::fs::read_to_string(&idx).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            let wm = v.get("weight_map").and_then(Value::as_object).ok_or_else(|| format!("{}: no weight_map", idx.display()))?;
            let mut s: Vec<String> = wm.values().filter_map(Value::as_str).map(String::from).collect();
            s.sort();
            s.dedup();
            s
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(format!("{}: no model.safetensors[.index.json]", dir.display()));
            }
            vec!["model.safetensors".into()]
        };
        let mut shards = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for s in shard_names {
            let (base, map) = read_header(&dir.join(&s))?;
            for (k, m) in &map {
                tensors.insert(k.clone(), (s.clone(), m.clone()));
            }
            shards.insert(s, (base, map));
        }
        Ok(Self { dir: dir.to_path_buf(), shards, tensors })
    }

    pub fn tensor_sha256(&self, name: &str) -> Result<String, String> {
        let (shard, meta) = self.tensors.get(name).ok_or_else(|| format!("no tensor {name}"))?;
        let (base, _) = &self.shards[shard];
        let mut f = std::fs::File::open(self.dir.join(shard)).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(base + meta.start)).map_err(|e| e.to_string())?;
        let mut h = Sha256::new();
        let mut rem = meta.nbytes();
        let mut buf = vec![0u8; 1 << 20];
        while rem > 0 {
            let take = (rem as usize).min(buf.len());
            f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
            h.update(&buf[..take]);
            rem -= take as u64;
        }
        Ok(format!("{:x}", h.finalize()))
    }
}

/// The tensors of one EXL3 group. They come from one encode, so a splice replaces all the pack holds of a group or none. The
/// last two mark the codebook the trellis was encoded with; a part whose marker is not the pack's is refused.
const SUFFIXES: [&str; 5] = [".suh", ".svh", ".trellis", ".mcg", ".mul1"];

/// One encoded EXL3 tensor part from a `rexl3-quant tensor` safetensors file: `(base, suffix, dtype, shape, bytes)`.
pub type Part = (String, String, String, Vec<usize>, Vec<u8>);

pub fn read_parts(path: &Path) -> Result<Vec<Part>, String> {
    let (base, map) = read_header(path)?;
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (k, m) in map {
        let Some((stem, sfx)) = k.rsplit_once('.') else { continue };
        let sfx = format!(".{sfx}");
        if !SUFFIXES.contains(&sfx.as_str()) {
            continue;
        }
        let mut bytes = vec![0u8; m.nbytes() as usize];
        f.seek(SeekFrom::Start(base + m.start)).map_err(|e| e.to_string())?;
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        out.push((stem.to_string(), sfx, m.dtype, m.shape, bytes));
    }
    if out.is_empty() {
        return Err(format!("{}: no EXL3 parts (.suh, .svh, .trellis, .mcg, .mul1)", path.display()));
    }
    Ok(out)
}

/// What a pack copy did: files copied byte for byte, and files hard-linked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Copied {
    pub copied: usize,
    pub linked: usize,
}

/// Copy a pack directory (every non-hidden file, subfolders included) to `dst`. When `copy_only` is `Some(touched)`, the
/// `.safetensors` shards not in `touched` are hard-linked, and one that cannot be (another filesystem) is an error: a copy
/// in its place could be hundreds of GiB. An existing `dst` is refused: nothing is ever removed to make room.
pub fn copy_pack_selective(src: &Path, dst: &Path, copy_only: Option<&BTreeSet<String>>) -> Result<Copied, String> {
    std::fs::create_dir(dst).map_err(|e| format!("{}: {e}", dst.display()))?;
    let mut n = Copied::default();
    for e in std::fs::read_dir(src).map_err(|e| format!("{}: {e}", src.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let target = dst.join(&name);
        if p.is_dir() {
            let inner = copy_pack_selective(&p, &target, None)?;
            n.copied += inner.copied;
        } else if copy_only.is_some_and(|t| name.ends_with(".safetensors") && !t.contains(&name)) {
            // the file itself, not a link that points at it
            let file = p.canonicalize().map_err(|e| format!("{}: {e}", p.display()))?;
            std::fs::hard_link(&file, &target).map_err(|e| {
                format!(
                    "{}: cannot be hard-linked to {} ({e}); without --hardlink-untouched it is copied",
                    p.display(),
                    target.display()
                )
            })?;
            n.linked += 1;
        } else {
            std::fs::copy(&p, &target).map_err(|e| format!("{}: {e}", p.display()))?;
            n.copied += 1;
        }
    }
    Ok(n)
}

/// Check `parts` against the pack before anything is written: every tensor is in the pack with the same dtype, shape and byte
/// length, none is given twice, and each group is whole. Returns the shards they are in.
pub fn check_parts(pk: &Pack, parts: &[Part]) -> Result<BTreeSet<String>, String> {
    let mut given = BTreeSet::new();
    let mut touched = BTreeSet::new();
    for (base, sfx, dtype, shape, bytes) in parts {
        let name = format!("{base}{sfx}");
        let (shard, meta) = pk.tensors.get(&name).ok_or_else(|| format!("the pack has no tensor {name}"))?;
        if meta.dtype != *dtype || meta.shape != *shape || meta.nbytes() != bytes.len() as u64 {
            return Err(format!(
                "{name}: part is {dtype} {shape:?} ({} B), pack holds {} {:?} ({} B)",
                bytes.len(),
                meta.dtype,
                meta.shape,
                meta.nbytes()
            ));
        }
        touched.insert(shard.clone());
        if !given.insert(name.clone()) {
            return Err(format!("{name}: given twice"));
        }
    }
    for base in parts.iter().map(|p| &p.0).collect::<BTreeSet<_>>() {
        for sfx in SUFFIXES {
            let name = format!("{base}{sfx}");
            if pk.tensors.contains_key(&name) && !given.contains(&name) {
                return Err(format!("{base}: the parts have no {sfx}; a group is replaced whole"));
            }
        }
    }
    Ok(touched)
}

/// Splice `parts` into an existing pack copy in place, after [`check_parts`].
pub fn splice_in_place(pack_dir: &Path, parts: &[Part]) -> Result<Vec<(String, usize)>, String> {
    let pk = Pack::open(pack_dir)?;
    check_parts(&pk, parts)?;
    let mut by_shard: BTreeMap<String, Vec<(String, u64, &[u8])>> = BTreeMap::new();
    for (base, sfx, _, _, bytes) in parts {
        let name = format!("{base}{sfx}");
        let (shard, meta) = &pk.tensors[&name];
        let (data_base, _) = pk.shards[shard];
        by_shard.entry(shard.clone()).or_default().push((name, data_base + meta.start, bytes.as_slice()));
    }
    let mut written = Vec::new();
    for (shard, mut items) in by_shard {
        items.sort_by_key(|(_, off, _)| *off);
        let mut f = OpenOptions::new().read(true).write(true).open(pack_dir.join(&shard)).map_err(|e| e.to_string())?;
        for (name, off, bytes) in items {
            f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
            f.write_all(bytes).map_err(|e| e.to_string())?;
            written.push((name, bytes.len()));
        }
        f.flush().map_err(|e| e.to_string())?;
    }
    Ok(written)
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// Bring the shard checksums `rexl3-quant pack` recorded in `rexl3-pack.json` up to date for the `touched` shards. A pack
/// without that file (or without shard records) is left as it is.
fn refresh_pack_report(dir: &Path, touched: &BTreeSet<String>) -> Result<(), String> {
    let path = dir.join("rexl3-pack.json");
    if !path.is_file() {
        return Ok(());
    }
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut report: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let Some(shards) = report.get_mut("shards").and_then(Value::as_array_mut) else { return Ok(()) };
    for s in shards {
        let Some(name) = s["file"].as_str().filter(|n| touched.contains(*n)).map(String::from) else { continue };
        s["sha256"] = json!(file_sha256(&dir.join(name))?);
    }
    std::fs::write(&path, serde_json::to_string_pretty(&report).expect("json") + "\n")
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Write the pack at `base` with `parts` spliced in to the new folder `out`; returns what was copied and the tensors written.
/// Everything is checked before the copy, `out` must not exist, and the copy is built beside it and renamed into place, so a
/// failed splice leaves no pack behind.
pub fn splice_pack(base: &Path, out: &Path, parts: &[Part], hardlink: bool) -> Result<(Copied, Vec<(String, usize)>), String> {
    if std::fs::symlink_metadata(out).is_ok() {
        return Err(format!("{}: exists; a pack is written once (remove it or choose another name)", out.display()));
    }
    let name = out.file_name().ok_or_else(|| format!("{}: not a folder name", out.display()))?.to_string_lossy().to_string();
    let touched = check_parts(&Pack::open(base)?, parts)?;
    let parent = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let tmp = parent.join(format!(".{name}.partial-{}", std::process::id()));
    if std::fs::symlink_metadata(&tmp).is_ok() {
        return Err(format!("{}: left by an earlier splice; remove it first", tmp.display()));
    }
    let build = || {
        let copied = copy_pack_selective(base, &tmp, hardlink.then_some(&touched))?;
        let written = splice_in_place(&tmp, parts)?;
        refresh_pack_report(&tmp, &touched)?;
        std::fs::rename(&tmp, out).map_err(|e| format!("{}: {e}", out.display()))?;
        Ok((copied, written))
    };
    build().inspect_err(|_| {
        let _ = std::fs::remove_dir_all(&tmp);
    })
}

/// Compare two packs tensor-by-tensor by SHA-256: returns `(changed_names, identical_count)`.
pub fn audit_packs(a: &Path, b: &Path) -> Result<(Vec<String>, usize), String> {
    let pa = Pack::open(a)?;
    let pb = Pack::open(b)?;
    let ka: BTreeSet<&String> = pa.tensors.keys().collect();
    let kb: BTreeSet<&String> = pb.tensors.keys().collect();
    if ka != kb {
        return Err(format!("tensor sets differ: {} vs {}", ka.len(), kb.len()));
    }
    let mut changed = Vec::new();
    let mut same = 0usize;
    for name in ka {
        let ma = &pa.tensors[name].1;
        let mb = &pb.tensors[name].1;
        if ma.dtype != mb.dtype || ma.shape != mb.shape || ma.nbytes() != mb.nbytes() {
            return Err(format!("{name}: metadata differs between packs"));
        }
        if pa.tensor_sha256(name)? == pb.tensor_sha256(name)? {
            same += 1;
        } else {
            changed.push(name.clone());
        }
    }
    Ok((changed, same))
}

/// The `.safetensors` files at a pack's top level that its index does not name.
fn unindexed(pk: &Pack) -> Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    for e in std::fs::read_dir(&pk.dir).map_err(|e| format!("{}: {e}", pk.dir.display()))? {
        let name = e.map_err(|e| e.to_string())?.file_name().to_string_lossy().to_string();
        if name.ends_with(".safetensors") && !name.starts_with('.') && !pk.shards.contains_key(&name) {
            out.insert(name);
        }
    }
    Ok(out)
}

/// Compare whole, by SHA-256, the `.safetensors` files the packs' indexes do not name: `(changed_names, identical_count)`.
pub fn audit_unindexed(a: &Path, b: &Path) -> Result<(Vec<String>, usize), String> {
    let (ua, ub) = (unindexed(&Pack::open(a)?)?, unindexed(&Pack::open(b)?)?);
    if let Some(n) = ua.symmetric_difference(&ub).next() {
        return Err(format!("{n}: a safetensors file outside the index, in one pack only"));
    }
    let mut changed = Vec::new();
    for n in &ua {
        if file_sha256(&a.join(n))? != file_sha256(&b.join(n))? {
            changed.push(n.clone());
        }
    }
    let same = ua.len() - changed.len();
    Ok((changed, same))
}

fn emit(out: &Option<String>, v: &Value) {
    let s = serde_json::to_string_pretty(v).unwrap();
    if let Some(p) = out {
        if let Some(par) = Path::new(p).parent() {
            if !par.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(par);
            }
        }
        std::fs::write(p, &s).unwrap_or_else(|e| panic!("{p}: {e}"));
    }
    println!("{s}");
}

/// CLI handler for `rexl3-quant splice --base PACK --out PACK_COPY --parts FILE... [--manifest OUT.json] [--hardlink-untouched]`.
pub fn splice_command(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut base, mut out, mut manifest, mut parts, mut hardlink) = (None, None, None, Vec::new(), false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--base" => base = args.next(),
            "--out" => out = args.next(),
            "--manifest" => manifest = args.next(),
            "--parts" => match args.next() {
                Some(p) => parts.push(p),
                None => {
                    eprintln!("error: --parts requires a file");
                    return ExitCode::from(2);
                }
            },
            "--hardlink-untouched" => hardlink = true,
            other => {
                eprintln!("error: splice: unknown argument {other}");
                return ExitCode::from(2);
            }
        }
    }
    let (Some(base), Some(out)) = (base, out) else {
        eprintln!("error: splice needs --base PACK, --out PACK_COPY, and --parts FILE...");
        return ExitCode::from(2);
    };
    if parts.is_empty() {
        eprintln!("error: splice needs at least one --parts FILE");
        return ExitCode::from(2);
    }
    let run = || -> Result<Value, String> {
        let mut all = Vec::new();
        for f in &parts {
            all.extend(read_parts(Path::new(f))?);
        }
        let (copied, written) = splice_pack(Path::new(&base), Path::new(&out), &all, hardlink)?;
        let bytes: usize = written.iter().map(|(_, n)| n).sum();
        let bases: BTreeSet<String> =
            written.iter().map(|(n, _)| n.rsplit_once('.').map(|(b, _)| b.to_string()).unwrap_or_default()).collect();
        Ok(json!({
            "schema": "rexl3.quant-splice.v1",
            "base": base,
            "out": out,
            "files_copied": copied.copied,
            "files_hardlinked": copied.linked,
            "hardlink_untouched": hardlink,
            "parts_files": parts,
            "tensors_written": written.len(),
            "bytes_written": bytes,
            "groups": bases.iter().collect::<Vec<_>>(),
            "tensors": written.iter().map(|(n, b)| json!({ "name": n, "bytes": b })).collect::<Vec<_>>(),
        }))
    };
    match run() {
        Ok(v) => {
            emit(&manifest, &v);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// CLI handler for `rexl3-quant audit --a PACK --b PACK [--out FILE]`.
pub fn audit_command(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut a, mut b, mut out) = (None, None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--a" => a = args.next(),
            "--b" => b = args.next(),
            "--out" => out = args.next(),
            other => {
                eprintln!("error: audit: unknown argument {other}");
                return ExitCode::from(2);
            }
        }
    }
    let (Some(a), Some(b)) = (a, b) else {
        eprintln!("error: audit needs --a PACK and --b PACK");
        return ExitCode::from(2);
    };
    let run = || Ok::<_, String>((audit_packs(Path::new(&a), Path::new(&b))?, audit_unindexed(Path::new(&a), Path::new(&b))?));
    match run() {
        Ok(((changed, same), (files_changed, files_same))) => {
            let v = json!({
                "schema": "rexl3.quant-audit.v1",
                "a": a,
                "b": b,
                "tensors": same + changed.len(),
                "identical": same,
                "changed": changed.len(),
                "changed_tensors": changed,
                "unindexed_files_identical": files_same,
                "unindexed_files_changed": files_changed,
            });
            emit(&out, &v);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{write_safetensors, Part as WritePart};
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn splice_hardlink_selective_and_audit_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("rexl3_quant_splice_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let base = tmp.join("base");
        let out = tmp.join("out");
        let part_file = tmp.join("L0.safetensors");
        std::fs::create_dir_all(&base).unwrap();

        // Two shards: shard1 holds target group (suh/svh/trellis), shard2 holds untouched tensor
        let s1 = base.join("model-00001-of-00002.safetensors");
        let s2 = base.join("model-00002-of-00002.safetensors");
        write_safetensors(
            &s1,
            &[
                WritePart::f16("layers.0.o_proj.suh".into(), vec![4], &[1, 2, 3, 4]),
                WritePart::f16("layers.0.o_proj.svh".into(), vec![4], &[5, 6, 7, 8]),
                WritePart::i16("layers.0.o_proj.trellis".into(), vec![4], &[10, 20, 30, 40]),
            ],
            None,
        )
        .unwrap();
        write_safetensors(&s2, &[WritePart::f32("lm_head.weight".into(), vec![2, 2], &[1.0, 2.0, 3.0, 4.0])], None).unwrap();
        std::fs::write(
            base.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map": {
                    "layers.0.o_proj.suh": "model-00001-of-00002.safetensors",
                    "layers.0.o_proj.svh": "model-00001-of-00002.safetensors",
                    "layers.0.o_proj.trellis": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors",
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // Replacement parts for layers.0.o_proj
        write_safetensors(
            &part_file,
            &[
                WritePart::f16("layers.0.o_proj.suh".into(), vec![4], &[9, 9, 9, 9]),
                WritePart::f16("layers.0.o_proj.svh".into(), vec![4], &[8, 8, 8, 8]),
                WritePart::i16("layers.0.o_proj.trellis".into(), vec![4], &[42, 43, 44, 45]),
            ],
            None,
        )
        .unwrap();

        let parts = read_parts(&part_file).unwrap();
        assert_eq!(parts.len(), 3);
        let mut touched = BTreeSet::new();
        touched.insert("model-00001-of-00002.safetensors".to_string());
        copy_pack_selective(&base, &out, Some(&touched)).unwrap();
        // Verify untouched shard2 shares inode (hard-linked), touched shard1 is a distinct copy
        assert_eq!(
            std::fs::metadata(&s2).unwrap().ino(),
            std::fs::metadata(out.join("model-00002-of-00002.safetensors")).unwrap().ino()
        );
        assert_ne!(
            std::fs::metadata(&s1).unwrap().ino(),
            std::fs::metadata(out.join("model-00001-of-00002.safetensors")).unwrap().ino()
        );

        let written = splice_in_place(&out, &parts).unwrap();
        assert_eq!(written.len(), 3);
        let (changed, same) = audit_packs(&base, &out).unwrap();
        assert_eq!(same, 1);
        assert_eq!(changed, vec!["layers.0.o_proj.suh", "layers.0.o_proj.svh", "layers.0.o_proj.trellis"]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
