//! The capture folder: one statistics format for every capture route (the Rust family teachers, the generic route over a
//! model's reference implementation) and for every split of a capture over nodes.
//!
//! A capture folder holds one directory per module, `m<N>/`, with:
//! - `hessians.safetensors`: each qmap's H, F32 `[k, k]` (a whole capture); or, in a **shard**, the shard's tree nodes of each
//!   qmap, F64 `[k, k]`, named `<qmap>@<lo>-<hi>` (the batch range the node sums, [`crate::capture::Tree`]);
//! - `capture.json`: `module`; `qmaps` (`{qmap: {count, dropped, k}}`, rows accumulated and rows dropped as non-finite);
//!   `routing_counts` (tokens routed to each expert, or null); and, additively, `readers` (`{qmap: [linear keys]}`, the
//!   linears that read the qmap's input, so a consumer finds a linear's H by key whichever route made it), `prefix`
//!   (`reference`: every module saw the unquantized model's activations; `quantized`: the modules before it were quantized
//!   first), `route` (`rust` or `generic`) and, in a shard, `shard` (`{batches, range: [a, b]}`).
//!
//! [`merge`] joins shards over disjoint batch ranges into one capture: each qmap's nodes complete the fixed pairwise tree over
//! all batches ([`crate::capture::Tree::merge`]) and the root is rounded to fp32 once, so the merged H has the bits of a
//! single capture over every batch for any shard count and any assignment of ranges to nodes. Counts and routing counts are
//! integers and add. [`compare`] reports, per linear, how far two captures' H are apart.

use crate::capture::{Node, Partial, Tree};
use crate::pack::{write_safetensors, Part};
use crate::source::Source;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The module directories of a capture folder, by module number.
pub fn modules(dir: &Path) -> Result<BTreeMap<u64, PathBuf>, String> {
    let mut out = BTreeMap::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(n) = name.strip_prefix('m').and_then(|n| n.parse::<u64>().ok()) {
            if p.join("capture.json").is_file() {
                out.insert(n, p);
            }
        }
    }
    if out.is_empty() {
        return Err(format!("{}: no module directory (m<N>/capture.json)", dir.display()));
    }
    Ok(out)
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect()
}

/// A module's H by qmap, F32, from a whole capture.
pub fn hessians(mdir: &Path) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let src = Source::open(&mdir.join("hessians.safetensors")).map_err(|e| format!("{}: {e}", mdir.display()))?;
    let mut out = BTreeMap::new();
    for name in src.names().cloned().collect::<Vec<_>>() {
        if src.dtype(&name) != Some("F32") {
            return Err(format!(
                "{}: {name} is {:?}, a whole capture stores F32 (is this a shard?)",
                mdir.display(),
                src.dtype(&name)
            ));
        }
        out.insert(name.clone(), src.f32(&name).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

/// What a merge did, per module.
#[derive(Debug, Default)]
pub struct MergeReport {
    pub modules: usize,
    pub qmaps: usize,
    pub shards: usize,
    pub batches: usize,
}

/// `name@lo-hi` -> (`name`, (lo, hi)).
fn node_name(name: &str) -> Option<(&str, Node)> {
    let (q, r) = name.rsplit_once('@')?;
    let (a, b) = r.split_once('-')?;
    Some((q, (a.parse().ok()?, b.parse().ok()?)))
}

/// Joins `shards` (capture folders written over disjoint batch ranges of one capture) into one capture at `out`.
pub fn merge(shards: &[PathBuf], out: &Path) -> Result<MergeReport, String> {
    if shards.is_empty() {
        return Err("no shard to merge".into());
    }
    let per_shard: Vec<BTreeMap<u64, PathBuf>> = shards.iter().map(|s| modules(s)).collect::<Result<_, _>>()?;
    let mods: Vec<u64> = per_shard[0].keys().copied().collect();
    for (s, m) in shards.iter().zip(&per_shard) {
        if m.keys().copied().collect::<Vec<_>>() != mods {
            return Err(format!("{}: modules {:?}, the first shard has {mods:?}", s.display(), m.keys().collect::<Vec<_>>()));
        }
    }
    let mut report = MergeReport { shards: shards.len(), ..Default::default() };
    for m in &mods {
        let infos: Vec<Value> = per_shard.iter().map(|p| read_json(&p[m].join("capture.json"))).collect::<Result<_, _>>()?;
        let n =
            infos[0]["shard"]["batches"].as_u64().ok_or(format!("module {m}: the first shard has no `shard.batches`"))? as usize;
        let mut ranges = vec![];
        for (i, info) in infos.iter().enumerate() {
            let sh = &info["shard"];
            if sh["batches"].as_u64() != Some(n as u64) {
                return Err(format!(
                    "module {m}: shard {} is over {:?} batches, the first over {n}",
                    shards[i].display(),
                    sh["batches"]
                ));
            }
            let r = sh["range"]
                .as_array()
                .filter(|r| r.len() == 2)
                .ok_or(format!("module {m}: shard {} has no range", shards[i].display()))?;
            ranges.push((r[0].as_u64().unwrap_or(0) as usize, r[1].as_u64().unwrap_or(0) as usize, i));
            for key in ["prefix", "route", "readers"] {
                if info.get(key) != infos[0].get(key) {
                    return Err(format!("module {m}: shard {} differs from the first in `{key}`", shards[i].display()));
                }
            }
        }
        ranges.sort();
        let mut at = 0;
        for (a, b, i) in &ranges {
            if *a != at || b < a {
                return Err(format!("module {m}: shard {} covers {a}..{b}, the next batch is {at}", shards[*i].display()));
            }
            at = *b;
        }
        if at != n {
            return Err(format!("module {m}: the shards cover batches 0..{at} of {n}"));
        }
        // every qmap's nodes, and the counts
        let mut nodes: BTreeMap<String, Vec<(Node, Vec<f64>)>> = BTreeMap::new();
        let mut k: BTreeMap<String, u64> = BTreeMap::new();
        let mut counts: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        let mut routing: Option<Vec<u64>> = None;
        for (i, p) in per_shard.iter().enumerate() {
            let src = Source::open(&p[m].join("hessians.safetensors")).map_err(|e| format!("{}: {e}", p[m].display()))?;
            for name in src.names().cloned().collect::<Vec<_>>() {
                let (q, node) =
                    node_name(&name).ok_or(format!("{}: tensor {name} is not a node `<qmap>@<lo>-<hi>`", p[m].display()))?;
                if src.dtype(&name) != Some("F64") {
                    return Err(format!("{}: node {name} is not F64", p[m].display()));
                }
                let (a, b, _) = ranges.iter().find(|r| r.2 == i).copied().expect("every shard has a range");
                if node.0 < a || node.1 > b {
                    return Err(format!("{}: node {name} lies outside the shard's batches {a}..{b}", p[m].display()));
                }
                let raw = src.raw(&name).map_err(|e| e.to_string())?;
                nodes.entry(q.to_string()).or_default().push((node, f64s(&raw.bytes)));
            }
            for (q, v) in infos[i]["qmaps"].as_object().ok_or(format!("module {m}: no qmaps"))? {
                let e = counts.entry(q.clone()).or_default();
                e.0 += v["count"].as_u64().unwrap_or(0);
                e.1 += v["dropped"].as_u64().unwrap_or(0);
                if let Some(kk) = v["k"].as_u64() {
                    if *k.entry(q.clone()).or_insert(kk) != kk {
                        return Err(format!("module {m}: qmap {q} has inputs of width {kk} and {}", k[q]));
                    }
                }
            }
            if let Some(r) = infos[i]["routing_counts"].as_array() {
                let r: Vec<u64> = r.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
                match &mut routing {
                    None => routing = Some(r),
                    Some(t) if t.len() == r.len() => t.iter_mut().zip(&r).for_each(|(a, b)| *a += b),
                    Some(t) => return Err(format!("module {m}: routing counts over {} and {} experts", t.len(), r.len())),
                }
            }
        }
        let tree = Tree { n };
        let mut parts = vec![];
        for (q, ns) in nodes {
            let root = tree.merge(ns).map_err(|e| format!("module {m}: qmap {q}: {e}"))?;
            let kk = *k.get(&q).ok_or(format!("module {m}: qmap {q} has no width in capture.json"))? as usize;
            if root.len() != kk * kk {
                return Err(format!("module {m}: qmap {q}: {} values, k = {kk}", root.len()));
            }
            parts.push(Part {
                name: q,
                dtype: "F32",
                shape: vec![kk, kk],
                bytes: root.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect(),
            });
        }
        let mdir = out.join(format!("m{m}"));
        std::fs::create_dir_all(&mdir).map_err(|e| format!("{}: {e}", mdir.display()))?;
        report.qmaps += parts.len();
        write_safetensors(&mdir.join("hessians.safetensors"), &parts, None).map_err(|e| e.to_string())?;
        let qm: Map<String, Value> =
            counts.iter().map(|(q, (c, d))| (q.clone(), json!({"count": c, "dropped": d, "k": k.get(q)}))).collect();
        let mut info = json!({"module": m, "qmaps": qm, "routing_counts": routing, "merged_shards": shards.len()});
        for key in ["prefix", "route", "readers"] {
            if let Some(v) = infos[0].get(key) {
                info[key] = v.clone();
            }
        }
        std::fs::write(mdir.join("capture.json"), serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        report.modules += 1;
        report.batches = n;
    }
    Ok(report)
}

/// How far two captures of one linear's input are apart.
#[derive(Clone, Debug, PartialEq)]
pub struct Difference {
    /// The linear key (or the qmap, for a capture without readers).
    pub linear: String,
    pub module: u64,
    /// Elements whose bits differ.
    pub differing: usize,
    pub max_abs: f64,
    /// ||H_a - H_b||_F / ||H_a||_F
    pub rel_frobenius: f64,
    pub counts: (u64, u64),
}

/// Each linear's H of `a` against `b`, matched by linear key through `readers` (by qmap name where a capture has none).
pub fn compare(a: &Path, b: &Path) -> Result<Vec<Difference>, String> {
    let (ma, mb) = (modules(a)?, modules(b)?);
    let mut out = vec![];
    for (m, da) in &ma {
        let Some(db) = mb.get(m) else { continue };
        let (ia, ib) = (read_json(&da.join("capture.json"))?, read_json(&db.join("capture.json"))?);
        let (ha, hb) = (hessians(da)?, hessians(db)?);
        let by_linear = |info: &Value, h: &BTreeMap<String, Vec<f32>>| -> BTreeMap<String, String> {
            match info.get("readers").and_then(Value::as_object) {
                Some(r) => r
                    .iter()
                    .flat_map(|(q, keys)| {
                        keys.as_array().into_iter().flatten().filter_map(|k| k.as_str().map(|k| (k.to_string(), q.clone())))
                    })
                    .collect(),
                None => h.keys().map(|q| (q.clone(), q.clone())).collect(),
            }
        };
        let (la, lb) = (by_linear(&ia, &ha), by_linear(&ib, &hb));
        for (linear, qa) in &la {
            let Some(qb) = lb.get(linear) else { continue };
            let (Some(x), Some(y)) = (ha.get(qa), hb.get(qb)) else { continue };
            if x.len() != y.len() {
                return Err(format!("module {m}: {linear}: H of {} and {} values", x.len(), y.len()));
            }
            let (mut nd, mut mx, mut num, mut den) = (0usize, 0f64, 0f64, 0f64);
            for (p, q) in x.iter().zip(y) {
                if p.to_bits() != q.to_bits() {
                    nd += 1;
                }
                let d = *p as f64 - *q as f64;
                mx = mx.max(d.abs());
                num += d * d;
                den += (*p as f64) * (*p as f64);
            }
            let count = |info: &Value, q: &str| info["qmaps"][q]["count"].as_u64().unwrap_or(0);
            out.push(Difference {
                linear: linear.clone(),
                module: *m,
                differing: nd,
                max_abs: mx,
                rel_frobenius: if den > 0.0 {
                    (num / den).sqrt()
                } else if num > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                },
                counts: (count(&ia, qa), count(&ib, qb)),
            });
        }
    }
    Ok(out)
}

/// The tree nodes of one qmap that a shard owning batches `a..b` writes, from its per-batch leaves (fp32 partials widened to
/// fp64, as the capture's own partials are): what a shard writer stores as `<qmap>@<lo>-<hi>`.
pub fn shard_nodes(n: usize, a: usize, b: usize, leaves: &[Vec<f64>]) -> Vec<(Node, Vec<f64>)> {
    assert_eq!(leaves.len(), b - a, "one leaf per batch of the shard");
    Tree { n }
        .cover(a, b)
        .into_iter()
        .map(|(lo, hi)| ((lo, hi), Tree::eval(leaves[lo - a..hi - a].iter().cloned()).expect("a node has leaves")))
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Writes one module of a shard (`nodes`: qmap -> its nodes) or, with `whole`, of a whole capture (qmap -> its fp32 H).
    pub(crate) fn write_module(
        dir: &Path,
        module: u64,
        shard: Option<(usize, usize, usize)>,
        tensors: Vec<Part>,
        qmaps: Value,
        readers: Value,
    ) {
        let mdir = dir.join(format!("m{module}"));
        std::fs::create_dir_all(&mdir).unwrap();
        write_safetensors(&mdir.join("hessians.safetensors"), &tensors, None).unwrap();
        let mut info = json!({"module": module, "qmaps": qmaps, "routing_counts": [1, 2], "readers": readers,
                              "prefix": "reference", "route": "generic"});
        if let Some((n, a, b)) = shard {
            info["shard"] = json!({"batches": n, "range": [a, b]});
        }
        std::fs::write(mdir.join("capture.json"), info.to_string()).unwrap();
    }

    fn leaves(n: usize, kk: usize) -> Vec<Vec<f64>> {
        // deterministic fp32 values widened to fp64, with magnitudes that make the summation order visible in the bits
        let mut s = 0x9e3779b97f4a7c15u64;
        (0..n)
            .map(|_| {
                (0..kk * kk)
                    .map(|_| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        let v = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 10f32.powi((s % 25) as i32 - 12);
                        v as f64
                    })
                    .collect()
            })
            .collect()
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rexl3-capfolder-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn shards_merge_to_the_bits_of_one_capture_for_any_split() {
        let (n, kk) = (13usize, 4usize);
        let all = leaves(n, kk);
        let whole: Vec<f32> = Tree::eval(all.iter().cloned()).unwrap().iter().map(|x| *x as f32).collect();
        let readers = json!({"layers.0.attn_in": ["layers.0.q_proj", "layers.0.k_proj"]});
        for cuts in [vec![0, 13], vec![0, 6, 13], vec![0, 1, 2, 9, 13], vec![0, 4, 5, 8, 12, 13]] {
            let root = tmp("split");
            let mut shards = vec![];
            for w in cuts.windows(2) {
                let (a, b) = (w[0], w[1]);
                let sdir = root.join(format!("s{a}"));
                let parts = shard_nodes(n, a, b, &all[a..b])
                    .into_iter()
                    .map(|((lo, hi), v)| Part {
                        name: format!("layers.0.attn_in@{lo}-{hi}"),
                        dtype: "F64",
                        shape: vec![kk, kk],
                        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    })
                    .collect();
                let qm = json!({"layers.0.attn_in": {"count": (b - a) * 10, "dropped": 0, "k": kk}});
                write_module(&sdir, 1, Some((n, a, b)), parts, qm, readers.clone());
                shards.push(sdir);
            }
            let out = root.join("merged");
            let r = merge(&shards, &out).unwrap();
            assert_eq!((r.modules, r.qmaps, r.batches), (1, 1, n));
            let h = hessians(&out.join("m1")).unwrap();
            let got: Vec<u32> = h["layers.0.attn_in"].iter().map(|x| x.to_bits()).collect();
            let want: Vec<u32> = whole.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got, want, "cuts {cuts:?}: the merged H has the bits of one capture");
            let info = read_json(&out.join("m1/capture.json")).unwrap();
            assert_eq!(info["qmaps"]["layers.0.attn_in"]["count"], 130);
            assert_eq!(info["routing_counts"], json!([cuts.len() as u64 - 1, 2 * (cuts.len() as u64 - 1)]));
            assert_eq!(info["readers"], readers);
            std::fs::remove_dir_all(&root).unwrap();
        }
        // a sequential fp64 sum is not the tree's: the leaves are spread enough that the order shows in the bits
        let tree: Vec<u64> = Tree::eval(all.iter().cloned()).unwrap().iter().map(|x| x.to_bits()).collect();
        let seq: Vec<u64> =
            all.iter().skip(1).fold(all[0].clone(), |a, b| a.add(b.clone())).iter().map(|x| x.to_bits()).collect();
        assert_ne!(seq, tree);
    }

    #[test]
    fn a_merge_refuses_gaps_overlaps_and_disagreeing_shards_by_name() {
        let (n, kk) = (4usize, 2usize);
        let all = leaves(n, kk);
        let root = tmp("refuse");
        let shard = |name: &str, a: usize, b: usize, readers: Value| {
            let sdir = root.join(name);
            let parts = shard_nodes(n, a, b, &all[a..b])
                .into_iter()
                .map(|((lo, hi), v)| Part {
                    name: format!("q@{lo}-{hi}"),
                    dtype: "F64",
                    shape: vec![kk, kk],
                    bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                })
                .collect();
            write_module(&sdir, 1, Some((n, a, b)), parts, json!({"q": {"count": 1, "dropped": 0, "k": kk}}), readers);
            sdir
        };
        let r = json!({"q": ["x"]});
        let (a, b, c) = (shard("a", 0, 2, r.clone()), shard("b", 3, 4, r.clone()), shard("c", 1, 4, r.clone()));
        let e = merge(&[a.clone(), b.clone()], &root.join("o1")).unwrap_err();
        assert!(e.contains("the next batch is 2"), "{e}");
        let e = merge(&[a.clone(), c], &root.join("o2")).unwrap_err();
        assert!(e.contains("covers 1..4"), "{e}");
        let d = shard("d", 2, 4, json!({"q": ["y"]}));
        let e = merge(&[a.clone(), d], &root.join("o3")).unwrap_err();
        assert!(e.contains("`readers`"), "{e}");
        let e = merge(&[a], &root.join("o4")).unwrap_err();
        assert!(e.contains("cover batches 0..2 of 4"), "{e}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_comparison_matches_linears_by_key_across_qmap_names() {
        let root = tmp("compare");
        let h = |v: f32| Part {
            name: String::new(),
            dtype: "F32",
            shape: vec![2, 2],
            bytes: [v, 0.0, 0.0, v].iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let named = |p: Part, n: &str| Part { name: n.into(), ..p };
        write_module(
            &root.join("a"),
            1,
            None,
            vec![named(h(2.0), "layers.0.attn_in")],
            json!({"layers.0.attn_in": {"count": 8, "dropped": 0, "k": 2}}),
            json!({"layers.0.attn_in": ["q_proj", "k_proj"]}),
        );
        write_module(
            &root.join("b"),
            1,
            None,
            vec![named(h(2.0), "a:in"), named(h(3.0), "b:in")],
            json!({"a:in": {"count": 8, "dropped": 0, "k": 2}, "b:in": {"count": 8, "dropped": 0, "k": 2}}),
            json!({"a:in": ["q_proj"], "b:in": ["k_proj"]}),
        );
        let d = compare(&root.join("a"), &root.join("b")).unwrap();
        assert_eq!(d.len(), 2);
        let q = d.iter().find(|x| x.linear == "q_proj").unwrap();
        assert_eq!((q.differing, q.rel_frobenius), (0, 0.0));
        let k = d.iter().find(|x| x.linear == "k_proj").unwrap();
        assert_eq!(k.differing, 2);
        assert!((k.rel_frobenius - 0.5).abs() < 1e-12 && k.max_abs == 1.0, "{k:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
