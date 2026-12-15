//! The measured allocator: a loss/cost frontier of recipes, each class of tensors anchored on its own measured fork.
//!
//! **Inputs (an allocation spec, JSON):**
//! - scan reports (`rexl3-quant scan`, or the shared tool's): per configuration, the damage per kind of row;
//! - the floor per kind (a floor table from `rexl3-quant floor`, or numbers with their source);
//! - per class, the configuration that measured the whole class at its anchor width (`fork`), and a curve: the measured
//!   KL at other widths as a ratio to the anchor's, from uniform-width forks;
//! - decisions: each a set of tensors that takes one width (a class over a block of layers, or one tensor), with the
//!   configuration that measured the block (`block_fork`, its share of the class) and the widths it may take.
//!
//! **Model (each part a hypothesis the output labels):** a decision's damage per kind is the class fork's damage times
//! the block's share of the class's block forks times the class curve at the width. The curve is log-linear between
//! measured widths, extended below the narrowest by its first segment, and flat above the widest: no gain is claimed past
//! a measurement, so the frontier ends where measurement ends, and each point says whether it used a width beyond the
//! widest measured. The objective is the mean over the chosen kinds of the summed damage over the floor. Classes measured
//! sub-additive make the model over-predict; the check at the anchor widths compares the model with the measured
//! whole-pack fork when the reports hold one.
//!
//! **Cost:** decode bytes per token (and pack bytes) per decision as parameters times width: given directly
//! (`decode_params`, `pack_params`), or from the model's units priced at the serving operating point
//! ([`crate::pricing`]: routed experts by the distinct experts a verify round reads, dense linears once a round).
//! **Frontier:** for each weight `mu` on a log grid, every decision takes the width minimising its objective share plus
//! `mu` times its cost (separable, so exact for this model); distinct width sets are the frontier, sorted by pack bytes.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Class {
    pub name: String,
    /// the scan configuration of the whole class at its anchor width
    pub fork: String,
    /// the curve the class uses (another class's, when it has no second width measured)
    pub curve: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Decision {
    pub name: String,
    pub class: String,
    /// the scan configuration of this decision's block; absent: the decision is the whole class
    #[serde(default)]
    pub block_fork: Option<String>,
    pub widths: Vec<f64>,
    /// linear key patterns the decision covers (`model.layers.{0-5}.mlp.experts.`): for recipes and serving-point costs
    #[serde(default)]
    pub members: Vec<String>,
    /// costs as parameters: decode bytes per token = decode_params x width / 8, pack bytes = pack_params x width / 8
    #[serde(default)]
    pub decode_params: Option<f64>,
    #[serde(default)]
    pub pack_params: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuGrid {
    pub lo: f64,
    pub hi: f64,
    pub points: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AllocSpec {
    pub kinds: Vec<String>,
    /// floor KL per kind, with its source
    pub floor: BTreeMap<String, f64>,
    #[serde(default)]
    pub floor_source: String,
    /// width -> KL ratio to the class's anchor width, per curve name
    pub curves: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default)]
    pub curves_source: String,
    pub classes: Vec<Class>,
    pub decisions: Vec<Decision>,
    #[serde(default)]
    pub fixed_decode_bytes_per_token: f64,
    #[serde(default)]
    pub fixed_pack_bytes: f64,
    /// the configuration measuring every class together at the anchor widths, for the model check
    #[serde(default)]
    pub whole_fork: Option<String>,
    #[serde(default = "grid")]
    pub mu: MuGrid,
}

fn grid() -> MuGrid {
    MuGrid { lo: 1e-14, hi: 1e-7, points: 400 }
}

/// Damage per kind of every configuration of the merged reports.
pub fn merge_reports(reports: &[Value]) -> BTreeMap<String, BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    for r in reports {
        for (c, x) in r["results"].as_object().into_iter().flatten() {
            let pk: BTreeMap<String, f64> = x["per_kind"]
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), v["damage"].as_f64()?)))
                .collect();
            out.insert(c.clone(), pk);
        }
    }
    out
}

/// A curve at a width: log-linear between measured points, the first segment below the narrowest, flat past the widest.
pub fn curve_at(points: &BTreeMap<String, f64>, w: f64) -> Result<f64, String> {
    let mut p: Vec<(f64, f64)> = points.iter().filter_map(|(k, v)| Some((k.parse::<f64>().ok()?, v.ln()))).collect();
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    match p.len() {
        0 => Err("a curve has no points".into()),
        1 => Ok(p[0].1.exp()),
        n => {
            if w >= p[n - 1].0 {
                return Ok(p[n - 1].1.exp());
            }
            if w <= p[0].0 {
                let s = (p[1].1 - p[0].1) / (p[1].0 - p[0].0);
                return Ok((p[0].1 + s * (w - p[0].0)).exp());
            }
            let i = p.iter().position(|x| x.0 >= w).unwrap_or(n - 1);
            let (a, b) = (p[i - 1], p[i]);
            Ok((a.1 + (b.1 - a.1) * (w - a.0) / (b.0 - a.0)).exp())
        }
    }
}

fn widest(points: &BTreeMap<String, f64>) -> f64 {
    points.keys().filter_map(|k| k.parse::<f64>().ok()).fold(f64::NEG_INFINITY, f64::max)
}

/// Prices a decision without explicit parameters: (decode bytes per token per bit, pack bytes per bit).
pub type Cost<'a> = &'a dyn Fn(&Decision) -> Result<(f64, f64), String>;

/// A decision's options, by name.
pub type Options = Vec<(String, Vec<Opt>)>;

/// One option of a decision: width, damage per kind, decode bytes, pack bytes.
#[derive(Clone, Debug)]
pub struct Opt {
    pub width: f64,
    pub damage: Vec<f64>,
    pub decode: f64,
    pub pack: f64,
    pub beyond: bool,
}

/// Every decision's options. `cost(decision) -> (decode bytes per bit, pack bytes per bit)` prices decisions without
/// explicit parameters.
pub fn options(spec: &AllocSpec, damage: &BTreeMap<String, BTreeMap<String, f64>>, cost: Cost) -> Result<Options, String> {
    let vec = |c: &str| -> Result<Vec<f64>, String> {
        let m = damage.get(c).ok_or_else(|| format!("no scan configuration `{c}` in the reports"))?;
        spec.kinds.iter().map(|k| m.get(k).copied().ok_or_else(|| format!("configuration `{c}` has no kind `{k}`"))).collect()
    };
    let classes: BTreeMap<&str, &Class> = spec.classes.iter().map(|c| (c.name.as_str(), c)).collect();
    // block shares: each block fork over the sum of its class's block forks, per kind
    let mut sums: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for d in &spec.decisions {
        if let Some(b) = &d.block_fork {
            let v = vec(b)?;
            let e = sums.entry(d.class.as_str()).or_insert_with(|| vec![0.0; v.len()]);
            for (a, x) in e.iter_mut().zip(&v) {
                *a += x;
            }
        }
    }
    let mut out = Vec::new();
    for d in &spec.decisions {
        let c = classes.get(d.class.as_str()).ok_or_else(|| format!("decision `{}`: no class `{}`", d.name, d.class))?;
        let all = vec(&c.fork)?;
        let share: Vec<f64> = match &d.block_fork {
            Some(b) => vec(b)?.iter().zip(&sums[d.class.as_str()]).map(|(x, s)| x / s).collect(),
            None => vec![1.0; spec.kinds.len()],
        };
        let curve = spec.curves.get(&c.curve).ok_or_else(|| format!("class `{}`: no curve `{}`", c.name, c.curve))?;
        let (dec_bit, pack_bit) = match (d.decode_params, d.pack_params) {
            (Some(a), Some(b)) => (a / 8.0, b / 8.0),
            _ => cost(d)?,
        };
        let mut opts = Vec::new();
        for &w in &d.widths {
            let g = curve_at(curve, w)?;
            opts.push(Opt {
                width: w,
                damage: all.iter().zip(&share).map(|(a, s)| a * s * g).collect(),
                decode: dec_bit * w,
                pack: pack_bit * w,
                beyond: w > widest(curve),
            });
        }
        out.push((d.name.clone(), opts));
    }
    Ok(out)
}

/// The frontier over the options.
pub fn frontier(spec: &AllocSpec, opts: &[(String, Vec<Opt>)]) -> Vec<Value> {
    let floor: Vec<f64> = spec.kinds.iter().map(|k| spec.floor.get(k).copied().unwrap_or(f64::NAN)).collect();
    let obj = |d: &[f64]| d.iter().zip(&floor).map(|(a, f)| a / f).sum::<f64>() / d.len() as f64;
    let mut seen = BTreeSet::new();
    let mut pts = Vec::new();
    let n = spec.mu.points.max(2);
    let (l0, l1) = (spec.mu.lo.log10(), spec.mu.hi.log10());
    for i in 0..n {
        let mu = 10f64.powf(l0 + (l1 - l0) * i as f64 / (n - 1) as f64);
        let pick: Vec<&Opt> = opts
            .iter()
            .map(|(_, o)| {
                o.iter()
                    .min_by(|a, b| (obj(&a.damage) + mu * a.decode).total_cmp(&(obj(&b.damage) + mu * b.decode)))
                    .unwrap_or(&o[0])
            })
            .collect();
        let key: Vec<String> = pick.iter().map(|p| p.width.to_string()).collect();
        if !seen.insert(key) {
            continue;
        }
        let mut d = vec![0.0; floor.len()];
        for p in &pick {
            for (a, x) in d.iter_mut().zip(&p.damage) {
                *a += x;
            }
        }
        let ratio: Vec<f64> = d.iter().zip(&floor).map(|(a, f)| a / f).collect();
        let decode = pick.iter().map(|p| p.decode).sum::<f64>() + spec.fixed_decode_bytes_per_token;
        pts.push(json!({
            "widths": opts.iter().zip(&pick).map(|((n, _), p)| (n.clone(), json!(p.width))).collect::<serde_json::Map<_, _>>(),
            "mean_ratio": obj(&d),
            "max_ratio": ratio.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            "ratio_per_kind": spec.kinds.iter().zip(&ratio).map(|(k, r)| (k.clone(), json!((r * 1000.0).round() / 1000.0))).collect::<serde_json::Map<_, _>>(),
            "decode_bytes_per_token": decode,
            "pack_bytes_quantized": pick.iter().map(|p| p.pack).sum::<f64>() + spec.fixed_pack_bytes,
            "beyond_measured": pick.iter().any(|p| p.beyond),
        }));
    }
    pts.sort_by(|a, b| {
        a["pack_bytes_quantized"].as_f64().unwrap_or(0.0).total_cmp(&b["pack_bytes_quantized"].as_f64().unwrap_or(0.0))
    });
    pts
}

/// The model at the anchor widths (the curves' value 1) against the measured whole fork, when the reports have one.
pub fn anchor_check(spec: &AllocSpec, damage: &BTreeMap<String, BTreeMap<String, f64>>) -> Value {
    let floor: Vec<f64> = spec.kinds.iter().map(|k| spec.floor.get(k).copied().unwrap_or(f64::NAN)).collect();
    let mean = |v: &[f64]| v.iter().zip(&floor).map(|(a, f)| a / f).sum::<f64>() / v.len() as f64;
    let mut model = vec![0.0; floor.len()];
    for c in &spec.classes {
        if let Some(m) = damage.get(&c.fork) {
            for (a, k) in model.iter_mut().zip(&spec.kinds) {
                *a += m.get(k).copied().unwrap_or(0.0);
            }
        }
    }
    let measured = spec
        .whole_fork
        .as_ref()
        .and_then(|w| damage.get(w))
        .map(|m| spec.kinds.iter().map(|k| m.get(k).copied().unwrap_or(f64::NAN)).collect::<Vec<_>>());
    json!({"model_mean_ratio_at_anchor_widths": mean(&model), "measured_whole_fork_mean_ratio": measured.as_ref().map(|m| mean(m)),
        "note": "the model adds class damages; a measured whole fork below it means the classes are sub-additive and the model over-predicts"})
}

/// Expands member patterns with layer ranges: `model.layers.{0-5}.mlp.experts.` -> six prefixes.
pub fn expand(pattern: &str) -> Vec<String> {
    let (Some(a), Some(b)) = (pattern.find('{'), pattern.find('}')) else { return vec![pattern.to_string()] };
    let inner = &pattern[a + 1..b];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let (lo, hi) = match part.split_once('-') {
            Some((x, y)) => (x.trim().parse().unwrap_or(0usize), y.trim().parse().unwrap_or(0usize)),
            None => {
                let v = part.trim().parse().unwrap_or(0usize);
                (v, v)
            }
        };
        for i in lo..=hi {
            out.extend(expand(&format!("{}{i}{}", &pattern[..a], &pattern[b + 1..])));
        }
    }
    out
}

/// Whether a linear key belongs to a decision. A prefix ending in `.` must be followed by more of the key; any other
/// prefix matches the key exactly or as a dotted prefix.
pub fn member(key: &str, prefixes: &[String]) -> bool {
    prefixes.iter().any(|p| key == p || (key.starts_with(p.as_str()) && (p.ends_with('.') || key[p.len()..].starts_with('.'))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_interpolate_log_linearly_extrapolate_down_and_stay_flat_up() {
        let c: BTreeMap<String, f64> = [("3".into(), 1.0), ("5".into(), 0.25)].into();
        assert!((curve_at(&c, 4.0).unwrap() - 0.5).abs() < 1e-12);
        assert!((curve_at(&c, 2.0).unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(curve_at(&c, 8.0).unwrap(), 0.25);
        assert_eq!(expand("m.{0-2,5}.x"), ["m.0.x", "m.1.x", "m.2.x", "m.5.x"]);
        assert!(member("model.layers.1.mlp.experts.3.up_proj", &["model.layers.1.mlp.experts.".into()]));
        assert!(!member("model.layers.10.x", &["model.layers.1".into()]));
    }

    #[test]
    fn the_frontier_trades_damage_for_bytes_and_flags_widths_past_measurement() {
        let rep = json!({"results": {
            "experts": {"per_kind": {"a": {"damage": 0.04}, "b": {"damage": 0.02}}},
            "E0": {"per_kind": {"a": {"damage": 0.03}, "b": {"damage": 0.01}}},
            "E1": {"per_kind": {"a": {"damage": 0.01}, "b": {"damage": 0.01}}},
            "all": {"per_kind": {"a": {"damage": 0.035}, "b": {"damage": 0.018}}}}});
        let spec: AllocSpec = serde_json::from_value(json!({
            "kinds": ["a", "b"], "floor": {"a": 0.01, "b": 0.01},
            "curves": {"experts": {"3": 1.0, "5": 0.4}},
            "classes": [{"name": "experts", "fork": "experts", "curve": "experts"}],
            "decisions": [
                {"name": "E0", "class": "experts", "block_fork": "E0", "widths": [2, 3, 4, 5, 6], "decode_params": 1e9, "pack_params": 2e9},
                {"name": "E1", "class": "experts", "block_fork": "E1", "widths": [2, 3, 4, 5, 6], "decode_params": 1e9, "pack_params": 2e9}],
            "whole_fork": "all", "mu": {"lo": 1e-12, "hi": 1e-6, "points": 200}})).unwrap();
        let dmg = merge_reports(&[rep]);
        let o = options(&spec, &dmg, &|_| Err("no".into())).unwrap();
        // E0 carries 0.75 of the class on kind a, 0.5 on b
        assert!((o[0].1[1].damage[0] - 0.03).abs() < 1e-12 && (o[0].1[1].damage[1] - 0.01).abs() < 1e-12);
        let f = frontier(&spec, &o);
        assert!(f.len() >= 3);
        let first = &f[0];
        let last = &f[f.len() - 1];
        assert!(first["mean_ratio"].as_f64().unwrap() > last["mean_ratio"].as_f64().unwrap());
        assert!(first["pack_bytes_quantized"].as_f64().unwrap() < last["pack_bytes_quantized"].as_f64().unwrap());
        // width 6 is past the widest measured (5) and gains nothing, so it is never chosen over 5
        assert!(f.iter().all(|p| p["widths"]["E0"] != 6.0));
        // the heavier block gets its bits first
        assert!(f.iter().any(|p| p["widths"]["E0"].as_f64() > p["widths"]["E1"].as_f64()));
        let chk = anchor_check(&spec, &dmg);
        assert!((chk["model_mean_ratio_at_anchor_widths"].as_f64().unwrap() - 3.0).abs() < 1e-12);
        assert!((chk["measured_whole_fork_mean_ratio"].as_f64().unwrap() - 2.65).abs() < 1e-12);
    }
}
