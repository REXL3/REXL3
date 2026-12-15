//! `rexl3-sage allocate`: the measured frontier and the plan table, priced at the serving operating point.
//!
//! Rows come from three places: the frontier of a measured allocation spec ([`crate::frontier`]); recipes to price as
//! they are (`--row NAME=FILE`, a recipe file in either layout, for example a published pack's recipe); and width
//! settings per role (`--uniform NAME=expert:4,attention:6,...`). Each row shows recipe settings only (widths per role,
//! mean bits), its size, memory per rank and the memory left on each node, bytes read per token and the weight-read
//! ceiling serially and at the speculative operating point, its quality with the quality's label (estimated from
//! measured forks, measured by `rexl3-quant eval`, or imported with its source), and which companion models still fit
//! beside it on one node and on every node. The recommendation is the best-quality row that leaves room on every node
//! for the largest companion any row leaves room for; quality order uses measured or imported figures first and says
//! when it falls back to mean bits.

use crate::frontier::{self, AllocSpec};
use crate::pricing::{self, Companion, Serving, Stored};
use crate::recipe::{Choice, Recipe};
use crate::sage_recipe;
use crate::units::UnitList;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// One row's quality.
#[derive(Clone, Debug)]
pub struct Quality {
    pub value: Value,
    pub label: String,
    pub method: String,
    /// lower is better: a measured or imported KL
    pub order: Option<f64>,
    /// lower is better: a predicted mean ratio to the floor (frontier rows); ordered only among themselves
    pub predicted_ratio: Option<f64>,
}

/// A row to price.
pub struct Row {
    pub name: String,
    pub source: String,
    pub recipe: Recipe,
    pub quality: Option<Quality>,
}

/// A recipe from a file in either layout (JSON: this module's; otherwise the YAML layout), completed with `keep`.
pub fn load_recipe(p: &Path, units: &UnitList) -> Result<Recipe, String> {
    let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if text.trim_start().starts_with('{') {
        let mut r: Recipe = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
        for l in units.linears() {
            r.choices.entry(l.key.clone()).or_insert(Choice::Keep);
        }
        return Ok(r);
    }
    let sage = sage_recipe::parse(&text).map_err(|e| format!("{}: {e}", p.display()))?;
    sage.to_recipe(&units.model_type, Some(units)).map_err(|e| format!("{}: {e}", p.display()))
}

/// A recipe from widths per role (`expert:4,attention:6`); unlisted roles kept.
pub fn uniform(spec: &str, units: &UnitList) -> Result<Recipe, String> {
    let mut by_role = BTreeMap::new();
    for part in spec.split(',').filter(|s| !s.is_empty()) {
        let (r, w) = part.split_once(':').ok_or_else(|| format!("`{part}`: ROLE:BITS"))?;
        by_role.insert(r.to_string(), w.parse::<f64>().map_err(|_| format!("`{part}`: ROLE:BITS"))?);
    }
    let choices = units
        .linears()
        .map(|l| (l.key.clone(), by_role.get(&l.role).map(|w| Choice::Bits(*w)).unwrap_or(Choice::Keep)))
        .collect();
    Ok(Recipe {
        model_type: units.model_type.clone(),
        policy: format!("widths {spec}"),
        seed: 0,
        choices,
        source_header: String::new(),
    })
}

/// Quality from `rexl3-quant eval`'s eval.json: a `target` eval gives the measured KL and top-1; a `drafter` eval gives the
/// measured acceptance of the drafter against its source (accepted tokens per round, and the paired difference with its
/// interval). The drafter figure is kept as measured: it is not a KL, so it does not order rows. Or an imported figure,
/// `{"kl": X, "top1": Y, "label": "imported" | "estimated", "method": ...}`, which must say what it is and where it came
/// from; a measured label is refused on an import. Any other role is refused by name.
pub fn load_quality(p: &Path) -> Result<Quality, String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?)
        .map_err(|e| format!("{}: {e}", p.display()))?;
    let refuse = |why: &str| format!("{}: {why}", p.display());
    match v.get("role") {
        Some(Value::String(role)) if role == "target" => {
            let kl = v["pooled"]["kl_mean"].as_f64().ok_or_else(|| refuse("a target eval needs `pooled.kl_mean`"))?;
            Ok(Quality {
                value: json!({"kl": kl, "top1": v["pooled"]["top1_agreement"], "per_kind": v["per_kind"].as_object().map(|m| m.iter().map(|(k, c)| (k.clone(), c["floor_multiple"]["est"].clone())).collect::<Map<_, _>>())}),
                label: "measured".into(),
                method: format!("rexl3-quant eval ({}): {}", p.display(), v["method"].as_str().unwrap_or("")),
                order: Some(kl),
                predicted_ratio: None,
            })
        }
        Some(Value::String(role)) if role == "drafter" => {
            let est = v["difference"]["est"].as_f64().ok_or_else(|| refuse("a drafter eval needs `difference.est`"))?;
            Ok(Quality {
                value: json!({"acceptance": {
                    "anchors": v["anchors"], "depth": v["depth"],
                    "source_accepted_per_round": v["source_accepted_per_round"],
                    "pack_accepted_per_round": v["pack_accepted_per_round"],
                    "difference": {"est": est, "ci95": v["difference"]["ci95"]},
                }}),
                label: "measured".into(),
                method: format!("rexl3-quant eval --role drafter ({}): {}", p.display(), v["method"].as_str().unwrap_or("")),
                order: None,
                predicted_ratio: None,
            })
        }
        Some(other) => Err(refuse(&format!("unknown quality role {other}: expected `target` or `drafter`"))),
        None => {
            let label = v["label"].as_str().ok_or_else(|| refuse("an imported quality needs a `label`"))?;
            // a measured figure comes only from `rexl3-quant eval` (roles target and drafter), never from an import
            if !matches!(label, "imported" | "estimated") {
                return Err(refuse(&format!(
                    "an imported quality's label is `imported` or `estimated`, not `{label}` (measured figures come from rexl3-quant eval)"
                )));
            }
            let method = v["method"].as_str().ok_or_else(|| refuse("an imported quality needs a `method`"))?;
            Ok(Quality {
                value: json!({"kl": v["kl"], "top1": v["top1"]}),
                label: label.into(),
                method: method.into(),
                order: v["kl"].as_f64(),
                predicted_ratio: None,
            })
        }
    }
}

/// Settings of a recipe: mean bits per role over quantized linears, and the roles kept.
pub fn settings(r: &Recipe, units: &UnitList) -> Value {
    let mut by: BTreeMap<String, (f64, f64, u64)> = BTreeMap::new();
    for l in units.linears() {
        let e = by.entry(l.role.clone()).or_default();
        match r.choices.get(&l.key) {
            Some(Choice::Bits(b)) => {
                e.0 += b * l.params() as f64;
                e.1 += l.params() as f64;
            }
            _ => e.2 += 1,
        }
    }
    by.into_iter()
        .map(|(role, (b, p, kept))| {
            (
                role,
                if p > 0.0 {
                    json!({"mean_bits": (b / p * 1000.0).round() / 1000.0, "kept_linears": kept})
                } else {
                    json!("kept")
                },
            )
        })
        .collect::<Map<_, _>>()
        .into()
}

/// Prices every row and returns the table.
pub fn table(rows: &[Row], units: &UnitList, stored: &[Stored], s: &Serving, companions: &[Companion]) -> Value {
    let gb = 1e9;
    let mut out = Vec::new();
    for r in rows {
        let p = pricing::price(&r.recipe, units, stored, s);
        let fit = pricing::companions_fit(&p.node_free_gib, companions);
        let stored_resident: f64 = stored.iter().filter(|x| x.resident).map(|x| x.bytes as f64).sum();
        let sidecar: f64 = stored.iter().filter(|x| !x.resident).map(|x| x.bytes as f64).sum();
        out.push(json!({
            "name": r.name, "source": r.source, "recipe_sha256": r.recipe.sha256(),
            "settings": settings(&r.recipe, units),
            "mean_bits_quantized": (p.mean_bits_quantized * 1000.0).round() / 1000.0,
            "pack_gb": (p.pack_bytes_linears + stored_resident) / gb,
            "sidecar_gb": sidecar / gb,
            "rank_resident_gib": p.rank_resident_gib, "node_free_gib": p.node_free_gib,
            "serial_gb_per_token_per_rank": p.serial_bytes_per_rank / gb, "serial_tok_s_ceiling": p.serial_tok_s,
            "spec": p.spec,
            "quality": r.quality.as_ref().map(|q| json!({"value": q.value, "label": q.label, "method": q.method})),
            "companions": fit,
        }));
    }
    // per row: room for the smallest companion on every node, on one node only, or none
    let smallest = companions.iter().map(|c| c.resident_gib.value).fold(f64::INFINITY, f64::min);
    for r in out.iter_mut() {
        let free: Vec<f64> = r["node_free_gib"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
        let (lo, hi) =
            (free.iter().cloned().fold(f64::INFINITY, f64::min), free.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
        r["room_for_smallest_companion"] = json!(if companions.is_empty() {
            "no companion set"
        } else if lo >= smallest {
            "every node"
        } else if hi >= smallest {
            "one node"
        } else {
            "none"
        });
    }
    let mut per_companion = Vec::new();
    for c in companions.iter().rev() {
        let fits: Vec<usize> = (0..out.len())
            .filter(|i| {
                out[*i]["node_free_gib"]
                    .as_array()
                    .is_some_and(|f| f.iter().all(|x| x.as_f64().is_some_and(|x| x >= c.resident_gib.value)))
            })
            .collect();
        if let Some(i) = best(&out, rows, &fits) {
            per_companion.push(json!({"companion": c.name, "profile": c.profile, "resident_gib": c.resident_gib.value, "label": c.resident_gib.label, "on_main": c.on_main, "best_row": out[i.0]["name"], "basis": i.1}));
        }
    }
    let mut rec = recommend(&out, rows);
    rec["best_row_per_companion_on_every_node"] = json!(per_companion);
    json!({"method": pricing::method(s), "rows": out, "recommendation": rec,
        "companion_set": companions.iter().map(|c| json!({"name": c.name, "profile": c.profile, "resident_gib": c.resident_gib, "on_main": c.on_main, "note": c.note})).collect::<Vec<_>>()})
}

fn recommend(rows: &[Value], src: &[Row]) -> Value {
    let largest = rows
        .iter()
        .filter_map(|r| {
            Some((
                r["companions"]["largest_on_every_node_gib"].as_f64()?,
                r["companions"]["largest_on_every_node"].as_str()?.to_string(),
            ))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let Some((need, comp)) = largest else {
        return json!({"note": "no row leaves room on every node for any companion in the set"});
    };
    let ok: Vec<usize> = (0..rows.len())
        .filter(|i| rows[*i]["companions"]["largest_on_every_node_gib"].as_f64().is_some_and(|g| g >= need))
        .collect();
    let Some((pick, basis)) = best(rows, src, &ok) else { return json!({"note": "no row"}) };
    json!({"row": rows[pick]["name"], "companion_on_every_node": comp, "companion_gib": need, "basis": basis,
        "rows_with_room": ok.iter().map(|i| rows[*i]["name"].clone()).collect::<Vec<_>>()})
}

/// The best-quality row among `ok`: the lowest KL among rows with a quality figure, else the most mean bits (a proxy).
fn best(rows: &[Value], src: &[Row], ok: &[usize]) -> Option<(usize, &'static str)> {
    let order = |i: usize| src[i].quality.as_ref().and_then(|q| q.order);
    let measured: Vec<usize> = ok.iter().copied().filter(|i| order(*i).is_some()).collect();
    if let Some(i) =
        measured.iter().copied().min_by(|a, b| order(*a).unwrap_or(f64::INFINITY).total_cmp(&order(*b).unwrap_or(f64::INFINITY)))
    {
        return Some((i, "the lowest KL among rows with a measured or imported quality figure"));
    }
    let ratio = |i: usize| src[i].quality.as_ref().and_then(|q| q.predicted_ratio);
    if let Some(i) = ok
        .iter()
        .copied()
        .filter(|i| ratio(*i).is_some())
        .min_by(|a, b| ratio(*a).unwrap_or(f64::INFINITY).total_cmp(&ratio(*b).unwrap_or(f64::INFINITY)))
    {
        return Some((i, "the lowest predicted damage over the floor among frontier rows (estimated from measured forks; no row here has a measured figure)"));
    }
    let bits = |i: usize| rows[i]["mean_bits_quantized"].as_f64().unwrap_or(0.0);
    ok.iter()
        .copied()
        .max_by(|a, b| bits(*a).total_cmp(&bits(*b)))
        .map(|i| (i, "no row here has a quality figure: the most mean bits stands in for quality (a proxy, not a measurement)"))
}

/// The table as markdown.
pub fn markdown(t: &Value) -> String {
    let mut s = vec![
        "| row | mean bits | pack GB | per-rank GiB | free GiB per node | serial GB/tok/rank | serial tok/s | spec tok/s | quality | room for the smallest companion | companions on every node | on one node only |".to_string(),
        "|---|---|---|---|---|---|---|---|---|---|---|---|".to_string(),
    ];
    for r in t["rows"].as_array().into_iter().flatten() {
        let f = |v: &Value| {
            v.as_array()
                .map(|a| a.iter().map(|x| format!("{:.1}", x.as_f64().unwrap_or(f64::NAN))).collect::<Vec<_>>().join(" / "))
                .unwrap_or_default()
        };
        let every: Vec<String> =
            r["companions"]["every_node"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect();
        let one: Vec<String> = r["companions"]["one_node"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str().map(String::from))
            .filter(|x| !every.contains(x))
            .collect();
        let q = match &r["quality"] {
            Value::Null => "not measured".to_string(),
            q if q["value"]["mean_ratio_to_floor"].is_number() => {
                format!(
                    "predicted {:.2}x floor ({})",
                    q["value"]["mean_ratio_to_floor"].as_f64().unwrap_or(f64::NAN),
                    q["label"].as_str().unwrap_or("")
                )
            }
            q if q["value"]["acceptance"].is_object() => {
                let a = &q["value"]["acceptance"];
                let ci = &a["difference"]["ci95"];
                format!(
                    "drafter accepts {:.2} tokens per round, source {:.2}; difference {:.2} (95% CI {:.2} to {:.2}); {} anchors, depth {} ({})",
                    a["pack_accepted_per_round"].as_f64().unwrap_or(f64::NAN),
                    a["source_accepted_per_round"].as_f64().unwrap_or(f64::NAN),
                    a["difference"]["est"].as_f64().unwrap_or(f64::NAN),
                    ci[0].as_f64().unwrap_or(f64::NAN),
                    ci[1].as_f64().unwrap_or(f64::NAN),
                    a["anchors"],
                    a["depth"],
                    q["label"].as_str().unwrap_or("")
                )
            }
            q => format!("KL {} top-1 {} ({})", q["value"]["kl"], q["value"]["top1"], q["label"].as_str().unwrap_or("")),
        };
        s.push(format!(
            "| {} | {} | {:.2} | {} | {} | {:.2} | {:.1} | {} | {} | {} | {} | {} |",
            r["name"].as_str().unwrap_or(""),
            r["mean_bits_quantized"],
            r["pack_gb"].as_f64().unwrap_or(f64::NAN),
            f(&r["rank_resident_gib"]),
            f(&r["node_free_gib"]),
            r["serial_gb_per_token_per_rank"].as_f64().unwrap_or(f64::NAN),
            r["serial_tok_s_ceiling"].as_f64().unwrap_or(f64::NAN),
            r["spec"]["tok_s"].as_f64().map(|x| format!("{x:.1}")).unwrap_or("-".into()),
            q,
            r["room_for_smallest_companion"].as_str().unwrap_or(""),
            short(&every),
            short(&one)
        ));
    }
    let rec = &t["recommendation"];
    s.push(String::new());
    for c in rec["best_row_per_companion_on_every_node"].as_array().into_iter().flatten() {
        s.push(format!(
            "- with {} ({}, {:.1} GiB {}{}) on every node: best row {}",
            c["companion"].as_str().unwrap_or(""),
            c["profile"].as_str().unwrap_or(""),
            c["resident_gib"].as_f64().unwrap_or(f64::NAN),
            c["label"].as_str().unwrap_or(""),
            if c["on_main"] == false { "; once the family is on main" } else { "" },
            c["best_row"]
        ));
    }
    s.push(format!(
        "recommended: {} (room for {} on every node; {})",
        rec["row"],
        rec["companion_on_every_node"],
        rec["basis"].as_str().unwrap_or(rec["note"].as_str().unwrap_or(""))
    ));
    s.push(format!("\nmethod: {}", t["method"].as_str().unwrap_or("")));
    s.join("\n") + "\n"
}

fn short(v: &[String]) -> String {
    match v.len() {
        0 => "none".into(),
        n => format!("{n}, largest {}", v.last().map(String::as_str).unwrap_or("")),
    }
}

/// The frontier of a spec, with the anchor check.
pub fn measured_frontier(spec: &AllocSpec, reports: &[Value], cost: frontier::Cost) -> Result<Value, String> {
    let dmg = frontier::merge_reports(reports);
    let opts = frontier::options(spec, &dmg, cost)?;
    let pts = frontier::frontier(spec, &opts);
    Ok(
        json!({"label": "estimated from measured forks", "model": "class-anchored: class fork x block share x measured KL-against-width curve, flat past the widest measured width",
        "floor_source": spec.floor_source, "curves_source": spec.curves_source,
        "check_at_anchor_widths": frontier::anchor_check(spec, &dmg), "frontier": pts}),
    )
}

/// A frontier point as a recipe over the units: each decision's members at its width, the rest from `base`.
pub fn point_recipe(spec: &AllocSpec, point: &Value, units: &UnitList, base: &Recipe) -> Recipe {
    let mut r = base.clone();
    r.policy = "measured frontier".into();
    for d in &spec.decisions {
        let Some(w) = point["widths"][&d.name].as_f64() else { continue };
        let pre: Vec<String> = d.members.iter().flat_map(|m| frontier::expand(m)).collect();
        for l in units.linears() {
            if frontier::member(&l.key, &pre) {
                r.choices.insert(l.key.clone(), Choice::Bits(w));
            }
        }
    }
    r
}

/// Serving-point costs of a decision from its members: decode bytes per token per rank, and pack bytes, per bit.
pub fn member_cost(d: &frontier::Decision, units: &UnitList, s: &Serving, at_spec: bool) -> Result<(f64, f64), String> {
    if d.members.is_empty() {
        return Err(format!("decision `{}` has neither decode_params/pack_params nor members", d.name));
    }
    let pre: Vec<String> = d.members.iter().flat_map(|m| frontier::expand(m)).collect();
    let tp = s.tp.max(1) as f64;
    let (mut dec, mut pack) = (0f64, 0f64);
    let (rows, frac, tokens) = match (&s.spec, at_spec) {
        (Some(sp), true) => {
            let rows = sp.depth + 1;
            let f = sp.distinct_fraction.get(&rows.to_string()).copied().unwrap_or_else(|| {
                let (e, k) = (s.experts as f64, s.experts_per_token as f64);
                e * (1.0 - (1.0 - k / e).powi(rows as i32)) / (rows as f64 * k)
            });
            (rows as f64, f, 1.0 + sp.accepted_per_round.value)
        }
        _ => (1.0, 1.0, 1.0),
    };
    let mut any = false;
    for l in units.linears().filter(|l| frontier::member(&l.key, &pre)) {
        any = true;
        let p = l.params() as f64 / 8.0;
        pack += p;
        let share = match s.place(&l.key, &l.role) {
            pricing::Place::Split => 1.0 / tp,
            _ => 1.0,
        };
        dec += if l.role == "expert" {
            p * share * s.experts_per_token as f64 / s.experts as f64 * rows * frac / tokens
        } else {
            p * share / tokens
        };
    }
    if !any {
        return Err(format!("decision `{}`: its members match no linear of the model", d.name));
    }
    Ok((dec, pack))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pricing::{Input, Place, PlaceRule, Spec};
    use crate::testutil::toy_units;

    fn serving() -> Serving {
        let i = |v: f64| Input { value: v, label: "estimated".into(), method: "test".into() };
        Serving {
            family: "toy".into(),
            tp: 2,
            bandwidth_bytes_s: i(1e9),
            experts: 2,
            experts_per_token: 1,
            placement: vec![PlaceRule { r#match: "role:expert".into(), place: Place::Split }],
            kept_bytes_per_param: 2.0,
            spec: Some(Spec {
                depth: 2,
                accepted_per_round: i(1.5),
                distinct_fraction: [("3".to_string(), 0.6)].into(),
                distinct_label: String::new(),
                distinct_method: String::new(),
                draft_bytes_per_round: i(10.0),
            }),
            kv_read_fixed_bytes: i(0.0),
            kv_read_bytes_per_depth_token: i(0.0),
            depth: 0.0,
            kv_bytes_per_token: i(0.0),
            kv_fixed_bytes_per_slot: i(0.0),
            window: 0,
            slots: 1,
            collectives_per_step: 0.0,
            collective_latency_s: i(0.0),
            drafter_resident_bytes: i(0.0),
            node_available_gib: i(10.0),
            engine_floor_gib: i(1.0),
            other_resident_bytes: None,
        }
    }

    #[test]
    fn a_decisions_serving_cost_per_bit_is_the_price_difference_of_one_bit() {
        let units = toy_units();
        let s = serving();
        let spec: AllocSpec = serde_json::from_value(json!({"kinds": ["a"], "floor": {"a": 1.0}, "curves": {"e": {"4": 1.0}},
            "classes": [{"name": "e", "fork": "e", "curve": "e"}],
            "decisions": [{"name": "E", "class": "e", "widths": [4, 5], "members": ["m.{0-1}."]}, {"name": "H", "class": "e", "widths": [4, 5], "members": ["head"]}]})).unwrap();
        let base = uniform("", &units).unwrap();
        let at = |e: f64, h: f64| point_recipe(&spec, &json!({"widths": {"E": e, "H": h}}), &units, &base);
        let tok = |r: &Recipe| pricing::price(r, &units, &[], &s).spec.unwrap()["bytes_per_token_per_rank"].as_f64().unwrap();
        let (de, pe) = member_cost(&spec.decisions[0], &units, &s, true).unwrap();
        let (dh, ph) = member_cost(&spec.decisions[1], &units, &s, true).unwrap();
        assert!((tok(&at(5.0, 4.0)) - tok(&at(4.0, 4.0)) - de).abs() < 1e-9, "experts");
        assert!((tok(&at(4.0, 5.0)) - tok(&at(4.0, 4.0)) - dh).abs() < 1e-9, "head");
        let pack = |r: &Recipe| pricing::price(r, &units, &[], &s).pack_bytes_linears;
        assert!(
            (pack(&at(5.0, 4.0)) - pack(&at(4.0, 4.0)) - pe).abs() < 1e-9
                && (pack(&at(4.0, 5.0)) - pack(&at(4.0, 4.0)) - ph).abs() < 1e-9
        );
        assert_eq!(at(5.0, 4.0).choices["m.1.down"], Choice::Bits(5.0));
        assert!(member_cost(
            &serde_json::from_value(json!({"name": "X", "class": "e", "widths": [4], "members": ["ghost"]})).unwrap(),
            &units,
            &s,
            true
        )
        .is_err());
    }
}
