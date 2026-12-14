// The recipe file layout read and written here is that of vcruz305's SAGE-EXL3 recipes (`recipes/<model>/*.yaml`: a
// header and a `tensors:` map of linear prefix to bits), MIT License, Copyright (c) 2026 Victor Angel Cruz. Only the file
// layout is shared; recorded in THIRD_PARTY_NOTICES.md.

//! Recipe files in the YAML layout of the SAGE-EXL3 toolkit, to and from this module's [`Recipe`].
//!
//! The layout: top-level `key: value` header lines (and indented blocks under them), then `tensors:` with one
//! `  <linear prefix>: <bits>` line per EXL3 linear. A linear the map does not list is stored as the checkpoint has it.
//! Import keeps the header lines as the recipe's `source_header`, so an export carries `model`, `source_revision`,
//! `target_bpw` and any policy block back out. The identity lines this module writes itself (`model_type`, `seed`,
//! `recipe_sha256`, and `policy` where it is a scalar) are read into the recipe but not kept as header text: export
//! regenerates them, and re-importing an export reproduces the `recipe_sha256` it wrote. Export writes the kept header,
//! the identity lines, then the map sorted by key. Both directions need no YAML library: the reader takes the flat
//! `tensors:` block and top-level scalars, which is all the layout uses for what a pack stores, and refuses anything else
//! under `tensors:`.

use crate::recipe::{Choice, Recipe};
use crate::units::UnitList;
use std::collections::BTreeMap;

/// The header keys this module writes itself on export. They are read, but not kept as header text, so an export does
/// not repeat them. `policy` is one of them only as a scalar: a policy block is kept as header text.
const IDENTITY_KEYS: [&str; 3] = ["model_type", "seed", "recipe_sha256"];

/// A recipe file as read.
#[derive(Clone, Debug, PartialEq)]
pub struct SageRecipe {
    /// the header lines before `tensors:`, minus the identity lines (see [`IDENTITY_KEYS`])
    pub header_text: String,
    /// the top-level scalar header values (`schema`, `model`, `source_revision`, `target_bpw`, `policy`, `seed`, ...)
    pub header: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, f64>,
}

/// A scalar header value as written: single-quoted (with `''` for a quote), double-quoted, or bare.
fn unquote(v: &str) -> String {
    if v.len() >= 2 && v.starts_with('\'') && v.ends_with('\'') {
        v[1..v.len() - 1].replace("''", "'")
    } else if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
        v[1..v.len() - 1].to_string()
    } else {
        v.to_string()
    }
}

pub fn parse(text: &str) -> Result<SageRecipe, String> {
    let mut header_text = String::new();
    let mut header = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut in_tensors = false;
    for (n, line) in text.lines().enumerate() {
        if !in_tensors {
            if line.trim_end() == "tensors:" {
                in_tensors = true;
                continue;
            }
            // a top-level scalar is read into the header; the identity lines are read but not kept as header text
            let scalar = (!line.starts_with([' ', '-', '#'])).then(|| line.split_once(':')).flatten();
            if let Some((k, v)) = scalar {
                let (k, v) = (k.trim(), v.trim());
                if !v.is_empty() {
                    header.insert(k.to_string(), unquote(v));
                }
                if IDENTITY_KEYS.contains(&k) || (k == "policy" && !v.is_empty()) {
                    continue;
                }
            }
            header_text.push_str(line);
            header_text.push('\n');
            continue;
        }
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        if !line.starts_with(' ') {
            // a top-level key after the map ends it; the layout has none, keep it in the header
            in_tensors = false;
            header_text.push_str(line);
            header_text.push('\n');
            continue;
        }
        let (k, v) = line.trim().split_once(':').ok_or_else(|| format!("line {}: `{line}` is not `prefix: bits`", n + 1))?;
        let v = v.trim();
        let bits: f64 = v.parse().map_err(|_| {
            format!("line {}: `{}` has `{v}`, not a width (only numeric widths are read under tensors:)", n + 1, k.trim())
        })?;
        if (bits * 2.0).fract() != 0.0 || !(1.0..=8.0).contains(&bits) {
            return Err(format!("line {}: `{}`: {bits} is not a width the format stores", n + 1, k.trim()));
        }
        if tensors.insert(k.trim().trim_matches(['\'', '"']).to_string(), bits).is_some() {
            return Err(format!("line {}: `{}` is listed twice", n + 1, k.trim()));
        }
    }
    if tensors.is_empty() {
        return Err("no `tensors:` map: not a recipe in this layout".into());
    }
    Ok(SageRecipe { header_text, header, tensors })
}

impl SageRecipe {
    /// This module's recipe: the listed linears at their widths and, with `units`, every other linear kept. The policy is
    /// the header's `policy` when that is a scalar (an export writes one), else `imported` and the file's schema; the seed
    /// is the header's `seed`, else 0. The kept header text travels with the recipe as its `source_header`.
    pub fn to_recipe(&self, model_type: &str, units: Option<&UnitList>) -> Result<Recipe, String> {
        let mut choices: BTreeMap<String, Choice> = self.tensors.iter().map(|(k, b)| (k.clone(), Choice::Bits(*b))).collect();
        if let Some(u) = units {
            for l in u.linears() {
                choices.entry(l.key.clone()).or_insert(Choice::Keep);
            }
        }
        let schema = self.header.get("schema").cloned().unwrap_or_else(|| "unnamed".into());
        let policy = self.header.get("policy").cloned().unwrap_or_else(|| format!("imported {schema}"));
        let seed = match self.header.get("seed") {
            Some(s) => s.parse::<u64>().map_err(|_| format!("header `seed: {s}` is not an unsigned integer"))?,
            None => 0,
        };
        Ok(Recipe { model_type: model_type.into(), policy, seed, choices, source_header: self.header_text.clone() })
    }

    /// The mean width of the listed linears, weighted by their parameters (the units give the shapes).
    pub fn mean_bits(&self, units: &UnitList) -> Option<f64> {
        let shape: BTreeMap<&str, u64> = units.linears().map(|l| (l.key.as_str(), l.params())).collect();
        let (mut b, mut p) = (0f64, 0f64);
        for (k, w) in &self.tensors {
            let n = *shape.get(k.as_str())? as f64;
            b += n * w;
            p += n;
        }
        Some(b / p)
    }
}

/// A recipe in the layout: the header kept from its source (if any), then the identity lines this module writes (the
/// schema when the kept header has none, the model type, the policy when the kept header has no policy block, the seed,
/// and the recipe's SHA-256), then the quantized linears sorted by key.
pub fn export(r: &Recipe, extra_header: &[(&str, String)]) -> String {
    let kept = &r.source_header;
    let has = |key: &str| {
        kept.lines().any(|l| !l.starts_with([' ', '-', '#']) && l.split_once(':').is_some_and(|(k, _)| k.trim() == key))
    };
    let mut s = String::new();
    s.push_str(kept);
    if !kept.is_empty() && !kept.ends_with('\n') {
        s.push('\n');
    }
    if !has("schema") {
        s.push_str("schema: rexl3.sage.recipe-yaml.v1\n");
    }
    s.push_str(&format!("model_type: {}\n", r.model_type));
    if !has("policy") {
        s.push_str(&format!("policy: '{}'\n", r.policy.replace('\'', "''")));
    }
    s.push_str(&format!("seed: {}\n", r.seed));
    s.push_str(&format!("recipe_sha256: {}\n", r.sha256()));
    for (k, v) in extra_header {
        s.push_str(&format!("{k}: {v}\n"));
    }
    s.push_str("tensors:\n");
    for (k, c) in &r.choices {
        if let Choice::Bits(b) = c {
            if b.fract() == 0.0 {
                s.push_str(&format!("  {k}: {}\n", *b as i64));
            } else {
                s.push_str(&format!("  {k}: {b}\n"));
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::toy_units;

    const FILE: &str = "schema: sage.toy.recipe.v1\nmodel: toy/model\ntarget_bpw: 3.5\npolicy:\n  routed_layer_sets:\n    a:\n    - 1\nhead_bits: 8\ntensors:\n  m.0.gate: 4\n  m.0.up: 4\n  m.0.down: 2.5\n";

    #[test]
    fn a_recipe_file_imports_validates_and_exports_back_with_its_header_and_identity() {
        let s = parse(FILE).unwrap();
        assert_eq!(s.header["schema"], "sage.toy.recipe.v1");
        assert_eq!(s.header["head_bits"], "8");
        assert!(!s.header.contains_key("policy"));
        assert_eq!(s.tensors.len(), 3);
        let units = toy_units();
        let r = s.to_recipe("toy", Some(&units)).unwrap();
        assert_eq!(r.choices["m.1.up"], Choice::Keep);
        assert_eq!(r.choices["m.0.down"], Choice::Bits(2.5));
        let text = export(&r, &[]);
        // the source's header comes back with the recipe: the model, the target, and the policy block
        assert!(
            text.starts_with("schema: sage.toy.recipe.v1\nmodel: toy/model\ntarget_bpw: 3.5\npolicy:\n  routed_layer_sets:\n"),
            "{text}"
        );
        assert!(text.contains(&format!("recipe_sha256: {}\n", r.sha256())));
        let back = parse(&text).unwrap();
        assert_eq!(back.tensors, s.tensors);
        assert_eq!(back.header_text, s.header_text, "the header is kept verbatim");
        let r2 = back.to_recipe("toy", Some(&units)).unwrap();
        assert_eq!(r2.choices, r.choices);
        assert_eq!((r2.policy.as_str(), r2.seed), (r.policy.as_str(), r.seed));
        assert_eq!(r2.sha256(), r.sha256(), "re-importing reproduces the recipe_sha256 the export wrote");
        assert_eq!(export(&r2, &[]), text, "an export of an unchanged import is the same file");
        assert!((s.mean_bits(&units).unwrap() - 3.5).abs() < 1e-12);
    }

    #[test]
    fn an_export_of_an_allocated_recipe_keeps_its_policy_seed_and_identity() {
        let units = toy_units();
        let r = Recipe {
            model_type: "toy".into(),
            policy: "widths expert:4".into(),
            seed: 7,
            choices: units
                .linears()
                .map(|l| (l.key.clone(), if l.role == "head" { Choice::Keep } else { Choice::Bits(4.0) }))
                .collect(),
            source_header: String::new(),
        };
        let text = export(&r, &[]);
        let back = parse(&text).unwrap().to_recipe("toy", Some(&units)).unwrap();
        assert_eq!((back.policy.as_str(), back.seed), ("widths expert:4", 7));
        assert_eq!(back.sha256(), r.sha256());
        assert_eq!(export(&back, &[]), text);
    }

    #[test]
    fn a_header_seed_that_is_not_a_number_is_refused() {
        let s = parse("seed: x\ntensors:\n  a: 4\n").unwrap();
        assert!(s.to_recipe("toy", None).unwrap_err().contains("seed"));
    }

    #[test]
    fn files_that_are_not_recipes_are_refused_by_line() {
        assert!(parse("schema: x\n").unwrap_err().contains("no `tensors:`"));
        assert!(parse("tensors:\n  a: {bits: 4}\n").unwrap_err().contains("line 2"));
        assert!(parse("tensors:\n  a: 4.25\n").unwrap_err().contains("not a width"));
        assert!(parse("tensors:\n  a: 4\n  a: 5\n").unwrap_err().contains("twice"));
    }
}
