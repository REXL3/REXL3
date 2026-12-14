//! A recipe: what each linear of a model is stored as. An allocation policy produces one; the encode stage follows
//! it; the audit checks the finished pack against it. A recipe is plain data with a stable text form, so the same
//! inputs give the same file and its SHA-256 identifies it.

use crate::capability::{width, Capabilities};
use crate::units::UnitList;
use gb_exl3::Bits;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// How one linear is stored.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Choice {
    /// EXL3 at this many bits per weight
    Bits(f64),
    /// as stored in the source
    Keep,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub model_type: String,
    /// the name of the policy that made the recipe, and its seed
    pub policy: String,
    pub seed: u64,
    /// linear key -> choice; a sorted map, so the text form is stable
    pub choices: BTreeMap<String, Choice>,
    /// the header lines of the recipe file this came from (SAGE-EXL3 layout), kept for the export. Metadata: it is not
    /// part of the identity ([`Recipe::sha256`]), and a recipe without one serializes as it always did
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source_header: String,
}

#[derive(Debug, PartialEq, Eq)]
pub enum RecipeError {
    /// the recipe and the model's units do not name the same linears
    Coverage(Vec<String>),
    /// a choice the target family cannot serve
    Unservable(Vec<String>),
}

impl std::fmt::Display for RecipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (what, list) = match self {
            RecipeError::Coverage(l) => ("the recipe does not match the model", l),
            RecipeError::Unservable(l) => ("the target family cannot serve the recipe", l),
        };
        write!(f, "{what}: {} problem(s), first: {}", list.len(), list.first().map(String::as_str).unwrap_or(""))
    }
}

impl std::error::Error for RecipeError {}

impl Recipe {
    /// The recipe's canonical text: sorted keys, one trailing newline.
    pub fn to_text(&self) -> String {
        // every field is plain data, so serialization cannot fail; an empty string would only fail the hash check
        let mut s = serde_json::to_string_pretty(self).unwrap_or_default();
        s.push('\n');
        s
    }

    /// The recipe's identity: its canonical text without the source header. The SHA-256 of this text is `recipe_sha256`.
    pub fn identity_text(&self) -> String {
        let mut bare = self.clone();
        bare.source_header.clear();
        bare.to_text()
    }

    pub fn sha256(&self) -> String {
        Sha256::digest(self.identity_text().as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The stored bits of the quantized linears, and the parameters kept in their source precision.
    pub fn footprint(&self, units: &UnitList) -> (u64, u64) {
        let (mut bits, mut kept) = (0u64, 0u64);
        for l in units.linears() {
            match self.choices.get(&l.key) {
                Some(Choice::Bits(b)) => bits = bits.saturating_add((l.params() as f64 * b).round() as u64),
                Some(Choice::Keep) => kept = kept.saturating_add(l.params()),
                None => {}
            }
        }
        (bits, kept)
    }

    /// Checks the recipe against the model's units and the target family: every linear has exactly one choice, each
    /// choice is on the family's menu for the linear's role, and a quantized linear's dimensions fit the format.
    pub fn validate(&self, units: &UnitList, caps: &Capabilities) -> Result<(), RecipeError> {
        let mut coverage = Vec::new();
        let known: BTreeMap<&str, _> = units.linears().map(|l| (l.key.as_str(), l)).collect();
        coverage.extend(known.keys().filter(|k| !self.choices.contains_key(**k)).map(|k| format!("`{k}`: no choice")));
        coverage.extend(
            self.choices.keys().filter(|k| !known.contains_key(k.as_str())).map(|k| format!("`{k}`: not a linear of the model")),
        );
        if !coverage.is_empty() {
            return Err(RecipeError::Coverage(coverage));
        }
        let mut bad = Vec::new();
        for (key, choice) in &self.choices {
            let l = known[key.as_str()];
            let menu = match caps.menu(&l.role) {
                Ok(menu) => menu,
                Err(e) => {
                    bad.push(format!("`{key}`: {e}"));
                    continue;
                }
            };
            match choice {
                Choice::Keep if !menu.keep_precision => {
                    bad.push(format!("`{key}`: role `{}` cannot stay in its source precision", l.role))
                }
                Choice::Keep => {}
                Choice::Bits(b) => {
                    let on_menu = width(*b).is_some_and(|w: Bits| menu.widths.iter().any(|m| width(*m) == Some(w)));
                    if !on_menu {
                        bad.push(format!("`{key}`: {b} bits is not served for role `{}`", l.role));
                    } else if l.inputs % caps.block != 0 || l.outputs % caps.block != 0 {
                        bad.push(format!("`{key}`: {} x {} is not a multiple of {}", l.inputs, l.outputs, caps.block));
                    }
                }
            }
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(RecipeError::Unservable(bad))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{toy_units, TOY};

    fn recipe(bits: f64) -> Recipe {
        let units = toy_units();
        let choices =
            units.linears().map(|l| (l.key.clone(), if l.role == "head" { Choice::Keep } else { Choice::Bits(bits) })).collect();
        Recipe { model_type: "toy".into(), policy: "test".into(), seed: 7, choices, source_header: String::new() }
    }

    #[test]
    fn a_recipe_on_the_menu_validates_and_reports_its_footprint() {
        let (units, caps) = (toy_units(), Capabilities::parse(TOY).unwrap());
        let r = recipe(2.5);
        r.validate(&units, &caps).unwrap();
        assert_eq!(r.footprint(&units), (6 * 256 * 256 * 5 / 2, 256 * 512));
    }

    #[test]
    fn the_text_form_is_stable_and_identifies_the_recipe() {
        let (a, mut b) = (recipe(3.0), recipe(3.0));
        // the same choices inserted in another order
        let moved = b.choices.remove("m.0.gate").unwrap();
        b.choices.insert("m.0.gate".into(), moved);
        assert_eq!(a.to_text(), b.to_text());
        assert_eq!(a.sha256(), b.sha256());
        assert_ne!(a.sha256(), recipe(4.0).sha256());
        assert_eq!(serde_json::from_str::<Recipe>(&a.to_text()).unwrap(), a);
    }

    #[test]
    fn choices_the_family_cannot_serve_are_all_named() {
        let (units, caps) = (toy_units(), Capabilities::parse(TOY).unwrap());
        // a width off the expert menu
        match recipe(6.0).validate(&units, &caps) {
            Err(RecipeError::Unservable(l)) => assert_eq!(l.len(), 6, "{l:?}"),
            other => panic!("{other:?}"),
        }
        // an expert kept in source precision, which the menu does not allow
        let mut r = recipe(3.0);
        r.choices.insert("m.1.up".into(), Choice::Keep);
        assert!(
            matches!(r.validate(&units, &caps), Err(RecipeError::Unservable(l)) if l == ["`m.1.up`: role `expert` cannot stay in its source precision"])
        );
        // a missing and an unknown linear
        let mut r = recipe(3.0);
        r.choices.remove("head");
        r.choices.insert("ghost".into(), Choice::Keep);
        assert!(matches!(r.validate(&units, &caps), Err(RecipeError::Coverage(l)) if l.len() == 2));
        // a dimension the format cannot hold
        let mut odd = toy_units();
        if let crate::units::Unit::LinearGroup { linears, .. } = &mut odd.units[1] {
            linears[0].outputs = 500;
        }
        let mut r = recipe(3.0);
        r.choices.insert("head".into(), Choice::Bits(6.0));
        assert!(matches!(r.validate(&odd, &caps), Err(RecipeError::Unservable(l)) if l[0].contains("256 x 500")));
    }
}
