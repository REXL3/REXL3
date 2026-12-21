//! Bit allocation: per-tensor widths under a byte budget, with per-family runtime constraints.
//!
//! What the encode stage reads is an **allocation**: how each linear of the inventory is stored, a width the format stores or
//! `keep` (the source precision), by linear key. The file is the recipe format the allocation stage writes
//! (`rexl3-sage allocate`, `recipes/<row>.json`): `model_type`, `policy`, `seed` and `choices` (`{key: {"bits": B} | "keep"}`), in
//! a canonical text whose SHA-256 identifies it. [`Allocation::uniform`] makes one from an inventory and a width per role
//! (`rexl3-quant allocation`), so the encode stage does not wait for a measured allocation.

use crate::inventory::Inventory;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// The policy name of an allocation made by [`Allocation::uniform`].
pub const POLICY_UNIFORM: &str = "uniform-by-role";

/// How one linear is stored.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Choice {
    /// EXL3 at this many bits per weight
    Bits(f64),
    /// as stored in the source
    Keep,
}

/// An allocation: every linear's choice, by key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Allocation {
    pub model_type: String,
    pub policy: String,
    pub seed: u64,
    pub choices: BTreeMap<String, Choice>,
    /// stage settings by key; the encode stage applies none, so an allocation that carries any is refused there
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, f64>,
}

impl Allocation {
    /// Parses an allocation; every width must be one the format stores.
    pub fn parse(text: &str) -> Result<Allocation, String> {
        let a: Allocation = serde_json::from_str(text).map_err(|e| format!("allocation: {e}"))?;
        let bad: Vec<String> = a
            .choices
            .iter()
            .filter_map(|(k, c)| match c {
                Choice::Bits(b) if crate::core::bits_of(*b).is_none() => Some(format!("{k}: {b} bits")),
                _ => None,
            })
            .collect();
        if !bad.is_empty() {
            return Err(format!(
                "allocation: {} width(s) the format does not store (1-8, 1.5, 2.5, 3.5), first: {}",
                bad.len(),
                bad[0]
            ));
        }
        Ok(a)
    }

    /// The canonical text: sorted keys, one trailing newline.
    pub fn to_text(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).expect("an allocation serializes");
        s.push('\n');
        s
    }

    pub fn sha256(&self) -> String {
        format!("sha256:{:x}", Sha256::digest(self.to_text().as_bytes()))
    }

    /// Every linear of the inventory at the width its role is given, the others kept. A role given a width that no linear has
    /// is refused (a misspelt role would otherwise keep every linear it meant).
    pub fn uniform(inv: &Inventory, widths: &BTreeMap<String, f64>) -> Result<Allocation, String> {
        for (role, b) in widths {
            if crate::core::bits_of(*b).is_none() {
                return Err(format!("{role}={b}: not a width the format stores (1-8, 1.5, 2.5, 3.5)"));
            }
        }
        let mut choices = BTreeMap::new();
        let mut used = std::collections::BTreeSet::new();
        for u in &inv.units {
            for l in u.linears() {
                let c = match widths.get(&l.role) {
                    Some(b) => {
                        used.insert(l.role.clone());
                        Choice::Bits(*b)
                    }
                    None => Choice::Keep,
                };
                choices.insert(l.key.clone(), c);
            }
        }
        let unused: Vec<&String> = widths.keys().filter(|r| !used.contains(*r)).collect();
        if !unused.is_empty() {
            let mut roles: Vec<&str> = inv.units.iter().flat_map(|u| u.linears()).map(|l| l.role.as_str()).collect();
            roles.sort();
            roles.dedup();
            return Err(format!("no linear of this model has role {unused:?} (its roles: {})", roles.join(", ")));
        }
        Ok(Allocation {
            model_type: inv.model_type.clone(),
            policy: POLICY_UNIFORM.into(),
            seed: 0,
            choices,
            settings: BTreeMap::new(),
        })
    }

    /// Where the allocation and the inventory disagree: a linear without a choice, or a choice for no linear. Empty when they agree.
    pub fn coverage(&self, inv: &Inventory) -> Vec<String> {
        let keys: std::collections::BTreeSet<&str> = inv.units.iter().flat_map(|u| u.linears()).map(|l| l.key.as_str()).collect();
        let mut out: Vec<String> = keys
            .iter()
            .filter(|k| !self.choices.contains_key(**k))
            .map(|k| format!("{k}: no choice in the allocation"))
            .collect();
        out.extend(
            self.choices
                .keys()
                .filter(|k| !keys.contains(k.as_str()))
                .map(|k| format!("{k}: in the allocation, not a linear of the inventory")),
        );
        out
    }
}

/// `ROLE=BITS,...` (e.g. `expert=6,attention=8,shared_expert=8,head=6`).
pub fn parse_widths(spec: &str) -> Result<BTreeMap<String, f64>, String> {
    let mut out = BTreeMap::new();
    for part in spec.split(',').filter(|p| !p.is_empty()) {
        let (role, bits) = part.split_once('=').ok_or_else(|| format!("{part}: expected ROLE=BITS"))?;
        let b: f64 = bits.parse().map_err(|_| format!("{part}: {bits} is not a number"))?;
        if out.insert(role.to_string(), b).is_some() {
            return Err(format!("{role}: given twice"));
        }
    }
    if out.is_empty() {
        return Err("no ROLE=BITS given".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::{LinearSpec, Unit};

    fn inv() -> Inventory {
        let l = |key: &str, role: &str| LinearSpec { key: key.into(), inputs: 128, outputs: 128, role: role.into() };
        Inventory {
            schema: crate::inventory::SCHEMA.into(),
            model_type: "toy".into(),
            architecture: None,
            units: vec![
                Unit::LinearGroup {
                    name: "a".into(),
                    input: "a.in".into(),
                    linears: vec![l("a.q", "attention"), l("a.k", "attention")],
                },
                Unit::Routed {
                    name: "e".into(),
                    input: "e.in".into(),
                    experts: vec![[l("e.0.gate_proj", "expert"), l("e.0.up_proj", "expert"), l("e.0.down_proj", "expert")]],
                },
                Unit::LinearGroup { name: "v".into(), input: "v.in".into(), linears: vec![l("visual.fc", "vision")] },
            ],
            sources: Default::default(),
            padded: Default::default(),
            block_scaled: Default::default(),
            stored: vec![],
            unassigned: vec![],
            tensors: 6,
            source_bytes: 0,
            quantized_params: 0,
        }
    }

    #[test]
    fn a_uniform_allocation_gives_each_role_its_width_and_keeps_the_rest() {
        let a = Allocation::uniform(&inv(), &parse_widths("attention=8,expert=6").unwrap()).unwrap();
        assert_eq!(a.choices["a.q"], Choice::Bits(8.0));
        assert_eq!(a.choices["e.0.down_proj"], Choice::Bits(6.0));
        assert_eq!(a.choices["visual.fc"], Choice::Keep);
        assert!(a.coverage(&inv()).is_empty());
        // the text form round-trips and names the recipe format's members
        let text = a.to_text();
        assert!(text.contains("\"bits\": 8.0") && text.contains("\"keep\""), "{text}");
        assert_eq!(Allocation::parse(&text).unwrap(), a);
        assert_eq!(a.sha256(), Allocation::parse(&text).unwrap().sha256());
    }

    #[test]
    fn bad_widths_roles_and_coverage_are_refused_by_name() {
        assert!(Allocation::uniform(&inv(), &parse_widths("atention=8").unwrap()).unwrap_err().contains("atention"));
        assert!(Allocation::uniform(&inv(), &parse_widths("expert=4.5").unwrap()).unwrap_err().contains("4.5"));
        assert!(parse_widths("expert=6,expert=4").unwrap_err().contains("twice"));
        assert!(parse_widths("expert").is_err() && parse_widths("").is_err());
        let mut a = Allocation::uniform(&inv(), &parse_widths("expert=6").unwrap()).unwrap();
        a.choices.remove("a.k");
        a.choices.insert("ghost".into(), Choice::Keep);
        assert_eq!(
            a.coverage(&inv()),
            ["a.k: no choice in the allocation", "ghost: in the allocation, not a linear of the inventory"]
        );
        let text = a.to_text().replace("6.0", "9.0");
        assert!(Allocation::parse(&text).unwrap_err().contains("9 bits"));
    }
}
