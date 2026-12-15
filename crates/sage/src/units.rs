//! What a model is made of, as the quantizer sees it: three kinds of unit. A model adapter lists a model's units and
//! supplies their inputs; it holds no quantization code.

use serde::{Deserialize, Serialize};

/// One linear map of a unit: its pack name and shape.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LinearSpec {
    /// the pack prefix of the linear (no `.weight`)
    pub key: String,
    pub inputs: usize,
    pub outputs: usize,
    /// the role the engine's capability description names (for example `expert`, `attention`, `head`)
    pub role: String,
}

impl LinearSpec {
    pub fn params(&self) -> u64 {
        self.inputs as u64 * self.outputs as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Unit {
    /// one or more linear maps that read the same input
    LinearGroup { name: String, input: String, linears: Vec<LinearSpec> },
    /// a gate, an up and a down projection around an activation
    #[serde(rename = "gated_mlp")]
    GatedFfn { name: String, input: String, gate: LinearSpec, up: LinearSpec, down: LinearSpec },
    /// a gated MLP per expert, each fed the tokens routed to it
    #[serde(rename = "routed_mlp")]
    RoutedExperts { name: String, input: String, experts: Vec<[LinearSpec; 3]> },
}

impl Unit {
    pub fn name(&self) -> &str {
        match self {
            Unit::LinearGroup { name, .. } | Unit::GatedFfn { name, .. } | Unit::RoutedExperts { name, .. } => name,
        }
    }

    /// Every linear of the unit, in a fixed order: as listed, and gate, up, down within an MLP.
    pub fn linears(&self) -> Vec<&LinearSpec> {
        match self {
            Unit::LinearGroup { linears, .. } => linears.iter().collect(),
            Unit::GatedFfn { gate, up, down, .. } => vec![gate, up, down],
            Unit::RoutedExperts { experts, .. } => experts.iter().flatten().collect(),
        }
    }
}

/// The units of a model in conversion order, checked: unit names and linear keys are unique.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitList {
    pub model_type: String,
    pub units: Vec<Unit>,
}

impl UnitList {
    /// Every difficulty with the list, not the first.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let (mut names, mut keys) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for u in &self.units {
            if !names.insert(u.name()) {
                out.push(format!("unit `{}` is listed twice", u.name()));
            }
            for l in u.linears() {
                if !keys.insert(l.key.as_str()) {
                    out.push(format!("linear `{}` is listed twice", l.key));
                }
                if l.inputs == 0 || l.outputs == 0 {
                    out.push(format!("linear `{}` has an empty dimension", l.key));
                }
            }
        }
        out
    }

    pub fn linears(&self) -> impl Iterator<Item = &LinearSpec> {
        self.units.iter().flat_map(|u| u.linears())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::lin;

    #[test]
    fn a_unit_lists_its_linears_in_a_fixed_order() {
        let e = |n: usize| {
            [
                lin(&format!("x.{n}.gate"), 256, 256, "expert"),
                lin(&format!("x.{n}.up"), 256, 256, "expert"),
                lin(&format!("x.{n}.down"), 256, 256, "expert"),
            ]
        };
        let u = Unit::RoutedExperts { name: "x".into(), input: "latent".into(), experts: vec![e(0), e(1)] };
        let keys: Vec<&str> = u.linears().iter().map(|l| l.key.as_str()).collect();
        assert_eq!(keys, ["x.0.gate", "x.0.up", "x.0.down", "x.1.gate", "x.1.up", "x.1.down"]);
    }

    #[test]
    fn duplicate_names_and_empty_shapes_are_all_reported() {
        let l = UnitList {
            model_type: "toy".into(),
            units: vec![
                Unit::LinearGroup {
                    name: "a".into(),
                    input: "h".into(),
                    linears: vec![lin("k", 128, 128, "attention"), lin("k", 128, 0, "attention")],
                },
                Unit::LinearGroup { name: "a".into(), input: "h".into(), linears: vec![] },
            ],
        };
        let p = l.problems();
        assert_eq!(p.len(), 3, "{p:?}");
        assert!(
            p.iter().any(|m| m.contains("unit `a`"))
                && p.iter().any(|m| m.contains("linear `k` is listed twice"))
                && p.iter().any(|m| m.contains("empty dimension"))
        );
    }

    #[test]
    fn a_unit_list_round_trips_through_json() {
        let l = UnitList {
            model_type: "toy".into(),
            units: vec![Unit::GatedFfn {
                name: "m".into(),
                input: "h".into(),
                gate: lin("m.g", 128, 256, "mlp"),
                up: lin("m.u", 128, 256, "mlp"),
                down: lin("m.d", 256, 128, "mlp"),
            }],
        };
        let text = serde_json::to_string(&l).unwrap();
        assert_eq!(serde_json::from_str::<UnitList>(&text).unwrap(), l);
        assert!(text.contains(r#""kind":"gated_mlp""#));
    }
}
