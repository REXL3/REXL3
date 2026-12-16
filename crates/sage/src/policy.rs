//! Allocation policies. [`Uniform`] is the plain one and the reference the advanced policies are compared with at
//! equal bytes: one width for every quantized linear, the largest that fits the budget.

use crate::boundary::{AllocationPolicy, CaptureSource, StageError, Target};
use crate::recipe::{Choice, Recipe};
use crate::units::UnitList;
use gb_exl3::Bits;
use std::collections::BTreeSet;

/// One width for every linear that has widths on its role's menu; a linear whose role has none is kept as stored.
pub struct Uniform;

impl AllocationPolicy for Uniform {
    fn name(&self) -> &str {
        "uniform"
    }

    fn allocate(&self, units: &UnitList, _capture: &dyn CaptureSource, target: &Target, seed: u64) -> Result<Recipe, StageError> {
        let caps = target.capabilities;
        let err = |what: &str, reason: String| StageError::new("allocation", what, reason);
        // the widths every quantized role serves
        let mut common: Option<BTreeSet<Bits>> = None;
        let (mut quantized, mut choices) = (0u64, std::collections::BTreeMap::new());
        for l in units.linears() {
            let widths = caps.widths(&l.role).map_err(|e| err(&l.key, e.to_string()))?;
            if widths.is_empty() {
                choices.insert(l.key.clone(), Choice::Keep);
                continue;
            }
            quantized = quantized.saturating_add(l.params());
            let set: BTreeSet<Bits> = widths.into_iter().collect();
            common = Some(match common {
                None => set,
                Some(c) => c.intersection(&set).copied().collect(),
            });
        }
        let common = common.unwrap_or_default();
        // the largest common width whose bytes fit
        let pick = common
            .iter()
            .rev()
            .find(|b| (quantized as u128 * b.twice() as u128).div_ceil(16) <= target.budget_bytes as u128)
            .copied();
        let Some(pick) = pick else {
            if quantized == 0 {
                return Ok(Recipe {
                    model_type: units.model_type.clone(),
                    policy: self.name().into(),
                    seed,
                    choices,
                    source_header: String::new(),
                });
            }
            let need = common.iter().next().map(|b| (quantized as u128 * b.twice() as u128).div_ceil(16));
            return Err(err(
                &units.model_type,
                match need {
                    Some(n) => {
                        format!("the smallest width every role serves needs {n} bytes, the budget is {}", target.budget_bytes)
                    }
                    None => "the quantized roles share no width".into(),
                },
            ));
        };
        for l in units.linears() {
            choices.entry(l.key.clone()).or_insert(Choice::Bits(pick.as_f64()));
        }
        Ok(Recipe {
            model_type: units.model_type.clone(),
            policy: self.name().into(),
            seed,
            choices,
            source_header: String::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{Coverage, InputStatistic};
    use crate::capability::Capabilities;
    use crate::testutil::{toy_units, TOY};
    use crate::units::Unit;

    struct NoCapture;
    impl CaptureSource for NoCapture {
        fn statistic(&self, unit: &Unit, input: &str) -> Result<InputStatistic, StageError> {
            Err(StageError::new("capture", unit.name(), format!("no statistic `{input}`")))
        }
        fn coverage(&self, _unit: &Unit) -> Result<Coverage, StageError> {
            Ok(Coverage::default())
        }
    }

    /// expert widths 2.5, 3, 4 and head widths 6, 8 share none, so make the head keep-only for these tests
    fn caps() -> Capabilities {
        Capabilities::parse(&TOY.replace(r#""widths": [6, 8]"#, r#""widths": []"#)).unwrap()
    }

    #[test]
    fn the_largest_width_that_fits_the_budget_is_chosen() {
        let (units, caps) = (toy_units(), caps());
        let expert_params = 6 * 256 * 256u64;
        for (budget, want) in [
            (expert_params / 2, Some(4.0)),
            (expert_params * 3 / 8, Some(3.0)),
            (expert_params * 5 / 16, Some(2.5)),
            (expert_params * 5 / 16 - 1, None),
        ] {
            let r = Uniform.allocate(&units, &NoCapture, &Target { capabilities: &caps, budget_bytes: budget }, 1);
            match want {
                Some(b) => {
                    let r = r.unwrap();
                    r.validate(&units, &caps).unwrap();
                    assert_eq!(r.choices["m.1.down"], Choice::Bits(b), "budget {budget}");
                    assert_eq!(r.choices["head"], Choice::Keep);
                    assert!(r.footprint(&units).0.div_ceil(8) <= budget);
                }
                None => assert!(r.unwrap_err().reason.contains("the budget is"), "budget {budget}"),
            }
        }
    }

    #[test]
    fn roles_with_no_common_width_are_refused() {
        let (units, caps) = (toy_units(), Capabilities::parse(TOY).unwrap());
        let e = Uniform.allocate(&units, &NoCapture, &Target { capabilities: &caps, budget_bytes: u64::MAX }, 1).unwrap_err();
        assert_eq!(e.reason, "the quantized roles share no width");
    }
}
