//! The Hy4 flash model adapter (step 2 of the module's order of work): the unit list generated from the model's config
//! through `gb-quant`'s tensor inventory, and the capability description kept beside it until the engine prints one.
//!
//! Units: per MoE layer the routed experts (one gated MLP per expert, `model.layers.L.mlp.experts.E.{gate,up,down}_proj`),
//! the shared expert, the latent projections; per layer the attention linears; layer 0's dense MLP; the head; the built-in
//! drafter's linears (`model.dfly_layers.*`, role `mtp`). Only linears the format can hold are units; every other tensor
//! is stored as the checkpoint has it and is outside a recipe.

use crate::units::{LinearSpec, Unit, UnitList};
use gb_quant::hy_v4_flash::roles::{source_inventory, Geometry, Role};
use serde_json::Value;
use std::collections::BTreeMap;

/// The capability role of a linear key.
pub fn role_of(key: &str) -> &'static str {
    if key == "lm_head" {
        "head"
    } else if key.starts_with("model.dfly_layers.") {
        "mtp"
    } else if key.contains(".mlp.experts.") {
        "expert"
    } else if key.contains(".shared_experts.") {
        "shared_expert"
    } else if key.contains(".self_attn.") {
        "attention"
    } else if key.starts_with("vit.") || key.contains("vision") {
        "vision"
    } else {
        "mlp"
    }
}

/// The unit list of a Hy4 flash checkpoint from its `config.json`.
pub fn units(config: &Value) -> Result<UnitList, String> {
    let g = Geometry::from_config(config)?;
    let inv = source_inventory(&g);
    let mut groups: BTreeMap<String, Vec<LinearSpec>> = BTreeMap::new();
    let mut experts: BTreeMap<usize, Vec<[LinearSpec; 3]>> = BTreeMap::new();
    for t in &inv {
        let key = t.name.strip_suffix(".weight").unwrap_or(&t.name).to_string();
        match t.role {
            Role::ExpertStack if t.name.ends_with("mlp.experts.gate_up_proj") => {
                let l = gb_quant::hy_v4_flash::roles::layer_of(&t.name).ok_or_else(|| format!("{}: no layer", t.name))?;
                let p = format!("model.layers.{l}.mlp.experts");
                let v = (0..g.experts)
                    .map(|e| {
                        let lin = |n: &str, i: usize, o: usize| LinearSpec {
                            key: format!("{p}.{e}.{n}"),
                            inputs: i,
                            outputs: o,
                            role: "expert".into(),
                        };
                        [
                            lin("gate_proj", g.latent, g.expert_inter),
                            lin("up_proj", g.latent, g.expert_inter),
                            lin("down_proj", g.expert_inter, g.latent),
                        ]
                    })
                    .collect();
                experts.insert(l, v);
            }
            Role::Linear | Role::Drafter | Role::Vocab
                if t.shape.len() == 2 && t.shape[0] % 128 == 0 && t.shape[1] % 128 == 0 =>
            {
                if t.role == Role::Vocab && key != "lm_head" {
                    continue; // the embedding is a table, not a linear
                }
                if t.role == Role::Drafter && !key.starts_with("model.dfly_layers.") {
                    continue;
                }
                let unit = match key.rsplit_once('.') {
                    Some((head, _)) => head.to_string(),
                    None => key.clone(),
                };
                groups.entry(unit).or_default().push(LinearSpec {
                    key: key.clone(),
                    inputs: t.shape[1],
                    outputs: t.shape[0],
                    role: role_of(&key).into(),
                });
            }
            _ => {}
        }
    }
    let mut units: Vec<Unit> = experts
        .into_iter()
        .map(|(l, e)| Unit::RoutedExperts {
            name: format!("model.layers.{l}.mlp.experts"),
            input: "latent_in".into(),
            experts: e,
        })
        .collect();
    for (name, mut linears) in groups {
        linears.sort();
        units.push(Unit::LinearGroup { name, input: "input".into(), linears });
    }
    let list = UnitList { model_type: "hy_v4_flash".into(), units };
    if let Some(p) = list.problems().first() {
        return Err(p.clone());
    }
    Ok(list)
}

/// The tensors a pack stores as the checkpoint has them (everything that is not a linear of the unit list), with what a
/// decoded token reads of them: the routers, norms, mixers and the indexer every token; the embedding, the n-gram
/// tables and the vision tower a row (or nothing) a token. The n-gram tables are priced as the pack stores them (fp8
/// codes and an fp32 scale a row) and counted resident, split across ranks by head, only with `ngram_resident`
/// (otherwise they are a memory-mapped sidecar read from disk).
pub fn stored(
    config: &Value,
    units: &UnitList,
    ngram_resident: bool,
    vision: bool,
) -> Result<Vec<crate::pricing::Stored>, String> {
    let g = Geometry::from_config(config)?;
    let keys: std::collections::BTreeSet<String> = units.linears().map(|l| format!("{}.weight", l.key)).collect();
    let mut out = Vec::new();
    for t in source_inventory(&g) {
        if t.role == Role::ExpertStack || keys.contains(&t.name) {
            continue;
        }
        let per = match t.dtype {
            "F32" => 4,
            "F8_E4M3" | "U8" | "I8" => 1,
            _ => 2,
        };
        let mut bytes = t.shape.iter().product::<usize>() as u64 * per;
        if t.role == Role::NgramTable {
            // stored as the pack's row table: fp8 codes with an fp32 scale a row (the checkpoint's own fp8 reading)
            bytes = t.shape.iter().product::<usize>() as u64 + 4 * t.shape.first().copied().unwrap_or(0) as u64;
        }
        let (per_token, resident) = match t.role {
            Role::NgramTable => (false, ngram_resident),
            Role::Vision => (false, vision),
            Role::Vocab => (false, true),
            Role::Drafter => (false, true),
            _ => (true, true),
        };
        let split = t.role == Role::NgramTable;
        out.push(crate::pricing::Stored { name: t.name.clone(), bytes, per_token, resident, split });
    }
    Ok(out)
}

/// The family's capability description: every whole width 1 to 8 for every quantized role, each role but the routed
/// experts may stay as stored. The engine does not serve this family from main yet, so this file stands in for its export.
pub const CAPABILITIES: &str = include_str!("../families/hy_v4_flash.capabilities.json");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capability::Capabilities;

    pub(crate) fn config() -> Value {
        let mut c: Value = serde_json::from_str(include_str!("../../quant/testdata/hy_v4_flash/config_excerpt.json")).unwrap();
        c["text_config"]["num_experts_per_tok"] = 16.into();
        c
    }

    #[test]
    fn the_unit_list_names_every_quantizable_linear() {
        let u = units(&config()).unwrap();
        let lin: Vec<&LinearSpec> = u.linears().collect();
        let count = |r: &str| lin.iter().filter(|l| l.role == r).count();
        assert_eq!(count("expert"), 41 * 512 * 3);
        assert_eq!(count("head"), 1);
        assert!(count("mtp") > 0 && count("attention") > 0 && count("shared_expert") == 41 * 3);
        assert!(lin
            .iter()
            .any(|l| l.key == "model.layers.10.mlp.experts.194.down_proj" && l.inputs == 1536 && l.outputs == 1536));
        assert!(lin.iter().any(|l| l.key == "model.dfly_layers.0.mlp.down_proj"));
        Capabilities::parse(CAPABILITIES).unwrap();
    }
}
