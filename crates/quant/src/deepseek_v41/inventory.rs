//! The quantization inventory of a DeepSeek-V4.1 source checkpoint, from its `config.json` and safetensors headers.
//!
//! The generic rules (`crate::inventory`) cannot place this checkpoint: its projections are FP8 and its routed experts
//! FP4, each beside a UE8M0 `.scale`; its head is `head`; and several BF16 matrices the engine binds as BF16 (the NextN
//! routers, the Markov head, the compressor, the indexer keys, the vision tower) would look like linears to them. These
//! rules match every name exhaustively, so a tensor they do not know is `unassigned`, never guessed.
//!
//! A linear is a unit only where the engine's `deepseek_v41` family can bind an EXL3 group in its place:
//!
//! - the routed experts of the 40 trunk layers and of the 3 NextN (DSpark) layers (`ffn.experts.<E>.{w1,w3,w2}`: gate, up,
//!   down), one `routed_mlp` a layer; the engine has no other form for a trunk expert;
//! - `head` (EXL3 is what lets the engine build its GPU drafter);
//! - the trunk's `attn.wq_b`, `attn.wo_b`, shared expert (`ffn.shared_experts`, a `gated_mlp`) and engram `engram.wkv`,
//!   which the engine takes as FP8 or as an EXL3 group.
//!
//! Everything else is stored as it is, with the reason: the FP8 projections the engine reads in place (`attn.wq_a`,
//! `attn.wkv`, `attn.wo_a`, `attn.indexer.wq_b` and every dense projection of a NextN layer), the engram tables (read
//! through an `mmap`), the BF16 compressor, indexer, router, Markov and confidence heads, the F32 mHC coefficients and
//! sinks, the norms, the embedding, and the vision tower with its projector.
//!
//! A block-scaled linear's `.scale` is not listed on its own: it is recorded with its weight in `block_scaled`.

use crate::fp4::{Blocks, Format};
use crate::inventory::{config_count, natural, BlockSource, Inventory, Kept, LinearSpec, Unit, BLOCK, SCHEMA};
use serde_json::Value;
use std::collections::BTreeMap;

/// One tensor of a listing: name, dtype, shape.
pub type Row = (String, String, Vec<usize>);

/// What the rules make of one tensor.
enum Place {
    /// A linear the engine can hold as EXL3: its key, role and the unit it belongs to.
    Linear {
        key: String,
        role: &'static str,
        unit: UnitOf,
    },
    /// The `.scale` of a block-scaled linear (`<key>.scale`).
    Scale {
        key: String,
    },
    Stored {
        role: &'static str,
        reason: &'static str,
    },
    Unassigned(String),
}

enum UnitOf {
    /// A routed expert: the layer prefix (`layers.3.ffn`), the expert, the slot (0 gate, 1 up, 2 down).
    Routed { prefix: String, expert: usize, slot: usize },
    /// A shared expert: the module (`layers.3.ffn.shared_experts`) and the slot.
    Gated { module: String, slot: usize },
    /// A linear group of its own, reading `input`.
    Own { input: String },
}

const FP8_IN_PLACE: &str = "an FP8 projection the engine reads in place (no EXL3 slot): kept as FP8 with its block scales";
const NEXTN_DENSE: &str = "a NextN (DSpark) dense projection: the drafter reads it in place as FP8 with its block scales";

/// The geometry the rules check names against.
struct Geometry {
    layers: usize,
    nextn: usize,
    experts: usize,
    nextn_experts: usize,
}

fn geometry(config: &Value) -> Result<Geometry, String> {
    let need = |keys: &[&str]| {
        config_count(config, keys).map(|n| n as usize).ok_or_else(|| format!("deepseek_v41: config.json has no {}", keys[0]))
    };
    Ok(Geometry {
        layers: need(&["num_hidden_layers"])?,
        nextn: config_count(config, &["num_nextn_predict_layers"]).unwrap_or(0) as usize,
        experts: need(&["n_routed_experts"])?,
        nextn_experts: config_count(config, &["dspark_n_routed_experts"])
            .or_else(|| config_count(config, &["n_routed_experts"]))
            .unwrap_or(0) as usize,
    })
}

/// Where one tensor goes. `trunk` is a `layers.<L>` tensor (else a NextN `mtp.<K>` one), `p` its layer prefix and `rest`
/// the segments after it.
fn place_layer(g: &Geometry, trunk: bool, p: &str, rest: &[&str]) -> Place {
    let st = |role, reason| Place::Stored { role, reason };
    let lin = |key: String, role, unit| Place::Linear { key, role, unit };
    let own = |key: &str| UnitOf::Own { input: format!("{key}:input") };
    let leaf_ws = |l: &str| l == "weight" || l == "scale";
    let mtp = if trunk { "" } else { "mtp" };
    match rest {
        ["attn_norm" | "ffn_norm", "weight"] => st("norm", "a norm"),
        [hc] if hc.starts_with("hc_attn_") || hc.starts_with("hc_ffn_") => {
            st("hc", "an mHC hyper-connection coefficient (F32): kept as stored")
        }
        ["attn", "attn_sink"] => st("attention", "the per-head attention sink logits (F32): kept as stored"),
        ["attn", "q_norm" | "kv_norm", "weight"] => st("norm", "a norm"),
        ["attn", proj @ ("wq_a" | "wq_b" | "wkv" | "wo_a" | "wo_b"), leaf] if leaf_ws(leaf) => {
            let key = format!("{p}.attn.{proj}");
            if !trunk {
                st("mtp", NEXTN_DENSE)
            } else if matches!(*proj, "wq_b" | "wo_b") {
                if *leaf == "scale" {
                    Place::Scale { key }
                } else {
                    let u = own(&key);
                    lin(key, "attention", u)
                }
            } else {
                st("attention", FP8_IN_PLACE)
            }
        }
        ["attn", "compressor", "wkv" | "wgate" | "norm", "weight"] if trunk => {
            st("compressor", "a compressed-KV projection or norm (BF16): the engine binds it as BF16")
        }
        ["attn", "indexer", "wq_b", leaf] if trunk && leaf_ws(leaf) => st("indexer", FP8_IN_PLACE),
        ["attn", "indexer", "weights_proj" | "wk" | "k_norm", "weight"] if trunk => {
            st("indexer", "an indexer projection or norm (BF16): the engine binds it as BF16")
        }
        ["ffn", "gate", "weight" | "bias" | "bias_vl"] => {
            st("router", "a router weight or bias: the engine scores every expert from it as stored")
        }
        ["ffn", "shared_experts", w @ ("w1" | "w2" | "w3"), leaf] if leaf_ws(leaf) => {
            let key = format!("{p}.ffn.shared_experts.{w}");
            if !trunk {
                st("mtp", NEXTN_DENSE)
            } else if *leaf == "scale" {
                Place::Scale { key }
            } else {
                let slot = match *w {
                    "w1" => 0,
                    "w3" => 1,
                    _ => 2,
                };
                lin(key, "shared_expert", UnitOf::Gated { module: format!("{p}.ffn.shared_experts"), slot })
            }
        }
        ["ffn", "experts", e, w @ ("w1" | "w2" | "w3"), leaf] if leaf_ws(leaf) => {
            let Ok(expert) = e.parse::<usize>() else {
                return Place::Unassigned(format!("expert id {e} is not a number"));
            };
            let n = if trunk { g.experts } else { g.nextn_experts };
            if expert >= n {
                return Place::Unassigned(format!("expert {expert} is past the config's {n}"));
            }
            let key = format!("{p}.ffn.experts.{e}.{w}");
            if *leaf == "scale" {
                return Place::Scale { key };
            }
            let slot = match *w {
                "w1" => 0,
                "w3" => 1,
                _ => 2,
            };
            lin(key, if trunk { "expert" } else { "mtp" }, UnitOf::Routed { prefix: format!("{p}.ffn"), expert, slot })
        }
        ["engram", "embed", leaf] if trunk && leaf_ws(leaf) => {
            st("engram_table", "an engram table (FP8, UE8M0 scales a row of 32): the engine maps it from the shard as stored")
        }
        ["engram", "q_weight" | "k_weight"] if trunk => st("engram", "an engram n-gram projection: kept as stored"),
        ["engram", "wkv", leaf] if trunk && leaf_ws(leaf) => {
            let key = format!("{p}.engram.wkv");
            if *leaf == "scale" {
                Place::Scale { key }
            } else {
                let u = own(&key);
                lin(key, "engram", u)
            }
        }
        ["main_proj", leaf] if !trunk && leaf_ws(leaf) => st(mtp, NEXTN_DENSE),
        ["main_norm" | "norm", "weight"] if !trunk => st("norm", "a norm"),
        ["markov_head", "embed" | "head", "weight"] if !trunk => {
            st("mtp", "the DSpark Markov embedding or head (BF16): the drafter reads it as stored")
        }
        ["confidence_head", "proj", "weight"] if !trunk => {
            st("mtp", "the DSpark confidence head (BF16): the drafter reads it as stored")
        }
        _ => Place::Unassigned("no deepseek_v41 rule placed it".into()),
    }
}

fn place(g: &Geometry, name: &str) -> Place {
    let segs: Vec<&str> = name.split('.').collect();
    match segs.as_slice() {
        ["embed", "weight"] => Place::Stored { role: "embed", reason: "the token embedding (BF16): kept as stored" },
        ["head", "weight"] => {
            Place::Linear { key: "head".into(), role: "head", unit: UnitOf::Own { input: "final_hidden".into() } }
        }
        ["norm", "weight"] => Place::Stored { role: "norm", reason: "a norm" },
        ["image_start" | "image_end" | "image_newline"] => {
            Place::Stored { role: "vision", reason: "a learned row spliced around an image's features (BF16)" }
        }
        ["vision", ..] | ["aligner", ..] => Place::Stored {
            role: "vision",
            reason: "the vision tower or its projector (BF16): the engine binds it as BF16, with no EXL3 slot",
        },
        [stack @ ("layers" | "mtp"), l, rest @ ..] if !rest.is_empty() => {
            let trunk = *stack == "layers";
            let Ok(l) = l.parse::<usize>() else {
                return Place::Unassigned(format!("layer {l} is not a number"));
            };
            let n = if trunk { g.layers } else { g.nextn };
            if l >= n {
                return Place::Unassigned(format!("{stack} {l} is past the config's {n}"));
            }
            place_layer(g, trunk, &format!("{stack}.{l}"), rest)
        }
        _ => Place::Unassigned("no deepseek_v41 rule placed it".into()),
    }
}

/// The inventory of a DeepSeek-V4.1 checkpoint whose `config.json` is `config`, listing `rows`.
pub fn inventory(config: &Value, architecture: Option<String>, rows: &[Row], source_bytes: u64) -> Result<Inventory, String> {
    let g = geometry(config)?;
    let mut rows: Vec<&Row> = rows.iter().collect();
    rows.sort_by(|a, b| natural(&a.0, &b.0));
    let by_name: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.0.as_str(), *r)).collect();
    let kept = |r: &Row, role: &str, reason: String| Kept {
        name: r.0.clone(),
        dtype: r.1.clone(),
        shape: r.2.clone(),
        role: role.into(),
        reason,
    };
    let (mut stored, mut unassigned) = (vec![], vec![]);
    let mut block_scaled = BTreeMap::new();
    let mut routed: BTreeMap<String, BTreeMap<usize, [Option<LinearSpec>; 3]>> = BTreeMap::new();
    let mut gated: BTreeMap<String, [Option<LinearSpec>; 3]> = BTreeMap::new();
    let mut groups: Vec<(String, String, LinearSpec)> = vec![];
    let mut scales = vec![];
    let mut quantized_params = 0u64;
    for r in &rows {
        let (name, dtype, shape) = (&r.0, r.1.as_str(), &r.2);
        let (key, role, unit) = match place(&g, name) {
            Place::Stored { role, reason } => {
                stored.push(kept(r, role, reason.into()));
                continue;
            }
            Place::Unassigned(why) => {
                unassigned.push(kept(r, "", why));
                continue;
            }
            Place::Scale { key } => {
                scales.push((key, *r));
                continue;
            }
            Place::Linear { key, role, unit } => (key, role, unit),
        };
        // the logical [outputs, inputs]: a block-scaled weight from its scale, a BF16 head as stored
        let dims = if dtype == "BF16" && shape.len() == 2 {
            Ok((shape[0], shape[1]))
        } else {
            let scale = by_name.get(format!("{key}.scale").as_str());
            match (scale, Format::of(dtype, scale.map(|s| s.1.as_str()).unwrap_or(""))) {
                (Some(s), Some(f)) => match Blocks::from_shapes(f, shape, &s.2) {
                    Ok(b) => {
                        block_scaled.insert(
                            key.clone(),
                            BlockSource {
                                weight: name.clone(),
                                scale: s.0.clone(),
                                format: f.name().into(),
                                rows: b.rows,
                                cols: b.cols,
                                block: (b.block_rows, b.block_cols),
                            },
                        );
                        Ok((b.rows, b.cols))
                    }
                    Err(e) => Err(format!("{key}: {e}")),
                },
                _ => Err(format!("source dtype {dtype} without a UE8M0 `{key}.scale`: no reader for this form")),
            }
        };
        let (n, k) = match dims {
            Ok(d) => d,
            Err(why) => {
                unassigned.push(kept(r, role, why));
                continue;
            }
        };
        if n % BLOCK != 0 || k % BLOCK != 0 {
            block_scaled.remove(&key);
            stored.push(kept(r, role, format!("dimensions {n} x {k} are not multiples of {BLOCK}: stored as is")));
            continue;
        }
        let spec = LinearSpec { key: key.clone(), inputs: k, outputs: n, role: role.into() };
        quantized_params += (n * k) as u64;
        match unit {
            UnitOf::Routed { prefix, expert, slot } => {
                routed.entry(prefix).or_default().entry(expert).or_default()[slot] = Some(spec)
            }
            UnitOf::Gated { module, slot } => gated.entry(module).or_default()[slot] = Some(spec),
            UnitOf::Own { input } => groups.push((key, input, spec)),
        }
    }
    // a scale whose weight did not become a block-scaled linear is not silently dropped
    for (key, r) in scales {
        if !block_scaled.contains_key(&key) {
            unassigned.push(kept(r, "", format!("the scale of `{key}`, which is not a block-scaled linear")));
        }
    }
    let mut units: Vec<(String, Unit)> = vec![];
    for (name, input, spec) in groups {
        units.push((name.clone(), Unit::LinearGroup { name, input, linears: vec![spec] }));
    }
    for (module, [gate, up, down]) in gated {
        let (Some(gate), Some(up), Some(down)) = (gate, up, down) else {
            return Err(format!("{module}: a shared expert without all of its w1, w3 and w2"));
        };
        units.push((module.clone(), Unit::Gated { name: module.clone(), input: format!("{module}:input"), gate, up, down }));
    }
    for (prefix, by_id) in routed {
        let n = if prefix.starts_with("layers.") { g.experts } else { g.nextn_experts };
        if by_id.len() != n || by_id.keys().next_back() != Some(&(n - 1)) {
            return Err(format!("{prefix}.experts: {} of the config's {n} experts are in the checkpoint", by_id.len()));
        }
        let mut experts = Vec::with_capacity(n);
        for (e, [gate, up, down]) in by_id {
            let (Some(gate), Some(up), Some(down)) = (gate, up, down) else {
                return Err(format!("{prefix}.experts.{e}: lacks a w1, w3 or w2"));
            };
            experts.push([gate, up, down]);
        }
        units.push((
            prefix.clone(),
            Unit::Routed { name: format!("{prefix}.experts"), input: format!("{prefix}:input"), experts },
        ));
    }
    units.sort_by(|x, y| natural(&x.0, &y.0));
    Ok(Inventory {
        schema: SCHEMA.into(),
        model_type: super::MODEL_TYPE.into(),
        architecture,
        units: units.into_iter().map(|(_, u)| u).collect(),
        sources: BTreeMap::new(),
        padded: BTreeMap::new(),
        block_scaled,
        stored,
        unassigned,
        tensors: rows.len(),
        source_bytes,
        quantized_params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn expand(r: &str) -> Vec<usize> {
        r.split(',')
            .flat_map(|p| {
                let (a, b) = p.split_once('-').unwrap_or((p, p));
                a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap()
            })
            .collect()
    }

    /// The source checkpoint's real tensor list (`testdata/deepseek_v41/source_tensors.tsv`, from its safetensors headers).
    fn real_rows() -> Vec<Row> {
        let tsv = include_str!("../../../../testdata/deepseek_v41/source_tensors.tsv");
        let mut rows = vec![];
        for line in tsv.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let c: Vec<&str> = line.split('\t').collect();
            let shape: Vec<usize> = c[2].split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
            let layers = if c[3] == "-" { vec![usize::MAX] } else { expand(c[3]) };
            let experts = if c[4] == "-" { vec![usize::MAX] } else { expand(c[4]) };
            for &l in &layers {
                for &e in &experts {
                    rows.push((
                        c[0].replace("{L}", &l.to_string()).replace("{E}", &e.to_string()),
                        c[1].to_string(),
                        shape.clone(),
                    ));
                }
            }
        }
        rows
    }

    fn config() -> Value {
        let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/deepseek_v41/config.json"))
            .unwrap();
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn the_real_checkpoint_places_every_tensor() {
        let rows = real_rows();
        assert_eq!(rows.len(), 96_085);
        let inv = inventory(&config(), Some("DeepseekV41ForCausalLM".into()), &rows, 0).unwrap();
        assert!(inv.unassigned.is_empty(), "{:?}", &inv.unassigned[..inv.unassigned.len().min(4)]);
        // every tensor is in exactly one place: a stored tensor, a linear's weight or a block-scaled linear's scale
        let linears: Vec<&LinearSpec> = inv.units.iter().flat_map(|u| u.linears()).collect();
        assert_eq!(inv.stored.len() + linears.len() + inv.block_scaled.len(), inv.tensors);
        // 43 routed units (40 trunk layers of 384 experts, 3 NextN layers of 128), 40 shared experts, 40 wq_b, 40 wo_b,
        // 2 engram wkv and the head
        let routed: Vec<usize> = inv
            .units
            .iter()
            .filter_map(|u| match u {
                Unit::Routed { experts, .. } => Some(experts.len()),
                _ => None,
            })
            .collect();
        assert_eq!(routed.len(), 43);
        assert_eq!(routed.iter().filter(|n| **n == 384).count(), 40);
        assert_eq!(routed.iter().filter(|n| **n == 128).count(), 3);
        assert_eq!(inv.units.iter().filter(|u| matches!(u, Unit::Gated { .. })).count(), 40);
        let count = |role: &str| linears.iter().filter(|l| l.role == role).count();
        assert_eq!(
            (count("expert"), count("mtp"), count("shared_expert"), count("attention"), count("engram"), count("head")),
            (46_080, 1_152, 120, 80, 2, 1)
        );
        assert_eq!(linears.len(), 47_435);
        assert_eq!(inv.block_scaled.len(), linears.len() - 1, "every linear but the BF16 head is block-scaled");
        // the expert geometry and its FP4 form: gate [2304, 5120] in 1 x 32 blocks; down [5120, 2304]
        let Unit::Routed { experts, .. } = inv.units.iter().find(|u| matches!(u, Unit::Routed { .. })).unwrap() else {
            unreachable!()
        };
        assert_eq!(experts[7][0].key, "layers.0.ffn.experts.7.w1");
        assert_eq!(experts[7][1].key, "layers.0.ffn.experts.7.w3");
        assert_eq!((experts[7][2].inputs, experts[7][2].outputs), (2304, 5120));
        let b = &inv.block_scaled["layers.0.ffn.experts.7.w1"];
        assert_eq!((b.format.as_str(), b.rows, b.cols, b.block), ("fp4_e2m1_ue8m0", 2304, 5120, (1, 32)));
        let b = &inv.block_scaled["layers.5.attn.wq_b"];
        assert_eq!((b.format.as_str(), b.rows, b.cols, b.block), ("fp8_e4m3_ue8m0", 32768, 1280, (32, 32)));
        let head = linears.iter().find(|l| l.role == "head").unwrap();
        assert_eq!((head.key.as_str(), head.inputs, head.outputs), ("head", 5120, 129_280));
        // the parameter count is the linears' logical sizes
        let params: u64 = linears.iter().map(|l| (l.inputs * l.outputs) as u64).sum();
        assert_eq!(inv.quantized_params, params);
    }

    #[test]
    fn what_the_engine_reads_as_stored_is_never_a_unit() {
        let inv = inventory(&config(), None, &real_rows(), 0).unwrap();
        let keys: std::collections::BTreeSet<&str> = inv.units.iter().flat_map(|u| u.linears()).map(|l| l.key.as_str()).collect();
        for key in [
            "layers.0.attn.wq_a",
            "layers.0.attn.wkv",
            "layers.0.attn.wo_a",
            "layers.2.attn.indexer.wq_b",
            "layers.2.attn.indexer.wk",
            "layers.2.attn.compressor.wkv",
            "layers.2.attn.compressor.wgate",
            "layers.0.ffn.gate",
            "mtp.0.ffn.gate",
            "mtp.0.attn.wq_b",
            "mtp.0.attn.wo_b",
            "mtp.0.ffn.shared_experts.w1",
            "mtp.0.main_proj",
            "mtp.2.markov_head.head",
            "layers.1.engram.embed",
            "vision.blocks.0.attn.wqkv",
            "vision.blocks.0.mlp.w1",
            "aligner.w1",
            "embed",
        ] {
            assert!(!keys.contains(key), "{key} is a unit");
            let stored = inv.stored.iter().find(|k| k.name == format!("{key}.weight")).unwrap_or_else(|| panic!("{key}"));
            assert!(!stored.reason.is_empty() && !stored.role.is_empty(), "{key}: {stored:?}");
        }
        let role = |name: &str| inv.stored.iter().find(|k| k.name == name).map(|k| k.role.as_str());
        assert_eq!(role("layers.1.engram.embed.scale"), Some("engram_table"));
        assert_eq!(role("mtp.0.attn.wq_b.scale"), Some("mtp"));
        assert_eq!(role("layers.0.hc_attn_fn"), Some("hc"));
        assert_eq!(role("layers.0.ffn.gate.bias_vl"), Some("router"));
        // the scale of a unit is recorded with it, not stored
        assert_eq!(role("layers.0.attn.wq_b.scale"), None);
        assert_eq!(inv.block_scaled["layers.0.attn.wq_b"].scale, "layers.0.attn.wq_b.scale");
    }

    #[test]
    fn unknown_names_and_broken_companions_are_unassigned_by_name() {
        let t = |n: &str, d: &str, s: &[usize]| (n.to_string(), d.to_string(), s.to_vec());
        let rows = vec![
            t("layers.0.attn.wq_b.weight", "F8_E4M3", &[32768, 1280]),
            t("layers.0.attn.wq_b.scale", "F8_E8M0", &[1024, 40]),
            // a weight with no scale, a scale with no weight, an unknown tensor, a layer past the config's
            t("layers.0.attn.wo_b.weight", "F8_E4M3", &[5120, 8192]),
            t("layers.0.engram.wkv.scale", "F8_E8M0", &[800, 192]),
            t("layers.0.attn.new_proj.weight", "BF16", &[512, 5120]),
            t("layers.40.attn_norm.weight", "BF16", &[5120]),
            t("mtp.3.norm.weight", "BF16", &[5120]),
            t("layers.0.ffn.experts.384.w1.weight", "I8", &[2304, 2560]),
        ];
        let inv = inventory(&config(), None, &rows, 0).unwrap();
        let why = |n: &str| inv.unassigned.iter().find(|k| k.name == n).map(|k| k.reason.clone()).unwrap_or_default();
        assert!(why("layers.0.attn.wo_b.weight").contains("without a UE8M0"));
        assert!(why("layers.0.engram.wkv.scale").contains("not a block-scaled linear"));
        assert!(why("layers.0.attn.new_proj.weight").contains("no deepseek_v41 rule"));
        assert!(why("layers.40.attn_norm.weight").contains("past the config's 40"));
        assert!(why("mtp.3.norm.weight").contains("past the config's 3"));
        assert!(why("layers.0.ffn.experts.384.w1.weight").contains("past the config's 384"));
        assert_eq!(inv.unassigned.len(), 6);
        assert_eq!(inv.units.len(), 1);
    }

    #[test]
    fn an_incomplete_expert_set_is_refused() {
        let t = |n: String, d: &str, s: &[usize]| (n, d.to_string(), s.to_vec());
        let mut rows = vec![];
        for e in 0..383 {
            for (w, s) in [("w1", [2304, 2560]), ("w3", [2304, 2560]), ("w2", [5120, 1152])] {
                rows.push(t(format!("layers.0.ffn.experts.{e}.{w}.weight"), "I8", &s));
                rows.push(t(format!("layers.0.ffn.experts.{e}.{w}.scale"), "F8_E8M0", &[s[0], s[1] * 2 / 32]));
            }
        }
        let err = inventory(&config(), None, &rows, 0).unwrap_err();
        assert!(err.contains("383 of the config's 384"), "{err}");
    }
}
