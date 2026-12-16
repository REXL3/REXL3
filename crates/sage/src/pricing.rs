//! What a recipe costs at the serving operating point: bytes read per decoded token, the weight-read ceiling, memory per
//! rank, and which companion models still fit beside it on each node.
//!
//! **The operating point** ([`Serving`], a JSON file per family and setup, every input with its label and source):
//! - tensor-parallel ranks and where each role's linears live: split across ranks, replicated on each, or on rank 0;
//! - serial decode: each token reads every dense linear once and, per MoE layer, `experts_per_token` of `experts` routed
//!   experts;
//! - speculative decode: a round reads every dense linear once for `depth + 1` verify rows, the distinct routed experts
//!   those rows choose (`distinct_fraction[rows] x rows x experts_per_token` a layer: measured from routing, never one
//!   row), the drafter's bytes, and yields `1 + accepted_per_round` tokens;
//! - the KV read per step at a stated depth; collectives per step at a stated latency; the memory bandwidth.
//!
//! **Memory per rank:** the rank's linears, the stored tensors (replicated), the KV of the slots at the window, the
//! drafter on rank 0, and the engine's floor. A node's free memory is the node's measured available memory before
//! boot minus that. A companion fits on a node when its measured resident memory at its profile is at most what is free.
//!
//! Every figure is labelled: `estimated` (this arithmetic on the labelled inputs), with the inputs' own labels carried
//! in the method. Nothing here is measured by this module.

use crate::recipe::{Choice, Recipe};
use crate::units::UnitList;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// An input number with its label and source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Input {
    pub value: f64,
    #[serde(default = "estimated")]
    pub label: String,
    #[serde(default)]
    pub method: String,
}

fn estimated() -> String {
    "estimated".into()
}

/// Where a linear lives under tensor parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    Split,
    Replicated,
    Rank0,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaceRule {
    /// a substring of the linear key, or `role:<role>`
    pub r#match: String,
    pub place: Place,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spec {
    pub depth: usize,
    pub accepted_per_round: Input,
    /// verify rows -> fraction of `rows x experts_per_token` routed experts that are distinct
    pub distinct_fraction: BTreeMap<String, f64>,
    #[serde(default)]
    pub distinct_label: String,
    #[serde(default)]
    pub distinct_method: String,
    pub draft_bytes_per_round: Input,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Serving {
    pub family: String,
    pub tp: usize,
    pub bandwidth_bytes_s: Input,
    pub experts: usize,
    pub experts_per_token: usize,
    pub placement: Vec<PlaceRule>,
    /// bytes a kept linear's weight takes a parameter (2 for bf16)
    #[serde(default = "two")]
    pub kept_bytes_per_param: f64,
    pub spec: Option<Spec>,
    /// KV read per decode step: fixed bytes plus bytes per token of depth, at `depth`
    pub kv_read_fixed_bytes: Input,
    pub kv_read_bytes_per_depth_token: Input,
    pub depth: f64,
    /// KV memory: bytes per token of window per slot, and fixed bytes per slot
    pub kv_bytes_per_token: Input,
    pub kv_fixed_bytes_per_slot: Input,
    pub window: usize,
    pub slots: usize,
    pub collectives_per_step: f64,
    pub collective_latency_s: Input,
    /// the drafter's resident bytes (rank 0)
    pub drafter_resident_bytes: Input,
    /// a node's available memory before boot, and the engine's floor
    pub node_available_gib: Input,
    pub engine_floor_gib: Input,
    /// other resident memory a rank holds (for example a row cache of a memory-mapped table)
    #[serde(default)]
    pub other_resident_bytes: Option<Input>,
}

fn two() -> f64 {
    2.0
}

/// A tensor stored as the checkpoint has it (not a linear of the recipe).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stored {
    pub name: String,
    pub bytes: u64,
    /// read for every decoded token (routers, norms, mixers); tables read a row at a time are not
    pub per_token: bool,
    /// held in memory (a memory-mapped sidecar read from disk is not)
    pub resident: bool,
    /// split across tensor-parallel ranks when resident (for example tables divided by head)
    #[serde(default)]
    pub split: bool,
}

/// A recipe's price.
#[derive(Clone, Debug, Serialize)]
pub struct Price {
    pub pack_bytes_linears: f64,
    pub pack_bytes_stored: f64,
    pub serial_bytes_per_rank: f64,
    pub serial_tok_s: f64,
    pub spec: Option<Value>,
    pub rank_resident_gib: Vec<f64>,
    pub node_free_gib: Vec<f64>,
    pub mean_bits_quantized: f64,
}

impl Serving {
    pub fn place(&self, key: &str, role: &str) -> Place {
        for r in &self.placement {
            let hit = match r.r#match.strip_prefix("role:") {
                Some(ro) => ro == role,
                None => key.contains(&r.r#match),
            };
            if hit {
                return r.place;
            }
        }
        Place::Replicated
    }

    fn distinct(&self, rows: usize) -> (f64, &'static str) {
        let s = self.spec.as_ref();
        match s.and_then(|s| s.distinct_fraction.get(&rows.to_string())) {
            Some(f) => (*f, "table"),
            None => {
                // independence: distinct of rows x k draws over E experts, as a fraction of rows x k
                let (e, k) = (self.experts as f64, self.experts_per_token as f64);
                (e * (1.0 - (1.0 - k / e).powi(rows as i32)) / (rows as f64 * k), "independence estimate")
            }
        }
    }
}

/// The bytes of one linear stored as chosen.
pub fn linear_bytes(params: u64, inputs: usize, outputs: usize, c: Choice, kept: f64) -> f64 {
    match c {
        Choice::Bits(b) => params as f64 * b / 8.0 + 2.0 * (inputs + outputs) as f64,
        Choice::Keep => params as f64 * kept,
    }
}

/// Prices a recipe over a model's units and stored tensors at the serving point.
pub fn price(r: &Recipe, units: &UnitList, stored: &[Stored], s: &Serving) -> Price {
    let tp = s.tp.max(1) as f64;
    let mut rank = vec![0f64; s.tp.max(1)];
    let (mut pack, mut dense_read, mut expert_read, mut draft_lin) = (0f64, 0f64, 0f64, 0f64);
    let (mut qb, mut qp) = (0f64, 0f64);
    for l in units.linears() {
        let c = r.choices.get(&l.key).copied().unwrap_or(Choice::Keep);
        let b = linear_bytes(l.params(), l.inputs, l.outputs, c, s.kept_bytes_per_param);
        if let Choice::Bits(w) = c {
            qb += w * l.params() as f64;
            qp += l.params() as f64;
        }
        pack += b;
        let place = s.place(&l.key, &l.role);
        match place {
            Place::Split => rank.iter_mut().for_each(|x| *x += b / tp),
            Place::Replicated => rank.iter_mut().for_each(|x| *x += b),
            Place::Rank0 => rank[0] += b,
        }
        let per_rank = match place {
            Place::Split => b / tp,
            _ => b,
        };
        if l.role == "mtp" {
            draft_lin += b;
        } else if l.role == "expert" {
            expert_read += per_rank * s.experts_per_token as f64 / s.experts as f64;
        } else {
            dense_read += per_rank;
        }
    }
    let stored_bytes: f64 = stored.iter().map(|x| x.bytes as f64).sum();
    let stored_res: f64 = stored.iter().filter(|x| x.resident).map(|x| x.bytes as f64 / if x.split { tp } else { 1.0 }).sum();
    let stored_read: f64 = stored.iter().filter(|x| x.per_token).map(|x| x.bytes as f64).sum();
    let bw = s.bandwidth_bytes_s.value;
    let kv_read = s.kv_read_fixed_bytes.value + s.kv_read_bytes_per_depth_token.value * s.depth;
    let coll = if s.tp > 1 { s.collectives_per_step * s.collective_latency_s.value } else { 0.0 };
    let serial = dense_read + expert_read + stored_read;
    let serial_tok_s = 1.0 / ((serial + kv_read) / bw + coll);
    let spec = s.spec.as_ref().map(|sp| {
        let rows = sp.depth + 1;
        let (frac, src) = s.distinct(rows);
        let verify = dense_read + expert_read * rows as f64 * frac + stored_read;
        let round_s = (verify + kv_read + sp.draft_bytes_per_round.value) / bw + coll;
        let tokens = 1.0 + sp.accepted_per_round.value;
        json!({"verify_rows": rows, "built_in_drafter_linear_bytes": draft_lin, "distinct_fraction": frac, "distinct_source": src,
            "distinct_experts_per_layer": frac * rows as f64 * s.experts_per_token as f64,
            "verify_bytes_per_rank": verify, "experts_share_of_verify": expert_read * rows as f64 * frac / verify,
            "draft_bytes_per_round": sp.draft_bytes_per_round.value, "tokens_per_round": tokens,
            "bytes_per_token_per_rank": (verify + kv_read + sp.draft_bytes_per_round.value) / tokens,
            "tok_s": tokens / round_s})
    });
    let gib = (1u64 << 30) as f64;
    let kv = (s.kv_bytes_per_token.value * s.window as f64 + s.kv_fixed_bytes_per_slot.value) * s.slots as f64 / tp;
    let res: Vec<f64> = rank
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let other = s.other_resident_bytes.as_ref().map(|x| x.value).unwrap_or(0.0);
            (w + stored_res + kv + other + if i == 0 { s.drafter_resident_bytes.value } else { 0.0 }) / gib
                + s.engine_floor_gib.value
        })
        .collect();
    let free = res.iter().map(|r| s.node_available_gib.value - r).collect();
    Price {
        pack_bytes_linears: pack,
        pack_bytes_stored: stored_bytes,
        serial_bytes_per_rank: serial,
        serial_tok_s,
        spec,
        rank_resident_gib: res,
        node_free_gib: free,
        mean_bits_quantized: if qp > 0.0 { qb / qp } else { 0.0 },
    }
}

/// The method text every priced row carries.
pub fn method(s: &Serving) -> String {
    let mut m = format!(
        "estimated: bytes read per token from the recipe's widths (trellis + fp16 scales; kept linears {} bytes a parameter) at TP{}, \
         bandwidth {:.0} GB/s ({}), KV read at depth {} ({}), {} collectives a step at {:.0} us ({}); memory per rank adds the stored tensors, \
         {} slots x {} window KV ({}), the drafter ({}) and the engine floor {} GiB ({}); free = node available {} GiB ({}) minus that",
        s.kept_bytes_per_param, s.tp, s.bandwidth_bytes_s.value / 1e9, s.bandwidth_bytes_s.label, s.depth, s.kv_read_bytes_per_depth_token.label,
        s.collectives_per_step, s.collective_latency_s.value * 1e6, s.collective_latency_s.label, s.slots, s.window, s.kv_bytes_per_token.label,
        s.drafter_resident_bytes.label, s.engine_floor_gib.value, s.engine_floor_gib.label, s.node_available_gib.value, s.node_available_gib.label
    );
    if let Some(sp) = &s.spec {
        m.push_str(&format!(
            "; speculative point: depth {}, {} verify rows, distinct experts from {} ({}: {}), accepted {:.2} a round ({}: {}), draft {:.2} GB a round ({})",
            sp.depth, sp.depth + 1, if sp.distinct_fraction.contains_key(&(sp.depth + 1).to_string()) { "the routing table" } else { "the independence estimate" },
            sp.distinct_label, sp.distinct_method, sp.accepted_per_round.value, sp.accepted_per_round.label, sp.accepted_per_round.method,
            sp.draft_bytes_per_round.value / 1e9, sp.draft_bytes_per_round.label
        ));
    }
    m
}

/// A smaller model that may run beside the main one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Companion {
    pub name: String,
    pub profile: String,
    /// resident memory at the profile: pack + its KV at the profile's window and slots + boot overhead + floor
    pub resident_gib: Input,
    /// false: the family is not on main yet, so it is a companion once it is
    #[serde(default = "yes")]
    pub on_main: bool,
    #[serde(default)]
    pub note: String,
}

fn yes() -> bool {
    true
}

/// Which companions fit on one node and on every node, given each node's free memory.
pub fn companions_fit(free_gib: &[f64], set: &[Companion]) -> Value {
    let min_free = free_gib.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_free = free_gib.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let fit = |c: &Companion, f: f64| c.resident_gib.value <= f;
    let name = |c: &Companion| {
        format!(
            "{} ({}, {:.1} GiB{})",
            c.name,
            c.profile,
            c.resident_gib.value,
            if c.on_main { "" } else { "; once the family is on main" }
        )
    };
    let one: Vec<String> = set.iter().filter(|c| fit(c, max_free)).map(name).collect();
    let all: Vec<String> = set.iter().filter(|c| fit(c, min_free)).map(name).collect();
    let largest_all =
        set.iter().filter(|c| fit(c, min_free)).max_by(|a, b| a.resident_gib.value.total_cmp(&b.resident_gib.value));
    json!({"one_node": one, "every_node": all, "largest_on_every_node": largest_all.map(|c| c.name.clone()),
        "largest_on_every_node_gib": largest_all.map(|c| c.resident_gib.value)})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::toy_units;

    fn serving(tp: usize) -> Serving {
        let i = |v: f64| Input { value: v, label: "estimated".into(), method: "test".into() };
        Serving {
            family: "toy".into(),
            tp,
            bandwidth_bytes_s: i(1e9),
            experts: 2,
            experts_per_token: 1,
            placement: vec![PlaceRule { r#match: "role:expert".into(), place: Place::Split }],
            kept_bytes_per_param: 2.0,
            spec: Some(Spec {
                depth: 1,
                accepted_per_round: i(1.0),
                distinct_fraction: BTreeMap::new(),
                distinct_label: String::new(),
                distinct_method: String::new(),
                draft_bytes_per_round: i(0.0),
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
    fn serial_and_speculative_reads_follow_the_routing() {
        let units = toy_units();
        let r = Recipe {
            model_type: "toy".into(),
            policy: "t".into(),
            seed: 0,
            choices: units
                .linears()
                .map(|l| (l.key.clone(), if l.role == "head" { Choice::Keep } else { Choice::Bits(4.0) }))
                .collect(),
            source_header: String::new(),
        };
        let p = price(&r, &units, &[], &serving(1));
        let exp = 256.0 * 256.0 * 0.5 + 2.0 * 512.0; // one expert linear at 4 bits with its scales
        let head = 256.0 * 512.0 * 2.0;
        // serial: 1 of 2 experts (3 linears) + the head
        assert!((p.serial_bytes_per_rank - (3.0 * exp + head)).abs() < 1e-6, "{}", p.serial_bytes_per_rank);
        // 2 verify rows over 2 experts, top-1: independence gives 1.5 distinct of 2 draws
        let sp = p.spec.unwrap();
        assert!((sp["distinct_experts_per_layer"].as_f64().unwrap() - 1.5).abs() < 1e-12);
        assert!((sp["verify_bytes_per_rank"].as_f64().unwrap() - (head + 3.0 * exp * 1.5)).abs() < 1e-6);
        assert!((p.mean_bits_quantized - 4.0).abs() < 1e-12);
        // two ranks: the experts split, the head replicated
        let p2 = price(&r, &units, &[], &serving(2));
        assert!((p2.serial_bytes_per_rank - (1.5 * exp + head)).abs() < 1e-6);
        let c = vec![
            Companion {
                name: "small".into(),
                profile: "1x32K".into(),
                resident_gib: Input { value: 8.0, label: "measured".into(), method: String::new() },
                on_main: true,
                note: String::new(),
            },
            Companion {
                name: "big".into(),
                profile: "1x262K".into(),
                resident_gib: Input { value: 9.5, label: "measured".into(), method: String::new() },
                on_main: false,
                note: String::new(),
            },
        ];
        let f = companions_fit(&[9.0, 9.9], &c);
        assert_eq!(f["every_node"].as_array().unwrap().len(), 1);
        assert_eq!(f["one_node"].as_array().unwrap().len(), 2);
        assert_eq!(f["largest_on_every_node"], "small");
    }
}
