//! A model's quantization inventory from its checkpoint alone (`config.json` and the safetensors headers): what would be
//! quantized, grouped into units, what stays stored as it is, and what no rule placed. No engine and no family code is
//! needed, so a model the engine does not serve yet can be inventoried, calibrated and quantized (the generic route).
//!
//! The units are the advanced module's unit list (`gb-sage` `units.rs`: `linear_group`, `gated_mlp`, `routed_mlp`, each
//! linear with `key`, `inputs`, `outputs` and the capability export's `role`), so its `plan` and `check` read this output.
//! Additive: `sources` says where a linear's weight is when it is not a tensor of its own (one expert of a stacked
//! `experts.gate_up_proj` / `experts.down_proj`), `stored` lists the tensors kept as they are with the reason, and
//! `unassigned` the 2-D weights no rule placed, so nothing is silently dropped.
//!
//! The rules read names and shapes only:
//! - **experts**: `<p>.experts.<E>.{gate_proj|w1, up_proj|w3, down_proj|w2}.weight`, or the stacked
//!   `<p>.experts.gate_up_proj` (`[E, 2I, H]`, gate the first half of each expert's rows, as the reference splits it)
//!   with `<p>.experts.down_proj` (`[E, H, I]`), or `w13_weight` with `w2_weight` (also in the NVFP4 and MXFP8 forms
//!   `source::modelopt_expert` decodes; their gate/up row order is the family's): one `routed_mlp` per `<p>`;
//! - **shared experts**: `<p>.shared_expert(s).{gate,up,down}_proj.weight`: a `gated_mlp`, role `shared_expert`;
//! - **dense MLPs**: `<p>.{mlp|feed_forward|ffn}.{gate,up,down}_proj` (or `w1`, `w3`, `w2`): a `gated_mlp`, role `mlp`;
//! - **token mixers** (a path segment `self_attn`, `attention`, `attn`, `linear_attn`, `mixer`, `mamba`, `cross_attn`,
//!   `conv`): the
//!   projections that read the mixer's input (`q_proj`, `k_proj`, `v_proj`, `qkv_proj`, `in_proj*`, ...) form one
//!   `linear_group`; every other projection is a group of its own. Role `attention`;
//! - **head**: `lm_head`, `unembed`, `embed_out` or `output_layer` as a whole path segment, matched before the embedding
//!   rule; its rows are padded to a multiple of [`BLOCK`] (`padded`). A checkpoint that ties its head (`tie_word_embeddings`)
//!   has no such tensor: the head is then the unit `lm_head`, and `sources` names the embedding table it reads;
//!   **embeddings** (whole segments: `embed`,
//!   `embed_tokens`, `*_embedding`, ...), **norms**, **routers** (`<p>.gate.weight` / `<p>.router.weight` with as many
//!   rows as the config's experts), 1-D tensors and biases are stored;
//! - a linear under a vision tower (`visual`, `vision`) takes role `vision`, one under next-token layers (`mtp`, `nextn`)
//!   role `mtp`;
//! - a linear whose dimensions are not multiples of [`BLOCK`] is stored, with that reason; a source dtype other than
//!   BF16, F16 or F32 is unassigned with its dtype named.
//!
//! A `model_type` with a family rule set is inventoried by that set instead (`deepseek_v41`: [`crate::deepseek_v41::inventory`]),
//! which also records each block-scaled source linear in `block_scaled`.
//!
//! Grouping by name is a claim, not a proof: the capture hooks every linear's actual input and refuses a group whose members
//! did not read the same activation.

use crate::source::Source;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// The schema of the document [`Inventory::to_json`] writes.
pub const SCHEMA: &str = "rexl3.inventory.v1";
/// Both dimensions of a quantized linear are multiples of this.
pub const BLOCK: usize = 128;

/// One linear map: its key (the pack prefix, no `.weight`), its shape and its role.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearSpec {
    pub key: String,
    pub inputs: usize,
    pub outputs: usize,
    pub role: String,
}

/// A unit, as the advanced module's unit list writes it (`linear_group`, `gated_mlp`, `routed_mlp`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Unit {
    LinearGroup {
        name: String,
        input: String,
        linears: Vec<LinearSpec>,
    },
    #[serde(rename = "gated_mlp")]
    Gated {
        name: String,
        input: String,
        gate: LinearSpec,
        up: LinearSpec,
        down: LinearSpec,
    },
    #[serde(rename = "routed_mlp")]
    Routed {
        name: String,
        input: String,
        experts: Vec<[LinearSpec; 3]>,
    },
}

impl Unit {
    pub fn linears(&self) -> Vec<&LinearSpec> {
        match self {
            Unit::LinearGroup { linears, .. } => linears.iter().collect(),
            Unit::Gated { gate, up, down, .. } => vec![gate, up, down],
            Unit::Routed { experts, .. } => experts.iter().flatten().collect(),
        }
    }
}

/// Where a linear's weight is when it is part of a stacked tensor: `tensor[index][rows.0..rows.1]`, stored as `format`
/// (`bf16`, `f16`, `f32`, or a quantized source: `nvfp4`, `mxfp8`, decoded by `source::modelopt_expert`). `part` names the
/// gate or up half of a stacked gate/up tensor whose row order is not fixed by its name (`w13_weight`): `rows` then covers
/// both halves, and the reference loader's conversion of the family decides which rows are which.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Slice {
    pub tensor: String,
    pub index: usize,
    pub rows: (usize, usize),
    #[serde(default = "bf16")]
    pub format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
}

fn bf16() -> String {
    "bf16".into()
}

/// The quantized source format of a stacked expert tensor, from its companions: NVFP4 (U8 codes with `<w>_amax` and an
/// F8_E4M3 `<w>_scale`) or MXFP8 (F8_E4M3 values with a U8 `<w>_scale`); `None` otherwise.
fn lowp_format(src: &Source, name: &str) -> Option<&'static str> {
    let scale = src.dtype(&format!("{name}_scale"));
    match src.dtype(name)? {
        "U8" if src.has(&format!("{name}_amax")) && scale == Some("F8_E4M3") => Some("nvfp4"),
        "F8_E4M3" if scale == Some("U8") => Some("mxfp8"),
        _ => None,
    }
}

/// The logical `[E, rows, cols]` of a stacked tensor in `format` (NVFP4 stores two values a byte).
fn logical_shape(shape: &[usize], format: &str) -> Vec<usize> {
    match format {
        "nvfp4" => vec![shape[0], shape[1], shape[2] * 2],
        _ => shape.to_vec(),
    }
}

/// A linear whose source weight is block-scaled with UE8M0 scales (`<weight>` codes beside `<scale>`), decoded by
/// `source::block_scaled`: `format` is `fp4_e2m1_ue8m0` or `fp8_e4m3_ue8m0`, `rows x cols` the logical weight and
/// `block` the rows and columns each scale covers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSource {
    pub weight: String,
    pub scale: String,
    pub format: String,
    pub rows: usize,
    pub cols: usize,
    pub block: (usize, usize),
}

/// A linear's stored rows and the rows it is padded to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Padding {
    pub rows: usize,
    pub padded_rows: usize,
}

/// A tensor kept as it is, or one no rule placed, with why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Kept {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub role: String,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inventory {
    pub schema: String,
    pub model_type: String,
    pub architecture: Option<String>,
    pub units: Vec<Unit>,
    pub sources: BTreeMap<String, Slice>,
    /// Linears whose stored rows are zero-padded up to a multiple of BLOCK (an output head whose vocabulary is not one):
    /// the unit lists the padded rows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub padded: BTreeMap<String, Padding>,
    /// Linears whose weight is a block-scaled source (`fp4_e2m1_ue8m0`, `fp8_e4m3_ue8m0`), by linear key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub block_scaled: BTreeMap<String, BlockSource>,
    pub stored: Vec<Kept>,
    pub unassigned: Vec<Kept>,
    pub tensors: usize,
    pub source_bytes: u64,
    pub quantized_params: u64,
}

impl Inventory {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).expect("an inventory serializes")
    }
}

/// The path segments of `name`, compared numerically where both are numbers: `layers.10` after `layers.9`.
pub(crate) fn natural(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut x, mut y) = (a.split('.'), b.split('.'));
    loop {
        match (x.next(), y.next()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, _) => return std::cmp::Ordering::Less,
            (_, None) => return std::cmp::Ordering::Greater,
            (Some(p), Some(q)) => {
                let o = match (p.parse::<u64>(), q.parse::<u64>()) {
                    (Ok(m), Ok(n)) => m.cmp(&n),
                    _ => p.cmp(q),
                };
                if o != std::cmp::Ordering::Equal {
                    return o;
                }
            }
        }
    }
}

/// The first of `keys` a config section holds as a number (top level, then `text_config`, `llm_config`, `language_config`).
pub(crate) fn config_count(config: &Value, keys: &[&str]) -> Option<u64> {
    let sections = [Some(config), config.get("text_config"), config.get("llm_config"), config.get("language_config")];
    keys.iter().find_map(|k| sections.iter().flatten().find_map(|s| s.get(*k).and_then(Value::as_u64)))
}

const MIXER_SEGMENTS: [&str; 8] = ["self_attn", "attention", "attn", "linear_attn", "mixer", "mamba", "cross_attn", "conv"];
/// Projections that read the token mixer's own input.
const MIXER_INPUTS: [&str; 17] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "query_key_value",
    "wq",
    "wk",
    "wv",
    "in_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "in_proj_ba",
    "q_a_proj",
    "kv_a_proj_with_mqa",
    "wq_a",
    "wkv_a",
];
/// Stacked expert tensors: (gate and up, down), `[E, 2I, H]` and `[E, H, I]`.
const STACKED: [(&str, &str); 2] = [("gate_up_proj", "down_proj"), ("w13_weight", "w2_weight")];
const EMBED_NAMES: [&str; 5] = ["embed_tokens", "wte", "word_embeddings", "tok_embeddings", "embeddings"];
/// The output head's module names: matched as whole path segments, before any embedding rule (`unembed` and `embed_out` are
/// heads, not embedding tables).
pub(crate) const HEAD_NAMES: [&str; 4] = ["lm_head", "unembed", "embed_out", "output_layer"];

/// Whether a path segment names an embedding table: a whole-segment match, never a substring (`unembed` is a head).
fn embed_segment(s: &str) -> bool {
    !HEAD_NAMES.contains(&s)
        && (EMBED_NAMES.contains(&s)
            || s == "embed"
            || s == "embedding"
            || s.starts_with("embed_")
            || s.ends_with("_embedding")
            || s.ends_with("_embeddings"))
}

/// The role a linear's prefix overrides its rule with (a tower, next-token layers), if any.
fn override_role(key: &str) -> Option<&'static str> {
    let segs: Vec<&str> = key.split('.').collect();
    if segs.iter().any(|s| s.contains("visual") || s.contains("vision")) {
        Some("vision")
    } else if segs.iter().any(|s| *s == "mtp" || s.starts_with("nextn") || s.starts_with("mtp_")) {
        Some("mtp")
    } else {
        None
    }
}

fn mlp_slot(proj: &str) -> Option<usize> {
    match proj {
        "gate_proj" | "w1" => Some(0),
        "up_proj" | "w3" => Some(1),
        "down_proj" | "w2" => Some(2),
        _ => None,
    }
}

/// The key of a tied head's unit: the module name the reference gives the head whatever the checkpoint stores.
const TIED_HEAD: &str = "lm_head";

/// Whether the config ties the output head to the embedding table (at the top level, or in the text model's own config).
pub(crate) fn tied(config: &Value) -> bool {
    [Some(config), config.get("text_config")]
        .into_iter()
        .flatten()
        .any(|c| c.get("tie_word_embeddings").and_then(Value::as_bool) == Some(true))
}

/// The token embedding table among the stored tensors, as (name, rows, width): the one 2-D table named as such outside a tower.
/// `None` when there is not exactly one, so a head is never read from a guess.
fn tied_table(stored: &[Kept]) -> Option<(String, usize, usize)> {
    let mut it = stored.iter().filter(|k| {
        let module = k.name.strip_suffix(".weight").and_then(|n| n.rsplit('.').next()).unwrap_or("");
        k.role == "embed" && k.shape.len() == 2 && EMBED_NAMES.contains(&module) && override_role(&k.name).is_none()
    });
    match (it.next(), it.next()) {
        (Some(k), None) => Some((k.name.clone(), k.shape[0], k.shape[1])),
        _ => None,
    }
}

struct Builder<'a> {
    src: &'a Source,
    experts_total: Option<u64>,
    units: Vec<(String, Unit)>,
    sources: BTreeMap<String, Slice>,
    stored: Vec<Kept>,
    unassigned: Vec<Kept>,
}

impl Builder<'_> {
    fn kept(&self, name: &str, role: &str, reason: &str) -> Kept {
        Kept {
            name: name.into(),
            dtype: self.src.dtype(name).unwrap_or("").into(),
            shape: self.src.shape(name).unwrap_or(&[]).to_vec(),
            role: role.into(),
            reason: reason.into(),
        }
    }
    fn store(&mut self, name: &str, role: &str, reason: &str) {
        let k = self.kept(name, role, reason);
        self.stored.push(k);
    }
    fn unassign(&mut self, name: &str, reason: &str) {
        let k = self.kept(name, "", reason);
        self.unassigned.push(k);
    }
    fn lin(key: &str, shape: &[usize], role: &str) -> LinearSpec {
        LinearSpec { key: key.into(), inputs: shape[1], outputs: shape[0], role: override_role(key).unwrap_or(role).into() }
    }
}

/// The inventory of the checkpoint in `dir`.
pub fn inventory(dir: &Path) -> Result<Inventory, String> {
    let config: Value = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("{}: {e}", dir.join("config.json").display()))
        .and_then(|t| serde_json::from_str(&t).map_err(|e| format!("config.json: {e}")))?;
    let src = Source::open(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let model_type = config
        .get("model_type")
        .or_else(|| config.get("text_config").and_then(|t| t.get("model_type")))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let architecture = config.get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str).map(str::to_string);
    if model_type == crate::deepseek_v41::MODEL_TYPE {
        let rows: Vec<crate::deepseek_v41::inventory::Row> = src
            .names()
            .map(|n| (n.clone(), src.dtype(n).unwrap_or("").to_string(), src.shape(n).unwrap_or(&[]).to_vec()))
            .collect();
        let source_bytes = src.names().filter_map(|n| src.bytes(n)).sum();
        return crate::deepseek_v41::inventory::inventory(&config, architecture, &rows, source_bytes);
    }
    let mut names: Vec<String> = src.names().cloned().collect();
    names.sort_by(|a, b| natural(a, b));
    let mut b = Builder {
        src: &src,
        experts_total: config_count(&config, &["num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"]),
        units: vec![],
        sources: BTreeMap::new(),
        stored: vec![],
        unassigned: vec![],
    };
    // routed experts: (prefix) -> expert id -> [gate, up, down]
    let mut experts: BTreeMap<String, BTreeMap<usize, [Option<LinearSpec>; 3]>> = BTreeMap::new();
    let mut stacked: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    // gated MLPs: (prefix, role) -> [gate, up, down]
    let mut mlps: BTreeMap<String, (&'static str, [Option<LinearSpec>; 3])> = BTreeMap::new();
    // mixer groups: name -> linears
    let mut groups: Vec<(String, String, Vec<LinearSpec>)> = vec![];
    let mut quantized_params = 0u64;
    let mut padded = BTreeMap::new();
    for name in &names {
        let shape = src.shape(name).unwrap_or(&[]).to_vec();
        let dtype = src.dtype(name).unwrap_or("").to_string();
        let segs: Vec<&str> = name.split('.').collect();
        let leaf = *segs.last().unwrap_or(&"");
        // stacked experts: `<p>.experts.gate_up_proj` [E, 2I, H] and `<p>.experts.down_proj` [E, H, I]
        if segs.len() >= 2
            && segs[segs.len() - 2] == "experts"
            && shape.len() == 3
            && STACKED.iter().any(|(g, d)| leaf == *g || leaf == *d)
        {
            if !matches!(dtype.as_str(), "BF16" | "F16" | "F32") && lowp_format(&src, name).is_none() {
                b.unassign(
                    name,
                    &format!(
                        "stacked experts in source dtype {dtype}: not BF16, F16, F32, NVFP4 or MXFP8 (no reader for this format)"
                    ),
                );
                continue;
            }
            let p = segs[..segs.len() - 2].join(".");
            let e = stacked.entry(p).or_default();
            if STACKED.iter().any(|(g, _)| leaf == *g) {
                e.0 = Some(name.clone());
            } else {
                e.1 = Some(name.clone());
            }
            continue;
        }
        if shape.len() >= 2
            && !matches!(dtype.as_str(), "BF16" | "F16" | "F32")
            && !name.contains("scale")
            && !name.ends_with("_amax")
        {
            b.unassign(name, &format!("source dtype {dtype} (a quantized source): the quantizer reads BF16, F16 and F32"));
            continue;
        }
        if leaf != "weight" || shape.len() != 2 {
            let role = if segs.iter().any(|s| s.contains("norm") || s.starts_with("ln")) { "norm" } else { "other" };
            b.store(name, role, if leaf == "bias" { "a bias" } else { "not a 2-D weight" });
            continue;
        }
        let parent = &segs[..segs.len() - 1];
        let key = parent.join(".");
        let last = *parent.last().unwrap_or(&"");
        // the output head: its rows (the vocabulary) are padded to a multiple of BLOCK, as the engine stores a head
        if HEAD_NAMES.contains(&last) && matches!(dtype.as_str(), "BF16" | "F16" | "F32") {
            if shape[1] % BLOCK != 0 {
                b.store(name, "head", &format!("input width {} is not a multiple of {BLOCK}: stored as is", shape[1]));
                continue;
            }
            let rows = shape[0].div_ceil(BLOCK) * BLOCK;
            if rows != shape[0] {
                padded.insert(key.clone(), Padding { rows: shape[0], padded_rows: rows });
            }
            groups.push((key.clone(), "final_hidden".into(), vec![Builder::lin(&key, &[rows, shape[1]], "head")]));
            quantized_params += (shape[0] * shape[1]) as u64;
            continue;
        }
        if parent.iter().any(|s| embed_segment(s)) {
            b.store(name, "embed", "an embedding table");
            continue;
        }
        if last.contains("norm") || last.starts_with("ln") {
            b.store(name, "norm", "a norm");
            continue;
        }
        if matches!(last, "gate" | "router") && b.experts_total.is_some_and(|n| n as usize == shape[0]) {
            b.store(name, "router", "a router: as many rows as the config's experts");
            continue;
        }
        if shape[0] % BLOCK != 0 || shape[1] % BLOCK != 0 {
            b.store(name, "other", &format!("dimensions {shape:?} are not multiples of {BLOCK}: stored as is"));
            continue;
        }
        let lin = Builder::lin(&key, &shape, "attention");
        // `<p>.experts.<E>.<proj>`
        if parent.len() >= 3 && parent[parent.len() - 3] == "experts" {
            if let (Ok(e), Some(slot)) = (parent[parent.len() - 2].parse::<usize>(), mlp_slot(last)) {
                let p = parent[..parent.len() - 3].join(".");
                experts.entry(p).or_default().entry(e).or_default()[slot] = Some(Builder::lin(&key, &shape, "expert"));
                quantized_params += (shape[0] * shape[1]) as u64;
                continue;
            }
        }
        if let Some(slot) = mlp_slot(last) {
            if parent.len() >= 2 {
                let owner = parent[parent.len() - 2];
                let role = if owner.starts_with("shared_expert") {
                    Some("shared_expert")
                } else if matches!(owner, "mlp" | "feed_forward" | "ffn") {
                    Some("mlp")
                } else {
                    None
                };
                if let Some(role) = role {
                    let p = parent[..parent.len() - 1].join(".");
                    let entry = mlps.entry(p).or_insert((role, [None, None, None]));
                    entry.1[slot] = Some(Builder::lin(&key, &shape, role));
                    quantized_params += (shape[0] * shape[1]) as u64;
                    continue;
                }
            }
        }
        if parent.iter().any(|s| MIXER_SEGMENTS.contains(s)) || override_role(&key).is_some() {
            let module = parent[..parent.len() - 1].join(".");
            if MIXER_INPUTS.contains(&last) {
                let gname = format!("{module}.input");
                match groups.iter_mut().find(|g| g.0 == gname) {
                    Some(g) => g.2.push(lin),
                    None => groups.push((gname.clone(), format!("{module}:input"), vec![lin])),
                }
            } else {
                groups.push((key.clone(), format!("{key}:input"), vec![lin]));
            }
            quantized_params += (shape[0] * shape[1]) as u64;
            continue;
        }
        b.unassign(name, "no rule placed it: a family adapter or an edited recipe must say what it is");
    }
    if tied(&config) && !groups.iter().any(|(_, input, _)| input == "final_hidden") {
        if let Some((table, rows, width)) = tied_table(&b.stored) {
            let padded_rows = rows.div_ceil(BLOCK) * BLOCK;
            if width % BLOCK == 0 {
                if padded_rows != rows {
                    padded.insert(TIED_HEAD.into(), Padding { rows, padded_rows });
                }
                let format = src.dtype(&table).unwrap_or("").to_lowercase();
                b.sources.insert(TIED_HEAD.into(), Slice { tensor: table, index: 0, rows: (0, rows), format, part: None });
                let head = Builder::lin(TIED_HEAD, &[padded_rows, width], "head");
                groups.push((TIED_HEAD.into(), "final_hidden".into(), vec![head]));
                quantized_params += (rows * width) as u64;
            }
        }
    }
    for (g, input, linears) in groups {
        b.units.push((g.clone(), Unit::LinearGroup { name: g, input, linears }));
    }
    for (p, (_, [gate, up, down])) in mlps {
        match (gate, up, down) {
            (Some(gate), Some(up), Some(down)) => {
                b.units.push((p.clone(), Unit::Gated { name: p.clone(), input: format!("{p}:input"), gate, up, down }))
            }
            (g, u, d) => {
                for l in [g, u, d].into_iter().flatten() {
                    quantized_params -= (l.inputs * l.outputs) as u64;
                    b.unassign(&format!("{}.weight", l.key), "a gated MLP without all of its gate, up and down projections");
                }
            }
        }
    }
    for (p, by_id) in experts {
        let n = by_id.len();
        let complete: Vec<[LinearSpec; 3]> = by_id.into_values().filter_map(|[g, u, d]| Some([g?, u?, d?])).collect();
        if complete.len() != n {
            return Err(format!("{p}: {} of {n} experts lack a gate, up or down projection", n - complete.len()));
        }
        b.units.push((p.clone(), Unit::Routed { name: format!("{p}.experts"), input: format!("{p}:input"), experts: complete }));
    }
    for (p, (gu, dn)) in stacked {
        let (Some(gu), Some(dn)) = (gu, dn) else {
            return Err(format!("{p}.experts: a stacked gate_up_proj without a down_proj, or the reverse"));
        };
        let fmt = |t: &str| lowp_format(&src, t).map(str::to_string).unwrap_or_else(|| src.dtype(t).unwrap_or("").to_lowercase());
        let (fg, fd) = (fmt(&gu), fmt(&dn));
        let gs = logical_shape(src.shape(&gu).unwrap(), &fg);
        let ds = logical_shape(src.shape(&dn).unwrap(), &fd);
        let (e, two_i, h) = (gs[0], gs[1], gs[2]);
        if two_i % 2 != 0 || ds != [e, h, two_i / 2] {
            return Err(format!("{p}.experts: gate_up_proj {gs:?} and down_proj {ds:?} are not [E, 2I, H] and [E, H, I]"));
        }
        let i = two_i / 2;
        if i % BLOCK != 0 || h % BLOCK != 0 {
            b.store(&gu, "expert", &format!("expert dimensions {h} x {i} are not multiples of {BLOCK}: stored as is"));
            b.store(&dn, "expert", &format!("expert dimensions {h} x {i} are not multiples of {BLOCK}: stored as is"));
            continue;
        }
        let mut list = Vec::with_capacity(e);
        for x in 0..e {
            let k = |proj: &str| format!("{p}.experts.{x}.{proj}");
            let role = override_role(&p).unwrap_or("expert").to_string();
            let l = |key: String, inputs, outputs| LinearSpec { key, inputs, outputs, role: role.clone() };
            // `gate_up_proj` is the reference's own stacked form, gate the first half; `w13_weight`'s row order is the family's
            let fixed = gu.ends_with("gate_up_proj");
            let half = |part: &str, rows: (usize, usize)| Slice {
                tensor: gu.clone(),
                index: x,
                rows: if fixed { rows } else { (0, two_i) },
                format: fg.clone(),
                part: (!fixed).then(|| part.to_string()),
            };
            b.sources.insert(k("gate_proj"), half("gate", (0, i)));
            b.sources.insert(k("up_proj"), half("up", (i, two_i)));
            b.sources
                .insert(k("down_proj"), Slice { tensor: dn.clone(), index: x, rows: (0, h), format: fd.clone(), part: None });
            list.push([l(k("gate_proj"), h, i), l(k("up_proj"), h, i), l(k("down_proj"), i, h)]);
            quantized_params += 3 * (h * i) as u64;
        }
        b.units.push((p.clone(), Unit::Routed { name: format!("{p}.experts"), input: format!("{p}:input"), experts: list }));
    }
    b.units.sort_by(|x, y| natural(&x.0, &y.0));
    let source_bytes = names.iter().filter_map(|n| src.bytes(n)).sum();
    Ok(Inventory {
        schema: SCHEMA.into(),
        model_type,
        architecture,
        units: b.units.into_iter().map(|(_, u)| u).collect(),
        sources: b.sources,
        padded,
        block_scaled: BTreeMap::new(),
        stored: b.stored,
        unassigned: b.unassigned,
        tensors: names.len(),
        source_bytes,
        quantized_params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A checkpoint folder of `tensors` (name, dtype, shape) with zero data (a sparse file), and `config`.
    pub(crate) fn checkpoint(tag: &str, config: &str, tensors: &[(String, &str, Vec<usize>)]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-inventory-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut header = serde_json::Map::new();
        let mut off = 0u64;
        for (name, dtype, shape) in tensors {
            let n: u64 = shape.iter().map(|&d| d as u64).product::<u64>() * crate::source::dtype_bytes(dtype).unwrap() as u64;
            header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}));
            off += n;
        }
        let text = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&text).unwrap();
        f.set_len(8 + text.len() as u64 + off).unwrap();
        dir
    }

    fn t(name: &str, dtype: &'static str, shape: &[usize]) -> (String, &'static str, Vec<usize>) {
        (name.to_string(), dtype, shape.to_vec())
    }

    #[test]
    fn a_dense_decoder_is_grouped_by_what_reads_the_same_input() {
        let mut ts = vec![t("model.embed_tokens.weight", "BF16", &[1024, 256]), t("lm_head.weight", "BF16", &[1024, 256])];
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            ts.push(t(&format!("{p}.input_layernorm.weight"), "BF16", &[256]));
            for (n, o, i) in [("q_proj", 256, 256), ("k_proj", 128, 256), ("v_proj", 128, 256), ("o_proj", 256, 256)] {
                ts.push(t(&format!("{p}.self_attn.{n}.weight"), "BF16", &[o, i]));
            }
            for (n, o, i) in [("gate_proj", 512, 256), ("up_proj", 512, 256), ("down_proj", 256, 512)] {
                ts.push(t(&format!("{p}.mlp.{n}.weight"), "BF16", &[o, i]));
            }
        }
        ts.push(t("model.layers.0.weird.thing.weight", "BF16", &[256, 256]));
        let dir = checkpoint("dense", r#"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#, &ts);
        let inv = inventory(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(inv.architecture.as_deref(), Some("LlamaForCausalLM"));
        let names: Vec<String> = inv
            .units
            .iter()
            .map(|u| match u {
                Unit::LinearGroup { name, linears, .. } => format!("{name}:{}", linears.len()),
                Unit::Gated { name, .. } => name.clone(),
                Unit::Routed { name, .. } => name.clone(),
            })
            .collect();
        assert_eq!(
            names,
            [
                "lm_head:1",
                "model.layers.0.mlp",
                "model.layers.0.self_attn.input:3",
                "model.layers.0.self_attn.o_proj:1",
                "model.layers.1.mlp",
                "model.layers.1.self_attn.input:3",
                "model.layers.1.self_attn.o_proj:1",
            ]
        );
        let head = inv.units[0].linears()[0];
        assert_eq!((head.role.as_str(), head.inputs, head.outputs), ("head", 256, 1024));
        assert!(inv.stored.iter().any(|k| k.role == "embed") && inv.stored.iter().filter(|k| k.role == "norm").count() == 2);
        assert_eq!(inv.unassigned.len(), 1);
        assert!(inv.unassigned[0].name.contains("weird") && inv.unassigned[0].reason.contains("no rule placed it"));
        // every 2-D weight is in exactly one place
        let linears: usize = inv.units.iter().map(|u| u.linears().len()).sum();
        assert_eq!(linears + inv.stored.iter().filter(|k| k.shape.len() == 2).count() + inv.unassigned.len(), 2 + 2 * 7 + 1);
    }

    #[test]
    fn a_tied_head_is_a_unit_that_reads_the_embedding_table() {
        let ts = vec![
            t("model.embed_tokens.weight", "BF16", &[1000, 256]),
            t("model.layers.0.conv.in_proj.weight", "BF16", &[768, 256]),
            t("model.layers.0.conv.out_proj.weight", "BF16", &[256, 256]),
            t("model.layers.0.conv.conv.weight", "BF16", &[256, 1, 3]),
        ];
        let read = |tag: &str, cfg: &str, ts: &[(String, &'static str, Vec<usize>)]| {
            let dir = checkpoint(tag, cfg, ts);
            let inv = inventory(&dir).unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            inv
        };
        let keys = |inv: &Inventory| -> Vec<(String, String)> {
            inv.units.iter().flat_map(|u| u.linears()).map(|l| (l.key.clone(), l.role.clone())).collect()
        };
        for (tag, cfg) in [
            ("tied", r#"{"model_type":"toy","tie_word_embeddings":true}"#),
            ("tied-text", r#"{"model_type":"toy","text_config":{"tie_word_embeddings":true}}"#),
        ] {
            let inv = read(tag, cfg, &ts);
            let head = inv.units.iter().flat_map(|u| u.linears()).find(|l| l.key == "lm_head").unwrap();
            assert_eq!((head.inputs, head.outputs, head.role.as_str()), (256, 1024, "head"));
            assert_eq!(inv.padded["lm_head"], Padding { rows: 1000, padded_rows: 1024 });
            let s = &inv.sources["lm_head"];
            assert_eq!((s.tensor.as_str(), s.rows, s.format.as_str()), ("model.embed_tokens.weight", (0, 1000), "bf16"));
            // the table itself stays stored, and the convolution's two projections are linears with an input of their own
            assert!(inv.stored.iter().any(|k| k.name == "model.embed_tokens.weight" && k.role == "embed"));
            assert!(inv.unassigned.is_empty(), "{:?}", inv.unassigned);
            assert_eq!(keys(&inv).iter().filter(|(k, r)| k.contains(".conv.") && r == "attention").count(), 2);
        }
        // untied by the config, or a head of its own: no head is made up
        assert!(!keys(&read("untied", r#"{"model_type":"toy"}"#, &ts)).iter().any(|(k, _)| k == "lm_head"));
        let mut own = ts.clone();
        own.push(t("lm_head.weight", "BF16", &[1000, 256]));
        let inv = read("own-head", r#"{"model_type":"toy","tie_word_embeddings":true}"#, &own);
        assert_eq!(keys(&inv).iter().filter(|(k, _)| k == "lm_head").count(), 1);
        assert!(inv.sources.is_empty());
    }

    #[test]
    fn stacked_experts_are_split_per_expert_and_the_router_is_stored() {
        let p = "model.layers.0.mlp";
        let ts = vec![
            t(&format!("{p}.experts.gate_up_proj"), "BF16", &[4, 512, 256]),
            t(&format!("{p}.experts.down_proj"), "BF16", &[4, 256, 256]),
            t(&format!("{p}.gate.weight"), "BF16", &[4, 256]),
            t(&format!("{p}.shared_expert.gate_proj.weight"), "BF16", &[256, 256]),
            t(&format!("{p}.shared_expert.up_proj.weight"), "BF16", &[256, 256]),
            t(&format!("{p}.shared_expert.down_proj.weight"), "BF16", &[256, 256]),
            t(&format!("{p}.shared_expert_gate.weight"), "BF16", &[1, 256]),
            t("model.layers.0.linear_attn.in_proj_a.weight", "BF16", &[32, 256]),
            t("model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", &[512, 256]),
            t("model.layers.0.linear_attn.in_proj_z.weight", "BF16", &[256, 256]),
            t("model.layers.0.linear_attn.out_proj.weight", "BF16", &[256, 256]),
            t("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[256, 256]),
            t("model.layers.1.mlp.experts.w13_weight", "U8", &[4, 512, 128]),
            t("model.layers.1.mlp.experts.w13_weight_scale", "F8_E4M3", &[4, 512, 16]),
        ];
        let dir = checkpoint("moe", r#"{"model_type":"qwen3_5_moe","text_config":{"num_experts":4}}"#, &ts);
        let inv = inventory(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let routed = inv.units.iter().find(|u| matches!(u, Unit::Routed { .. })).unwrap();
        let Unit::Routed { experts, .. } = routed else { unreachable!() };
        assert_eq!(experts.len(), 4);
        assert_eq!(
            (experts[2][0].inputs, experts[2][0].outputs, experts[2][2].inputs, experts[2][2].outputs),
            (256, 256, 256, 256)
        );
        assert_eq!(
            inv.sources[&format!("{p}.experts.2.up_proj")],
            Slice { tensor: format!("{p}.experts.gate_up_proj"), index: 2, rows: (256, 512), format: "bf16".into(), part: None }
        );
        assert!(inv.stored.iter().any(|k| k.role == "router" && k.name.ends_with("mlp.gate.weight")));
        assert!(inv.units.iter().any(|u| matches!(u, Unit::Gated { gate, .. } if gate.role == "shared_expert")));
        // the GDN projections that read the mixer input share a group; a 32-row projection is stored; FP8 is named
        assert!(inv.units.iter().any(|u| matches!(u, Unit::LinearGroup { name, linears, .. }
            if name == "model.layers.0.linear_attn.input" && linears.len() == 2)));
        assert!(inv.stored.iter().any(|k| k.name.ends_with("in_proj_a.weight") && k.reason.contains("multiples of 128")));
        assert!(inv.unassigned.iter().any(|k| k.reason.contains("source dtype F8_E4M3 (a quantized source)")));
        // a quantized source's stacked experts are named, never filed as a stored tensor; their scales are stored
        assert!(inv.unassigned.iter().any(|k| k.name.ends_with("w13_weight") && k.reason.contains("source dtype U8")));
        assert!(inv.stored.iter().any(|k| k.name.ends_with("w13_weight_scale")));
    }

    #[test]
    fn the_head_is_told_from_the_embedding_by_whole_name_segments() {
        // the real names: Inkling-2-Mini (`model.llm.embed` / `model.llm.unembed`), MiniCPM-V-4.7 (`embed_tokens`, `lm_head`,
        // the tower's `position_embedding` and `patch_embedding`), and a GPT-NeoX style `embed_out`
        let ts = vec![
            t("model.llm.embed.weight", "BF16", &[201024, 2304]),
            t("model.llm.unembed.weight", "BF16", &[201024, 2304]),
            t("model.language_model.embed_tokens.weight", "BF16", &[248144, 2048]),
            t("lm_head.weight", "BF16", &[248144, 2048]),
            t("model.vision_tower.embeddings.position_embedding.weight", "BF16", &[4900, 1152]),
            t("model.vision_tower.embeddings.patch_embedding.weight", "BF16", &[1152, 3, 14, 14]),
            t("gpt_neox.embed_in.weight", "BF16", &[512, 256]),
            t("embed_out.weight", "BF16", &[512, 256]),
        ];
        let dir = checkpoint("heads", r#"{"model_type":"mixed"}"#, &ts);
        let inv = inventory(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let heads: Vec<(&str, usize, usize)> = inv
            .units
            .iter()
            .flat_map(|u| u.linears())
            .filter(|l| l.role == "head")
            .map(|l| (l.key.as_str(), l.inputs, l.outputs))
            .collect();
        assert_eq!(heads, [("embed_out", 256, 512), ("lm_head", 2048, 248192), ("model.llm.unembed", 2304, 201088)]);
        assert_eq!(inv.padded["model.llm.unembed"], Padding { rows: 201024, padded_rows: 201088 });
        assert_eq!(inv.padded["lm_head"], Padding { rows: 248144, padded_rows: 248192 });
        assert!(!inv.padded.contains_key("embed_out"));
        let embeds: Vec<&str> = inv.stored.iter().filter(|k| k.role == "embed").map(|k| k.name.as_str()).collect();
        assert_eq!(
            embeds,
            [
                "gpt_neox.embed_in.weight",
                "model.language_model.embed_tokens.weight",
                "model.llm.embed.weight",
                "model.vision_tower.embeddings.position_embedding.weight"
            ]
        );
        assert!(inv.stored.iter().any(|k| k.name.ends_with("patch_embedding.weight")));
        assert!(inv.unassigned.is_empty(), "{:?}", inv.unassigned);
    }

    #[test]
    fn nvfp4_and_mxfp8_stacked_experts_are_routed_units_with_their_format() {
        let (e, i, h) = (4usize, 256usize, 256usize);
        let mut ts = vec![];
        let p0 = "model.llm.layers.0.mlp.experts";
        for (w, rows, cols) in [("w13_weight", 2 * i, h), ("w2_weight", h, i)] {
            ts.push(t(&format!("{p0}.{w}"), "U8", &[e, rows, cols / 2]));
            ts.push(t(&format!("{p0}.{w}_scale"), "F8_E4M3", &[e, rows, cols / 16]));
            ts.push(t(&format!("{p0}.{w}_amax"), "F32", &[e]));
            ts.push(t(&format!("{p0}.{w}_outer_scale_denominator"), "F32", &[1]));
        }
        let p1 = "model.llm.layers.1.mlp.experts";
        for (w, rows, cols) in [("w13_weight", 2 * i, h), ("w2_weight", h, i)] {
            ts.push(t(&format!("{p1}.{w}"), "F8_E4M3", &[e, rows, cols]));
            ts.push(t(&format!("{p1}.{w}_scale"), "U8", &[e, rows, cols / 32]));
        }
        let dir = checkpoint("lowp", r#"{"model_type":"inkling2_loop"}"#, &ts);
        let inv = inventory(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(inv.unassigned.is_empty(), "{:?}", inv.unassigned);
        let routed: Vec<&Unit> = inv.units.iter().filter(|u| matches!(u, Unit::Routed { .. })).collect();
        assert_eq!(routed.len(), 2);
        let Unit::Routed { experts, .. } = routed[0] else { unreachable!() };
        assert_eq!((experts.len(), experts[0][0].inputs, experts[0][0].outputs, experts[0][2].inputs), (4, h, i, i));
        let g = &inv.sources["model.llm.layers.0.mlp.experts.1.gate_proj"];
        assert_eq!((g.format.as_str(), g.rows, g.part.as_deref()), ("nvfp4", (0, 2 * i), Some("gate")));
        let d = &inv.sources["model.llm.layers.1.mlp.experts.3.down_proj"];
        assert_eq!((d.format.as_str(), d.rows, d.part.as_deref()), ("mxfp8", (0, h), None));
        assert!(inv.stored.iter().any(|k| k.name.ends_with("w13_weight_amax")));
    }

    /// MiniCPM-V-4.7's real tensor list (`testdata/minicpmv4_7/source_tensors.tsv`, shapes as published), as a sparse checkpoint.
    #[test]
    fn the_minicpm_checkpoint_inventories_into_its_known_units() {
        let tsv = include_str!("../../../testdata/minicpmv4_7/source_tensors.tsv");
        let mut ts = vec![];
        for line in tsv.lines().filter(|l| !l.starts_with('#') && l.contains('\t')) {
            let c: Vec<&str> = line.split('\t').collect();
            let shape: Vec<usize> = c[2].split(',').map(|x| x.parse().unwrap()).collect();
            let dtype: &'static str = if c[1] == "BF16" {
                "BF16"
            } else if c[1] == "F32" {
                "F32"
            } else {
                "F16"
            };
            let layers: Vec<usize> = if c[3] == "-" {
                vec![usize::MAX]
            } else {
                c[3].split(',')
                    .flat_map(|r| {
                        let (a, b) = r.split_once('-').unwrap_or((r, r));
                        a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap()
                    })
                    .collect()
            };
            for l in layers {
                ts.push((c[0].replace("{L}", &l.to_string()), dtype, shape.clone()));
            }
        }
        let config =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/minicpmv4_7/config.json"))
                .unwrap();
        let dir = checkpoint("minicpm", &config, &ts);
        let inv = inventory(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(inv.tensors, ts.len());
        let count = |f: &dyn Fn(&Unit) -> bool| inv.units.iter().filter(|u| f(u)).count();
        assert_eq!(count(&|u| matches!(u, Unit::Routed { experts, .. } if experts.len() == 256)), 40, "routed MLP per layer");
        assert_eq!(count(&|u| matches!(u, Unit::Gated { gate, .. } if gate.role == "shared_expert")), 40);
        let text = |u: &Unit| u.linears().iter().all(|l| l.key.starts_with("model.language_model"));
        assert_eq!(count(&|u| text(u) && matches!(u, Unit::LinearGroup { name, .. } if name.ends_with("linear_attn.input"))), 30);
        assert_eq!(count(&|u| text(u) && matches!(u, Unit::LinearGroup { name, .. } if name.ends_with("self_attn.input"))), 10);
        assert!(inv.units.iter().flat_map(|u| u.linears()).any(|l| l.role == "vision"));
        assert!(inv.stored.iter().any(|k| k.role == "router"));
        assert!(inv.unassigned.iter().all(|k| !k.name.starts_with("model.language_model")), "{:?}", inv.unassigned);
        let out = inv.to_json();
        assert_eq!(out["schema"], SCHEMA);
        assert_eq!(
            out["units"][0]["kind"].as_str().map(|k| ["linear_group", "gated_mlp", "routed_mlp"].contains(&k)),
            Some(true)
        );
    }
}
