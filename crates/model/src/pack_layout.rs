//! A family's pack layout as data: every tensor a pack of one model holds, with its role, its kind (an EXL3 linear, or a tensor
//! stored as it is) and its shape and dtype, plus the prefixes under which nothing may exist. The family declares it once from the
//! model's `config.json` ([`crate::family::ModelFamily::pack_layout`]), and both sides read the same declaration:
//!
//! - the loader's closed-world check ([`PackLayout::check`]): a pack whose tensors disagree with the layout is refused by naming
//!   the tensor, before a byte is read, and a tensor the layout does not claim is an error too;
//! - the quantizer's pack writer, through `rexl3-serve --pack-layout --model DIR` ([`PackLayout::to_json`], schema [`SCHEMA`]),
//!   which reads a source checkpoint's config as well as a pack's (no `quantization_config` is needed to declare a layout).
//!
//! An EXL3 linear `k -> n` is four tensors: `<name>.trellis` (I16, `[k / 16, n / 16, 16 x bits]`, a whole width of 1 to 8 bits),
//! `<name>.suh` (F16, `[k]`), `<name>.svh` (F16, `[n]`) and the scalar `<name>.mul1` codebook marker (I32). A stored tensor names
//! the dtypes the loader accepts and the one a writer writes.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// A pack's tensors by name: dtype (safetensors spelling) and shape. The same map the inventory tables expand to.
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

/// The schema name of the exported document.
pub const SCHEMA: &str = "rexl3.pack-layout.v1";
/// The tensors of one EXL3 linear, by suffix.
pub const EXL3_PARTS: [&str; 4] = ["trellis", "suh", "svh", "mul1"];
/// The whole widths a trellis may store.
pub const EXL3_BITS: std::ops::RangeInclusive<usize> = 1..=8;
/// The multiple a [`Rule::PaddedExl3OrStored`] linear's EXL3 form pads both of its dimensions to.
pub const PAD: usize = 128;

/// The dtypes a stored tensor may have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// Exactly this dtype.
    Exactly(&'static str),
    /// F16, or also BF16 where the loader widens either; a refusal names F16.
    Half { allow_bf16: bool },
    /// Any floating-point dtype (BF16, F16 or F32): the loader widens whichever it finds.
    Float,
    /// BF16 or F16, written BF16 (a tensor the checkpoint ships in BF16 and the loader also takes in F16); a refusal names F16, as
    /// [`Dtype::Half`]'s does.
    Bf16OrF16,
    /// F32 or BF16, written F32 (a tensor computed in fp32 that a pack may keep in the checkpoint's BF16 and widen on load).
    F32OrBf16,
}

impl Dtype {
    pub fn accepts(&self, d: &str) -> bool {
        match self {
            Dtype::Exactly(x) => d == *x,
            Dtype::Half { allow_bf16 } => d == "F16" || (*allow_bf16 && d == "BF16"),
            Dtype::Float => matches!(d, "BF16" | "F16" | "F32"),
            Dtype::Bf16OrF16 => matches!(d, "BF16" | "F16"),
            Dtype::F32OrBf16 => matches!(d, "F32" | "BF16"),
        }
    }

    /// Every dtype accepted, the one a writer writes first.
    pub fn accepted(&self) -> Vec<&'static str> {
        match self {
            Dtype::Exactly(x) => vec![x],
            Dtype::Half { allow_bf16: false } => vec!["F16"],
            Dtype::Half { allow_bf16: true } => vec!["F16", "BF16"],
            Dtype::Float => vec!["BF16", "F16", "F32"],
            Dtype::Bf16OrF16 => vec!["BF16", "F16"],
            Dtype::F32OrBf16 => vec!["F32", "BF16"],
        }
    }

    /// What a writer writes: a fixed dtype, or `None` for "the source's own" (any floating-point dtype loads).
    pub fn write(&self) -> Option<&'static str> {
        match self {
            Dtype::Exactly(x) => Some(x),
            Dtype::Half { .. } => Some("F16"),
            Dtype::Float => None,
            Dtype::Bf16OrF16 => Some("BF16"),
            Dtype::F32OrBf16 => Some("F32"),
        }
    }

    fn needs(&self) -> String {
        match self {
            Dtype::Exactly(x) => x.to_string(),
            Dtype::Half { .. } | Dtype::Bf16OrF16 => "F16".into(),
            Dtype::Float => "a floating-point tensor".into(),
            Dtype::F32OrBf16 => "F32 or BF16".into(),
        }
    }
}

/// One rule of a layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rule {
    /// An EXL3 linear `k -> n` (both multiples of 16; the trellis' depth is the width). `note` is appended to a trellis shape
    /// refusal; `source_rows` is the output rows of the source weight when `n` is zero-padded beyond them.
    Exl3 { name: String, k: usize, n: usize, note: Option<String>, source_rows: Option<usize> },
    /// A tensor stored as it is: one of `dtype`, exactly `shape`.
    Stored { name: String, dtype: Dtype, shape: Vec<usize> },
    /// A linear `k -> n` that is either an EXL3 linear or the checkpoint's `<name>.weight` (`[n, k]`, floating point).
    Exl3OrStored { name: String, k: usize, n: usize },
    /// A linear `k -> n` with a bias: either the checkpoint's `<name>.weight` (`[n, k]`) and `<name>.bias` (`[n]`), both
    /// [`Dtype::Bf16OrF16`], or an EXL3 linear whose two dimensions are Hadamard-padded to multiples of [`PAD`] beside a BF16 or F16
    /// bias of `[n]` or the padded `[n']`. A writer writes the stored form.
    PaddedExl3OrStored { name: String, k: usize, n: usize },
    /// A table of packed rows in `shards` tensors `<prefix><i>.trellis` (I16, `[rows, 1 + row_dim x bits / 16]`): each row is an
    /// fp16 scale and `row_dim` codes of one whole width, the same width in every shard. Not EXL3 linears: no scales, no marker.
    PackedRows { prefix: String, shards: usize, rows: usize, row_dim: usize },
    /// Nothing may exist under `prefix`; the first three such tensors are refused with `why`.
    Absent { prefix: String, why: String },
    /// Every tensor under `prefix` is claimed whatever it is (parts the family carries but does not bind).
    ClaimPrefix { prefix: String },
}

/// A rule and the role of what it declares (the capability export's role names: `attention`, `expert`, `shared_expert`, `router`,
/// `head`, `embed`, `norm`, `vision`, `mlp`, `mtp`, `ngram`, `residual`; empty for the absence and claim rules).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub role: &'static str,
    pub rule: Rule,
}

/// A family's layout of one model's pack, in declaration order (the order the check reports in).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackLayout {
    pub family: &'static str,
    /// How a refusal names the recipe: "`<n>`: not part of the `<recipe>` recipe".
    pub recipe: &'static str,
    pub entries: Vec<Entry>,
    /// Unclaimed tensors under these prefixes are not reported as outside the recipe (an absence rule may still refuse them).
    pub stray_exempt: Vec<String>,
    /// Whether more than five unclaimed tensors end in a count line ("... and N more tensors outside the recipe").
    pub stray_summary: bool,
}

/// How many unclaimed tensors a refusal names.
const STRAYS_NAMED: usize = 5;
/// How many tensors under an absent prefix a refusal names.
const ABSENT_NAMED: usize = 3;

struct Ck<'a> {
    t: &'a Tensors,
    errors: Vec<String>,
    claimed: BTreeSet<String>,
}

impl Ck<'_> {
    fn stored(&mut self, name: &str, dtype: &Dtype, shape: &[usize]) {
        self.claimed.insert(name.to_string());
        match self.t.get(name) {
            None => self.errors.push(format!("{name}: missing")),
            Some((d, _)) if !dtype.accepts(d) => {
                self.errors.push(format!("{name}: dtype {d}, the recipe needs {}", dtype.needs()))
            }
            Some((_, s)) if s != shape => self.errors.push(format!("{name}: shape {s:?}, the recipe needs {shape:?}")),
            Some(_) => {}
        }
    }

    fn exl3(&mut self, name: &str, k: usize, n: usize, note: Option<&str>) {
        for suffix in EXL3_PARTS {
            self.claimed.insert(format!("{name}.{suffix}"));
        }
        let Some((dtype, tr)) = self.t.get(&format!("{name}.trellis")) else {
            return self.errors.push(format!("{name}: missing EXL3 linear"));
        };
        if tr.len() != 3 || (tr[0] * 16, tr[1] * 16) != (k, n) || tr[2] % 16 != 0 || !EXL3_BITS.contains(&(tr[2] / 16)) {
            let note = note.unwrap_or("");
            self.errors.push(format!("{name}.trellis: shape {tr:?}, the recipe needs [{}, {}, 16 x bits]{note}", k / 16, n / 16));
        } else if dtype != "I16" {
            self.errors.push(format!("{name}.trellis: dtype {dtype}, the recipe needs I16"));
        }
        self.stored(&format!("{name}.suh"), &Dtype::Exactly("F16"), &[k]);
        self.stored(&format!("{name}.svh"), &Dtype::Exactly("F16"), &[n]);
        match self.t.get(&format!("{name}.mul1")) {
            None => self.errors.push(format!("{name}.mul1: missing (the codebook marker)")),
            Some((d, s)) if d != "I32" || !s.is_empty() => {
                self.errors.push(format!("{name}.mul1: dtype {d} shape {s:?}, the marker is a scalar I32"))
            }
            Some(_) => {}
        }
    }

    fn padded_linear(&mut self, name: &str, k: usize, n: usize) {
        let (weight, bias) = (format!("{name}.weight"), format!("{name}.bias"));
        if !self.t.contains_key(&format!("{name}.trellis")) {
            self.stored(&weight, &Dtype::Bf16OrF16, &[n, k]);
            return self.stored(&bias, &Dtype::Bf16OrF16, &[n]);
        }
        let n_pad = n.div_ceil(PAD) * PAD;
        self.exl3(name, k.div_ceil(PAD) * PAD, n_pad, None);
        self.claimed.insert(bias.clone());
        match self.t.get(&bias) {
            None => self.errors.push(format!("{bias}: missing")),
            Some((d, _)) if !Dtype::Bf16OrF16.accepts(d) => {
                self.errors.push(format!("{bias}: dtype {d}, the recipe needs F16 or BF16"))
            }
            Some((_, s)) if s.as_slice() != [n] && s.as_slice() != [n_pad] => {
                self.errors.push(format!("{bias}: shape {s:?}, the recipe needs [{n}] or [{n_pad}]"))
            }
            Some(_) => {}
        }
    }

    fn packed_rows(&mut self, prefix: &str, shards: usize, rows: usize, row_dim: usize) {
        let mut width = None;
        for i in 0..shards {
            let name = format!("{prefix}{i}.trellis");
            self.claimed.insert(name.clone());
            let Some((dtype, s)) = self.t.get(&name) else {
                self.errors.push(format!("{name}: missing (shard {i} of {shards} of the packed table)"));
                continue;
            };
            let bits = match s.as_slice() {
                [r, w] if *r == rows => EXL3_BITS.clone().find(|b| 1 + row_dim * b / 16 == *w),
                _ => None,
            };
            if bits.is_none() {
                self.errors.push(format!("{name}: shape {s:?}, the recipe needs [{rows}, 1 + {row_dim} x bits / 16]"));
            } else if dtype != "I16" {
                self.errors.push(format!("{name}: dtype {dtype}, the recipe needs I16"));
            } else if *width.get_or_insert(bits) != bits {
                self.errors.push(format!("{name}: rows of {} words, the table's other shards have another width", s[1]));
            }
        }
        self.absent(&format!("{prefix}{shards}."), "the table has fewer shards");
    }

    fn absent(&mut self, prefix: &str, why: &str) {
        for (n, _) in self.t.range(prefix.to_string()..).take_while(|(n, _)| n.starts_with(prefix)).take(ABSENT_NAMED) {
            self.errors.push(format!("{n}: present, but {why}"));
        }
    }
}

impl PackLayout {
    /// What a pack holding `tensors` lacks, holds in the wrong shape or dtype, or holds beyond the layout, and the names the layout
    /// claimed (every tensor of every EXL3 linear, the stored tensors, the claimed prefixes' tensors): a claimed name that exists is
    /// a slot of the weight map, and no other name is. Every error names the tensor; empty when the pack agrees.
    pub fn check(&self, tensors: &Tensors) -> (Vec<String>, BTreeSet<String>) {
        let mut ck = Ck { t: tensors, errors: Vec::new(), claimed: BTreeSet::new() };
        for e in &self.entries {
            match &e.rule {
                Rule::Exl3 { name, k, n, note, .. } => ck.exl3(name, *k, *n, note.as_deref()),
                Rule::Stored { name, dtype, shape } => ck.stored(name, dtype, shape),
                Rule::Exl3OrStored { name, k, n } => {
                    if tensors.contains_key(&format!("{name}.trellis")) {
                        ck.exl3(name, *k, *n, None);
                    } else {
                        ck.stored(&format!("{name}.weight"), &Dtype::Float, &[*n, *k]);
                    }
                }
                Rule::PaddedExl3OrStored { name, k, n } => ck.padded_linear(name, *k, *n),
                Rule::PackedRows { prefix, shards, rows, row_dim } => ck.packed_rows(prefix, *shards, *rows, *row_dim),
                Rule::Absent { prefix, why } => ck.absent(prefix, why),
                Rule::ClaimPrefix { prefix } => {
                    for name in tensors.keys().filter(|n| n.starts_with(prefix.as_str())) {
                        ck.claimed.insert(name.clone());
                    }
                }
            }
        }
        // closed world: whatever the layout did not claim is wrong, whatever its name
        let mut errors = ck.errors;
        let stray: Vec<&String> = tensors
            .keys()
            .filter(|n| !ck.claimed.contains(*n) && !self.stray_exempt.iter().any(|p| n.starts_with(p.as_str())))
            .collect();
        for n in stray.iter().take(STRAYS_NAMED) {
            if errors.iter().any(|e| e.starts_with(&format!("{n}:"))) {
                continue;
            }
            errors.push(format!("{n}: not part of the {} recipe", self.recipe));
        }
        if self.stray_summary && stray.len() > STRAYS_NAMED {
            errors.push(format!("... and {} more tensors outside the recipe", stray.len() - STRAYS_NAMED));
        }
        (errors, ck.claimed)
    }

    /// The tensors a pack written to this layout holds, with every EXL3 linear at `bits` and every stored tensor in the dtype a
    /// writer writes (the first accepted). An [`Rule::Exl3OrStored`] linear is written as EXL3, a [`Rule::PaddedExl3OrStored`] one
    /// as its stored weight and bias; a claimed prefix adds nothing.
    pub fn tensors_at(&self, bits: usize) -> Tensors {
        let mut t = Tensors::new();
        let exl3 = |t: &mut Tensors, name: &str, k: usize, n: usize| {
            t.insert(format!("{name}.trellis"), ("I16".into(), vec![k / 16, n / 16, 16 * bits]));
            t.insert(format!("{name}.suh"), ("F16".into(), vec![k]));
            t.insert(format!("{name}.svh"), ("F16".into(), vec![n]));
            t.insert(format!("{name}.mul1"), ("I32".into(), vec![]));
        };
        for e in &self.entries {
            match &e.rule {
                Rule::Exl3 { name, k, n, .. } | Rule::Exl3OrStored { name, k, n } => exl3(&mut t, name, *k, *n),
                Rule::Stored { name, dtype, shape } => {
                    t.insert(name.clone(), (dtype.accepted()[0].to_string(), shape.clone()));
                }
                Rule::PaddedExl3OrStored { name, k, n } => {
                    let d = Dtype::Bf16OrF16.accepted()[0].to_string();
                    t.insert(format!("{name}.weight"), (d.clone(), vec![*n, *k]));
                    t.insert(format!("{name}.bias"), (d, vec![*n]));
                }
                Rule::PackedRows { prefix, shards, rows, row_dim } => {
                    for i in 0..*shards {
                        t.insert(format!("{prefix}{i}.trellis"), ("I16".into(), vec![*rows, 1 + row_dim * bits / 16]));
                    }
                }
                Rule::Absent { .. } | Rule::ClaimPrefix { .. } => {}
            }
        }
        t
    }

    /// The EXL3 linears and the stored tensors, counted (a [`Rule::PaddedExl3OrStored`] linear as the two tensors a writer writes, a
    /// [`Rule::PackedRows`] table as one stored tensor a shard).
    pub fn counts(&self) -> (usize, usize) {
        let exl3 = self.entries.iter().filter(|e| matches!(e.rule, Rule::Exl3 { .. } | Rule::Exl3OrStored { .. })).count();
        let stored = self
            .entries
            .iter()
            .map(|e| match e.rule {
                Rule::Stored { .. } => 1,
                Rule::PaddedExl3OrStored { .. } => 2,
                Rule::PackedRows { shards, .. } => shards,
                _ => 0,
            })
            .sum();
        (exl3, stored)
    }

    fn body_json(&self) -> Value {
        let mut tensors = Vec::new();
        let mut absent = Vec::new();
        let mut claimed = Vec::new();
        for e in &self.entries {
            match &e.rule {
                Rule::Exl3 { name, k, n, source_rows, .. } => {
                    let mut v = json!({"name": name, "kind": "exl3", "role": e.role, "k": k, "n": n});
                    if let Some(r) = source_rows {
                        v["source_rows"] = json!(r);
                    }
                    tensors.push(v);
                }
                Rule::Stored { name, dtype, shape } => tensors.push(json!({
                    "name": name, "kind": "stored", "role": e.role, "shape": shape, "dtypes": dtype.accepted(), "write": dtype.write(),
                })),
                Rule::Exl3OrStored { name, k, n } => {
                    tensors.push(json!({"name": name, "kind": "exl3_or_stored", "role": e.role, "k": k, "n": n}))
                }
                Rule::PaddedExl3OrStored { name, k, n } => {
                    // the stored form a writer writes, and on the weight the padded EXL3 form the loader also takes
                    let (dtypes, write) = (Dtype::Bf16OrF16.accepted(), Dtype::Bf16OrF16.write());
                    tensors.push(json!({
                        "name": format!("{name}.weight"), "kind": "stored", "role": e.role, "shape": [n, k], "dtypes": dtypes,
                        "write": write, "or_exl3": {"k": k.div_ceil(PAD) * PAD, "n": n.div_ceil(PAD) * PAD},
                    }));
                    tensors.push(json!({
                        "name": format!("{name}.bias"), "kind": "stored", "role": e.role, "shape": [n], "dtypes": dtypes, "write": write,
                    }));
                }
                Rule::PackedRows { prefix, shards, rows, row_dim } => tensors.push(json!({
                    "name": prefix, "kind": "packed_rows", "role": e.role, "shards": shards, "rows": rows, "row_dim": row_dim,
                    "dtype": "I16", "shape": "[rows, 1 + row_dim x bits / 16]", "tensor": "<name><shard>.trellis",
                })),
                Rule::Absent { prefix, why } => absent.push(json!({"prefix": prefix, "why": why})),
                Rule::ClaimPrefix { prefix } => claimed.push(json!(prefix)),
            }
        }
        let (n_exl3, n_stored) = self.counts();
        json!({
            "schema": SCHEMA,
            "family": self.family,
            "recipe": self.recipe,
            "exl3": {
                "parts": EXL3_PARTS,
                "trellis": {"dtype": "I16", "shape": "[k / 16, n / 16, 16 x bits]", "bits": EXL3_BITS.collect::<Vec<_>>()},
                "scales_dtype": "F16",
                "codebook": "mul1",
            },
            "tensors": tensors,
            "absent": absent,
            "claimed_prefixes": claimed,
            "closed_world": {"stray_exempt": self.stray_exempt},
            "counts": {"exl3": n_exl3, "stored": n_stored, "pack_tensors": 4 * n_exl3 + n_stored},
        })
    }

    /// `sha256:<hex>` over the canonical JSON of the layout (object keys sorted, arrays in declaration order).
    pub fn sha256(&self) -> String {
        let text = serde_json::to_string(&canonical(&self.body_json())).expect("a JSON value serializes");
        format!("sha256:{:x}", Sha256::digest(text.as_bytes()))
    }

    /// The exported document: the layout and its [`PackLayout::sha256`].
    pub fn to_json(&self) -> Value {
        let mut v = canonical(&self.body_json());
        v["sha256"] = json!(self.sha256());
        canonical(&v)
    }
}

/// The layout of the model in `dir` (a pack, or a source checkpoint: its `config.json`, or for the Mistral layout with none its
/// `params.json`), from the family that claims it. Unlike the serving probe this needs no `quantization_config`, so the quantizer can
/// read the layout of the pack it is about to write. Refused by name when no family claims the model or the family declares no
/// layout yet.
pub fn for_model(dir: &std::path::Path) -> Result<PackLayout, String> {
    let path = dir.join("config.json");
    let registry = crate::family::Registry::global();
    let family = if path.exists() || !dir.join(crate::family::PARAMS_FILE).exists() {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        // The MiniCPM5 DSpark draft is a stand-alone `Qwen3DSparkModel` checkpoint, not a target-family pack. Recognize its
        // flat config before family detection (no target family claims the draft architecture) and export its own layout.
        let is_minicpm5_dspark = root["architectures"][0].as_str() == Some("Qwen3DSparkModel")
            && root["num_target_layers"].as_u64() == Some(28)
            && root["projector_type"].as_str() == Some("dspark");
        if is_minicpm5_dspark {
            return crate::families::minicpm5_moe::dspark::DSparkConfig::from_json(&root)
                .map(|dc| crate::families::minicpm5_moe::inventory::draft_layout(&dc))
                .map_err(|e| format!("{}: {e}", dir.display()));
        }
        registry.detect(&root)
    } else {
        registry.detect_params(dir)
    }
    .map_err(|e| format!("{}: {e}", dir.display()))?;
    match family.pack_layout_of_dir(dir) {
        Some(r) => r.map_err(|e| format!("{}: {e}", dir.display())),
        None => Err(format!("{}: family `{}` declares no pack layout yet", dir.display(), family.id())),
    }
}

/// A JSON value with every object's keys sorted.
fn canonical(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for k in keys {
                out.insert(k.clone(), canonical(&m[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        v => v.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> PackLayout {
        PackLayout {
            family: "toy",
            recipe: "toy",
            entries: vec![
                Entry {
                    role: "head",
                    rule: Rule::Exl3 { name: "lm_head".into(), k: 128, n: 256, note: None, source_rows: Some(250) },
                },
                Entry {
                    role: "norm",
                    rule: Rule::Stored { name: "norm.weight".into(), dtype: Dtype::Exactly("BF16"), shape: vec![128] },
                },
                Entry {
                    role: "router",
                    rule: Rule::Stored {
                        name: "gate.weight".into(),
                        dtype: Dtype::Half { allow_bf16: false },
                        shape: vec![4, 128],
                    },
                },
                Entry { role: "mlp", rule: Rule::Exl3OrStored { name: "fc".into(), k: 128, n: 128 } },
                Entry { role: "", rule: Rule::Absent { prefix: "mtp.".into(), why: "no MTP".into() } },
                Entry { role: "", rule: Rule::ClaimPrefix { prefix: "extra.".into() } },
            ],
            stray_exempt: vec![],
            stray_summary: true,
        }
    }

    #[test]
    fn a_pack_written_to_the_layout_passes_its_check_at_every_width() {
        let l = toy();
        for bits in EXL3_BITS {
            let t = l.tensors_at(bits);
            let (e, claimed) = l.check(&t);
            assert!(e.is_empty(), "{bits}: {e:?}");
            assert_eq!(claimed, t.keys().cloned().collect::<BTreeSet<_>>());
        }
        assert_eq!(l.counts(), (2, 2));
        // 0 and 9 bits are not widths the format stores
        for bits in [0, 9] {
            assert!(l.check(&l.tensors_at(bits)).0[0].contains("lm_head.trellis: shape"), "{bits}");
        }
    }

    #[test]
    fn the_either_rule_takes_the_stored_weight_and_the_claim_rule_takes_anything() {
        let l = toy();
        let mut t = l.tensors_at(4);
        for p in EXL3_PARTS {
            t.remove(&format!("fc.{p}"));
        }
        t.insert("fc.weight".into(), ("F32".into(), vec![128, 128]));
        t.insert("extra.whatever".into(), ("U8".into(), vec![3]));
        assert!(l.check(&t).0.is_empty());
        t.insert("fc.weight".into(), ("I8".into(), vec![128, 128]));
        assert_eq!(l.check(&t).0, ["fc.weight: dtype I8, the recipe needs a floating-point tensor"]);
    }

    #[test]
    fn the_document_names_every_tensor_with_its_role_and_hashes_stably() {
        let v = toy().to_json();
        assert_eq!(v["schema"], SCHEMA);
        assert_eq!(
            v["tensors"][0],
            json!({"name": "lm_head", "kind": "exl3", "role": "head", "k": 128, "n": 256, "source_rows": 250})
        );
        assert_eq!(v["tensors"][2]["dtypes"], json!(["F16"]));
        assert_eq!(v["tensors"][2]["write"], "F16");
        assert_eq!(v["absent"], json!([{"prefix": "mtp.", "why": "no MTP"}]));
        assert_eq!(v["claimed_prefixes"], json!(["extra."]));
        assert_eq!(v["counts"], json!({"exl3": 2, "stored": 2, "pack_tensors": 10}));
        assert_eq!(v["sha256"], json!(toy().sha256()));
        let mut other = toy();
        other.entries.pop();
        assert_ne!(other.sha256(), toy().sha256());
    }

    #[test]
    fn a_padded_linear_is_written_stored_and_also_taken_as_a_padded_exl3_linear() {
        let l = PackLayout {
            family: "toy",
            recipe: "toy",
            entries: vec![Entry { role: "vision", rule: Rule::PaddedExl3OrStored { name: "v.fc".into(), k: 72, n: 200 } }],
            stray_exempt: vec![],
            stray_summary: false,
        };
        let t = l.tensors_at(8);
        assert_eq!(t["v.fc.weight"], ("BF16".to_string(), vec![200, 72]));
        assert_eq!(t["v.fc.bias"], ("BF16".to_string(), vec![200]));
        assert_eq!(l.counts(), (0, 2));
        assert!(l.check(&t).0.is_empty());
        let mut f16 = t.clone();
        f16.get_mut("v.fc.weight").unwrap().0 = "F16".into();
        assert!(l.check(&f16).0.is_empty());
        f16.get_mut("v.fc.weight").unwrap().0 = "F32".into();
        assert_eq!(l.check(&f16).0, ["v.fc.weight: dtype F32, the recipe needs F16"]);
        // the EXL3 form: both dimensions padded to 128, the bias at either width
        let mut q = Tensors::new();
        q.insert("v.fc.trellis".into(), ("I16".into(), vec![8, 16, 128]));
        q.insert("v.fc.suh".into(), ("F16".into(), vec![128]));
        q.insert("v.fc.svh".into(), ("F16".into(), vec![256]));
        q.insert("v.fc.mul1".into(), ("I32".into(), vec![]));
        q.insert("v.fc.bias".into(), ("F16".into(), vec![256]));
        let (e, claimed) = l.check(&q);
        assert!(e.is_empty(), "{e:?}");
        assert_eq!(claimed, q.keys().cloned().collect::<BTreeSet<_>>());
        q.insert("v.fc.bias".into(), ("BF16".into(), vec![200]));
        assert!(l.check(&q).0.is_empty());
        q.insert("v.fc.bias".into(), ("BF16".into(), vec![128]));
        assert_eq!(l.check(&q).0, ["v.fc.bias: shape [128], the recipe needs [200] or [256]"]);
        q.insert("v.fc.trellis".into(), ("I16".into(), vec![5, 13, 128]));
        assert!(l.check(&q).0[0].starts_with("v.fc.trellis: shape [5, 13, 128], the recipe needs [8, 16, 16 x bits]"));
        // the document lists the stored form a writer writes, with the padded form on the weight
        let v = l.to_json();
        assert_eq!(
            v["tensors"],
            json!([
                {"name": "v.fc.weight", "kind": "stored", "role": "vision", "shape": [200, 72], "dtypes": ["BF16", "F16"],
                 "write": "BF16", "or_exl3": {"k": 128, "n": 256}},
                {"name": "v.fc.bias", "kind": "stored", "role": "vision", "shape": [200], "dtypes": ["BF16", "F16"], "write": "BF16"},
            ])
        );
        assert_eq!(v["counts"], json!({"exl3": 0, "stored": 2, "pack_tensors": 2}));
    }

    fn dir_with(tag: &str, config: &Value) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-pack-layout-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        dir
    }

    fn testdata_config(name: &str) -> Value {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata").join(name).join("config.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    #[test]
    fn a_source_checkpoints_config_gets_its_familys_layout_without_a_quantization_config() {
        let mut cfg = testdata_config("minicpmv4_7");
        cfg.as_object_mut().unwrap().remove("quantization_config");
        let dir = dir_with("source", &cfg);
        let l = for_model(&dir).unwrap();
        // 30 GDN layers of 774 linears, 10 attention layers of 775, the head; 30 x 10 + 10 x 6 + 2 stored text tensors, 459 tower ones
        assert_eq!((l.family, l.counts()), ("minicpmv4_7", (30 * 774 + 10 * 775 + 1, 30 * 10 + 10 * 6 + 2 + 459)));
        assert_eq!(4 * l.counts().0 + l.counts().1, 124_705);
        // a family without a declaration says so, and a config the kernels do not implement is refused by name
        let glm = dir_with("glm", &testdata_config("glm53"));
        assert!(for_model(&glm).unwrap_err().contains("declares no pack layout yet"));
        cfg["text_config"]["hidden_size"] = json!(1024);
        let bad = dir_with("bad", &cfg);
        assert!(for_model(&bad).unwrap_err().contains("the kernels implement"), "{}", for_model(&bad).unwrap_err());
        for d in [dir, glm, bad] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn the_layout_is_not_part_of_the_capability_identity() {
        // a validation receipt binds the family's capability hash (`capabilities::Capabilities::sha256`); declaring the layout leaves
        // it where it was on main at ebffa312, so a receipt made before this change still names the same family description
        assert_eq!(
            crate::capabilities::family("minicpmv4_7").unwrap().sha256(),
            "sha256:7d7bed1d76896ba9a89a69c61acc315114d8525ee3a0b7f253dd2d86e9abcc16"
        );
    }
}
