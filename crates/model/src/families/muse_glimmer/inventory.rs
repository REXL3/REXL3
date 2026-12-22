//! The tensors of a Muse-Glimmer-1.5-30B EXL3 pack, checked against the pack's own safetensors headers before a byte of weight
//! is read.
//!
//! The **main shards** (one file, or the several an index names: see [`read_main`]) hold the whole text trunk and the LM head:
//!
//! * `210` plain BF16 tensors: the embedding `model.language_model.embed_tokens.weight` (`[202048, 6656]`, first in the first
//!   shard at byte 0), the final norm `model.language_model.norm.weight` (`[6656]`), and the four sandwich norms of every one of
//!   the 52 layers (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`,
//!   each `[6656]`);
//! * `417` EXL3 quantised linear groups: `8` a layer (`self_attn.{q,k,v,gate,o}_proj`, `mlp.{gate,up,down}_proj`) for 52 layers
//!   plus `lm_head` (`[k=6656, n=202112]`: the real 202,048 rows plus 64 dead rows, a multiple of 128).
//!
//! Every EXL3 group is four tensors: `.trellis` (`I16` `[k/16, n/16, 8 x twice]`, `twice` in [`Bits::ALL_TWICE`]: all eleven
//! widths `{1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}` are valid), `.suh` (`F16` `[k]`), `.svh` (`F16` `[n]`) and `.mul1` (an `I32`
//! scalar; its value, [`MUL1_MARKER`], is checked on the bytes by [`check_mul1_bytes`]).
//!
//! The check is closed-world: a tensor the recipe does not claim is an error, and so is a claimed tensor that is missing, of the
//! wrong dtype, or of the wrong shape. Every error names its tensor.

use super::config::{MuseGlimmerConfig, LAYERS};
use gb_exl3::Bits;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Every tensor's data starts on this byte boundary (`data_offsets[0] == 0` after the 64-byte-padded header).
pub const TENSOR_ALIGN: u64 = 64;
/// The index that maps every main tensor to the shard that holds it (`model.safetensors.index.json`).
pub const MODEL_INDEX: &str = "model.safetensors.index.json";
/// The main shard of a pack that fits one file (the fallback when there is no index).
pub const SINGLE_SHARD: &str = "model-00001-of-00001.safetensors";
/// The `.mul1` codebook marker: `0x83DCD12D`, an `I32` scalar.
pub const MUL1_MARKER: i32 = -2_082_680_531;
/// The four tensors of one EXL3 group, by suffix.
pub const GROUP_PARTS: [&str; 4] = ["trellis", "mul1", "suh", "svh"];
/// The trunk prefix of every pack name.
pub const TRUNK: &str = "model.language_model";
/// The per-layer prefix (`model.language_model.layers.{L}`).
pub const LAYERS_PREFIX: &str = "model.language_model.layers.";
/// The token embedding, BF16 `[vocab, hidden]`, first in the first shard at byte 0.
pub const EMBED_WEIGHT: &str = "model.language_model.embed_tokens.weight";
/// The final norm, BF16 `[hidden]` (raw gamma, no `+1`).
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
/// The LM-head EXL3 group prefix (padded to a multiple of 128 rows).
pub const LM_HEAD: &str = "lm_head";
/// The four plain per-layer sandwich norms, by suffix under `model.language_model.layers.{L}.`.
pub const LAYER_NORMS: [&str; 4] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
];

// ------------------------------------------------------------------------------------------------ the vision tower's tensors

/// Prefix every vision tensor of a multimodal pack starts with.
pub const VISION_PREFIX: &str = "model.vision";
/// Vision tower prefix.
pub const VISION_TOWER: &str = "model.vision_tower";
/// Vision patch embedder's linear weight (`[1536, 1176]`, BF16, no bias).
pub const VISION_PATCH_EMBED: &str = "model.vision_tower.patch_embedder.patch_embedding.weight";
/// Vision learned position table (`[1024, 1536]`, BF16).
pub const VISION_POS_TABLE: &str = "model.vision_tower.patch_embedder.position_embedding_table.weight";
/// Vision adapter's first projection (`[4096, 6144]`, BF16, no bias).
pub const VISION_ADAPTER_FC1: &str = "model.vision_adapter.fc1.weight";
/// Vision adapter's second projection (`[4096, 4096]`, BF16, no bias).
pub const VISION_ADAPTER_FC2: &str = "model.vision_adapter.fc2.weight";
/// Vision projection into the language model (`[6656, 4096]`, BF16, no bias).
pub const VISION_PROJECTION: &str = "model.vision_projection.weight";
/// BF16 tensors of a pack with vision: 50 layers x 16 + 9 globals = 809.
pub const VISION_TENSORS: usize = 2 + 2 + 50 * 16 + 2 + 2 + 1;
/// Total tensors of a multimodal pack (`1,878` text + `809` vision).
pub const MULTIMODAL_TENSOR_COUNT: usize = TENSOR_COUNT + VISION_TENSORS;

/// Whether any shard of a pack holds a vision tensor (any name under [`VISION_PREFIX`]). The closed-world inventory binds the
/// whole vision recipe only to a pack that holds at least one of its tensors: a text-only pack (1,878 tensors) stays valid.
pub fn pack_has_vision(shards: &[ShardRows]) -> bool {
    shards.iter().any(|s| s.tensors.iter().any(|t| t.name.starts_with(VISION_PREFIX)))
}

/// The vision tensors of a pack with vision: every one is BF16, by name and shape.
pub fn vision_recipe() -> Vec<Plain> {
    use super::config::{
        VISION_HEADS, VISION_HIDDEN, VISION_INTERMEDIATE, VISION_LAYERS, VISION_OUT_HIDDEN, VISION_PATCH_DIM, VISION_POS_SIDE,
        VISION_PROJECTOR_HIDDEN,
    };
    let h = VISION_HIDDEN;
    let i = VISION_INTERMEDIATE;
    let mut v = Vec::with_capacity(VISION_TENSORS);
    let mut add = |name: String, shape: &[usize]| v.push(Plain { name, dtype: "BF16", shape: shape.to_vec() });
    add(VISION_PATCH_EMBED.into(), &[h, VISION_PATCH_DIM]);
    add(VISION_POS_TABLE.into(), &[VISION_POS_SIDE * VISION_POS_SIDE, h]);
    add(format!("{VISION_TOWER}.ln_pre.weight"), &[h]);
    add(format!("{VISION_TOWER}.ln_pre.bias"), &[h]);
    for l in 0..VISION_LAYERS {
        let p = format!("{VISION_TOWER}.layers.{l}.");
        add(format!("{p}norm1.weight"), &[h]);
        add(format!("{p}norm1.bias"), &[h]);
        add(format!("{p}norm2.weight"), &[h]);
        add(format!("{p}norm2.bias"), &[h]);
        for proj in ["attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"] {
            add(format!("{p}{proj}.weight"), &[h, h]);
            add(format!("{p}{proj}.bias"), &[h]);
        }
        add(format!("{p}mlp.fc1.weight"), &[i, h]);
        add(format!("{p}mlp.fc1.bias"), &[i]);
        add(format!("{p}mlp.fc2.weight"), &[h, i]);
        add(format!("{p}mlp.fc2.bias"), &[h]);
    }
    add(format!("{VISION_TOWER}.ln_post.weight"), &[h]);
    add(format!("{VISION_TOWER}.ln_post.bias"), &[h]);
    add(VISION_ADAPTER_FC1.into(), &[VISION_PROJECTOR_HIDDEN, VISION_OUT_HIDDEN]);
    add(VISION_ADAPTER_FC2.into(), &[VISION_PROJECTOR_HIDDEN, VISION_PROJECTOR_HIDDEN]);
    add(VISION_PROJECTION.into(), &[super::config::HIDDEN, VISION_PROJECTOR_HIDDEN]);
    let _ = VISION_HEADS;
    v
}
/// The eight EXL3 linear projections of every layer, by canonical suffix (relative to `layers.{L}.`).
pub const LAYER_LINEARS: [&str; 8] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
/// Plain BF16 tensors of a pack: embed + final norm + 4 norms x 52 layers.
pub const PLAIN_TENSORS: usize = 2 + LAYERS * LAYER_NORMS.len();
/// EXL3 groups of a pack: 8 x 52 layers + lm_head.
pub const GROUPS: usize = LAYERS * LAYER_LINEARS.len() + 1;
/// Total tensors of a pack (`plain + 4 x groups`).
pub const TENSOR_COUNT: usize = PLAIN_TENSORS + 4 * GROUPS;

/// Bytes an EXL3 group's four tensors take at `twice` (the width doubled): the trellis (`k/16 x n/16 x 8 x twice` I16 words),
/// `suh` and `svh` (F16) and the I32 marker.
pub fn group_bytes(k: usize, n: usize, twice: u8) -> u64 {
    let trellis = (k / 16) as u64 * (n / 16) as u64 * 8 * twice as u64 * 2;
    trellis + 2 * k as u64 + 2 * n as u64 + 4
}

/// The `(k_in, n_out)` of a layer's linear projection `suffix` (`self_attn.q_proj`, `mlp.down_proj`, ...), or `None`.
pub fn layer_linear_shape(cfg: &MuseGlimmerConfig, suffix: &str) -> Option<(usize, usize)> {
    let (h, q, kv, i) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.intermediate);
    Some(match suffix {
        "self_attn.q_proj" | "self_attn.gate_proj" => (h, q),
        "self_attn.k_proj" | "self_attn.v_proj" => (h, kv),
        "self_attn.o_proj" => (q, h),
        "mlp.gate_proj" | "mlp.up_proj" => (h, i),
        "mlp.down_proj" => (i, h),
        _ => return None,
    })
}

// ------------------------------------------------------------------------------------------------ the pack's own headers

/// One tensor as a safetensors header states it. The offsets are relative to the shard's data section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRow {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub begin: u64,
    pub end: u64,
}

impl TensorRow {
    /// Payload bytes on disk.
    pub fn bytes(&self) -> u64 {
        self.end - self.begin
    }
}

/// One shard: its file name, the byte its data section starts at (8 + the JSON header length), and its tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardRows {
    pub file: String,
    pub data_start: u64,
    pub tensors: Vec<TensorRow>,
}

/// Parse a shard's header as [`gb_exl3::checkpoint::read_header_checked`] returns it. `header_bytes` is the JSON length (the value
/// of the length prefix), so the data section starts at `8 + header_bytes`.
pub fn rows_from_header(file: &str, header_bytes: u64, header: &BTreeMap<String, Value>) -> Result<ShardRows, String> {
    let mut tensors = Vec::with_capacity(header.len());
    for (name, v) in header {
        let dtype = v.get("dtype").and_then(Value::as_str).ok_or_else(|| format!("{file}: {name}: dtype is missing"))?;
        let shape = v
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{file}: {name}: shape is missing"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).ok_or_else(|| format!("{file}: {name}: shape holds a non-integer")))
            .collect::<Result<Vec<_>, _>>()?;
        let off = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|o| o.len() == 2)
            .ok_or_else(|| format!("{file}: {name}: data_offsets must be two integers"))?;
        let (Some(begin), Some(end)) = (off[0].as_u64(), off[1].as_u64()) else {
            return Err(format!("{file}: {name}: data_offsets holds a non-integer"));
        };
        if end < begin {
            return Err(format!("{file}: {name}: data_offsets end {end} is before its start {begin}"));
        }
        tensors.push(TensorRow { name: name.clone(), dtype: dtype.to_string(), shape, begin, end });
    }
    tensors.sort_by(|a, b| (a.begin, &a.name).cmp(&(b.begin, &b.name)));
    Ok(ShardRows { file: file.to_string(), data_start: 8 + header_bytes, tensors })
}

/// Read one shard's header from disk, with the checkpoint reader's own bounds checks.
pub fn read_shard(path: &Path) -> Result<ShardRows, String> {
    let (size, _data_len, header) =
        gb_exl3::checkpoint::read_header_checked(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("?");
    rows_from_header(file, size, &header)
}

/// Read the main shards of the pack at `dir` in shard order: the shards its index names, or [`SINGLE_SHARD`] when there is no
/// index. The index must agree with the headers: each header tensor is in the shard the index names for it, every indexed
/// tensor is present, `metadata.total_size` is the payload, and no other `model-*.safetensors` file sits beside them.
pub fn read_main(dir: &Path) -> Result<Vec<ShardRows>, String> {
    read_indexed(dir)
}

/// The shards an indexed directory holds, in shard order: the shards `model.safetensors.index.json` names, or
/// [`SINGLE_SHARD`] when there is no index.
pub fn read_indexed(dir: &Path) -> Result<Vec<ShardRows>, String> {
    let index_path = dir.join(MODEL_INDEX);
    if !index_path.is_file() {
        let single = dir.join(SINGLE_SHARD);
        if !single.is_file() {
            return Err(format!("{}: the main shard is missing ({MODEL_INDEX} is absent too)", single.display()));
        }
        return Ok(vec![read_shard(&single)?]);
    }
    let text = std::fs::read_to_string(&index_path).map_err(|e| format!("{}: {e}", index_path.display()))?;
    let index: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", index_path.display()))?;
    let wmap = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{}: weight_map is missing", index_path.display()))?;
    let mut files = Vec::with_capacity(wmap.len());
    for v in wmap.values() {
        let f = v.as_str().ok_or_else(|| format!("{}: weight_map holds a non-string shard name", index_path.display()))?;
        if f.contains('/') || f.contains('\\') {
            return Err(format!("{}: shard name {f} is not a file in the pack", index_path.display()));
        }
        files.push(f.to_string());
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err(format!("{}: weight_map is empty", index_path.display()));
    }
    let mut shards = Vec::with_capacity(files.len());
    for f in &files {
        shards.push(read_shard(&dir.join(f))?);
    }
    let mut errors = Vec::new();
    for s in &shards {
        for t in &s.tensors {
            if wmap.get(&t.name).and_then(Value::as_str) != Some(s.file.as_str()) {
                errors.push(format!("{}: {}: absent from the index or indexed to another shard", s.file, t.name));
            }
        }
    }
    let present: usize = shards.iter().map(|s| s.tensors.len()).sum();
    if present != wmap.len() {
        errors.push(format!("{}: the index names {} tensors, the shards hold {present}", index_path.display(), wmap.len()));
    }
    if let Some(total) = index.pointer("/metadata/total_size").and_then(Value::as_u64) {
        let actual: u64 = shards.iter().flat_map(|s| s.tensors.iter()).map(TensorRow::bytes).sum();
        if total != actual {
            errors.push(format!("{}: metadata.total_size {total} is not the payload {actual}", index_path.display()));
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("model-") && name.ends_with(".safetensors") && !files.contains(&name) {
                errors.push(format!("{name}: an unindexed model shard"));
            }
        }
    }
    if errors.is_empty() {
        Ok(shards)
    } else {
        errors.truncate(16);
        Err(errors.join("; "))
    }
}

// ------------------------------------------------------------------------------------------------ the recipe

/// A plain (unquantised) tensor the recipe expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plain {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
}

/// An EXL3 group the recipe expects: `name` is the group prefix (`name.trellis`, ...) and `[k, n]` the input and output widths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub name: String,
    pub k: usize,
    pub n: usize,
}

/// Everything a shard must hold, by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Recipe {
    pub plain: Vec<Plain>,
    pub groups: Vec<Group>,
}

impl Recipe {
    fn add_plain(&mut self, name: String, dtype: &'static str, shape: &[usize]) {
        self.plain.push(Plain { name, dtype, shape: shape.to_vec() });
    }
    fn add_group(&mut self, name: String, k: usize, n: usize) {
        self.groups.push(Group { name, k, n });
    }
    /// Tensors the shard holds under this recipe: the plain ones plus four for each group.
    pub fn tensor_count(&self) -> usize {
        self.plain.len() + 4 * self.groups.len()
    }
}

/// The main shards' recipe for `cfg`, the LM head included at `cfg.lm_head_width()`.
pub fn main_recipe(cfg: &MuseGlimmerConfig) -> Recipe {
    let mut r = Recipe::default();
    let h = cfg.hidden;
    r.add_plain(EMBED_WEIGHT.into(), "BF16", &[cfg.vocab, h]);
    r.add_plain(FINAL_NORM.into(), "BF16", &[h]);
    for l in 0..cfg.layers {
        let p = format!("{LAYERS_PREFIX}{l}.");
        for n in LAYER_NORMS {
            r.add_plain(format!("{p}{n}"), "BF16", &[h]);
        }
    }
    for l in 0..cfg.layers {
        let p = format!("{LAYERS_PREFIX}{l}.");
        for suffix in LAYER_LINEARS {
            let (k, n) = layer_linear_shape(cfg, suffix).expect("every LAYER_LINEARS suffix has a shape");
            r.add_group(format!("{p}{suffix}"), k, n);
        }
    }
    r.add_group(LM_HEAD.into(), h, cfg.lm_head_width());
    r
}

/// Tensors the main shards hold for `cfg`: 1,878 (`210` plain + `4 x 417` group parts).
pub fn main_tensor_count(cfg: &MuseGlimmerConfig) -> usize {
    main_recipe(cfg).tensor_count()
}

// ------------------------------------------------------------------------------------------------ checking

/// `(dtype, shape)` by name, as a header states them.
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

/// Every tensor of `shards` by name. A name held twice, in one shard or two, is an error.
fn tensor_map(shards: &[ShardRows]) -> Result<Tensors, String> {
    let mut map = Tensors::new();
    for s in shards {
        for t in &s.tensors {
            if map.insert(t.name.clone(), (t.dtype.clone(), t.shape.clone())).is_some() {
                return Err(format!("{}: {} is held twice in the pack", s.file, t.name));
            }
        }
    }
    Ok(map)
}

struct Check<'a> {
    t: &'a Tensors,
    errors: Vec<String>,
    claimed: BTreeSet<String>,
}

impl Check<'_> {
    fn plain(&mut self, name: &str, dtype: &str, shape: &[usize]) {
        self.claimed.insert(name.to_string());
        match self.t.get(name) {
            None => self.errors.push(format!("{name}: missing")),
            Some((d, _)) if d != dtype => self.errors.push(format!("{name}: dtype {d}, the recipe needs {dtype}")),
            Some((_, s)) if s != shape => self.errors.push(format!("{name}: shape {s:?}, the recipe needs {shape:?}")),
            Some(_) => {}
        }
    }

    fn group(&mut self, name: &str, k: usize, n: usize) {
        for part in GROUP_PARTS {
            self.claimed.insert(format!("{name}.{part}"));
        }
        let tr = format!("{name}.trellis");
        match self.t.get(&tr) {
            None => self.errors.push(format!("{name}: missing EXL3 group ({tr} is absent)")),
            Some((dt, sh)) => {
                if sh.len() != 3 || sh[0] * 16 != k || sh[1] * 16 != n {
                    self.errors.push(format!("{tr}: shape {sh:?}, the recipe needs [{}, {}, 8 x bits]", k / 16, n / 16));
                } else if Bits::from_trellis_last(sh[2]).is_none() {
                    self.errors.push(format!("{tr}: last dimension {} is not one of Bits::ALL_TWICE (8 x bits)", sh[2]));
                }
                if dt != "I16" {
                    self.errors.push(format!("{tr}: dtype {dt}, the recipe needs I16"));
                }
            }
        }
        self.plain(&format!("{name}.suh"), "F16", &[k]);
        self.plain(&format!("{name}.svh"), "F16", &[n]);
        self.plain(&format!("{name}.mul1"), "I32", &[]);
    }

    fn check(&mut self, recipe: &Recipe) {
        for p in &recipe.plain {
            self.plain(&p.name, p.dtype, &p.shape);
        }
        for g in &recipe.groups {
            self.group(&g.name, g.k, g.n);
        }
    }

    /// Every tensor the recipe does not claim, as errors (five named at most, then a count).
    fn closed_world(&mut self) {
        let stray: Vec<String> = self.t.keys().filter(|n| !self.claimed.contains(*n)).cloned().collect();
        for n in stray.iter().take(5) {
            self.errors.push(format!("{n}: not part of the Muse-Glimmer recipe"));
        }
        if stray.len() > 5 {
            self.errors.push(format!("... and {} more tensors outside the recipe", stray.len() - 5));
        }
    }
}

/// Check one main shard (a single-file pack) against `cfg`'s recipe: see [`check_main_shards`].
pub fn check_main(cfg: &MuseGlimmerConfig, main: &ShardRows) -> Result<(), Vec<String>> {
    check_main_shards(cfg, std::slice::from_ref(main))
}

/// Check the main shards, in shard order, against `cfg`'s recipe: every tensor, the closed world across all of them, and the
/// layout (the embedding first at byte 0 of the first shard, every shard's data section on a 64-byte boundary).
pub fn check_main_shards(cfg: &MuseGlimmerConfig, shards: &[ShardRows]) -> Result<(), Vec<String>> {
    let t = tensor_map(shards).map_err(|e| vec![e])?;
    let has_vision = pack_has_vision(shards);
    if has_vision && cfg.vision.is_none() {
        return Err(vec!["the pack holds model.vision* tensors but config.json has no vision_config".into()]);
    }
    let mut ck = Check { t: &t, errors: Vec::new(), claimed: BTreeSet::new() };
    ck.check(&main_recipe(cfg));
    if has_vision {
        for p in &vision_recipe() {
            ck.plain(&p.name, p.dtype, &p.shape);
        }
    }
    ck.closed_world();
    let mut errors = ck.errors;
    check_layout(shards, &mut errors);
    if has_vision {
        // every vision tensor starts on a 64-byte boundary inside its shard's data section (the loader's alignment contract)
        for s in shards {
            for t in &s.tensors {
                if t.name.starts_with(VISION_PREFIX) && t.begin % TENSOR_ALIGN != 0 {
                    layout_error(
                        &mut errors,
                        format!("{}: {} starts at data byte {}, not on a {TENSOR_ALIGN}-byte boundary", s.file, t.name, t.begin),
                    );
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Record a layout error, keeping at most 16 so a shuffled shard does not produce thousands of lines.
fn layout_error(errors: &mut Vec<String>, e: String) {
    if errors.len() < 16 {
        errors.push(e);
    }
}

/// The layout rules of the main shards: every shard's data section is 64-byte aligned, and the embedding is the first tensor of
/// the first shard at data offset 0.
fn check_layout(shards: &[ShardRows], errors: &mut Vec<String>) {
    for s in shards {
        if s.data_start % TENSOR_ALIGN != 0 {
            layout_error(
                errors,
                format!("{}: data section starts at byte {}, not on a {TENSOR_ALIGN}-byte boundary", s.file, s.data_start),
            );
        }
    }
    let first = shards.first().and_then(|s| s.tensors.iter().min_by_key(|t| t.begin).map(|t| (s, t)));
    match first {
        Some((_, t)) if t.name == EMBED_WEIGHT && t.begin == 0 => {}
        Some((s, _)) => layout_error(errors, format!("{EMBED_WEIGHT}: must be the first tensor of {} at data offset 0", s.file)),
        None => layout_error(errors, format!("{EMBED_WEIGHT}: no main shard holds it")),
    }
}

/// Check the `.mul1` marker's bytes: a little-endian `I32` equal to [`MUL1_MARKER`].
pub fn check_mul1_bytes(bytes: &[u8]) -> Result<(), String> {
    let arr: [u8; 4] = bytes.try_into().map_err(|_| format!(".mul1 holds {} bytes, a scalar I32 holds 4", bytes.len()))?;
    let got = i32::from_le_bytes(arr);
    if got == MUL1_MARKER {
        Ok(())
    } else {
        Err(format!(".mul1 is {got}, the codebook marker is {MUL1_MARKER} (0x83DCD12D)"))
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::config::tests::{real, CONFIG};
    use super::*;

    fn bf16_visionless() -> MuseGlimmerConfig {
        let mut c = real();
        c.quant.head_bits = None;
        c
    }

    /// Lay out `plain` and `groups` into one shard: the embedding first, then the rest of the plain tensors, then the group parts
    /// (trellis, mul1, suh, svh) in recipe order, with offsets assigned back to back from `file_data_start`'s data byte 0.
    pub fn lay_out(file_data_start: u64, plain: &[Plain], groups: &[Group], bits_twice: u8) -> ShardRows {
        let mut rows: Vec<(String, String, Vec<usize>, u64)> = Vec::new();
        let mut plain: Vec<&Plain> = plain.iter().collect();
        plain.sort_by_key(|p| p.name != EMBED_WEIGHT);
        for p in plain {
            let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
            rows.push((
                p.name.clone(),
                p.dtype.to_string(),
                p.shape.clone(),
                numel * gb_exl3::checkpoint::dtype_size(p.dtype).unwrap(),
            ));
        }
        for g in groups {
            let trellis = 2 * (g.k / 16) as u64 * (g.n / 16) as u64 * 8 * bits_twice as u64;
            rows.push((format!("{}.trellis", g.name), "I16".into(), vec![g.k / 16, g.n / 16, 8 * bits_twice as usize], trellis));
            rows.push((format!("{}.mul1", g.name), "I32".into(), vec![], 4));
            rows.push((format!("{}.suh", g.name), "F16".into(), vec![g.k], 2 * g.k as u64));
            rows.push((format!("{}.svh", g.name), "F16".into(), vec![g.n], 2 * g.n as u64));
        }
        let mut off = 0u64;
        let tensors = rows
            .into_iter()
            .map(|(name, dtype, shape, bytes)| {
                let t = TensorRow { name, dtype, shape, begin: off, end: off + bytes };
                off += bytes;
                t
            })
            .collect();
        ShardRows { file: SINGLE_SHARD.into(), data_start: file_data_start, tensors }
    }

    /// A synthetic main shard that matches `cfg`'s recipe exactly, at `bits_twice` for every EXL3 group.
    pub fn synthetic_main(cfg: &MuseGlimmerConfig, bits_twice: u8) -> ShardRows {
        let r = main_recipe(cfg);
        lay_out(64, &r.plain, &r.groups, bits_twice)
    }

    /// A synthetic main shard with the text recipe plus the 809 BF16 vision tensors (laid out after the text plain tensors,
    /// every vision tensor on a 64-byte boundary, as the staged shard is).
    pub fn synthetic_vision_main(cfg: &MuseGlimmerConfig, bits_twice: u8) -> ShardRows {
        let r = main_recipe(cfg);
        let mut plain = r.plain.clone();
        plain.extend(vision_recipe());
        let mut rows: Vec<(String, String, Vec<usize>, u64)> = Vec::new();
        let mut plain_sorted: Vec<&Plain> = plain.iter().collect();
        plain_sorted.sort_by_key(|p| p.name != EMBED_WEIGHT);
        for p in &plain_sorted[..r.plain.len()] {
            let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
            rows.push((p.name.clone(), p.dtype.to_string(), p.shape.clone(), numel * 2));
        }
        let mut off = rows.iter().map(|x| x.3).sum::<u64>();
        for p in &r.groups {
            let trellis = 2 * (p.k / 16) as u64 * (p.n / 16) as u64 * 8 * bits_twice as u64;
            for (name, dtype, shape, bytes) in [
                (format!("{}.trellis", p.name), "I16".to_string(), vec![p.k / 16, p.n / 16, 8 * bits_twice as usize], trellis),
                (format!("{}.mul1", p.name), "I32".into(), vec![], 4),
                (format!("{}.suh", p.name), "F16".into(), vec![p.k], 2 * p.k as u64),
                (format!("{}.svh", p.name), "F16".into(), vec![p.n], 2 * p.n as u64),
            ] {
                rows.push((name, dtype, shape, bytes));
                off += bytes;
            }
        }
        let _ = off;
        for p in &plain_sorted[r.plain.len()..] {
            let numel: u64 = p.shape.iter().map(|&d| d as u64).product();
            rows.push((p.name.clone(), p.dtype.to_string(), p.shape.clone(), numel * 2));
        }
        let mut off = 0u64;
        let tensors = rows
            .into_iter()
            .map(|(name, dtype, shape, bytes)| {
                let align = if name.starts_with(VISION_PREFIX) { TENSOR_ALIGN } else { 1 };
                let pad = (align - (off % align)) % align;
                off += pad;
                let t = TensorRow { name, dtype, shape, begin: off, end: off + bytes };
                off += bytes;
                t
            })
            .collect();
        ShardRows { file: SINGLE_SHARD.into(), data_start: 64, tensors }
    }

    /// Split a single-shard pack into two shards, the second starting at the tensor named `first_of_b`. Each shard keeps its own
    /// data section (the offsets of the second are rebased to its start).
    pub fn split_at(main: &ShardRows, first_of_b: &str) -> [ShardRows; 2] {
        let mut order = main.tensors.clone();
        order.sort_by_key(|t| t.begin);
        let cut = order.iter().position(|t| t.name == first_of_b).unwrap();
        let base = order[cut].begin;
        let (a, b) = order.split_at(cut);
        let b = b.iter().map(|t| TensorRow { begin: t.begin - base, end: t.end - base, ..t.clone() }).collect();
        [
            ShardRows { file: "model-00001-of-00002.safetensors".into(), data_start: main.data_start, tensors: a.to_vec() },
            ShardRows { file: "model-00002-of-00002.safetensors".into(), data_start: main.data_start, tensors: b },
        ]
    }

    fn errs_contain(errs: &[String], needle: &str) -> bool {
        errs.iter().any(|e| e.contains(needle))
    }

    #[test]
    fn the_recipe_counts_are_the_pack_counts() {
        let c = real();
        let r = main_recipe(&c);
        assert_eq!(r.plain.len(), 210, "embed + final norm + 4 x 52 norms");
        assert_eq!(r.groups.len(), 417, "8 x 52 layers + lm_head");
        assert_eq!(r.groups.iter().filter(|g| g.name.contains(".self_attn.")).count(), 52 * 5);
        assert_eq!(r.groups.iter().filter(|g| g.name.contains(".mlp.")).count(), 52 * 3);
        assert_eq!(r.groups.iter().filter(|g| g.name == LM_HEAD).count(), 1);
        assert_eq!(main_tensor_count(&c), 1878, "210 + 4 x 417");
        let head = r.groups.iter().find(|g| g.name == LM_HEAD).unwrap();
        assert_eq!((head.k, head.n), (6656, 202112));
        let q = r.groups.iter().find(|g| g.name.ends_with(".layers.0.self_attn.q_proj")).unwrap();
        assert_eq!((q.k, q.n), (6656, 4096));
        let k = r.groups.iter().find(|g| g.name.ends_with(".layers.51.self_attn.k_proj")).unwrap();
        assert_eq!((k.k, k.n), (6656, 256));
        let down = r.groups.iter().find(|g| g.name.ends_with(".layers.7.mlp.down_proj")).unwrap();
        assert_eq!((down.k, down.n), (19968, 6656));
    }

    #[test]
    fn the_plain_tensors_are_the_embedding_the_final_norm_and_four_norms_a_layer() {
        let c = real();
        let r = main_recipe(&c);
        let embed = r.plain.iter().find(|p| p.name == EMBED_WEIGHT).unwrap();
        assert_eq!((embed.dtype, embed.shape.clone()), ("BF16", vec![202048, 6656]));
        let norm = r.plain.iter().find(|p| p.name == FINAL_NORM).unwrap();
        assert_eq!((norm.dtype, norm.shape.clone()), ("BF16", vec![6656]));
        for l in [0usize, 25, 51] {
            for n in LAYER_NORMS {
                let name = format!("{LAYERS_PREFIX}{l}.{n}");
                let p = r.plain.iter().find(|p| p.name == name).unwrap_or_else(|| panic!("{name} missing from the recipe"));
                assert_eq!((p.dtype, p.shape.clone()), ("BF16", vec![6656]), "{name}");
            }
        }
    }

    #[test]
    fn a_pack_that_matches_the_recipe_passes_at_every_valid_width() {
        let c = real();
        let main = synthetic_main(&c, 8);
        assert_eq!(main.tensors.len(), 1878);
        check_main(&c, &main).unwrap();
        for twice in Bits::ALL_TWICE {
            check_main(&c, &synthetic_main(&c, twice)).unwrap_or_else(|e| panic!("twice {twice}: {e:?}"));
        }
        // every width in the contract: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8 bits
        assert_eq!(Bits::ALL_TWICE, [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
        let _ = bf16_visionless();
    }

    #[test]
    fn a_pack_missing_a_tensor_or_holding_a_stray_one_is_refused_by_name() {
        let c = real();
        let mut m = synthetic_main(&c, 8);
        m.tensors.retain(|t| t.name != "model.language_model.layers.6.self_attn.q_proj.svh");
        m.tensors.push(TensorRow {
            name: "model.visual.proj_out.weight".into(),
            dtype: "BF16".into(),
            shape: vec![1],
            begin: 0,
            end: 2,
        });
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "layers.6.self_attn.q_proj.svh: missing"), "{errs:?}");
        assert!(errs_contain(&errs, "model.visual.proj_out.weight: not part of the Muse-Glimmer recipe"), "{errs:?}");
    }

    #[test]
    fn a_wrong_dtype_shape_or_width_is_named() {
        let c = real();
        let mut m = synthetic_main(&c, 8);
        m.tensors.iter_mut().find(|t| t.name == FINAL_NORM).unwrap().dtype = "F16".into();
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.language_model.norm.weight: dtype F16, the recipe needs BF16"), "{errs:?}");

        let mut m = synthetic_main(&c, 8);
        m.tensors.iter_mut().find(|t| t.name == "lm_head.suh").unwrap().shape = vec![6655];
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "lm_head.suh: shape"), "{errs:?}");

        let mut m = synthetic_main(&c, 8);
        let t = m.tensors.iter_mut().find(|t| t.name == "model.language_model.layers.3.mlp.up_proj.trellis").unwrap();
        t.shape[2] = 8 * 18; // 9 bits: not in ALL_TWICE
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "mlp.up_proj.trellis") && errs_contain(&errs, "ALL_TWICE"), "{errs:?}");
    }

    #[test]
    fn the_embedding_must_be_first_at_byte_zero_on_a_64_byte_boundary() {
        let c = real();
        let mut m = synthetic_main(&c, 8);
        m.data_start = 72;
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "64-byte boundary"));
        let mut m = synthetic_main(&c, 8);
        let i = m.tensors.iter().position(|t| t.name == EMBED_WEIGHT).unwrap();
        let mut e = m.tensors.remove(i);
        let tail = m.tensors.iter().map(|t| t.end).max().unwrap();
        let len = e.end - e.begin;
        e.begin = tail;
        e.end = tail + len;
        m.tensors.push(e);
        m.tensors.sort_by_key(|t| t.begin);
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "must be the first tensor"));
    }

    #[test]
    fn a_two_shard_pack_is_the_same_recipe_when_the_embedding_opens_the_first_shard() {
        let c = real();
        let [s1, s2] = split_at(&synthetic_main(&c, 8), "model.language_model.layers.26.mlp.up_proj.trellis");
        assert_eq!(s1.tensors.len() + s2.tensors.len(), 1878, "every tensor is in exactly one shard");
        check_main_shards(&c, &[s1, s2]).unwrap();
    }

    #[test]
    fn the_mul1_marker_is_read_as_the_little_endian_i32_it_is() {
        assert_eq!(MUL1_MARKER as u32, 0x83DC_D12D);
        check_mul1_bytes(&MUL1_MARKER.to_le_bytes()).unwrap();
        assert!(check_mul1_bytes(&0i32.to_le_bytes()).unwrap_err().contains("codebook marker"));
        assert!(check_mul1_bytes(&[0, 0]).unwrap_err().contains("holds 2 bytes"));
    }

    #[test]
    fn the_headers_parse_into_rows_sorted_by_offset_and_bad_offsets_are_refused() {
        let map: BTreeMap<String, Value> = [
            (
                "model.language_model.norm.weight".to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [6656], "data_offsets": [13312, 26624]}),
            ),
            (EMBED_WEIGHT.to_string(), serde_json::json!({"dtype": "BF16", "shape": [1, 6656], "data_offsets": [0, 13312]})),
        ]
        .into_iter()
        .collect();
        let s = rows_from_header("x.safetensors", 100, &map).unwrap();
        assert_eq!(s.data_start, 108);
        assert_eq!(s.tensors[0].name, EMBED_WEIGHT);
        assert_eq!(s.tensors[1].bytes(), 13312);
        let bad: BTreeMap<String, Value> =
            [("a".to_string(), serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [4, 2]}))].into_iter().collect();
        assert!(rows_from_header("x", 0, &bad).unwrap_err().contains("before its start"));
    }

    #[test]
    fn the_committed_config_is_a_muse_glimmer_pack() {
        let _: Value = serde_json::from_str(CONFIG).unwrap();
    }
}
