//! The tensors of an Inkling-2-Mini EXL3 pack, checked against the pack's own safetensors headers before a byte of weight is read.
//!
//! The **main shards** (one file, or the several an index names: see [`read_main`]) hold the trunk, the routed experts, the attention
//! groups, the LM head and the vision tower:
//!
//! * `9,216` routed-expert EXL3 groups: `model.llm.layers.{l}.mlp.experts.{e}.{gate_proj|up_proj|down_proj}` for 24 layers x 128
//!   experts, 3 groups each (gate and up are `[k=2304, n=1152]`, down is `[k=1152, n=2304]`);
//! * `144` attention EXL3 groups: `model.llm.layers.{l}.attn.{wq_du, wk_dv, wv_dv, wo_ud, gate_attn, wr_du}`, 6 a layer;
//! * `1` LM-head group `model.llm.unembed` (`[k=2304, n=201088]`: the real 201,024 rows plus 64 dead rows);
//! * `501` plain trunk tensors, `model.llm.embed.weight` (BF16 `[201024, 2304]`) first in the shard at byte 0, F32 for the
//!   attention and cross-pass queries and the router bias, BF16 for the rest;
//! * the vision tower under `model.visual.*`: 422 tensors, all BF16 when `vision_bits` is absent, or 140 EXL3 linears (4 tensors
//!   each) and 282 plain BF16 tensors when it is present.
//!
//! Every EXL3 group is four tensors: `.trellis` (I16 `[k/16, n/16, 8 x twice]`, `twice` in `Bits::ALL_TWICE`), `.suh` (F16 `[k]`),
//! `.svh` (F16 `[n]`) and `.mul1` (an I32 scalar; its value, [`MUL1_MARKER`], is checked on the bytes by [`check_mul1_bytes`]).
//! A routed expert's 12 tensors are contiguous in the shard, the experts run in layer-then-expert order, and within an expert the
//! projections run gate, up, down.
//!
//! The **sidecar** `mtp.safetensors` (the DSpark drafter) holds 54 tensors: all BF16 (`Bf16Plain`), or 29 EXL3 linears and 25 plain
//! BF16 tensors (`Exl3`). `markov_head.markov_w1.weight` is an embedding table, not a linear, so it is plain BF16 in both modes.
//!
//! The check is closed-world: a tensor the recipe does not claim is an error, and so is a claimed tensor that is missing, of the
//! wrong dtype, or of the wrong shape. Every error names its tensor.

use super::config::Inkling2Config;
use gb_exl3::Bits;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Every tensor's data starts on this byte boundary (`data_offsets[0] == 0` after the 64-byte-padded header).
pub const TENSOR_ALIGN: u64 = 64;
/// The pack-side record of a published pack's layout.
pub const PACK_FORMAT: &str = "PACK_FORMAT.json";
/// `PACK_FORMAT.json`'s `schema` of the head-sidecar layout.
pub const HEAD_SIDECAR_SCHEMA: &str = "inkling2-sm86-serve198-weights-v1";
/// How a pack lays out what its main shards hold, read from the pack itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackLayout {
    /// The packer's layout: the LM head is a main-shard group, every data section is [`TENSOR_ALIGN`]-aligned and the embedding
    /// is the first tensor of the first shard.
    Canonical,
    /// The published head-sidecar layout (`PACK_FORMAT.json` names [`HEAD_SIDECAR_SCHEMA`] and an `output_head_index`): the main
    /// shards hold everything but the LM head, which is the one EXL3 group of its own indexed directory at its own padded width;
    /// the data sections are only 8-byte aligned and the embedding sits wherever the packer put it. The loader reads every
    /// tensor with plain file reads, so neither convention matters to it: only those two rules are relaxed, the closed-world
    /// content check and the expert layout rules are the same.
    HeadSidecar,
}

/// The pack's layout: `PACK_FORMAT.json` with [`HEAD_SIDECAR_SCHEMA`] and an `output_head_index` is [`PackLayout::HeadSidecar`],
/// no `PACK_FORMAT.json` is [`PackLayout::Canonical`], and anything else is an error naming the file.
pub fn pack_layout(dir: &Path) -> Result<PackLayout, String> {
    let path = dir.join(PACK_FORMAT);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(PackLayout::Canonical);
    };
    let format: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let schema = format.get("schema").and_then(Value::as_str).unwrap_or("");
    if schema != HEAD_SIDECAR_SCHEMA {
        return Err(format!("{}: schema {schema:?} is not a layout this engine reads ({HEAD_SIDECAR_SCHEMA})", path.display()));
    }
    if format.get("output_head_index").and_then(Value::as_str).is_none() {
        return Err(format!("{}: {HEAD_SIDECAR_SCHEMA} without an output_head_index", path.display()));
    }
    Ok(PackLayout::HeadSidecar)
}

/// The directory holding the LM head's own index and shard, for the head-sidecar layout (`output_head_index`'s parent under the
/// pack): `None` for a canonical pack.
pub fn head_sidecar_dir(dir: &Path) -> Result<Option<PathBuf>, String> {
    if pack_layout(dir)? == PackLayout::Canonical {
        return Ok(None);
    }
    let path = dir.join(PACK_FORMAT);
    let format: Value = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let index = format["output_head_index"]
        .as_str()
        .filter(|i| !i.is_empty())
        .ok_or_else(|| format!("{}: output_head_index is empty", path.display()))?;
    let parent = Path::new(index)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("{}: output_head_index {index:?} has no directory", path.display()))?;
    Ok(Some(dir.join(parent)))
}
/// The `.mul1` codebook marker: `0x83DCD12D`, an I32 scalar.
pub const MUL1_MARKER: i32 = -2_082_680_531;
/// The four tensors of one EXL3 group, by suffix.
pub const GROUP_PARTS: [&str; 4] = ["trellis", "mul1", "suh", "svh"];
/// A routed expert's three projections, in the order they are stored.
pub const PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
/// The six attention groups of every physical layer.
pub const ATTN_GROUPS: [&str; 6] = ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du"];
/// The trunk prefix of every pack name.
pub const TRUNK: &str = "model.llm";
/// The vision prefix of every pack name.
pub const VISION: &str = "model.visual";
/// The LM-head group.
pub const UNEMBED: &str = "model.llm.unembed";
/// The one tensor that must come first in the main shard.
pub const EMBED_WEIGHT: &str = "model.llm.embed.weight";
/// The layers whose `attn_res.attn_queries` is `[3, 2304]` (the other 19 are `[2304]`).
pub const ATTN_QUERIES_TRIPLE: [usize; 4] = [4, 10, 16, 22];
/// `attn_res.attn_queries` tensors (one per layer after the first).
pub const ATTN_QUERY_TENSORS: usize = 23;
/// `attn_res.mlp_queries` tensors (one per physical layer).
pub const MLP_QUERY_TENSORS: usize = 24;
/// The full-attention K and V convolution gate projections have this many rows (checkpoint `weight_proj` `[32, 2304]`).
pub const SCONV_PROJ_ROWS: usize = 32;
/// The DSpark rnn head's input and output widths (checkpoint `rnn_proj.weight` `[768, 5120]`; the MTP config does not state them).
pub const MTP_RNN_IN: usize = 5120;
pub const MTP_RNN_OUT: usize = 768;
/// Vision tensors in a BF16 pack (`model.visual.*`).
pub const VISION_TENSORS_BF16: usize = 422;
/// Vision linears in an EXL3 pack (23 x 6 + `proj_in` + `proj_out`), and the plain tensors that stay.
pub const VISION_LINEARS: usize = 140;
pub const VISION_PLAIN_EXL3: usize = 282;
/// Sidecar tensors in each mode: BF16 (54 plain), or EXL3 (29 groups of four plus 25 plain).
pub const SIDECAR_BF16_TENSORS: usize = 54;
pub const SIDECAR_EXL3_TENSORS: usize = 141;
pub const SIDECAR_LINEARS: usize = 29;
pub const SIDECAR_PLAIN: usize = 25;

/// Bytes an EXL3 group's four tensors take at `twice` (the width doubled): the trellis (`k/16 x n/16 x 8 x twice` I16 words), `suh`
/// and `svh` (F16) and the I32 marker.
pub fn group_bytes(k: usize, n: usize, twice: u8) -> u64 {
    let trellis = (k / 16) as u64 * (n / 16) as u64 * 8 * twice as u64 * 2;
    trellis + 2 * k as u64 + 2 * n as u64 + 4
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

/// One shard: its file name, the byte its data section starts at (8 + the JSON header length), and its tensors, by offset.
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

/// The index that maps every main tensor to the shard that holds it (`model.safetensors.index.json`).
pub const MODEL_INDEX: &str = "model.safetensors.index.json";
/// The main shard of a pack that fits one file (the fallback when there is no index).
pub const SINGLE_SHARD: &str = "model-00001-of-00001.safetensors";

/// Read the main shards of the pack at `dir` in shard order: the shards its index names, or [`SINGLE_SHARD`] when there is no
/// index. The index must agree with the headers: each header tensor is in the shard the index names for it, every indexed
/// tensor is present, `metadata.total_size` is the payload, and no other `model-*.safetensors` file sits beside them.
/// The main shards of the pack at `dir` (see [`read_indexed`]).
pub fn read_main(dir: &Path) -> Result<Vec<ShardRows>, String> {
    read_indexed(dir)
}

/// The shards an indexed directory holds, in shard order: the shards `model.safetensors.index.json` names, or
/// [`SINGLE_SHARD`] when there is no index. The main shards of a pack and the shards of its head sidecar directory are both read
/// this way.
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
    /// A linear `k -> n`: an EXL3 group when `exl3`, else the checkpoint's BF16 `.weight` of shape `[n, k]`.
    fn add_linear(&mut self, name: &str, k: usize, n: usize, exl3: bool) {
        if exl3 {
            self.add_group(name.to_string(), k, n);
        } else {
            self.add_plain(format!("{name}.weight"), "BF16", &[n, k]);
        }
    }
    /// Tensors the shard holds under this recipe: the plain ones plus four for each group.
    pub fn tensor_count(&self) -> usize {
        self.plain.len() + 4 * self.groups.len()
    }
}

/// The main shard's recipe for `cfg`, the LM head included.
pub fn main_recipe(cfg: &Inkling2Config) -> Recipe {
    main_recipe_with_vision(cfg, cfg.vision_bits().is_some(), true)
}

/// The recipe of the LM head's own directory (the head-sidecar layout): the one EXL3 group `model.llm.unembed` at `[hidden, width]`.
pub fn head_sidecar_recipe(cfg: &Inkling2Config, width: usize) -> Recipe {
    let mut r = Recipe::default();
    r.add_group(UNEMBED.into(), cfg.hidden, width);
    r
}

/// Check the LM head's own shards against [`head_sidecar_recipe`] at the width their `svh` declares: a multiple of 128 that holds
/// the unpadded vocabulary and is no wider than the padded one. Closed-world like the main shards. Returns the width.
pub fn check_head_sidecar(cfg: &Inkling2Config, shards: &[ShardRows]) -> Result<usize, Vec<String>> {
    let svh = format!("{UNEMBED}.svh");
    let width = shards
        .iter()
        .flat_map(|s| s.tensors.iter())
        .find(|t| t.name == svh)
        .and_then(|t| t.shape.first().copied())
        .ok_or_else(|| vec![format!("{UNEMBED}: missing EXL3 group ({svh} is absent)")])?;
    let mut bound = cfg.clone();
    bound.set_head_width(width).map_err(|e| vec![format!("{svh}: {e}")])?;
    let t = tensor_map(shards).map_err(|e| vec![e])?;
    let mut ck = Check { t: &t, errors: Vec::new(), claimed: BTreeSet::new() };
    ck.check(&head_sidecar_recipe(cfg, width));
    ck.closed_world();
    if ck.errors.is_empty() {
        Ok(width)
    } else {
        Err(ck.errors)
    }
}

/// The main shard's recipe for `cfg` with an explicit vision tower mode (`vision_exl3`).
pub fn main_recipe_with_vision(cfg: &Inkling2Config, vision_exl3: bool, head_in_main: bool) -> Recipe {
    let mut r = Recipe::default();
    let (h, v, hd, kvd) = (cfg.hidden, cfg.vocab, cfg.head_dim, cfg.kv_dim());
    let (q, k_sc) = (cfg.heads * hd, cfg.sconv_kernel_size);
    let full = cfg.full_attention_layers();
    let core = cfg.loop_config.core_start..cfg.loop_config.core_end;
    let rank = cfg.loop_config.gate_rank;

    // the trunk's plain control surfaces
    r.add_plain(EMBED_WEIGHT.into(), "BF16", &[v, h]);
    r.add_plain(format!("{TRUNK}.embed_norm.weight"), "BF16", &[h]);
    r.add_plain(format!("{TRUNK}.norm.weight"), "BF16", &[h]);
    for i in 0..ATTN_QUERY_TENSORS {
        let shape: &[usize] = if ATTN_QUERIES_TRIPLE.contains(&i) { &[3, h] } else { &[h] };
        r.add_plain(format!("{TRUNK}.attn_res.attn_queries.{i}"), "F32", shape);
    }
    for i in 0..MLP_QUERY_TENSORS {
        r.add_plain(format!("{TRUNK}.attn_res.mlp_queries.{i}"), "F32", &[h]);
    }
    r.add_plain(format!("{TRUNK}.attn_res.output_query"), "F32", &[h]);
    r.add_plain(format!("{TRUNK}.middle_cycle_cross_pass_queries"), "F32", &[cfg.layers, h]);
    r.add_plain(format!("{TRUNK}.middle_cycle_cross_pass_kv_queries"), "F32", &[cfg.layers, h]);

    for l in 0..cfg.layers {
        let p = format!("{TRUNK}.layers.{l}");
        r.add_plain(format!("{p}.attn.attn_sink_proj.weight"), "BF16", &[cfg.heads, h]);
        // `Inkling2LoopRelativeBias.proj = nn.Parameter(torch.empty(d_rel, rel_extent))` (tf_modeling_inkling2_loop.py:258); the
        // sliding layers' extent is `sliding_window_size` (1024) and the full layers' is `rel_extent` (1024), both equal here.
        r.add_plain(format!("{p}.attn.rel_logits_proj.proj"), "BF16", &[cfg.d_rel, cfg.rel_extent]);
        r.add_plain(format!("{p}.attn.q_l2_clip.scale"), "BF16", &[cfg.heads, hd]);
        r.add_plain(format!("{p}.attn.rel_l2_clip.scale"), "BF16", &[cfg.heads, cfg.d_rel]);
        r.add_plain(format!("{p}.attn_sconv.weight"), "BF16", &[h, 1, k_sc]);
        r.add_plain(format!("{p}.mlp_sconv.weight"), "BF16", &[h, 1, k_sc]);
        r.add_plain(format!("{p}.mlp.gate.weight"), "BF16", &[cfg.experts, h]);
        r.add_plain(format!("{p}.mlp.gate.bias"), "F32", &[cfg.experts]);
        r.add_plain(format!("{p}.mlp_norm.weight"), "BF16", &[h]);
        if full.contains(&l) {
            for n in ["q", "k", "v"] {
                r.add_plain(format!("{p}.{n}_input_norm.weight"), "BF16", &[h]);
            }
            for n in ["k", "v"] {
                r.add_plain(format!("{p}.attn.{n}_sconv.static_w"), "BF16", &[k_sc, kvd]);
                r.add_plain(format!("{p}.attn.{n}_sconv.weight_proj"), "BF16", &[SCONV_PROJ_ROWS, h]);
            }
        } else {
            r.add_plain(format!("{p}.attn_norm.weight"), "BF16", &[h]);
            for n in ["k", "v"] {
                r.add_plain(format!("{p}.attn.{n}_sconv.weight"), "BF16", &[kvd, 1, k_sc]);
            }
        }
        if core.contains(&l) {
            for c in ["attn", "k", "v", "mlp"] {
                r.add_plain(format!("{p}.controllers.{c}.down_weight"), "BF16", &[rank, 2 * h]);
                r.add_plain(format!("{p}.controllers.{c}.forget_weight"), "BF16", &[h, rank]);
                r.add_plain(format!("{p}.controllers.{c}.gain_weight"), "BF16", &[h, rank]);
            }
        }
    }

    // the trunk's EXL3 groups: attention, then the routed experts, then the LM head
    for l in 0..cfg.layers {
        for g in ATTN_GROUPS {
            let (k, n) = match g {
                "wq_du" | "gate_attn" => (h, q),
                "wk_dv" | "wv_dv" => (h, kvd),
                "wo_ud" => (q, h),
                _ => (h, cfg.heads * cfg.d_rel), // wr_du: heads x d_rel
            };
            r.add_group(format!("{TRUNK}.layers.{l}.attn.{g}"), k, n);
        }
    }
    for l in 0..cfg.layers {
        for e in 0..cfg.experts {
            let base = format!("{TRUNK}.layers.{l}.mlp.experts.{e}");
            r.add_group(format!("{base}.gate_proj"), h, cfg.intermediate);
            r.add_group(format!("{base}.up_proj"), h, cfg.intermediate);
            r.add_group(format!("{base}.down_proj"), cfg.intermediate, h);
        }
    }
    if head_in_main {
        r.add_group(UNEMBED.into(), h, cfg.lm_head_width());
    }

    // the vision tower
    let vx = vision_exl3;
    let vc = &cfg.vision;
    let (vh, vi, grid, pd) = (vc.hidden, vc.intermediate(), vc.posemb_grid_size, vc.projection_hidden_dim);
    let t = format!("{VISION}.backbone");
    r.add_plain(format!("{t}.embeddings.class_embedding"), "BF16", &[vh]);
    r.add_plain(format!("{t}.embeddings.cls_position_embedding"), "BF16", &[vh]);
    r.add_plain(format!("{t}.embeddings.patch_embedding.weight"), "BF16", &[vh, 3 * vc.native_patch_size * vc.native_patch_size]);
    r.add_plain(format!("{t}.embeddings.position_embedding"), "BF16", &[grid * grid, vh]);
    r.add_plain(format!("{t}.ln_pre.weight"), "BF16", &[vh]);
    r.add_plain(format!("{t}.ln_pre.bias"), "BF16", &[vh]);
    for l in 0..vc.layers {
        let p = format!("{t}.layers.{l}");
        for n in ["ln_1", "ln_2"] {
            r.add_plain(format!("{p}.{n}.weight"), "BF16", &[vh]);
            r.add_plain(format!("{p}.{n}.bias"), "BF16", &[vh]);
        }
        r.add_plain(format!("{p}.ls_1.gamma"), "BF16", &[vh]);
        r.add_plain(format!("{p}.ls_2.gamma"), "BF16", &[vh]);
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            r.add_linear(&format!("{p}.self_attn.{n}"), vh, vh, vx);
            r.add_plain(format!("{p}.self_attn.{n}.bias"), "BF16", &[vh]);
        }
        r.add_linear(&format!("{p}.mlp.c_fc"), vh, vi, vx);
        r.add_plain(format!("{p}.mlp.c_fc.bias"), "BF16", &[vi]);
        r.add_linear(&format!("{p}.mlp.c_proj"), vi, vh, vx);
        r.add_plain(format!("{p}.mlp.c_proj.bias"), "BF16", &[vh]);
    }
    // the projector into the text width: proj_in is pd x pd, proj_out is text_hidden x pd (the checkpoint's [out, in])
    r.add_linear(&format!("{VISION}.proj_in"), pd, pd, vx);
    r.add_linear(&format!("{VISION}.proj_out"), pd, cfg.hidden, vx);
    r
}

/// How the sidecar stores its linears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidecarMode {
    /// All 54 tensors plain BF16 (the checkpoint as shipped).
    Bf16Plain,
    /// 29 EXL3 linears and 25 plain BF16 tensors.
    Exl3,
}

/// The MTP sidecar's recipe for `cfg` in `mode`.
pub fn sidecar_recipe(cfg: &Inkling2Config, mode: SidecarMode) -> Recipe {
    let mut r = Recipe::default();
    let m = &cfg.mtp;
    let (h, hd) = (cfg.hidden, m.head_dim);
    let (q, kv) = (m.heads * hd, m.kv_heads * hd);
    let x = mode == SidecarMode::Exl3;
    for l in 0..m.layers {
        let p = format!("layers.{l}");
        for n in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
            r.add_plain(format!("{p}.{n}.weight"), "BF16", &[h]);
        }
        for n in ["q_norm", "k_norm", "k_norm_ctx"] {
            r.add_plain(format!("{p}.self_attn.{n}.weight"), "BF16", &[hd]);
        }
        r.add_linear(&format!("{p}.self_attn.q_proj"), h, q, x);
        r.add_linear(&format!("{p}.self_attn.k_proj"), h, kv, x);
        r.add_linear(&format!("{p}.self_attn.v_proj"), h, kv, x);
        r.add_linear(&format!("{p}.self_attn.o_proj"), q, h, x);
        r.add_linear(&format!("{p}.self_attn.k_proj_ctx"), h, kv, x);
        r.add_linear(&format!("{p}.self_attn.v_proj_ctx"), h, kv, x);
        r.add_linear(&format!("{p}.mlp.gate_proj"), h, m.intermediate, x);
        r.add_linear(&format!("{p}.mlp.up_proj"), h, m.intermediate, x);
        r.add_linear(&format!("{p}.mlp.down_proj"), m.intermediate, h, x);
    }
    r.add_plain("fuse_weight".into(), "BF16", &[4, 4]);
    r.add_plain("mask_embed".into(), "BF16", &[h]);
    r.add_plain("norm.weight".into(), "BF16", &[h]);
    r.add_plain("markov_head.dflare_norm.weight".into(), "BF16", &[h]);
    r.add_plain("markov_head.markov_w1.weight".into(), "BF16", &[cfg.vocab, m.markov_rank]);
    r.add_linear("markov_head.rnn_proj", MTP_RNN_IN, MTP_RNN_OUT, x);
    r.add_plain("markov_head.rnn_proj.bias".into(), "BF16", &[MTP_RNN_OUT]);
    r.add_linear("markov_head.hidden_out", m.markov_rank, h, x);
    r.add_plain("markov_head.hidden_out.bias".into(), "BF16", &[h]);
    r
}

/// Tensors the main shard holds for `cfg`: 38,367 with the vision tower in BF16, 38,787 with it in EXL3.
pub fn main_tensor_count(cfg: &Inkling2Config) -> usize {
    main_recipe(cfg).tensor_count()
}

/// Bytes the vision tower's tensors take in the pack for `cfg`: the plain BF16 tensors, and the EXL3 groups of its linears.
pub fn vision_pack_bytes(cfg: &Inkling2Config) -> u64 {
    let r = main_recipe(cfg);
    let twice = cfg.vision_bits().map(|b| 2 * b).unwrap_or(0);
    let plain: u64 = r
        .plain
        .iter()
        .filter(|p| p.name.starts_with(VISION))
        .map(|p| p.shape.iter().map(|&d| d as u64).product::<u64>() * gb_exl3::checkpoint::dtype_size(p.dtype).unwrap_or(0))
        .sum();
    let groups: u64 = r.groups.iter().filter(|g| g.name.starts_with(VISION)).map(|g| group_bytes(g.k, g.n, twice)).sum();
    plain + groups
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
                    self.errors.push(format!("{tr}: last dimension {} is not 8 x one of Bits::ALL_TWICE", sh[2]));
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
            self.errors.push(format!("{n}: not part of the Inkling-2 recipe"));
        }
        if stray.len() > 5 {
            self.errors.push(format!("... and {} more tensors outside the recipe", stray.len() - 5));
        }
    }
}

/// Check one main shard (a single-file pack) against `cfg`'s recipe: see [`check_main_shards`].
pub fn check_main(cfg: &Inkling2Config, main: &ShardRows) -> Result<(), Vec<String>> {
    check_main_shards(cfg, std::slice::from_ref(main), PackLayout::Canonical)
}

/// Check the main shards, in shard order, against `cfg`'s recipe: every tensor, the closed world across all of them, and the
/// layout (the embedding first at byte 0 of the first shard, every shard on a 64-byte boundary, each expert's 12 tensors
/// contiguous in one shard, the experts in layer-then-expert order across the shards).
pub fn check_main_shards(cfg: &Inkling2Config, shards: &[ShardRows], layout: PackLayout) -> Result<(), Vec<String>> {
    let head_in_main = layout == PackLayout::Canonical;
    let t = tensor_map(shards).map_err(|e| vec![e])?;
    let vision_exl3 = if cfg.vision_bits_declared() {
        cfg.vision_bits().is_some()
    } else {
        t.keys().any(|k| k.starts_with(VISION) && k.ends_with(".trellis"))
    };
    let mut ck = Check { t: &t, errors: Vec::new(), claimed: BTreeSet::new() };
    ck.check(&main_recipe_with_vision(cfg, vision_exl3, head_in_main));
    ck.closed_world();
    let mut errors = ck.errors;
    check_layout(cfg, shards, layout, &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Check the sidecar against `cfg`'s recipe. Its mode is read from the shard: any `.trellis` name makes it [`SidecarMode::Exl3`].
pub fn check_sidecar(cfg: &Inkling2Config, side: &ShardRows) -> Result<SidecarMode, Vec<String>> {
    let mode = if side.tensors.iter().any(|t| t.name.ends_with(".trellis")) { SidecarMode::Exl3 } else { SidecarMode::Bf16Plain };
    let t = tensor_map(std::slice::from_ref(side)).map_err(|e| vec![e])?;
    let mut ck = Check { t: &t, errors: Vec::new(), claimed: BTreeSet::new() };
    ck.check(&sidecar_recipe(cfg, mode));
    ck.closed_world();
    if ck.errors.is_empty() {
        Ok(mode)
    } else {
        Err(ck.errors)
    }
}

/// Record a layout error, keeping at most 16 so a shuffled shard does not produce thousands of lines.
fn layout_error(errors: &mut Vec<String>, e: String) {
    if errors.len() < 16 {
        errors.push(e);
    }
}

/// The layout rules of the main shards, in shard order (the zero-padded names sort in that order). The embedding is the first
/// tensor of the first shard at data offset 0; every shard's data section is 64-byte aligned; each routed expert's 12 tensors sit
/// contiguously in one shard; the experts run in layer-then-expert order across the shards.
fn check_layout(cfg: &Inkling2Config, shards: &[ShardRows], layout: PackLayout, errors: &mut Vec<String>) {
    let packer_conventions = layout == PackLayout::Canonical;
    for s in shards {
        if packer_conventions && s.data_start % TENSOR_ALIGN != 0 {
            layout_error(
                errors,
                format!("{}: data section starts at byte {}, not on a {TENSOR_ALIGN}-byte boundary", s.file, s.data_start),
            );
        }
    }
    // (shard index, position in that shard's offset order) of every tensor
    let mut pos: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (si, s) in shards.iter().enumerate() {
        let mut order: Vec<&TensorRow> = s.tensors.iter().collect();
        order.sort_by_key(|t| t.begin);
        for (i, t) in order.iter().enumerate() {
            pos.insert(t.name.as_str(), (si, i));
        }
    }
    let first = shards.first().and_then(|s| s.tensors.iter().min_by_key(|t| t.begin).map(|t| (s, t)));
    match first {
        _ if !packer_conventions => {}
        Some((_, t)) if t.name == EMBED_WEIGHT && t.begin == 0 => {}
        Some((s, _)) => layout_error(errors, format!("{EMBED_WEIGHT}: must be the first tensor of {} at data offset 0", s.file)),
        None => layout_error(errors, format!("{EMBED_WEIGHT}: no main shard holds it")),
    }
    // the shard and position of the last tensor of the previous expert
    let mut prev: Option<(usize, usize)> = None;
    for l in 0..cfg.layers {
        for e in 0..cfg.experts {
            let mut first_of = [(usize::MAX, usize::MAX); 3];
            let (mut shard, mut split, mut complete) = (None::<usize>, false, true);
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for (pi, proj) in PROJECTIONS.iter().enumerate() {
                for part in GROUP_PARTS {
                    let name = format!("{TRUNK}.layers.{l}.mlp.experts.{e}.{proj}.{part}");
                    match pos.get(name.as_str()) {
                        Some(&(s, i)) => {
                            split |= shard.is_some_and(|x| x != s);
                            shard = Some(s);
                            first_of[pi] = first_of[pi].min((s, i));
                            lo = lo.min(i);
                            hi = hi.max(i);
                        }
                        None => complete = false,
                    }
                }
            }
            if !complete {
                continue; // the closed-world check names the missing tensor
            }
            let Some(s) = shard else { continue };
            if split {
                layout_error(errors, format!("expert {l}.{e}: its 12 tensors are split across shards"));
                continue;
            }
            if hi - lo != 11 {
                layout_error(
                    errors,
                    format!("expert {l}.{e}: its 12 tensors are not contiguous in {} (positions {lo}..={hi})", shards[s].file),
                );
                continue;
            }
            if prev.is_some_and(|p| (s, lo) <= p) {
                layout_error(errors, format!("expert {l}.{e}: out of layer-then-expert order"));
            }
            if !(first_of[0] < first_of[1] && first_of[1] < first_of[2]) {
                layout_error(errors, format!("expert {l}.{e}: projections are not in gate, up, down order"));
            }
            prev = Some((s, hi));
        }
    }
}

/// Check the `.mul1` marker's bytes: a little-endian I32 equal to [`MUL1_MARKER`].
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
    use super::super::config::{sliding_window_layers, FULL_ATTENTION_LAYERS};
    use super::*;

    /// A plain-BF16-vision config (the `vision_bits` null form of the committed config).
    fn bf16_vision() -> Inkling2Config {
        let mut v: Value = serde_json::from_str(CONFIG).unwrap();
        v["quantization_config"]["vision_bits"] = Value::Null;
        Inkling2Config::from_json(&v).unwrap()
    }

    /// Lay out the rows of `r` in the order the layout rules want (the embedding first, then the rest in recipe order, the experts
    /// last in layer-then-expert order), with offsets assigned in that order.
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
        let mut groups: Vec<&Group> = groups.iter().collect();
        groups.sort_by_key(|g| g.name.contains(".mlp.experts."));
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
    pub fn synthetic_main(cfg: &Inkling2Config, bits_twice: u8) -> ShardRows {
        let r = main_recipe(cfg);
        lay_out(64, &r.plain, &r.groups, bits_twice)
    }

    /// A synthetic sidecar that matches `cfg`'s recipe in `mode`, at `bits_twice` for every EXL3 group.
    pub fn synthetic_sidecar(cfg: &Inkling2Config, mode: SidecarMode, bits_twice: u8) -> ShardRows {
        let r = sidecar_recipe(cfg, mode);
        lay_out(0, &r.plain, &r.groups, bits_twice)
    }

    /// Reassign offsets in vector order, after a test has reordered the tensors.
    fn relayout(s: &mut ShardRows) {
        let mut off = 0u64;
        for t in &mut s.tensors {
            let len = t.end - t.begin;
            t.begin = off;
            t.end = off + len;
            off += len;
        }
    }

    fn errs_contain(errs: &[String], needle: &str) -> bool {
        errs.iter().any(|e| e.contains(needle))
    }

    #[test]
    fn the_recipe_counts_are_the_pack_counts() {
        let c = real(); // vision_bits 6: the 140 linears are EXL3 groups
        let r = main_recipe(&c);
        assert_eq!(r.groups.iter().filter(|g| g.name.contains(".mlp.experts.")).count(), 9216, "24 layers x 128 x 3");
        assert_eq!(r.groups.iter().filter(|g| g.name.starts_with("model.llm.layers.") && g.name.contains(".attn.")).count(), 144);
        assert_eq!(r.groups.iter().filter(|g| g.name.starts_with(VISION)).count(), VISION_LINEARS, "23 x 6 + proj_in + proj_out");
        assert_eq!(r.groups.iter().filter(|g| g.name == UNEMBED).count(), 1);
        assert_eq!(r.groups.len(), 9216 + 144 + 1 + 140);
        assert_eq!(r.plain.iter().filter(|p| p.name.starts_with(TRUNK)).count(), 501, "the plain trunk");
        assert_eq!(r.plain.iter().filter(|p| p.name.starts_with(VISION)).count(), VISION_PLAIN_EXL3);
        assert_eq!(main_tensor_count(&c), 38_787, "501 + 4 x 9,501 + 282");
    }

    #[test]
    fn with_vision_in_bf16_the_pack_is_38367_tensors() {
        let c = bf16_vision();
        assert_eq!(main_tensor_count(&c), 38_367, "501 + 4 x 9,361 + 422");
        let r = main_recipe(&c);
        assert_eq!(r.plain.iter().filter(|p| p.name.starts_with(VISION)).count(), VISION_TENSORS_BF16);
        assert!(r.groups.iter().all(|g| !g.name.starts_with(VISION)));
        assert_eq!(r.plain.iter().find(|p| p.name == "model.visual.proj_in.weight").unwrap().shape, vec![4096, 4096]);
        assert_eq!(r.plain.iter().find(|p| p.name == "model.visual.proj_out.weight").unwrap().shape, vec![2304, 4096]);
    }

    #[test]
    fn the_trunk_partition_is_the_checkpoint_census() {
        // 74 F32 (48 attn_res, 2 cross-pass, 24 router biases), 426 BF16 and the embedding: 501
        let r = main_recipe(&real());
        let trunk: Vec<&Plain> = r.plain.iter().filter(|p| p.name.starts_with(TRUNK)).collect();
        assert_eq!(trunk.iter().filter(|p| p.dtype == "F32").count(), 74);
        assert_eq!(trunk.iter().filter(|p| p.dtype == "BF16" && p.name != EMBED_WEIGHT).count(), 426);
        assert_eq!(trunk.iter().filter(|p| p.name == EMBED_WEIGHT).count(), 1);
        let count = |pat: &str| trunk.iter().filter(|p| p.name.contains(pat)).count();
        assert_eq!(count(".controllers."), 144, "12 core layers x 4 controllers x 3 tensors");
        assert_eq!(count("_sconv."), 104, "k/v sconv (56) and attn/mlp sconv (48)");
        assert_eq!(
            count("attn_norm") + count("_input_norm") + count("mlp_norm") + count("embed_norm") + count("model.llm.norm."),
            58
        );
        assert_eq!(count("mlp.gate.weight"), 24);
        assert_eq!(count("attn_sink_proj"), 24);
        assert_eq!(count("rel_logits_proj"), 24);
        assert_eq!(count("l2_clip.scale"), 48);
    }

    #[test]
    fn the_full_attention_layers_carry_the_static_k_v_sconv_and_the_rest_the_weight_form() {
        let r = main_recipe(&real());
        let has = |n: &str| r.plain.iter().any(|p| p.name == n);
        for l in FULL_ATTENTION_LAYERS {
            assert!(has(&format!("model.llm.layers.{l}.attn.k_sconv.static_w")), "L{l}");
            assert!(has(&format!("model.llm.layers.{l}.q_input_norm.weight")), "L{l}");
            assert!(!has(&format!("model.llm.layers.{l}.attn_norm.weight")), "L{l}");
        }
        for l in sliding_window_layers() {
            assert!(has(&format!("model.llm.layers.{l}.attn.k_sconv.weight")), "L{l}");
            assert!(has(&format!("model.llm.layers.{l}.attn_norm.weight")), "L{l}");
        }
        assert!(r.plain.iter().find(|p| p.name == "model.llm.attn_res.attn_queries.4").unwrap().shape == vec![3, 2304]);
        assert!(r.plain.iter().find(|p| p.name == "model.llm.attn_res.attn_queries.5").unwrap().shape == vec![2304]);
    }

    #[test]
    fn the_relative_bias_projection_is_d_rel_by_rel_extent_in_every_layer() {
        // `Inkling2LoopRelativeBias.proj = nn.Parameter(torch.empty(d_rel, rel_extent))` (tf_modeling_inkling2_loop.py:258). The
        // recipe reads `rel_extent`, not `kv_dim`. Both are 1024 in this recipe and `Inkling2Config` refuses any other
        // `rel_extent`, so the value cannot tell the two apart; the test pins the shape to the config's own field.
        let c = real();
        assert_eq!(c.rel_extent, 1024);
        let r = main_recipe(&c);
        for l in 0..c.layers {
            let name = format!("{TRUNK}.layers.{l}.attn.rel_logits_proj.proj");
            let p = r.plain.iter().find(|p| p.name == name).unwrap();
            assert_eq!(p.shape, vec![c.d_rel, c.rel_extent], "{name}");
        }
    }

    #[test]
    fn the_sidecar_is_54_bf16_or_141_mixed_tensors() {
        let c = real();
        let bf16 = sidecar_recipe(&c, SidecarMode::Bf16Plain);
        assert_eq!((bf16.plain.len(), bf16.groups.len(), bf16.tensor_count()), (54, 0, SIDECAR_BF16_TENSORS));
        let exl3 = sidecar_recipe(&c, SidecarMode::Exl3);
        assert_eq!(exl3.groups.len(), SIDECAR_LINEARS, "3 layers x 9 + rnn_proj + hidden_out");
        assert_eq!(exl3.plain.len(), SIDECAR_PLAIN);
        assert_eq!(exl3.tensor_count(), SIDECAR_EXL3_TENSORS);
        assert!(exl3.plain.iter().any(|p| p.name == "markov_head.markov_w1.weight" && p.shape == vec![201_024, 256]));
        for g in &exl3.groups {
            assert_eq!((g.k % 128, g.n % 128), (0, 0), "{} is 128-aligned", g.name);
        }
    }

    #[test]
    fn the_vision_bytes_are_the_checkpoints_and_the_exl3_tower_is_the_trellis_formula() {
        // BF16: 422 tensors, 636,512,256 bytes (0.5928 GiB), read from the source headers
        assert_eq!(vision_pack_bytes(&bf16_vision()), 636_512_256);
        // EXL3 at 6 bits: 140 linears (k n x 6 / 8 bytes of trellis, plus scales and markers) and the 282 plain tensors
        // 23 layers x (4 attention 1024 x 1024 + c_fc and c_proj at 4096 x 1024) + proj_in 4096 x 4096 + proj_out 2304 x 4096
        let linears: u64 = 23 * 4 * 1024 * 1024 + 23 * 2 * 1024 * 4096 + 4096 * 4096 + 2304 * 4096;
        assert_eq!(linears, 315_621_376);
        assert_eq!(vision_pack_bytes(&real()), 242_863_152);
        assert_eq!(group_bytes(1024, 1024, 12), 1024 * 1024 * 6 / 8 + 2 * 1024 + 2 * 1024 + 4);
    }

    #[test]
    fn a_pack_that_matches_the_recipe_passes_and_the_vision_mode_decides_which_recipe_it_is() {
        let c = real();
        let main = synthetic_main(&c, 12);
        assert_eq!(main.tensors.len(), 38_787);
        check_main(&c, &main).unwrap();
        let plain = bf16_vision();
        assert!(check_main(&plain, &main).is_err(), "an EXL3 tower is not a BF16 tower");
        check_main(&plain, &synthetic_main(&plain, 12)).unwrap();

        // A minimal sanitized `{"quant_method": "exl3"}` config (no `vision_bits` key) auto-detects either tower mode.
        let mut v: serde_json::Value = serde_json::from_str(crate::families::inkling2_loop::config::tests::CONFIG).unwrap();
        v["quantization_config"].as_object_mut().unwrap().remove("vision_bits");
        let auto = Inkling2Config::from_json(&v).unwrap();
        assert!(!auto.vision_bits_declared());
        check_main(&auto, &main).unwrap();
        check_main(&auto, &synthetic_main(&plain, 12)).unwrap();
    }

    #[test]
    fn every_width_in_bits_all_twice_is_accepted_and_others_are_refused() {
        let c = real();
        for twice in Bits::ALL_TWICE {
            check_main(&c, &synthetic_main(&c, twice)).unwrap_or_else(|e| panic!("twice {twice}: {e:?}"));
        }
        let mut bad = synthetic_main(&c, 12);
        let t = bad.tensors.iter_mut().find(|t| t.name == "model.llm.layers.3.mlp.experts.4.up_proj.trellis").unwrap();
        t.shape[2] = 8 * 18; // 9 bits: not in ALL_TWICE
        let errs = check_main(&c, &bad).unwrap_err();
        assert!(errs.iter().any(|e| e.contains("up_proj.trellis") && e.contains("ALL_TWICE")), "{errs:?}");
    }

    #[test]
    fn a_missing_or_stray_tensor_is_named() {
        let c = real();
        let mut m = synthetic_main(&c, 12);
        m.tensors.retain(|t| t.name != "model.llm.layers.6.attn.wq_du.svh");
        m.tensors.push(TensorRow { name: "mtp.fc.weight".into(), dtype: "BF16".into(), shape: vec![1], begin: 0, end: 2 });
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.llm.layers.6.attn.wq_du.svh: missing"), "{errs:?}");
        assert!(errs_contain(&errs, "mtp.fc.weight: not part of the Inkling-2 recipe"), "{errs:?}");
    }

    #[test]
    fn a_wrong_dtype_or_shape_is_named() {
        let c = real();
        let mut m = synthetic_main(&c, 12);
        m.tensors.iter_mut().find(|t| t.name == "model.llm.norm.weight").unwrap().dtype = "F16".into();
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.llm.norm.weight: dtype F16, the recipe needs BF16"), "{errs:?}");
        let mut m = synthetic_main(&c, 12);
        m.tensors.iter_mut().find(|t| t.name == "model.llm.unembed.suh").unwrap().shape = vec![2305];
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "unembed.suh: shape"), "{errs:?}");
    }

    #[test]
    fn the_embedding_must_be_first_at_byte_zero_on_a_64_byte_boundary() {
        let c = real();
        let mut m = synthetic_main(&c, 12);
        m.data_start = 72;
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "64-byte boundary"));
        // the embedding moved to the end of the shard
        let mut m = synthetic_main(&c, 12);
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
    fn an_expert_split_by_another_tensor_or_out_of_order_is_refused() {
        let c = real();
        // one tensor of expert 2.0 moved into the middle of expert 2.1
        let mut m = synthetic_main(&c, 12);
        let i = m.tensors.iter().position(|t| t.name == "model.llm.layers.2.mlp.experts.0.gate_proj.suh").unwrap();
        let moved = m.tensors.remove(i);
        let j = m.tensors.iter().position(|t| t.name == "model.llm.layers.2.mlp.experts.1.gate_proj.trellis").unwrap();
        m.tensors.insert(j + 1, moved);
        relayout(&mut m);
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "expert 2.0: its 12 tensors are not contiguous"));
        // expert 5.1 stored before expert 5.0
        let mut m = synthetic_main(&c, 12);
        let is_e = |t: &TensorRow, e: usize| t.name.starts_with(&format!("model.llm.layers.5.mlp.experts.{e}."));
        let first0 = m.tensors.iter().position(|t| is_e(t, 0)).unwrap();
        let e0: Vec<TensorRow> = m.tensors.iter().filter(|t| is_e(t, 0)).cloned().collect();
        let e1: Vec<TensorRow> = m.tensors.iter().filter(|t| is_e(t, 1)).cloned().collect();
        m.tensors.retain(|t| !is_e(t, 0) && !is_e(t, 1));
        for (k, t) in e1.into_iter().chain(e0).enumerate() {
            m.tensors.insert(first0 + k, t);
        }
        relayout(&mut m);
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "expert 5.1: out of layer-then-expert order"));
    }

    #[test]
    fn the_mul1_marker_is_read_as_the_little_endian_i32_it_is() {
        assert_eq!(MUL1_MARKER as u32, 0x83DC_D12D);
        check_mul1_bytes(&MUL1_MARKER.to_le_bytes()).unwrap();
        assert!(check_mul1_bytes(&0i32.to_le_bytes()).unwrap_err().contains("codebook marker"));
        assert!(check_mul1_bytes(&[0, 0]).unwrap_err().contains("holds 2 bytes"));
    }

    /// Split a single-shard pack into two shards, the second starting at the tensor named `first_of_b`. Each shard keeps its own
    /// data section (the offsets of the second are rebased to its start), so the pair is what a 2-shard pack looks like.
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

    #[test]
    fn a_two_shard_pack_is_the_same_recipe_when_no_expert_straddles_the_boundary() {
        let c = real();
        let [s1, s2] = split_at(&synthetic_main(&c, 12), "model.llm.layers.12.mlp.experts.0.gate_proj.trellis");
        assert_eq!(s1.tensors.len() + s2.tensors.len(), 38_787, "every tensor is in exactly one shard");
        check_main_shards(&c, &[s1, s2], PackLayout::Canonical).unwrap();
    }

    #[test]
    fn an_expert_split_across_two_shards_is_refused_by_name_and_so_is_a_shard_not_first_in_order() {
        let c = real();
        let [s1, s2] = split_at(&synthetic_main(&c, 12), "model.llm.layers.12.mlp.experts.0.up_proj.trellis");
        let errs = check_main_shards(&c, &[s1.clone(), s2.clone()], PackLayout::Canonical).unwrap_err();
        assert!(errs_contain(&errs, "expert 12.0: its 12 tensors are split across shards"), "{errs:?}");
        // the embedding must open the first shard: a pair with the shards swapped is refused
        let errs = check_main_shards(&c, &[s2, s1], PackLayout::Canonical).unwrap_err();
        assert!(errs_contain(&errs, "must be the first tensor of model-00002-of-00002"), "{errs:?}");
    }

    #[test]
    fn the_headers_parse_into_rows_sorted_by_offset_and_bad_offsets_are_refused() {
        let map: BTreeMap<String, Value> = [
            (
                "model.llm.norm.weight".to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [2304], "data_offsets": [4608, 9216]}),
            ),
            (
                "model.llm.embed.weight".to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [1, 2304], "data_offsets": [0, 4608]}),
            ),
        ]
        .into_iter()
        .collect();
        let s = rows_from_header("x.safetensors", 100, &map).unwrap();
        assert_eq!(s.data_start, 108);
        assert_eq!(s.tensors[0].name, "model.llm.embed.weight");
        assert_eq!(s.tensors[1].bytes(), 4608);
        let bad: BTreeMap<String, Value> =
            [("a".to_string(), serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [4, 2]}))].into_iter().collect();
        assert!(rows_from_header("x", 0, &bad).unwrap_err().contains("before its start"));
    }

    /// A temporary directory holding `files`, removed when dropped.
    struct TmpPack(PathBuf);
    impl TmpPack {
        fn new(files: &[(&str, &str)]) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "inkling2-pack-format-{}-{:x}",
                std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            for (name, text) in files {
                std::fs::write(dir.join(name), text).unwrap();
            }
            TmpPack(dir)
        }
    }
    impl Drop for TmpPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_pack_layout_is_read_from_pack_format_json() {
        let none = TmpPack::new(&[]);
        assert_eq!(pack_layout(&none.0).unwrap(), PackLayout::Canonical);
        assert_eq!(head_sidecar_dir(&none.0).unwrap(), None, "a canonical pack has no head sidecar");
        let declared = TmpPack::new(&[(
            PACK_FORMAT,
            &format!("{{\"schema\":\"{HEAD_SIDECAR_SCHEMA}\",\"output_head_index\":\"head/model.safetensors.index.json\"}}"),
        )]);
        assert_eq!(pack_layout(&declared.0).unwrap(), PackLayout::HeadSidecar);
        assert_eq!(head_sidecar_dir(&declared.0).unwrap(), Some(declared.0.join("head")));
        let headless = TmpPack::new(&[(PACK_FORMAT, &format!("{{\"schema\":\"{HEAD_SIDECAR_SCHEMA}\"}}"))]);
        let e = pack_layout(&headless.0).unwrap_err();
        assert!(e.contains(PACK_FORMAT) && e.contains("output_head_index"), "{e}");
        let other = TmpPack::new(&[(PACK_FORMAT, "{\"schema\":\"something-else\"}")]);
        let e = pack_layout(&other.0).unwrap_err();
        assert!(e.contains(PACK_FORMAT) && e.contains("something-else"), "{e}");
        let malformed = TmpPack::new(&[(PACK_FORMAT, "{not json")]);
        assert!(pack_layout(&malformed.0).unwrap_err().contains(PACK_FORMAT));
    }

    /// The head-sidecar layout: the main shards hold no LM head, their data sections are only 8-byte aligned and the embedding
    /// is wherever the packer put it; the head is the one EXL3 group of its own indexed directory at its own padded width.
    /// Only those two packer conventions are relaxed; the closed-world content check and the expert layout rules stay, and a
    /// canonical pack is still held to every rule.
    #[test]
    fn the_head_sidecar_layout_moves_the_head_and_relaxes_only_the_packer_conventions() {
        let c = real();
        let mut m = synthetic_main(&c, 12);
        m.tensors.retain(|t| !t.name.starts_with(UNEMBED));
        let emb = m.tensors.iter().position(|t| t.name == EMBED_WEIGHT).unwrap();
        let e = m.tensors.remove(emb);
        m.tensors.push(e);
        relayout(&mut m);
        m.data_start = 186_072;
        let one = [m];
        let errs = check_main_shards(&c, &one, PackLayout::Canonical).unwrap_err();
        assert!(
            errs_contain(&errs, "64-byte boundary")
                && errs_contain(&errs, "must be the first tensor")
                && errs_contain(&errs, "unembed"),
            "{errs:?}"
        );
        check_main_shards(&c, &one, PackLayout::HeadSidecar).unwrap();
        // the expert layout rules are not relaxed
        let mut shuffled = one[0].clone();
        let a = shuffled.tensors.iter().position(|t| t.name.ends_with(".mlp.experts.0.gate_proj.trellis")).unwrap();
        let b = shuffled.tensors.iter().position(|t| t.name.ends_with(".mlp.experts.1.down_proj.mul1")).unwrap();
        shuffled.tensors.swap(a, b);
        relayout(&mut shuffled);
        let errs = check_main_shards(&c, &[shuffled], PackLayout::HeadSidecar).unwrap_err();
        assert!(errs_contain(&errs, "expert 0.0"), "{errs:?}");
        // the head sidecar: exactly the one group, at a width that is a multiple of 128 holding the unpadded vocabulary
        let h = lay_out(186_072, &[], &[Group { name: UNEMBED.into(), k: c.hidden, n: 200_064 }], 8);
        assert_eq!(check_head_sidecar(&c, std::slice::from_ref(&h)).unwrap(), 200_064);
        for bad in [199_936usize, 200_000, 202_240] {
            let h = lay_out(8, &[], &[Group { name: UNEMBED.into(), k: c.hidden, n: bad }], 8);
            let errs = check_head_sidecar(&c, std::slice::from_ref(&h)).unwrap_err();
            assert!(errs.iter().any(|e| e.contains("width")), "{bad}: {errs:?}");
        }
        let wide = lay_out(8, &[], &[Group { name: UNEMBED.into(), k: c.hidden, n: c.lm_head_width() }], 8);
        check_head_sidecar(&c, std::slice::from_ref(&wide)).unwrap();
        let mut extra = lay_out(8, &[], &[Group { name: UNEMBED.into(), k: c.hidden, n: 200_064 }], 8);
        extra.tensors.push(TensorRow {
            name: "model.llm.unembed.bias".into(),
            dtype: "BF16".into(),
            shape: vec![1],
            begin: 0,
            end: 2,
        });
        relayout(&mut extra);
        assert!(
            check_head_sidecar(&c, std::slice::from_ref(&extra)).unwrap_err().iter().any(|e| e.contains("unembed.bias")),
            "closed world"
        );
    }
}
