//! The tensors of an LFM3-1.7B / LFM3-VL-2B EXL3 pack, checked against the
//! pack's own safetensors headers before a byte of weight is read.
//!
//! Both checkpoints carry the same 143 EXL3 groups (142 text-body linears plus
//! the top-level untied `lm_head`) and 144 plain BF16 text tensors; the VL
//! checkpoint adds 132 plain BF16 `model.vision_tower.*` tensors and 6 plain
//! BF16 `model.multi_modal_projector.*` tensors (`INTERFACES.md` §3).
//!
//! Every EXL3 group is four tensors in shard order `suh | svh | mul1 | trellis`:
//!
//! * `.suh` — `F16 [k]` (input scales)
//! * `.svh` — `F16 [n]` (output scales)
//! * `.mul1` — `I32` 0-dim scalar holding the codebook marker `0x83DCD12D`
//! * `.trellis` — `I16 [k / 16, n / 16, 16 * bits]` (`Bits::ALL_TWICE` widths)
//!
//! The group's `[k, n]` is `[in_features, out_features]`; the source tensor is
//! stored `[n, k]`, so `k = shape[1]`, `n = shape[0]` and no transpose is applied.
//!
//! Shards are 64-byte aligned (`(8 + len(header)) % 64 == 0`) and the embedding
//! is the first tensor of shard 1 at `data_offsets[0] == 0`.
//!
//! The check is closed-world: a tensor the recipe does not claim is an error, and
//! so is a claimed tensor that is missing, of the wrong dtype, or of the wrong
//! shape. Every error names its tensor.

use super::config::{Lfm3Config, VISION_HIDDEN};
use crate::pack_layout::{Dtype, Entry, PackLayout, Rule};
use gb_exl3::Bits;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Every tensor's data starts on this byte boundary (plus the 8-byte header length).
pub const TENSOR_ALIGN: u64 = 64;
/// The index mapping every pack tensor to its shard.
pub const MODEL_INDEX: &str = "model.safetensors.index.json";
/// The single-file shard name used by the canonical `testdata` packs.
pub const SINGLE_SHARD: &str = "model.safetensors";
/// The single-file shard name used by the Hugging Face save format.
pub const SINGLE_SHARD_NUMBERED: &str = "model-00001-of-00001.safetensors";
/// The four tensors of one EXL3 group, in the shard order `INTERFACES.md` §3.3 states.
pub const GROUP_PARTS: [&str; 4] = ["suh", "svh", "mul1", "trellis"];
/// The `.mul1` codebook marker: `0x83DCD12D` as a little-endian I32.
pub const MUL1_MARKER: i32 = -2_082_680_531;
/// Vision tower key prefix (VL only).
pub const VISION_PREFIX: &str = "model.vision_tower.";
/// Multimodal projector key prefix (VL only).
pub const PROJECTOR_PREFIX: &str = "model.multi_modal_projector.";
/// The untied head's group key (top level for both checkpoints).
pub const LM_HEAD: &str = "lm_head";
/// EXL3 groups per text trunk: 142 body linears + `lm_head`.
pub const EXL3_GROUPS: usize = 143;
/// Plain BF16 text tensors per checkpoint.
pub const TEXT_PLAIN_TENSORS: usize = 144;
/// Vision tower plain BF16 tensors (VL only).
pub const VISION_TENSORS: usize = 132;
/// Projector plain BF16 tensors (VL only).
pub const PROJECTOR_TENSORS: usize = 6;

/// Bytes an EXL3 group's four tensors take at `bits` whole bits per weight:
/// `trellis = k * n * bits / 8`, `suh = 2 * k`, `svh = 2 * n`, `mul1 = 4`.
pub fn group_bytes(k: usize, n: usize, bits: usize) -> u64 {
    (k as u64) * (n as u64) * (bits as u64) / 8 + 2 * k as u64 + 2 * n as u64 + 4
}

/// Bytes a plain tensor's shape takes in `dtype`.
pub fn plain_bytes(dtype: &str, shape: &[usize]) -> u64 {
    let n: u64 = shape.iter().map(|&d| d as u64).product();
    n * gb_exl3::checkpoint::dtype_size(dtype).unwrap_or(0)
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

/// Parse a shard's header as `gb_exl3::checkpoint::read_header_checked` returns it. `header_bytes` is the JSON length (the value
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
    let (header_bytes, data_len, header) =
        gb_exl3::checkpoint::read_header_checked(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("?");
    let rows = rows_from_header(file, header_bytes, &header)?;
    for t in &rows.tensors {
        if t.end > data_len {
            return Err(format!("{}: {}: data_offsets end {} is past the {data_len} data bytes", file, t.name, t.end));
        }
    }
    Ok(rows)
}

/// The shard file of a pack with no index: `model.safetensors` if present, else `model-00001-of-00001.safetensors`.
pub fn single_shard_name(dir: &Path) -> Option<&'static str> {
    if dir.join(SINGLE_SHARD).is_file() {
        Some(SINGLE_SHARD)
    } else if dir.join(SINGLE_SHARD_NUMBERED).is_file() {
        Some(SINGLE_SHARD_NUMBERED)
    } else {
        None
    }
}

/// Read the main shards of the pack at `dir` in shard order: the shards its index names, or the single shard when there is no
/// index. The index must agree with the headers: each header tensor is in the shard the index names for it, every indexed
/// tensor is present, `metadata.total_size` is the payload, and no other `model-*.safetensors` file sits beside them.
pub fn read_main(dir: &Path) -> Result<Vec<ShardRows>, String> {
    read_indexed(dir)
}

/// The shards an indexed directory holds, in shard order: the shards `model.safetensors.index.json` names, or the single shard
/// when there is no index.
pub fn read_indexed(dir: &Path) -> Result<Vec<ShardRows>, String> {
    let index_path = dir.join(MODEL_INDEX);
    if !index_path.is_file() {
        let Some(single) = single_shard_name(dir) else {
            return Err(format!(
                "{}: the main shard is missing ({SINGLE_SHARD}, {SINGLE_SHARD_NUMBERED} and {MODEL_INDEX} are all absent)",
                dir.display()
            ));
        };
        return Ok(vec![read_shard(&dir.join(single))?]);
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

/// Parse a census header fixture (`{ "<shard file>": { "<tensor>": {dtype, shape, data_offsets} } }`) into shard rows with a
/// 64-byte-aligned synthetic data section. Used by tests and offline tools; never a substitute for [`read_main`] on a pack.
pub fn shards_from_fixture(text: &str) -> Result<Vec<ShardRows>, String> {
    let root: Value = serde_json::from_str(text).map_err(|e| format!("header fixture: {e}"))?;
    let obj = root.as_object().ok_or("header fixture: not a JSON object")?;
    let mut shards = Vec::with_capacity(obj.len());
    for (file, value) in obj {
        let map = value
            .as_object()
            .ok_or_else(|| format!("header fixture: {file} is not a tensor map"))?
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        shards.push(rows_from_header(file, TENSOR_ALIGN - 8, &map)?);
    }
    shards.sort_by(|a, b| a.file.cmp(&b.file));
    Ok(shards)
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
        debug_assert_eq!((k % 128, n % 128), (0, 0), "{name}: LFM3 EXL3 groups are 128-aligned");
        self.groups.push(Group { name, k, n });
    }
    /// Tensors the shard holds under this recipe: the plain ones plus four for each group.
    pub fn tensor_count(&self) -> usize {
        self.plain.len() + 4 * self.groups.len()
    }
}

/// The recipe of `cfg`'s pack: 143 EXL3 groups (142 text body + top-level `lm_head`), 144 plain BF16 text tensors, and for the
/// VL checkpoint 138 more plain BF16 vision-tower and projector tensors.
pub fn main_recipe(cfg: &Lfm3Config) -> Recipe {
    let mut r = Recipe::default();
    let p = cfg.text_prefix();
    let (h, inter, v) = (cfg.hidden, cfg.intermediate, cfg.vocab);
    let kv_dim = cfg.kv_dim();

    // ---- plain BF16 text tensors (144)
    r.add_plain(format!("{p}embed_tokens.weight"), "BF16", &[v, h]);
    r.add_plain(format!("{p}embedding_norm.weight"), "BF16", &[h]);
    for l in 0..cfg.layers {
        let base = format!("{p}layers.{l}");
        for n in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"] {
            r.add_plain(format!("{base}.{n}.weight"), "BF16", &[h]);
        }
        if cfg.attention_layers().contains(&l) {
            r.add_plain(format!("{base}.self_attn.q_norm.weight"), "BF16", &[cfg.head_dim]);
            r.add_plain(format!("{base}.self_attn.k_norm.weight"), "BF16", &[cfg.head_dim]);
            r.add_plain(format!("{base}.self_attn.gate_proj.weight"), "BF16", &[cfg.heads, h]);
        }
        if cfg.conv_layers().contains(&l) {
            r.add_plain(format!("{base}.conv.conv.weight"), "BF16", &[h, 1, cfg.conv_l_cache]);
        }
    }

    // ---- EXL3 body groups: conv (26), attention (44), FFN (72), then the untied head (1)
    for l in cfg.conv_layers() {
        let base = format!("{p}layers.{l}.conv");
        r.add_group(format!("{base}.in_proj"), h, cfg.conv_channels());
        r.add_group(format!("{base}.out_proj"), h, h);
    }
    for l in cfg.attention_layers() {
        let base = format!("{p}layers.{l}.self_attn");
        r.add_group(format!("{base}.q_proj"), h, cfg.q_dim());
        r.add_group(format!("{base}.k_proj"), h, kv_dim);
        r.add_group(format!("{base}.v_proj"), h, kv_dim);
        r.add_group(format!("{base}.o_proj"), cfg.q_dim(), h);
    }
    for l in 0..cfg.layers {
        let base = format!("{p}layers.{l}.feed_forward");
        r.add_group(format!("{base}.w1"), h, inter);
        r.add_group(format!("{base}.w3"), h, inter);
        r.add_group(format!("{base}.w2"), inter, h);
    }
    r.add_group(LM_HEAD.to_string(), h, v);

    // ---- vision tower and projector (VL only): 132 + 6 plain BF16 tensors
    if let Some(vc) = &cfg.vision {
        r.add_plain(
            format!("{VISION_PREFIX}patchifier.weight"),
            "BF16",
            &[vc.hidden, vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size],
        );
        r.add_plain(format!("{VISION_PREFIX}embedding_norm.weight"), "BF16", &[vc.hidden]);
        for l in 0..vc.layers {
            let base = format!("{VISION_PREFIX}layers.{l}");
            r.add_plain(format!("{base}.operator_norm.weight"), "BF16", &[vc.hidden]);
            r.add_plain(format!("{base}.ffn_norm.weight"), "BF16", &[vc.hidden]);
            if vc.conv_layers().contains(&l) {
                r.add_plain(format!("{base}.conv.in_proj.weight"), "BF16", &[3 * vc.hidden, vc.hidden]);
                r.add_plain(format!("{base}.conv.out_proj.weight"), "BF16", &[vc.hidden, vc.hidden]);
                r.add_plain(
                    format!("{base}.conv.spatial_conv.weight"),
                    "BF16",
                    &[vc.hidden, 1, vc.conv_kernel_size, vc.conv_kernel_size],
                );
            }
            if vc.full_attn_layers().contains(&l) {
                r.add_plain(format!("{base}.self_attn.q_proj.weight"), "BF16", &[vc.heads * vc.head_dim, vc.hidden]);
                r.add_plain(format!("{base}.self_attn.k_proj.weight"), "BF16", &[vc.kv_heads * vc.head_dim, vc.hidden]);
                r.add_plain(format!("{base}.self_attn.v_proj.weight"), "BF16", &[vc.kv_heads * vc.head_dim, vc.hidden]);
                r.add_plain(format!("{base}.self_attn.out_proj.weight"), "BF16", &[vc.hidden, vc.heads * vc.head_dim]);
                r.add_plain(format!("{base}.self_attn.q_layernorm.weight"), "BF16", &[vc.head_dim]);
                r.add_plain(format!("{base}.self_attn.k_layernorm.weight"), "BF16", &[vc.head_dim]);
            }
            r.add_plain(format!("{base}.feed_forward.w1.weight"), "BF16", &[vc.intermediate, vc.hidden]);
            r.add_plain(format!("{base}.feed_forward.w2.weight"), "BF16", &[vc.hidden, vc.intermediate]);
            r.add_plain(format!("{base}.feed_forward.w3.weight"), "BF16", &[vc.intermediate, vc.hidden]);
        }
    }
    if let Some(pc) = &cfg.projector {
        let ph = pc.hidden_size;
        let pd = cfg.vision.as_ref().map_or(VISION_HIDDEN, |v| v.hidden);
        r.add_plain(format!("{PROJECTOR_PREFIX}layer_norm.weight"), "BF16", &[pd]);
        r.add_plain(format!("{PROJECTOR_PREFIX}layer_norm.bias"), "BF16", &[pd]);
        r.add_plain(format!("{PROJECTOR_PREFIX}linear_1.weight"), "BF16", &[ph, ph]);
        r.add_plain(format!("{PROJECTOR_PREFIX}linear_1.bias"), "BF16", &[ph]);
        r.add_plain(format!("{PROJECTOR_PREFIX}linear_2.weight"), "BF16", &[cfg.hidden, ph]);
        r.add_plain(format!("{PROJECTOR_PREFIX}linear_2.bias"), "BF16", &[cfg.hidden]);
    }
    r
}

/// Tensors in the pack of `cfg` (716 text, 854 VL).
pub fn main_tensor_count(cfg: &Lfm3Config) -> usize {
    main_recipe(cfg).tensor_count()
}

/// The expected pack tensors as `(dtype, shape)` by name at `bits` whole bits per weight.
pub fn expected_tensors(cfg: &Lfm3Config, bits: usize) -> Tensors {
    let r = main_recipe(cfg);
    let mut t = Tensors::new();
    for p in &r.plain {
        t.insert(p.name.clone(), (p.dtype.to_string(), p.shape.clone()));
    }
    for g in &r.groups {
        t.insert(format!("{}.trellis", g.name), ("I16".into(), vec![g.k / 16, g.n / 16, 16 * bits]));
        t.insert(format!("{}.suh", g.name), ("F16".into(), vec![g.k]));
        t.insert(format!("{}.svh", g.name), ("F16".into(), vec![g.n]));
        t.insert(format!("{}.mul1", g.name), ("I32".into(), vec![]));
    }
    t
}

/// Exact pack payload bytes for `cfg` at `bits` whole bits per weight: the sum of every plain tensor's storage and every EXL3
/// group's four parts. At K=8: 2,256,111,676 (text) and 2,634,872,380 (VL).
pub fn pack_payload_bytes(cfg: &Lfm3Config, bits: usize) -> u64 {
    let r = main_recipe(cfg);
    let plain: u64 = r.plain.iter().map(|p| plain_bytes(p.dtype, &p.shape)).sum();
    let groups: u64 = r.groups.iter().map(|g| group_bytes(g.k, g.n, bits)).sum();
    plain + groups
}

/// Bytes of the plain BF16 vision-tower and projector tensors in the VL pack (0 for text): 378,760,704 B for LFM3-VL-2B.
pub fn vision_pack_bytes(cfg: &Lfm3Config) -> u64 {
    main_recipe(cfg)
        .plain
        .iter()
        .filter(|p| p.name.starts_with(VISION_PREFIX) || p.name.starts_with(PROJECTOR_PREFIX))
        .map(|p| plain_bytes(p.dtype, &p.shape))
        .sum()
}

/// The `crate::pack_layout::PackLayout` declaration of `cfg`'s pack, compatible with the loader's closed-world check and the
/// quantizer's `--pack-layout` export.
pub fn pack_layout(cfg: &Lfm3Config) -> PackLayout {
    let r = main_recipe(cfg);
    let role = |name: &str, is_group: bool| -> &'static str {
        if name == LM_HEAD {
            "head"
        } else if name.contains("embed_tokens") {
            "embed"
        } else if name.starts_with(VISION_PREFIX) || name.starts_with(PROJECTOR_PREFIX) {
            "vision"
        } else if name.contains("feed_forward") {
            "mlp"
        } else if name.contains("norm.weight") {
            "norm"
        } else if is_group || name.contains("self_attn") || name.contains(".conv.") {
            "attention"
        } else {
            "mlp"
        }
    };
    let mut entries = Vec::with_capacity(r.groups.len() + r.plain.len());
    // in the shard order `check_main_shards` asks for: the plain tensors, the embedding the first of them, then the groups
    for p in &r.plain {
        entries.push(Entry {
            role: role(&p.name, false),
            rule: Rule::Stored { name: p.name.clone(), dtype: Dtype::Exactly(p.dtype), shape: p.shape.clone() },
        });
    }
    for g in &r.groups {
        entries.push(Entry {
            role: role(&g.name, true),
            rule: Rule::Exl3 { name: g.name.clone(), k: g.k, n: g.n, note: None, source_rows: None },
        });
    }
    PackLayout {
        family: "lfm3",
        recipe: if cfg.is_vl() { "LFM3-VL" } else { "LFM3" },
        entries,
        stray_exempt: vec![],
        stray_summary: true,
    }
}

// ------------------------------------------------------------------------------------------------ checking

/// `(dtype, shape)` by name, as a header states them.
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

/// Every tensor of `shards` by name. A name held twice, in one shard or two, is an error.
pub fn tensor_map(shards: &[ShardRows]) -> Result<Tensors, String> {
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
                    self.errors.push(format!("{tr}: shape {sh:?}, the recipe needs [{}, {}, 16 x bits]", k / 16, n / 16));
                } else if Bits::from_trellis_last(sh[2]).is_none() {
                    self.errors.push(format!("{tr}: last dimension {} is not 16 x a width in Bits::ALL_TWICE", sh[2]));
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
            self.errors.push(format!("{n}: not part of the LFM3 recipe"));
        }
        if stray.len() > 5 {
            self.errors.push(format!("... and {} more tensors outside the recipe", stray.len() - 5));
        }
    }
}

/// Check one main shard (a single-file pack) against `cfg`'s recipe: see [`check_main_shards`].
pub fn check_main(cfg: &Lfm3Config, main: &ShardRows) -> Result<(), Vec<String>> {
    check_main_shards(cfg, std::slice::from_ref(main))
}

/// Check the main shards, in shard order, against `cfg`'s recipe: every tensor, the closed world across all of them, and the
/// layout (`INTERFACES.md` §3.3): every shard's data section is 64-byte aligned, the embedding is the first tensor of shard 1
/// at data offset 0, and each EXL3 group's four parts are contiguous in shard order `suh | svh | mul1 | trellis`.
pub fn check_main_shards(cfg: &Lfm3Config, shards: &[ShardRows]) -> Result<(), Vec<String>> {
    let recipe = main_recipe(cfg);
    let t = tensor_map(shards).map_err(|e| vec![e])?;
    let mut ck = Check { t: &t, errors: Vec::new(), claimed: BTreeSet::new() };
    ck.check(&recipe);
    ck.closed_world();
    let mut errors = ck.errors;
    check_layout(cfg, &recipe, shards, &mut errors);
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

/// The layout rules of the main shards, in shard order.
fn check_layout(cfg: &Lfm3Config, recipe: &Recipe, shards: &[ShardRows], errors: &mut Vec<String>) {
    for s in shards {
        if s.data_start % TENSOR_ALIGN != 0 {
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
    let embed = format!("{}embed_tokens.weight", cfg.text_prefix());
    let first = shards.first().and_then(|s| {
        let mut order: Vec<&TensorRow> = s.tensors.iter().collect();
        order.sort_by_key(|t| t.begin);
        order.first().map(|t| (s, *t))
    });
    match first {
        Some((_, t)) if t.name == embed && t.begin == 0 => {}
        Some((s, _)) => layout_error(errors, format!("{embed}: must be the first tensor of {} at data offset 0", s.file)),
        None => layout_error(errors, format!("{embed}: no main shard holds it")),
    }
    let next_pos = |(s, i): (usize, usize)| -> Option<(usize, usize)> {
        if i + 1 < shards.get(s).map_or(0, |sh| sh.tensors.len()) {
            Some((s, i + 1))
        } else if s + 1 < shards.len() {
            Some((s + 1, 0))
        } else {
            None
        }
    };
    for g in &recipe.groups {
        let mut parts = Vec::with_capacity(GROUP_PARTS.len());
        let mut complete = true;
        for part in GROUP_PARTS {
            match pos.get(format!("{}.{part}", g.name).as_str()) {
                Some(&p) => parts.push((part, p)),
                None => {
                    complete = false;
                    break;
                }
            }
        }
        if !complete {
            continue; // the closed-world check names the missing tensor
        }
        for k in 0..parts.len() - 1 {
            if next_pos(parts[k].1) != Some(parts[k + 1].1) {
                layout_error(
                    errors,
                    format!(
                        "{}: EXL3 group parts are not contiguous in shard order suh | svh | mul1 | trellis ({} then {})",
                        g.name,
                        parts[k].0,
                        parts[k + 1].0
                    ),
                );
                break;
            }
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
    use super::super::config::tests::{real, real_vl};
    use super::*;
    use std::path::PathBuf;

    fn template(cfg: &Lfm3Config, bits_twice: u8) -> ShardRows {
        let r = main_recipe(cfg);
        lay_out(SINGLE_SHARD, TENSOR_ALIGN, &r.plain, &r.groups, bits_twice)
    }

    pub fn synthetic_main(cfg: &Lfm3Config, bits_twice: u8) -> ShardRows {
        template(cfg, bits_twice)
    }

    /// Lay out the rows of a recipe in the pack's order (embedding first, the other plains next, then the groups with their
    /// parts in `GROUP_PARTS` order), with offsets assigned in that order.
    pub fn lay_out(file: &str, data_start: u64, plain: &[Plain], groups: &[Group], bits_twice: u8) -> ShardRows {
        let mut rows: Vec<(String, String, Vec<usize>, u64)> = Vec::new();
        let mut plain: Vec<&Plain> = plain.iter().collect();
        plain.sort_by_key(|p| !p.name.ends_with("embed_tokens.weight"));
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
            let words = 8 * bits_twice as usize;
            rows.push((format!("{}.suh", g.name), "F16".into(), vec![g.k], 2 * g.k as u64));
            rows.push((format!("{}.svh", g.name), "F16".into(), vec![g.n], 2 * g.n as u64));
            rows.push((format!("{}.mul1", g.name), "I32".into(), vec![], 4));
            rows.push((
                format!("{}.trellis", g.name),
                "I16".into(),
                vec![g.k / 16, g.n / 16, words],
                2 * (g.k / 16) as u64 * (g.n / 16) as u64 * words as u64,
            ));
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
        ShardRows { file: file.to_string(), data_start, tensors }
    }

    fn errs_contain(errs: &[String], needle: &str) -> bool {
        errs.iter().any(|e| e.contains(needle))
    }

    #[test]
    fn the_recipe_counts_and_bytes_are_the_documented_census() {
        let c = real();
        let r = main_recipe(&c);
        assert_eq!(r.groups.len(), EXL3_GROUPS);
        assert_eq!((r.plain.len(), r.tensor_count()), (TEXT_PLAIN_TENSORS, 716));
        assert_eq!(r.groups.iter().filter(|g| g.name == "lm_head").count(), 1);
        assert_eq!(r.groups.iter().filter(|g| g.name.starts_with("model.layers.") && g.name.contains(".conv.")).count(), 26);
        assert_eq!(r.groups.iter().filter(|g| g.name.contains(".self_attn.")).count(), 44);
        assert_eq!(r.groups.iter().filter(|g| g.name.contains(".feed_forward.")).count(), 72);
        assert!(r.groups.iter().all(|g| g.k % 128 == 0 && g.n % 128 == 0), "every group is 128-aligned");
        assert_eq!(pack_payload_bytes(&c, 8), 2_256_111_676);
        assert_eq!(main_tensor_count(&c), 716);
        assert_eq!(vision_pack_bytes(&c), 0);

        let v = real_vl();
        let rv = main_recipe(&v);
        assert_eq!(rv.groups.len(), EXL3_GROUPS);
        assert_eq!(
            (rv.plain.len(), rv.tensor_count(), main_tensor_count(&v)),
            (TEXT_PLAIN_TENSORS + VISION_TENSORS + PROJECTOR_TENSORS, 854, 854)
        );
        assert_eq!(rv.plain.iter().filter(|p| p.name.starts_with(VISION_PREFIX)).count(), VISION_TENSORS);
        assert_eq!(rv.plain.iter().filter(|p| p.name.starts_with(PROJECTOR_PREFIX)).count(), PROJECTOR_TENSORS);
        assert_eq!(pack_payload_bytes(&v, 8), 2_634_872_380);
        assert_eq!(vision_pack_bytes(&v), 328_412_672 + 50_348_032);
        assert!(rv.groups.iter().all(|g| !g.name.starts_with("model.vision_tower.")));
    }

    #[test]
    fn the_group_byte_formula_is_the_table_in_the_contract() {
        assert_eq!(group_bytes(2048, 7680, 8), 15_748_100);
        assert_eq!(group_bytes(7680, 2048, 8), 15_748_100);
        assert_eq!(group_bytes(2048, 6144, 8), 12_599_300);
        assert_eq!(group_bytes(2048, 2048, 8), 4_202_500);
        assert_eq!(group_bytes(2048, 512, 8), 1_053_700);
        assert_eq!(group_bytes(2048, 128_000, 8), 262_404_100);
        // per-group census: 48 x 7680 + 24 x 2048 + 13 x 6144 + 35 x 2048 + 22 x 512 + 1 head = 143 groups
        assert_eq!(48 + 24 + 13 + 35 + 22 + 1, EXL3_GROUPS);
        let text_only = real();
        let r = main_recipe(&text_only);
        assert_eq!(r.groups.iter().filter(|g| (g.k, g.n) == (2048, 7680)).count(), 48);
        assert_eq!(r.groups.iter().filter(|g| (g.k, g.n) == (7680, 2048)).count(), 24);
        assert_eq!(r.groups.iter().filter(|g| (g.k, g.n) == (2048, 6144)).count(), 13);
        assert_eq!(r.groups.iter().filter(|g| matches!((g.k, g.n), (2048, 2048))).count(), 35);
        assert_eq!(r.groups.iter().filter(|g| (g.k, g.n) == (2048, 512)).count(), 22);
        assert_eq!(r.groups.iter().filter(|g| (g.k, g.n) == (2048, 128_000)).count(), 1);
    }

    #[test]
    fn the_trunk_partition_is_the_checkpoint_census() {
        let c = real();
        let r = main_recipe(&c);
        let p = "model.";
        let has = |n: &str| r.plain.iter().any(|x| x.name == n);
        assert!(has(&format!("{p}embed_tokens.weight")));
        assert!(has(&format!("{p}embedding_norm.weight")));
        let norms = r.plain.iter().filter(|x| x.name.ends_with(".weight") && x.shape == vec![2048]).count();
        // embedding_norm + 24 x 4 sandwich norms
        assert_eq!(norms, 1 + 96);
        assert_eq!(r.plain.iter().filter(|x| x.name.contains(".self_attn.q_norm.")).count(), 11);
        assert_eq!(r.plain.iter().filter(|x| x.name.contains(".self_attn.k_norm.")).count(), 11);
        assert_eq!(r.plain.iter().filter(|x| x.name.contains(".self_attn.gate_proj.")).count(), 11);
        assert!(r.plain.iter().filter(|x| x.name.contains(".self_attn.gate_proj.")).all(|x| x.shape == vec![16, 2048]));
        assert_eq!(r.plain.iter().filter(|x| x.name.contains(".conv.conv.weight")).count(), 13);
        assert!(r.plain.iter().filter(|x| x.name.contains(".conv.conv.weight")).all(|x| x.shape == vec![2048, 1, 7]));
        assert!(has("model.layers.0.conv.conv.weight"));
        assert!(!has("model.layers.2.conv.conv.weight"));
        assert!(has("model.layers.2.self_attn.q_norm.weight"));
        assert!(!has("model.layers.0.self_attn.q_norm.weight"));
        // every density-2 plain tensor is BF16
        assert!(r.plain.iter().all(|x| x.dtype == "BF16"));
        assert_eq!(r.plain.iter().map(|x| plain_bytes(x.dtype, &x.shape)).sum::<u64>(), 525_784_576);
    }

    #[test]
    fn a_pack_that_matches_the_recipe_passes_at_every_width() {
        let c = real();
        for twice in Bits::ALL_TWICE {
            let main = synthetic_main(&c, twice);
            assert_eq!(main.tensors.len(), 716);
            check_main(&c, &main).unwrap_or_else(|e| panic!("twice {twice}: {e:?}"));
        }
        let v = real_vl();
        let main = synthetic_main(&v, 16);
        assert_eq!(main.tensors.len(), 854);
        check_main(&v, &main).unwrap();
        // a text pack is not a VL pack and vice versa
        assert!(check_main(&c, &main).is_err());
        assert!(check_main(&v, &synthetic_main(&c, 16)).is_err());
    }

    #[test]
    fn every_group_part_and_plain_tensor_is_named_when_wrong() {
        let c = real();
        let mut m = synthetic_main(&c, 16);
        m.tensors.retain(|t| t.name != "model.layers.6.self_attn.q_proj.svh");
        m.tensors.retain(|t| t.name != "lm_head.mul1");
        m.tensors.push(TensorRow { name: "model.layers.0.nope".into(), dtype: "BF16".into(), shape: vec![1], begin: 0, end: 2 });
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.layers.6.self_attn.q_proj.svh: missing"), "{errs:?}");
        assert!(errs_contain(&errs, "lm_head.mul1: missing"), "{errs:?}");
        assert!(errs_contain(&errs, "model.layers.0.nope: not part of the LFM3 recipe"), "{errs:?}");

        let mut m = synthetic_main(&c, 16);
        m.tensors.iter_mut().find(|t| t.name == "model.embed_tokens.weight").unwrap().dtype = "F16".into();
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.embed_tokens.weight: dtype F16, the recipe needs BF16"), "{errs:?}");

        let mut m = synthetic_main(&c, 16);
        m.tensors.iter_mut().find(|t| t.name == "lm_head.suh").unwrap().shape = vec![2049];
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "lm_head.suh: shape"), "{errs:?}");

        let mut m = synthetic_main(&c, 16);
        m.tensors.iter_mut().find(|t| t.name == "model.layers.3.conv.in_proj.trellis").unwrap().shape[2] = 8 * 18;
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "conv.in_proj.trellis") && errs_contain(&errs, "ALL_TWICE"), "{errs:?}");
    }

    #[test]
    fn the_embedding_must_open_shard_one_on_a_64_byte_boundary() {
        let c = real();
        let mut m = synthetic_main(&c, 16);
        m.data_start = 72;
        assert!(errs_contain(&check_main(&c, &m).unwrap_err(), "64-byte boundary"));
        let mut m = synthetic_main(&c, 16);
        let i = m.tensors.iter().position(|t| t.name == "model.embed_tokens.weight").unwrap();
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
    fn group_parts_must_be_contiguous_in_suh_svh_mul1_trellis_order() {
        let c = real();
        // swap suh and svh of one group
        let mut m = synthetic_main(&c, 16);
        let a = m.tensors.iter().position(|t| t.name == "model.layers.0.conv.in_proj.suh").unwrap();
        let b = m.tensors.iter().position(|t| t.name == "model.layers.0.conv.in_proj.svh").unwrap();
        m.tensors.swap(a, b);
        let mut off = 0u64;
        for t in &mut m.tensors {
            let len = t.end - t.begin;
            t.begin = off;
            t.end = off + len;
            off += len;
        }
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.layers.0.conv.in_proj: EXL3 group parts are not contiguous"), "{errs:?}");
        // a tensor from another group slipped between a group's parts
        let mut m = synthetic_main(&c, 16);
        let i = m.tensors.iter().position(|t| t.name == "model.layers.0.feed_forward.w1.mul1").unwrap();
        let moved = m.tensors.remove(i);
        let j = m.tensors.iter().position(|t| t.name == "model.layers.0.feed_forward.w1.trellis").unwrap();
        m.tensors.insert(j + 1, moved);
        let mut off = 0u64;
        for t in &mut m.tensors {
            let len = t.end - t.begin;
            t.begin = off;
            t.end = off + len;
            off += len;
        }
        let errs = check_main(&c, &m).unwrap_err();
        assert!(errs_contain(&errs, "model.layers.0.feed_forward.w1: EXL3 group parts are not contiguous"), "{errs:?}");
    }

    #[test]
    fn a_two_shard_pack_is_checked_in_order_and_a_swapped_pair_is_refused() {
        let c = real();
        let one = synthetic_main(&c, 16);
        // split between whole groups: first shard = plains + earlier groups, second = the rest
        let cut = one.tensors.iter().position(|t| t.name == "model.layers.6.feed_forward.w1.suh").unwrap();
        let a = one.tensors[..cut].to_vec();
        let base = one.tensors[cut].begin;
        let b: Vec<TensorRow> =
            one.tensors[cut..].iter().map(|t| TensorRow { begin: t.begin - base, end: t.end - base, ..t.clone() }).collect();
        let s1 = ShardRows { file: "model-00001-of-00002.safetensors".into(), data_start: TENSOR_ALIGN, tensors: a };
        let s2 = ShardRows { file: "model-00002-of-00002.safetensors".into(), data_start: TENSOR_ALIGN, tensors: b };
        check_main_shards(&c, &[s1.clone(), s2.clone()]).unwrap();
        // shards swapped: the embedding is not in the first shard
        let errs = check_main_shards(&c, &[s2, s1]).unwrap_err();
        assert!(errs_contain(&errs, "must be the first tensor of model-00002-of-00002"), "{errs:?}");
    }

    #[test]
    fn the_mul1_marker_is_read_as_the_little_endian_i32_it_is() {
        assert_eq!(MUL1_MARKER as u32, 0x83DC_D12D);
        check_mul1_bytes(&MUL1_MARKER.to_le_bytes()).unwrap();
        assert!(check_mul1_bytes(&0i32.to_le_bytes()).unwrap_err().contains("codebook marker"));
        assert!(check_mul1_bytes(&[0, 0]).unwrap_err().contains("holds 2 bytes"));
    }

    #[test]
    fn the_pack_layout_matches_the_recipe_and_the_loader_check() {
        for (cfg, expected_plain) in [(real(), 144usize), (real_vl(), 282usize)] {
            let l = pack_layout(&cfg);
            assert_eq!((l.family, l.recipe), ("lfm3", if cfg.is_vl() { "LFM3-VL" } else { "LFM3" }));
            assert_eq!(l.counts(), (143, expected_plain));
            // a writer that follows the entries puts the embedding first
            assert!(matches!(&l.entries[0].rule, Rule::Stored { name, .. } if name.ends_with("embed_tokens.weight")));
            let t = l.tensors_at(8);
            assert_eq!(t.len(), 4 * 143 + expected_plain);
            let (errs, claimed) = l.check(&t);
            assert!(errs.is_empty(), "{errs:?}");
            assert_eq!(claimed.len(), t.len());
            assert_eq!(t.len(), main_recipe(&cfg).tensor_count());
            assert_eq!(expected_tensors(&cfg, 8), t);
            // the layout's map passes the inventory check when laid out as shards
            let r = main_recipe(&cfg);
            let shard = lay_out(SINGLE_SHARD, TENSOR_ALIGN, &r.plain, &r.groups, 16);
            check_main(&cfg, &shard).unwrap();
        }
    }

    #[test]
    fn the_header_fixtures_parse_into_the_source_tensor_maps() {
        let header_text =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/lfm3/lfm3_1_7b_header.json")).unwrap();
        let shards = shards_from_fixture(&header_text).unwrap();
        assert_eq!(shards.len(), 1);
        assert_eq!(shards[0].tensors.len(), 286);
        assert_eq!(shards[0].tensors[0].name, "model.embed_tokens.weight");
        assert_eq!(shards[0].data_start, TENSOR_ALIGN);
        let vl_header =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/lfm3/lfm3_vl_2b_header.json")).unwrap();
        let shards = shards_from_fixture(&vl_header).unwrap();
        assert_eq!(shards[0].tensors.len(), 424);
        assert!(shards[0].tensors.iter().any(|t| t.name == "model.vision_tower.patchifier.weight"));
        assert!(shards[0].tensors.iter().any(|t| t.name == "model.multi_modal_projector.linear_2.bias"));
    }

    #[test]
    fn rows_from_header_sorts_by_offset_and_refuses_bad_offsets() {
        let map: BTreeMap<String, Value> = [
            (
                "model.embedding_norm.weight".to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [2048], "data_offsets": [4096, 8192]}),
            ),
            (
                "model.embed_tokens.weight".to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [1, 2048], "data_offsets": [0, 4096]}),
            ),
        ]
        .into_iter()
        .collect();
        let s = rows_from_header("x.safetensors", 100, &map).unwrap();
        assert_eq!(s.data_start, 108);
        assert_eq!(s.tensors[0].name, "model.embed_tokens.weight");
        assert_eq!(s.tensors[1].bytes(), 4096);
        let bad: BTreeMap<String, Value> =
            [("a".to_string(), serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [4, 2]}))].into_iter().collect();
        assert!(rows_from_header("x", 0, &bad).unwrap_err().contains("before its start"));
    }

    /// A temporary directory, removed when dropped.
    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "rexl3-lfm3-inventory-{tag}-{}-{:x}",
                std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TmpDir(dir)
        }
        fn write(&self, name: &str, bytes: &[u8]) {
            std::fs::write(self.0.join(name), bytes).unwrap();
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Write a minimal valid safetensors file with one BF16 scalar at data offset 0 and a 64-byte-aligned data section.
    fn tiny_shard(tensor: &str, data_len: usize) -> Vec<u8> {
        let body = serde_json::json!({
            tensor: {"dtype": "BF16", "shape": [data_len / 2], "data_offsets": [0, data_len]}
        });
        let mut header = serde_json::to_string(&body).unwrap().into_bytes();
        while (8 + header.len()) % 64 != 0 {
            header.push(b' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header);
        out.resize(8 + header.len() + data_len, 0);
        out
    }

    #[test]
    fn the_reader_accepts_a_single_shard_in_either_name_and_an_agreeing_index() {
        let dir = TmpDir::new("single");
        dir.write(SINGLE_SHARD, &tiny_shard("model.embed_tokens.weight", 4096));
        let shards = read_main(&dir.0).unwrap();
        assert_eq!((shards.len(), shards[0].file.as_str()), (1, SINGLE_SHARD));
        assert_eq!(shards[0].data_start % TENSOR_ALIGN, 0);
        assert!(shards[0].data_start >= TENSOR_ALIGN);
        assert_eq!(shards[0].tensors[0].bytes(), 4096);

        let dir = TmpDir::new("numbered");
        dir.write(SINGLE_SHARD_NUMBERED, &tiny_shard("model.embed_tokens.weight", 4096));
        let shards = read_main(&dir.0).unwrap();
        assert_eq!(shards[0].file, SINGLE_SHARD_NUMBERED);

        let dir = TmpDir::new("indexed");
        let a = tiny_shard("a", 2);
        let b = tiny_shard("b", 4);
        dir.write("model-00001-of-00002.safetensors", &a);
        dir.write("model-00002-of-00002.safetensors", &b);
        let index = serde_json::json!({
            "metadata": {"total_size": 6},
            "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"},
        });
        dir.write(MODEL_INDEX, index.to_string().as_bytes());
        let shards = read_main(&dir.0).unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[0].file, "model-00001-of-00002.safetensors");
        assert_eq!(shards[1].file, "model-00002-of-00002.safetensors");

        // a wrong total_size and a missing shard name are errors
        let bad = serde_json::json!({
            "metadata": {"total_size": 7},
            "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"},
        });
        dir.write(MODEL_INDEX, bad.to_string().as_bytes());
        assert!(read_main(&dir.0).unwrap_err().contains("total_size"));

        let dir = TmpDir::new("none");
        assert!(read_main(&dir.0).unwrap_err().contains("main shard is missing"));
    }
}
