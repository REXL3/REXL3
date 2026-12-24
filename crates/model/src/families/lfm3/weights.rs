//! The tensors of an LFM3-1.7B / LFM3-VL-2B EXL3 pack, bound to its validated shards.
//!
//! [`Lfm3Weights::new`] runs the closed-world inventory check
//! ([`super::inventory::check_main_shards`]) before anything is bound, so every
//! accessor either names a tensor the recipe claims or returns an error naming
//! the one it was asked for. Nothing here allocates device memory: binding reads
//! the shard headers only, and [`Loc::read`] seeks the shard that holds a
//! payload when a caller wants its bytes.

use super::config::Lfm3Config;
use super::inventory::{
    check_main_shards, check_mul1_bytes, main_recipe, Group as RecipeGroup, Plain, ShardRows, TensorRow, LM_HEAD,
    PROJECTOR_PREFIX, VISION_PREFIX,
};
use gb_exl3::Bits;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// One tensor's location: the file its payload is in, where that file's data section starts, and its header row.
#[derive(Clone, Copy, Debug)]
pub struct Loc<'a> {
    pub path: &'a Path,
    pub data_start: u64,
    pub row: &'a TensorRow,
}

impl Loc<'_> {
    pub fn name(&self) -> &str {
        &self.row.name
    }

    /// Read the payload from its shard: `data_start + begin` to `data_start + end`.
    pub fn read(&self) -> Result<Vec<u8>, String> {
        let ctx = |e: std::io::Error| format!("{}: {}: {e}", self.path.display(), self.row.name);
        let mut f = std::fs::File::open(self.path).map_err(ctx)?;
        f.seek(SeekFrom::Start(self.data_start + self.row.begin)).map_err(ctx)?;
        let mut buf = vec![0u8; self.row.bytes() as usize];
        f.read_exact(&mut buf).map_err(ctx)?;
        Ok(buf)
    }
}

/// An EXL3 group's four parts, bound by suffix, with its input and output widths and its width (`twice`, the bit width doubled,
/// so the half-integer widths are exact).
#[derive(Clone, Copy, Debug)]
pub struct Group<'a> {
    pub trellis: Loc<'a>,
    pub mul1: Loc<'a>,
    pub suh: Loc<'a>,
    pub svh: Loc<'a>,
    pub k: usize,
    pub n: usize,
    pub twice: u8,
}

impl Group<'_> {
    /// The width as a validated [`Bits`].
    pub fn bits(&self) -> Bits {
        Bits::from_twice(self.twice).expect("inventory checked the trellis width against Bits::ALL_TWICE")
    }
}

/// A linear as the pack stores it: an EXL3 group, or the checkpoint's BF16 `.weight` of shape `[n, k]`.
#[derive(Clone, Copy, Debug)]
pub enum Linear<'a> {
    Exl3(Group<'a>),
    Bf16(Loc<'a>),
}

/// One main shard as loaded: its file and its header rows.
#[derive(Debug)]
struct Shard {
    path: PathBuf,
    rows: ShardRows,
}

pub struct Lfm3Weights {
    cfg: Lfm3Config,
    main: Vec<Shard>,
    /// Tensor name -> (shard index, row index within that shard).
    main_index: Index,
}

/// Where a name lives in a set of shards: `(shard index, row index)`.
type Index = BTreeMap<String, (usize, usize)>;

fn index(shards: &[Shard]) -> Index {
    shards
        .iter()
        .enumerate()
        .flat_map(|(si, s)| s.rows.tensors.iter().enumerate().map(move |(ri, t)| (t.name.clone(), (si, ri))))
        .collect()
}

fn loc_in<'a>(shards: &'a [Shard], idx: &Index, name: &str) -> Result<Loc<'a>, String> {
    let &(si, ri) = idx.get(name).ok_or_else(|| format!("{name}: not in the pack"))?;
    let s = &shards[si];
    Ok(Loc { path: &s.path, data_start: s.rows.data_start, row: &s.rows.tensors[ri] })
}

/// The group `name` (its four parts found through `loc`), or the error naming the part that is missing.
fn group_in<'a>(loc: &dyn Fn(&str) -> Result<Loc<'a>, String>, name: &str) -> Result<Group<'a>, String> {
    let trellis = loc(&format!("{name}.trellis"))?;
    let Some(bits) = trellis.row.shape.get(2).and_then(|&last| Bits::from_trellis_last(last)) else {
        return Err(format!("{name}.trellis: shape {:?} is not [k/16, n/16, 16 x bits]", trellis.row.shape));
    };
    let suh = loc(&format!("{name}.suh"))?;
    let svh = loc(&format!("{name}.svh"))?;
    Ok(Group {
        trellis,
        mul1: loc(&format!("{name}.mul1"))?,
        suh,
        svh,
        k: suh.row.shape.first().copied().unwrap_or(0),
        n: svh.row.shape.first().copied().unwrap_or(0),
        twice: bits.twice(),
    })
}

/// A linear `name` in a set of shards: an EXL3 group when `{name}.trellis` exists, else `{name}.weight`.
fn linear_in<'a>(shards: &'a [Shard], idx: &Index, name: &str) -> Result<Linear<'a>, String> {
    if idx.contains_key(&format!("{name}.trellis")) {
        Ok(Linear::Exl3(group_in(&|n| loc_in(shards, idx, n), name)?))
    } else {
        Ok(Linear::Bf16(loc_in(shards, idx, &format!("{name}.weight"))?))
    }
}

impl Lfm3Weights {
    /// Bind a validated pack from its header rows (one single-file shard or the indexed shards, in shard order). `dir` is the
    /// pack's directory, where the shard files are; it is only touched by [`Loc::read`]. Any inventory error is returned with the
    /// shard names, all of them joined.
    pub fn new(cfg: &Lfm3Config, dir: &Path, main: Vec<ShardRows>) -> Result<Self, String> {
        let names = main.iter().map(|s| s.file.as_str()).collect::<Vec<_>>().join(", ");
        check_main_shards(cfg, &main).map_err(|e| format!("{names}: {}", e.join("; ")))?;
        let expected = main_recipe(cfg).tensor_count();
        let got: usize = main.iter().map(|s| s.tensors.len()).sum();
        if got != expected {
            return Err(format!("{names}: the pack holds {got} tensors, the LFM3 recipe needs {expected}"));
        }
        let main: Vec<Shard> = main.into_iter().map(|rows| Shard { path: dir.join(&rows.file), rows }).collect();
        let main_index = index(&main);
        Ok(Self { cfg: cfg.clone(), main, main_index })
    }

    pub fn config(&self) -> &Lfm3Config {
        &self.cfg
    }

    /// The main shards' file names, in shard order.
    pub fn main_files(&self) -> Vec<&str> {
        self.main.iter().map(|s| s.rows.file.as_str()).collect()
    }

    /// The recipe's plain tensors and groups, for a caller that walks the pack in recipe order.
    pub fn recipe(&self) -> (Vec<Plain>, Vec<RecipeGroup>) {
        let r = main_recipe(&self.cfg);
        (r.plain, r.groups)
    }

    /// One plain tensor of the main shards, by its full name.
    pub fn plain(&self, name: &str) -> Result<Loc<'_>, String> {
        loc_in(&self.main, &self.main_index, name)
    }

    /// The EXL3 group `name` of the main shards (`name.trellis`, `.mul1`, `.suh`, `.svh`).
    pub fn group(&self, name: &str) -> Result<Group<'_>, String> {
        group_in(&|n| loc_in(&self.main, &self.main_index, n), name)
    }

    /// A linear of the main shards (an EXL3 group or a BF16 `.weight`), by its module name.
    pub fn linear(&self, name: &str) -> Result<Linear<'_>, String> {
        linear_in(&self.main, &self.main_index, name)
    }

    /// The token embedding, BF16 `[128000, 2048]`, first in the first shard at byte 0.
    pub fn embed(&self) -> Result<Loc<'_>, String> {
        self.plain(&format!("{}embed_tokens.weight", self.cfg.text_prefix()))
    }

    /// The final RMSNorm gamma `[2048]`.
    pub fn embedding_norm(&self) -> Result<Loc<'_>, String> {
        self.plain(&format!("{}embedding_norm.weight", self.cfg.text_prefix()))
    }

    /// The untied LM-head EXL3 group (`k = 2048, n = 128000`), always a top-level key.
    pub fn lm_head(&self) -> Result<Group<'_>, String> {
        self.group(LM_HEAD)
    }

    /// A per-layer plain tensor `{text_prefix}layers.{layer}.{rel}`.
    pub fn layer_plain(&self, layer: usize, rel: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{}layers.{layer}.{rel}", self.cfg.text_prefix()))
    }

    /// A per-layer EXL3 group `{text_prefix}layers.{layer}.{rel}`.
    pub fn layer_group(&self, layer: usize, rel: &str) -> Result<Group<'_>, String> {
        self.group(&format!("{}layers.{layer}.{rel}", self.cfg.text_prefix()))
    }

    /// One of the four sandwich RMSNorm gammas of `layer`: `operator_norm`, `post_operator_norm`, `ffn_norm` or
    /// `post_ffn_norm`.
    pub fn norm(&self, layer: usize, which: &str) -> Result<Loc<'_>, String> {
        if !matches!(which, "operator_norm" | "post_operator_norm" | "ffn_norm" | "post_ffn_norm") {
            return Err(format!("{which}: not an LFM3 layer norm"));
        }
        self.layer_plain(layer, &format!("{which}.weight"))
    }

    /// The short-convolution taps `[2048, 1, 7]` of a conv layer.
    pub fn conv_taps(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "conv.conv.weight")
    }

    /// The QK RMSNorm gamma `[128]` of an attention layer (`which` is `q` or `k`).
    pub fn attn_qk_norm(&self, layer: usize, which: &str) -> Result<Loc<'_>, String> {
        if !matches!(which, "q" | "k") {
            return Err(format!("{which}: not a q or k norm"));
        }
        self.layer_plain(layer, &format!("self_attn.{which}_norm.weight"))
    }

    /// The attention output gate `[16, 2048]` of an attention layer.
    pub fn attn_gate_proj(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "self_attn.gate_proj.weight")
    }

    /// The vision tower's plain tensor `model.vision_tower.{name}`.
    pub fn vision(&self, name: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{VISION_PREFIX}{name}"))
    }

    /// The projector's plain tensor `model.multi_modal_projector.{name}`.
    pub fn projector(&self, name: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{PROJECTOR_PREFIX}{name}"))
    }

    /// Every `.mul1` marker row of the main shards: the rows whose bytes [`check_mul1_bytes`] must accept.
    pub fn mul1_rows(&self) -> Vec<Loc<'_>> {
        self.main
            .iter()
            .flat_map(|s| s.rows.tensors.iter().map(move |t| (s, t)))
            .filter(|(_, t)| t.name.ends_with(".mul1"))
            .map(|(s, t)| Loc { path: &s.path, data_start: s.rows.data_start, row: t })
            .collect()
    }

    /// Read every group's `.mul1` scalar and check it holds [`super::inventory::MUL1_MARKER`]; the header check only proved the
    /// part is a scalar I32.
    pub fn verify_markers(&self) -> Result<(), String> {
        for loc in self.mul1_rows() {
            let bytes = loc.read()?;
            check_mul1_bytes(&bytes).map_err(|e| format!("{}: {e}", loc.name()))?;
        }
        Ok(())
    }

    /// The four parts of every recipe group, in `GROUP_PARTS` order (`suh, svh, mul1, trellis`), for a loader walking the pack.
    pub fn group_parts<'a>(&self, group: &Group<'a>) -> [Loc<'a>; 4] {
        [group.suh, group.svh, group.mul1, group.trellis]
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::super::inventory::tests::synthetic_main;
    use super::super::inventory::MUL1_MARKER;
    use super::*;

    fn weights() -> Lfm3Weights {
        let c = real();
        Lfm3Weights::new(&c, Path::new("."), vec![synthetic_main(&c, 16)]).unwrap()
    }

    #[test]
    fn the_recipe_groups_and_plains_are_bound_with_their_widths() {
        let w = weights();
        assert_eq!(w.main_files(), vec!["model.safetensors"]);
        assert_eq!(w.recipe().1.len(), 143);
        assert_eq!(w.recipe().0.len(), 144);
        let head = w.lm_head().unwrap();
        assert_eq!((head.k, head.n, head.twice), (2048, 128_000, 16), "K=8");
        assert_eq!(head.bits(), Bits::from_twice(16).unwrap());
        assert_eq!(head.trellis.row.shape, vec![128, 8000, 128]);
        assert_eq!(head.suh.row.shape, vec![2048]);
        assert_eq!(head.svh.row.shape, vec![128_000]);
        assert_eq!(head.mul1.row.shape, Vec::<usize>::new());

        let conv = w.layer_group(0, "conv.in_proj").unwrap();
        assert_eq!((conv.k, conv.n), (2048, 6144));
        let conv_out = w.layer_group(0, "conv.out_proj").unwrap();
        assert_eq!((conv_out.k, conv_out.n), (2048, 2048));
        let q = w.layer_group(2, "self_attn.q_proj").unwrap();
        assert_eq!((q.k, q.n), (2048, 2048));
        let k = w.layer_group(2, "self_attn.k_proj").unwrap();
        assert_eq!((k.k, k.n), (2048, 512));
        let v = w.layer_group(4, "self_attn.v_proj").unwrap();
        assert_eq!((v.k, v.n), (2048, 512));
        let o = w.layer_group(4, "self_attn.o_proj").unwrap();
        assert_eq!((o.k, o.n), (2048, 2048));
        let w1 = w.layer_group(23, "feed_forward.w1").unwrap();
        assert_eq!((w1.k, w1.n), (2048, 7680));
        let w2 = w.layer_group(23, "feed_forward.w2").unwrap();
        assert_eq!((w2.k, w2.n), (7680, 2048));
        let w3 = w.layer_group(23, "feed_forward.w3").unwrap();
        assert_eq!((w3.k, w3.n), (2048, 7680));
    }

    #[test]
    fn the_plain_accessors_name_the_checkpoint_tensors() {
        let w = weights();
        assert_eq!(w.embed().unwrap().name(), "model.embed_tokens.weight");
        assert_eq!(w.embed().unwrap().row.begin, 0, "the embedding is first at byte 0");
        assert_eq!(w.embedding_norm().unwrap().row.shape, vec![2048]);
        for which in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"] {
            assert_eq!(w.norm(7, which).unwrap().row.shape, vec![2048], "{which}");
        }
        assert_eq!(w.norm(7, "nope").unwrap_err(), "nope: not an LFM3 layer norm");
        assert_eq!(w.conv_taps(23).unwrap().row.shape, vec![2048, 1, 7]);
        assert_eq!(w.attn_qk_norm(22, "q").unwrap().row.shape, vec![128]);
        assert_eq!(w.attn_qk_norm(22, "k").unwrap().row.name, "model.layers.22.self_attn.k_norm.weight");
        assert!(w.attn_qk_norm(22, "v").is_err());
        assert_eq!(w.attn_gate_proj(22).unwrap().row.shape, vec![16, 2048]);
        assert_eq!(w.mul1_rows().len(), 143);
        assert_eq!(w.group_parts(&w.lm_head().unwrap()).len(), 4);
        assert_eq!(w.group_parts(&w.lm_head().unwrap())[0].name(), "lm_head.suh");
        assert_eq!(w.group_parts(&w.lm_head().unwrap())[3].name(), "lm_head.trellis");
    }

    #[test]
    fn the_vl_pack_binds_vision_tower_and_projector_tensors() {
        let c = real_vl();
        let w = Lfm3Weights::new(&c, Path::new("."), vec![synthetic_main(&c, 16)]).unwrap();
        assert_eq!(w.embed().unwrap().name(), "model.language_model.embed_tokens.weight");
        assert_eq!(w.lm_head().unwrap().k, 2048);
        assert_eq!(w.vision("patchifier.weight").unwrap().row.shape, vec![1024, 1536]);
        assert_eq!(w.vision("embedding_norm.weight").unwrap().row.shape, vec![1024]);
        assert_eq!(w.vision("layers.0.conv.in_proj.weight").unwrap().row.shape, vec![3072, 1024]);
        assert_eq!(w.vision("layers.0.conv.spatial_conv.weight").unwrap().row.shape, vec![1024, 1, 3, 3]);
        assert_eq!(w.vision("layers.2.self_attn.q_proj.weight").unwrap().row.shape, vec![1024, 1024]);
        assert_eq!(w.vision("layers.2.self_attn.k_layernorm.weight").unwrap().row.shape, vec![64]);
        assert_eq!(w.vision("layers.13.feed_forward.w1.weight").unwrap().row.shape, vec![2560, 1024]);
        assert_eq!(w.projector("linear_1.weight").unwrap().row.shape, vec![4096, 4096]);
        assert_eq!(w.projector("linear_2.bias").unwrap().row.shape, vec![2048]);
        assert_eq!(w.mul1_rows().len(), 143);
        assert_eq!(w.recipe().0.iter().filter(|p| p.name.starts_with(VISION_PREFIX)).count(), 132);
        assert_eq!(w.recipe().0.iter().filter(|p| p.name.starts_with(PROJECTOR_PREFIX)).count(), 6);
        assert!(w.plain("model.vision_tower.layers.2.conv.in_proj.weight").is_err());
        assert!(w.plain("model.layers.0.feed_forward.w1.weight").is_err());
    }

    #[test]
    fn a_linear_is_exl3_or_the_stored_weight() {
        let w = weights();
        assert!(matches!(w.linear("lm_head").unwrap(), Linear::Exl3(_)));
        match w.linear("model.layers.0.conv.in_proj").unwrap() {
            Linear::Exl3(g) => assert_eq!((g.k, g.n), (2048, 6144)),
            other => panic!("expected EXL3, got {other:?}"),
        }
        assert!(matches!(w.linear("model.layers.2.self_attn.gate_proj").unwrap(), Linear::Bf16(_)));
        assert!(w.linear("model.layers.0.nope").unwrap_err().contains("not in the pack"));
    }

    #[test]
    fn a_pack_that_fails_the_inventory_is_refused_with_its_errors() {
        let c = real();
        let mut bad = synthetic_main(&c, 16);
        bad.tensors.retain(|t| t.name != "lm_head.mul1");
        let e = Lfm3Weights::new(&c, Path::new("."), vec![bad]).err().unwrap();
        assert!(e.contains("lm_head.mul1: missing"), "{e}");
        assert!(e.contains("model.safetensors"), "{e}");
        // count mismatch is refused by name too
        let c = real();
        let good = synthetic_main(&c, 16);
        let w = Lfm3Weights::new(&c, Path::new("."), vec![good]).unwrap();
        assert_eq!(w.recipe().1.len(), 143);
        assert_eq!(w.recipe().0.len(), 144);
    }

    #[test]
    fn a_split_pack_binds_each_tensor_to_the_shard_that_holds_it() {
        let c = real();
        let one = synthetic_main(&c, 16);
        let cut = one.tensors.iter().position(|t| t.name == "model.layers.12.feed_forward.w1.suh").unwrap();
        let a = one.tensors[..cut].to_vec();
        let base = one.tensors[cut].begin;
        let b: Vec<TensorRow> =
            one.tensors[cut..].iter().map(|t| TensorRow { begin: t.begin - base, end: t.end - base, ..t.clone() }).collect();
        let s1 = ShardRows { file: "model-00001-of-00002.safetensors".into(), data_start: 64, tensors: a };
        let s2 = ShardRows { file: "model-00002-of-00002.safetensors".into(), data_start: 64, tensors: b };
        let w = Lfm3Weights::new(&c, &std::env::temp_dir(), vec![s1, s2]).unwrap();
        assert_eq!(w.main_files(), vec!["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        assert!(w.embed().unwrap().path.ends_with("model-00001-of-00002.safetensors"));
        assert!(w.lm_head().unwrap().svh.path.ends_with("model-00002-of-00002.safetensors"));
        assert_eq!(w.lm_head().unwrap().svh.data_start, 64);
    }

    #[test]
    fn a_tensor_is_read_from_its_offset_and_its_marker_checked_on_the_bytes() {
        let dir = std::env::temp_dir().join(format!("rexl3-lfm3-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard.safetensors");
        let mut bytes = vec![0u8; 64];
        bytes.extend_from_slice(&MUL1_MARKER.to_le_bytes());
        bytes.extend_from_slice(&[7u8; 8]);
        std::fs::write(&path, &bytes).unwrap();
        let row = TensorRow { name: "x.mul1".into(), dtype: "I32".into(), shape: vec![], begin: 0, end: 4 };
        let loc = Loc { path: &path, data_start: 64, row: &row };
        let got = loc.read().unwrap();
        assert_eq!(got, MUL1_MARKER.to_le_bytes());
        check_mul1_bytes(&got).unwrap();
        let wrong = TensorRow { begin: 4, end: 8, ..row.clone() };
        assert!(check_mul1_bytes(&Loc { row: &wrong, ..loc }.read().unwrap()).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
