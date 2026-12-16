//! The tensors of an Inkling-2-Mini pack, bound to its validated shards. [`Inkling2Weights::new`] runs the inventory check
//! ([`super::inventory::check_main_shards`], and [`super::inventory::check_sidecar`] when the drafter is present) before anything
//! is bound, so every accessor either names a tensor the recipe claims or returns an error naming the one it was asked for.
//!
//! A pack may be one main shard or several (`model.safetensors.index.json`, see [`super::inventory::read_main`]). Every accessor
//! returns a [`Loc`]: the shard file a payload is in, that file's data offset and the tensor's header row. [`Loc::read`] seeks
//! the right shard, so nothing else needs to know how many files the pack has.

use super::config::Inkling2Config;
use super::inventory::{
    check_head_sidecar, check_main_shards, check_sidecar, head_sidecar_dir, pack_layout, read_indexed, PackLayout, ShardRows,
    SidecarMode, TensorRow, ATTN_GROUPS, EMBED_WEIGHT, PROJECTIONS, TRUNK, UNEMBED, VISION,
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

pub struct Inkling2Weights {
    cfg: Inkling2Config,
    main: Vec<Shard>,
    /// Tensor name -> (shard index, row index within that shard).
    main_index: Index,
    /// The LM head's own shards (the head-sidecar layout; empty for a canonical pack, whose head is a main-shard group).
    head: Vec<Shard>,
    head_index: Index,
    sidecar: Option<(Shard, SidecarMode)>,
    side_index: Index,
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
        return Err(format!("{name}.trellis: shape {:?} is not [k/16, n/16, 8 x bits]", trellis.row.shape));
    };
    Ok(Group {
        trellis,
        mul1: loc(&format!("{name}.mul1"))?,
        suh: loc(&format!("{name}.suh"))?,
        svh: loc(&format!("{name}.svh"))?,
        k: loc(&format!("{name}.suh"))?.row.shape[0],
        n: loc(&format!("{name}.svh"))?.row.shape[0],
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

impl Inkling2Weights {
    /// Bind a validated pack: the main shards (in shard order, see [`super::inventory::read_main`]), and the sidecar when the
    /// drafter is loaded. `dir` is the pack's directory, where the shard files are; its `PACK_FORMAT.json` says whether the LM
    /// head is a main-shard group or lives in its own indexed directory ([`super::inventory::PackLayout`]), which is read and
    /// checked here too. The bound config carries the head's width from the pack ([`Inkling2Config::lm_head_width`]). Any
    /// inventory error is returned with the shard names, all of them joined.
    pub fn new(cfg: &Inkling2Config, dir: &Path, main: Vec<ShardRows>, sidecar: Option<ShardRows>) -> Result<Self, String> {
        let layout = pack_layout(dir)?;
        let names = main.iter().map(|s| s.file.as_str()).collect::<Vec<_>>().join(", ");
        check_main_shards(cfg, &main, layout).map_err(|e| format!("{names}: {}", e.join("; ")))?;
        let main: Vec<Shard> = main.into_iter().map(|rows| Shard { path: dir.join(&rows.file), rows }).collect();
        let main_index = index(&main);
        let (head, head_index, head_width) = match layout {
            PackLayout::Canonical => (Vec::new(), Index::new(), None),
            PackLayout::HeadSidecar => {
                let hdir = head_sidecar_dir(dir)?
                    .ok_or_else(|| format!("{}: a head-sidecar layout without a head directory", dir.display()))?;
                let rows = read_indexed(&hdir)?;
                let hnames = rows.iter().map(|s| s.file.as_str()).collect::<Vec<_>>().join(", ");
                let width = check_head_sidecar(cfg, &rows).map_err(|e| format!("{}: {}", hnames, e.join("; ")))?;
                let shards: Vec<Shard> = rows.into_iter().map(|rows| Shard { path: hdir.join(&rows.file), rows }).collect();
                let idx = index(&shards);
                (shards, idx, Some(width))
            }
        };
        let (sidecar, side_index) = match sidecar {
            None => (None, Index::new()),
            Some(rows) => {
                let mode = check_sidecar(cfg, &rows).map_err(|e| format!("{}: {}", rows.file, e.join("; ")))?;
                let s = Shard { path: dir.join(&rows.file), rows };
                let idx = index(std::slice::from_ref(&s));
                (Some((s, mode)), idx)
            }
        };
        let mut bound = cfg.clone();
        if let Some(width) = head_width {
            bound.set_head_width(width).map_err(|e| format!("{UNEMBED}: {e}"))?;
        }
        Ok(Self { cfg: bound, main, main_index, head, head_index, sidecar, side_index })
    }
    /// The width of the LM head the pack stores, when the pack declares it (the head-sidecar layout); a canonical pack's head
    /// is [`Inkling2Config::lm_head_width`] of its own config.
    pub fn head_width(&self) -> Option<usize> {
        (!self.head.is_empty()).then(|| self.cfg.lm_head_width())
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.cfg
    }

    /// The main shards' file names, in shard order.
    pub fn main_files(&self) -> Vec<&str> {
        self.main.iter().map(|s| s.rows.file.as_str()).collect()
    }

    /// The sidecar's mode, when the drafter is in the pack.
    pub fn sidecar_mode(&self) -> Option<SidecarMode> {
        self.sidecar.as_ref().map(|(_, m)| *m)
    }

    /// One plain tensor of the main shards, by its full name.
    pub fn plain(&self, name: &str) -> Result<Loc<'_>, String> {
        loc_in(&self.main, &self.main_index, name)
    }

    /// The EXL3 group `name` of the main shards (`name.trellis`, `.mul1`, `.suh`, `.svh`).
    pub fn group(&self, name: &str) -> Result<Group<'_>, String> {
        group_in(&|n| loc_in(&self.main, &self.main_index, n), name)
    }
    /// The EXL3 group `name` of the head's own shards (the head-sidecar layout).
    fn head_group(&self, name: &str) -> Result<Group<'_>, String> {
        group_in(&|n| loc_in(&self.head, &self.head_index, n), name)
    }

    /// A linear of the main shards (an EXL3 group or a BF16 `.weight`), by its module name.
    pub fn linear(&self, name: &str) -> Result<Linear<'_>, String> {
        linear_in(&self.main, &self.main_index, name)
    }

    /// The twelve tensors of routed expert `expert` of layer `layer`, in file order: gate, up and down, four parts each.
    pub fn expert_unit(&self, layer: usize, expert: usize) -> Result<Vec<Loc<'_>>, String> {
        let mut out = Vec::with_capacity(12);
        for proj in PROJECTIONS {
            let g = self.expert_projection(layer, expert, proj)?;
            out.extend([g.trellis, g.mul1, g.suh, g.svh]);
        }
        Ok(out)
    }

    /// One projection (`gate_proj`, `up_proj` or `down_proj`) of routed expert `expert` of layer `layer`.
    pub fn expert_projection(&self, layer: usize, expert: usize, proj: &str) -> Result<Group<'_>, String> {
        if !PROJECTIONS.contains(&proj) {
            return Err(format!("{proj}: not a routed-expert projection"));
        }
        self.group(&format!("{TRUNK}.layers.{layer}.mlp.experts.{expert}.{proj}"))
    }

    /// One attention group of layer `layer` (`wq_du`, `wk_dv`, ...).
    pub fn attn_group(&self, layer: usize, group: &str) -> Result<Group<'_>, String> {
        if !ATTN_GROUPS.contains(&group) {
            return Err(format!("{group}: not an attention group"));
        }
        self.group(&format!("{TRUNK}.layers.{layer}.attn.{group}"))
    }

    /// The LM-head group (`[k = 2304, n = 201088]`).
    pub fn unembed(&self) -> Result<Group<'_>, String> {
        if self.head.is_empty() {
            self.group(UNEMBED)
        } else {
            self.head_group(UNEMBED)
        }
    }

    /// The token embedding, BF16 `[201024, 2304]`, first in the first shard at byte 0.
    pub fn embed(&self) -> Result<Loc<'_>, String> {
        self.plain(EMBED_WEIGHT)
    }

    /// The trunk's plain tensor `model.llm.{name}` (`embed_norm.weight`, `norm.weight`, `attn_res.output_query`, ...).
    pub fn trunk(&self, name: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{TRUNK}.{name}"))
    }

    /// The attention-residual query of the attention sublayer of layer `layer`: `attn_res.attn_queries.{layer - 1}`, `[3, 2304]`
    /// on the full-attention layers and `[2304]` elsewhere. Layer 0 has none (its attention reads the embedding directly).
    pub fn attn_res_attn_query(&self, layer: usize) -> Result<Loc<'_>, String> {
        if layer == 0 {
            return Err("layer 0 has no attn_res attention query".into());
        }
        self.trunk(&format!("attn_res.attn_queries.{}", layer - 1))
    }

    /// The attention-residual query of the MLP sublayer of layer `layer`: `attn_res.mlp_queries.{layer}`, `[2304]`.
    pub fn attn_res_mlp_query(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.trunk(&format!("attn_res.mlp_queries.{layer}"))
    }

    /// The attention residual's query before the final norm: `attn_res.output_query`, `[2304]`.
    pub fn attn_res_output_query(&self) -> Result<Loc<'_>, String> {
        self.trunk("attn_res.output_query")
    }

    /// The loop's cross-pass message queries, `[2 x 12, 2304]` (even rows: the q and mlp messages; odd: the k and v ones).
    pub fn middle_cycle_cross_pass_queries(&self) -> Result<Loc<'_>, String> {
        self.trunk("middle_cycle_cross_pass_queries")
    }

    /// The loop's cross-pass key/value queries, `[2 x 12, 2304]` (even rows: the k message; odd: the v message).
    pub fn middle_cycle_cross_pass_kv_queries(&self) -> Result<Loc<'_>, String> {
        self.trunk("middle_cycle_cross_pass_kv_queries")
    }

    /// A per-layer plain tensor `model.llm.layers.{layer}.{rel}`.
    pub fn layer_plain(&self, layer: usize, rel: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{TRUNK}.layers.{layer}.{rel}"))
    }

    /// The sink projection `[24, 2304]` of layer `layer`.
    pub fn attn_sink_proj(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn.attn_sink_proj.weight")
    }

    /// The relative-bias bank `[d_rel, rel_extent]` of layer `layer`.
    pub fn rel_logits_proj(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn.rel_logits_proj.proj")
    }

    /// The query and relative-bias L2 clip scales, `[24, 128]` and `[24, 16]`.
    pub fn q_l2_clip(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn.q_l2_clip.scale")
    }

    pub fn rel_l2_clip(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn.rel_l2_clip.scale")
    }

    /// The short convolution after the attention (`attn_sconv.weight`, `[2304, 1, 4]`) and after the MoE (`mlp_sconv.weight`).
    pub fn attn_sconv(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn_sconv.weight")
    }

    pub fn mlp_sconv(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "mlp_sconv.weight")
    }

    /// The K or V convolution of layer `layer`: on a full-attention layer its static taps and dynamic `weight_proj` (two tensors,
    /// in that order); on a sliding layer its plain causal conv `weight` (one tensor). `which` is `k` or `v`.
    pub fn kv_sconv(&self, layer: usize, which: &str) -> Result<Vec<Loc<'_>>, String> {
        if !matches!(which, "k" | "v") {
            return Err(format!("{which}: not a K or V convolution"));
        }
        if self.cfg.full_attention_layers().contains(&layer) {
            Ok(vec![
                self.layer_plain(layer, &format!("attn.{which}_sconv.static_w"))?,
                self.layer_plain(layer, &format!("attn.{which}_sconv.weight_proj"))?,
            ])
        } else {
            Ok(vec![self.layer_plain(layer, &format!("attn.{which}_sconv.weight"))?])
        }
    }

    /// The MoE router of layer `layer`: `(mlp.gate.weight [128, 2304], mlp.gate.bias [128] f32)`.
    pub fn router(&self, layer: usize) -> Result<(Loc<'_>, Loc<'_>), String> {
        Ok((self.layer_plain(layer, "mlp.gate.weight")?, self.layer_plain(layer, "mlp.gate.bias")?))
    }

    /// The norms of layer `layer`: the pre-MLP norm, and the pre-attention norm (`attn_norm.weight` on a sliding layer; on a
    /// full-attention layer the three `{q,k,v}_input_norm.weight`, see [`Self::input_norm`]).
    pub fn mlp_norm(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "mlp_norm.weight")
    }

    pub fn attn_norm(&self, layer: usize) -> Result<Loc<'_>, String> {
        self.layer_plain(layer, "attn_norm.weight")
    }

    /// The `{which}_input_norm.weight` of a full-attention layer, `which` being `q`, `k` or `v`.
    pub fn input_norm(&self, layer: usize, which: &str) -> Result<Loc<'_>, String> {
        if !matches!(which, "q" | "k" | "v") {
            return Err(format!("{which}: not a q, k or v input norm"));
        }
        self.layer_plain(layer, &format!("{which}_input_norm.weight"))
    }

    /// The message controller `which` (`attn`, `k`, `v`, `mlp`) of a core layer: `part` is `down`, `forget` or `gain`
    /// (`controllers.{which}.{part}_weight`, `[64, 4608]` for `down` and `[2304, 64]` for the other two).
    pub fn controller(&self, layer: usize, which: &str, part: &str) -> Result<Loc<'_>, String> {
        if !matches!(which, "attn" | "k" | "v" | "mlp") || !matches!(part, "down" | "forget" | "gain") {
            return Err(format!("controllers.{which}.{part}: not a message controller"));
        }
        self.layer_plain(layer, &format!("controllers.{which}.{part}_weight"))
    }

    /// The vision tower's plain tensor `model.visual.{name}`.
    pub fn vision(&self, name: &str) -> Result<Loc<'_>, String> {
        self.plain(&format!("{VISION}.{name}"))
    }

    /// The vision tower's linear `model.visual.{name}`: an EXL3 group when the pack quantises the tower, else BF16.
    pub fn vision_linear(&self, name: &str) -> Result<Linear<'_>, String> {
        linear_in(&self.main, &self.main_index, &format!("{VISION}.{name}"))
    }

    /// One tensor of the sidecar, by its sidecar name (`layers.0.self_attn.q_proj.weight`, `fuse_weight`, ...).
    pub fn sidecar_tensor(&self, name: &str) -> Result<Loc<'_>, String> {
        let (s, _) = self.sidecar.as_ref().ok_or("the pack has no mtp.safetensors sidecar")?;
        loc_in(std::slice::from_ref(s), &self.side_index, name).map_err(|_| format!("{name}: not in the sidecar"))
    }

    /// A sidecar linear by its module name (`layers.0.mlp.down_proj`): an EXL3 group or a BF16 `.weight`.
    pub fn sidecar_linear(&self, name: &str) -> Result<Linear<'_>, String> {
        let (s, _) = self.sidecar.as_ref().ok_or("the pack has no mtp.safetensors sidecar")?;
        linear_in(std::slice::from_ref(s), &self.side_index, name)
    }

    /// Every `.mul1` marker row of the main shards: the rows whose bytes [`super::inventory::check_mul1_bytes`] must accept.
    pub fn mul1_rows(&self) -> Vec<Loc<'_>> {
        self.main
            .iter()
            .flat_map(|s| s.rows.tensors.iter().map(move |t| (s, t)))
            .filter(|(_, t)| t.name.ends_with(".mul1"))
            .map(|(s, t)| Loc { path: &s.path, data_start: s.rows.data_start, row: t })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::super::inventory::tests::{split_at, synthetic_main, synthetic_sidecar};
    use super::super::inventory::{check_mul1_bytes, ATTN_GROUPS, MUL1_MARKER};
    use super::*;

    fn weights() -> Inkling2Weights {
        let c = real();
        Inkling2Weights::new(&c, Path::new("."), vec![synthetic_main(&c, 12)], None).unwrap()
    }

    #[test]
    fn an_expert_unit_is_twelve_contiguous_tensors_in_gate_up_down_order() {
        let w = weights();
        let unit = w.expert_unit(1, 0).unwrap();
        assert_eq!(unit.len(), 12);
        let base = "model.llm.layers.1.mlp.experts.0";
        let mut want = Vec::new();
        for p in ["gate_proj", "up_proj", "down_proj"] {
            for part in ["trellis", "mul1", "suh", "svh"] {
                want.push(format!("{base}.{p}.{part}"));
            }
        }
        let names: Vec<&str> = unit.iter().map(|t| t.name()).collect();
        assert_eq!(names, want.iter().map(String::as_str).collect::<Vec<_>>());
    }

    #[test]
    fn the_first_and_last_routed_experts_are_bound() {
        let w = weights();
        assert_eq!(w.expert_unit(0, 0).unwrap().len(), 12);
        let last = w.expert_projection(23, 127, "down_proj").unwrap();
        assert_eq!(last.svh.name(), "model.llm.layers.23.mlp.experts.127.down_proj.svh");
        assert!(w.expert_unit(24, 0).unwrap_err().contains("layers.24"));
        assert!(w.expert_unit(0, 128).unwrap_err().contains("experts.128"));
    }

    #[test]
    fn groups_carry_their_widths_and_their_bit_width() {
        let w = weights();
        let gate = w.expert_projection(3, 9, "gate_proj").unwrap();
        assert_eq!((gate.k, gate.n, gate.twice), (2304, 1152, 12), "6 bits");
        assert_eq!(gate.trellis.row.shape, vec![144, 72, 96], "k/16 x n/16 x 8 x 12");
        let down = w.expert_projection(3, 9, "down_proj").unwrap();
        assert_eq!((down.k, down.n), (1152, 2304));
        let un = w.unembed().unwrap();
        assert_eq!((un.k, un.n), (2304, 201_088));
        assert_eq!(un.trellis.row.shape, vec![144, 12_568, 96]);
    }

    #[test]
    fn attention_groups_are_bound_by_name_and_only_those() {
        let w = weights();
        for g in ATTN_GROUPS {
            assert_eq!(w.attn_group(23, g).unwrap().k % 128, 0, "{g}");
        }
        assert!(w.attn_group(0, "wq").unwrap_err().contains("not an attention group"));
        assert!(w.expert_projection(0, 0, "w13").unwrap_err().contains("not a routed-expert projection"));
    }

    #[test]
    fn the_typed_trunk_accessors_name_the_checkpoint_tensors() {
        let w = weights();
        assert_eq!(w.embed().unwrap().row.begin, 0, "the embedding is first at byte 0");
        // attn_queries.{layer - 1}: layer 5 (full attention) reads attn_queries.4, the one `[3, 2304]` tensor of its kind
        assert_eq!(w.attn_res_attn_query(5).unwrap().row.shape, vec![3, 2304], "layer 5 is full attention");
        assert_eq!(w.attn_res_attn_query(6).unwrap().row.shape, vec![2304]);
        assert!(w.attn_res_attn_query(0).is_err());
        assert_eq!(w.attn_res_mlp_query(23).unwrap().row.name, "model.llm.attn_res.mlp_queries.23");
        assert_eq!(w.attn_res_output_query().unwrap().row.name, "model.llm.attn_res.output_query");
        assert_eq!(w.middle_cycle_cross_pass_queries().unwrap().row.shape, vec![24, 2304]);
        assert_eq!(w.middle_cycle_cross_pass_kv_queries().unwrap().row.shape, vec![24, 2304]);
        assert_eq!(w.controller(6, "mlp", "gain").unwrap().row.name, "model.llm.layers.6.controllers.mlp.gain_weight");
        assert!(w.controller(6, "q", "gain").is_err());
        assert_eq!(w.controller(6, "attn", "down").unwrap().row.shape, vec![64, 4608]);
        let (gate, bias) = w.router(0).unwrap();
        assert_eq!((gate.row.shape.clone(), bias.row.dtype.as_str()), (vec![128, 2304], "F32"));
        assert_eq!(w.kv_sconv(5, "k").unwrap().len(), 2, "a full layer has static and projection");
        assert_eq!(w.kv_sconv(0, "v").unwrap().len(), 1, "a sliding layer has one conv");
        assert_eq!(w.input_norm(5, "q").unwrap().row.name, "model.llm.layers.5.q_input_norm.weight");
    }

    #[test]
    fn a_pack_that_fails_the_inventory_is_refused_with_its_errors() {
        let c = real();
        let mut bad = synthetic_main(&c, 12);
        bad.tensors.retain(|t| t.name != "model.llm.unembed.mul1");
        let e = Inkling2Weights::new(&c, Path::new("."), vec![bad], None).err().unwrap();
        assert!(e.contains("model.llm.unembed.mul1: missing"), "{e}");
    }

    #[test]
    fn the_sidecar_binds_in_either_mode_and_the_markov_table_is_plain() {
        let c = real();
        let bf = Inkling2Weights::new(
            &c,
            Path::new("."),
            vec![synthetic_main(&c, 12)],
            Some(synthetic_sidecar(&c, SidecarMode::Bf16Plain, 12)),
        )
        .unwrap();
        assert_eq!(bf.sidecar_mode(), Some(SidecarMode::Bf16Plain));
        assert_eq!(bf.sidecar_tensor("layers.0.self_attn.q_proj.weight").unwrap().row.shape, vec![3072, 2304]);
        assert!(matches!(bf.sidecar_linear("layers.0.self_attn.q_proj").unwrap(), Linear::Bf16(_)));
        assert_eq!(bf.sidecar_tensor("markov_head.markov_w1.weight").unwrap().row.dtype, "BF16");
        let ex = Inkling2Weights::new(
            &c,
            Path::new("."),
            vec![synthetic_main(&c, 12)],
            Some(synthetic_sidecar(&c, SidecarMode::Exl3, 8)),
        )
        .unwrap();
        assert_eq!(ex.sidecar_mode(), Some(SidecarMode::Exl3));
        match ex.sidecar_linear("layers.2.mlp.down_proj").unwrap() {
            Linear::Exl3(g) => assert_eq!((g.k, g.n, g.twice), (9216, 2304, 8)),
            other => panic!("expected EXL3, got {other:?}"),
        }
        assert!(ex.sidecar_tensor("layers.0.nope").unwrap_err().contains("not in the sidecar"));
        let none = Inkling2Weights::new(&c, Path::new("."), vec![synthetic_main(&c, 12)], None).unwrap();
        assert!(none.sidecar_tensor("fuse_weight").unwrap_err().contains("no mtp.safetensors"));
    }

    #[test]
    fn the_mul1_rows_are_the_expert_and_attention_and_head_markers() {
        let w = weights();
        // 9,216 routed + 144 attention + 1 head + 140 vision groups
        assert_eq!(w.mul1_rows().len(), 9216 + 144 + 1 + 140);
    }

    #[test]
    fn a_split_pack_binds_each_tensor_to_the_shard_that_holds_it() {
        let c = real();
        let [s1, s2] = split_at(&synthetic_main(&c, 12), "model.llm.layers.12.mlp.experts.0.gate_proj.trellis");
        let dir = std::env::temp_dir();
        let w = Inkling2Weights::new(&c, &dir, vec![s1, s2], None).unwrap();
        assert_eq!(w.main_files(), vec!["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        let first = w.plain("model.llm.embed.weight").unwrap();
        assert!(first.path.ends_with("model-00001-of-00002.safetensors"));
        let late = w.expert_projection(23, 127, "down_proj").unwrap();
        assert!(late.svh.path.ends_with("model-00002-of-00002.safetensors"), "the tail of the pack is shard 2");
        assert_eq!(late.svh.data_start, 64);
    }

    #[test]
    fn a_tensor_is_read_from_its_offset_and_its_marker_checked_on_the_bytes() {
        // a shard file: the 8-byte length prefix and a 56-byte header (data starts at 64), then a marker at data offset 0
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-weights-{}", std::process::id()));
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
