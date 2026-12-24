//! CPU-only MiniCPM5-MoE weight binding and upload accounting.
//!
//! [`WeightMap::bind`] claims every tensor of the closed-world [`super::inventory::layout`] exactly once. It says whether a slot is
//! a plain tensor, one of the three uploaded parts of an EXL3 group, or the scalar `mul1` marker (checked by the scan but never
//! uploaded), and places every uploaded slot in a 256-aligned accounting region. [`WeightMap::from_checkpoint`] performs the same
//! binding after a pack scan and records the file extent of every slot. Nothing here reads weight payloads or touches the device;
//! `device.rs` executes the plan.
//!
//! MiniCPM5's plain tensors are used as stored except for `mlp.gate.weight`, which accepts F32 or source BF16 and is
//! widened losslessly to F32 on load so the router always computes in fp32: embedding and all RMSNorm gammas are BF16
//! (the T5 norm kernel reads BF16 weights, with no `(1 + w)` fold), and the router correction bias is strict FP32. Every
//! EXL3 linear must be a bias-free whole-bit `mul1` group; mixed whole widths across experts are legal, half-widths are not.

use super::config::MiniCpm5MoeConfig;
use super::inventory;
use crate::pack_layout::Tensors;
use gb_exl3::checkpoint::Checkpoint;
use gb_exl3::{Bits, Codebook};
use std::collections::BTreeMap;
use std::path::Path;

/// Alignment of every upload item in a region (and of every carve of the loader's arena).
pub const ALIGN: u64 = gb_cuda::arena::ALIGN as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A plain tensor the device holds exactly as stored.
    Plain,
    /// `trellis`, `suh` or `svh` of an EXL3 group.
    Exl3Part,
    /// The `mul1` codebook marker: checked by the scan, not uploaded.
    Marker,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub file: String,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Destination {
    pub region: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// One EXL3 linear: its four parts are named `<prefix>.{trellis,suh,svh,mul1}` in `slots`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3Group {
    pub prefix: String,
    pub k: usize,
    pub n: usize,
    pub bits: Bits,
    pub codebook: Codebook,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub kind: Kind,
    pub source: Option<Source>,
    pub destination: Option<Destination>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    /// The copies the device executes, ordered by source file and offset when sources are known.
    pub items: Vec<Slot>,
    /// The codebook markers: validated by the scan, never uploaded.
    pub markers: Vec<Slot>,
    /// Global, per-layer trunk and per-layer expert regions; offsets and sizes are [`ALIGN`]-byte aligned.
    pub regions: Vec<Region>,
}

impl LoadPlan {
    /// Bytes the loader's arena carves for the weights: every item rounded up to [`ALIGN`]. This is the arena's
    /// `used_bytes` exactly. Region lengths include one final alignment pad per region for layout accounting and are not
    /// device allocations, so they are deliberately not summed here.
    pub fn upload_bytes(&self) -> u64 {
        self.items.iter().map(|s| round_up(slot_bytes(s))).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightMap {
    pub slots: BTreeMap<String, Slot>,
    pub groups: BTreeMap<String, Exl3Group>,
    pub regions: Vec<Region>,
    /// Vocabulary ids and, because MiniCPM5's vocabulary is already a multiple of 128, also the head width.
    pub vocab: usize,
}

/// (dtype the device expects, what the slot is) of a tensor name.
fn specification(name: &str) -> (&'static str, Kind) {
    match name.rsplit('.').next() {
        Some("trellis") => return ("I16", Kind::Exl3Part),
        Some("suh" | "svh") => return ("F16", Kind::Exl3Part),
        Some("mul1") => return ("I32", Kind::Marker),
        _ => {}
    }
    if name.ends_with(".mlp.gate.weight") || name.ends_with(".mlp.gate.e_score_correction_bias") {
        ("F32", Kind::Plain)
    } else {
        ("BF16", Kind::Plain)
    }
}

/// Whether an on-disk `source_dtype` is accepted for a slot whose device dtype is `device_dtype`.
fn source_dtype_accepted(name: &str, source_dtype: &str, device_dtype: &str) -> bool {
    source_dtype == device_dtype || (name.ends_with(".mlp.gate.weight") && source_dtype == "BF16")
}

/// The accounting region a tensor lands in.
fn region_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((index, part)) = rest.split_once('.') {
            let kind = if part.starts_with("mlp.experts.") { "experts" } else { "trunk" };
            return format!("layer_{index}_{kind}");
        }
    }
    "global".into()
}

fn slot_bytes(slot: &Slot) -> u64 {
    let size = gb_exl3::checkpoint::dtype_size(&slot.dtype).unwrap_or(0);
    slot.shape.iter().fold(size, |n, &d| n.saturating_mul(d as u64))
}

fn round_up(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

impl WeightMap {
    /// Bind the recipe of `cfg` against an inventory, each tensor exactly once. Every refusal names the tensor; the list is
    /// [`inventory::check`]'s, so nothing is bound from a pack that disagrees with its own config.
    pub fn bind(cfg: &MiniCpm5MoeConfig, tensors: &Tensors) -> Result<Self, Vec<String>> {
        let (errors, claimed) = inventory::check_with_claims(cfg, tensors);
        if !errors.is_empty() {
            return Err(errors);
        }
        let mut errors: Vec<String> = Vec::new();
        let mut slots = BTreeMap::new();
        let mut groups = BTreeMap::new();
        let mut regions: Vec<Region> = Vec::new();
        let mut region_ids: BTreeMap<String, u32> = BTreeMap::new();
        for name in &claimed {
            let Some((dtype, shape)) = tensors.get(name) else {
                errors.push(format!("{name}: the recipe claims it and the inventory lacks it"));
                continue;
            };
            let (want_dtype, kind) = specification(name);
            if !source_dtype_accepted(name, dtype, want_dtype) {
                let need = if name.ends_with(".mlp.gate.weight") { "F32 or BF16" } else { want_dtype };
                errors.push(format!("{name}: dtype {dtype}, the weight map needs {need}"));
                continue;
            }
            if kind == Kind::Exl3Part && name.ends_with(".trellis") && shape.len() == 3 {
                let prefix = name.trim_end_matches(".trellis");
                match Bits::from_trellis_last(shape[2]) {
                    Some(bits) if bits.is_integer() => {
                        groups.insert(
                            prefix.to_string(),
                            Exl3Group {
                                prefix: prefix.to_string(),
                                k: shape[0] * 16,
                                n: shape[1] * 16,
                                bits,
                                codebook: Codebook::Mul1,
                            },
                        );
                    }
                    _ => errors.push(format!("{name}: unsupported EXL3 bit width (last dimension {})", shape[2])),
                }
            }
            let destination = if matches!(kind, Kind::Plain | Kind::Exl3Part) {
                let region = region_name(name);
                let id = *region_ids.entry(region.clone()).or_insert_with(|| {
                    regions.push(Region { name: region, bytes: 0 });
                    (regions.len() - 1) as u32
                });
                let size = gb_exl3::checkpoint::dtype_size(want_dtype).unwrap_or(0);
                let bytes = shape.iter().fold(size, |n, &d| n.saturating_mul(d as u64));
                let r = &mut regions[id as usize];
                let offset = round_up(r.bytes);
                r.bytes = offset + bytes;
                Some(Destination { region: id, offset, bytes })
            } else {
                None
            };
            slots.insert(
                name.clone(),
                Slot { name: name.clone(), dtype: want_dtype.to_string(), shape: shape.clone(), kind, source: None, destination },
            );
        }
        for r in &mut regions {
            r.bytes = round_up(r.bytes);
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        let lm = groups.get("lm_head").ok_or_else(|| vec!["lm_head: no EXL3 group bound".to_string()])?;
        if lm.n != cfg.vocab || lm.k != cfg.hidden {
            return Err(vec![format!("lm_head: {} -> {} (the recipe needs {} -> {})", lm.k, lm.n, cfg.hidden, cfg.vocab)]);
        }
        Ok(Self { slots, groups, regions, vocab: cfg.vocab })
    }

    /// Bind a scanned checkpoint: the scan's own refusals (a malformed group, a header issue, a non-`mul1` codebook) come
    /// first and with the recipe's, every one by name, then each tensor's file extent is recorded.
    pub fn from_checkpoint(ck: &Checkpoint, cfg: &MiniCpm5MoeConfig) -> Result<Self, Vec<String>> {
        let mut errors: Vec<String> = ck
            .bad
            .iter()
            .map(|(name, why)| format!("{name}: refused EXL3 group: {why}"))
            .chain(
                ck.issues
                    .iter()
                    .filter(|issue| !issue.contains(" as the index says"))
                    .map(|issue| format!("pack header: {issue}")),
            )
            .collect();
        for (prefix, g) in &ck.groups {
            if g.codebook != Codebook::Mul1 {
                errors
                    .push(format!("{prefix}: codebook {} (the engine runs `mul1`: convert with `-cb mul1`)", g.codebook.name()));
            }
            if g.in_scales != "suh" || g.out_scales != "svh" {
                errors.push(format!(
                    "{prefix}: {}/{} scales (the engine reads fp16 `suh` and `svh`, not packed signs)",
                    g.in_scales, g.out_scales
                ));
            }
            if g.bias {
                errors.push(format!("{prefix}: carries a bias (no linear of MiniCPM5-MoE has one)"));
            }
        }
        let mut tensors = Tensors::new();
        let mut sources: BTreeMap<String, Source> = BTreeMap::new();
        for (name, e) in &ck.plain {
            let offset = ck.file_offset(e).map_err(|err| vec![format!("{name}: {err}")])?;
            tensors.insert(name.clone(), (e.dtype.clone(), e.shape.clone()));
            sources.insert(name.clone(), Source { file: e.file.clone(), offset, bytes: e.nbytes() });
        }
        for (prefix, g) in &ck.groups {
            let mut parts = vec!["trellis", g.in_scales, g.out_scales, g.codebook.name()];
            if g.bias {
                parts.push("bias");
            }
            for suffix in parts {
                let name = format!("{prefix}.{suffix}");
                if let Some(e) = ck.part(&name) {
                    let offset = ck.file_offset(e).map_err(|err| vec![format!("{name}: {err}")])?;
                    tensors.insert(name.clone(), (e.dtype.clone(), e.shape.clone()));
                    sources.insert(name, Source { file: e.file.clone(), offset, bytes: e.nbytes() });
                }
            }
        }
        match Self::bind(cfg, &tensors) {
            Ok(mut map) if errors.is_empty() => {
                for (name, slot) in &mut map.slots {
                    slot.source = sources.remove(name);
                }
                Ok(map)
            }
            Ok(_) => Err(errors),
            Err(more) => {
                errors.extend(more);
                Err(errors)
            }
        }
    }

    /// Scan the pack in `dir` (headers and codebook markers, no weight array) and bind it.
    pub fn from_dir(dir: &Path, cfg: &MiniCpm5MoeConfig) -> Result<Self, Vec<String>> {
        let ck = gb_exl3::checkpoint::scan(dir, true).map_err(|e| vec![format!("{}: {e}", dir.display())])?;
        Self::from_checkpoint(&ck, cfg)
    }

    pub fn load_plan(&self) -> LoadPlan {
        let (mut items, mut markers) = (Vec::new(), Vec::new());
        for slot in self.slots.values() {
            match slot.kind {
                Kind::Plain | Kind::Exl3Part => items.push(slot.clone()),
                Kind::Marker => markers.push(slot.clone()),
            }
        }
        items.sort_by(|a, b| {
            a.source
                .as_ref()
                .map(|p| (&p.file, p.offset))
                .cmp(&b.source.as_ref().map(|p| (&p.file, p.offset)))
                .then(a.name.cmp(&b.name))
        });
        LoadPlan { items, markers, regions: self.regions.clone() }
    }

    /// Bytes the weights take in the loader's arena (every item rounded up to [`ALIGN`]).
    pub fn upload_bytes(&self) -> u64 {
        self.slots.values().filter(|s| s.destination.is_some()).map(|s| round_up(slot_bytes(s))).sum()
    }

    /// Bytes of the payload alone (no alignment): what `DevBuf::bytes` of every weight buffer sums to.
    pub fn payload_bytes(&self) -> u64 {
        self.slots.values().filter(|s| s.destination.is_some()).map(slot_bytes).sum()
    }

    /// EXL3 groups by bit width (the width, then how many groups run at it).
    pub fn bit_histogram(&self) -> BTreeMap<String, usize> {
        let mut h = BTreeMap::new();
        for g in self.groups.values() {
            *h.entry(format!("{}", g.bits.as_f64())).or_insert(0) += 1;
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    fn has(errs: &[String], needle: &str) -> bool {
        errs.iter().any(|e| e.contains(needle))
    }

    #[test]
    fn every_tensor_of_the_layout_binds_once_at_every_whole_width() {
        let cfg = real();
        let lay = inventory::layout(&cfg);
        for bits in 1..=8usize {
            let t = lay.tensors_at(bits);
            let map = WeightMap::bind(&cfg, &t).unwrap_or_else(|e| panic!("{bits} bits: {}", e.join("; ")));
            assert_eq!(map.slots.len(), t.len());
            assert_eq!(map.groups.len(), 13_157);
            assert_eq!(map.vocab, cfg.vocab);
            let plan = map.load_plan();
            assert_eq!(plan.markers.len(), 13_157);
            assert_eq!(plan.items.len() + plan.markers.len(), map.slots.len());
            assert_eq!(plan.items.iter().filter(|s| s.kind == Kind::Plain).count(), 112);
            assert_eq!(plan.items.iter().filter(|s| s.kind == Kind::Exl3Part).count(), 13_157 * 3);
            // the global region plus a trunk and an experts region per layer; layer 0's experts region stays empty because it
            // has no expert tensors and is never created.
            assert_eq!(plan.regions.len(), 1 + 28 + 27);
            let mut ends: BTreeMap<u32, u64> = BTreeMap::new();
            let mut spans: BTreeMap<u32, Vec<(u64, u64)>> = BTreeMap::new();
            for s in &plan.items {
                let d = s.destination.as_ref().unwrap();
                assert_eq!(d.offset % ALIGN, 0, "{}", s.name);
                assert!(d.offset + d.bytes <= plan.regions[d.region as usize].bytes, "{}", s.name);
                spans.entry(d.region).or_default().push((d.offset, d.offset + d.bytes));
                let e = ends.entry(d.region).or_default();
                *e = (*e).max(d.offset + d.bytes);
            }
            for (r, mut v) in spans {
                v.sort_unstable();
                assert!(v.windows(2).all(|w| w[0].1 <= w[1].0), "region {r}: items overlap");
                assert_eq!(plan.regions[r as usize].bytes, ends[&r].div_ceil(ALIGN) * ALIGN);
            }
        }
    }

    #[test]
    fn plain_dtypes_and_exl3_shapes_are_bound_exactly() {
        let cfg = real();
        let t = inventory::layout(&cfg).tensors_at(4);
        let map = WeightMap::bind(&cfg, &t).unwrap();
        assert_eq!(map.slots["model.embed_tokens.weight"].dtype, "BF16");
        assert_eq!(map.slots["model.layers.0.input_layernorm.weight"].dtype, "BF16");
        assert_eq!(map.slots["model.layers.1.mlp.gate.weight"].dtype, "F32");
        assert_eq!(map.slots["model.layers.1.mlp.gate.e_score_correction_bias"].dtype, "F32");
        let lm = &map.groups["lm_head"];
        assert_eq!((lm.k, lm.n, lm.bits.twice()), (2048, 130_560, 8));
        let eg = &map.groups["model.layers.1.mlp.experts.0.gate_proj"];
        assert_eq!((eg.k, eg.n, eg.bits.twice()), (2048, 512, 8));
        assert_eq!(map.bit_histogram().get("4"), Some(&13_157));
    }

    #[test]
    fn half_widths_and_wrong_plain_dtypes_are_refused_by_name() {
        let cfg = real();
        let lay = inventory::layout(&cfg);
        let mut t = lay.tensors_at(4);
        t.get_mut("model.layers.1.mlp.experts.0.gate_proj.trellis").unwrap().1[2] = 56; // 3.5 bits
        let errs = WeightMap::bind(&cfg, &t).unwrap_err();
        assert!(has(&errs, "model.layers.1.mlp.experts.0.gate_proj.trellis"), "{errs:?}");

        let mut t = lay.tensors_at(4);
        t.get_mut("model.layers.1.mlp.gate.weight").unwrap().0 = "F16".into();
        let errs = WeightMap::bind(&cfg, &t).unwrap_err();
        assert!(has(&errs, "model.layers.1.mlp.gate.weight"), "{errs:?}");

        let mut t = lay.tensors_at(4);
        t.get_mut("model.layers.1.mlp.gate.e_score_correction_bias").unwrap().0 = "BF16".into();
        let errs = WeightMap::bind(&cfg, &t).unwrap_err();
        assert!(has(&errs, "model.layers.1.mlp.gate.e_score_correction_bias"), "{errs:?}");
    }

    #[test]
    fn bf16_router_weights_bind_to_f32_device_slots_with_identical_upload_accounting() {
        let cfg = real();
        let f32_tensors = inventory::layout(&cfg).tensors_at(4);
        let f32_map = WeightMap::bind(&cfg, &f32_tensors).unwrap();

        let mut bf16_tensors = f32_tensors.clone();
        for layer in cfg.first_k_dense..cfg.layers {
            bf16_tensors.get_mut(&format!("model.layers.{layer}.mlp.gate.weight")).unwrap().0 = "BF16".into();
        }
        let bf16_map = WeightMap::bind(&cfg, &bf16_tensors).unwrap();
        assert_eq!(bf16_map.upload_bytes(), f32_map.upload_bytes());
        assert_eq!(bf16_map.payload_bytes(), f32_map.payload_bytes());
        for layer in cfg.first_k_dense..cfg.layers {
            let slot = &bf16_map.slots[&format!("model.layers.{layer}.mlp.gate.weight")];
            assert_eq!(slot.dtype, "F32", "device slot is fp32 after BF16 widening on load");
            assert_eq!(slot.destination.as_ref().unwrap().bytes, (cfg.experts * cfg.hidden * 4) as u64);
        }
    }
}
