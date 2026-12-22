//! The Ling-3.2-air VL bind and parity harness (Track R item 5).
//!
//! Unconditional (`REXL3_NO_CUDA=1 cargo test -p gb-model bailing_moe_v3`):
//! - the full 43-layer synthetic VL pack and the 6-layer pilot partial pack (`L00..L05`, the vision tower, the projector, the
//!   embedding, the head and `model.norm`) both bind through `BailingPack::from_inventory` with zero layout errors;
//! - the 8-bit head is priced by the planner (a draft head that reads `lm_head.bits` grows with the width);
//! - `BailingFamily` probes `testdata/ling32_air/` as a VL checkpoint with its vision tower declared.
//!
//! Gated by environment on the Linux pod, and marked `#[ignore]` so a run that does not set the variable is not counted as a
//! pass (`cargo test -- --ignored` runs them; each fails, not skips, when its variable is unset):
//! - `REXL3_LING32_PILOT_DIR`: the live pilot partial pack binds with zero errors;
//! - `REXL3_LING32_FIXTURE_DIR`: Track Q's exported fixtures (text, single-image and multi-image prompts). The host tower reproduces
//!   `vision_out` and `projector_out` from the pilot's own `model.visual.*` / `linear_proj.*` tensors with cosine >= 0.9999; each
//!   image's rows are bit-identical alone and in the joint run; the expanded prompt has one placeholder run per image (as long as
//!   the grid's merged token count) that the scatter covers exactly; and the 3-D `position_ids` equal `vision::prompt_rope3`. The
//!   trunk's `hidden_L*` states and `logits` need the GPU forward (`BailingModel::prefill_piece_mm`) and are not checked by this
//!   test: the pod run checks them against the names this test prints.

use super::alloc::AllocPlan;
use super::config::BailingConfig;
use super::inventory::PackInventory;
use super::tests::{air_config, synthetic_headers_vl};
use super::vision::{self, HostVision};
use super::weights::{FfnWeights, MixerWeights};
use super::{BailingFamily, BailingPack};
use crate::family::ModelFamily;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The synthetic headers of the first `layers` trunk layers (no MTP layer) with every shared tensor (embedding, final norm, head,
/// the vision tower and the projector) at its real shape: the pilot's partial pack.
fn pilot_headers(layers: usize) -> BTreeMap<String, serde_json::Value> {
    synthetic_headers_vl(&air_config())
        .into_iter()
        .filter(|(k, _)| {
            let layer = k.strip_prefix("model.layers.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok());
            layer.map_or(true, |i| i < layers)
        })
        .collect()
}

/// The config that matches [`pilot_headers`]: the first `layers` trunk layers, no MTP, the per-layer SwiGLU lists cut to match.
fn pilot_config(layers: usize) -> BailingConfig {
    let mut cfg = air_config();
    cfg.layers.truncate(layers);
    cfg.mtp.clear();
    cfg.expert_swiglu_limit_list.truncate(layers);
    cfg.share_expert_swiglu_limit_list.truncate(layers);
    cfg
}

fn testdata_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/ling32_air"))
}

#[test]
fn the_full_air_pack_and_the_six_layer_pilot_both_bind_with_zero_errors() {
    let cfg = air_config();
    let full = PackInventory::from_headers(&synthetic_headers_vl(&cfg)).unwrap();
    assert!(full.refused.is_empty(), "refused: {:?}", full.refused);
    let pack = BailingPack::from_inventory(&full, cfg).unwrap_or_else(|e| panic!("full pack: {e:?}"));
    assert_eq!(pack.config.lm_head_bits, 8, "the pack's own 8-bit head");
    assert_eq!((pack.weights.layers.len(), pack.weights.mtp.len()), (42, 1));
    assert!(pack.weights.vision.is_some(), "the VL pack binds its tower");

    let pcfg = pilot_config(6);
    let inv = PackInventory::from_headers(&pilot_headers(6)).unwrap();
    assert!(inv.refused.is_empty(), "pilot refused: {:?}", inv.refused);
    let pilot = BailingPack::from_inventory(&inv, pcfg).unwrap_or_else(|e| panic!("pilot pack: {e:?}"));
    assert_eq!(pilot.weights.layers.len(), 6);
    assert!(pilot.weights.mtp.is_empty());
    assert!(pilot.weights.vision.is_some(), "the pilot carries the vision tower and the projector");
    assert_eq!(pilot.config.lm_head_bits, 8);
    pilot.plan.validate().unwrap();
    // L00..L05: KDA everywhere except L05 (the first gated MLA), dense on L00..L01, MoE on L02..L05
    for (i, l) in pilot.weights.layers.iter().enumerate() {
        assert_eq!(matches!(l.mixer, MixerWeights::Mla(_)), i == 5, "layer {i}: the pilot's mixer pattern");
        assert_eq!(matches!(l.ffn, FfnWeights::Dense(_)), i < 2, "layer {i}: the pilot's FFN pattern");
    }
}

#[test]
fn the_planner_prices_the_eight_bit_head_not_the_six_bit_default() {
    let cfg8 = air_config().with_lm_head_bits(8);
    let cfg6 = air_config().with_lm_head_bits(6);
    let draft = |c: &BailingConfig| -> u64 {
        AllocPlan::post_alloc_items(c, 1, 129, true, false)
            .iter()
            .find(|i| i.name == "mtp_draft_head")
            .expect("the MTP draft head is priced")
            .bytes
    };
    assert!(draft(&cfg8) > draft(&cfg6), "a wider head costs more draft-head bytes");
    // the draft head's trellis term is linear in the width: 8 bits adds exactly one third of the 6-bit trellis bytes
    let h = cfg8.hidden as u64;
    let strips: u64 = super::alloc::draft_head_strips(&cfg8).iter().map(|&(lo, hi)| (hi - lo) as u64).sum();
    let trellis6 = (h / 16) * strips * 64 * 6 * 4;
    let trellis8 = (h / 16) * strips * 64 * 8 * 4;
    assert_eq!(draft(&cfg8) - draft(&cfg6), trellis8 - trellis6);
}

#[test]
fn the_registry_probes_the_vl_testdata_as_the_bailing_family_with_its_tower() {
    let dir = testdata_dir();
    let plan = BailingFamily.probe(&dir).unwrap_or_else(|e| panic!("probe {}: {e:?}", dir.display()));
    assert_eq!(plan.family, "bailing_moe_v3");
    assert_eq!(plan.chat_format, "bailing_moe_v3");
    let vision = plan.vision.expect("a VL config declares its vision tower");
    assert_eq!(vision.tower, vision::TOWER);
    assert_eq!((vision.patch_size, vision.merge_size, vision.temporal_patch_size), (16, 2, 2));
    assert_eq!(vision.out_hidden, 2560, "the projector maps into the text hidden size");
    assert_eq!(vision.image_token_id, 157157);
    assert!(BailingFamily.architectures().contains(&"BailingMoeV3VLForConditionalGeneration"));
    assert!(BailingFamily.model_types().contains(&"bailing_moe_v3_vl"));
    assert_eq!(plan.drafters, vec!["mtp", "copy"], "the VL testdata carries an MTP layer: both drafters are offered");
}

// The include below escapes crates/, so it must stay test-only: the serving binary may not embed it.
#[cfg(test)]
#[test]
fn the_flat_ling31_config_still_declares_no_vision_tower() {
    // the text-only family keeps `vision: None` (its tests and serving are untouched by the VL work)
    let v31 = include_str!("../../../../../testdata/ling31/config.json");
    let cfg = BailingConfig::from_json(&serde_json::from_str(v31).unwrap()).unwrap();
    assert!(super::vision_spec(&cfg).is_none());
}

// ----- the environment-gated pod checks -----------------------------------------------------------------------------------

/// One safetensors file: its JSON header and the data section.
struct SafeTensors {
    bytes: Vec<u8>,
    header: serde_json::Map<String, serde_json::Value>,
    data_start: usize,
}

impl SafeTensors {
    fn open(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() < 8 {
            return Err(format!("{}: shorter than its length prefix", path.display()));
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let json = bytes.get(8..8 + n).ok_or_else(|| format!("{}: truncated header", path.display()))?;
        let header = serde_json::from_slice::<serde_json::Value>(json)
            .map_err(|e| format!("{}: header: {e}", path.display()))?
            .as_object()
            .cloned()
            .ok_or_else(|| format!("{}: header is not an object", path.display()))?;
        Ok(Self { bytes, header, data_start: 8 + n })
    }

    fn names(&self) -> Vec<String> {
        self.header.keys().filter(|k| k.as_str() != "__metadata__").cloned().collect()
    }

    /// `(dtype, shape, raw bytes)` of one tensor.
    fn raw(&self, name: &str) -> Option<(String, Vec<usize>, &[u8])> {
        let e = self.header.get(name)?.as_object()?;
        let dtype = e.get("dtype")?.as_str()?.to_string();
        let shape = e.get("shape")?.as_array()?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
        let off = e.get("data_offsets")?.as_array()?;
        let (a, b) = (off.first()?.as_u64()? as usize, off.get(1)?.as_u64()? as usize);
        Some((dtype, shape, self.bytes.get(self.data_start + a..self.data_start + b)?))
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 if m == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The values of a tensor as f32 (F32, F16, BF16) or as integers (I64), by its on-disk dtype.
fn values(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "BF16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "I64" => raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        other => return Err(format!("unsupported dtype {other}")),
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    d / (na.sqrt() * nb.sqrt())
}

fn safetensors_in(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

#[test]
#[ignore = "needs the live pack: REXL3_LING32_PILOT_DIR=<pilot partial pack>"]
fn the_pilot_pack_binds_live_when_the_env_points_at_it() {
    let Ok(dir) = std::env::var("REXL3_LING32_PILOT_DIR") else {
        panic!("REXL3_LING32_PILOT_DIR is not set to a Ling-3.2-air pilot partial pack");
    };
    let pack = BailingPack::map_pack(Path::new(&dir)).unwrap_or_else(|e| panic!("pilot bind {dir}: {e}"));
    assert_eq!(pack.config.lm_head_bits, 8);
    assert_eq!(pack.weights.layers.len(), pack.config.layers.len());
    assert!(pack.weights.vision.is_some(), "the pilot carries the vision tower");
    eprintln!("pilot bind OK: {} trunk layers, {} plan items, 0 layout errors", pack.weights.layers.len(), pack.plan.items.len());
}

#[test]
#[ignore = "needs Track Q's exported fixtures: REXL3_LING32_FIXTURE_DIR=<dir> and REXL3_LING32_PILOT_DIR=<pilot pack>"]
fn fixtures_match_the_host_tower_the_scatter_and_the_mrope_positions() {
    let Ok(fix) = std::env::var("REXL3_LING32_FIXTURE_DIR") else {
        panic!("REXL3_LING32_FIXTURE_DIR is not set (Track Q's golden safetensors)");
    };
    let Ok(pilot) = std::env::var("REXL3_LING32_PILOT_DIR") else {
        panic!("REXL3_LING32_PILOT_DIR is not set (the tower's weights come from the pilot pack)");
    };
    let cfg = BailingConfig::from_dir(Path::new(&pilot)).unwrap_or_else(|e| panic!("pilot config: {e}"));
    let vcfg = cfg.vision.clone().expect("the pilot is a VL pack");
    let tokens = cfg.tokens.clone().expect("the pilot is a VL pack");
    let (merge, text, pin) = (vcfg.spatial_merge_size, cfg.hidden, vcfg.patch_in());

    // the tower's own tensors, as f32
    let mut weights: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for path in safetensors_in(Path::new(&pilot)) {
        let st = SafeTensors::open(&path).unwrap_or_else(|e| panic!("{e}"));
        for name in st.names() {
            if name.starts_with("model.visual.") || name.starts_with("linear_proj.") {
                let (dt, _, raw) = st.raw(&name).expect("a named tensor");
                weights.insert(name.clone(), values(&dt, raw).unwrap_or_else(|e| panic!("{name}: {e}")));
            }
        }
    }
    let host = HostVision::from_tensors(&vcfg, text, &|n| weights.get(n).cloned())
        .unwrap_or_else(|e| panic!("the pilot's vision tensors: {e}"));

    let (mut images, mut prompts) = (0, 0);
    for path in safetensors_in(Path::new(&fix)) {
        let st = SafeTensors::open(&path).unwrap_or_else(|e| panic!("{e}"));
        let name = path.display().to_string();
        let get = |n: &str| -> Vec<f32> {
            let (dt, _, raw) = st.raw(n).unwrap_or_else(|| panic!("{name}: missing {n}"));
            values(&dt, raw).unwrap_or_else(|e| panic!("{n}: {e}"))
        };
        let ids: Vec<u32> = get("input_ids").iter().map(|&x| x as u32).collect();
        let s = ids.len();
        let want_pos = get("position_ids");
        // the trunk's hidden states and logits need the GPU forward: named here, checked on the pod (module doc)
        let device: Vec<String> = st.names().into_iter().filter(|n| n.starts_with("hidden_L") || n == "logits").collect();
        prompts += 1;
        if st.raw("vision_out").is_none() {
            // a text prompt: every row is its own one-dimensional position on all three axes
            for t in 0..s {
                for axis in 0..3 {
                    assert_eq!(want_pos[axis * s + t] as usize, t, "{name}: text row {t} axis {axis}");
                }
            }
            eprintln!("{name}: text prompt of {s} rows, 1-D positions ok; device checks pending: {device:?}");
            continue;
        }
        images += 1;
        let grids: Vec<[usize; 3]> =
            get("image_grid_thw").chunks_exact(3).map(|g| [g[0] as usize, g[1] as usize, g[2] as usize]).collect();
        let pixels = get("pixel_values");
        let (want_vision, want_proj) = (get("vision_out"), get("projector_out"));

        // the expanded prompt's placeholder runs: one per image, each as long as its grid's merged tokens
        let mut runs: Vec<vision::PlaceholderRun> = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            if t == tokens.image && (i == 0 || ids[i - 1] != tokens.image) {
                runs.push(vision::PlaceholderRun { start: i, tokens: 0 });
            }
            if t == tokens.image {
                runs.last_mut().expect("a run is open").tokens += 1;
            }
        }
        assert_eq!(runs.len(), grids.len(), "{name}: one placeholder run per image");
        for (r, g) in runs.iter().zip(&grids) {
            assert_eq!(r.tokens, vision::llm_tokens(*g, merge).unwrap(), "{name}: a run of {g:?}");
        }
        let covered: usize = vision::scatter_runs(&runs, 0..s).iter().map(|r| r.rows).sum();
        assert_eq!(covered, runs.iter().map(|r| r.tokens).sum::<usize>(), "{name}: every placeholder row is scattered once");

        // the 3-D positions the trunk rotates by, from the prompt and the grids
        let (flat, _) = vision::prompt_rope3(&ids, &grids, &tokens, merge).unwrap_or_else(|e| panic!("{name}: {e}"));
        for t in 0..s {
            for axis in 0..3 {
                assert_eq!(flat[3 * t + axis] as f32, want_pos[axis * s + t], "{name} token {t} axis {axis}");
            }
        }

        // the joint tower run, then each image alone: an image's rows are the same bits in the joint run as alone
        let joint = host.forward(&pixels, &grids).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (cv, cp) = (cosine(&joint.vision_out, &want_vision), cosine(&joint.projector_out, &want_proj));
        eprintln!("{name}: {} images, vision cos {cv:.6}, projector cos {cp:.6}, {} tokens", grids.len(), joint.tokens);
        assert!(cv >= 0.9999, "{name}: vision_out cosine {cv}");
        assert!(cp >= 0.9999, "{name}: projector_out cosine {cp}");
        let (mut patch_at, mut row_at) = (0usize, 0usize);
        for g in &grids {
            let n = g[0] * g[1] * g[2];
            let alone =
                host.forward(&pixels[patch_at * pin..(patch_at + n) * pin], &[*g]).unwrap_or_else(|e| panic!("{name}: {e}"));
            let joint_rows = &joint.projector_out[row_at * text..(row_at + alone.tokens) * text];
            assert!(
                joint_rows == &alone.projector_out[..],
                "{name}: an image's rows differ between the joint run and its own run"
            );
            let want = &want_proj[row_at * text..(row_at + alone.tokens) * text];
            assert!(cosine(&alone.projector_out, want) >= 0.9999, "{name}: image rows at {row_at}");
            patch_at += n;
            row_at += alone.tokens;
        }
        assert_eq!(row_at, joint.tokens, "{name}: the runs cover the features");
        eprintln!("{name}: device checks pending (GPU trunk): {device:?}");
    }
    assert!(images > 0, "no image fixture with `vision_out` in {fix}");
    eprintln!(
        "fixtures: {prompts} prompts checked ({images} with images); the trunk's hidden states and logits are not checked here"
    );
}

#[test]
fn the_f16_decoder_is_exact_on_the_values_the_fixtures_use() {
    // 0x3c00 = 1.0, 0xc000 = -2.0, 0x0001 = 2^-24 (smallest subnormal), 0x7bff = 65504, 0x7c00 = inf
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert!(f16_to_f32(0x7c00).is_infinite());
    let raw = [0x00u8, 0x3c, 0x00, 0xc0];
    assert_eq!(values("F16", &raw).unwrap(), vec![1.0, -2.0]);
    assert_eq!(values("BF16", &[0x80, 0x3f]).unwrap(), vec![1.0]);
}

#[test]
fn the_safetensors_reader_round_trips_the_dtypes_the_fixtures_use() {
    // a two-tensor file: F32 [2] = [1.5, -2.0] and I64 [1, 3] = [5, 6, 7]
    let header =
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"g":{"dtype":"I64","shape":[1,3],"data_offsets":[8,32]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&1.5f32.to_le_bytes());
    bytes.extend_from_slice(&(-2.0f32).to_le_bytes());
    for v in [5i64, 6, 7] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let dir = std::env::temp_dir().join(format!("ling32_st_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.safetensors");
    std::fs::write(&path, &bytes).unwrap();
    let st = SafeTensors::open(&path).unwrap();
    assert_eq!(st.names().len(), 2);
    let (dt, shape, raw) = st.raw("a").unwrap();
    assert_eq!((dt.as_str(), shape.as_slice()), ("F32", &[2usize][..]));
    assert_eq!(values(&dt, raw).unwrap(), vec![1.5, -2.0]);
    let (dt, shape, raw) = st.raw("g").unwrap();
    assert_eq!((dt.as_str(), shape.as_slice()), ("I64", &[1usize, 3][..]));
    assert_eq!(values(&dt, raw).unwrap(), vec![5.0, 6.0, 7.0]);
    assert!(st.raw("missing").is_none());
    std::fs::remove_dir_all(&dir).ok();
}

/// Unconditional host coverage of the VL prompt path (no fixture, no GPU): a text-only prompt collapses to the 1-D positions
/// with rope delta 0, a single image and two images expand into their pad runs, the 3-D positions of the text after a run
/// continue at the run's maximum + 1 on all three axes, the delta is that continuation's offset, and the host tower delivers
/// exactly the tokens each run reserves. The per-row RoPE angles those positions feed run on the GPU (`rope::row_positions` and the staged
/// row tables are the host side); the pod's device check is the module doc's.
#[test]
fn text_single_and_multi_image_prompts_chain_their_positions_and_feature_counts() {
    let cfg = BailingConfig::from_dir(&testdata_dir()).unwrap_or_else(|e| panic!("testdata config: {e}"));
    let vcfg = cfg.vision.clone().expect("the testdata config is a VL pack");
    let tokens = cfg.tokens.clone().expect("the testdata config is a VL pack");
    let merge = vcfg.spatial_merge_size;
    let tower = vision::synthetic(&vcfg, cfg.hidden, 7);
    let grid_a = [1usize, 4, 4];
    let grid_b = [1usize, 2, 4];
    let n_a = vision::llm_tokens(grid_a, merge).unwrap();
    let n_b = vision::llm_tokens(grid_b, merge).unwrap();
    let pixels = |grid: [usize; 3]| vec![0.25f32; grid[0] * grid[1] * grid[2] * vcfg.patch_in()];

    // text only: every token's three axes equal its 1-D position and the delta is 0 (the 1-D path)
    let text: Vec<u32> = vec![11, 12, 13, 14];
    let (pos, delta) = vision::prompt_positions(&text, &[], &tokens, merge).unwrap();
    assert_eq!(delta, 0, "a text-only prompt has no rope delta");
    for (i, p) in pos.iter().enumerate() {
        assert_eq!(*p, [i as i64; 3], "text token {i} is its 1-D position on every axis");
    }

    // one image: text, the pad run, text. The run's H/W cover the merged grid once each; the text after it continues at max + 1.
    let prompt = vec![11, tokens.vision_start, tokens.image, tokens.vision_end, 12];
    let expanded = vision::expand_image_pads(&prompt, &[grid_a], &tokens, merge, &[]).unwrap();
    assert_eq!(expanded.iter().filter(|&&x| x == tokens.image).count(), n_a, "one pad per reserved feature row");
    let (pos, delta) = vision::prompt_positions(&expanded, &[grid_a], &tokens, merge).unwrap();
    let run: Vec<usize> = expanded.iter().enumerate().filter(|(_, &x)| x == tokens.image).map(|(i, _)| i).collect();
    let (lo, hi) = (run[0], *run.last().unwrap());
    assert_eq!(hi + 1 - lo, n_a, "the pad run is contiguous");
    let t0 = pos[lo][0];
    let mut hw: Vec<(i64, i64)> = run
        .iter()
        .map(|&i| {
            assert_eq!(pos[i][0], t0, "a run's T axis is constant");
            (pos[i][1], pos[i][2])
        })
        .collect();
    hw.sort();
    hw.dedup();
    assert_eq!(hw.len(), n_a, "each merged (H, W) cell appears once");
    let run_max = run.iter().map(|&i| pos[i].into_iter().max().unwrap()).max().unwrap();
    // the reference's convention (rope.rs case A): the end token sits at the run's maximum, the text after it at maximum + 1
    assert_eq!(pos[hi + 1], [run_max; 3], "<|vision_end|> sits at the run's maximum on every axis");
    assert_eq!(pos[hi + 2], [run_max + 1; 3], "the text after the run continues at maximum + 1 on every axis");
    let overall = pos.iter().map(|p| p.into_iter().max().unwrap()).max().unwrap();
    assert_eq!(delta, overall + 1 - expanded.len() as i64, "delta = max position + 1 - token count (the reference's convention)");

    // two images with text between: the second run starts after the first run's continuation, and the tower yields each count
    let prompt2 = vec![
        11,
        tokens.vision_start,
        tokens.image,
        tokens.vision_end,
        12,
        tokens.vision_start,
        tokens.image,
        tokens.vision_end,
        13,
    ];
    let expanded2 = vision::expand_image_pads(&prompt2, &[grid_a, grid_b], &tokens, merge, &[]).unwrap();
    let (pos2, delta2) = vision::prompt_positions(&expanded2, &[grid_a, grid_b], &tokens, merge).unwrap();
    let pads2: Vec<usize> = expanded2.iter().enumerate().filter(|(_, &x)| x == tokens.image).map(|(i, _)| i).collect();
    assert_eq!(pads2.len(), n_a + n_b, "both runs' pads are present");
    let first_end = pads2[n_a - 1];
    let second_start = pads2[n_a];
    let first_max = pads2[..n_a].iter().map(|&i| pos2[i].into_iter().max().unwrap()).max().unwrap();
    let second_t = pos2[second_start][0];
    assert!(second_t > first_max, "the second image's T starts after the first image's continuation");
    assert_eq!(pos2[first_end + 1], [first_max; 3], "the first run's <|vision_end|> sits at its maximum");
    assert_eq!(pos2[first_end + 2], [first_max + 1; 3], "the text between the runs continues at the first run's maximum + 1");
    let overall2 = pos2.iter().map(|p| p.into_iter().max().unwrap()).max().unwrap();
    assert_eq!(delta2, overall2 + 1 - expanded2.len() as i64, "two images: delta = max position + 1 - token count");

    // the host tower reserves exactly the tokens the runs reserve, per image and for both images in one call
    let out_a = tower.forward(&pixels(grid_a), &[grid_a]).unwrap();
    assert_eq!(out_a.tokens, n_a);
    let out_b = tower.forward(&pixels(grid_b), &[grid_b]).unwrap();
    assert_eq!(out_b.tokens, n_b);
    let mut both = pixels(grid_a);
    both.extend(pixels(grid_b));
    let out_ab = tower.forward(&both, &[grid_a, grid_b]).unwrap();
    assert_eq!(out_ab.tokens, n_a + n_b, "two images in one call reserve both runs' tokens");
}
