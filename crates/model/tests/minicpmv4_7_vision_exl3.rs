//! The MiniCPM-V-4.7 vision tower and window merger as checkpoints store them: plain BF16 or F16 tensors, or 8-bit EXL3
//! linears whose two dimensions are Hadamard-padded to multiples of 128 and whose bias is half precision. Pure header
//! checks on the committed inventory; no weight data and no CUDA context.

use gb_model::families::minicpmv4_7::config::MiniCpmConfig;
use gb_model::families::minicpmv4_7::inventory::{check, expand_table, Tensors, MERGER_PREFIX, VISION_PREFIX};

const TABLE: &str = include_str!("../../../testdata/minicpmv4_7/tensor_inventory.tsv");
const CONFIG: &str = include_str!("../../../testdata/minicpmv4_7/config.json");

fn config() -> MiniCpmConfig {
    MiniCpmConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
}

fn table() -> Tensors {
    expand_table(TABLE).unwrap()
}

fn is_vision_linear(name: &str, shape: &[usize]) -> bool {
    (name.starts_with(VISION_PREFIX) || name.starts_with(MERGER_PREFIX))
        && name.ends_with(".weight")
        && shape.len() == 2
        && !name.ends_with("position_embedding.weight")
}

/// Rewrites every vision linear as an 8-bit EXL3 group with padded dimensions and a padded bias, and every vision tensor
/// as F16, the way the converter writes an F16 vision tower.
fn as_exl3_f16(t: &mut Tensors) -> usize {
    let linears: Vec<(String, Vec<usize>)> =
        t.iter().filter(|(n, (_, s))| is_vision_linear(n, s)).map(|(n, (_, s))| (n.clone(), s.clone())).collect();
    for (name, shape) in &linears {
        let base = name.strip_suffix(".weight").unwrap();
        let (n, k) = (shape[0], shape[1]);
        let (np, kp) = (n.div_ceil(128) * 128, k.div_ceil(128) * 128);
        t.remove(name);
        t.insert(format!("{base}.trellis"), ("I16".into(), vec![kp / 16, np / 16, 8 * 16]));
        t.insert(format!("{base}.suh"), ("F16".into(), vec![kp]));
        t.insert(format!("{base}.svh"), ("F16".into(), vec![np]));
        t.insert(format!("{base}.mul1"), ("I32".into(), vec![]));
        t.get_mut(&format!("{base}.bias")).unwrap().1 = vec![np];
    }
    for (name, (dtype, _)) in t.iter_mut() {
        if (name.starts_with(VISION_PREFIX) || name.starts_with(MERGER_PREFIX)) && dtype == "BF16" {
            *dtype = "F16".into();
        }
    }
    linears.len()
}

#[test]
fn the_committed_bf16_vision_tower_is_accepted() {
    let cfg = config();
    let e = check(&cfg, &table());
    assert!(e.is_empty(), "{:#?}", &e[..e.len().min(8)]);
}

#[test]
fn an_f16_vision_tower_with_padded_eight_bit_exl3_linears_is_accepted() {
    let cfg = config();
    let mut t = table();
    // 170 vision and merger linears: 27 encoder layers x 6, the window merger's 4 attention and 2 MLP linears, and the
    // projector's 2 linears, which the converter quantizes alongside the tower
    assert_eq!(as_exl3_f16(&mut t), 170);
    let e = check(&cfg, &t);
    assert!(e.is_empty(), "{:#?}", &e[..e.len().min(8)]);
    assert_eq!(t["model.vision_tower.encoder.layers.0.mlp.fc1.trellis"].1, vec![72, 272, 128]);
    assert_eq!(t["model.vision_tower.encoder.layers.0.mlp.fc1.bias"].1, vec![4352]);
    assert_eq!(t["model.vision_tower.vit_merger.linear_1.trellis"].1, vec![288, 1080, 128]);
    assert_eq!(t["model.vision_tower.vit_merger.linear_1.bias"].1, vec![17280]);
}

#[test]
fn an_exl3_vision_bias_of_the_wrong_width_is_named() {
    let cfg = config();
    let mut t = table();
    as_exl3_f16(&mut t);
    let bias = "model.vision_tower.encoder.layers.0.mlp.fc1.bias";
    t.get_mut(bias).unwrap().1 = vec![4351];
    let e = check(&cfg, &t);
    assert!(e.iter().any(|m| m.starts_with(bias) && m.contains("shape")), "{e:?}");
}

#[test]
fn an_exl3_vision_bias_in_f32_is_named() {
    let cfg = config();
    let mut t = table();
    as_exl3_f16(&mut t);
    let bias = "model.vision_tower.encoder.layers.0.self_attn.q_proj.bias";
    t.get_mut(bias).unwrap().0 = "F32".into();
    let e = check(&cfg, &t);
    assert!(e.iter().any(|m| m.starts_with(bias) && m.contains("dtype F32")), "{e:?}");
}

#[test]
fn a_missing_exl3_vision_bias_is_named() {
    let cfg = config();
    let mut t = table();
    as_exl3_f16(&mut t);
    let bias = "model.vision_tower.vit_merger.linear_2.bias";
    t.remove(bias);
    let e = check(&cfg, &t);
    assert!(e.iter().any(|m| m.starts_with(bias) && m.contains("missing")), "{e:?}");
}
