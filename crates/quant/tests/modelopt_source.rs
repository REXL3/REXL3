//! ModelOpt NVFP4 / MXFP8 stacked expert tensors read through `gb_quant::source` decode one expert at a time, and any
//! other tensor is refused by name.
use gb_quant::source::{modelopt_expert, Source};
use std::path::{Path, PathBuf};

fn scratch(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rexl3-modelopt-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A one-file safetensors checkpoint of the given raw tensors (name, dtype, shape, bytes).
fn write_checkpoint(dir: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
            dims.join(","),
            data.len()
        ));
    }
    let mut header = format!("{{{}}}", entries.join(","));
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn modelopt_experts_decode_by_format_and_expert() {
    let dir = scratch("decode");
    // two NVFP4 experts of [1, 16]: expert 1 has codes 0x22 (1.0, 1.0), scale 2.0 (0x40), amax 3, denominator 6
    let mut codes = vec![0u8; 16];
    codes[8..].fill(0x22);
    write_checkpoint(
        &dir,
        &[
            ("w", "U8", vec![2, 1, 8], codes),
            ("w_scale", "F8_E4M3", vec![2, 1, 1], vec![0x38, 0x40]),
            ("w_amax", "F32", vec![2], f32s(&[6.0, 3.0])),
            ("w_outer_scale_denominator", "F32", vec![1], f32s(&[6.0])),
            ("m", "F8_E4M3", vec![1, 1, 32], vec![0x38; 32]),
            ("m_scale", "U8", vec![1, 1, 1], vec![126]),
            ("b", "BF16", vec![1, 1, 32], vec![0; 64]),
            ("b_scale", "U8", vec![1, 1, 1], vec![127]),
        ],
    );
    let src = Source::open(&dir).unwrap();
    let e = modelopt_expert(&src, "w", 1).unwrap();
    assert_eq!(e.shape, vec![1, 16]);
    assert!(e.data.iter().all(|x| *x == 1.0), "{:?}", e.data); // 1.0 * 2.0 * (3 / 6)
    assert!(modelopt_expert(&src, "w", 0).unwrap().data.iter().all(|x| *x == 0.0));
    let m = modelopt_expert(&src, "m", 0).unwrap();
    assert_eq!(m.shape, vec![1, 32]);
    assert!(m.data.iter().all(|x| *x == 0.5));
    let err = modelopt_expert(&src, "b", 0).err().unwrap().to_string();
    assert!(err.contains("b: not a ModelOpt NVFP4 or MXFP8 expert tensor"), "{err}");
    assert_eq!(src.dtype("w_scale"), Some("F8_E4M3"));
    assert_eq!(src.dtype("missing"), None);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The reference loader's own output on real checkpoint bytes (`tools/inkling2_oracle_dequant.py`), bit for bit.
#[test]
#[ignore = "needs REXL3_INKLING2_ORACLE=<dir written by tools/inkling2_oracle_dequant.py>"]
fn real_inkling_experts_equal_the_reference_loader_bit_for_bit() {
    let dir = PathBuf::from(std::env::var("REXL3_INKLING2_ORACLE").expect("REXL3_INKLING2_ORACLE"));
    let src = Source::open(&dir).unwrap();
    let mut checked = 0;
    for name in src.names().filter(|n| n.starts_with("src.") && n.ends_with("_weight")).cloned().collect::<Vec<_>>() {
        let ours = modelopt_expert(&src, &name, 0).unwrap();
        let reference = src.f32(&format!("ref.{}", &name[4..])).unwrap();
        assert_eq!(ours.data.len(), reference.len(), "{name}");
        let differ = ours.data.iter().zip(&reference).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differ, 0, "{name}: {differ} of {} values differ", reference.len());
        checked += 1;
    }
    assert_eq!(checked, 4, "the oracle file holds one NVFP4 and one MXFP8 layer, w13 and w2 each");
}
