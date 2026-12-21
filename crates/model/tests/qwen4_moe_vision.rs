//! Qwen4-MoE vision (`vision_qwen4_moe`): the component is built, the family declares
//! vision support and Qwen3.8 preprocessing, the memory model prices the 2048-wide
//! vision features through its Flash-Next twin, and the vision tower config check
//! accepts the Qwen4-MoE hidden width.

use gb_model::family::{Registry, BUILT_COMPONENTS};
use gb_model::memory::{MemoryOptions, VisionOptions};
use gb_model::serve::ServeOptions;
use gb_model::vision;
use gb_vision::preprocessor::ImagePreprocessor;

const QWEN4_CONFIG: &str = include_str!("../../../testdata/qwen4_moe/config.json");

fn temp_qwen4_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-qwen4-vision-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), QWEN4_CONFIG).unwrap();
    dir
}

#[test]
fn qwen4_moe_vision_is_built_and_preprocessed_as_qwen38() {
    assert!(BUILT_COMPONENTS.contains(&"vision_qwen4_moe"));
    let dir = temp_qwen4_dir("built");
    let (fam, plan) = Registry::global().probe(&dir).unwrap();
    assert_eq!(fam.id(), "qwen4_moe");
    assert_eq!(plan.unbuilt_vision(), None, "qwen4_moe vision must be marked built");
    assert!(plan.missing_components().is_empty());
    let o = ServeOptions::new(dir.clone());
    let prep = fam.image_preprocessor(&dir, &o).unwrap().expect("qwen4_moe exposes image preprocessing");
    let qwen38 = gb_vision::Preprocessing::qwen38();
    assert_eq!((prep.family(), prep.id()), (qwen38.family(), qwen38.id()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_moe_capabilities_offer_the_built_vision_tower() {
    let cap = gb_model::capabilities::family("qwen4_moe").expect("qwen4_moe capabilities registered");
    assert!(cap.servable);
    let (_, vis) = cap.roles.iter().find(|(role, _)| *role == "vision").expect("vision role declared");
    assert!(vis.reason.is_none());
    assert!(!vis.widths.is_empty());
}

#[test]
fn qwen4_moe_memory_prices_vision_features_and_config_accepts_2048() {
    vision::check_config_with_out_hidden(QWEN4_CONFIG, 2048).expect("Qwen4-MoE tower is 2048 wide");
    let dir = temp_qwen4_dir("mem");
    let (_, plan) = Registry::global().probe(&dir).unwrap();
    let text = plan.memory_profile(&MemoryOptions { vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
    let with = plan
        .memory_profile(&MemoryOptions { vision: Some(VisionOptions::SERVER_DEFAULT), ..MemoryOptions::serving_defaults() })
        .unwrap();
    assert!(text.vision().is_none());
    let v = with.vision().expect("vision memory must be priced");
    assert_eq!(v.feature_bytes_per_image, 4096 * 2048 * 2);
    assert!(v.encoder_scratch_bytes > 0);
    let _ = std::fs::remove_dir_all(&dir);
}
