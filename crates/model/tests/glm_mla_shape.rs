//! GLM-5.3 attention shape: the config parser accepts the one shape the MLA kernels are compiled for and refuses another
//! with both shapes named. CPU only: the committed fixtures are the packs' own `config.json`.
use gb_model::families::glm::config::MLA_KERNEL_SHAPE;
use gb_model::families::glm::GlmConfig;
use serde_json::{json, Value};

const SUPPORTED: &str = "built for num_attention_heads=64, kv_lora_rank=512, qk_nope_head_dim=256, v_head_dim=256 only";

fn fixture() -> Value {
    serde_json::from_str(include_str!("../../../testdata/glm53/config.json")).expect("the fixture is JSON")
}

fn refused(edit: impl FnOnce(&mut Value)) -> String {
    let mut j = fixture();
    edit(&mut j["text_config"]);
    GlmConfig::from_json(&j).expect_err("refused")
}

#[test]
fn both_committed_pack_configs_have_the_kernels_shape_and_load() {
    assert_eq!(
        MLA_KERNEL_SHAPE,
        [gb_cuda::mla::N_HEADS, gb_cuda::mla::LATENT_DIM, gb_cuda::mla::NOPE_DIM, gb_cuda::mla::NOPE_DIM]
    );
    assert_eq!(MLA_KERNEL_SHAPE, [64, 512, 256, 256]);
    for text in [include_str!("../../../testdata/glm53/config.json"), include_str!("../../../testdata/glm53-sc410/config.json")] {
        let c = GlmConfig::from_json(&serde_json::from_str(text).unwrap()).expect("a shipped config loads");
        assert_eq!([c.mla.heads, c.mla.kv_lora_rank, c.mla.qk_nope_head_dim, c.mla.v_head_dim], MLA_KERNEL_SHAPE);
        assert_eq!(c.mla.qk_rope_head_dim, 0);
    }
}

#[test]
fn another_shape_is_refused_with_the_shape_found_and_the_shape_supported() {
    let e = refused(|t| {
        t["num_attention_heads"] = json!(32);
        t["num_key_value_heads"] = json!(32);
    });
    assert!(e.contains("attention shape is num_attention_heads=32, kv_lora_rank=512") && e.contains(SUPPORTED), "{e}");
    let e = refused(|t| t["kv_lora_rank"] = json!(256));
    assert!(e.contains("kv_lora_rank=256") && e.contains(SUPPORTED), "{e}");
    let e = refused(|t| t["v_head_dim"] = json!(128));
    assert!(e.contains("v_head_dim=128") && e.contains(SUPPORTED), "{e}");
    // 192 + 320 rows a head is the supported total (512): tensor sizes alone would not tell it from 256 + 256
    let e = refused(|t| {
        t["qk_nope_head_dim"] = json!(192);
        t["qk_head_dim"] = json!(192);
        t["v_head_dim"] = json!(320);
    });
    assert!(e.contains("qk_nope_head_dim=192, v_head_dim=320") && e.contains(SUPPORTED), "{e}");
}

#[test]
fn a_config_with_a_rope_part_is_still_refused_by_the_rope_check_first() {
    // the shape of the full GLM-5.3 model: 192 + 64 rope
    let e = refused(|t| {
        t["qk_nope_head_dim"] = json!(192);
        t["qk_rope_head_dim"] = json!(64);
    });
    assert!(e.contains("qk_rope_head_dim` is 64"), "{e}");
}
