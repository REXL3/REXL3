use gb_quant::teacher::muse::MuseConfig;
use serde_json::json;

#[test]
fn muse_config_parses_sliding_rope_and_global_nope_layers() {
    let tmp = std::env::temp_dir().join(format!("rexl3_muse_cfg_it_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let cfg_json = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": {
            "hidden_size": 6656,
            "num_hidden_layers": 4,
            "vocab_size": 202048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 19968,
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 20.0,
            "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0.0]
        }
    });
    std::fs::write(tmp.join("config.json"), serde_json::to_vec(&cfg_json).unwrap()).unwrap();
    let cfg = MuseConfig::load(&tmp).unwrap();
    assert_eq!(cfg.layers, 4);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.rope_theta, vec![10000.0, 10000.0, 10000.0, 0.0]);
    assert_eq!(cfg.prefix, "model.language_model");
    let _ = std::fs::remove_dir_all(&tmp);
}
