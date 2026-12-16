//! DeepSeek-V4.1 `compress_ratios`: the config parser accepts the ratios the KV memory layout prices and no other
//! (REXL3/REXL3#157). CPU only: the committed fixture is the pack's own `config.json`.
use gb_model::families::deepseek_v41::config::SUPPORTED_COMPRESS_RATIOS;
use gb_model::families::deepseek_v41::DeepseekV41Config;
use serde_json::{json, Value};

fn fixture() -> Value {
    serde_json::from_str(include_str!("../../../testdata/deepseek_v41/config.json")).expect("the fixture is JSON")
}

#[test]
fn the_packs_config_loads_and_uses_only_the_supported_ratios() {
    let c = DeepseekV41Config::from_json(&fixture()).expect("the pack's own config loads");
    assert_eq!(c.compress.ratios.len(), 43, "40 trunk layers and 3 NextN layers");
    assert!(c.compress.ratios.iter().all(|r| SUPPORTED_COMPRESS_RATIOS.contains(r)), "{:?}", c.compress.ratios);
    assert_eq!(SUPPORTED_COMPRESS_RATIOS, [0, 1, 2]);
}

#[test]
fn a_ratio_the_layout_does_not_price_is_refused_with_its_entry_and_the_supported_values() {
    // a trunk layer, the last trunk layer and a NextN entry; ratios that divide the page and ratios that do not
    for (entry, ratio) in [(2usize, 4u64), (20, 3), (39, 8), (42, 4), (0, 255), (5, 256), (7, u32::MAX as u64)] {
        let mut j = fixture();
        j["text_config"]["compress_ratios"][entry] = json!(ratio);
        let e = DeepseekV41Config::from_json(&j).expect_err("refused");
        let want = format!("compress_ratios[{entry}]` is {ratio}, this engine implements ratios [0, 1, 2]");
        assert!(e.contains(&want), "entry {entry}, ratio {ratio}: {e}");
    }
}
