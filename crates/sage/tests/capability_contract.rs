//! The capability contract between the engine and gb-sage, checked on the engine's own export.
//!
//! `fixtures/engine_capabilities_545ccfdc.json` is `rexl3-serve --capabilities` on main 545ccfdc: the eight families the
//! engine names. The tests hold the reader to it: a family the engine does not serve offers nothing; every breach of the
//! contract is refused by name; the identity the engine prints is the identity the reader computes; and a drafter's
//! eval keeps its acceptance figures.

use gb_sage::capability::{Capabilities, CapabilityError, Route, Tier};
use gb_sage::hy4_flash;
use gb_sage::plan_table;
use gb_sage::recipe::{Choice, Recipe};
use gb_sage::units::{LinearSpec, Unit, UnitList};
use serde_json::{json, Value};
use std::path::PathBuf;

const EXPORT: &str = include_str!("fixtures/engine_capabilities_545ccfdc.json");
const DRAFTER_EVAL: &str = include_str!("fixtures/drafter_eval.json");
const STAND_IN: &str = include_str!("../families/hy_v4_flash.capabilities.json");

fn export() -> Vec<Value> {
    serde_json::from_str(EXPORT).expect("the export fixture is a JSON array")
}

fn engine_doc(id: &str) -> Value {
    export().into_iter().find(|f| f["family"] == id).unwrap_or_else(|| panic!("the export has no `{id}`"))
}

fn family(id: &str) -> Capabilities {
    Capabilities::parse(&engine_doc(id).to_string()).unwrap_or_else(|e| panic!("{id}: {e}"))
}

/// The engine's export of `id` after `edit`; the identity is left as printed, so an edit to the menu must fail it.
fn doc_with(id: &str, edit: impl FnOnce(&mut Value)) -> Result<Capabilities, CapabilityError> {
    let mut doc = engine_doc(id);
    edit(&mut doc);
    Capabilities::parse(&doc.to_string())
}

fn widths(c: &Capabilities, role: &str) -> Vec<f64> {
    c.widths(role).unwrap_or_else(|e| panic!("{}: {e}", c.family)).iter().map(|b| b.as_f64()).collect()
}

/// A model of one linear per role, 256 x 256 (a multiple of the block, so the block rule never refuses it).
fn units_for(roles: &[&str]) -> UnitList {
    let linears = roles
        .iter()
        .enumerate()
        .map(|(i, r)| LinearSpec { key: format!("l{i}"), inputs: 256, outputs: 256, role: r.to_string() })
        .collect();
    UnitList { model_type: "toy".into(), units: vec![Unit::LinearGroup { name: "g".into(), input: "x".into(), linears }] }
}

fn recipe_of(units: &UnitList, bits: f64) -> Recipe {
    Recipe {
        model_type: units.model_type.clone(),
        policy: "test".into(),
        seed: 0,
        choices: units.linears().map(|l| (l.key.clone(), Choice::Bits(bits))).collect(),
        source_header: String::new(),
    }
}

fn write_tmp(name: &str, text: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("cap-contract-{}-{name}.json", std::process::id()));
    std::fs::write(&p, text).expect("write a scratch eval file");
    p
}

#[test]
fn the_engine_export_parses_and_its_identity_is_recomputed_to_the_same_value() {
    let docs = export();
    assert_eq!(docs.len(), 8, "the export names eight families");
    for doc in &docs {
        let c = Capabilities::parse(&doc.to_string()).unwrap_or_else(|e| panic!("{}: {e}", doc["family"]));
        assert_eq!(c.family, doc["family"].as_str().unwrap());
        assert_eq!(c.sha256.as_deref(), doc["sha256"].as_str(), "{}", c.family);
        assert_eq!(c.identity_sha256(), doc["sha256"].as_str().unwrap(), "{}: the identity is computed, not copied", c.family);
    }
}

#[test]
fn a_family_the_engine_does_not_serve_offers_no_widths_and_no_recipe_validates_for_it() {
    // the verified bug: `mimo_v2` (servable false, every role tier none) was offered widths 1 to 8
    let c = family("mimo_v2");
    assert!(!c.servable);
    for role in ["expert", "attention", "head"] {
        match c.widths(role) {
            Err(CapabilityError::Refused(m)) => assert!(m.contains("`mimo_v2`") && m.contains("not servable yet"), "{m}"),
            other => panic!("{role}: {other:?}"),
        }
    }
    let units = units_for(&["expert", "head"]);
    match recipe_of(&units, 4.0).validate(&units, &c) {
        Err(gb_sage::recipe::RecipeError::Unservable(bad)) => {
            assert_eq!(bad.len(), 2, "{bad:?}");
            assert!(bad.iter().all(|b| b.contains("not servable yet")), "{bad:?}");
        }
        other => panic!("a recipe must not validate for a family the engine refuses: {other:?}"),
    }
}

#[test]
fn a_served_family_offers_the_widths_the_engine_lists() {
    let g = family("glm5_next");
    assert_eq!(widths(&g, "expert"), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(g.roles["expert"].tier, Tier::Fast);
    // bailing_moe_v3 also decodes the half widths
    let b = family("bailing_moe_v3");
    let w = widths(&b, "expert");
    assert!(w.contains(&1.5) && w.contains(&2.5) && w.contains(&3.5), "{w:?}");
    // a role the family does not have is an invalid request, not a refusal
    assert!(matches!(family("qwen3_5").widths("expert"), Err(CapabilityError::Invalid(m)) if m.contains("has no role `expert`")));
    // a recipe on the menu validates
    let units = units_for(&["expert", "head"]);
    assert_eq!(recipe_of(&units, 4.0).validate(&units, &g), Ok(()));
}

#[test]
fn a_family_with_no_capture_route_is_refused_calibration_by_name() {
    for id in ["glm5_next", "qwen_flash_next", "mimo_v2", "nemotron_h_omni", "deepseek_v41", "bailing_moe_v3"] {
        let c = family(id);
        assert_eq!(c.capture.route, Route::None, "{id}");
        match c.calibration() {
            Err(CapabilityError::Refused(m)) => {
                assert!(m.contains(&format!("`{id}`")) && m.contains("no calibration route"), "{m}")
            }
            other => panic!("{id}: {other:?}"),
        }
    }
    for id in ["qwen3_5", "minicpmv4_7"] {
        assert_eq!(family(id).calibration().unwrap().route, Route::Rust, "{id}");
    }
}

#[test]
fn schema_is_checked_by_name() {
    let other = doc_with("qwen3_5", |d| d["schema"] = json!("rexl3.capabilities.v2"));
    assert!(
        matches!(&other, Err(CapabilityError::Invalid(m)) if m.contains("schema `rexl3.capabilities.v2` is not `rexl3.capabilities.v1`")),
        "{other:?}"
    );
    let absent = doc_with("qwen3_5", |d| {
        d.as_object_mut().unwrap().remove("schema");
    });
    assert!(matches!(&absent, Err(CapabilityError::Invalid(m)) if m.contains("no `schema`")), "{absent:?}");
}

#[test]
fn a_menu_that_does_not_match_its_identity_is_refused() {
    // one width less on qwen3_5's attention role, identity left as printed
    let r = doc_with("qwen3_5", |d| d["roles"]["attention"]["widths"] = json!([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]));
    assert!(matches!(&r, Err(CapabilityError::Invalid(m)) if m.contains("does not match the menu")), "{r:?}");
}

#[test]
fn a_malformed_sha256_is_refused_and_an_absent_one_is_allowed() {
    let bad = doc_with("qwen3_5", |d| d["sha256"] = json!("sha256:ABC"));
    assert!(matches!(&bad, Err(CapabilityError::Invalid(m)) if m.contains("is not `sha256:`")), "{bad:?}");
    let none = doc_with("qwen3_5", |d| {
        d.as_object_mut().unwrap().remove("sha256");
    })
    .unwrap();
    assert_eq!(none.sha256, None);
    assert!(none.identity_sha256().starts_with("sha256:"));
}

#[test]
fn a_family_that_is_not_servable_must_say_so_in_its_reason() {
    let r = doc_with("mimo_v2", |d| d["reason"] = json!("no engine"));
    assert!(matches!(&r, Err(CapabilityError::Invalid(m)) if m.contains("must begin `not servable yet: `")), "{r:?}");
}

#[test]
fn tiers_need_their_reasons_and_fast_widths_belong_to_generic() {
    let none_unexplained = doc_with("glm5_next", |d| {
        d["roles"]["expert"] = json!({"widths": [4], "keep_precision": false, "tier": "none", "reason": "broken"})
    });
    assert!(matches!(&none_unexplained, Err(CapabilityError::Invalid(m)) if m.contains("must begin `not servable yet: `")));
    let generic_no_fast =
        doc_with("glm5_next", |d| d["roles"]["expert"] = json!({"widths": [3, 4], "tier": "generic", "reason": "slow path"}));
    assert!(matches!(&generic_no_fast, Err(CapabilityError::Invalid(m)) if m.contains("needs `fast_widths`")));
    let generic_no_reason =
        doc_with("glm5_next", |d| d["roles"]["expert"] = json!({"widths": [3, 4], "tier": "generic", "fast_widths": [4]}));
    assert!(matches!(&generic_no_reason, Err(CapabilityError::Invalid(m)) if m.contains("needs a `reason`")));
    let fast_with_fast =
        doc_with("glm5_next", |d| d["roles"]["expert"] = json!({"widths": [3, 4], "tier": "fast", "fast_widths": [3]}));
    assert!(matches!(&fast_with_fast, Err(CapabilityError::Invalid(m)) if m.contains("only applies to tier `generic`")));
    let unknown = doc_with("glm5_next", |d| d["roles"]["expert"]["tier"] = json!("turbo"));
    assert!(matches!(&unknown, Err(CapabilityError::Invalid(m)) if m.contains("tier `turbo`")));
}

#[test]
fn a_generic_role_offers_every_width_and_flags_the_ones_off_the_fast_path() {
    let c = doc_with("glm5_next", |d| {
        d.as_object_mut().unwrap().remove("sha256"); // this edit changes the menu, so it changes the identity too
        d["roles"]["expert"] = json!({"widths": [2, 3, 4, 5, 6, 7, 8], "tier": "generic", "fast_widths": [4, 8],
            "reason": "widths 2, 3, 5, 6 and 7 take the generic kernel"});
    })
    .unwrap();
    assert_eq!(widths(&c, "expert"), [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert!(c.is_fast("expert", 4.0) && c.is_fast("expert", 8.0));
    assert!(!c.is_fast("expert", 3.0));
    // a recipe on the generic widths validates: the slow path is flagged, not refused
    let units = units_for(&["expert"]);
    assert_eq!(recipe_of(&units, 3.0).validate(&units, &c), Ok(()));
}

#[test]
fn the_capture_route_is_one_of_three_and_none_needs_its_reason() {
    let r = doc_with("qwen3_5", |d| d["capture"]["route"] = json!("bogus"));
    assert!(matches!(&r, Err(CapabilityError::Invalid(m)) if m.contains("capture route `bogus`")), "{r:?}");
    let r = doc_with("qwen3_5", |d| d["capture"] = json!({"route": "none"}));
    assert!(matches!(&r, Err(CapabilityError::Invalid(m)) if m.contains("needs a `reason`")), "{r:?}");
    // the capture is not part of the identity: a description with no capture still matches its identity, and calibrates nothing
    let c = doc_with("qwen3_5", |d| {
        d.as_object_mut().unwrap().remove("capture");
    })
    .unwrap();
    assert_eq!(c.capture.route, Route::None);
    assert!(c.calibration().is_err());
}

#[test]
fn malformed_json_and_wrong_types_are_parse_refusals() {
    assert!(matches!(Capabilities::parse("{\"schema\": "), Err(CapabilityError::Parse(_))));
    assert!(matches!(Capabilities::parse("[]"), Err(CapabilityError::Parse(_))));
    let r = doc_with("qwen3_5", |d| d["roles"]["attention"]["widths"] = json!("1,2,3"));
    assert!(matches!(r, Err(CapabilityError::Parse(_))), "{r:?}");
    let r = doc_with("qwen3_5", |d| d["block"] = json!("128"));
    assert!(matches!(r, Err(CapabilityError::Parse(_))), "{r:?}");
}

#[test]
fn fields_the_reader_does_not_use_are_ignored() {
    let c = doc_with("glm5_next", |d| {
        d["future_field"] = json!({"anything": [1, 2]});
        d["memory"] = json!({"kv_bytes_per_token": 1024});
    });
    assert!(c.is_ok(), "{c:?}");
}

#[test]
fn a_width_the_format_does_not_store_is_refused_by_name() {
    let r = doc_with("qwen3_5", |d| d["roles"]["attention"]["widths"] = json!([2.25]));
    assert!(matches!(&r, Err(CapabilityError::Invalid(m)) if m.contains("2.25 is not a width the format stores")), "{r:?}");
}

#[test]
fn the_hy4_stand_in_names_every_role_the_adapter_emits_and_offers_nothing_while_unserved() {
    let c = Capabilities::parse(STAND_IN).expect("the stand-in parses");
    assert!(!c.servable && c.sha256.is_none(), "a stand-in is not an engine export");
    for role in ["expert", "shared_expert", "attention", "mlp", "head", "mtp", "vision", "router", "embed", "norm"] {
        assert!(c.roles.contains_key(role), "the stand-in lacks `{role}`");
    }
    for key in [
        "model.layers.0.mlp.experts.0.gate_proj",
        "model.layers.0.mlp.experts.0.down_proj",
        "model.layers.0.shared_experts.up_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.gate_proj",
        "lm_head",
        "model.dfly_layers.0.mlp.down_proj",
        "vit.blocks.0.fc",
    ] {
        let role = hy4_flash::role_of(key);
        assert!(c.roles.contains_key(role), "{key} is role `{role}`, which the stand-in lacks");
    }
    assert!(matches!(c.widths("expert"), Err(CapabilityError::Refused(_))));
    assert!(matches!(c.calibration(), Err(CapabilityError::Refused(_))));
}

#[test]
fn a_drafter_eval_keeps_its_acceptance_figures_and_orders_no_row() {
    // the fixture is `rexl3-quant eval --role drafter` on three anchors of two tokens (scored by hand: source 5/3, pack 4/3)
    let p = write_tmp("drafter", DRAFTER_EVAL);
    let q = plan_table::load_quality(&p).expect("a drafter eval loads");
    let a = &q.value["acceptance"];
    assert_eq!(q.label, "measured");
    let close = |v: &Value, want: f64| v.as_f64().is_some_and(|x| (x - want).abs() < 1e-9);
    assert!(close(&a["pack_accepted_per_round"], 4.0 / 3.0), "{a}");
    assert!(close(&a["source_accepted_per_round"], 5.0 / 3.0), "{a}");
    assert!(close(&a["difference"]["est"], -1.0 / 3.0), "{a}");
    assert_eq!(a["difference"]["ci95"].as_array().map(Vec::len), Some(2), "{a}");
    assert_eq!((a["anchors"].as_u64(), a["depth"].as_u64()), (Some(3), Some(2)), "{a}");
    assert!(q.value.get("kl").is_none(), "a drafter figure is an acceptance, not a KL");
    assert_eq!(q.order, None, "acceptance does not order rows against KL");
    assert!(q.method.contains("--role drafter"), "{}", q.method);
    let table = json!({"method": "test", "rows": [{"name": "draft", "mean_bits_quantized": 4.0,
        "quality": {"value": q.value, "label": q.label, "method": q.method}}], "recommendation": {}});
    let md = plan_table::markdown(&table);
    assert!(md.contains("drafter accepts 1.33 tokens per round, source 1.67; difference -0.33 (95% CI -2.00 to 1.00)"), "{md}");
    assert!(!md.contains("KL null"), "{md}");
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_drafter_eval_without_its_difference_is_refused_by_name() {
    let p = write_tmp("drafter-bare", r#"{"role": "drafter", "anchors": 3, "depth": 2}"#);
    let e = plan_table::load_quality(&p).unwrap_err();
    assert!(e.contains("needs `difference.est`"), "{e}");
    std::fs::remove_file(&p).ok();
}

#[test]
fn a_target_eval_keeps_its_measured_kl_as_its_order() {
    let p = write_tmp(
        "target",
        r#"{"role": "target", "method": "m", "pooled": {"kl_mean": 0.0123, "top1_agreement": 0.97},
            "per_kind": {"code": {"floor_multiple": {"est": 1.5}}}}"#,
    );
    let q = plan_table::load_quality(&p).expect("a target eval loads");
    assert_eq!((q.label.as_str(), q.order), ("measured", Some(0.0123)));
    assert_eq!(q.value["kl"], json!(0.0123));
    std::fs::remove_file(&p).ok();
}

#[test]
fn an_unknown_quality_role_and_an_unlabelled_import_are_refused_by_name() {
    let p = write_tmp("mystery", r#"{"role": "mystery", "method": "x"}"#);
    let e = plan_table::load_quality(&p).unwrap_err();
    assert!(e.contains("unknown quality role") && e.contains("mystery"), "{e}");
    std::fs::remove_file(&p).ok();
    let p = write_tmp("unlabelled", r#"{"kl": 0.02, "top1": 0.9, "method": "imported"}"#);
    let e = plan_table::load_quality(&p).unwrap_err();
    assert!(e.contains("needs a `label`"), "{e}");
    std::fs::remove_file(&p).ok();
    let p = write_tmp("labelled", r#"{"kl": 0.02, "top1": 0.9, "label": "imported", "method": "a published table"}"#);
    let q = plan_table::load_quality(&p).expect("a labelled import loads");
    assert_eq!((q.label.as_str(), q.order), ("imported", Some(0.02)));
    std::fs::remove_file(&p).ok();
}
