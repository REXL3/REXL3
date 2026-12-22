//! The NemoChonk loader's public surface, from outside the crate: the truncation marker, the layout it gives, and the
//! closed-world check of a pack directory (headers only). The device load is `families::nemochonk::weights`'s own test.

use gb_model::families::nemochonk::config::{NemoChonkConfig, Truncation};
use gb_model::families::nemochonk::inventory;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const PARAMS: &str = include_str!("../../../testdata/nemochonk/params.json");

fn whole() -> NemoChonkConfig {
    NemoChonkConfig::from_json(&serde_json::from_str::<Value>(PARAMS).unwrap()).unwrap()
}

fn bring_up() -> NemoChonkConfig {
    let t = Truncation::from_json(&json!({"sublayers": 7, "mtp": false, "vision": false, "note": "bring-up"})).unwrap();
    whole().cut(&t).unwrap()
}

#[test]
fn the_bring_up_layout_is_the_pack_writers() {
    // the pack writer's layout document of the seven-sublayer pack: 1,120 tensors; its list sorted by name hashes to this
    let doc = inventory::layout(&bring_up()).to_json();
    let mut t = doc["tensors"].as_array().unwrap().clone();
    t.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let sha = format!("{:x}", Sha256::digest(serde_json::to_string(&t).unwrap().as_bytes()));
    assert_eq!((t.len(), sha.as_str()), (1120, "1bd7ccc9f1aa789a70eedb46cff38148565fccafeefbe8b91480e7486732aa22"));
}

#[test]
fn the_marker_cuts_the_plan_and_refuses_what_it_cannot_be() {
    let c = bring_up();
    assert_eq!((c.sublayers(), c.truncated_from, c.mtp, c.vision), (7, Some(72), None, None));
    let e = whole().cut(&Truncation { sublayers: 7, mtp: true, vision: false }).unwrap_err();
    assert!(e.contains("keeps the MTP block"), "{e}");
    assert!(Truncation::from_json(&json!({"sublayers": 7, "mtp": false})).unwrap_err().contains("no `vision`"));
}

#[test]
fn a_directory_without_shards_is_refused_by_name() {
    let dir = std::env::temp_dir().join(format!("rexl3-nemochonk-loader-it-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let e = inventory::check_dir(&dir, &bring_up()).unwrap_err();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(e.contains("no *.safetensors"), "{e}");
}
