//! A Nemotron `model.safetensors.index.json` may name only shard files of the model folder itself. CPU only, no pack: the index
//! is refused by name before any file it names is opened.

use gb_model::families::nemotron_h_omni::inventory::{shard_name_ok, Index, Inventory, INDEX_FILE};

fn index(shard: &str) -> String {
    format!(r#"{{"weight_map": {{"backbone.embeddings.weight": "{shard}"}}}}"#)
}

#[test]
fn plain_safetensors_file_names_are_accepted() {
    for ok in ["model-00001-of-00012.safetensors", "model.safetensors"] {
        assert!(shard_name_ok(ok), "{ok}");
        Index::from_json(&index(ok)).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
}

#[test]
fn a_shard_name_that_is_not_a_file_of_the_folder_is_refused_with_the_tensor_named() {
    for bad in
        ["../model.safetensors", "sub/model.safetensors", "./model.safetensors", "/abs/model.safetensors", "model.bin", ".."]
    {
        assert!(!shard_name_ok(bad), "{bad}");
        let e = Index::from_json(&index(bad)).unwrap_err();
        assert!(e.contains("backbone.embeddings.weight") && e.contains("model folder"), "{bad}: {e}");
    }
}

#[test]
fn reading_a_folder_whose_index_names_a_file_beside_it_stops_at_the_index() {
    let dir = std::env::temp_dir().join(format!("rexl3-nemo-index-it-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("pack")).unwrap();
    std::fs::write(dir.join("outside.safetensors"), b"not a shard").unwrap();
    std::fs::write(dir.join("pack").join(INDEX_FILE), index("../outside.safetensors")).unwrap();
    let e = Inventory::read(&dir.join("pack")).unwrap_err();
    assert!(e.contains("model folder") && !e.contains("header"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
