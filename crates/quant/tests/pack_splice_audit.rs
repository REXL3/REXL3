use gb_quant::pack::{write_safetensors, Part as WritePart};
use gb_quant::splice::{audit_packs, audit_unindexed, copy_pack_selective, read_parts, splice_in_place, splice_pack, Copied};
use serde_json::json;
use std::collections::BTreeSet;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

#[test]
fn splice_hardlink_selective_and_audit_integration() {
    let tmp = std::env::temp_dir().join(format!("rexl3_quant_splice_it_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let base = tmp.join("base");
    let out = tmp.join("out");
    let part_file = tmp.join("L0.safetensors");
    std::fs::create_dir_all(&base).unwrap();

    let s1 = base.join("model-00001-of-00002.safetensors");
    let s2 = base.join("model-00002-of-00002.safetensors");
    write_safetensors(
        &s1,
        &[
            WritePart::f16("layers.0.o_proj.suh".into(), vec![4], &[1, 2, 3, 4]),
            WritePart::f16("layers.0.o_proj.svh".into(), vec![4], &[5, 6, 7, 8]),
            WritePart::i16("layers.0.o_proj.trellis".into(), vec![4], &[10, 20, 30, 40]),
        ],
        None,
    )
    .unwrap();
    write_safetensors(&s2, &[WritePart::f32("lm_head.weight".into(), vec![2, 2], &[1.0, 2.0, 3.0, 4.0])], None).unwrap();
    std::fs::write(
        base.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "weight_map": {
                "layers.0.o_proj.suh": "model-00001-of-00002.safetensors",
                "layers.0.o_proj.svh": "model-00001-of-00002.safetensors",
                "layers.0.o_proj.trellis": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors",
            }
        }))
        .unwrap(),
    )
    .unwrap();

    write_safetensors(
        &part_file,
        &[
            WritePart::f16("layers.0.o_proj.suh".into(), vec![4], &[9, 9, 9, 9]),
            WritePart::f16("layers.0.o_proj.svh".into(), vec![4], &[8, 8, 8, 8]),
            WritePart::i16("layers.0.o_proj.trellis".into(), vec![4], &[42, 43, 44, 45]),
        ],
        None,
    )
    .unwrap();

    let parts = read_parts(&part_file).unwrap();
    assert_eq!(parts.len(), 3);
    let mut touched = BTreeSet::new();
    touched.insert("model-00001-of-00002.safetensors".to_string());
    copy_pack_selective(&base, &out, Some(&touched)).unwrap();
    assert_eq!(
        std::fs::metadata(&s2).unwrap().ino(),
        std::fs::metadata(out.join("model-00002-of-00002.safetensors")).unwrap().ino()
    );
    assert_ne!(
        std::fs::metadata(&s1).unwrap().ino(),
        std::fs::metadata(out.join("model-00001-of-00002.safetensors")).unwrap().ino()
    );

    let written = splice_in_place(&out, &parts).unwrap();
    assert_eq!(written.len(), 3);
    let (changed, same) = audit_packs(&base, &out).unwrap();
    assert_eq!(same, 1);
    assert_eq!(changed, vec!["layers.0.o_proj.suh", "layers.0.o_proj.svh", "layers.0.o_proj.trellis"]);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// A one-shard pack with the group `a` and a `rexl3-pack.json`, in a fresh folder.
fn small_pack(tag: &str) -> (PathBuf, PathBuf) {
    let tmp = std::env::temp_dir().join(format!("rexl3_quant_splice_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let base = tmp.join("base");
    std::fs::create_dir_all(&base).unwrap();
    group(&base.join("model.safetensors"), 1, 4);
    let report = json!({"name": "toy", "shards": [{"file": "model.safetensors", "bytes": 1, "sha256": "sha256:old"}]});
    std::fs::write(base.join("rexl3-pack.json"), report.to_string()).unwrap();
    (tmp, base)
}

fn group(path: &Path, v: u16, len: usize) {
    let suh = WritePart::f16("a.suh".into(), vec![len], &vec![v; len]);
    let svh = WritePart::f16("a.svh".into(), vec![len], &vec![v; len]);
    let trellis = WritePart::i16("a.trellis".into(), vec![len], &vec![v as _; len]);
    write_safetensors(path, &[suh, svh, trellis], None).unwrap();
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    v.sort();
    v
}

#[test]
fn an_existing_output_is_refused_and_nothing_is_removed() {
    let (tmp, base) = small_pack("exists");
    group(&tmp.join("p.safetensors"), 2, 4);
    let parts = read_parts(&tmp.join("p.safetensors")).unwrap();
    let before = std::fs::read(base.join("model.safetensors")).unwrap();
    assert!(splice_pack(&base, &base, &parts, true).unwrap_err().contains("exists"));
    assert_eq!(std::fs::read(base.join("model.safetensors")).unwrap(), before);
    let out = tmp.join("out");
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("notes.txt"), "mine").unwrap();
    assert!(splice_pack(&base, &out, &parts, false).unwrap_err().contains("exists"));
    assert_eq!(names(&out), ["notes.txt"]);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn parts_that_do_not_fit_are_refused_before_anything_is_written() {
    let (tmp, base) = small_pack("refuse");
    let (good, wide, half, none) = (tmp.join("p.st"), tmp.join("wide.st"), tmp.join("half.st"), tmp.join("none.st"));
    group(&good, 2, 4);
    group(&wide, 2, 8);
    write_safetensors(&half, &[WritePart::i16("a.trellis".into(), vec![4], &[2; 4])], None).unwrap();
    write_safetensors(&none, &[WritePart::f32("a.weight".into(), vec![1], &[1.0])], None).unwrap();
    let before = names(&tmp);
    let out = tmp.join("out");
    let try_with = |parts: &[_]| splice_pack(&base, &out, parts, false).unwrap_err();
    assert!(try_with(&read_parts(&wide).unwrap()).contains("pack holds"));
    assert!(try_with(&read_parts(&half).unwrap()).contains("replaced whole"));
    let twice = [read_parts(&good).unwrap(), read_parts(&good).unwrap()].concat();
    assert!(try_with(&twice).contains("given twice"));
    assert!(read_parts(&none).unwrap_err().contains("no EXL3 parts"));
    assert_eq!(names(&tmp), before, "no output and no partial folder is left");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn a_splice_updates_the_recorded_shard_checksum_and_leaves_the_base_alone() {
    use sha2::{Digest, Sha256};
    let (tmp, base) = small_pack("report");
    group(&tmp.join("p.safetensors"), 2, 4);
    let before = std::fs::read(base.join("model.safetensors")).unwrap();
    let out = tmp.join("new/out");
    let (copied, written) = splice_pack(&base, &out, &read_parts(&tmp.join("p.safetensors")).unwrap(), true).unwrap();
    assert_eq!((copied, written.len()), (Copied { copied: 2, linked: 0 }, 3));
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("rexl3-pack.json")).unwrap()).unwrap();
    let sum = Sha256::digest(std::fs::read(out.join("model.safetensors")).unwrap());
    assert_eq!(report["shards"][0]["sha256"], format!("sha256:{sum:x}"));
    assert_eq!(std::fs::read(base.join("model.safetensors")).unwrap(), before);
    assert_eq!(audit_packs(&base, &out).unwrap().0.len(), 3);
    assert_eq!(names(&tmp.join("new")), ["out"]);
    let _ = std::fs::remove_dir_all(&tmp);
}

/// The group `a` of [`group`] with the marker of the codebook it was encoded with.
fn marked(path: &Path, v: u16, marker: &str) {
    let suh = WritePart::f16("a.suh".into(), vec![4], &[v; 4]);
    let svh = WritePart::f16("a.svh".into(), vec![4], &[v; 4]);
    let trellis = WritePart::i16("a.trellis".into(), vec![4], &[v as _; 4]);
    let mark = WritePart::f32(format!("a.{marker}"), vec![1], &[1.0]);
    write_safetensors(path, &[suh, svh, trellis, mark], None).unwrap();
}

#[test]
fn a_group_keeps_the_codebook_the_pack_marks() {
    let (tmp, base) = small_pack("marker");
    let (mcg, mul1, bare) = (tmp.join("mcg.st"), tmp.join("mul1.st"), tmp.join("bare.st"));
    marked(&base.join("model.safetensors"), 1, "mcg");
    marked(&mcg, 2, "mcg");
    marked(&mul1, 2, "mul1");
    group(&bare, 2, 4);
    let try_with = |p: &Path| splice_pack(&base, &tmp.join("out"), &read_parts(p).unwrap(), false);
    assert!(try_with(&mul1).unwrap_err().contains("no tensor a.mul1"));
    assert!(try_with(&bare).unwrap_err().contains("no .mcg"));
    assert_eq!(try_with(&mcg).unwrap().1.len(), 4);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn subfolders_and_files_outside_the_index_are_carried_and_audited() {
    let (tmp, base) = small_pack("sidecar");
    std::fs::create_dir_all(base.join("draft/deep")).unwrap();
    std::fs::write(base.join("draft/deep/config.json"), "{}").unwrap();
    // a shard that is a relative link, as in a download cache
    std::fs::write(tmp.join("blob"), std::fs::read(base.join("model.safetensors")).unwrap()).unwrap();
    std::os::unix::fs::symlink("../blob", base.join("extra.safetensors")).unwrap();
    group(&tmp.join("p.st"), 2, 4);
    let out = tmp.join("deeper/out");
    let (copied, _) = splice_pack(&base, &out, &read_parts(&tmp.join("p.st")).unwrap(), true).unwrap();
    assert_eq!(copied, Copied { copied: 3, linked: 1 });
    assert_eq!(std::fs::read(out.join("draft/deep/config.json")).unwrap(), b"{}");
    let ino = |p: &Path| std::fs::metadata(p).unwrap().ino();
    assert_eq!(ino(&out.join("extra.safetensors")), ino(&tmp.join("blob")));
    assert_eq!(audit_unindexed(&base, &out).unwrap(), (vec![], 1));
    std::fs::remove_file(out.join("extra.safetensors")).unwrap();
    assert!(audit_unindexed(&base, &out).unwrap_err().contains("in one pack only"));
    std::fs::write(out.join("extra.safetensors"), "other").unwrap();
    assert_eq!(audit_unindexed(&base, &out).unwrap(), (vec!["extra.safetensors".to_string()], 0));
    let _ = std::fs::remove_dir_all(&tmp);
}
