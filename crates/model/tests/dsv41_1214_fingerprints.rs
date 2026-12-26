use gb_model::fingerprint::{
    pinned_shard_sets, pinned_shards, validated_pack, validated_text, validation_line, DSV41_1214_SAGE_155,
    DSV41_1214_SAGE_155_FP, DSV41_1214_SAGE_284, DSV41_1214_SAGE_284_FP,
};

fn is_fp(s: &str) -> bool {
    s.strip_prefix("sha256:").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[test]
fn dsv41_1214_155_and_defused_are_validated_with_both_shard_tables_pinned() {
    assert!(is_fp(DSV41_1214_SAGE_155_FP));
    assert_eq!(validated_text(DSV41_1214_SAGE_155_FP), Some(DSV41_1214_SAGE_155));
    assert_eq!(validated_pack(DSV41_1214_SAGE_155_FP, None), Some(DSV41_1214_SAGE_155));
    assert_eq!(validation_line(DSV41_1214_SAGE_155_FP, None), format!("validated {DSV41_1214_SAGE_155}"));
    assert_eq!(pinned_shards(DSV41_1214_SAGE_155_FP).len(), 17);
    let sets = pinned_shard_sets(DSV41_1214_SAGE_155_FP);
    assert_eq!(sets.len(), 2, "both standard and DEFUSED 1.55bpw shard tables must be pinned");
    assert_eq!(sets[0].len(), 17);
    assert_eq!(sets[1].len(), 17);
    // the DEFUSED pack changes shards 5 to 15 only; the other six files are the standard pack's own
    for (i, (standard, defused)) in sets[0].iter().zip(sets[1]).enumerate() {
        assert_eq!(standard.0, defused.0);
        if (4..15).contains(&i) {
            assert_ne!(standard.1, defused.1, "{}", standard.0);
            assert_ne!(standard.2, defused.2, "{}", standard.0);
        } else {
            assert_eq!(standard, defused);
        }
    }
}

#[test]
fn dsv41_1214_284_is_validated_with_27_pinned_shards() {
    assert!(is_fp(DSV41_1214_SAGE_284_FP));
    assert_eq!(validated_text(DSV41_1214_SAGE_284_FP), Some(DSV41_1214_SAGE_284));
    assert_eq!(validated_pack(DSV41_1214_SAGE_284_FP, None), Some(DSV41_1214_SAGE_284));
    let pins = pinned_shards(DSV41_1214_SAGE_284_FP);
    assert_eq!(pins.len(), 27);
    assert_eq!(pins[0].0, "model-00001-of-00027.safetensors");
    assert_eq!(pins[26].0, "model-00027-of-00027.safetensors");
    assert_eq!(pins[26].1, pinned_shards(DSV41_1214_SAGE_155_FP)[16].1);
    assert_eq!(pins[26].2, pinned_shards(DSV41_1214_SAGE_155_FP)[16].2);
}
