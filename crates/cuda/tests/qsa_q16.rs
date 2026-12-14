//! The cases of tests/qsa.rs on the 16-query-head build of the sparse attention (`gb_qsa_attend_q16`, `gb_qsa_merge_q16`: 16 query
//! heads in groups of 8 over 2 KV heads of 256, the full-attention layers of Qwen4-35B-A3B; the indexer stage, pooling, scores and
//! selection are the one build both shapes share): the CPU reference, row invariance, one part == window parts, the golden hashes
//!
//!     REXL3_GOLDEN_OUT=golden_qsa_q16.txt cargo test --release -p gb-cuda --test qsa_q16 golden_qsa_hashes -- --ignored
//!
//! and one case of its own: every head of the 16-head build is, bit for bit, the same head run by the 24-head build.
/// Qwen4-35B-A3B's full-attention shape: 16 query heads over 2 KV heads.
const SHAPE: gb_cuda::attention::AttnShape = gb_cuda::attention::AttnShape::Q16Kv2;
include!("qsa/cases.rs");

/// A head's attention is its own warp's work, so the build only says how many heads share a KV head: head `j` of the 16-head build
/// (KV head `j / 8`) must be the bits of head `(j / 8) * 12 + j % 8` of the 24-head build given the same query, cache and selection, in
/// one part (prefill) and in window parts (decode). The other four heads of each 24-head group carry unrelated queries.
#[test]
#[ignore]
fn every_head_of_the_16_head_build_is_the_24_head_builds_bits() {
    use gb_cuda::attention::AttnShape;
    let Some(st) = gpu() else { return };
    let rig = Rig::new(&LENS, 7, 97, &st);
    let mut kv24 = PagedKv::with_shape(rig.pages, AttnShape::Q24Kv2).unwrap();
    kv24.k.upload(&rig.k_host).unwrap();
    kv24.v.upload(&rig.v_host).unwrap();
    let row = HEAD_DIM;
    let mut compared = 0;
    for (name, rows) in row_sets() {
        let n = rows.len();
        let q = rig.queries(&rows, &st);
        let (_, sel, sel_n, _) = rig.select(&rows, &q, &st);
        let qm16 = main_queries(n, 99);
        let mut rng = Rng(4242);
        let mut qm24: Vec<u16> = (0..n * 24 * row).map(|_| bf16(rng.uniform(-3.0, 3.0))).collect();
        let at24 = |r: usize, j: usize| (r * 24 + (j / 8) * 12 + j % 8) * row;
        for r in 0..n {
            for j in 0..16 {
                qm24[at24(r, j)..at24(r, j) + row].copy_from_slice(&qm16[(r * 16 + j) * row..(r * 16 + j + 1) * row]);
            }
        }
        let slot: Vec<i32> = rows.iter().map(|&(s, _)| s as i32).collect();
        let pos: Vec<i32> = rows.iter().map(|&(_, p)| p as i32).collect();
        let (slot, pos) = (DevBuf::from_slice(&slot).unwrap(), DevBuf::from_slice(&pos).unwrap());
        let rr = qsa::Rows { slot: &slot, pos: &pos, rows: n };
        let (qd, sd, nd) =
            (DevBuf::from_slice(&qm24).unwrap(), DevBuf::from_slice(&sel).unwrap(), DevBuf::from_slice(&sel_n).unwrap());
        for parts in [1, qsa::WINDOW_PARTS] {
            let o16 = rig.attend(&rows, &qm16, &sel, &sel_n, parts, &st);
            let mut ws = DevBuf::zeroed(qsa::attend_workspace_bytes_of(24, n, parts)).unwrap();
            let mut out = DevBuf::zeroed(n * 24 * row * 2).unwrap();
            qsa::attend(&qd, &kv24, &rig.table, &rr, &sd, &nd, parts, &mut ws, &mut out, &st).unwrap();
            st.sync().unwrap();
            let o24: Vec<u16> = out.to_vec().unwrap();
            for r in 0..n {
                for j in 0..16 {
                    assert_eq!(
                        o16[(r * 16 + j) * row..(r * 16 + j + 1) * row],
                        o24[at24(r, j)..at24(r, j) + row],
                        "{name}: row {r} head {j}, {parts} part(s)"
                    );
                    compared += 1;
                }
            }
        }
    }
    eprintln!("ran: {compared} heads of the 16-head build equal the 24-head build bit for bit");
    assert!(compared > 0);
    // a cache of another shape has no sparse-attention build
    let kv4 = PagedKv::with_shape(rig.pages, AttnShape::Q16Kv4).unwrap();
    let (z, mut ws, mut out) =
        (DevBuf::zeroed(1 << 20).unwrap(), DevBuf::zeroed(1 << 20).unwrap(), DevBuf::zeroed(1 << 20).unwrap());
    let one = DevBuf::from_slice(&[0i32]).unwrap();
    let rr = qsa::Rows { slot: &one, pos: &one, rows: 1 };
    assert!(qsa::attend(&z, &kv4, &rig.table, &rr, &z, &one, 1, &mut ws, &mut out, &st).is_err());
    assert_eq!((qsa::attend_q_heads(AttnShape::Q16Kv2), qsa::attend_q_heads(AttnShape::Q24Kv4)), (Some(16), None));
}
