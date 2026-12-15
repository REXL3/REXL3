//! The cases of tests/ple.rs on the 128-element build of the n-gram row decode (Qwen4-35B-A3B: a 2,048-wide n-gram embedding in 16
//! heads of 128; Flash-Next's is 2,560 in 16 heads of 160): the row decode bit for bit against the CPU decoder, the stage against the
//! CPU reference, row invariance, and the golden hashes `scripts/gpu_gate.sh` compares:
//!
//!     REXL3_GOLDEN_OUT=golden_ple_row128.txt cargo test --release -p gb-cuda --test ple_row128 golden_ple_hashes -- --ignored
/// Elements of one n-gram table row: Qwen4-35B-A3B's 128.
const ROW: usize = 128;
include!("ple/cases.rs");

/// A width the decode is not built for is refused before anything is launched.
#[test]
fn a_row_width_with_no_build_is_refused() {
    assert_eq!(gb_cuda::ple::ROWS_BUILT, [160, 128]);
    assert_eq!((ple::words_per_row_of(128, 4), ple::words_per_row_of(128, 5), ple::words_per_row_of(160, 5)), (33, 41, 51));
    let Some(st) = gpu() else { return };
    let (pk, bias, mut emb) =
        (DevBuf::zeroed(1 << 16).unwrap(), DevBuf::zeroed(1 << 16).unwrap(), DevBuf::zeroed(1 << 16).unwrap());
    assert!(ple::rows_of(&pk, &bias, &mut emb, 1, HEADS, 144, K, &st).is_err());
    assert!(ple::rows_of(&pk, &bias, &mut emb, 1, HEADS, 128, K, &st).is_ok());
}
