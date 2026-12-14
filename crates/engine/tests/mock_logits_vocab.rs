//! The mock's copy behaviour never picks a token outside its vocabulary: a context can carry ids the mock does not
//! know (an image placeholder's content hash), and copying one would index past the logits.
use gb_engine::mock::mock_logits;

#[test]
fn a_repeated_bigram_followed_by_an_out_of_vocabulary_id_is_not_copied() {
    let ctx = [5u32, 6, 1_847_659_161, 9, 5, 6];
    let out = mock_logits(&ctx, 512);
    assert_eq!(out.len(), 512);
    assert!(out.iter().any(|&x| x == 6.0), "the hashed peak is still placed");
}

#[test]
fn an_in_vocabulary_continuation_is_still_copied() {
    let ctx = [5u32, 6, 42, 9, 5, 6];
    let out = mock_logits(&ctx, 512);
    assert_eq!(out[42], 6.0);
}
