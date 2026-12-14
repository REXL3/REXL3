//! A window step grows each slot's KV to the highest position of its own rows, not to the batch maximum (Ling multi-slot pool:
//! a short sequence beside a long one must not be handed the long one's pages).
use gb_engine::RowRequest;
use gb_model::rows::RowBatch;

#[test]
fn a_short_slot_beside_a_long_one_keeps_its_own_position() {
    let b = RowBatch::from_requests(&[
        RowRequest { slot: 0, tokens: vec![1], first_position: 12_000 },
        RowRequest { slot: 3, tokens: vec![2, 3], first_position: 30 },
    ]);
    assert_eq!(b.slot_max_positions(), vec![(0, 12_000), (3, 31)]);
}

#[test]
fn one_slot_gives_the_batch_maximum() {
    let b = RowBatch::from_requests(&[RowRequest { slot: 1, tokens: vec![4, 5, 6], first_position: 500 }]);
    let max = *b.positions.iter().max().unwrap() as usize;
    assert_eq!(b.slot_max_positions(), vec![(1, max)]);
    assert_eq!(max, 502);
}
