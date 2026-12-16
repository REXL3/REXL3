//! Opt-in backfill past a blocked queue head, bounded in time and protected by a capacity reservation.
//!
//! The default, [`Backfill::default`] with `max_wait_rounds == 0`, is strict FIFO: a request that does not fit holds the line,
//! and nothing behind it is admitted. With `max_wait_rounds = n`, a later request that fits may be admitted past a blocked head
//! for as long as the head has waited fewer than `n` rounds. A round is one admission round of the caller, a logical clock, so
//! the choice is the same on every run and on every rank (wall time would not be).
//!
//! Two protections keep the head's wait bounded:
//!
//! * The time bound stops overtaking once the head has waited `n` rounds, so a stream of overtakers cannot hold the head
//!   back for longer than that.
//! * The reservation ([`may_overtake`]) keeps the capacity the head needs out of the overtakers' reach. An overtaker is
//!   admitted only if, with every overtaker still running, the head would still fit once the other running work has
//!   released. However many overtakers run, they never take the room the head will need.
//!
//! A count of overtakes was the wrong bound. After `k` overtakes the head held the line, and every short behind it waited
//! out the whole blocked stretch (X218: a 200K prefill blocked a 75K head for about 200 s, and the shorts behind it waited
//! with it). Time and the reservation let the shorts pass while the head waits for memory it can have, and stop them once it
//! has waited long enough.
//!
//! The choice is a pure function of the queue, the round and the aging state, so both the default and the opt-in are
//! deterministic and testable.

/// How long a blocked queue head may be overtaken, in rounds. `max_wait_rounds == 0` (the default) is strict FIFO.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backfill {
    pub max_wait_rounds: u64,
}

/// The queue head being tracked and the round it was first seen at the front. Keep one per queue and pass it to every [`pick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeadAging {
    head: Option<u64>,
    blocked_since: u64,
}

impl HeadAging {
    /// The round the tracked head was first seen at the front, or `None` when no head is tracked.
    pub fn blocked_since(&self) -> Option<u64> {
        self.head.map(|_| self.blocked_since)
    }
}

/// Which queued request to admit next, if any.
///
/// `head` is a stable id for the front request, such as its ticket, and `round` is the caller's clock. `queued` is the queue
/// length, and `head_fits` says whether the front fits now. `fits(i)` says whether the request at position `i >= 1` may be
/// admitted now: it must fit, and for backfill it must also pass the reservation ([`may_overtake`]). It is asked only when the
/// head does not fit and the head is still inside its time bound. Returns `Some(0)` for the front, `Some(i)` for an overtaker,
/// and `None` when nothing may be admitted now.
pub fn pick(
    policy: Backfill,
    aging: &mut HeadAging,
    head: u64,
    round: u64,
    queued: usize,
    head_fits: bool,
    mut fits: impl FnMut(usize) -> bool,
) -> Option<usize> {
    if queued == 0 {
        return None;
    }
    if aging.head != Some(head) {
        *aging = HeadAging { head: Some(head), blocked_since: round };
    }
    if head_fits {
        return Some(0);
    }
    // The head may be overtaken while it has waited fewer than `max_wait_rounds` rounds; at 0 it never may be.
    if round.saturating_sub(aging.blocked_since) >= policy.max_wait_rounds {
        return None;
    }
    (1..queued).find(|&i| fits(i))
}

/// The capacity reservation for backfill, in the units the head is admitted in (tokens). An overtaker of `candidate` tokens may be
/// admitted past a head that needs `head` only if `overtaken` (the tokens of the overtakers already running) plus `candidate` plus
/// `head` fit in `capacity`. Then the head fits once the other running work has released, so no overtaker takes capacity the head
/// needs. Pure, and it cannot overflow.
pub fn may_overtake(capacity: u64, head: u64, overtaken: u64, candidate: u64) -> bool {
    overtaken.checked_add(candidate).and_then(|t| t.checked_add(head)).is_some_and(|t| t <= capacity)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn default_is_strict_fifo_and_never_overtakes() {
        let mut aging = HeadAging::default();
        let p = Backfill::default();
        assert_eq!(pick(p, &mut aging, 1, 0, 3, false, |_| true), None, "a blocked head holds the line");
        assert_eq!(pick(p, &mut aging, 1, 1_000, 3, false, |_| true), None, "and it keeps holding it");
        assert_eq!(pick(p, &mut aging, 1, 1_000, 3, true, |_| true), Some(0), "a head that fits is taken");
    }

    #[test]
    fn overtakes_are_bounded_by_time_not_by_count() {
        // one head blocked for a long stretch, and shorts that all fit: no count stops them
        let p = Backfill { max_wait_rounds: 100 };
        let mut aging = HeadAging::default();
        let mut queue: VecDeque<u64> = VecDeque::from([10, 11, 12, 13, 14, 15]);
        let mut admitted = Vec::new();
        while let Some(i) = pick(p, &mut aging, 10, 0, queue.len(), false, |i| i >= 1) {
            admitted.push(queue.remove(i).unwrap());
        }
        assert_eq!(admitted, vec![11, 12, 13, 14, 15], "every short passes the blocked head");
        assert_eq!(queue.into_iter().collect::<Vec<_>>(), vec![10], "the head stays first");
    }

    #[test]
    fn the_head_is_overtaken_only_within_max_wait_rounds_of_its_first_block() {
        let p = Backfill { max_wait_rounds: 3 };
        let mut aging = HeadAging::default();
        // the head is first seen blocked at round 5: overtakes are allowed in rounds 5, 6 and 7, and not from round 8
        assert_eq!(pick(p, &mut aging, 1, 5, 2, false, |_| true), Some(1));
        assert_eq!(pick(p, &mut aging, 1, 7, 2, false, |_| true), Some(1), "round 7 is inside the window");
        assert_eq!(pick(p, &mut aging, 1, 8, 2, false, |_| true), None, "the head has waited 3 rounds: the line is held");
        assert_eq!(aging.blocked_since(), Some(5));
    }

    #[test]
    fn a_new_head_starts_its_own_clock() {
        let p = Backfill { max_wait_rounds: 2 };
        let mut aging = HeadAging::default();
        assert_eq!(pick(p, &mut aging, 5, 0, 2, false, |_| true), Some(1));
        assert_eq!(pick(p, &mut aging, 5, 2, 2, false, |_| true), None, "head 5 has waited its 2 rounds");
        assert_eq!(pick(p, &mut aging, 6, 2, 2, false, |_| true), Some(1), "head 6 is first seen now");
        assert_eq!(aging.blocked_since(), Some(2));
    }

    #[test]
    fn a_head_that_fits_is_taken_whatever_the_clock() {
        let p = Backfill { max_wait_rounds: 1 };
        let mut aging = HeadAging::default();
        assert_eq!(pick(p, &mut aging, 7, 50, 3, true, |_| true), Some(0));
    }

    #[test]
    fn an_empty_queue_admits_nothing() {
        let mut aging = HeadAging::default();
        assert_eq!(pick(Backfill { max_wait_rounds: 9 }, &mut aging, 1, 0, 0, true, |_| true), None);
    }

    #[test]
    fn the_reservation_keeps_the_heads_capacity_out_of_the_overtakers_reach() {
        // capacity 10, head needs 8: the overtakers may hold 2 tokens between them, however many are running
        assert!(may_overtake(10, 8, 0, 2));
        assert!(!may_overtake(10, 8, 0, 3), "a 3-token overtaker would leave the head 7 of its 8");
        assert!(may_overtake(10, 8, 1, 1), "one running plus one more is exactly the room");
        assert!(!may_overtake(10, 8, 2, 1), "with 2 running there is no room left");
        assert!(!may_overtake(7, 8, 0, 0), "a head larger than the capacity never fits");
        assert!(!may_overtake(u64::MAX, u64::MAX, 1, 0), "the sum does not overflow; it does not fit");
    }
}
