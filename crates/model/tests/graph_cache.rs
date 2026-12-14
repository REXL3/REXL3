//! The shared bounded graph cache (`gb_model::graph_cache::GraphLru`) through its public API: the least-recently-used policy,
//! the counters, and the lifetime rule that a victim's stream is drained before the victim is destroyed. The values stand in
//! for CUDA graphs. A probe logs its own destruction, so the order of drain and drop can be read back. CPU only.

use gb_model::graph_cache::{GraphLru, LruCounters};
use std::cell::RefCell;
use std::rc::Rc;

type Log = Rc<RefCell<Vec<String>>>;

/// A stand-in for a captured graph. Dropping it records the drop.
struct Probe {
    id: u32,
    log: Log,
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.log.borrow_mut().push(format!("drop {}", self.id));
    }
}

fn probe(id: u32, log: &Log) -> Probe {
    Probe { id, log: Rc::clone(log) }
}

#[test]
fn a_full_cache_drains_before_the_least_recently_used_graph_is_dropped() {
    let log: Log = Rc::default();
    let mut lru = GraphLru::new(2);
    lru.insert(1u32, probe(1, &log));
    lru.insert(2u32, probe(2, &log));
    assert!(lru.get(&1).is_some(), "a hit refreshes graph 1, leaving graph 2 the least recently used");
    let dropped = lru
        .make_room(|| -> Result<(), String> {
            log.borrow_mut().push("drain".to_string());
            Ok(())
        })
        .unwrap();
    assert_eq!(dropped, 1);
    assert_eq!(*log.borrow(), ["drain", "drop 2"]);
    assert!(lru.contains(&1) && !lru.contains(&2));
}

#[test]
fn a_failed_drain_drops_nothing_and_returns_its_error() {
    let log: Log = Rc::default();
    let mut lru = GraphLru::new(1);
    lru.insert(7u32, probe(7, &log));
    let err = lru.make_room(|| Err::<(), _>("the stream did not drain")).unwrap_err();
    assert_eq!(err, "the stream did not drain");
    assert!(log.borrow().is_empty(), "no graph was destroyed");
    assert!(lru.contains(&7));
    assert_eq!(lru.counters().evictions, 0);
}

#[test]
fn the_counters_record_each_lookup_capture_and_eviction() {
    let log: Log = Rc::default();
    let mut lru = GraphLru::new(2);
    assert!(lru.get(&1u32).is_none()); // a miss: the first sighting of shape 1
    lru.insert(1, probe(1, &log)); // a capture
    assert!(lru.get(&1).is_some()); // a hit: a replay
    lru.insert(2, probe(2, &log)); // a capture
    lru.make_room(|| Ok::<(), ()>(())).unwrap(); // full: shape 1 is the least recently used, so it is the victim
    lru.insert(3, probe(3, &log)); // a capture
    assert_eq!(lru.counters(), LruCounters { hits: 1, misses: 1, captures: 3, evictions: 1 });
    assert_eq!(*log.borrow(), ["drop 1"]);
}

#[test]
fn the_cap_holds_over_a_long_stream_of_shapes() {
    let log: Log = Rc::default();
    let mut lru = GraphLru::new(3);
    for shape in 0..200u32 {
        lru.make_room(|| Ok::<(), ()>(())).unwrap();
        lru.insert(shape, probe(shape, &log));
        assert!(lru.len() <= lru.capacity());
    }
    assert_eq!(lru.keys_by_age(), vec![197, 198, 199]);
    assert_eq!(lru.counters().evictions, 197);
    assert_eq!(log.borrow().len(), 197, "every eviction dropped exactly one graph");
}
