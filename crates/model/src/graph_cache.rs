//! A bounded least-recently-used cache of CUDA graphs, shared by the families whose graph caches were unbounded.
//!
//! A captured graph is a recording of launches: replaying it, or capturing it again and running the same launches eagerly,
//! issues the same kernels with the same arguments in the same order. So which shapes are resident never reaches an output
//! bit, and eviction only bounds the host memory a graph holds. The one hazard is lifetime: a launched graph may still be
//! executing when the next shape arrives, so the owner waits for the stream before it drops a victim ([`GraphLru::make_room`]
//! waits, then evicts). The order of evictions depends on the sequence of keys alone, never on timing.
//!
//! The counters are those of `gb_engine::GraphCounters`: a hit is a replay, a miss a lookup whose graph was not resident (the
//! window then captures, or runs eagerly), a capture an inserted graph, an eviction a graph dropped to stay at the cap.
//! Counters only grow. This module is free of anything device-shaped so the CPU suite pins the policy.

use gb_engine::GraphCounters;
use std::collections::HashMap;
use std::hash::Hash;

/// Graphs one family's cache keeps at once. A graph holds host memory for as long as it lives, so the cap bounds that
/// memory; a shape outside the resident set costs one capture, the same bound the Flash-Next and Qwen window caches use.
pub const GRAPH_CACHE_CAP: usize = 64;

/// What one cache has done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LruCounters {
    /// Lookups that found their graph resident: a replay.
    pub hits: u64,
    /// Lookups that did not: the window captures a graph, or runs eagerly.
    pub misses: u64,
    /// Graphs inserted: captures that succeeded.
    pub captures: u64,
    /// Graphs dropped to stay at the cap.
    pub evictions: u64,
}

impl LruCounters {
    /// The engine's view (`/metrics`). A miss that did not end in an inserted graph ran eagerly (the first sighting of a
    /// shape, or a refused capture). The cache does not tell those apart, so `capture_failures` stays zero, and the capture
    /// time is not measured here.
    pub fn graph_counters(&self) -> GraphCounters {
        GraphCounters {
            replays: self.hits,
            captures: self.captures,
            eager_windows: self.misses.saturating_sub(self.captures),
            capture_failures: 0,
            evictions: self.evictions,
            capture_ms: 0.0,
            draft_replays: 0,
            draft_captures: 0,
            draft_eager: 0,
        }
    }
}

/// At most `cap` graphs keyed by their shape, the least recently used out. [`GraphLru::get`] and [`GraphLru::insert`] are
/// uses; [`GraphLru::peek`] and [`GraphLru::contains`] are not, and neither is counted.
pub struct GraphLru<K, G> {
    by_key: HashMap<K, (G, u64)>,
    /// The use counter: every entry carries the tick of its last use, and the smallest is the eviction victim.
    tick: u64,
    cap: usize,
    counters: LruCounters,
}

impl<K: Clone + Eq + Hash, G> GraphLru<K, G> {
    /// An empty cache of `cap` graphs (at least one: the graph being launched is always resident).
    pub fn new(cap: usize) -> Self {
        assert!(cap > 0, "a graph cache holds at least the graph being launched");
        Self { by_key: HashMap::new(), tick: 0, cap, counters: LruCounters::default() }
    }

    /// Move the cache out, leaving an empty one of the same cap (the owner lends itself to the captured closure meanwhile).
    pub fn take(&mut self) -> Self {
        std::mem::replace(self, Self::new(self.cap))
    }

    /// Graphs resident.
    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    /// Whether no graph is resident.
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    /// The most graphs this cache holds at once.
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Whether an insert must be preceded by an eviction.
    pub fn full(&self) -> bool {
        self.by_key.len() >= self.cap
    }

    /// Whether `key` is resident. Not a use, not a lookup.
    pub fn contains(&self, key: &K) -> bool {
        self.by_key.contains_key(key)
    }

    /// The graph of `key` without a lookup: not counted and not a use (the owner reads a graph it has just inserted).
    pub fn peek(&self, key: &K) -> Option<&G> {
        self.by_key.get(key).map(|e| &e.0)
    }

    /// The graph of `key`, now the most recently used: a hit when resident, a miss otherwise.
    pub fn get(&mut self, key: &K) -> Option<&G> {
        self.tick += 1;
        let tick = self.tick;
        match self.by_key.get_mut(key) {
            Some(e) => {
                e.1 = tick;
                self.counters.hits += 1;
                Some(&e.0)
            }
            None => {
                self.counters.misses += 1;
                None
            }
        }
    }

    /// Make room for one insert. When the cache is full, `drain` runs once (the owner's wait for every launch of a resident
    /// graph to finish), then least recently used graphs are dropped until a slot is free. A failed `drain` drops nothing and
    /// its error is returned. Returns the number of graphs dropped.
    pub fn make_room<E>(&mut self, drain: impl FnOnce() -> Result<(), E>) -> Result<u64, E> {
        if !self.full() {
            return Ok(0);
        }
        drain()?;
        let mut dropped = 0;
        while self.full() && self.evict().is_some() {
            dropped += 1;
        }
        Ok(dropped)
    }

    /// Remove and return the least recently used graph, counted as an eviction. The caller owns the wait that makes dropping
    /// it safe ([`GraphLru::make_room`] is the one caller outside the tests).
    pub fn evict(&mut self) -> Option<(K, G)> {
        let key = self.by_key.iter().min_by_key(|(_, e)| e.1)?.0.clone();
        let (g, _) = self.by_key.remove(&key)?;
        self.counters.evictions += 1;
        Some((key, g))
    }

    /// Add `key` as the most recently used graph, counted as a capture. The cache must have room (`full` is false) and must
    /// not hold `key`.
    pub fn insert(&mut self, key: K, value: G) {
        assert!(!self.full(), "evict before inserting into a full graph cache");
        self.tick += 1;
        let old = self.by_key.insert(key, (value, self.tick));
        assert!(old.is_none(), "a captured shape is inserted once");
        self.counters.captures += 1;
    }

    /// Forget every graph (the owner drains the stream first). Not evictions: the counters are kept, and so is the cap.
    pub fn clear(&mut self) {
        self.by_key.clear();
    }

    /// The resident keys, least recently used first.
    pub fn keys_by_age(&self) -> Vec<K> {
        let mut v: Vec<(u64, K)> = self.by_key.iter().map(|(k, e)| (e.1, k.clone())).collect();
        v.sort_by_key(|e| e.0);
        v.into_iter().map(|e| e.1).collect()
    }

    /// What this cache has done so far.
    pub fn counters(&self) -> LruCounters {
        self.counters
    }

    /// [`GraphLru::counters`] in the engine's shape (`/metrics`).
    pub fn graph_counters(&self) -> GraphCounters {
        self.counters.graph_counters()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// The owner's lookup: a hit replays; a miss makes room (draining once when full) and captures. Returns whether it hit.
    fn lookup(c: &mut GraphLru<u64, u64>, key: u64) -> bool {
        if c.get(&key).is_some() {
            return true;
        }
        c.make_room(|| Ok::<(), ()>(())).expect("an infallible drain");
        c.insert(key, key * 10);
        false
    }

    #[test]
    fn the_least_recently_used_graph_is_evicted_first_and_a_hit_refreshes_it() {
        let mut c: GraphLru<u32, &str> = GraphLru::new(3);
        for (k, v) in [(1, "a"), (2, "b"), (3, "c")] {
            assert!(!c.full());
            c.insert(k, v);
        }
        assert!(c.full() && c.len() == 3);
        assert_eq!(c.get(&1), Some(&"a"), "a hit on the oldest key");
        assert_eq!(c.keys_by_age(), vec![2, 3, 1]);
        assert_eq!(c.evict(), Some((2, "b")));
        c.insert(4, "d");
        assert_eq!(c.keys_by_age(), vec![3, 1, 4]);
        assert_eq!(c.evict(), Some((3, "c")));
        assert_eq!(c.evict(), Some((1, "a")));
        assert_eq!(c.evict(), Some((4, "d")));
        assert_eq!(c.evict(), None);
        assert!(c.is_empty());
    }

    #[test]
    fn the_cap_is_never_exceeded_and_each_capture_past_it_evicts_exactly_one_graph() {
        let cap = 4;
        let mut c: GraphLru<u64, u64> = GraphLru::new(cap);
        for key in 0..100u64 {
            lookup(&mut c, key);
            assert!(c.len() <= cap, "{} graphs resident past a cap of {cap}", c.len());
        }
        assert_eq!(c.len(), cap);
        assert_eq!(c.capacity(), cap);
        let k = c.counters();
        assert_eq!((k.misses, k.captures), (100, 100));
        assert_eq!(k.evictions, 100 - cap as u64, "one eviction per capture past the cap");
        assert_eq!(c.keys_by_age(), vec![96, 97, 98, 99]);
    }

    #[test]
    fn hit_and_miss_counters_count_lookups_and_nothing_else() {
        let mut c: GraphLru<u32, u32> = GraphLru::new(2);
        assert!(c.get(&7).is_none(), "absent: a miss");
        c.insert(7, 70);
        assert!(c.contains(&7));
        assert_eq!(c.peek(&7), Some(&70));
        assert_eq!(c.get(&7), Some(&70));
        assert_eq!(c.get(&7), Some(&70));
        assert!(c.get(&8).is_none());
        let _ = c.keys_by_age();
        let _ = c.len();
        let _ = c.peek(&7);
        assert_eq!(c.counters(), LruCounters { hits: 2, misses: 2, captures: 1, evictions: 0 });
        assert_eq!(c.graph_counters().eager_windows, 1, "the miss that captured nothing ran eagerly");
    }

    #[test]
    fn make_room_drains_only_a_full_cache_and_a_failed_drain_drops_nothing() {
        let drains = Cell::new(0u32);
        let mut c: GraphLru<u32, u32> = GraphLru::new(2);
        let ok = || {
            drains.set(drains.get() + 1);
            Ok::<(), &str>(())
        };
        assert_eq!(c.make_room(ok), Ok(0));
        assert_eq!(drains.get(), 0, "a cache with room is not drained");
        c.insert(1, 1);
        c.insert(2, 2);
        let ok = || {
            drains.set(drains.get() + 1);
            Ok::<(), &str>(())
        };
        assert_eq!(c.make_room(ok), Ok(1), "full: one graph is dropped to make the slot");
        assert_eq!(drains.get(), 1);
        assert_eq!(c.len(), 1);
        assert_eq!(c.counters().evictions, 1);
        c.insert(3, 3);
        let failing = || {
            drains.set(drains.get() + 1);
            Err::<(), &str>("sync failed")
        };
        assert_eq!(c.make_room(failing), Err("sync failed"));
        assert_eq!(drains.get(), 2, "the failed drain was attempted once");
        assert_eq!((c.len(), c.counters().evictions), (2, 1), "a failed drain evicts nothing");
    }

    #[test]
    fn clear_drops_every_graph_and_keeps_the_counters_and_the_cap() {
        let mut c: GraphLru<u64, u64> = GraphLru::new(3);
        for key in [1, 2, 3, 1] {
            lookup(&mut c, key);
        }
        let before = c.counters();
        assert_eq!(before, LruCounters { hits: 1, misses: 3, captures: 3, evictions: 0 });
        c.clear();
        assert!(c.is_empty() && c.len() == 0);
        assert!(c.keys_by_age().is_empty());
        assert_eq!(c.counters(), before, "clear is not an eviction and does not reset the counters");
        assert_eq!(c.capacity(), 3);
        assert!(!c.contains(&1), "a cleared key is gone");
        assert!(!lookup(&mut c, 1), "after clear the key misses and captures again");
        assert_eq!(c.counters(), LruCounters { hits: 1, misses: 4, captures: 4, evictions: 0 });
        for key in [5, 6] {
            lookup(&mut c, key);
        }
        assert_eq!(c.len(), 3, "the cap still holds after a clear");
        assert_eq!(c.counters().evictions, 0, "room was free after the clear, so nothing was evicted");
    }

    #[test]
    fn the_engine_view_maps_hits_to_replays_and_unsuccessful_misses_to_eager_windows() {
        let g = LruCounters { hits: 10, misses: 6, captures: 4, evictions: 2 }.graph_counters();
        assert_eq!((g.replays, g.captures, g.eager_windows, g.capture_failures, g.evictions), (10, 4, 2, 0, 2));
        assert_eq!((g.capture_ms, g.draft_replays, g.draft_captures, g.draft_eager), (0.0, 0, 0, 0));
    }

    #[test]
    fn take_moves_the_graphs_out_and_back_with_their_counters() {
        let mut c: GraphLru<u64, u64> = GraphLru::new(2);
        lookup(&mut c, 1);
        lookup(&mut c, 2);
        let counters = c.counters();
        let out = c.take();
        assert!(c.is_empty() && c.capacity() == 2, "the owner's placeholder is empty, with the same cap");
        assert_eq!(c.counters(), LruCounters::default(), "and fresh counters");
        assert_eq!(out.len(), 2);
        assert_eq!(out.counters(), counters);
        c = out;
        assert_eq!(c.len(), 2);
        assert_eq!(c.counters(), counters);
    }

    #[test]
    fn a_hot_key_stays_resident_through_a_stream_of_cold_keys() {
        let cap = 8;
        let mut c: GraphLru<u64, u64> = GraphLru::new(cap);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let (mut captures, mut replays) = (0u64, 0u64);
        for i in 0..1000u64 {
            let key = if i % 2 == 0 {
                i / 2 % 2
            } else {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                100 + x % 100_000
            };
            if lookup(&mut c, key) {
                replays += 1;
            } else {
                captures += 1;
            }
        }
        assert!(c.contains(&0) && c.contains(&1), "a hot key was evicted by cold ones");
        assert_eq!(c.len(), cap);
        assert_eq!(captures + replays, 1000);
        let k = c.counters();
        assert_eq!((k.hits, k.misses, k.captures), (replays, captures, captures));
        assert_eq!(k.evictions, captures - cap as u64, "every capture past the cap evicts exactly one graph");
        assert!(replays >= 498, "the hot keys replay: {replays}");
    }

    #[test]
    #[should_panic(expected = "evict before inserting")]
    fn an_insert_into_a_full_cache_is_a_bug() {
        let mut c: GraphLru<u32, u32> = GraphLru::new(1);
        c.insert(1, 1);
        c.insert(2, 2);
    }

    #[test]
    #[should_panic(expected = "holds at least the graph being launched")]
    fn a_cache_of_no_graphs_is_refused() {
        let _ = GraphLru::<u32, u32>::new(0);
    }
}
