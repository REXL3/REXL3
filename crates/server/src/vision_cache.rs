//! The server's cache of encoded image features, shared by all six vision families.
//!
//! A chat that sends an image again (every turn repeats the history) used to decode, resize and run the vision tower over the
//! same pixels each time. The cache keeps an image's encoding (`EncodedImage`: its placeholder count, its grid and its feature
//! handle) under the SHA-256 of the image's raw bytes and the identity of the encoder that produced it. A hit skips the decode,
//! the preprocessing, the encoder pass and the preparation gate's scratch credit (`http::cached_images_prompt`).
//!
//! Memory. An entry is charged `tokens x out_hidden x 4` bytes plus a fixed overhead. Every family's features are rows of
//! `out_hidden` values in bf16 or f32, so the charge is an upper bound of the feature bytes. The byte budget (`--vision-cache-mib`,
//! 256 MiB by default; 0 turns the cache off) bounds the charge, and the least recently used entries go first. The feature bytes
//! are device buffers that the encoder charges to its `FeatureBudget`; an entry keeps that permit, so the cache can never hold
//! more than the memory plan gave the features. When a live encode finds that budget exhausted (`ModelError::Busy`), the cache
//! gives up entries one at a time until the encode fits. Every encode a request makes has that relief ([`relieving`]): an image
//! ([`encode_relieving`]), a video's tubelets ([`encode_video_relieving`]) and the frames of a video that the image encoder takes
//! one at a time, so a video is not refused while the cache holds the memory it needs.
//!
//! Identity. A key is the image's content digest plus the encoder's identity ([`encoder_identity`]: the preprocessing's family and
//! parameters, the per-image token limit and the tower's token limit), so a cache never mixes two preprocessings. One server
//! process serves one model, so a restart starts empty.

use gb_model::error::ModelError;
use gb_model::serve::{EncodedImage, KeepRows, VideoInput, VisionService};
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

/// The byte budget unless `--vision-cache-mib` says otherwise.
pub const DEFAULT_BUDGET_BYTES: u64 = 256 << 20;
/// Charged per entry on top of its feature bytes: the key, the map and order slots, and the entry itself.
const ENTRY_OVERHEAD_BYTES: u64 = 512;

/// What names an encoding: the SHA-256 of the image's raw bytes and the identity of the encoder behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub content: [u8; 32],
    pub encoder: u64,
}

/// The SHA-256 of an image's raw bytes, as they arrived (before decoding).
pub fn digest(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

/// What this start of the server puts into every [`name`] and no client can know: four outputs of the standard library's keyed hasher, whose
/// 128-bit key comes from the operating system's random source. A prompt cache that outlives the process would have to keep them.
fn start_key() -> &'static [u8; 32] {
    static KEY: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    KEY.get_or_init(|| {
        use std::hash::{BuildHasher, RandomState};
        let mut key = [0u8; 32];
        for (i, part) in key.chunks_exact_mut(8).enumerate() {
            part.copy_from_slice(&RandomState::new().hash_one(i).to_le_bytes());
        }
        key
    })
}

/// A name in the engine's prompt cache (`gb_engine::ImageSpan::key`) for what `parts` describe. Two spans that share a name share cached state,
/// and the cache can't compare the pictures themselves, so nobody may be able to make two pictures of one name: it is 64 bits of a SHA-256
/// over this start's key and the parts, each behind its length. Never 0, which a span uses for "unknown".
pub fn name(parts: &[&[u8]]) -> u64 {
    name_under(start_key(), parts)
}

fn name_under(key: &[u8; 32], parts: &[&[u8]]) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(key);
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    let d = h.finalize();
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]).max(1)
}

/// The [`name`] of an image: everything that changes what the model sees of it. That is the digest of the bytes it arrived as, its `size`
/// after preprocessing, and the preprocessing's identity (`ImagePreprocessor::id`).
pub fn image_name(id: &str, content: &[u8; 32], size: (usize, usize)) -> u64 {
    name(&[b"image", content, &(size.0 as u64).to_le_bytes(), &(size.1 as u64).to_le_bytes(), id.as_bytes()])
}

/// Gives an image that `pp` preprocessed its [`image_name`], in the place of its pixel hash, before the encoder sees it: a cache behind the
/// encoder (MiniCPM-V's keeps the rows of the last pictures) then knows the image by the same name as the prompt cache.
pub fn name_image(
    pp: &dyn gb_vision::preprocessor::ImagePreprocessor,
    content: &[u8; 32],
    pre: &mut gb_vision::Preprocessed,
) -> u64 {
    pre.pixel_hash = image_name(&pp.id(), content, pre.size);
    pre.pixel_hash
}

/// The identity of the encoder behind a request: the preprocessing (its family, and its `id`, which carries the parameters), the
/// most tokens one image may occupy, and the tower's own token limit (its scratch size). FNV-1a over that text. One server is one
/// model, so the value is constant for the life of a cache.
pub fn encoder_identity(pp: &dyn gb_vision::preprocessor::ImagePreprocessor, image_tokens: usize, tower_tokens: usize) -> u64 {
    let text = format!("{}|{}|{image_tokens}|{tower_tokens}", pp.family(), pp.id());
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// One cached encoding: what `EncodedImage` carries, the image's prefix-cache key, and its byte charge.
pub struct CachedImage {
    pub tokens: usize,
    pub merged: (usize, usize),
    pub features: Arc<dyn Any + Send + Sync>,
    /// [`image_name`] of the image, from the encode that filled the entry. A hit reuses it, so the engine's prefix cache sees the same
    /// identity each time the image comes back.
    pub image_key: u64,
    bytes: u64,
}

impl CachedImage {
    /// The encoder's output again: the same feature allocation, shared rather than copied.
    pub fn encoded(&self) -> EncodedImage {
        EncodedImage { tokens: self.tokens, merged: self.merged, features: self.features.clone() }
    }

    /// The bytes this entry is charged against the budget.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// The cache's counters and gauges, as `/metrics` reads them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes: u64,
    pub entries: u64,
}

#[derive(Default)]
struct Lru {
    entries: HashMap<Key, (Arc<CachedImage>, u64)>,
    /// Recency: each entry's tick of last use, oldest first.
    order: BTreeMap<u64, Key>,
    tick: u64,
    bytes: u64,
}

impl Lru {
    /// The entry for `key`, made the most recent.
    fn touch(&mut self, key: &Key) -> Option<Arc<CachedImage>> {
        let (value, old) = self.entries.get(key).map(|(v, t)| (v.clone(), *t))?;
        self.tick += 1;
        self.order.remove(&old);
        self.order.insert(self.tick, *key);
        self.entries.insert(*key, (value.clone(), self.tick));
        Some(value)
    }

    /// Drops the least recently used entry. `false` when the cache is empty.
    fn evict_oldest(&mut self) -> bool {
        let Some((_, key)) = self.order.pop_first() else {
            return false;
        };
        if let Some((value, _)) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(value.bytes);
        }
        true
    }
}

/// The cache. Safe to share between threads: each lookup, insert or eviction is one short critical section, and the features
/// are shared, never copied.
pub struct VisionFeatureCache {
    budget: u64,
    /// Bytes charged per token: the family's row width at four bytes a value.
    row_bytes: u64,
    lru: Mutex<Lru>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl Default for VisionFeatureCache {
    fn default() -> Self {
        Self::disabled()
    }
}

impl VisionFeatureCache {
    /// A cache of at most `budget` bytes for a family whose rows are `out_hidden` values wide. A zero budget, or a zero width, is
    /// a cache that is off: it stores nothing and counts nothing.
    pub fn new(budget: u64, out_hidden: usize) -> Self {
        let row_bytes = (out_hidden as u64).saturating_mul(4);
        let budget = if row_bytes == 0 { 0 } else { budget };
        Self {
            budget,
            row_bytes,
            lru: Mutex::default(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    /// A cache that is off.
    pub fn disabled() -> Self {
        Self::new(0, 0)
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    fn lock(&self) -> MutexGuard<'_, Lru> {
        // The state is plain data updated in short steps: a panicked holder cannot leave it half-written in a way that matters here.
        self.lru.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The encoding of `key`, if held. Counts a hit or a miss, and makes the entry the most recent.
    pub fn get(&self, key: &Key) -> Option<Arc<CachedImage>> {
        if !self.enabled() {
            return None;
        }
        let found = self.lock().touch(key);
        if found.is_some() {
            self.hits.fetch_add(1, Relaxed);
        } else {
            self.misses.fetch_add(1, Relaxed);
        }
        found
    }

    /// Every encoding of `keys`, or none at all: a request is answered from the cache only when every one of its images is held.
    /// Counts one hit per image when it succeeds. When it does not, nothing is counted here, and the caller looks each image up
    /// with [`get`](Self::get), so every image is counted exactly once.
    pub fn get_all(&self, keys: &[Key]) -> Option<Vec<Arc<CachedImage>>> {
        if !self.enabled() {
            return None;
        }
        let mut lru = self.lock();
        if keys.iter().any(|k| !lru.entries.contains_key(k)) {
            return None;
        }
        let found: Vec<Arc<CachedImage>> = keys.iter().map(|k| lru.touch(k)).collect::<Option<_>>()?;
        drop(lru);
        self.hits.fetch_add(found.len() as u64, Relaxed);
        Some(found)
    }

    /// The entry for `key` without counting it or changing its recency (diagnostics and tests).
    pub fn peek(&self, key: &Key) -> Option<Arc<CachedImage>> {
        self.lock().entries.get(key).map(|(v, _)| v.clone())
    }

    /// Stores an encoding under `key`, sharing `features` with the caller. Least recently used entries are given up until the budget
    /// holds the new one. A key already held keeps its entry. An encoding larger than the whole budget is not stored.
    pub fn insert(&self, key: Key, tokens: usize, merged: (usize, usize), features: Arc<dyn Any + Send + Sync>, image_key: u64) {
        if !self.enabled() {
            return;
        }
        let bytes = (tokens as u64).saturating_mul(self.row_bytes).saturating_add(ENTRY_OVERHEAD_BYTES);
        if bytes > self.budget {
            return;
        }
        let mut lru = self.lock();
        if lru.entries.contains_key(&key) {
            return;
        }
        let mut evicted = 0u64;
        while lru.bytes.saturating_add(bytes) > self.budget && lru.evict_oldest() {
            evicted += 1;
        }
        lru.tick += 1;
        let tick = lru.tick;
        lru.order.insert(tick, key);
        lru.entries.insert(key, (Arc::new(CachedImage { tokens, merged, features, image_key, bytes }), tick));
        lru.bytes += bytes;
        drop(lru);
        self.evictions.fetch_add(evicted, Relaxed);
    }

    /// Gives up the least recently used entry. A live encode that the feature budget refused asks for this. `true` when one went.
    pub fn evict_one(&self) -> bool {
        let gone = self.lock().evict_oldest();
        if gone {
            self.evictions.fetch_add(1, Relaxed);
        }
        gone
    }

    pub fn stats(&self) -> Stats {
        let lru = self.lock();
        Stats {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            evictions: self.evictions.load(Relaxed),
            bytes: lru.bytes,
            entries: lru.entries.len() as u64,
        }
    }
}

/// Runs `encode` and, when the encoder refuses for want of feature memory, gives the least recently used entries back one at a time
/// and runs it again, until the encode fits or nothing is left to give up. Every other outcome is returned as the encoder returned
/// it, so a refusal that giving entries back cannot cure is not retried.
pub fn relieving<T>(cache: &VisionFeatureCache, mut encode: impl FnMut() -> Result<T, ModelError>) -> Result<T, ModelError> {
    loop {
        match encode() {
            Err(e) if feature_memory_refusal(&e) && cache.evict_one() => continue,
            other => return other,
        }
    }
}

/// `svc.encode_checked` for one image, with the cache as the feature memory's relief valve ([`relieving`]).
pub fn encode_relieving(
    cache: &VisionFeatureCache,
    svc: &VisionService,
    pre: &gb_vision::Preprocessed,
    check: &dyn Fn() -> Result<(), ModelError>,
) -> Result<EncodedImage, ModelError> {
    relieving(cache, || svc.encode_checked(pre, || check()))
}

/// `svc.encode_video_checked` for one video's tubelets, with the same relief ([`relieving`]).
pub fn encode_video_relieving(
    cache: &VisionFeatureCache,
    svc: &VisionService,
    video: &VideoInput<'_>,
    keep: Option<KeepRows<'_>>,
    check: &dyn Fn() -> Result<(), ModelError>,
) -> Result<Vec<EncodedImage>, ModelError> {
    relieving(cache, || svc.encode_video_checked(video, keep, || check()))
}

/// Whether the encoder refused for want of feature memory. Every family's feature budget names image features in its refusal
/// (`"image feature budget is exhausted"`, `"the memory for image features is in use"`). The other `Busy` outcomes are not about
/// feature memory: a lent prefill scratch that timed out, a tensor-parallel head that was busy. Giving entries back does not cure those,
/// and each retry would run the encoder again.
fn feature_memory_refusal(e: &ModelError) -> bool {
    matches!(e, ModelError::Busy(m) if m.contains("image feature"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> Key {
        Key { content: [n; 32], encoder: 7 }
    }

    fn feats() -> Arc<dyn Any + Send + Sync> {
        Arc::new(())
    }

    /// The charge of one entry of `tokens` tokens in a cache of `out_hidden`-wide rows.
    fn cost(tokens: usize, out_hidden: usize) -> u64 {
        (tokens * out_hidden * 4) as u64 + ENTRY_OVERHEAD_BYTES
    }

    #[test]
    fn digest_is_sha256() {
        let hex: String = digest(b"abc").iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn only_the_feature_budget_refusals_give_entries_back() {
        let feature = |m: &str| ModelError::Busy(m.into());
        assert!(feature_memory_refusal(&feature("image feature budget is exhausted")));
        assert!(feature_memory_refusal(&feature(
            "the memory for image features is in use (0 MiB free of 512 MiB, this image needs 8 MiB); retry shortly"
        )));
        // NemoChonk's own refusal, as its encoder makes it
        let budget = gb_model::serve::FeatureBudget::new(8 << 20);
        assert!(feature_memory_refusal(&gb_model::families::nemochonk::vision_serve::no_room(&budget, 9 << 20)));
        assert!(!feature_memory_refusal(&feature("the Prefill side waited 5 s for the lent prefill scratch; retry shortly")));
        assert!(!feature_memory_refusal(&feature("head busy")));
        assert!(!feature_memory_refusal(&ModelError::Request("image feature".into())), "only Busy is a capacity refusal");
    }

    #[test]
    fn the_budget_holds_and_the_least_recently_used_entry_goes_first() {
        let one = cost(10, 8);
        let c = VisionFeatureCache::new(3 * one, 8);
        for n in [1, 2, 3] {
            c.insert(key(n), 10, (2, 5), feats(), n as u64);
        }
        assert!(c.get(&key(1)).is_some(), "touch 1: now the most recent");
        c.insert(key(4), 10, (2, 5), feats(), 4);
        assert!(c.peek(&key(2)).is_none(), "2 was the least recently used");
        assert!(c.peek(&key(1)).is_some() && c.peek(&key(3)).is_some() && c.peek(&key(4)).is_some());
        let s = c.stats();
        assert_eq!((s.entries, s.evictions), (3, 1));
        assert_eq!(s.bytes, 3 * one);
        assert!(s.bytes <= c.budget());
    }

    #[test]
    fn get_all_is_all_or_nothing_and_counts_each_image_once() {
        let c = VisionFeatureCache::new(1 << 20, 8);
        c.insert(key(1), 4, (2, 2), feats(), 1);
        assert!(c.get_all(&[key(1), key(2)]).is_none());
        assert_eq!(c.stats().hits + c.stats().misses, 0, "a refused all-or-nothing lookup counts nothing");
        let found = c.get_all(&[key(1), key(1)]).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(c.stats().hits, 2);
        assert!(Arc::ptr_eq(&found[0].features, &found[1].features), "a hit shares the feature allocation");
    }

    #[test]
    fn a_disabled_cache_stores_and_counts_nothing() {
        for c in [VisionFeatureCache::disabled(), VisionFeatureCache::new(1 << 20, 0)] {
            assert!(!c.enabled());
            c.insert(key(1), 4, (2, 2), feats(), 1);
            assert!(c.get(&key(1)).is_none() && c.get_all(&[key(1)]).is_none());
            assert_eq!(c.stats(), Stats::default());
            assert!(!c.evict_one());
        }
    }

    #[test]
    fn an_encoding_larger_than_the_budget_is_not_stored_and_a_held_key_keeps_its_entry() {
        let c = VisionFeatureCache::new(cost(10, 8), 8);
        c.insert(key(1), 11, (1, 11), feats(), 1);
        assert_eq!(c.stats().entries, 0);
        let first = feats();
        c.insert(key(2), 10, (2, 5), first.clone(), 2);
        c.insert(key(2), 10, (2, 5), feats(), 9);
        let held = c.peek(&key(2)).unwrap();
        assert!(Arc::ptr_eq(&held.features, &first) && held.image_key == 2);
        assert_eq!(c.stats().bytes, cost(10, 8));
    }

    /// Every family's images are named by the bytes they arrived as, not by the hash of their pixels: pictures with one pixel hash can be
    /// made on purpose, the pixel hash being FNV-1a. The size and the preprocessing are in the name too.
    #[test]
    fn a_name_rests_on_the_bytes_the_size_and_the_preprocessing_and_not_on_the_pixel_hash() {
        use gb_vision::preprocessor::ImagePreprocessor;
        let families: [Box<dyn ImagePreprocessor>; 7] = [
            Box::new(gb_vision::Preprocessing::qwen38()),
            Box::new(gb_vision::glm::GlmPreprocessing::default()),
            Box::new(gb_vision::dsv4::Dsv4Preprocessing::pack_defaults(4096)),
            Box::new(gb_vision::bailing_vl::BailingVlPreprocessing::air_vl()),
            Box::new(gb_vision::pixtral::Pixtral::new(1540, 4096).unwrap()),
            Box::new(crate::vision::Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap()),
            Box::new(gb_model::families::lfm3::vision::Lfm3VisionPreprocessing::lfm3_vl_2b()),
        ];
        let pre = |size: (usize, usize), pixel_hash| gb_vision::Preprocessed {
            size,
            grid: (1, 30, 40),
            patches: Vec::new(),
            patch_dim: 588,
            pixel_hash,
        };
        let (a, b) = (digest(b"a"), digest(b"b"));
        let mut names = std::collections::BTreeSet::new();
        for pp in &families {
            let name = |content: &[u8; 32], size, pixel_hash| {
                let mut image = pre(size, pixel_hash);
                let name = name_image(&**pp, content, &mut image);
                assert_eq!(image, pre(size, name), "{}: the encoder gets the name and the image as it was", pp.family());
                name
            };
            let named = name(&a, (640, 480), 7);
            assert_eq!(named, name(&a, (640, 480), 8), "{}: the pixel hash is not in the name", pp.family());
            assert_ne!(named, name(&b, (640, 480), 7), "{}: other bytes, one pixel hash", pp.family());
            for shape in [(480, 640), (640, 448), (608, 480)] {
                assert_ne!(named, name(&a, shape, 7), "{}: another shape, {shape:?}", pp.family());
            }
            names.insert(named);
        }
        assert_eq!(names.len(), families.len(), "one picture under seven preprocessings has seven names");
    }

    /// Without this start's key nobody can work out a name, and so no two pictures of one name.
    #[test]
    fn a_name_needs_the_key_of_this_start() {
        let parts: [&[u8]; 2] = [b"image", b"a"];
        let (one, other) = ([1u8; 32], [2u8; 32]);
        assert_eq!(name_under(&one, &parts), name_under(&one, &parts));
        assert_ne!(name_under(&one, &parts), name_under(&other, &parts));
        assert_eq!(name(&parts), name_under(start_key(), &parts), "one key for the life of the process");
        assert_ne!(*start_key(), [0u8; 32]);
        assert!(start_key().chunks_exact(8).collect::<std::collections::BTreeSet<_>>().len() == 4, "four independent words");
        // the parts are told apart: moving a byte from one to the next is another name
        assert_ne!(name_under(&one, &[b"ab", b"c"]), name_under(&one, &[b"a", b"bc"]));
        assert_ne!(name_under(&one, &[b"ab"]), name_under(&one, &[b"ab", b""]));
        // the first eight bytes of sha256(32 x 0x01, 5 as little-endian u64, "image", 1, "a"), computed apart from this code
        assert_eq!(name_under(&one, &parts), 0xb124_56c9_71d5_b8b0);
    }

    #[test]
    fn identity_separates_preprocessing_and_limits() {
        let q = gb_vision::Preprocessing::qwen38();
        let g = gb_vision::glm::GlmPreprocessing::default();
        let base = encoder_identity(&q, 4096, 4096);
        assert_eq!(base, encoder_identity(&q, 4096, 4096), "the same encoder has the same identity");
        assert_ne!(base, encoder_identity(&g, 4096, 4096), "another preprocessing is another encoder");
        assert_ne!(base, encoder_identity(&q, 2048, 4096), "a different per-image token limit is another encoder");
        assert_ne!(base, encoder_identity(&q, 4096, 2048), "a different tower limit is another encoder");
        let c = VisionFeatureCache::new(1 << 20, 8);
        c.insert(Key { content: [1; 32], encoder: base }, 4, (2, 2), feats(), 1);
        assert!(c.peek(&Key { content: [1; 32], encoder: encoder_identity(&g, 4096, 4096) }).is_none());
    }

    #[test]
    fn concurrent_use_never_exceeds_the_budget() {
        let one = cost(4, 8);
        let c = Arc::new(VisionFeatureCache::new(5 * one, 8));
        let threads: Vec<_> = (0..8u8)
            .map(|t| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for i in 0..500u32 {
                        let k = key((t as u32 * 7 + i) as u8 % 16);
                        c.insert(k, 4, (2, 2), feats(), i as u64);
                        let _ = c.get(&k);
                        if i % 5 == 0 {
                            let _ = c.evict_one();
                        }
                        assert!(c.stats().bytes <= c.budget(), "the byte budget was exceeded");
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let s = c.stats();
        assert!(s.bytes <= 5 * one);
        assert_eq!(s.bytes, s.entries * one, "every entry is charged exactly once");
    }

    #[test]
    fn relief_gives_entries_back_one_refusal_at_a_time_until_the_encode_fits() {
        let one = cost(4, 8);
        let feature = || ModelError::Busy("the memory for image features is in use (mock)".into());
        let c = VisionFeatureCache::new(5 * one, 8);
        for n in 1..=3 {
            c.insert(key(n), 4, (2, 2), feats(), n as u64);
        }
        // the encode fits once two entries have gone: each refusal gives one back, and the third try is served
        let mut tries = 0;
        let got = relieving(&c, || {
            tries += 1;
            if c.stats().evictions >= 2 {
                Ok(tries)
            } else {
                Err(feature())
            }
        });
        assert_eq!(got.unwrap(), 3);
        assert_eq!(c.stats().entries, 1);
        // an empty cache has nothing to give back: the refusal is returned after one try
        let c = VisionFeatureCache::new(5 * one, 8);
        let mut tries = 0;
        let got: Result<(), ModelError> = relieving(&c, || {
            tries += 1;
            Err(feature())
        });
        assert!(matches!(got, Err(ModelError::Busy(_))) && tries == 1);
        // a refusal that is not about feature memory gives nothing back and is not retried
        let c = VisionFeatureCache::new(5 * one, 8);
        c.insert(key(1), 4, (2, 2), feats(), 1);
        let mut tries = 0;
        let got: Result<(), ModelError> = relieving(&c, || {
            tries += 1;
            Err(ModelError::Busy("head busy".into()))
        });
        assert!(matches!(got, Err(ModelError::Busy(_))) && tries == 1);
        assert_eq!((c.stats().entries, c.stats().evictions), (1, 0));
    }
}
