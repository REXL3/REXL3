//! FNV-1a 64: the one hash behind the pixel hash of a canvas, the cache key of a preprocessing, and the oracles of the tests.
//!
//! Every FNV-1a in this crate goes through [`fnv1a64_update`], so the offset basis and the prime are written once. FNV-1a tells inputs apart
//! where nobody tries to make two of one value: the server names a client's image otherwise (`vision_cache::image_name`).

use crate::preprocessor::ImagePreprocessor;

/// The FNV-1a 64 offset basis.
pub const FNV1A64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// The FNV-1a 64 prime.
pub const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Continue an FNV-1a 64 state `h` over `bytes`: `h = (h ^ b) * prime` for each byte in order.
#[inline]
pub fn fnv1a64_update(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(FNV1A64_PRIME))
}

/// FNV-1a 64 of `bytes` from the offset basis.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(FNV1A64_OFFSET, bytes)
}

/// The preprocessing half of an image's cache key: FNV-1a 64 of a preprocessor's [`ImagePreprocessor::id`].
///
/// Only ever compared for equality, so two preprocessors share a key exactly when their identity strings are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PreprocessKey(u64);

impl PreprocessKey {
    /// The key of an identity string.
    pub fn of_id(id: &str) -> Self {
        Self(fnv1a64(id.as_bytes()))
    }

    /// The key of a preprocessor: of its `id()`.
    pub fn of(pp: &dyn ImagePreprocessor) -> Self {
        Self::of_id(&pp.id())
    }

    /// The 64-bit value, as `sched::image_content_hash` takes it.
    pub fn get(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2::Inkling2Preprocessing;
    use crate::Preprocessing;

    /// The inline fold the server and two families each wrote before this module (`bytes().fold(offset, ...)`), kept as the oracle.
    fn the_old_inline_fold(id: &str) -> u64 {
        id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    #[test]
    fn fnv1a64_matches_the_published_test_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn update_composes_over_a_split_input() {
        let text = b"qwen3.8-vl-v1:p16m2t2:px65536-16777216";
        for cut in 0..=text.len() {
            let h = fnv1a64_update(fnv1a64_update(FNV1A64_OFFSET, &text[..cut]), &text[cut..]);
            assert_eq!(h, fnv1a64(text), "cut at {cut}");
        }
    }

    #[test]
    fn preprocess_key_is_the_old_inline_fold_bit_for_bit() {
        let ids = [
            String::new(),
            "glm5-next-v2:factor28:fork".to_string(),
            "deepseek-v4.1-vision-v1".to_string(),
            "inkling2-mini-v3:p20m2:cells1024:mean0000..:std0000..".to_string(),
            "é ünïcode ids hash by their bytes".to_string(),
        ];
        for id in &ids {
            assert_eq!(PreprocessKey::of_id(id).get(), the_old_inline_fold(id), "{id:?}");
        }
    }

    #[test]
    fn a_preprocessor_keys_by_its_identity() {
        let qwen = Preprocessing::qwen38();
        assert_eq!(PreprocessKey::of(&qwen), PreprocessKey::of_id(&qwen.id()));
        let inkling = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap();
        let other_budget = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1025).unwrap();
        assert_ne!(PreprocessKey::of(&inkling), PreprocessKey::of(&other_budget), "the budget is part of the identity");
        assert_ne!(PreprocessKey::of(&inkling), PreprocessKey::of(&qwen));
    }
}
