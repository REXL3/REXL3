//! DeepSeek-V4.1's engram n-gram hash against values computed from DeepSeek's reference formula, outside this crate.
//!
//! The expected numbers were made in Python (numpy 1.26, torch int64), from the reference's formula rather than from the
//! engine's constants:
//!
//! ```text
//! bound    = (i64::MAX // 99_092) // 2                     # the compressed vocabulary, not the tokenizer's 129_280
//! M[l]     = default_rng(10007 * l).integers(0, bound, size=4, dtype=int64) * 2 + 1      for l in (1, 14)
//! primes   = 48 distinct primes drawn upward from engram_vocab_size - 1 = 15_999_999, no reuse, [layer][order][head]
//! offset   = running sum of a layer's 24 primes, starting at 0
//! map      = token -> token % 99_092 (the synthetic map below), pad id = map[2] = 2
//! tokens[s]= the compressed id s positions back, or the pad id once the look-back is blocked
//! rolling  = XOR over s <= i of tokens[s] * M[l][s]        (int64, wrapping)
//! row      = offset[(i - 1) * 8 + j] + rolling % primes[i - 1][j]   (floored %), i = 1..=3, j = 0..8
//! ```

use gb_model::families::deepseek_v41::config::EngramConfig;
use gb_model::families::deepseek_v41::engram::{
    NgramHash, TokenMap, COMPRESSED_VOCAB, MULTIPLIERS, MULTIPLIER_BOUND, TOKEN_MAP_LEN,
};

fn small_cfg() -> EngramConfig {
    EngramConfig {
        layer_ids: vec![1, 14],
        num_embeddings: vec![384_006_168, 384_016_682],
        max_ngram_size: 4,
        vocab_size: 16_000_000,
        n_heads: 8,
        head_dim: 256,
        pad_token_id: 2,
        compressed_vocab_size: COMPRESSED_VOCAB,
    }
}

/// `129_280` entries over `99_092` ids: token `i` maps to `i % 99_092`, so ids below 99_092 pass through unchanged.
fn synthetic_map() -> TokenMap {
    TokenMap::from_ids((0..TOKEN_MAP_LEN).map(|i| (i % COMPRESSED_VOCAB) as u32).collect()).unwrap()
}

/// The bound and the drawn multipliers, from the same Python run.
#[test]
fn the_multipliers_are_the_references_for_the_compressed_vocabulary() {
    assert_eq!(MULTIPLIER_BOUND, 46_539_438_283_891);
    assert_eq!(MULTIPLIERS[0], [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391]);
    assert_eq!(MULTIPLIERS[1], [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591]);
}

/// Compressed ids at the top of the vocabulary, where the multipliers matter most: the largest id is
/// `COMPRESSED_VOCAB - 1 = 99_091`. Both layers, all 24 columns of the full 4-gram, plus the folds.
#[test]
fn hash_ids_match_the_reference_at_the_top_of_the_compressed_vocabulary() {
    let cfg = small_cfg();
    let map = synthetic_map();
    let h = NgramHash::new(&cfg, &map).unwrap();
    let window = [99_091i64, 98_765, 54_321, 77_777];
    assert_eq!(h.rolling(0, &window).unwrap(), 425_564_043_984_305_472);
    assert_eq!(h.rolling(1, &window).unwrap(), 3_764_783_501_174_917_366);
    assert_eq!(
        h.rows_for(0, &window).unwrap(),
        [
            13_219_671,
            27_792_809,
            33_122_003,
            50_326_929,
            66_039_212,
            87_784_739,
            107_752_823,
            114_958_946,
            140_331_245,
            154_682_666,
            165_591_757,
            180_529_158,
            206_878_033,
            223_767_704,
            239_745_947,
            253_655_812,
            257_162_487,
            273_815_440,
            300_222_525,
            305_605_403,
            335_927_816,
            341_510_172,
            352_977_065,
            381_136_803,
        ]
    );
    assert_eq!(
        h.rows_for(1, &window).unwrap(),
        [
            6_348_205,
            29_006_295,
            32_499_641,
            61_195_633,
            77_053_561,
            83_560_248,
            107_991_257,
            126_781_494,
            134_030_206,
            144_912_984,
            175_731_221,
            185_729_428,
            201_660_957,
            208_289_149,
            236_890_853,
            248_930_568,
            258_038_157,
            286_813_698,
            289_114_404,
            319_294_956,
            327_009_351,
            345_607_618,
            359_314_596,
            381_611_409,
        ]
    );
}
