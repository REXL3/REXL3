//! Known-answer checks for the CRC-32 that pack verification uses (`crc32fast`, see
//! `src/verify.rs`). The oracle is a bitwise CRC-32 (IEEE, reflected, polynomial 0xEDB88320)
//! written here, not `crc32fast` itself, so a regression in the crate's SIMD kernels shows up
//! as a mismatch. The long inputs reach the accelerated paths (PMULL on aarch64, PCLMULQDQ on
//! x86_64); the odd lengths and split points exercise the tail and the incremental hasher.

fn crc32_bitwise(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn pattern(len: usize) -> Vec<u8> {
    // Deterministic, non-periodic over short spans (xorshift32).
    let mut x = 0x9E37_79B9u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn the_standard_check_values_hold() {
    assert_eq!(crc32fast::hash(b""), 0);
    assert_eq!(crc32fast::hash(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32fast::hash(b"The quick brown fox jumps over the lazy dog"), 0x414F_A339);
    assert_eq!(crc32_bitwise(b"123456789"), 0xCBF4_3926);
}

#[test]
fn every_length_up_to_a_few_blocks_matches_the_bitwise_reference() {
    let data = pattern(1024);
    for len in 0..=data.len() {
        assert_eq!(crc32fast::hash(&data[..len]), crc32_bitwise(&data[..len]), "length {len}");
    }
}

#[test]
fn long_and_unaligned_inputs_match_the_bitwise_reference() {
    let data = pattern((1 << 20) + 37);
    for (start, len) in [(0, 1 << 20), (1, (1 << 20) - 1), (3, 65_537), (7, 4_099), (0, data.len())] {
        let s = &data[start..start + len];
        assert_eq!(crc32fast::hash(s), crc32_bitwise(s), "start {start} length {len}");
    }
}

#[test]
fn the_incremental_hasher_and_combine_match_the_one_shot_value() {
    let data = pattern(200_003);
    let want = crc32_bitwise(&data);
    for split in [0, 1, 15, 16, 63, 64, 65, 4_096, 100_001, data.len()] {
        let mut h = crc32fast::Hasher::new();
        h.update(&data[..split]);
        h.update(&data[split..]);
        assert_eq!(h.finalize(), want, "split {split}");

        let mut a = crc32fast::Hasher::new();
        a.update(&data[..split]);
        let mut b = crc32fast::Hasher::new();
        b.update(&data[split..]);
        a.combine(&b);
        assert_eq!(a.finalize(), want, "combine at {split}");
    }
}
