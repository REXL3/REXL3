//! The n-gram table of the real Flash-Next pack (`REXL3_FLASH_NEXT_DIR`; CPU only, the table is mmap'd): a prompt chunk's gather, which
//! runs on several threads, equals the gather of each position on its own (one position, the caller's thread), row for row. Prints
//! "not run" without the pack.
use gb_model::families::qwen_flash_next::config::FlashNextConfig;
use gb_model::families::qwen_flash_next::inventory::ngram_file;
use gb_model::families::qwen_flash_next::ngram::NgramTable;
use std::path::PathBuf;
use std::sync::Arc;

#[test]
fn a_chunks_threaded_gather_equals_its_positions_gathered_one_at_a_time() {
    let Some(dir) = std::env::var_os("REXL3_FLASH_NEXT_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_FLASH_NEXT_DIR is unset");
        return;
    };
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let t = NgramTable::open(&dir, &cfg).unwrap();
    let per = t.heads * t.words;
    // 1,024 positions after two context tokens, ids spread over the vocabulary (rows all over the table)
    let history: Vec<u32> = (0..1026u32).map(|i| i.wrapping_mul(2_654_435_761) % (cfg.vocab as u32 - 300) + 3).collect();
    let n = history.len() - 2;
    let mut chunk = vec![0u16; n * per];
    t.gather(&history, 2, &mut chunk).unwrap();
    for p in 0..n {
        let mut one = vec![0u16; per];
        t.gather(&history[p..p + 3], 2, &mut one).unwrap();
        assert_eq!(&chunk[p * per..(p + 1) * per], &one[..], "position {p}");
    }
    assert!(chunk.iter().any(|&w| w != 0));
}

/// A read-ahead of the next chunk's pages (started before, and running beside, that chunk's gather) changes no row.
#[test]
fn a_gather_beside_a_read_ahead_of_its_own_pages_equals_its_positions_gathered_one_at_a_time() {
    let Some(dir) = std::env::var_os("REXL3_FLASH_NEXT_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_FLASH_NEXT_DIR is unset");
        return;
    };
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let t = Arc::new(NgramTable::open(&dir, &cfg).unwrap());
    let per = t.heads * t.words;
    let history: Vec<u32> = (0..2050u32).map(|i| i.wrapping_mul(2_246_822_519) % (cfg.vocab as u32 - 300) + 3).collect();
    let n = history.len() - 2;
    t.readahead(history.clone());
    let mut chunk = vec![0u16; n * per];
    t.gather(&history, 2, &mut chunk).unwrap();
    for p in 0..n {
        let mut one = vec![0u16; per];
        t.gather(&history[p..p + 3], 2, &mut one).unwrap();
        assert_eq!(&chunk[p * per..(p + 1) * per], &one[..], "position {p}");
    }
    assert!(chunk.iter().any(|&w| w != 0));
}

/// The rows of a reply step (1, 2, 8 and 61 positions, asked for together before they are copied) from a table that is not in memory are
/// the file's own bytes. The file is read here on its own, header and rows, not through the table.
#[test]
fn a_reply_steps_rows_from_a_table_that_is_not_in_memory_are_the_files_own_bytes() {
    use std::os::{fd::AsRawFd, unix::fs::FileExt};
    let Some(dir) = std::env::var_os("REXL3_FLASH_NEXT_DIR").map(PathBuf::from) else {
        eprintln!("not run: REXL3_FLASH_NEXT_DIR is unset");
        return;
    };
    let cfg = FlashNextConfig::from_dir(&dir).unwrap();
    let file = std::fs::File::open(dir.join(ngram_file(&dir))).unwrap();
    let mut len = [0u8; 8];
    file.read_exact_at(&mut len, 0).unwrap();
    let mut head = vec![0u8; u64::from_le_bytes(len) as usize];
    file.read_exact_at(&mut head, 8).unwrap();
    let names: serde_json::Value = serde_json::from_slice(&head).unwrap();
    let (_, first) = names.as_object().unwrap().iter().find(|(name, _)| name.contains("ngram_embedding.shard_0.")).unwrap();
    let rows_at = 8 + head.len() as u64 + first["data_offsets"][0].as_u64().unwrap();
    for (round, positions) in [1u32, 2, 8, 61].into_iter().enumerate() {
        // Linux forgets its copy of the file (no table maps it here), so that the rows have to come from the disk
        // SAFETY: advice about an open file.
        assert_eq!(unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) }, 0);
        let t = NgramTable::open(&dir, &cfg).unwrap();
        let history: Vec<u32> = (0..positions + 2)
            .map(|i| (i + 1000 * round as u32).wrapping_mul(2_654_435_761) % (cfg.vocab as u32 - 300) + 3)
            .collect();
        let mut got = vec![0u16; positions as usize * t.heads * t.words];
        t.gather(&history, 2, &mut got).unwrap();
        let mut ids = vec![0i64; t.heads];
        let mut row = vec![0u8; t.words * 2];
        for (p, step) in got.chunks_exact(t.heads * t.words).enumerate() {
            t.row_ids(history[p + 2], history[p + 1], history[p], &mut ids).unwrap();
            for (&id, words) in ids.iter().zip(step.chunks_exact(t.words)) {
                file.read_exact_at(&mut row, rows_at + id as u64 * t.words as u64 * 2).unwrap();
                let want: Vec<u16> = row.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                assert_eq!(words, want, "{positions} positions, position {p}, row {id}");
            }
        }
    }
}
