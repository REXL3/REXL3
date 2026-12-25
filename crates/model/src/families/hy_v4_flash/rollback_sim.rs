//! F2 check (test-only). A CPU port of the sparse indexer's `current` state machine (`hy4_indexer_fast.cu`: snapshot, projection,
//! group pool, tail update) and of the speculative rollback (`hy4_idx_prev_save_kernel`, `hy4_idx_verify_save_kernel`,
//! `hy4_idx_rollback_replay_kernel`). The rows are 3 exact `i64` columns standing in for the 128 kernel columns. The kernel
//! is column-independent, and the pool is a weighted sum of the four members, so any member taken from the wrong position
//! changes its group's value.

use crate::families::hy_v4_flash::alloc::DECODE_MOE_ROWS;

const W: usize = 3;
type Row = [i64; W];

/// Projection of the row at `pos`: unique per position, so a stale or misplaced member is always visible.
fn proj(pos: usize) -> Row {
    let p = pos as i64 + 1;
    [p * 1_000_003 + 17, p * 7_919 - 5, (p * p) % 1_000_000_007 + 3]
}

#[derive(Clone)]
struct Indexer {
    /// Members, indexed by `position & 3`.
    current: [Row; 4],
    /// Group `g` (positions `4g..4g+4`), written when its last position is.
    pool: Vec<Option<Row>>,
}

/// What a verify keeps for the rollback: the pre-verify snapshot and each verified row's projection.
struct Saved {
    prev: [Row; 4],
    verify: Vec<Row>,
}

impl Indexer {
    fn new(end: usize) -> Self {
        Self { current: [[0; W]; 4], pool: vec![None; end / 4 + 2] }
    }

    /// One `index_write_fast` on a single slot for `rows` consecutive positions from `first`. `verify` mirrors passing the
    /// rollback buffers (2..=DECODE_MOE_ROWS rows).
    fn write(&mut self, first: usize, rows: usize, verify: bool) -> Option<Saved> {
        assert!(rows <= DECODE_MOE_ROWS || !verify);
        let prev = self.current;
        // idx_cur: rows 0..4 = the snapshot of `current` (save kernel); rows 4.. = this batch's projections (proj_norm kernel).
        let mut idx_cur: Vec<Row> = self.current.to_vec();
        idx_cur.extend((0..rows).map(|r| proj(first + r)));
        // Pool kernel: one pass per row that completes a group. Member j comes from the snapshot when the batch does not
        // contain it (r < 3), otherwise from batch row (r + j - 3). Positions are consecutive, so the kernel's contiguity test holds.
        for r in 0..rows {
            let p = first + r;
            if p & 3 != 3 {
                continue;
            }
            let mut members = [[0i64; W]; 4];
            for (j, member) in members.iter_mut().enumerate() {
                let idx_row = if r < 3 && j < 3 - r { j } else { 1 + r + j };
                *member = idx_cur[idx_row];
            }
            let mut pooled = [0i64; W];
            for (j, m) in members.iter().enumerate() {
                for c in 0..W {
                    pooled[c] += (j as i64 + 1) * m[c];
                }
            }
            self.pool[p / 4] = Some(pooled);
        }
        // Tail update: the last min(rows, 4) rows overwrite their members. This is the step that runs before a rejection.
        for r in rows.saturating_sub(4)..rows {
            self.current[(first + r) & 3] = idx_cur[4 + r];
        }
        verify.then(|| Saved { prev, verify: (0..rows).map(|r| idx_cur[4 + r]).collect() })
    }

    /// Commit path: restore the pre-verify members, then replay the accepted rows in order (member = position & 3).
    fn rollback(&mut self, saved: &Saved, first: usize, keep: usize) {
        self.current = saved.prev;
        for j in 0..keep {
            self.current[(first + j) & 3] = saved.verify[j];
        }
    }
}

/// Pool groups and members that differ between two states (0 = identical).
fn corruption(got: &Indexer, want: &Indexer) -> usize {
    let groups = got.pool.iter().zip(&want.pool).filter(|(a, b)| a != b).count();
    let members = got.current.iter().zip(&want.current).filter(|(a, b)| a != b).count();
    groups + members
}

/// Serial reference: positions `0..end` one row at a time, no verify.
fn serial(end: usize) -> Indexer {
    let mut s = Indexer::new(end);
    for p in 0..end {
        s.write(p, 1, false);
    }
    s
}

#[test]
fn speculative_rollback_matches_serial_for_every_phase_rows_and_keep() {
    // 4 group offsets x 4 phases (first_pos % 4) x 15 (rows, keep) pairs with rows in 2..=6 and keep in 1..rows = 240 cases.
    let mut cases = 0usize;
    let mut corrupt = 0usize;
    let mut no_rollback_corrupt = 0usize;
    let mut naive_restore_corrupt = 0usize;
    for group in [0usize, 1, 7, 511] {
        for phase in 0..4 {
            let first = 4 * group + phase;
            let end = first + 6 + 8;
            let reference = serial(end);
            let prefix = {
                let mut s = Indexer::new(end);
                for p in 0..first {
                    s.write(p, 1, false);
                }
                s
            };
            for rows in 2..=6usize {
                for keep in 1..rows {
                    cases += 1;
                    // Speculative path: verify, commit(keep) with rollback, then serial decode of the rest.
                    let mut spec = prefix.clone();
                    let saved = spec.write(first, rows, true).expect("verify keeps its rollback state");
                    spec.rollback(&saved, first, keep);
                    for p in first + keep..end {
                        spec.write(p, 1, false);
                    }
                    corrupt += corruption(&spec, &reference);

                    // Controls: the same verify with the rollback skipped, and with a snapshot restore but no replay.
                    let mut skipped = prefix.clone();
                    skipped.write(first, rows, true);
                    for p in first + keep..end {
                        skipped.write(p, 1, false);
                    }
                    no_rollback_corrupt += usize::from(corruption(&skipped, &reference) > 0);

                    let mut naive = prefix.clone();
                    let saved = naive.write(first, rows, true).expect("verify keeps its rollback state");
                    naive.current = saved.prev;
                    for p in first + keep..end {
                        naive.write(p, 1, false);
                    }
                    naive_restore_corrupt += usize::from(corruption(&naive, &reference) > 0);
                }
            }
        }
    }
    assert_eq!(cases, 240);
    assert_eq!(corrupt, 0, "speculative rollback diverged from serial in {corrupt} pool groups/members");
    // The controls must fail, or the check proves nothing.
    assert!(no_rollback_corrupt > 0, "without the rollback the check must see corruption");
    assert!(naive_restore_corrupt > 0, "a snapshot restore without replay must see corruption");
    eprintln!("F2 rollback sim: {cases} cases, {corrupt} corrupt groups (spec); controls: no-rollback {no_rollback_corrupt}/{cases}, snapshot-only {naive_restore_corrupt}/{cases}");
}

#[test]
fn fully_accepted_verify_needs_no_rollback_and_matches_serial() {
    for group in [0usize, 3, 511] {
        for phase in 0..4 {
            let first = 4 * group + phase;
            let end = first + 6 + 8;
            let reference = serial(end);
            for rows in 2..=6usize {
                let mut spec = Indexer::new(end);
                for p in 0..first {
                    spec.write(p, 1, false);
                }
                spec.write(first, rows, true);
                for p in first + rows..end {
                    spec.write(p, 1, false);
                }
                assert_eq!(corruption(&spec, &reference), 0, "group {group} phase {phase} rows {rows}");
            }
        }
    }
}
