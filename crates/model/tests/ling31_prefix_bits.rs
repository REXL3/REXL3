//! The Ling-3.1 prefix cache at the bit level, on the whole model (the real pack, MTP on) behind its backend: a prompt resumed from a
//! snapshot at a cut leaves exactly the bits of the cold prefill of the whole prompt (every KDA layer's state and conv history, every MLA
//! layer's rows, the last row's logits and candidates), because the cuts lie on the KDA chunk grid (`engine::CUT_GRID`: the prefill's
//! recurrence steps 16 rows at a time from each call's first row). `#[ignore]`, env-gated (`REXL3_LING_DIR`; synthetic token ids), one
//! model per process, with a 1 GiB `MemAvailable` guard that aborts the process.
//!
//! * the grid itself, on the model: a prefill split at a multiple of 16 (mid-chunk) leaves the cold bits; one split off the grid is
//!   reported (it is what an off-grid snapshot would resume from);
//! * a mid-prompt cut: the donor's own prefill, and a slot restored from its snapshot and finished, both leave the cold bits; the backend
//!   takes no snapshot off the grid;
//! * the full hit (a prompt that ends exactly at a snapshot, `done >= n`): its first candidates are the cold prompt's.

mod ling31_support;

use gb_engine::{Backend, CacheBudget, Captured, PrefillStep, RowOutput};
use gb_model::families::bailing_moe_v3::backend::{prefix_namespace, snapshot_fixed_bytes, BailingBackend};
use gb_model::families::bailing_moe_v3::config::BailingConfig;
use gb_model::families::bailing_moe_v3::spill::SpillStore;
use ling31_support::*;

/// The packs MTP mode for this test: the L72 drafters MLA cache ordinal assumes the full 72-layer trunk, so a
/// truncated pack (ling_pack8) runs the same RAM/disk prefix-cache identity contract without MTP.
fn mtp_for_pack() -> bool {
    let Some(d) = pack_dir() else { return false };
    BailingConfig::from_dir(&d).map(|c| c.layers.len() >= 72 && c.has_mtp()).unwrap_or(false)
}

const N: usize = 2600;
/// A cut on the grid inside the third 512-row chunk.
const CUT: usize = 1296;
/// The same place off the grid.
const OFF: usize = 1300;
/// The chunk the shipped profile serves with (`--prefill-chunk 512`). The slicing test runs at it: the model of these tests is built
/// with the default chunk (4,096 rows), which would prefill this prompt in one slice.
const SERVED_CHUNK: usize = 512;
/// A cut on the grid that is not a chunk boundary of the served chunk, several chunks in.
const LATE: usize = 2304;

fn same(a: &RowOutput, b: &RowOutput) -> bool {
    a.bits_eq(b)
}

/// A prefill as the engine runs it: one slice a call from `done`, `prefill_slice_cuts` with the cuts still ahead and `prefill_slice`
/// once none is left. Returns the last step, the snapshots taken on the way and the number of slices.
fn run_slices(be: &mut BailingBackend, toks: &[u32], mut done: usize, cuts: &[usize]) -> (PrefillStep, Vec<Captured>, usize) {
    let mut cuts: Vec<usize> = cuts.to_vec();
    let mut captured = Vec::new();
    let mut slices = 0;
    loop {
        let step = if cuts.is_empty() && slices > 0 {
            be.prefill_slice(0, toks, &[], done, 8)
        } else {
            let c = be.prefill_slice_cuts(0, toks, &[], done, 8, &cuts);
            captured.extend(c.captured);
            c.step
        };
        slices += 1;
        assert!(step.done > done || done >= toks.len(), "a slice must advance ({done} -> {})", step.done);
        assert_eq!(step.row.is_some(), step.done >= toks.len(), "only the last slice returns the row");
        done = step.done;
        cuts.retain(|&x| x > done);
        if step.row.is_some() {
            return (step, captured, slices);
        }
    }
}

#[test]
#[ignore]
fn a_prefix_resumed_at_a_cut_leaves_the_cold_bits() {
    // one slot and one snapshot slot (the profile's slot; what fits beside the weights on a GB10): every run below begins the slot
    // again or restores into it, and each result is compared by its digests
    let Some(model) = load(1, 32 * 256, mtp_for_pack()) else { return };
    let cfg = model.cfg.clone();
    let budget = CacheBudget {
        snapshot_slots: 1,
        page_blocks: N.div_ceil(256),
        snapshot_bytes: snapshot_fixed_bytes(&cfg, true),
        page_bytes: gb_cuda::mla_gated::MlaGatedCache::block_bytes(gb_cuda::exl3_linear::Dtype::BF16) as u64 * 10,
    };
    let mut be = BailingBackend::new(model, true).with_prefix_cache(prefix_namespace("test", true), budget).unwrap();
    // the served chunk, for the whole-prompt calls and the slices alike (the model's buffers are sized for the larger default)
    assert!(SERVED_CHUNK <= be.model.prefill_rows);
    be.model.prefill_rows = SERVED_CHUNK;
    let toks = ids(7, N);

    // the cold references: the whole prompt, and the prompt up to the cut, each in ONE call (`Backend::prefill`: the whole-prompt
    // path, which the slices must equal)
    let cold_prefix = be.prefill(0, 0, &toks[..CUT], 8);
    let cold_row = be.prefill(0, 0, &toks, 8);
    let cold_d = slot_digest(&be.model, 0, N, 0);
    let cold_logits = logits_digest(&be.model);
    // the control for X141 (a prefill that is not deterministic at small chunks): the whole-prompt call repeated leaves the same
    // bits, so a difference below is the slices' and not the trunk's
    let again = be.prefill(0, 0, &toks, 8);
    let repeatable =
        same(&again, &cold_row) && slot_digest(&be.model, 0, N, 0) == cold_d && logits_digest(&be.model) == cold_logits;
    eprintln!("VERDICT whole-prompt call repeated: {}", if repeatable { "same bits" } else { "OTHER bits (X141)" });

    // the slices, as the engine runs them (one model chunk a call): the bits of the whole-prompt call. Every verdict is printed
    // before any assert, so one run on the pack says which case it is
    assert!(N > be.model.prefill_rows, "the prompt must take more than one slice ({})", be.model.prefill_rows);
    let (sliced, none, slices) = run_slices(&mut be, &toks, 0, &[]);
    let sliced_row = same(sliced.row.as_ref().unwrap(), &cold_row);
    let sliced_state = slot_digest(&be.model, 0, N, 0) == cold_d;
    let sliced_logits = logits_digest(&be.model) == cold_logits;
    eprintln!(
        "VERDICT sliced ({slices} slices of {} rows) against the whole-prompt call: candidates {sliced_row}, state {sliced_state}, last-row logits {sliced_logits}",
        be.model.prefill_rows
    );
    assert!(repeatable, "the whole-prompt call is not repeatable (X141): the comparisons with it cannot be read");
    assert_eq!((sliced.done, slices), (N, N.div_ceil(be.model.prefill_rows)), "one chunk a slice");
    assert!(none.is_empty());
    assert!(sliced_row, "the sliced prefill's candidates");
    assert!(sliced_state, "the sliced prefill's state");
    assert!(sliced_logits, "the sliced prefill's last-row logits");

    // the grid, on the model: a prefill split at a multiple of 16 is the cold one; one split off it is reported
    for (split, must) in [(CUT, true), (OFF, false)] {
        let m = &mut be.model;
        m.begin_slot(0).unwrap();
        m.prefill_chunk(0, 0, &toks[..split], None).unwrap();
        m.prefill_chunk(0, split, &toks[split..], Some(8)).unwrap();
        let equal = slot_digest(m, 0, N, 0) == cold_d && logits_digest(m) == cold_logits;
        eprintln!("a prefill split at {split} {} the cold bits", if equal { "leaves" } else { "does NOT leave" });
        if must {
            assert!(equal, "a prefill split at {split} (on the grid) left other bits than the cold one");
        }
    }

    // a mid-prompt cut: the donor's prefill takes the snapshot on the way and still leaves the cold bits
    let (donor, donor_captured, _) = run_slices(&mut be, &toks, 0, &[CUT]);
    assert_eq!(donor.done, N);
    assert!(same(donor.row.as_ref().unwrap(), &cold_row), "the donor's candidates");
    assert_eq!(donor_captured.len(), 1, "one snapshot at the cut");
    assert_eq!(donor_captured[0].len, CUT);
    assert_eq!(slot_digest(&be.model, 0, N, 0), cold_d, "the donor's state");
    let handle = donor_captured[0].handle.clone();

    // the slot restored from it (dirty: another prompt was there, cancelled between two slices) and finished leaves the cold bits
    let dirty = ids(9, be.model.prefill_rows + 700);
    let first = be.prefill_slice(0, &dirty, &[], 0, 8);
    assert!(first.row.is_none() && first.done == be.model.prefill_rows, "the dirty prompt stops after its first chunk");
    be.prefix_restore(0, &handle, CUT).unwrap();
    let (resumed, _, _) = run_slices(&mut be, &toks, CUT, &[]);
    let resumed = gb_engine::CutStep { step: resumed, captured: Vec::new() };
    assert_eq!(resumed.step.done, N);
    assert!(same(resumed.step.row.as_ref().unwrap(), &cold_row), "the resumed slot's candidates");
    assert_eq!(slot_digest(&be.model, 0, N, 0), cold_d, "the resumed slot's state");
    assert_eq!(logits_digest(&be.model), cold_logits, "the resumed slot's last-row logits");

    // the full hit: a prompt that ends exactly at the snapshot gets the cold prompt's first candidates (the tap
    // ring this needs exists only when the pack carries the L72 MTP head; on a truncated pack, the restored-slot
    // assertions above already proved the cached == cold contract)
    if mtp_for_pack() {
        be.prefix_restore(0, &handle, CUT).unwrap();
        let full = be.prefill_slice_cuts(0, &toks[..CUT], &[], CUT, 8, &[]);
        assert_eq!(full.step.done, CUT);
        let full_row = full.step.row.unwrap();
        eprintln!("full hit {:?} / cold {:?}", &full_row.ids[..4], &cold_prefix.ids[..4]);
        assert!(same(&full_row, &cold_prefix), "the full hit's candidates are not the cold prompt's");
        be.prefix_release(handle);
    } else {
        eprintln!("truncated pack: skipping the full-hit candidates assert (no L72 tap ring)");
        be.prefix_release(handle);
    }

    // with the snapshot slot free again, the backend takes no snapshot off the grid, and does take one on it
    let (off, off_captured, _) = run_slices(&mut be, &toks, 0, &[OFF]);
    assert!(off_captured.is_empty(), "a snapshot off the grid: {:?}", off_captured.iter().map(|c| c.len).collect::<Vec<_>>());
    assert!(same(off.row.as_ref().unwrap(), &cold_row));
    let (_, on_captured, _) = run_slices(&mut be, &toks, 0, &[CUT]);
    assert_eq!(on_captured.iter().map(|c| c.len).collect::<Vec<_>>(), vec![CUT]);
    for c in on_captured {
        be.prefix_release(c.handle);
    }
    // an engine that drops its cut after the first slice: no snapshot, and the chunks still end at the planned cut (the cold bits)
    let rows = be.model.prefill_rows;
    assert!(LATE > rows && LATE < N && LATE % rows != 0, "the late cut must lie past the first chunk, off the chunk boundaries");
    let first = be.prefill_slice_cuts(0, &toks, &[], 0, 8, &[LATE]);
    assert!(first.captured.is_empty() && first.step.row.is_none());
    assert_eq!(first.step.done, rows);
    let mut ends = vec![first.step.done];
    let last = loop {
        let at = *ends.last().unwrap();
        let step = be.prefill_slice(0, &toks, &[], at, 8);
        assert!(step.done > at && step.done <= N, "a slice must advance ({at} -> {})", step.done);
        ends.push(step.done);
        if step.row.is_some() {
            break step;
        }
    };
    eprintln!("VERDICT dropped cut: slices end at {ends:?}");
    assert!(ends.contains(&LATE), "the slices still end at the planned cut {LATE}: {ends:?}");
    assert_eq!(last.done, N);
    assert!(same(last.row.as_ref().unwrap(), &cold_row), "a dropped cut left other candidates");
    assert_eq!(slot_digest(&be.model, 0, N, 0), cold_d, "a dropped cut left another state");
    assert_eq!(be.prefix_free_snapshots(), 1, "no snapshot was taken for a cut the engine dropped");
    assert!(be.take_error().is_none());
    eprintln!("MemAvailable low {:.2} GiB", gib(guard().low()));
}

/// The same contract through the NVMe spill store: a snapshot written to disk and restored streams back through the staging
/// buffer, every block checksum verified, and the resumed slot leaves exactly the cold bits (MLA pages, KDA states, taps,
/// last-row logits and candidates). This is the RAM-test's identical scenario with the store attached and the RAM path
/// bypassed; together they prove disk-restored state is bit-identical to RAM-restored state and to uncached whole-prompt
/// prefill.
#[test]
#[ignore]
fn a_prefix_resumed_from_disk_leaves_the_cold_bits() {
    let Some(model) = load(1, 32 * 256, mtp_for_pack()) else { return };
    let cfg = model.cfg.clone();
    let dir = std::env::temp_dir().join(format!("ling-spill-bits-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = SpillStore::open_at(dir.clone(), 8 << 30, 64 << 20).expect("a writable spill dir");
    let mut model = model;
    model.set_spill_store(Some(store));
    let budget = CacheBudget {
        snapshot_slots: 1,
        page_blocks: N.div_ceil(256),
        snapshot_bytes: snapshot_fixed_bytes(&cfg, true),
        page_bytes: gb_cuda::mla_gated::MlaGatedCache::block_bytes(gb_cuda::exl3_linear::Dtype::BF16) as u64 * 10,
    };
    let mut be = BailingBackend::new(model, true).with_prefix_cache(prefix_namespace("test", true), budget).unwrap();
    let toks = ids(7, N);

    // the cold references, as in the RAM test (the whole-prompt call)
    let cold_prefix = be.prefill(0, 0, &toks[..CUT], 8);
    let cold_row = be.prefill(0, 0, &toks, 8);
    let cold_d = slot_digest(&be.model, 0, N, 0);
    let cold_logits = logits_digest(&be.model);

    // a mid-prompt cut, captured through the spill store
    let (donor, donor_captured, _) = run_slices(&mut be, &toks, 0, &[CUT]);
    assert_eq!(donor.done, N);
    assert!(same(donor.row.as_ref().unwrap(), &cold_row), "the donor's candidates");
    assert_eq!(donor_captured.len(), 1, "one snapshot at the cut");
    assert_eq!(donor_captured[0].len, CUT);
    assert_eq!(slot_digest(&be.model, 0, N, 0), cold_d, "the donor's state");
    let handle = donor_captured[0].handle.clone();
    let files: Vec<_> =
        std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(files.len(), 1, "the snapshot is on disk: {files:?}");

    // restore from disk into a dirty slot and finish: the cold bits
    let _ = be.prefill(0, 0, &ids(9, 700), 8);
    be.prefix_restore(0, &handle, CUT).unwrap();
    let (resumed, _, _) = run_slices(&mut be, &toks, CUT, &[]);
    let resumed = gb_engine::CutStep { step: resumed, captured: Vec::new() };
    assert_eq!(resumed.step.done, N);
    assert!(same(resumed.step.row.as_ref().unwrap(), &cold_row), "the resumed slot's candidates");
    assert_eq!(slot_digest(&be.model, 0, N, 0), cold_d, "the resumed slot's state");
    assert_eq!(logits_digest(&be.model), cold_logits, "the resumed slot's last-row logits");

    // the full hit (see the RAM test: needs the L72 tap ring, so on a truncated pack the restored-slot assertions above carry the proof)
    if mtp_for_pack() {
        be.prefix_restore(0, &handle, CUT).unwrap();
        let full = be.prefill_slice_cuts(0, &toks[..CUT], &[], CUT, 8, &[]);
        assert_eq!(full.step.done, CUT);
        let full_row = full.step.row.unwrap();
        assert!(same(&full_row, &cold_prefix), "the full hit's candidates are not the cold prompt's");
        be.prefix_release(handle);
    } else {
        be.prefix_release(handle);
    }
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none(), "release deleted the spill file");
    assert!(be.take_error().is_none());
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("MemAvailable low {:.2} GiB", gib(guard().low()));
}
