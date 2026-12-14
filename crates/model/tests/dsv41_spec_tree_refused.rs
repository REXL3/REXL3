//! `REXL3_DSV41_SPEC_TREE` is refused at boot, by name, before a byte of the pack is read (Q278).
//!
//! Tree drafting on DeepSeek-V4.1 is not exact: at one sequence a tree round diverges from the serial chain (first at
//! token 42), and at two it diverges *silently* between two runs of one prompt — a round's `keep == 0` seats return
//! before `verify_degraded` restores the compressor carry. No shipped profile enables the knob, so the boot refuses it
//! instead of serving a number nobody can reproduce. These are the two doors a serve comes through — the server's
//! preflight (which ends the process with exit 1) and the start that builds the engine — and the `0`/unset arm that
//! must still boot.
//!
//! One `#[test]` walks every arm in order: the knob is process-wide, and separate test functions in this binary would
//! race one another through it.

use gb_model::family::Registry;
use gb_model::serve::ServeOptions;

/// The pack's `config.json`, committed as the family's fixture: a probe reads this and no tensor.
const CONFIG: &str = include_str!("../../../testdata/deepseek_v41/config.json");

fn pack_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-dsv41-spec-tree-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    dir
}

const KNOB: &str = "REXL3_DSV41_SPEC_TREE";

#[test]
fn the_spec_tree_knob_is_refused_by_name_at_boot_and_zero_boots_as_before() {
    let dir = pack_dir();
    let o = ServeOptions::new(dir.clone());

    // Unset: the shipped case. The preflight opens; the start is not refused by the knob (this CPU-only fixture pack has
    // no tensors, so the build fails later, on the pack — with a reason that must not mention the knob).
    std::env::remove_var(KNOB);
    assert_eq!(gb_model::serve::preflight_in(Registry::global(), &o).unwrap(), "deepseek_v41", "an unset knob boots");
    // (`ServeEngine` is not `Debug`, so a start's refusal is read through `.err()`, not `expect_err`.)
    let unsets = gb_model::serve::start_in(Registry::global(), &o).err().expect("the fixture pack has no tensors");
    assert!(!unsets.to_string().contains(KNOB), "an unset knob is not refused by the tree gate: {unsets}");

    // `0`: explicitly off, the same boot.
    std::env::set_var(KNOB, "0");
    assert_eq!(gb_model::serve::preflight_in(Registry::global(), &o).unwrap(), "deepseek_v41");
    let zero = gb_model::serve::start_in(Registry::global(), &o).err().expect("the fixture pack has no tensors");
    assert!(!zero.to_string().contains(KNOB), "an explicit 0 is not refused by the tree gate: {zero}");

    // `1`: refused by name at the preflight — the door the server exits 1 through — before the pack is scanned.
    std::env::set_var(KNOB, "1");
    let pre = gb_model::serve::preflight_in(Registry::global(), &o).expect_err("tree drafting is refused");
    let msg = pre.to_string();
    assert!(msg.contains(KNOB), "the refusal names the knob: {msg}");
    assert!(msg.contains("refused until it is exact"), "the refusal says why: {msg}");
    assert!(msg.contains("compressor carry"), "the refusal names the mechanism: {msg}");

    // ... and at the start, so a caller that skips the preflight cannot build a tree engine either.
    let started = gb_model::serve::start_in(Registry::global(), &o).err().expect("tree drafting is refused");
    assert!(started.to_string().contains(KNOB), "the start names the knob: {started}");

    // The pack is still there and untouched: the refusal is decided before any scan, not after a failed load.
    assert!(dir.join("config.json").is_file());

    std::env::remove_var(KNOB);
    std::fs::remove_dir_all(dir).unwrap();
}
