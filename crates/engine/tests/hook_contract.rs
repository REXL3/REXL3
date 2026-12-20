//! The capability hooks of `Backend` are required: a backend that leaves one out does not compile. The compiler enforces it only while the
//! trait gives them no default body, so this reads the trait's source and fails when one grows a body again. It also keeps the test-double
//! shorthand (`plain_hooks!`) out of the code that ships: a production backend writes each answer out.
//!
//! The same walk keeps the engine's construction honest: shipped code builds an engine with `EngineBuilder` over a `Pools`, never with
//! `Engine::new` (an admission nothing ties to the pool), and only the listed files may pass a pool they sized by hand.

use std::path::{Path, PathBuf};

const HOOKS: [&str; 9] = [
    "set_prefill_row_limit",
    "step_budget",
    "graph_counters",
    "take_error",
    "prefix_store",
    "prefix_free_pages",
    "full_rows",
    "full_row",
    "watch_full_rows",
];

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn the_capability_hooks_have_no_default_body_in_the_trait() {
    let src = std::fs::read_to_string(workspace().join("crates/engine/src/lib.rs")).unwrap();
    let start = src.find("pub trait Backend {").expect("the Backend trait");
    let end = start + src[start..].find("\n}\n").expect("the end of the trait");
    let body = &src[start..end];
    for hook in HOOKS {
        let at = body.find(&format!("    fn {hook}(")).unwrap_or_else(|| panic!("`{hook}` is not in the Backend trait"));
        let rest = &body[at..];
        let stop = rest.find([';', '{']).unwrap();
        assert_eq!(
            &rest[stop..stop + 1],
            ";",
            "`Backend::{hook}` has a default body: a backend could leave it out and inherit an answer nobody wrote"
        );
    }
}

#[test]
fn shipped_code_does_not_use_the_test_double_shorthand() {
    let mut files = Vec::new();
    for dir in ["crates/model/src", "crates/server/src", "crates/sched/src"] {
        rust_files(&workspace().join(dir), &mut files);
    }
    assert!(files.len() > 50, "the source walk found too few files to mean anything");
    let used: Vec<_> = files
        .iter()
        .filter(|p| std::fs::read_to_string(p).unwrap().contains("plain_hooks!"))
        .map(|p| p.display().to_string())
        .collect();
    assert!(used.is_empty(), "plain_hooks! is for test doubles; these shipped files use it: {used:?}");
}

/// The part of a source file that ships: everything before its first `#[cfg(test)]`, comments left out. Files that are test modules by
/// name (`*_tests.rs`, `tests.rs`) have none.
fn shipped_code(path: &Path) -> String {
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    if name.ends_with("_tests.rs") || name == "tests.rs" {
        return String::new();
    }
    let src = std::fs::read_to_string(path).unwrap();
    src.split("#[cfg(test)]").next().unwrap().lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
}

/// Shipped files that pass the engine a pool no `MemoryPlan` sized, each with the reason at the call. A new entry is a decision to review.
const HAND_DERIVED: [&str; 4] = [
    "crates/model/src/families/inkling2_loop/engine.rs",
    "crates/model/src/families/deepseek_v41/engine.rs",
    "crates/model/src/families/muse_glimmer/engine.rs",
    "crates/server/src/main.rs",
];

#[test]
fn shipped_code_builds_engines_over_pools_only() {
    let root = workspace();
    let mut files = Vec::new();
    for dir in ["crates/model/src", "crates/server/src"] {
        rust_files(&root.join(dir), &mut files);
    }
    let mut by_hand = Vec::new();
    for p in &files {
        let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        let code = shipped_code(p);
        assert!(!code.contains("Engine::new("), "{rel} builds an engine with Engine::new: use EngineBuilder over a Pools");
        assert!(!code.contains("Pools::for_tests("), "{rel} uses the tests' pool in shipped code");
        if code.contains("Pools::hand_derived(") {
            by_hand.push(rel);
        }
    }
    by_hand.sort();
    let mut want: Vec<String> = HAND_DERIVED.iter().map(|s| s.to_string()).collect();
    want.sort();
    assert_eq!(
        by_hand, want,
        "the files that pass a hand-sized pool changed: a family moves to MemoryPlan::pools, or the list is reviewed"
    );
}
