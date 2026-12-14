//! The helpers of the crate's build script (`build.rs`), which `cargo test` does not otherwise compile: how many nvcc
//! processes run at once, the bounded pool that runs them, and the host-only flag filter. Also the per-arch golden selection that
//! reads the arch the build script exports (`common::golden`): this target has no `gb_no_cuda` gate, so the stub build runs it too.

#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;
mod common;

use build_script::{
    fold_kernel_source, host_flags, initial_kernel_hash, invalidate_stamp_before_compile, kernel_build_stamp,
    kernel_object_is_fresh, nvcc_jobs, rerun_env, run_bounded, NVCC_FLAGS,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

#[test]
fn nvcc_jobs_follows_cargo_jobs() {
    assert_eq!(nvcc_jobs(Some("6")), 6);
    assert_eq!(nvcc_jobs(Some(" 1 ")), 1);
}

#[test]
fn nvcc_jobs_falls_back_to_the_cpu_count() {
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    for v in [None, Some("0"), Some("lots"), Some("")] {
        assert_eq!(nvcc_jobs(v), cpus, "{v:?}");
    }
}

/// Runs `n` tasks of 20 ms on `jobs` slots; returns the peak number running at once and how often each index ran.
fn peak(jobs: usize, n: usize) -> (usize, Vec<usize>) {
    let running = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let ran = Mutex::new(vec![0; n]);
    let failed = run_bounded(jobs, n, |i| {
        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        ran.lock().unwrap()[i] += 1;
        running.fetch_sub(1, Ordering::SeqCst);
        true
    });
    assert!(failed.is_empty());
    (peak.into_inner(), ran.into_inner().unwrap())
}

#[test]
fn the_pool_never_runs_more_than_jobs_at_once_and_runs_each_task_once() {
    for (jobs, n) in [(1, 5), (3, 12), (4, 73), (16, 5)] {
        let (p, ran) = peak(jobs, n);
        assert!(p <= jobs, "jobs {jobs}: {p} ran at once");
        assert_eq!(ran, vec![1; n], "jobs {jobs}");
    }
    // the slots are actually used: 12 tasks of 20 ms on 3 slots overlap
    assert!(peak(3, 12).0 >= 2);
}

#[test]
fn a_failure_is_reported_and_stops_new_tasks() {
    let started = AtomicUsize::new(0);
    let failed = run_bounded(1, 10, |i| {
        started.fetch_add(1, Ordering::SeqCst);
        i != 3
    });
    assert_eq!(failed, vec![3]);
    assert_eq!(started.into_inner(), 4, "nothing starts after the failing task on one slot");
    assert!(run_bounded(4, 0, |_| false).is_empty());
}

fn v(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

#[test]
fn aarch64_keeps_every_kernel_flag() {
    let f = v("-Xcompiler -mno-outline-atomics --fmad=false");
    assert_eq!(host_flags(f.clone(), "aarch64"), f);
}

#[test]
fn another_arch_drops_only_the_aarch64_only_pair() {
    let f = v("--fmad=false -Xcompiler -mno-outline-atomics -Xcompiler -fPIC --expt-relaxed-constexpr");
    assert_eq!(host_flags(f, "x86_64"), v("--fmad=false -Xcompiler -fPIC --expt-relaxed-constexpr"));
    // a bare option (not a host-compiler option) and a trailing -Xcompiler are left alone
    let odd = v("-mno-outline-atomics -Xcompiler");
    assert_eq!(host_flags(odd.clone(), "x86_64"), odd);
}

#[test]
fn the_roce_shim_keeps_its_flag_on_aarch64_only() {
    // the kernel file that asks for the AArch64-only host option
    let first = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/csrc/roce_shim.cu")).unwrap();
    let flags = v(first.lines().next().unwrap().strip_prefix("// gb-nvcc:").unwrap());
    let has = |f: &[String]| f.iter().any(|x| x == "-mno-outline-atomics");
    assert!(has(&flags));
    assert_eq!(host_flags(flags.clone(), "aarch64"), flags);
    assert!(!has(&host_flags(flags, "x86_64")));
}

#[test]
fn kernel_hash_excludes_nvcc_version_but_the_build_stamp_includes_it() {
    let base = initial_kernel_hash("sm_121", NVCC_FLAGS);
    assert_eq!(base, initial_kernel_hash("sm_121", NVCC_FLAGS));
    assert_ne!(base, initial_kernel_hash("sm_120", NVCC_FLAGS));
    assert_ne!(base, initial_kernel_hash("sm_121", &["-c", "-O2"]));

    let stamp = kernel_build_stamp("sm_121", NVCC_FLAGS, "13.0.88", base);
    assert!(stamp.contains("arch=sm_121\n"));
    assert!(stamp.contains(&format!("nvcc_flags={}\n", NVCC_FLAGS.join(" "))));
    assert!(stamp.contains("nvcc_version=13.0.88\n"));
    assert!(stamp.contains(&format!("kernel_hash={base:016x}\n")));
    assert_ne!(stamp, kernel_build_stamp("sm_120", NVCC_FLAGS, "13.0.88", base));
    assert_ne!(stamp, kernel_build_stamp("sm_121", NVCC_FLAGS, "13.0.89", base));
}

#[test]
fn changed_identity_is_stale_and_an_aborted_arch_switch_leaves_no_stamp() {
    let d = std::env::temp_dir().join(format!("rexl3-kernel-stamp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let src = d.join("kernel.cu");
    let obj = d.join("kernel.o");
    let stamp_path = d.join("rexl3-kernel-build.stamp");
    std::fs::write(&src, "kernel").unwrap();
    std::fs::write(&obj, "sm_121").unwrap();
    let old = SystemTime::now() - Duration::from_secs(60);
    let times = std::fs::FileTimes::new().set_modified(old);
    std::fs::File::options().write(true).open(&src).unwrap().set_times(times).unwrap();

    let hash = initial_kernel_hash("sm_121", NVCC_FLAGS);
    let stamp_121 = kernel_build_stamp("sm_121", NVCC_FLAGS, "13.0.88", hash);
    let stamp_120 = kernel_build_stamp("sm_120", NVCC_FLAGS, "13.0.88", hash);
    std::fs::write(&stamp_path, &stamp_121).unwrap();
    assert!(kernel_object_is_fresh(&src, &obj, None, false));

    // The object is newer than its source, but an arch change still forces compilation.
    let identity_changed = std::fs::read_to_string(&stamp_path).unwrap() != stamp_120;
    assert!(identity_changed);
    assert!(!kernel_object_is_fresh(&src, &obj, None, identity_changed));

    // Simulate compiling one sm_120 object, then aborting before the other objects/archive complete.
    invalidate_stamp_before_compile(&stamp_path, true);
    assert!(!stamp_path.exists(), "the old identity must be gone before the first object is written");
    std::fs::write(&obj, "sm_120").unwrap();
    assert!(!stamp_path.exists(), "a failed build must not commit a new identity");

    // Switching back cannot trust the mixed object directory: the missing stamp makes everything stale.
    let identity_changed = std::fs::read_to_string(&stamp_path).ok().as_deref() != Some(stamp_121.as_str());
    assert!(identity_changed);
    assert!(!kernel_object_is_fresh(&src, &obj, None, identity_changed));
    let _ = std::fs::remove_dir_all(&d);
}

/// The kernel hash of a `csrc/` holding `files`, as the build script folds it (sorted by name).
fn hash_of(files: &[(&str, &str)]) -> u64 {
    let mut hash = initial_kernel_hash("sm_121", NVCC_FLAGS);
    let mut files = files.to_vec();
    files.sort();
    for (name, text) in files {
        fold_kernel_source(&mut hash, name, text.as_bytes());
    }
    hash
}

/// REXL3/REXL3#141: `attention_kv2.cu` is one `#include "attention.cu"`. Its object is compared with its own source and
/// the newest header only, so what makes it stale when `attention.cu` changes is the build identity.
#[test]
fn a_changed_included_kernel_source_makes_the_including_object_stale() {
    let d = std::env::temp_dir().join(format!("rexl3-kernel-include-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let includer = d.join("attention_kv2.cu");
    let object = d.join("attention_kv2.o");
    std::fs::write(&includer, "#include \"attention.cu\"\n").unwrap();
    std::fs::write(&object, "object").unwrap();
    let old = SystemTime::now() - Duration::from_secs(60);
    let times = std::fs::FileTimes::new().set_modified(old);
    std::fs::File::options().write(true).open(&includer).unwrap().set_times(times).unwrap();

    let includer_text = "#include \"attention.cu\"\n";
    let before = hash_of(&[("attention.cu", "kernel v1"), ("attention_kv2.cu", includer_text), ("common.cuh", "h")]);
    let after = hash_of(&[("attention.cu", "kernel v2"), ("attention_kv2.cu", includer_text), ("common.cuh", "h")]);
    assert_ne!(before, after, "the included file's bytes are part of the kernel hash");
    let stamp = |hash| kernel_build_stamp("sm_121", NVCC_FLAGS, "13.0.88", hash);

    // nothing changed: the object, newer than its own source, is reused
    assert!(kernel_object_is_fresh(&includer, &object, None, false));
    // only `attention.cu` changed: the includer's own source is still older than its object, and it is stale all the same
    let identity_changed = stamp(before) != stamp(after);
    assert!(identity_changed);
    assert!(!kernel_object_is_fresh(&includer, &object, None, identity_changed));
    // a renamed file with the same bytes is a different identity too
    assert_ne!(before, hash_of(&[("attention2.cu", "kernel v1"), ("attention_kv2.cu", includer_text), ("common.cuh", "h")]));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn every_variable_the_script_reads_reruns_it() {
    let vars = rerun_env();
    for v in ["REXL3_CUDA_ARCH", "GB_CUDA_ARCH", "REXL3_NO_CUDA", "GB_NO_CUDA", "CUDA_HOME", "CUDA_PATH"] {
        assert!(vars.iter().any(|x| x == v), "{v} is read by the build script and must rerun it");
    }
    assert_eq!(vars.len(), 6, "{vars:?}");
}

// ---------------------------------------------------------------------------------------------------- per-arch golden selection
// `common::golden`: which file and which pin a built arch reads, and the named failure when an arch has none. CPU only; this target
// has no `gb_no_cuda` gate, so the stub build (CI) runs these too.

#[test]
fn golden_select_the_reference_arch_reads_the_historical_files_unchanged() {
    let root = common::repo_root();
    assert_eq!(common::golden::REFERENCE_ARCH, "sm_121");
    for name in ["golden_mla.txt", "golden_kda.txt"] {
        let path = common::golden::file_for(&root, "sm_121", name);
        assert_eq!(path, root.join("testdata/gpu").join(name));
        let (read_path, text) = common::golden::read_for(&root, "sm_121", name).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(read_path, path);
        assert_eq!(text.as_bytes(), std::fs::read(&path).unwrap().as_slice());
        assert!(!text.is_empty(), "{name} is empty");
    }
}

#[test]
fn golden_select_another_arch_reads_its_own_folder() {
    let root = common::repo_root();
    assert_eq!(common::golden::file_for(&root, "sm_86", "golden_mla.txt"), root.join("testdata/gpu/sm_86/golden_mla.txt"));
}

#[test]
fn golden_select_an_arch_without_a_golden_file_fails_by_name() {
    let root = common::repo_root();
    let err = common::golden::read_for(&root, "sm_0", "golden_mla.txt").unwrap_err();
    assert!(err.starts_with("no committed golden for sm_0: "), "{err}");
    assert!(err.contains("testdata/gpu/sm_0/golden_mla.txt"), "{err}");
}

#[test]
fn golden_select_an_arch_without_a_pin_fails_by_name() {
    let table: &[(&str, u64)] = &[("sm_121", 7)];
    assert_eq!(common::golden::pin_for(table, "sm_121", "x"), Ok(7));
    let err = common::golden::pin_for(table, "sm_86", "the x hash").unwrap_err();
    assert!(err.starts_with("no committed golden for sm_86: the x hash"), "{err}");
}

#[test]
fn golden_select_the_built_arch_is_the_build_scripts() {
    // `crates/cuda/build.rs` exports the arch it compiled for, `none` in a stub build.
    let arch = common::golden::built_arch();
    assert!(arch == "none" || arch.starts_with("sm_"), "{arch}");
}
