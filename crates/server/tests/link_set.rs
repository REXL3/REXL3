//! The serving binary's dynamic link set: `rexl3-serve` needs exactly the libraries pinned here, and never cuSOLVER
//! (which only the quantizer, `rexl3-quant` in crates/quant, links). A stub build (no CUDA) links no CUDA library at
//! all; it is checked for cuSOLVER only.
//!
//! Whether the binary is a CUDA build is read from the binary itself (it links libcudart), not from the host
//! architecture: a CUDA build on x86_64 is checked against its own pinned list, and a CUDA build on an architecture
//! with no pinned list fails by name instead of being taken for a stub build.

use std::process::Command;

/// `readelf -d` NEEDED entries of a GPU build, in link order, before the dynamic loader.
const GPU_NEEDED_BEFORE_LOADER: &[&str] =
    &["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13", "libstdc++.so.6", "libgcc_s.so.1", "libm.so.6", "libc.so.6"];

/// The dynamic loader soname a GPU build links last, per target architecture. aarch64 is the GB10's (measured on every
/// GB10 receipt run); x86_64 is the RTX 3090 discovery run's (`readelf -d` of an sm_86 build, 2026-11-27).
const GPU_LOADERS: &[(&str, &str)] = &[("aarch64", "ld-linux-aarch64.so.1"), ("x86_64", "ld-linux-x86-64.so.2")];

/// The pinned NEEDED list of a GPU build for `arch`, or `None` when no list is pinned for it.
fn gpu_needed(arch: &str) -> Option<Vec<&'static str>> {
    let loader = GPU_LOADERS.iter().find(|(a, _)| *a == arch)?.1;
    let mut v = GPU_NEEDED_BEFORE_LOADER.to_vec();
    v.push(loader);
    Some(v)
}

/// Checks one binary's NEEDED list; `arch` is the target architecture it was built for.
fn check_link_set(libs: &[String], arch: &str) -> Result<(), String> {
    if libs.iter().any(|l| l.contains("cusolver")) {
        return Err(format!("rexl3-serve links cuSOLVER: {libs:?}"));
    }
    let cuda_build = libs.iter().any(|l| l.starts_with("libcudart"));
    if cuda_build {
        let Some(want) = gpu_needed(arch) else {
            return Err(format!("no pinned GPU link set for target arch {arch}: add one to GPU_LOADERS ({libs:?})"));
        };
        if libs != want.as_slice() {
            return Err(format!("rexl3-serve's link set changed on {arch}: {libs:?}, pinned {want:?}"));
        }
    } else if libs.iter().any(|l| l.contains("cublas") || l.contains("cudart")) {
        return Err(format!("stub build links CUDA: {libs:?}"));
    }
    Ok(())
}

fn needed(path: &str) -> Option<Vec<String>> {
    let out = Command::new("readelf").arg("-d").arg(path).output().ok()?;
    assert!(out.status.success(), "readelf -d {path}: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).expect("readelf output");
    Some(
        text.lines()
            .filter(|l| l.contains("(NEEDED)"))
            .filter_map(|l| l.split('[').nth(1).and_then(|s| s.split(']').next()).map(str::to_string))
            .collect(),
    )
}

#[test]
fn rexl3_serve_links_the_pinned_libraries_and_never_cusolver() {
    let Some(libs) = needed(env!("CARGO_BIN_EXE_rexl3-serve")) else {
        eprintln!("readelf not found: link set not checked");
        return;
    };
    if let Err(e) = check_link_set(&libs, std::env::consts::ARCH) {
        panic!("{e}");
    }
}

fn owned(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn a_cuda_build_is_told_by_libcudart_not_by_the_host_arch() {
    // The x86_64 list as the RTX 3090 discovery run read it from an sm_86 build.
    let x86 = owned(&[
        "libcudart.so.13",
        "libcublas.so.13",
        "libcublasLt.so.13",
        "libstdc++.so.6",
        "libgcc_s.so.1",
        "libm.so.6",
        "libc.so.6",
        "ld-linux-x86-64.so.2",
    ]);
    assert_eq!(check_link_set(&x86, "x86_64"), Ok(()));
    let arm = owned(&[
        "libcudart.so.13",
        "libcublas.so.13",
        "libcublasLt.so.13",
        "libstdc++.so.6",
        "libgcc_s.so.1",
        "libm.so.6",
        "libc.so.6",
        "ld-linux-aarch64.so.1",
    ]);
    assert_eq!(check_link_set(&arm, "aarch64"), Ok(()));
    // The other arch's list is a change, not a pass.
    assert!(check_link_set(&x86, "aarch64").unwrap_err().contains("link set changed on aarch64"));
}

#[test]
fn a_cuda_build_on_an_arch_with_no_pinned_list_fails_by_name() {
    let libs = owned(&["libcudart.so.13", "libcublas.so.13", "libc.so.6", "ld-linux-riscv64-lp64d.so.1"]);
    let e = check_link_set(&libs, "riscv64").unwrap_err();
    assert!(e.contains("no pinned GPU link set for target arch riscv64"), "{e}");
}

#[test]
fn a_stub_build_must_link_no_cuda_and_nobody_links_cusolver() {
    assert_eq!(check_link_set(&owned(&["libstdc++.so.6", "libc.so.6", "ld-linux-x86-64.so.2"]), "x86_64"), Ok(()));
    assert!(check_link_set(&owned(&["libcublas.so.13", "libc.so.6"]), "x86_64").unwrap_err().contains("stub build links CUDA"));
    let with_cusolver = owned(&["libcudart.so.13", "libcusolver.so.12", "libc.so.6"]);
    assert!(check_link_set(&with_cusolver, "aarch64").unwrap_err().contains("cuSOLVER"));
}
