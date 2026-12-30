//! `rexl3-quant` builds, answers `--help`, and in a GPU build links cuSOLVER and loads it.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).args(args).output().expect("run rexl3-quant")
}

#[test]
fn help_and_unknown_commands() {
    let out = run(&["--help"]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("info"));
    let out = run(&["nope"]);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(run(&[]).status.code(), Some(2));
}

#[test]
fn the_version_names_the_release_and_the_commit() {
    let out = run(&["--version"]);
    assert!(out.status.success());
    let line = String::from_utf8_lossy(&out.stdout).trim_end().to_string();
    let (version, commit) = line.strip_prefix("rexl3-quant ").and_then(|l| l.split_once(" commit=")).expect(&line);
    assert_eq!(version, env!("CARGO_PKG_VERSION"));
    let hex = commit.strip_suffix("-dirty").unwrap_or(commit);
    assert!(hex == "unknown" || hex.len() == 40 && hex.bytes().all(|b| b.is_ascii_hexdigit()), "{line}");
    assert_eq!(String::from_utf8_lossy(&run(&["info"]).stdout).lines().next(), Some(line.as_str()));
}

#[test]
fn info_reports_the_libraries_or_the_stub_build() {
    let out = run(&["info"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains(gb_quant::PACK_SUFFIX));
    if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
        return;
    }
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("cusolver "), "{stdout}");
}

#[test]
fn info_says_whether_this_build_fits_the_gpu() {
    let out = run(&["info"]);
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.starts_with("gpu")).unwrap_or_else(|| panic!("no gpu line:\n{text}"));
    match gb_cuda::rt::compute_capability() {
        None => assert_eq!(line, "gpu: none that CUDA can use"),
        Some((major, minor)) => {
            assert!(line.starts_with(&format!("gpu compute capability {major}.{minor}: this build is for ")), "{line}");
            let runs = gb_quant::arch::fit(gb_cuda::rt::versions().arch, (major, minor)) != gb_quant::arch::Fit::Foreign;
            assert_eq!(out.status.success(), runs, "{line}: {}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

/// Every command that opens the device names what is wrong with it, instead of a CUDA error number.
#[test]
fn a_command_that_needs_a_gpu_says_when_there_is_none_it_can_use() {
    let Err(why) = gb_quant::arch::usable() else {
        assert!(gb_quant::core::dev::Gpu::new(gb_quant::gpu::cublas::MathMode::Pedantic).is_ok());
        return;
    };
    let out = run(&["parity", "--dump", "d"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains(&why.to_string()), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn gpu_build_links_cusolver() {
    let Ok(out) = Command::new("readelf").arg("-d").arg(env!("CARGO_BIN_EXE_rexl3-quant")).output() else {
        return;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    if text.contains("libcudart") {
        assert!(text.contains("libcusolver"), "{text}");
    }
}

fn f32_part(name: &str, shape: Vec<usize>, v: &[f32]) -> gb_quant::pack::Part {
    gb_quant::pack::Part { name: name.into(), dtype: "F32", shape, bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
}

#[test]
fn a_tensor_without_calibration_rows_is_quantized_and_reported_as_uncalibrated() {
    if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rexl3-quant-cli-uncal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (out_f, in_f) = (128usize, 128usize);
    let w: Vec<f32> = (0..out_f * in_f).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.04).collect();
    let model = dir.join("model.safetensors");
    let hess = dir.join("h.safetensors");
    gb_quant::pack::write_safetensors(&model, &[f32_part("lin.weight", vec![out_f, in_f], &w)], None).unwrap();
    gb_quant::pack::write_safetensors(&hess, &[f32_part("H", vec![in_f, in_f], &vec![0f32; in_f * in_f])], None).unwrap();
    let out = dir.join("q.safetensors");
    let r = run(&[
        "tensor",
        "--model",
        model.to_str().unwrap(),
        "--key",
        "lin.weight",
        "--hessian",
        hess.to_str().unwrap(),
        "--count",
        "0",
        "--out",
        out.to_str().unwrap(),
        "--bits",
        "4",
    ]);
    let stdout = String::from_utf8_lossy(&r.stdout).to_string();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let v: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["uncalibrated"], "no calibration rows", "{stdout}");
    assert!(out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inventory_needs_a_model_and_names_a_missing_one() {
    let out = run(&["inventory"]);
    assert_eq!(out.status.code(), Some(2));
    let out = run(&["inventory", "--model", "/nonexistent-rexl3-inventory"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("/nonexistent-rexl3-inventory"));
}

/// A folder with a config and one shard: the config excerpt of the released model, so every tensor but one is missing.
#[test]
fn hy4_experts_checks_a_source_folder_against_its_config_without_a_device() {
    let d = std::env::temp_dir().join(format!("gbq-cli-hy4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let cfg = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/hy_v4_flash/config_excerpt.json");
    std::fs::copy(cfg, d.join("config.json")).unwrap();
    let part = gb_quant::pack::Part::f16("model.norm.weight".into(), vec![3072], &[0x3c00; 3072]);
    gb_quant::pack::write_safetensors(&d.join("model-00001-of-00001.safetensors"), &[part], None).unwrap();
    let dir = d.to_str().unwrap();
    let out = run(&["hy4-experts", "--model", dir, "--check-only"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "{stdout}");
    let v: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    // one tensor present with the wrong dtype (F16, the checkpoint stores BF16), the other 1,963 missing
    assert_eq!((v["tensors"].as_u64(), v["differences"].as_u64()), (Some(1), Some(1964)), "{stdout}");
    // without --check-only the layer arguments are required, and named
    let out = run(&["hy4-experts", "--model", dir]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--capture, --out and --layer"));
    assert_eq!(run(&["hy4-experts", "--cold", "maybe"]).status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn allocation_and_encode_check_their_arguments_before_any_work() {
    assert_eq!(run(&["allocation"]).status.code(), Some(2));
    assert_eq!(run(&["allocation", "--inventory", "i", "--widths", "expert=6", "--bogus"]).status.code(), Some(2));
    let out = run(&["allocation", "--inventory", "/nonexistent-rexl3-inv.json", "--widths", "expert=6", "--out", "/dev/null"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("/nonexistent-rexl3-inv.json"));
    assert_eq!(run(&["encode", "--model", "m"]).status.code(), Some(2));
    assert_eq!(
        run(&["encode", "--model", "m", "--inventory", "i", "--allocation", "a", "--out", "o", "--cold", "warm"]).status.code(),
        Some(2)
    );
    // without a capture every linear would be encoded without a statistic: the run must say so
    let out = run(&["encode", "--model", "m", "--inventory", "i", "--allocation", "a", "--out", "o"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--missing-statistic identity"));
    let out = run(&[
        "encode",
        "--model",
        "/nonexistent-rexl3-model",
        "--inventory",
        "i",
        "--allocation",
        "a",
        "--out",
        "o",
        "--capture",
        "c",
    ]);
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn pack_checks_its_arguments_before_any_work() {
    assert_eq!(run(&["pack"]).status.code(), Some(2));
    assert_eq!(run(&["pack", "--model", "m", "--layout", "l", "--parts", "p"]).status.code(), Some(2));
    assert_eq!(run(&["pack", "--model", "m", "--layout", "l", "--parts", "p", "--shard-gib", "0"]).status.code(), Some(2));
    let out = run(&["pack", "--model", "/nonexistent-rexl3-src", "--layout", "l", "--parts", "p", "--check-only"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("/nonexistent-rexl3-src"));
}

#[test]
fn decode_and_validate_check_their_arguments_before_any_work() {
    assert_eq!(run(&["decode"]).status.code(), Some(2));
    let out = run(&["decode", "--pack", "/nonexistent-rexl3-pack", "--out", "/tmp/x"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("/nonexistent-rexl3-pack"));
    assert_eq!(run(&["validate"]).status.code(), Some(2));
    // the quality is measured or its absence stated, never both and never silent
    let base = ["validate", "--pack", "p", "--serve", "s", "--out", "o"];
    let out = run(&base);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--no-kl"));
    let mut both = base.to_vec();
    both.extend(["--no-kl", "why", "--model", "m"]);
    assert_eq!(run(&both).status.code(), Some(2));
    let mut twice = base.to_vec();
    twice.extend(["--pack", "q"]);
    assert!(String::from_utf8_lossy(&run(&twice).stderr).contains("given twice"));
    let mut dev = base.to_vec();
    dev.extend(["--model", "m", "--inventory", "i", "--rows", "r", "--reference", "x", "--kl-device", "tpu"]);
    assert!(String::from_utf8_lossy(&run(&dev).stderr).contains("--kl-device is cuda or cpu"));
    let mut port = base.to_vec();
    port.extend(["--no-kl", "why", "--port", "80"]);
    assert_eq!(run(&port).status.code(), Some(2));
}

/// A release has the program in `bin/` and its Python helpers in `tools/generic_capture`: `validate` takes them from there in any folder,
/// and says that they are missing before it decodes a pack.
#[test]
fn validate_finds_the_kl_check_beside_the_program() {
    let top = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("quant-release-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&top);
    std::fs::create_dir_all(top.join("bin")).unwrap();
    let program = top.join("bin/rexl3-quant");
    std::fs::hard_link(env!("CARGO_BIN_EXE_rexl3-quant"), &program).unwrap();
    let validate = || {
        let mut c = Command::new(&program);
        c.current_dir("/")
            .args(["validate", "--pack", "/nonexistent-rexl3-pack", "--serve", "/nonexistent-rexl3-serve", "--out"])
            .arg(top.join("out"));
        let out = c.args(["--model", "m", "--inventory", "i", "--rows", "r", "--reference", "x"]).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let missing = validate();
    assert!(missing.contains("no KL check at tools/generic_capture/kl_check.py"), "{missing}");
    std::fs::create_dir_all(top.join("tools/generic_capture")).unwrap();
    std::fs::write(top.join("tools/generic_capture/kl_check.py"), "").unwrap();
    let found = validate();
    assert!(found.contains("/nonexistent-rexl3-") && !found.contains("KL check"), "{found}");
    std::fs::remove_dir_all(&top).unwrap();
}

#[test]
fn auto_refuses_incomplete_arguments_before_any_work_and_dry_run_prints_the_stages() {
    let base = std::env::temp_dir().join(format!("rexl3-auto-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("src")).unwrap();
    std::fs::write(base.join("src/config.json"), "{}").unwrap();
    let work = base.join("work");
    let (src, w) = (base.join("src"), work.to_string_lossy().into_owned());
    let src = src.to_string_lossy().into_owned();
    let refused = [
        (vec!["auto", "--work", &w, "--serve", "/x", "--calib-text", "a", "--heldout-text", "b"], "--model DIR"),
        (
            vec![
                "auto",
                "--model",
                &src,
                "--hf",
                "o/m",
                "--work",
                &w,
                "--serve",
                "/x",
                "--calib-text",
                "a",
                "--heldout-text",
                "b",
            ],
            "--model DIR",
        ),
        (vec!["auto", "--model", &src, "--work", &w, "--serve", "/x"], "calibration and held-out data"),
        (
            vec!["auto", "--model", &src, "--work", &w, "--serve", "/x", "--rows", "a", "--heldout", "b", "--cols", "8"],
            "rows files carry their own",
        ),
        (
            vec![
                "auto",
                "--model",
                &src,
                "--work",
                &w,
                "--serve",
                "/x",
                "--calib-text",
                "a",
                "--heldout-text",
                "b",
                "--widths",
                "expert=x",
            ],
            "expert",
        ),
        (
            vec![
                "auto",
                "--model",
                &src,
                "--work",
                &w,
                "--serve",
                "/x",
                "--calib-text",
                "a",
                "--heldout-text",
                "b",
                "--no-kl",
                "r",
                "--kl-device",
                "cpu",
            ],
            "exclude",
        ),
        (
            vec![
                "auto",
                "--model",
                &src,
                "--work",
                &w,
                "--serve",
                "/x",
                "--calib-text",
                "a",
                "--heldout-text",
                "b",
                "--revision",
                "r",
            ],
            "--revision goes with --hf",
        ),
        (
            vec!["auto", "--model", &src, "--work", &w, "--serve", "/x", "--calib-text", "a", "--heldout-text", "b", "--frob"],
            "unknown argument --frob",
        ),
    ];
    for (args, says) in refused {
        let out = run(&args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains(says), "{args:?}: {err}");
    }
    // a pack name is one folder name under WORK/packs
    for name in ["", ".", "..", "../up", "a/b", "/abs", "a\\b"] {
        let args =
            ["auto", "--model", &src, "--work", &w, "--serve", "/x", "--calib-text", "a", "--heldout-text", "b", "--name", name];
        let out = run(&args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{name:?}: {err}");
        assert!(err.contains("is not a folder name"), "{name:?}: {err}");
    }
    assert!(!work.exists(), "nothing is written before the arguments are complete");
    let ok = ["auto", "--model", &src, "--work", &w, "--serve", "/x", "--calib-text", "a", "--heldout-text", "b"];
    let out = run(&[&ok[..], &["--dry-run"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    for stage in
        ["inventory", "layout", "capabilities", "rows", "capture", "allocation", "encode", "pack-check", "pack", "validate"]
    {
        assert!(err.contains(&format!(" {stage} ")), "{stage}: {err}");
    }
    assert!(err.contains(gb_quant::auto::DEFAULT_WIDTHS), "the preset widths are the default: {err}");
    assert!(!work.exists(), "a dry run writes nothing");
    let out = Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).args(ok).stdin(std::process::Stdio::null()).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("AUTO_CONFIRMATION_REQUIRED"));
    assert!(!work.exists());
    if let Err(why) = gb_quant::arch::usable() {
        let out = run(&[&ok[..], &["--yes"]].concat());
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stderr).contains(&why.to_string()), "{}", String::from_utf8_lossy(&out.stderr));
        assert!(!work.exists(), "a host that cannot run it writes nothing");
    }
    let _ = std::fs::remove_dir_all(&base);
}
