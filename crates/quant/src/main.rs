//! `rexl3-quant COMMAND [OPTIONS]`
//!
//! cuBLAS runs in pedantic math (no TF32, the prescribed fp32 precision in every phase); `--default-math` selects
//! CUBLAS_DEFAULT_MATH, which PyTorch uses with TF32 off (the same bits on the measured sets).
//!
//! Commands:
//! - `info`: the version and commit of this build, the CUDA device, whether this build's kernels fit it, and the cuBLAS / cuSOLVER versions this build loads.
//!   Fails on a GPU that cannot run them, like every command that uses the GPU.
//! - `parity --dump DIR [--energy-order] [--refit-guard] [--stages] [--limit N] [--workers N] [--default-math] [--out FILE]`: quantize
//!   every tensor of an oracle dump and compare the stored outputs bit for bit (exit 1 on any difference).
//! - `bench --dump DIR [same options]`: the same run, reporting the stage times against the dump's.
//! - `tensor --model PATH --key NAME --hessian FILE --count N --out FILE [--bits K] [--seed S] [--parity]
//!   [--refit-guard] [--default-math]`: quantize one linear weight (`[out, in]`, F32 / F16 / BF16) of a safetensors file
//!   or folder with its input Hessian sum (`H`, F32 `[in, in]`, summed over N rows); writes `NAME.suh`, `.svh`,
//!   `.trellis` and `.mul1` (NAME without a trailing `.weight`) to FILE and prints a JSON summary.
//! - `capture --model DIR --rows FILE --out DIR [--layers N] [--cal-rows N] [--cal-cols N] [--batch-rows N] [--bits K]
//!   [--capture-gemm wide|batched] [--oracle DIR] [--default-math]`: the teacher's capture of the first N decoder
//!   layers, each against the quantized prefix (layers before it quantized at K bits); writes
//!   `m<module>/hessians.safetensors` and `capture.json` per layer and, with an oracle directory, compares H, row and
//!   routing counts and the stream entering each layer bit for bit (exit 1 on any difference). `capture.json` names the
//!   linears that read each qmap (`readers`), `prefix: quantized` and `route: rust` (`capture_folder`).
//! - `inventory --model DIR [--out FILE]`: the checkpoint's quantization inventory from `config.json` and the safetensors
//!   headers alone, no engine and no family code (`inventory`): units, stored and unassigned tensors, as JSON.
//! - `hy4-experts --model DIR --capture DIR --layer N --out DIR [--bits K] [--seed S] [--floor ROWS] [--cold refuse|pooled]
//!   [--experts-per-file N] [--revision REV] [--check-only] [--default-math]`: the routed experts of one MoE layer of a
//!   Hy4 flash checkpoint (`gb_quant::hy_v4_flash`). DIR holds `config.json` and the shards; the capture folder holds
//!   the layer's input statistics. Writes the layer's pack files and `layers-NN-experts.json`. `--check-only` compares
//!   the shards' tensor names, dtypes and shapes with what the config implies and stops (no capture, no GPU).
//! - `hy4-dfly2-b6 --model DIR --out DIR [--experts-bits K] [--backbone-bits K] [--seed S] [--experts-per-file N]
//!   [--revision REV] [--check-only] [--default-math]`: the Hy4-flash-DFly2-B6 drafter (`gb_quant::hy_v4_flash::dfly2_b6`).
//!   Encodes its routed-expert and backbone linears under the identity statistic, keeps the rest as stored, and writes the
//!   pack with its summary. `--check-only` compares the headers with the config (no GPU). `--verify DIR` reads a written
//!   pack back and decodes every group (no GPU).
//! - `allocation --inventory FILE --widths ROLE=BITS,... --out FILE`: an allocation (`alloc`) giving every linear of a role
//!   the role's width and keeping the rest, in the recipe format the allocation stage writes.
//! - `encode --model DIR --inventory FILE --allocation FILE --out DIR [--capture DIR] [--seed S] [--floor ROWS]
//!   [--cold refuse|pooled|shrink] [--missing-statistic refuse|identity] [--sigma-reg R] [--refit-guard] [--limit N]
//!   [--default-math]`: every linear the
//!   allocation gives a width, into a resumable parts store (`encode_model`); prints the run's summary.
//! - `pack --model DIR --layout FILE --parts DIR --out DIR --name NAME [--shard-gib N] [--check-only]`: the pack of an
//!   encode's parts store in the family's layout (`rexl3-serve --pack-layout --model DIR`), named NAME`-SAGE-REXL3` under
//!   OUT (`pack_model`); `--check-only` checks that every declared tensor can be written and writes nothing.
//! - `decode --pack DIR --out DIR [--inventory FILE] [--file-gib N]`: every EXL3 linear of a pack back to BF16 `[out, in]`
//!   at its source widths, keyed by linear key: the KL check's `--replace` input (`validate`).
//! - `validate --pack DIR --serve BIN --out DIR [--draft DIR] (--model SRC --inventory FILE --rows FILE --reference FILE
//!   [--kl-check PATH] [--python PY] [--kl-device cuda|cpu] | --no-kl REASON) [--port N] [--boot-budget SECS] [--node NAME]`: the KL check, a
//!   serving smoke, and the local validation receipt beside the pack and the local plan in OUT (`validate`).
//! - `auto (--model DIR | --hf ID [--revision REV]) --work DIR --serve BIN (--calib-text FILE --heldout-text FILE | --rows FILE
//!   --heldout FILE) [...]`: the guided pipeline (`auto`), from a checkpoint to a validated pack and, with `--launcher BUNDLE`,
//!   one the launcher serves. Each stage is one of the commands here or of the serving binary, run with progress, disk and
//!   memory checks, and a record per stage, so a rerun continues where it stopped. `--dry-run` prints the stages and stops.
//! - `capture-merge --out DIR SHARD...`: shards of one capture over disjoint batch ranges joined into one capture folder,
//!   with the bits of a single capture over every batch (`capture_folder::merge`).
//! - `capture-compare A B [--max-rel R]`: each linear's H in capture A against B, matched by linear key; exit 1 when any
//!   relative Frobenius distance exceeds R (default: report only).
//!
//! Advanced tier (CPU; each has `--help`, `--dry-run`, a resumable `stage.json` and a `receipt.json`; exit 4 = refused):
//! - `check`: the pinned source config against the Hub head, naming keys that change numerics.
//! - `stats`: which statistic each quantized group needs, whether the capture holds it, and which step records it.
//! - `floor`: the reference noise floor on the user's rows (two precisions and a repeat), per kind of row.
//! - `scan`: KL attribution of a pack's loss by substituted group, as a multiple of the floor, with intervals.
//! - `eval`: a pack's quick validation against saved reference logits; a drafter's acceptance against its source.
//! - `allocate`, `plan`, `recipe`, `presets`, `refine`: run by the advanced module (`rexl3-sage`) when it is built.

use std::process::ExitCode;

const USAGE: &str = "usage: rexl3-quant COMMAND [OPTIONS]\n\ncommands:\n  info    print the version, the device and the library versions\n  parity  --dump DIR [--energy-order] [--refit-guard] [--stages] [--limit N] [--workers N] [--default-math] [--out FILE]\n  bench   --dump DIR [same options]\n  tensor  --model PATH --key NAME --hessian FILE --count N --out FILE [--bits K] [--seed S] [--parity] [--refit-guard] [--default-math]\n  capture --model DIR --rows FILE --out DIR [--layers N] [--cal-rows N] [--cal-cols N] [--batch-rows N] [--bits K] [--capture-gemm wide|batched] [--oracle DIR] [--default-math]\n  hy4-experts --model DIR --capture DIR --layer N --out DIR [--bits K] [--seed S] [--floor ROWS] [--cold refuse|pooled] [--experts-per-file N] [--revision REV] [--check-only] [--default-math]\n  hy4-dfly2-b6 --model DIR --out DIR [--experts-bits K] [--backbone-bits K] [--seed S] [--experts-per-file N] [--revision REV] [--check-only] [--default-math]\n  hy4-dfly2-b6 --verify DIR\n  inventory --model DIR [--out FILE]\n  allocation --inventory FILE --widths ROLE=BITS,... --out FILE\n  encode  --model DIR --inventory FILE --allocation FILE --out DIR [--capture DIR] [--seed S] [--floor ROWS] [--cold refuse|pooled|shrink] [--missing-statistic refuse|identity] [--sigma-reg R] [--refit-guard] [--limit N] [--default-math]\n  pack    --model DIR --layout FILE --parts DIR --out DIR --name NAME [--shard-gib N] [--check-only]\n  decode  --pack DIR --out DIR [--inventory FILE] [--file-gib N]\n  validate --pack DIR --serve BIN --out DIR [--draft DIR] (--model SRC --inventory FILE --rows FILE --reference FILE [--kl-check PATH] [--python PY] [--kl-device cuda|cpu] | --no-kl REASON) [--port N] [--boot-budget SECS] [--node NAME]\n  auto    (--model DIR | --hf ID [--revision REV]) --work DIR --serve BIN (--calib-text FILE --heldout-text FILE | --rows FILE --heldout FILE) [--name NAME] [--widths ROLE=BITS,...] [--capture-route auto|rust|generic] [--missing-statistic identity|refuse] [--python PY] [--tools DIR] [--kl-device cpu|cuda | --no-kl REASON] [--launcher BUNDLE] [--calib-rows N] [--heldout-rows N] [--cols N] [--port N] [--hf-bin PATH] [--yes] [--dry-run]\n  capture-merge --out DIR SHARD...\n  capture-compare A B [--max-rel R]\n  muse-logits --model DIR --rows FILE --out FILE [--rows-n N]\n  hess    --rows FILE --k N --out FILE [--chunk ROWS=4096] [--name H]\n  splice  --base PACK --out PACK_COPY --parts FILE... [--manifest OUT.json] [--hardlink-untouched]\n  audit   --a PACK --b PACK [--out FILE]\n\nadvanced tier (each with --help):\n  check   --model DIR (--head-config FILE | --hub REPO) [--capture DIR] [--accept-drift]\n  stats   --model DIR --capture DIR... [--recipe GROUP=BITS,...] [--cold refuse|pooled]\n  floor   --rows FILE --reference DIR --second DIR --repeat DIR --family NAME --out DIR [--table FILE]\n  scan    --rows FILE --configs FILE --out DIR --backend files|python|served|host|tiny ...\n  eval    --rows FILE --reference DIR --pack-logits DIR --out DIR [--floor-table FILE] | --role drafter ...\n  allocate, plan, recipe, presets, refine   (the advanced module, rexl3-sage)\n";

fn usage(msg: &str) -> ExitCode {
    eprintln!("error: {msg}\n{USAGE}");
    ExitCode::from(2)
}

fn info() -> ExitCode {
    let v = gb_cuda::rt::versions();
    println!("{}", gb_quant::VERSION_LINE);
    println!("pack suffix: {}", gb_quant::PACK_SUFFIX);
    let s = |o: &Option<String>| o.clone().unwrap_or_else(|| "unavailable".into());
    println!("cuda runtime {} driver {} kernels {} {}", s(&v.cudart), s(&v.driver), v.arch, v.kernel_hash);
    match gb_cuda::rt::compute_capability() {
        Some(cc) => println!("{}", gb_quant::arch::describe(v.arch, cc)),
        None => println!("gpu: none that CUDA can use"),
    }
    match gb_quant::gpu::versions() {
        Ok(l) => {
            println!("cublas {}", l.cublas);
            println!("cusolver {}", l.cusolver);
            match gb_quant::arch::usable() {
                Err(e @ gb_quant::gpu::GpuError::OtherGpu { .. }) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
                _ => ExitCode::SUCCESS,
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_dump(bench: bool, args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let mut dump = None;
    let mut out = None;
    let mut cfg = gb_quant::bench::RunConfig {
        energy_order: false,
        refit_guard: false,
        limit: None,
        stages: false,
        workers: 1,
        mode: gb_quant::gpu::cublas::MathMode::Pedantic,
    };
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dump" => dump = args.next(),
            "--out" => out = args.next(),
            "--energy-order" => cfg.energy_order = true,
            "--refit-guard" => cfg.refit_guard = true,
            "--stages" => cfg.stages = true,
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            "--workers" => match args.next().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 1) {
                Some(v) => cfg.workers = v,
                None => return usage("--workers needs a positive number"),
            },
            "--limit" => match args.next().and_then(|v| v.parse().ok()) {
                Some(v) => cfg.limit = Some(v),
                None => return usage("--limit needs a number"),
            },
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let Some(dump) = dump else { return usage("--dump DIR is required") };
    cfg.mode = mode;
    let mut g = match gb_quant::core::dev::Gpu::new(mode) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let report = match gb_quant::bench::run(&mut g, std::path::Path::new(&dump), &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let text = serde_json::to_string_pretty(&report).unwrap_or_default();
    if let Some(p) = out {
        if let Err(e) = std::fs::write(&p, text + "\n") {
            eprintln!("error: {p}: {e}");
            return ExitCode::FAILURE;
        }
    }
    let s = &report["seconds"];
    println!(
        "tensors {} pass {} rust {:.2} s python {:.2} s",
        report["tensors"],
        report["pass"],
        s["rust"].as_f64().unwrap_or(0.0),
        s["python"].as_f64().unwrap_or(0.0)
    );
    if bench {
        for st in report["stages"].as_array().into_iter().flatten() {
            println!("  {:16} {:8.3} s", st[0].as_str().unwrap_or(""), st[1].as_f64().unwrap_or(0.0));
        }
        return ExitCode::SUCCESS;
    }
    if report["pass"].as_bool() == Some(true) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn tensor(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut model, mut key, mut hess, mut count, mut out) = (None, None, None, None, None);
    let (mut bits, mut seed, mut parity, mut guard) = (2.0f64, 0u64, false, false);
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--key" => key = args.next(),
            "--hessian" => hess = args.next(),
            "--out" => out = args.next(),
            "--count" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => count = Some(v),
                None => return usage("--count needs a row count"),
            },
            "--bits" => match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| gb_quant::core::bits_of(*v).is_some()) {
                Some(v) => bits = v,
                None => return usage("--bits needs a width the format stores (1-8, 1.5, 2.5, 3.5)"),
            },
            "--seed" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => seed = v,
                None => return usage("--seed needs a number"),
            },
            "--parity" => parity = true,
            "--refit-guard" => guard = true,
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let (Some(model), Some(key), Some(hess), Some(count), Some(out)) = (model, key, hess, count, out) else {
        return usage("tensor needs --model, --key, --hessian, --count and --out");
    };
    match run_tensor(&model, &key, &hess, count, &out, bits, seed, parity, guard, mode) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn pad_to(v: &[f32], rows: usize, cols: usize, rp: usize, cp: usize) -> Vec<f32> {
    let mut out = vec![0f32; rp * cp];
    for i in 0..rows {
        out[i * cp..i * cp + cols].copy_from_slice(&v[i * cols..i * cols + cols]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_tensor(
    model: &str,
    key: &str,
    hess: &str,
    count: u64,
    out: &str,
    bits: f64,
    seed: u64,
    parity: bool,
    guard: bool,
    mode: gb_quant::gpu::cublas::MathMode,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use gb_quant::core;
    let src = gb_quant::source::find(std::path::Path::new(model), key)?;
    let w = gb_quant::source::read(&src, key)?;
    if w.shape.len() != 2 {
        return Err(format!("{key}: shape {:?} is not a matrix", w.shape).into());
    }
    let (n0, k0) = (w.shape[0], w.shape[1]);
    let h = gb_quant::source::read(std::path::Path::new(hess), "H")?;
    if h.shape != [k0, k0] {
        return Err(format!("H is {:?}, the weight has {k0} inputs", h.shape).into());
    }
    let (k, n) = (k0.div_ceil(128) * 128, n0.div_ceil(128) * 128);
    // quantizer orientation: W = weight^T (k = in, n = out), zero-padded to multiples of 128
    let mut wt = vec![0f32; k0 * n0];
    for o in 0..n0 {
        for i in 0..k0 {
            wt[i * n0 + o] = w.data[o * k0 + i];
        }
    }
    let wt = pad_to(&wt, k0, n0, k, n);
    let hp = pad_to(&h.data, k0, k0, k, k);
    let mut opts = if parity { core::Options::parity(bits) } else { core::Options::new(bits) };
    opts.refit_guard = guard;
    let mut g = core::dev::Gpu::new(mode)?;
    let t0 = std::time::Instant::now();
    let prep = core::prepare(&g, Some(&hp), k, count, &core::signs(seed, 0, k), &opts)?;
    let r = core::quantize(
        &mut g,
        &prep,
        &core::Tensor { weight: &wt, k, n, out_sensitivity: None },
        &core::signs(seed, 1, n),
        &opts,
    )?;
    let secs = t0.elapsed().as_secs_f64();
    let b = opts.bits()?;
    // the stored parts are named after the linear (a trailing ".weight" dropped)
    let key = key.strip_suffix(".weight").unwrap_or(key);
    let parts = vec![
        gb_quant::pack::Part::f16(format!("{key}.suh"), vec![k], &r.suh),
        gb_quant::pack::Part::f16(format!("{key}.svh"), vec![n], &r.svh),
        gb_quant::pack::Part::i16(format!("{key}.trellis"), vec![k / 16, n / 16, b.tile_words()], &r.trellis),
        gb_quant::pack::Part::i32_scalar(format!("{key}.mul1"), core::MUL1_MARKER),
    ];
    gb_quant::pack::write_safetensors(std::path::Path::new(out), &parts, None)?;
    Ok(serde_json::json!({
        "key": key, "in": k0, "out": n0, "padded": [k, n], "bits": bits, "seed": seed, "energy_order": opts.energy_order,
        "refit_guard": guard, "refit_kept": r.refit_kept, "g": r.g, "proxy_err": r.proxy_err, "proxy_err_rounding": r.proxy_err_rounding,
        "out_scales": r.apply_out_scales, "seconds": secs, "uncalibrated": r.uncalibrated.as_ref().map(|u| u.to_string()),
        "stages": r.times.stages.iter().map(|(n, v)| serde_json::json!([n, v])).collect::<Vec<_>>(),
    }))
}

/// `inventory --model DIR [--out FILE]`: the checkpoint's units, stored and unassigned tensors as JSON (stdout or FILE), and a
/// one-line summary on stderr.
fn inventory(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut model, mut out) = (None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--out" => out = args.next(),
            other => return usage(&format!("inventory: unknown argument {other}")),
        }
    }
    let Some(model) = model else { return usage("inventory needs --model DIR") };
    let inv = match gb_quant::inventory::inventory(std::path::Path::new(&model)) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let text = serde_json::to_string_pretty(&inv.to_json()).expect("an inventory serializes");
    let linears: usize = inv.units.iter().map(|u| u.linears().len()).sum();
    eprintln!(
        "rexl3-quant inventory: {} tensors, {} units, {linears} linears ({:.2} B params to quantize), {} stored, {} unassigned",
        inv.tensors,
        inv.units.len(),
        inv.quantized_params as f64 / 1e9,
        inv.stored.len(),
        inv.unassigned.len()
    );
    match out {
        Some(path) => {
            if let Err(e) = std::fs::write(&path, text + "\n") {
                eprintln!("error: {path}: {e}");
                return ExitCode::from(1);
            }
        }
        None => println!("{text}"),
    }
    ExitCode::SUCCESS
}

fn read_inventory(path: &str) -> Result<(gb_quant::inventory::Inventory, String), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let inv: gb_quant::inventory::Inventory = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
    if inv.schema != gb_quant::inventory::SCHEMA {
        return Err(format!("{path}: schema {}, this build reads {}", inv.schema, gb_quant::inventory::SCHEMA));
    }
    use sha2::Digest;
    Ok((inv, format!("sha256:{:x}", sha2::Sha256::digest(&bytes))))
}

/// `allocation --inventory FILE --widths ROLE=BITS,... --out FILE`.
fn allocation(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut inv, mut widths, mut out) = (None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--inventory" => inv = args.next(),
            "--widths" => widths = args.next(),
            "--out" => out = args.next(),
            other => return usage(&format!("allocation: unknown argument {other}")),
        }
    }
    let (Some(inv), Some(widths), Some(out)) = (inv, widths, out) else {
        return usage("allocation needs --inventory, --widths and --out");
    };
    let run = || -> Result<String, String> {
        let (inv, _) = read_inventory(&inv)?;
        let a = gb_quant::alloc::Allocation::uniform(&inv, &gb_quant::alloc::parse_widths(&widths)?)?;
        std::fs::write(&out, a.to_text()).map_err(|e| format!("{out}: {e}"))?;
        let bits = a.choices.values().filter(|c| matches!(c, gb_quant::alloc::Choice::Bits(_))).count();
        Ok(format!("{{\"out\": {out:?}, \"linears\": {}, \"encoded\": {bits}, \"sha256\": {:?}}}", a.choices.len(), a.sha256()))
    };
    match run() {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

struct EncodeArgs {
    model: String,
    inv: String,
    alloc: String,
    cap: Option<String>,
    out: String,
    seed: u64,
    settings: gb_quant::encode_model::Settings,
    sigma_reg: f64,
    refit_guard: bool,
    mode: gb_quant::gpu::cublas::MathMode,
}

fn parse_encode_args(args: &mut dyn Iterator<Item = String>) -> Result<EncodeArgs, String> {
    use gb_quant::encode_model::{Cold, Missing, Settings};
    let (mut model, mut inv, mut alloc, mut cap, mut out) = (None, None, None, None, None);
    let mut seed = 0u64;
    let mut s = Settings::default();
    let defaults = gb_quant::core::Options::new(4.0);
    let (mut sigma_reg, mut refit_guard) = (defaults.sigma_reg, defaults.refit_guard);
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--inventory" => inv = args.next(),
            "--allocation" => alloc = args.next(),
            "--capture" => cap = args.next(),
            "--out" => out = args.next(),
            "--seed" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => seed = v,
                None => return Err("--seed needs a number".into()),
            },
            "--floor" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => s.floor = Some(v),
                None => return Err("--floor needs a row count".into()),
            },
            "--limit" => match args.next().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 1) {
                Some(v) => s.limit = Some(v),
                None => return Err("--limit needs a positive number".into()),
            },
            "--cold" => match args.next().as_deref() {
                Some("refuse") => s.cold = Cold::Refuse,
                Some("pooled") => s.cold = Cold::Pooled,
                Some("shrink") => s.cold = Cold::Shrink,
                _ => return Err("--cold is refuse, pooled or shrink".into()),
            },
            "--missing-statistic" => match args.next().as_deref() {
                Some("refuse") => s.missing = Missing::Refuse,
                Some("identity") => s.missing = Missing::Identity,
                _ => return Err("--missing-statistic is refuse or identity".into()),
            },
            "--sigma-reg" => match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0) {
                Some(v) => sigma_reg = v,
                None => return Err("--sigma-reg needs a finite, non-negative number".into()),
            },
            "--refit-guard" => refit_guard = true,
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            other => return Err(format!("encode: unknown argument {other}")),
        }
    }
    let (Some(model), Some(inv), Some(alloc), Some(out)) = (model, inv, alloc, out) else {
        return Err("encode needs --model, --inventory, --allocation and --out".into());
    };
    if cap.is_none() && s.missing == Missing::Refuse {
        return Err(
            "encode without --capture encodes every linear without a statistic: say so with --missing-statistic identity".into(),
        );
    }
    Ok(EncodeArgs { model, inv, alloc, cap, out, seed, settings: s, sigma_reg, refit_guard, mode })
}

/// `encode ...`: see the module docs.
fn encode(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let cfg = match parse_encode_args(args) {
        Ok(c) => c,
        Err(msg) => return usage(&msg),
    };
    let run = || -> Result<serde_json::Value, String> {
        let src = gb_quant::source::Source::open(std::path::Path::new(&cfg.model)).map_err(|e| format!("{}: {e}", cfg.model))?;
        let (inv, inv_sha) = read_inventory(&cfg.inv)?;
        let text = std::fs::read_to_string(&cfg.alloc).map_err(|e| format!("{}: {e}", cfg.alloc))?;
        let a = gb_quant::alloc::Allocation::parse(&text)?;
        let capture = cfg.cap.as_deref().map(std::path::Path::new);
        let p = gb_quant::encode_model::plan(&src, &inv, &inv_sha, &a, capture, &cfg.settings)?;
        let mut enc = gb_quant::encode_model::CoreEncoder {
            gpu: gb_quant::core::dev::Gpu::new(cfg.mode).map_err(|e| e.to_string())?,
            seed: cfg.seed,
            sigma_reg: cfg.sigma_reg,
            refit_guard: cfg.refit_guard,
        };
        let r = gb_quant::encode_model::run(&src, &p, capture, std::path::Path::new(&cfg.out), &cfg.settings, &mut enc)?;
        Ok(serde_json::json!({"out": cfg.out, "linears": p.tasks.len(), "encoded": r.encoded, "resumed": r.resumed,
                              "kept": r.kept, "remaining": r.remaining}))
    };
    match run() {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `pack ...`: see the module docs of `pack_model`.
fn pack(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut model, mut layout, mut parts, mut out, mut name) = (None, None, None, None, None);
    let (mut shard_bytes, mut check_only) = (gb_quant::pack_model::SHARD_BYTES, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--layout" => layout = args.next(),
            "--parts" => parts = args.next(),
            "--out" => out = args.next(),
            "--name" => name = args.next(),
            "--shard-gib" => match args.next().and_then(|v| v.parse::<u64>().ok()).filter(|v| *v >= 1) {
                Some(v) => shard_bytes = v << 30,
                None => return usage("--shard-gib needs a positive number of GiB"),
            },
            "--check-only" => check_only = true,
            other => return usage(&format!("pack: unknown argument {other}")),
        }
    }
    let (Some(model), Some(layout), Some(parts)) = (model, layout, parts) else {
        return usage("pack needs --model, --layout and --parts (and --out and --name unless --check-only)");
    };
    let (out, name) = match (out, name, check_only) {
        (Some(o), Some(n), _) => (o, n),
        (o, n, true) => (o.unwrap_or_default(), n.unwrap_or_default()),
        _ => return usage("pack needs --out DIR and --name NAME"),
    };
    let run = || -> Result<serde_json::Value, String> {
        let dir = std::path::Path::new(&model);
        let src = gb_quant::source::Source::open(dir).map_err(|e| format!("{model}: {e}"))?;
        let text = std::fs::read_to_string(&layout).map_err(|e| format!("{layout}: {e}"))?;
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{layout}: {e}"))?;
        let l = gb_quant::pack_model::Layout::parse(&v)?;
        let job = gb_quant::pack_model::Job {
            source: &src,
            source_dir: dir,
            layout: &l,
            parts: std::path::Path::new(&parts),
            out: std::path::Path::new(&out),
            name: &name,
            shard_bytes,
        };
        let c = gb_quant::pack_model::check(&job)?;
        if check_only {
            return Ok(
                serde_json::json!({"check": "pass", "family": l.family, "tensors": c.tensors, "linears": c.linears, "bytes": c.bytes}),
            );
        }
        let dir = gb_quant::pack_model::write(&job)?;
        Ok(
            serde_json::json!({"pack": dir.display().to_string(), "family": l.family, "tensors": c.tensors, "linears": c.linears, "bytes": c.bytes}),
        )
    };
    match run() {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `decode --pack DIR --out DIR [--inventory FILE] [--file-gib N]`: the pack's EXL3 linears back to BF16 `[out, in]`.
fn decode(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut pack, mut out, mut inv) = (None, None, None);
    let mut file_bytes = 4u64 << 30;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pack" => pack = args.next(),
            "--out" => out = args.next(),
            "--inventory" => inv = args.next(),
            "--file-gib" => match args.next().and_then(|v| v.parse::<u64>().ok()).filter(|v| *v >= 1) {
                Some(v) => file_bytes = v << 30,
                None => return usage("--file-gib needs a positive number of GiB"),
            },
            other => return usage(&format!("decode: unknown argument {other}")),
        }
    }
    let (Some(pack), Some(out)) = (pack, out) else { return usage("decode needs --pack and --out") };
    let run = || -> Result<serde_json::Value, String> {
        let shapes = match &inv {
            Some(i) => gb_quant::validate::source_shapes(std::path::Path::new(i))?,
            None => Default::default(),
        };
        let doc = gb_quant::validate::decode(
            std::path::Path::new(&pack),
            std::path::Path::new(&out),
            &|k| shapes.get(k).copied(),
            file_bytes,
        )?;
        Ok(serde_json::json!({"out": out, "linears": doc["linears"], "files": doc["files"].as_array().map(|a| a.len())}))
    };
    match run() {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The folder of the Python helpers that a release puts beside this program (`bin/rexl3-quant`, `tools/generic_capture`), if it is there.
fn helpers() -> Option<std::path::PathBuf> {
    let t = std::env::current_exe().ok()?.parent()?.join("../tools/generic_capture").canonicalize().ok()?;
    t.is_dir().then_some(t)
}

/// `validate --pack DIR --serve BIN --out DIR [--draft DIR] (--model SRC --inventory FILE --rows FILE --reference FILE
/// [--kl-check PATH] [--python PY] [--kl-device cuda|cpu] | --no-kl REASON) [--port N] [--boot-budget SECS] [--node NAME]`.
fn validate(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let mut f: std::collections::BTreeMap<&'static str, String> = Default::default();
    let (mut port, mut boot) = (8899u16, 1800u64);
    const KEYS: [&str; 13] = [
        "--pack",
        "--serve",
        "--out",
        "--draft",
        "--model",
        "--inventory",
        "--rows",
        "--reference",
        "--kl-check",
        "--python",
        "--no-kl",
        "--node",
        "--kl-device",
    ];
    while let Some(a) = args.next() {
        if let Some(k) = KEYS.iter().find(|k| **k == a) {
            match args.next() {
                Some(v) if !f.contains_key(k) => {
                    f.insert(k, v);
                }
                Some(_) => return usage(&format!("validate: {a} given twice")),
                None => return usage(&format!("validate: {a} needs a value")),
            }
            continue;
        }
        match a.as_str() {
            "--port" => match args.next().and_then(|v| v.parse::<u16>().ok()).filter(|v| *v >= 1024) {
                Some(v) => port = v,
                None => return usage("--port needs a port number of 1024 or more"),
            },
            "--boot-budget" => match args.next().and_then(|v| v.parse::<u64>().ok()).filter(|v| *v >= 1) {
                Some(v) => boot = v,
                None => return usage("--boot-budget needs a number of seconds"),
            },
            other => return usage(&format!("validate: unknown argument {other}")),
        }
    }
    let (Some(pack), Some(bin), Some(out)) = (f.get("--pack"), f.get("--serve"), f.get("--out")) else {
        return usage("validate needs --pack, --serve and --out");
    };
    let kl_keys = ["--model", "--inventory", "--rows", "--reference"];
    let given = kl_keys.iter().filter(|k| f.contains_key(*k)).count();
    if f.contains_key("--no-kl") && given > 0 {
        return usage("validate: --no-kl and the KL check's inputs exclude each other");
    }
    if !f.contains_key("--no-kl") && given != kl_keys.len() {
        return usage("validate: the KL check needs --model, --inventory, --rows and --reference (or --no-kl REASON)");
    }
    let p = |k: &str| f.get(k).map(std::path::PathBuf::from);
    let script =
        p("--kl-check").unwrap_or_else(|| helpers().unwrap_or_else(|| "tools/generic_capture".into()).join("kl_check.py"));
    let python = f.get("--python").cloned().unwrap_or_else(|| "python3".into());
    let device = f.get("--kl-device").cloned().unwrap_or_else(|| "cuda".into());
    if !matches!(device.as_str(), "cuda" | "cpu") {
        return usage("validate: --kl-device is cuda or cpu");
    }
    if given > 0 && !script.is_file() {
        eprintln!(
            "error: no KL check at {}: name it with --kl-check (tools/generic_capture/kl_check.py of the release)",
            script.display()
        );
        return ExitCode::FAILURE;
    }
    let (model, inv, rows, reference) = (p("--model"), p("--inventory"), p("--rows"), p("--reference"));
    let kl = match (&model, &inv, &rows, &reference) {
        (Some(m), Some(i), Some(r), Some(re)) => Some(gb_quant::validate::KlInputs {
            python: &python,
            script: &script,
            model: m,
            inventory: i,
            rows: r,
            reference: re,
            device: &device,
        }),
        _ => None,
    };
    let draft = p("--draft");
    let node = f.get("--node").cloned().unwrap_or_else(|| "this device".into());
    let v = gb_quant::validate::Validate {
        bin: std::path::Path::new(bin),
        pack: std::path::Path::new(pack),
        draft: draft.as_deref(),
        out: std::path::Path::new(out),
        kl,
        no_kl: f.get("--no-kl").map(String::as_str),
        port,
        boot_budget: std::time::Duration::from_secs(boot),
        request_timeout: std::time::Duration::from_secs(600),
        node: &node,
        file_bytes: 4 << 30,
    };
    match gb_quant::validate::validate(&v) {
        Ok(s) => {
            println!("{s}");
            if s["smoke_passed"] == true && s["plan_missing"].is_null() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn capture_merge(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut out, mut shards) = (None, vec![]);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = args.next(),
            s if s.starts_with("--") => return usage(&format!("capture-merge: unknown argument {s}")),
            s => shards.push(std::path::PathBuf::from(s)),
        }
    }
    let Some(out) = out else { return usage("capture-merge needs --out DIR") };
    match gb_quant::capture_folder::merge(&shards, std::path::Path::new(&out)) {
        Ok(r) => {
            println!(
                "{}",
                serde_json::json!({"out": out, "shards": r.shards, "modules": r.modules, "qmaps": r.qmaps, "batches": r.batches})
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn capture_compare(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut dirs, mut max_rel) = (vec![], None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max-rel" => match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 0.0) {
                Some(v) => max_rel = Some(v),
                None => return usage("capture-compare: --max-rel takes a number >= 0"),
            },
            s if s.starts_with("--") => return usage(&format!("capture-compare: unknown argument {s}")),
            s => dirs.push(s.to_string()),
        }
    }
    let [a, b] = dirs.as_slice() else { return usage("capture-compare takes two capture folders") };
    let d = match gb_quant::capture_folder::compare(std::path::Path::new(a), std::path::Path::new(b)) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let worst = d.iter().map(|x| x.rel_frobenius).fold(0f64, f64::max);
    let rows: Vec<_> = d
        .iter()
        .map(|x| {
            serde_json::json!({"module": x.module, "linear": x.linear, "differing": x.differing, "max_abs": x.max_abs,
                                     "rel_frobenius": x.rel_frobenius, "counts": [x.counts.0, x.counts.1]})
        })
        .collect();
    println!("{}", serde_json::json!({"linears": rows.len(), "worst_rel_frobenius": worst, "rows": rows}));
    if d.is_empty() || max_rel.is_some_and(|m| worst > m) {
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn capture(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    use gb_quant::teacher::{run, CaptureGemm, Options};
    let (mut model, mut rows, mut out, mut oracle) = (None, None, None, None);
    let mut cfg_layers = 1usize;
    let (mut cal_rows, mut cal_cols) = (None, None);
    let mut batch_rows = 4usize;
    let mut bits = 2.0f64;
    let mut opts = Options::default();
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        let num = |v: Option<String>| v.and_then(|x| x.parse::<usize>().ok()).filter(|x| *x >= 1);
        match a.as_str() {
            "--model" => model = args.next(),
            "--rows" => rows = args.next(),
            "--out" => out = args.next(),
            "--oracle" => oracle = args.next(),
            "--layers" => match num(args.next()) {
                Some(v) => cfg_layers = v,
                None => return usage("--layers needs a positive number"),
            },
            "--cal-rows" => match num(args.next()) {
                Some(v) => cal_rows = Some(v),
                None => return usage("--cal-rows needs a positive number"),
            },
            "--cal-cols" => match num(args.next()) {
                Some(v) => cal_cols = Some(v),
                None => return usage("--cal-cols needs a positive number"),
            },
            "--batch-rows" => match num(args.next()) {
                Some(v) => batch_rows = v,
                None => return usage("--batch-rows needs a positive number"),
            },
            "--bits" => match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|k| gb_quant::core::bits_of(*k).is_some()) {
                Some(v) => bits = v,
                None => return usage("--bits needs a supported rate"),
            },
            "--capture-gemm" => match args.next().as_deref() {
                Some("wide") => opts.capture_gemm = CaptureGemm::Wide,
                Some("batched") => opts.capture_gemm = CaptureGemm::Batched,
                _ => return usage("--capture-gemm is wide or batched"),
            },
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let (Some(model), Some(rows), Some(out)) = (model, rows, out) else {
        return usage("capture needs --model, --rows and --out");
    };
    let cfg = run::RunConfig {
        model: model.into(),
        rows: rows.into(),
        cal_rows,
        cal_cols,
        batch_rows,
        layers: cfg_layers,
        bits,
        out: out.into(),
        oracle: oracle.map(Into::into),
        mode,
        opts,
    };
    match run::run(&cfg) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            let failed = v["modules"].as_array().is_some_and(|ms| {
                ms.iter().any(|m| {
                    let o = &m["oracle"];
                    let s = &m["stream_in"];
                    (!o.is_null() && (o["identical"] != o["qmaps"] || o["routing_identical"] != true))
                        || (!s.is_null() && s["differing"] != 0)
                })
            });
            if failed {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn hy4_experts(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    use gb_quant::hy_v4_flash::{coverage, layer, roles};
    let (mut model, mut cap, mut out, mut layer_ix) = (None, None, None, None);
    let (mut bits, mut seed, mut floor, mut per_file) = (4.0f64, 0u64, None, 64usize);
    let (mut policy, mut revision, mut check_only) = (coverage::ColdPolicy::Refuse, String::from("unrecorded"), false);
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--capture" => cap = args.next(),
            "--out" => out = args.next(),
            "--layer" => match args.next().and_then(|v| v.parse::<usize>().ok()) {
                Some(v) => layer_ix = Some(v),
                None => return usage("--layer needs a layer index"),
            },
            "--bits" => match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| gb_quant::core::bits_of(*v).is_some()) {
                Some(v) => bits = v,
                None => return usage("--bits needs a width the format stores (1-8, 1.5, 2.5, 3.5)"),
            },
            "--seed" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => seed = v,
                None => return usage("--seed needs a number"),
            },
            "--floor" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => floor = Some(v),
                None => return usage("--floor needs a row count"),
            },
            "--experts-per-file" => match args.next().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 1) {
                Some(v) => per_file = v,
                None => return usage("--experts-per-file needs a positive number"),
            },
            "--cold" => match args.next().as_deref() {
                Some("refuse") => policy = coverage::ColdPolicy::Refuse,
                Some("pooled") => policy = coverage::ColdPolicy::Pooled,
                _ => return usage("--cold is refuse or pooled"),
            },
            "--revision" => match args.next() {
                Some(v) => revision = v,
                None => return usage("--revision needs a value"),
            },
            "--check-only" => check_only = true,
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let Some(model) = model else { return usage("hy4-experts needs --model") };
    let run = || -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(&model);
        let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let g = roles::Geometry::from_config(&config)?;
        let src = gb_quant::source::Source::open(dir)?;
        if check_only {
            let have: Vec<(String, String, Vec<usize>)> =
                src.names().filter_map(|n| Some((n.clone(), src.dtype(n)?.to_string(), src.shape(n)?.to_vec()))).collect();
            let problems = roles::check_source(&g, have.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())));
            return Ok(
                serde_json::json!({"tensors": have.len(), "differences": problems.len(), "first": &problems[..problems.len().min(20)]}),
            );
        }
        let (Some(cap), Some(out), Some(layer_ix)) = (&cap, &out, layer_ix) else {
            return Err("hy4-experts needs --capture, --out and --layer (or --check-only)".into());
        };
        let stats = layer::CaptureDir::open(std::path::Path::new(cap))?;
        let job = layer::LayerJob {
            source: &src,
            geometry: &g,
            layer: layer_ix,
            floor: floor.unwrap_or_else(|| coverage::rank_floor(g.expert_inter)),
            policy,
            experts_per_file: per_file,
            out_dir: std::path::Path::new(out),
            source_revision: &revision,
        };
        let mut enc =
            layer::CoreEncoder { gpu: gb_quant::core::dev::Gpu::new(mode)?, opts: gb_quant::core::Options::new(bits), seed };
        let report = layer::convert_experts(&job, &stats, &mut enc)?;
        Ok(
            serde_json::json!({"layer": layer_ix, "coverage": report["coverage"], "files": report["files"], "encoder": report["encoder"]}),
        )
    };
    match run() {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            if v["differences"].as_u64().is_some_and(|d| d > 0) {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn hy4_dfly2_b6(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    use gb_quant::hy_v4_flash::{dfly2_b6, layer};
    let (mut model, mut out, mut verify) = (None, None, None);
    let defaults = dfly2_b6::Recipe::default();
    let (mut experts_bits, mut backbone_bits) = (defaults.experts_bits, defaults.backbone_bits);
    let (mut seed, mut per_file, mut revision, mut check_only) = (0u64, 32usize, String::from("unrecorded"), false);
    let mut mode = gb_quant::gpu::cublas::MathMode::Pedantic;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model = args.next(),
            "--out" => out = args.next(),
            "--verify" => verify = args.next(),
            "--experts-bits" => {
                match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| gb_quant::core::bits_of(*v).is_some()) {
                    Some(v) => experts_bits = v,
                    None => return usage("--experts-bits needs a width the format stores (1-8, 1.5, 2.5, 3.5)"),
                }
            }
            "--backbone-bits" => {
                match args.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| gb_quant::core::bits_of(*v).is_some()) {
                    Some(v) => backbone_bits = v,
                    None => return usage("--backbone-bits needs a width the format stores (1-8, 1.5, 2.5, 3.5)"),
                }
            }
            "--seed" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => seed = v,
                None => return usage("--seed needs a number"),
            },
            "--experts-per-file" => match args.next().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 1) {
                Some(v) => per_file = v,
                None => return usage("--experts-per-file needs a positive number"),
            },
            "--revision" => match args.next() {
                Some(v) => revision = v,
                None => return usage("--revision needs a value"),
            },
            "--check-only" => check_only = true,
            "--default-math" => mode = gb_quant::gpu::cublas::MathMode::Default,
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    if let Some(dir) = verify {
        return match dfly2_b6::verify_pack(std::path::Path::new(&dir)) {
            Ok(v) => {
                println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
                if v["ok"].as_bool() == Some(true) {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let Some(model) = model else { return usage("hy4-dfly2-b6 needs --model (or --verify DIR)") };
    let run = || -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(&model);
        let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let g = dfly2_b6::Geometry::from_config(&config)?;
        let src = gb_quant::source::Source::open(dir)?;
        if check_only {
            let have: Vec<(String, String, Vec<usize>)> =
                src.names().filter_map(|n| Some((n.clone(), src.dtype(n)?.to_string(), src.shape(n)?.to_vec()))).collect();
            let problems = dfly2_b6::check_source(&g, have.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())));
            return Ok(serde_json::json!({
                "tensors": have.len(), "differences": problems.len(), "first": &problems[..problems.len().min(20)]
            }));
        }
        let Some(out) = &out else { return Err("hy4-dfly2-b6 needs --out (or --check-only, or --verify DIR)".into()) };
        let job = dfly2_b6::Job {
            source: &src,
            config: &config,
            geometry: &g,
            recipe: dfly2_b6::Recipe { experts_bits, backbone_bits },
            out_dir: std::path::Path::new(out),
            experts_per_file: per_file,
            source_revision: &revision,
        };
        let mut enc = layer::CoreEncoder {
            gpu: gb_quant::core::dev::Gpu::new(mode)?,
            opts: gb_quant::core::Options::new(experts_bits),
            seed,
        };
        let mut summary = dfly2_b6::convert(&job, &mut enc)?;
        if let Some(m) = summary.as_object_mut() {
            m.remove("groups");
        }
        Ok(summary)
    };
    match run() {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
            if v["differences"].as_u64().is_some_and(|d| d > 0) {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `auto ...`: see the module docs and `gb_quant::auto`.
fn auto(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    use gb_quant::auto::{self as a, Route, Rows, Settings};
    use std::path::PathBuf;
    const VALUED: [&str; 21] = [
        "--model",
        "--hf",
        "--revision",
        "--work",
        "--serve",
        "--name",
        "--widths",
        "--calib-text",
        "--heldout-text",
        "--rows",
        "--heldout",
        "--capture-route",
        "--missing-statistic",
        "--python",
        "--tools",
        "--kl-device",
        "--no-kl",
        "--launcher",
        "--hf-bin",
        "--port",
        "--calib-rows",
    ];
    const MORE: [&str; 2] = ["--heldout-rows", "--cols"];
    let mut f: std::collections::BTreeMap<String, String> = Default::default();
    let (mut yes, mut dry) = (false, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--yes" => yes = true,
            "--dry-run" => dry = true,
            k if VALUED.contains(&k) || MORE.contains(&k) => match args.next() {
                Some(v) if !v.starts_with("--") && !f.contains_key(k) => {
                    f.insert(k.to_string(), v);
                }
                Some(v) if !v.starts_with("--") => return usage(&format!("auto: {k} given twice")),
                _ => return usage(&format!("auto: {k} needs a value")),
            },
            other => return usage(&format!("auto: unknown argument {other}")),
        }
    }
    let g = |k: &str| f.get(k).cloned();
    let num = |k: &str, d: usize| -> Result<usize, String> {
        match g(k) {
            None => Ok(d),
            Some(v) => v.parse::<usize>().ok().filter(|n| *n > 0).ok_or(format!("auto: {k} needs a positive number")),
        }
    };
    let built = (|| -> Result<Settings, String> {
        let (model, hf_id) = match (g("--model"), g("--hf")) {
            (Some(m), None) => (Some(PathBuf::from(m)), None),
            (None, Some(id)) => (None, Some(id)),
            _ => return Err("auto needs one of --model DIR (a local checkpoint) or --hf ID (fetched into WORK/source)".into()),
        };
        if g("--revision").is_some() && hf_id.is_none() {
            return Err("auto: --revision goes with --hf".into());
        }
        let work = PathBuf::from(g("--work").ok_or("auto needs --work DIR (every stage writes there)")?);
        let serve = PathBuf::from(g("--serve").ok_or("auto needs --serve BIN (the rexl3-serve that will serve the pack)")?);
        let rows =
            match (g("--calib-text"), g("--heldout-text"), g("--rows"), g("--heldout")) {
                (Some(c), Some(h), None, None) => Rows::Text {
                    calib: c.into(),
                    heldout: h.into(),
                    calib_rows: num("--calib-rows", a::DEFAULT_CALIB_ROWS)?,
                    heldout_rows: num("--heldout-rows", a::DEFAULT_HELDOUT_ROWS)?,
                    cols: num("--cols", a::DEFAULT_COLS)?,
                },
                (None, None, Some(r), Some(h)) => {
                    if ["--calib-rows", "--heldout-rows", "--cols"].iter().any(|k| f.contains_key(*k)) {
                        return Err(
                            "auto: --calib-rows, --heldout-rows and --cols size rows made from text; rows files carry their own"
                                .into(),
                        );
                    }
                    Rows::Files { calib: r.into(), heldout: h.into() }
                }
                _ => return Err(
                    "auto needs calibration and held-out data: --calib-text FILE --heldout-text FILE (text the model will see; \
                             kept apart), or --rows FILE --heldout FILE (rows files you made)"
                        .into(),
                ),
            };
        let route = match g("--capture-route").as_deref() {
            None | Some("auto") => Route::Auto,
            Some("rust") => Route::Rust,
            Some("generic") => Route::Generic,
            Some(o) => return Err(format!("auto: --capture-route is auto, rust or generic, not {o}")),
        };
        let missing = g("--missing-statistic").unwrap_or_else(|| "identity".into());
        if !matches!(missing.as_str(), "identity" | "refuse") {
            return Err("auto: --missing-statistic is identity or refuse".into());
        }
        let kl_device = g("--kl-device").unwrap_or_else(|| "cpu".into());
        if !matches!(kl_device.as_str(), "cpu" | "cuda") {
            return Err("auto: --kl-device is cpu or cuda".into());
        }
        if g("--no-kl").is_some() && g("--kl-device").is_some() {
            return Err("auto: --no-kl and --kl-device exclude each other".into());
        }
        let port = match g("--port") {
            None => 18990,
            Some(v) => v.parse::<u16>().ok().filter(|p| *p >= 1024).ok_or("auto: --port needs a port number of 1024 or more")?,
        };
        let quant = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
        let tools = g("--tools").map(PathBuf::from).or_else(helpers);
        let base = model
            .as_ref()
            .and_then(|m| m.file_name().map(|n| n.to_string_lossy().into_owned()))
            .or_else(|| hf_id.as_ref().and_then(|i| i.rsplit('/').next().map(str::to_string)))
            .unwrap_or_else(|| "pack".into());
        let widths = match g("--widths") {
            Some(w) => w,
            None => a::ask("Widths in bits per weight for each role (Enter keeps the preset)", a::DEFAULT_WIDTHS),
        };
        gb_quant::alloc::parse_widths(&widths)?;
        let name = g("--name").unwrap_or_else(|| format!("{base}-EXL3"));
        a::check_name(&name)?;
        Ok(Settings {
            model,
            hf_id,
            revision: g("--revision"),
            work,
            serve,
            quant,
            name,
            widths,
            rows,
            route,
            missing_statistic: missing,
            python: g("--python").unwrap_or_else(|| "python3".into()),
            hf_bin: g("--hf-bin").unwrap_or_else(|| "hf".into()),
            tools,
            kl_device,
            no_kl: g("--no-kl"),
            launcher: g("--launcher").map(PathBuf::from),
            port,
        })
    })();
    let st = match built {
        Ok(s) => s,
        Err(e) => return usage(&e),
    };
    // a work folder started with other settings: refused before the plan is shown or anything is asked
    if let Err(e) = a::check_settings(&st) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    let stages = a::plan(&st, None);
    eprintln!("rexl3-quant auto: {} stages into {}", stages.len(), st.work.display());
    for (i, s) in stages.iter().enumerate() {
        let done = if a::done(&st.work, s) { " (done before)" } else { "" };
        eprintln!("  {:>2}. {:<13} {}{done}", i + 1, s.name, s.title);
        if dry {
            eprintln!(
                "      {}",
                s.argv
                    .iter()
                    .map(|w| if w.contains('\n') { "<script>".to_string() } else { w.clone() })
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
    if dry {
        return ExitCode::SUCCESS;
    }
    if !yes {
        if !a::interactive() {
            eprintln!(
                "error: AUTO_CONFIRMATION_REQUIRED: the run uses the GPU for hours; pass --yes to start it without a terminal"
            );
            return ExitCode::from(2);
        }
        if !matches!(a::ask("Start?", "yes").to_lowercase().as_str(), "y" | "yes") {
            eprintln!("not started");
            return ExitCode::SUCCESS;
        }
    }
    // said before a download of many GB, not at the first kernel after it
    if let Err(e) = gb_quant::arch::usable() {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    match a::run(&st, &mut a::ProcessRunner, &a::RealHost, &mut |line| eprintln!("{line}")) {
        Ok(_) => {
            let pack = st.pack_dir();
            let name = pack.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            match &st.launcher {
                Some(b) => eprintln!("Done. Serve it: cd {} && ./launch.sh start --local {name}", b.display()),
                None => eprintln!(
                    "Done. Serve it from any runtime bundle of the release:\n  ./launch.sh local add {} --plan {}\n  ./launch.sh start --local {name}",
                    pack.display(), st.work.join("validate/local-plan.json").display()),
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("info") => match args.next() {
            None => info(),
            Some(a) => usage(&format!("info takes no arguments, got {a}")),
        },
        Some("parity") => run_dump(false, &mut args),
        Some("bench") => run_dump(true, &mut args),
        Some("tensor") => tensor(&mut args),
        Some("capture") => capture(&mut args),
        Some("hy4-experts") => hy4_experts(&mut args),
        Some("hy4-dfly2-b6") => hy4_dfly2_b6(&mut args),
        Some("inventory") => inventory(&mut args),
        Some("allocation") => allocation(&mut args),
        Some("encode") => encode(&mut args),
        Some("pack") => pack(&mut args),
        Some("decode") => decode(&mut args),
        Some("validate") => validate(&mut args),
        Some("capture-merge") => capture_merge(&mut args),
        Some("auto") => auto(&mut args),
        Some("capture-compare") => capture_compare(&mut args),
        Some("muse-logits") => gb_quant::teacher::muse::command(&mut args),
        Some("hess") => gb_quant::teacher::muse::hess_command(&mut args),
        Some("splice") => gb_quant::splice::splice_command(&mut args),
        Some("audit") => gb_quant::splice::audit_command(&mut args),
        Some("check") => gb_quant::advanced::check::command(args),
        Some("stats") => gb_quant::advanced::stats::command(args),
        Some("floor") => gb_quant::advanced::floor::command(args),
        Some("scan") => gb_quant::advanced::scan_cmd::command(args),
        Some("eval") => gb_quant::advanced::eval::command(args),
        Some(c) if gb_quant::advanced::handoff::COMMANDS.contains(&c) => {
            let c = c.to_string();
            gb_quant::advanced::handoff::command(&c, args)
        }
        Some("-h" | "--help") => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("-V" | "--version") => {
            println!("{}", gb_quant::VERSION_LINE);
            ExitCode::SUCCESS
        }
        Some(c) => usage(&format!("unknown command {c}")),
        None => usage("missing command"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gb_quant::encode_model::Cold;

    fn parse(args: &[&str]) -> Result<EncodeArgs, String> {
        let mut iter = args.iter().map(|s| s.to_string());
        parse_encode_args(&mut iter)
    }

    #[test]
    fn encode_args_accept_shrink_and_tuning_and_refuse_invalid_values() {
        let base = ["--model", "m", "--inventory", "i", "--allocation", "a", "--capture", "c", "--out", "o"];
        let def = parse(&base).unwrap();
        assert_eq!(def.settings.cold, Cold::Refuse);
        assert_eq!(def.sigma_reg, 0.025);
        assert!(!def.refit_guard);

        let pooled = parse(&[&base[..], &["--cold", "pooled"]].concat()).unwrap();
        assert_eq!(pooled.settings.cold, Cold::Pooled);

        let shrunk = parse(&[&base[..], &["--cold", "shrink", "--sigma-reg", "0.125", "--refit-guard"]].concat()).unwrap();
        assert_eq!(shrunk.settings.cold, Cold::Shrink);
        assert_eq!(shrunk.sigma_reg, 0.125);
        assert!(shrunk.refit_guard);

        assert!(parse(&[&base[..], &["--cold", "warm"]].concat()).is_err());
        assert!(parse(&[&base[..], &["--sigma-reg", "-0.1"]].concat()).is_err());
        assert!(parse(&[&base[..], &["--sigma-reg", "nan"]].concat()).is_err());
        assert!(parse(&[&base[..], &["--sigma-reg", "inf"]].concat()).is_err());
    }
}
