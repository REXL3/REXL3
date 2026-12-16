//! `rexl3-sage COMMAND [OPTIONS]`: the advanced quantization module's program.
//!
//! Commands:
//! - `info`: the module's version and the pack suffix.
//! - `plan --units FILE --capabilities FILE --budget-bytes N [--policy uniform] [--seed S] [--out FILE]`: allocate a
//!   recipe for a model's units within a byte budget, check it against the target family, and print its footprint.
//! - `check --units FILE --capabilities FILE --recipe FILE`: check a recipe against a model's units and a family.
//! - `allocate`: the measured frontier and the plan table at the serving operating point, with companion fit.
//! - `recipe import|export|check`: recipe files in the YAML layout, to and from this module's recipes.
//! - `presets regenerate`: a family's preset table from allocate receipts.
//! - `refine --stage NAME`: the optional encode stages (built with `--features stages`).
//!
//! Each of the last four has `--help`.

use gb_sage::boundary::{AllocationPolicy, CaptureSource, Coverage, InputStatistic, StageError, Target};
use gb_sage::capability::Capabilities;
use gb_sage::recipe::Recipe;
use gb_sage::units::{Unit, UnitList};
use std::process::ExitCode;

const USAGE: &str = "usage: rexl3-sage COMMAND [OPTIONS]\n\ncommands:\n  info\n  plan   --units FILE --capabilities FILE --budget-bytes N [--policy uniform] [--seed S] [--out FILE]\n  check  --units FILE --capabilities FILE --recipe FILE\n  allocate --out DIR [--spec FILE --scan FILE...] [--model DIR --serving FILE] [--row NAME=RECIPE] [--uniform NAME=ROLE:BITS,...] [--companions FILE]\n  recipe import|export|check ...\n  presets regenerate --family NAME --run DIR... --out FILE\n  refine --stage NAME\n";

fn usage(msg: &str) -> ExitCode {
    eprintln!("error: {msg}\n{USAGE}");
    ExitCode::from(2)
}

/// `plan` allocates before any capture exists; a policy that needs statistics is told there are none.
struct NoCapture;

impl CaptureSource for NoCapture {
    fn statistic(&self, unit: &Unit, input: &str) -> Result<InputStatistic, StageError> {
        Err(StageError::new("capture", unit.name(), format!("`plan` has no capture, so no statistic `{input}`")))
    }
    fn coverage(&self, unit: &Unit) -> Result<Coverage, StageError> {
        Err(StageError::new("capture", unit.name(), "`plan` has no capture"))
    }
}

struct Files {
    units: UnitList,
    caps: Capabilities,
}

fn load(units: Option<String>, caps: Option<String>) -> Result<Files, String> {
    let (Some(u), Some(c)) = (units, caps) else { return Err("--units and --capabilities are required".into()) };
    let read = |p: &str| std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    let units: UnitList = serde_json::from_str(&read(&u)?).map_err(|e| format!("{u}: {e}"))?;
    if let Some(first) = units.problems().first() {
        return Err(format!("{u}: {first}"));
    }
    let caps = Capabilities::parse(&read(&c)?).map_err(|e| format!("{c}: {e}"))?;
    Ok(Files { units, caps })
}

fn plan(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut units, mut caps, mut out, mut budget, mut seed, mut policy) =
        (None, None, None, None, 0u64, String::from("uniform"));
    while let Some(a) = args.next() {
        match a.as_str() {
            "--units" => units = args.next(),
            "--capabilities" => caps = args.next(),
            "--out" => out = args.next(),
            "--budget-bytes" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => budget = Some(v),
                None => return usage("--budget-bytes needs a number"),
            },
            "--seed" => match args.next().and_then(|v| v.parse::<u64>().ok()) {
                Some(v) => seed = v,
                None => return usage("--seed needs a number"),
            },
            "--policy" => match args.next() {
                Some(v) => policy = v,
                None => return usage("--policy needs a name"),
            },
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let Some(budget) = budget else { return usage("plan needs --budget-bytes") };
    let policy: &dyn AllocationPolicy = match policy.as_str() {
        "uniform" => &gb_sage::policy::Uniform,
        other => return usage(&format!("unknown policy `{other}` (available: uniform)")),
    };
    let run = || -> Result<serde_json::Value, String> {
        let f = load(units.clone(), caps.clone())?;
        let target = Target { capabilities: &f.caps, budget_bytes: budget };
        let recipe = policy.allocate(&f.units, &NoCapture, &target, seed).map_err(|e| e.to_string())?;
        recipe.validate(&f.units, &f.caps).map_err(|e| e.to_string())?;
        if let Some(p) = &out {
            std::fs::write(p, recipe.to_text()).map_err(|e| format!("{p}: {e}"))?;
        }
        let (bits, kept) = recipe.footprint(&f.units);
        Ok(
            serde_json::json!({"policy": recipe.policy, "seed": seed, "recipe_sha256": recipe.sha256(), "quantized_bytes": bits.div_ceil(8),
                              "kept_parameters": kept, "budget_bytes": budget, "linears": recipe.choices.len(),
                              "family": f.caps.family, "capabilities_sha256": f.caps.sha256}),
        )
    };
    match run() {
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

fn check(args: &mut dyn Iterator<Item = String>) -> ExitCode {
    let (mut units, mut caps, mut recipe) = (None, None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--units" => units = args.next(),
            "--capabilities" => caps = args.next(),
            "--recipe" => recipe = args.next(),
            _ => return usage(&format!("unknown option {a}")),
        }
    }
    let Some(recipe) = recipe else { return usage("check needs --recipe") };
    let run = || -> Result<String, String> {
        let f = load(units.clone(), caps.clone())?;
        let text = std::fs::read_to_string(&recipe).map_err(|e| format!("{recipe}: {e}"))?;
        let r: Recipe = serde_json::from_str(&text).map_err(|e| format!("{recipe}: {e}"))?;
        r.validate(&f.units, &f.caps).map_err(|e| e.to_string())?;
        Ok(r.sha256())
    };
    match run() {
        Ok(sha) => {
            println!("ok {sha}");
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
        Some("info") => {
            println!("rexl3-sage {} (pack suffix {})", env!("CARGO_PKG_VERSION"), gb_sage::PACK_SUFFIX);
            ExitCode::SUCCESS
        }
        Some("plan") => plan(&mut args),
        Some("check") => check(&mut args),
        Some("allocate") => gb_sage::commands::allocate(args),
        Some("recipe") => gb_sage::commands::recipe(args),
        Some("presets") => gb_sage::commands::presets(args),
        Some("refine") => gb_sage::commands::refine(args),
        Some("-h" | "--help") => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some(c) => usage(&format!("unknown command {c}")),
        None => usage("missing command"),
    }
}
