//! The advanced tier's commands of `rexl3-sage` (also reached as `rexl3-quant allocate|recipe|presets|refine`).

use crate::capability::Capabilities;
use crate::frontier::AllocSpec;
use crate::plan_table::{self, Row};
use crate::pricing::{Companion, Serving, Stored};
use crate::recipe::{Recipe, RecipeError};
use crate::units::UnitList;
use gb_quant::advanced::args::{Args, Parsed};
use gb_quant::advanced::record::{self, Begin, Figure, Label, Receipt, StageFail, StageRecord, StageResult};
use gb_quant::advanced::{fail, print, usage};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn read_json(p: &Path) -> StageResult<Value> {
    let t = std::fs::read_to_string(p).map_err(|e| StageFail::Failed(format!("{}: {e}", p.display())))?;
    serde_json::from_str(&t).map_err(|e| StageFail::Failed(format!("{}: {e}", p.display())))
}

fn parse<T: serde::de::DeserializeOwned>(p: &Path) -> StageResult<T> {
    serde_json::from_value(read_json(p)?).map_err(|e| StageFail::Failed(format!("{}: {e}", p.display())))
}

/// The units of a model folder (Hy4 flash generated from its config) or a units file.
fn units_of(a: &Args) -> StageResult<Option<(UnitList, Vec<Stored>)>> {
    if let Some(u) = a.get("units") {
        return Ok(Some((parse(Path::new(u))?, vec![])));
    }
    let Some(m) = a.get("model") else { return Ok(None) };
    let cfg = gb_quant::advanced::read_config(Path::new(m))?;
    let mt = cfg["model_type"].as_str().unwrap_or("");
    if mt != "hy_v4_flash" && cfg["architectures"][0] != "HYV4FlashForConditionalGeneration" {
        return Err(StageFail::Failed(format!(
            "{m}: model_type `{mt}`: this module generates units for hy_v4_flash; pass --units FILE for another family"
        )));
    }
    let u = crate::hy4_flash::units(&cfg).map_err(StageFail::Failed)?;
    let s = crate::hy4_flash::stored(&cfg, &u, a.flag("ngram-resident"), !a.flag("no-vision")).map_err(StageFail::Failed)?;
    Ok(Some((u, s)))
}

pub const ALLOCATE_HELP: &str = "rexl3-sage allocate: the measured frontier and the plan table at the serving operating point

usage: rexl3-sage allocate --out DIR [--spec SPEC.json --scan REPORT.json ...] [--floor-table FLOOR.json]
                           [--model DIR | --units UNITS.json] [--serving SERVING.json] [--price-at serial|spec]
                           [--row NAME=RECIPE] ... [--uniform NAME=ROLE:BITS,...] ... [--quality NAME=FILE] ...
                           [--base RECIPE] [--companions FILE] [--ngram-resident] [--no-vision] [--dry-run] [--redo]

  --spec         allocation spec: kinds, floor, measured curves, classes and decisions (see the module's docs)
  --scan         scan reports the spec's forks are read from (repeat)
  --floor-table  a floor table (rexl3-quant floor): the spec's floor per kind is taken from it
  --model        the source folder: units and stored tensors generated from its config (hy_v4_flash)
  --serving      the serving operating point (ranks, placement, bandwidth, speculative depth, acceptance, routing,
                 KV, node memory): rows are priced there, and decisions with members are costed there
  --price-at     the cost the frontier trades against: serial decode or the speculative point (default spec)
  --row          a recipe to price as it is (this module's JSON, or the YAML layout with a tensors: map)
  --uniform      widths per role, e.g. expert:4,shared_expert:6,attention:6,head:8 (unlisted roles kept)
  --capabilities the family's menu of widths (rexl3.capabilities.v1): every --row, --uniform and frontier recipe is
                 validated against it, or refused by name (hy_v4_flash: built in; other families need this)
  --quality      a row's quality: rexl3-quant eval's eval.json (measured) or {kl, top1, label, method}
  --base         the recipe frontier points start from (linears outside every decision); default: kept
  --companions   smaller models to fit beside the main one: [{name, profile, resident_gib: {value, label, method}, on_main}]
  --ngram-resident  hold the n-gram tables in memory, split across ranks (default: a memory-mapped sidecar with a row cache)
writes DIR/frontier.json (with --spec), DIR/plan.json, DIR/plan.md, DIR/recipes/<row>.json, DIR/receipt.json, DIR/stage.json.
every figure is labelled: the frontier's quality is estimated from measured forks; prices are estimated from labelled inputs.";

pub fn allocate(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &[
            "out",
            "spec",
            "scan",
            "floor-table",
            "model",
            "units",
            "serving",
            "price-at",
            "row",
            "uniform",
            "quality",
            "base",
            "companions",
            "capabilities",
        ],
        &["ngram-resident", "no-vision", "dry-run", "redo"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{ALLOCATE_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("allocate", ALLOCATE_HELP, &e),
    };
    match run_allocate(&a) {
        Ok(c) => c,
        Err(e) => fail(e),
    }
}

fn named(v: &str) -> StageResult<(String, String)> {
    v.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())).ok_or_else(|| StageFail::Failed(format!("`{v}`: NAME=VALUE")))
}

fn run_allocate(a: &Args) -> StageResult<ExitCode> {
    let out = PathBuf::from(a.need("out").map_err(StageFail::Failed)?);
    let mut paths: Vec<(String, PathBuf)> = vec![];
    for k in ["spec", "floor-table", "serving", "base", "companions", "units", "capabilities"] {
        if let Some(p) = a.get(k) {
            paths.push((k.into(), p.into()));
        }
    }
    for (i, s) in a.all("scan").iter().enumerate() {
        paths.push((format!("scan.{i}"), s.into()));
    }
    for v in a.all("row").iter().chain(a.all("quality").iter()) {
        let (n, p) = named(v)?;
        paths.push((format!("file.{n}.{}", paths.len()), p.into()));
    }
    if a.get("spec").is_none() && a.all("row").is_empty() && a.all("uniform").is_empty() {
        return Err(StageFail::Failed("nothing to allocate or price: give --spec, --row or --uniform".into()));
    }
    let settings = vec![
        ("model", a.get("model").unwrap_or("").to_string()),
        ("uniform", a.all("uniform").join(";")),
        ("price_at", a.get("price-at").unwrap_or("spec").to_string()),
        ("ngram_resident", a.flag("ngram-resident").to_string()),
        ("vision", (!a.flag("no-vision")).to_string()),
    ];
    if a.flag("dry-run") {
        print(&record::plan(
            "allocate",
            &paths.iter().map(|(_, p)| p.display().to_string()).collect::<Vec<_>>(),
            &["frontier.json", "plan.json", "plan.md", "recipes/", "receipt.json"]
                .iter()
                .map(|f| out.join(f).display().to_string())
                .collect::<Vec<_>>(),
            &["CPU only, seconds: the frontier is a grid search over the decisions; pricing walks every linear once a row"
                .into()],
        ));
        return Ok(ExitCode::SUCCESS);
    }
    let refs: Vec<(&str, &Path)> = paths.iter().map(|(k, p)| (k.as_str(), p.as_path())).collect();
    let ins = record::inputs(&refs, &settings)?;
    let mut st = StageRecord::new("allocate", ins.clone());
    if st.begin(&out, a.flag("redo"))? == Begin::AlreadyDone {
        println!("allocate: {} is done with these inputs (pass --redo to run again)", out.display());
        return Ok(ExitCode::SUCCESS);
    }
    let units = units_of(a)?;
    // the family's menu of widths: every priced recipe and frontier point chooses from it, or is refused by name
    let menu: Option<Capabilities> = match (a.get("capabilities"), &units) {
        (Some(c), _) => {
            let text = std::fs::read_to_string(c).map_err(|e| StageFail::Failed(format!("{c}: {e}")))?;
            Some(Capabilities::parse(&text).map_err(|e| StageFail::Failed(format!("{c}: {e}")))?)
        }
        (None, Some((u, _))) if u.model_type == "hy_v4_flash" => {
            Some(Capabilities::parse(crate::hy4_flash::CAPABILITIES).map_err(|e| StageFail::Failed(e.to_string()))?)
        }
        _ => None,
    };
    let mut serving: Option<Serving> = a.get("serving").map(|p| parse(Path::new(p))).transpose()?;
    if a.flag("ngram-resident") {
        // resident tables need no row cache of a memory-mapped sidecar
        if let Some(s) = serving.as_mut() {
            s.other_resident_bytes = None;
        }
    }
    let companions: Vec<Companion> = a.get("companions").map(|p| parse(Path::new(p))).transpose()?.unwrap_or_default();
    let mut figures = vec![];
    let mut rows: Vec<Row> = vec![];
    let mut qualities = std::collections::BTreeMap::new();
    for v in a.all("quality") {
        let (n, p) = named(v)?;
        qualities.insert(n, plan_table::load_quality(Path::new(&p)).map_err(StageFail::Failed)?);
    }
    std::fs::create_dir_all(out.join("recipes"))?;
    if let Some(sp) = a.get("spec") {
        let mut spec: AllocSpec = parse(Path::new(sp))?;
        if let Some(ft) = a.get("floor-table") {
            if let gb_quant::advanced::scan::Floor::Table { per_kind, method, .. } =
                gb_quant::advanced::scan::Floor::table(Path::new(ft))?
            {
                for k in spec.kinds.clone() {
                    if let Some(x) = per_kind.get(&k) {
                        spec.floor.insert(k, *x);
                    }
                }
                spec.floor_source = format!("floor table {ft}: {method}");
            }
        }
        let missing: Vec<String> = spec.kinds.iter().filter(|k| !spec.floor.contains_key(*k)).cloned().collect();
        if !missing.is_empty() {
            return Err(record::Refusal { stage: "allocate".into(), missing: missing.iter().map(|k| format!("no floor for kind `{k}`")).collect(),
                remedy: "run `rexl3-quant floor` on rows of these kinds and pass --floor-table, or give the floor in the spec with its source".into() }.into());
        }
        let reports: Vec<Value> = a.all("scan").iter().map(|p| read_json(Path::new(p))).collect::<StageResult<_>>()?;
        let at_spec = a.get("price-at").unwrap_or("spec") == "spec";
        let cost = |d: &crate::frontier::Decision| -> Result<(f64, f64), String> {
            match (&units, &serving) {
                (Some((u, _)), Some(s)) => plan_table::member_cost(d, u, s, at_spec),
                _ => Err(format!("decision `{}` has no decode_params/pack_params: pass --model (or --units) and --serving to cost it at the serving point", d.name)),
            }
        };
        let f = plan_table::measured_frontier(&spec, &reports, &cost).map_err(StageFail::Failed)?;
        record::write_json(&out.join("frontier.json"), &f)?;
        for (i, p) in f["frontier"].as_array().into_iter().flatten().enumerate() {
            figures.push(Figure::new(format!("frontier.{i}.mean_ratio"), p["mean_ratio"].as_f64().unwrap_or(f64::NAN), "x floor", Label::Estimated,
                "class-anchored model on measured forks and measured KL-against-width curves; flat past the widest measured width"));
        }
        if let Some((u, _)) = &units {
            let base = match a.get("base") {
                Some(b) => plan_table::load_recipe(Path::new(b), u).map_err(StageFail::Failed)?,
                None => plan_table::uniform("", u).map_err(StageFail::Failed)?,
            };
            for (i, p) in f["frontier"].as_array().into_iter().flatten().enumerate() {
                let recipe = plan_table::point_recipe(&spec, p, u, &base);
                on_menu(&recipe, u, menu.as_ref(), &format!("frontier-{i:02}"))?;
                let q = plan_table::Quality {
                    value: json!({"mean_ratio_to_floor": p["mean_ratio"], "kl": null, "top1": null}),
                    label: "estimated".into(),
                    method: "predicted from measured forks (class-anchored model)".into(),
                    order: None,
                    predicted_ratio: p["mean_ratio"].as_f64(),
                };
                rows.push(Row { name: format!("frontier-{i:02}"), source: "measured frontier".into(), recipe, quality: Some(q) });
            }
        }
    }
    if let Some((u, _)) = &units {
        for v in a.all("row") {
            let (n, p) = named(v)?;
            let r = plan_table::load_recipe(Path::new(&p), u).map_err(StageFail::Failed)?;
            if let Some(prob) = recipe_problems(&r, u).first() {
                return Err(StageFail::Failed(format!("row `{n}` ({p}): {prob}")));
            }
            on_menu(&r, u, menu.as_ref(), &format!("row `{n}` ({p})"))?;
            rows.push(Row { name: n.clone(), source: p.clone(), recipe: r, quality: qualities.remove(&n) });
        }
        for v in a.all("uniform") {
            let (n, w) = named(v)?;
            let recipe = uniform_on_menu(&w, u, menu.as_ref(), &format!("uniform `{n}`"))?;
            rows.push(Row { name: n.clone(), source: format!("widths {w}"), recipe, quality: qualities.remove(&n) });
        }
    } else if !a.all("row").is_empty() || !a.all("uniform").is_empty() {
        return Err(StageFail::Failed("--row and --uniform need --model DIR or --units FILE".into()));
    }
    let mut outputs = vec![];
    if a.get("spec").is_some() {
        outputs.push("frontier.json");
    }
    if !rows.is_empty() {
        let (u, stored) = units.as_ref().ok_or_else(|| StageFail::Failed("pricing rows needs units".into()))?;
        let s = serving.as_ref().ok_or_else(|| StageFail::Failed("pricing rows needs --serving SERVING.json".into()))?;
        for r in &rows {
            std::fs::write(out.join("recipes").join(format!("{}.json", r.name)), r.recipe.to_text())?;
        }
        let t = plan_table::table(&rows, u, stored, s, &companions);
        for r in t["rows"].as_array().into_iter().flatten() {
            let n = r["name"].as_str().unwrap_or("");
            figures.push(Figure::new(
                format!("{n}.pack_gb"),
                r["pack_gb"].as_f64().unwrap_or(f64::NAN),
                "GB",
                Label::Estimated,
                "sum of the recipe's linear bytes and the stored resident tensors",
            ));
            figures.push(Figure::new(
                format!("{n}.spec_tok_s_ceiling"),
                r["spec"]["tok_s"].as_f64().unwrap_or(f64::NAN),
                "tok/s",
                Label::Estimated,
                t["method"].as_str().unwrap_or(""),
            ));
            if let Some(q) = r["quality"].as_object() {
                if let Some(kl) = q["value"]["kl"].as_f64() {
                    let label = match q["label"].as_str() {
                        Some("measured") => Label::Measured,
                        Some("imported") => Label::Imported,
                        _ => Label::Estimated,
                    };
                    figures.push(Figure::new(format!("{n}.kl"), kl, "nats", label, q["method"].as_str().unwrap_or("")));
                }
            }
        }
        record::write_json(&out.join("plan.json"), &t)?;
        std::fs::write(out.join("plan.md"), plan_table::markdown(&t))?;
        print!("{}", plan_table::markdown(&t));
        outputs.extend(["plan.json", "plan.md"]);
    }
    let mut r = Receipt::new("allocate", &ins, json!({"price_at": a.get("price-at").unwrap_or("spec"), "rows": rows.len()}));
    r.tool = format!("rexl3-sage {}", env!("CARGO_PKG_VERSION"));
    r.figures = figures;
    for o in outputs {
        r.outputs.insert(o.into(), String::new());
    }
    r.write(&out)?;
    st.finish(&out)?;
    Ok(ExitCode::SUCCESS)
}

/// A recipe the family's menu must serve: priced rows and frontier points choose from it, so each is validated against the
/// capability description, and a problem is refused by name. Without a description there is no menu to choose from.
fn on_menu(r: &Recipe, u: &UnitList, menu: Option<&Capabilities>, what: &str) -> StageResult<()> {
    let caps = menu.ok_or_else(|| {
        StageFail::Failed(format!("{what}: pricing a recipe needs --capabilities FILE, the family's menu of widths"))
    })?;
    r.validate(u, caps).map_err(|e| {
        let missing = match e {
            RecipeError::Coverage(l) | RecipeError::Unservable(l) => l.into_iter().map(|x| format!("{what}: {x}")).collect(),
        };
        StageFail::Refused(record::Refusal {
            stage: "allocate".into(),
            missing,
            remedy: "use widths the family serves for each role, and name only roles and linears the model has".into(),
        })
    })
}

/// The recipe of a `--uniform` spec, on the family's menu. Each role the spec names must be a role of the family that the
/// model has linears for: a typo would otherwise keep every linear of its role, silently. A role the spec leaves out stays
/// in its source precision, which only a role with `keep_precision` allows.
fn uniform_on_menu(spec: &str, u: &UnitList, menu: Option<&Capabilities>, what: &str) -> StageResult<Recipe> {
    let refuse = |why: String| {
        StageFail::Refused(record::Refusal {
            stage: "allocate".into(),
            missing: vec![format!("{what}: {why}")],
            remedy: "name roles the family serves and the model has, with widths on their menus".into(),
        })
    };
    if let Some(caps) = menu {
        for part in spec.split(',').filter(|s| !s.is_empty()) {
            let role = part.split_once(':').map_or(part, |(r, _)| r);
            caps.menu(role).map_err(|e| refuse(e.to_string()))?;
            if !u.linears().any(|l| l.role == role) {
                return Err(refuse(format!("role `{role}` matches no linear of the model")));
            }
        }
    }
    let r = plan_table::uniform(spec, u).map_err(StageFail::Failed)?;
    on_menu(&r, u, menu, what)?;
    Ok(r)
}

/// A recipe's choices the units do not have.
fn recipe_problems(r: &crate::recipe::Recipe, u: &UnitList) -> Vec<String> {
    let known: std::collections::BTreeSet<&str> = u.linears().map(|l| l.key.as_str()).collect();
    r.choices.keys().filter(|k| !known.contains(k.as_str())).map(|k| format!("`{k}` is not a linear of the model")).collect()
}

pub const RECIPE_HELP: &str =
    "rexl3-sage recipe: recipe files in the YAML layout (a header and a tensors: map), to and from this module's recipes

usage: rexl3-sage recipe import --from FILE.yaml (--model DIR | --units UNITS.json) [--capabilities FILE] --out RECIPE.json
       rexl3-sage recipe export --recipe RECIPE.json --out FILE.yaml
       rexl3-sage recipe check  --recipe FILE (--model DIR | --units UNITS.json) [--capabilities FILE]

import keeps every linear the map does not list as stored, checks every key against the model's units and every width
against the family's capability description, and prints the mean bits and the recipe's SHA-256.";

pub fn recipe(mut argv: impl Iterator<Item = String>) -> ExitCode {
    let sub = argv.next();
    let a =
        match Args::parse(argv, &["from", "out", "recipe", "model", "units", "capabilities"], &["ngram-resident", "no-vision"]) {
            Ok(Parsed::Args(a)) => a,
            Ok(Parsed::Help) => {
                println!("{RECIPE_HELP}");
                return ExitCode::SUCCESS;
            }
            Err(e) => return usage("recipe", RECIPE_HELP, &e),
        };
    let run = || -> StageResult<Value> {
        match sub.as_deref() {
            Some("import") | Some("check") => {
                let (u, _) = units_of(&a)?.ok_or_else(|| StageFail::Failed("--model DIR or --units FILE is required".into()))?;
                let src = a
                    .get("from")
                    .or(a.get("recipe"))
                    .ok_or_else(|| StageFail::Failed("--from FILE (import) or --recipe FILE (check) is required".into()))?;
                let r = plan_table::load_recipe(Path::new(src), &u).map_err(StageFail::Failed)?;
                let probs = recipe_problems(&r, &u);
                if !probs.is_empty() {
                    return Err(record::Refusal {
                        stage: "recipe".into(),
                        missing: probs,
                        remedy: "the recipe names linears this model does not have: wrong model or revision".into(),
                    }
                    .into());
                }
                let caps_text = match a.get("capabilities") {
                    Some(c) => std::fs::read_to_string(c).map_err(|e| StageFail::Failed(format!("{c}: {e}")))?,
                    None if u.model_type == "hy_v4_flash" => crate::hy4_flash::CAPABILITIES.to_string(),
                    None => return Err(StageFail::Failed("--capabilities FILE is required for this family".into())),
                };
                let caps = crate::capability::Capabilities::parse(&caps_text).map_err(|e| StageFail::Failed(e.to_string()))?;
                r.validate(&u, &caps).map_err(|e| {
                    StageFail::Refused(record::Refusal {
                        stage: "recipe".into(),
                        missing: vec![e.to_string()],
                        remedy: "change the widths to ones the family serves".into(),
                    })
                })?;
                let (bits, kept) = r.footprint(&u);
                let q: Vec<&crate::units::LinearSpec> =
                    u.linears().filter(|l| matches!(r.choices.get(&l.key), Some(crate::recipe::Choice::Bits(_)))).collect();
                // the roles whose chosen widths run the slow path of a generic tier
                let slow_path_roles: std::collections::BTreeSet<&str> = u
                    .linears()
                    .filter(
                        |l| matches!(r.choices.get(&l.key), Some(crate::recipe::Choice::Bits(b)) if !caps.is_fast(&l.role, *b)),
                    )
                    .map(|l| l.role.as_str())
                    .collect();
                let qp: u64 = q.iter().map(|l| l.params()).sum();
                if sub.as_deref() == Some("import") {
                    let o = a.need("out").map_err(StageFail::Failed)?;
                    std::fs::write(o, r.to_text())?;
                }
                Ok(
                    json!({"recipe_sha256": r.sha256(), "linears": r.choices.len(), "quantized_linears": q.len(), "mean_bits_quantized": bits as f64 / qp.max(1) as f64,
                    "quantized_bytes_trellis": bits.div_ceil(8), "kept_parameters": kept, "policy": r.policy,
                    "family": caps.family, "capabilities_sha256": caps.sha256, "slow_path_roles": slow_path_roles}),
                )
            }
            Some("export") => {
                let r: crate::recipe::Recipe = parse(Path::new(a.need("recipe").map_err(StageFail::Failed)?))?;
                let o = a.need("out").map_err(StageFail::Failed)?;
                std::fs::write(o, crate::sage_recipe::export(&r, &[]))?;
                Ok(json!({"recipe_sha256": r.sha256(), "out": o}))
            }
            _ => Err(StageFail::Failed("recipe import, export or check".into())),
        }
    };
    match run() {
        Ok(v) => {
            print(&v);
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}

pub const PRESETS_HELP: &str = "rexl3-sage presets regenerate: a family's preset table from advanced runs' receipts

usage: rexl3-sage presets regenerate --family NAME --run DIR [--run DIR ...] [--floor-table FILE ...]
                                     [--levels small=8,balanced=5,quality=3] --out PRESETS.json

  --run     an allocate output folder (frontier.json and receipt.json)
  --levels  per level, the largest mean damage over the floor it accepts; each takes the smallest point that meets it
the same inputs write the same file, byte for byte.";

pub fn presets(mut argv: impl Iterator<Item = String>) -> ExitCode {
    let sub = argv.next();
    let a = match Args::parse(argv, &["family", "run", "floor-table", "levels", "out"], &[]) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{PRESETS_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("presets", PRESETS_HELP, &e),
    };
    if sub.as_deref() == Some("--help") || sub.as_deref() == Some("-h") {
        println!("{PRESETS_HELP}");
        return ExitCode::SUCCESS;
    }
    let run = || -> StageResult<Value> {
        if sub.as_deref() != Some("regenerate") {
            return Err(StageFail::Failed("presets regenerate".into()));
        }
        let fam = a.need("family").map_err(StageFail::Failed)?;
        let levels =
            crate::presets::parse_levels(a.get("levels").unwrap_or("small=8,balanced=5,quality=3")).map_err(StageFail::Failed)?;
        let runs: Vec<PathBuf> = a.all("run").into_iter().map(PathBuf::from).collect();
        let floors: Vec<PathBuf> = a.all("floor-table").into_iter().map(PathBuf::from).collect();
        let v = crate::presets::regenerate(fam, &runs, &floors, &levels).map_err(StageFail::Failed)?;
        let o = a.need("out").map_err(StageFail::Failed)?;
        record::write_json(Path::new(o), &v)?;
        Ok(json!({"out": o, "sha256": record::sha256_path(Path::new(o))?, "levels": v["levels"].as_object().map(|m| m.len())}))
    };
    match run() {
        Ok(v) => {
            print(&v);
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}

/// `rexl3-sage refine --help`: the stages, what a run reads and writes, and the flash record's format.
pub const REFINE_HELP: &str =
    "rexl3-sage refine --stage NAME: optional encode stages around the core encoder (built with --features stages)

usage: rexl3-sage refine --stage down-correction|head-refit --record DIR --source DIR --encoder grid --out DIR
                         [--config FILE] [--layer L ...] [--swiglu-limit X] [--dry-run] [--redo]

  --stage         down-correction: a routed expert's down projection, corrected on the record's routed rows and kept
                  only when the held-out documents score lower; head-refit: the head's stored scales refit on the
                  record's development rows, kept only when held-out KL falls and top-1 holds.
                  router-recalibration has no implementation.
  --record        a flash record folder: record.json, layers/LNN.safetensors, dev.safetensors
                  record.json: {\"schema\": \"rexl3.sage.flash-record.v1\", \"family\": \"hy_v4_flash\",
                    \"dims\": {hidden, latent, expert_inter, experts, layers} (must equal the config),
                    \"layers\": [{\"layer\": L, \"file\": \"layers/LNN.safetensors\", \"experts\": [E ...]}],
                    \"dev\": {\"file\": \"dev.safetensors\", \"rows\": R, \"documents\": D}}
                  layer file, per listed expert E: eEEE.latent F32 [rows, latent], eEEE.weight F32 [rows] (finite),
                  eEEE.doc I32 [rows] (not negative). dev file: hidden F32 [rows, hidden], doc I32 [rows].
                  Every missing file or tensor, dtype, shape and count is named in the refusal.
  --source        the checkpoint folder (safetensors): the stacked expert tensors model.layers.L.mlp.experts.gate_up_proj
                  and down_proj, and lm_head.weight
  --config        the model's config.json (default: SOURCE/config.json)
  --encoder       grid: the CPU verification encoder (8-bit, one scale per output column). Its output is not a pack.
                  core: the GB10 encoder, not wired to refine yet (refused).
  --layer         a layer of the record to refine (repeatable; default: every layer the record holds)
  --swiglu-limit  the family's activation limit for the routed activations (default: the config's
                  text_config.swiglu_limit when it has one, else none)
  --dry-run       check the record, the config and the source, print the plan, write nothing
  --redo          run again into an output folder made from other inputs

writes OUT/refine.json (decisions, held-out errors, status, and the bit-identity check against the plain encode),
OUT/shipped.safetensors (the shipped encodes), OUT/receipt.json (inputs by SHA-256, figures with their method) and
OUT/stage.json (resume state). exit: 0 done, 1 failed, 2 usage, 4 refused (every problem is named; nothing is written).";

pub fn refine(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &["stage", "record", "source", "config", "out", "encoder", "layer", "swiglu-limit"],
        &["dry-run", "redo"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{REFINE_HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("refine", REFINE_HELP, &e),
    };
    #[cfg(feature = "stages")]
    return crate::refine::cli::run(&a);
    #[cfg(not(feature = "stages"))]
    {
        let (code, text) = crate::refine::answer(a.get("stage"));
        eprintln!("{text}");
        ExitCode::from(code)
    }
}
