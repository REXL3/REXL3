//! `rexl3-quant stats`: the statistic inventory of a recipe, and the refusal an encode makes while a group is uncovered.
//!
//! For each group the recipe quantizes, per layer, the family adapter names the input statistic its encode needs and the
//! capture step that records it ([`super::family::StatNeed`]). This stage reads the capture folders' headers only
//! (`capture.json` and the `hessians.safetensors` header, never the statistics themselves) and reports, per group and
//! layer, what is there, what is missing, and which step provides it. Routed experts under the row floor need the
//! layer's pooled statistic (`--cold pooled`) or more rows (`--cold refuse`).
//!
//! [`preflight`] is the same check as a library call: the encode commands call it first and refuse by name, so no
//! encode starts on a statistic that is not there. Both capture layouts are read: `hy4-capture`'s `layer-NN/` and the
//! shared format's `m<N>/` (with `layer` in `capture.json`).

use super::args::{Args, Parsed};
use super::family::{adapter_for, FamilyAdapter, Provider, RecipeNeeds, StatNeed};
use super::record::{self, Refusal, StageFail, StageResult};
use super::{fail, print, read_config, usage};
use crate::hy_v4_flash::coverage::ColdPolicy;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// What one capture layer folder holds: statistic name -> (rows, width from the header).
#[derive(Clone, Debug, Default)]
pub struct LayerStats {
    pub dir: PathBuf,
    pub stats: BTreeMap<String, (u64, Option<usize>)>,
    pub routing: Vec<u64>,
}

/// The layer folders of one or more capture folders, by layer. A later folder adds statistics to a layer an earlier
/// one holds (the second pass beside the first).
pub fn read_captures(dirs: &[PathBuf]) -> StageResult<BTreeMap<usize, LayerStats>> {
    let mut out: BTreeMap<usize, LayerStats> = BTreeMap::new();
    for d in dirs {
        let mut found = 0;
        // a capture root holds layer folders; a layer folder itself is read as one
        let mut entries: Vec<PathBuf> = if d.join("capture.json").exists() {
            vec![d.clone()]
        } else {
            std::fs::read_dir(d)
                .map_err(|e| StageFail::Failed(format!("{}: {e}", d.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.join("capture.json").exists())
                .collect()
        };
        entries.sort();
        for p in entries {
            let info: Value = serde_json::from_str(&std::fs::read_to_string(p.join("capture.json"))?)
                .map_err(|e| StageFail::Failed(format!("{}: capture.json: {e}", p.display())))?;
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let layer = info["layer"]
                .as_u64()
                .map(|l| l as usize)
                .or_else(|| name.strip_prefix("layer-").and_then(|n| n.parse().ok()))
                // the shared capture format numbers modules from 1; a module past the decoder layers holds the head
                .or_else(|| info["module"].as_u64().and_then(|m| m.checked_sub(1)).map(|l| l as usize));
            let Some(layer) = layer else { continue };
            found += 1;
            let headers = p.join("hessians.safetensors");
            let src = if headers.exists() {
                Some(
                    crate::source::Source::open(&headers)
                        .map_err(|e| StageFail::Failed(format!("{}: {e}", headers.display())))?,
                )
            } else {
                None
            };
            let e = out.entry(layer).or_default();
            e.dir = p.clone();
            for (k, q) in info["qmaps"].as_object().into_iter().flatten() {
                let rows = q["count"].as_u64().unwrap_or(0);
                let width = src.as_ref().and_then(|s| s.shape(k)).filter(|s| s.len() == 2 && s[0] == s[1]).map(|s| s[0]);
                e.stats.insert(k.clone(), (rows, width));
            }
            if let Some(r) = info["routing_counts"].as_array() {
                if !r.is_empty() {
                    e.routing = r.iter().map(|v| v.as_u64().unwrap_or(0)).collect();
                }
            }
        }
        if found == 0 {
            return Err(StageFail::Failed(format!(
                "{}: no capture layer folders (layer-NN/ or m<N>/ with capture.json)",
                d.display()
            )));
        }
    }
    Ok(out)
}

/// `<layer_mlp_prefix>.experts.<E>.input` / `.mid` of a MiniCPM5 routed expert statistic.
fn minicpm5_expert_statistic(statistic: &str) -> Option<(&str, usize, &str)> {
    let (base, rest) = statistic.rsplit_once(".experts.")?;
    let (expert, kind) = rest.split_once('.')?;
    let expert = expert.parse().ok()?;
    matches!(kind, "input" | "mid").then_some((base, expert, kind))
}

/// One missing statistic.
#[derive(Clone, Debug, PartialEq)]
pub struct Missing {
    pub need: StatNeed,
    pub why: String,
}

/// The inventory: every need, and what is missing.
pub struct Inventory {
    pub needs: Vec<StatNeed>,
    pub missing: Vec<Missing>,
    /// layer -> experts that read the pooled statistic
    pub pooled: BTreeMap<usize, Vec<usize>>,
}

/// Checks the needs against the captures.
pub fn inventory(
    needs: Vec<StatNeed>,
    caps: &BTreeMap<usize, LayerStats>,
    floor: u64,
    cold: ColdPolicy,
    only_layer: Option<usize>,
) -> Inventory {
    let needs: Vec<StatNeed> = needs.into_iter().filter(|n| only_layer.is_none() || n.layer == only_layer).collect();
    let last = caps.keys().next_back().copied();
    let mut missing = Vec::new();
    let mut pooled: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let miss = |n: &StatNeed, why: String| Missing { need: n.clone(), why };
    for n in &needs {
        if let Provider::NotYet(how) = &n.provider {
            missing.push(miss(n, format!("not recorded: {how}")));
            continue;
        }
        // the head's statistic is kept with the last layer
        let layer = n.layer.or(last);
        let Some(ls) = layer.and_then(|l| caps.get(&l)) else {
            missing.push(miss(
                n,
                format!("no capture folder holds layer {}", n.layer.map(|l| l.to_string()).unwrap_or("(last)".into())),
            ));
            continue;
        };
        let look = |s: &str| ls.stats.get(s).copied();
        if let Some((base, e, kind)) = minicpm5_expert_statistic(&n.statistic) {
            if let Some((rows, _)) = look(&n.statistic) {
                // each statistic's rank floor is its own width (2048 at the expert input, 512 at its activation); a
                // lower explicit --floor still relaxes it
                let need_rows = floor.min(n.k as u64);
                if rows < need_rows {
                    match cold {
                        ColdPolicy::Pooled => {
                            let prior = match kind {
                                "input" => look(&format!("{base}.input"))
                                    .is_some_and(|(r, width)| r > 0 && width.is_none_or(|width| width == n.k)),
                                _ => {
                                    let prefix = format!("{base}.experts.");
                                    ls.stats
                                        .iter()
                                        .filter(|(q, _)| q.starts_with(&prefix) && q.ends_with(".mid"))
                                        .map(|(_, (r, _))| *r)
                                        .sum::<u64>()
                                        > 0
                                }
                            };
                            if prior {
                                let xs = pooled.entry(layer.unwrap_or(0)).or_default();
                                if !xs.contains(&e) {
                                    xs.push(e);
                                }
                            } else {
                                missing.push(miss(
                                    n,
                                    format!(
                                        "{rows} rows < floor {need_rows} and the layer has no {} prior statistic",
                                        if kind == "input" { "pre-router input" } else { "pooled expert activation" }
                                    ),
                                ));
                            }
                        }
                        ColdPolicy::Refuse => missing.push(miss(
                            n,
                            format!(
                                "{rows} rows < floor {need_rows} (cold expert; --cold pooled shrinks it toward the layer prior)"
                            ),
                        )),
                    }
                    continue;
                }
            }
        }
        if let Some(e) = n.statistic.strip_prefix("expert_act.").and_then(|e| e.parse::<usize>().ok()) {
            let rows = look(&n.statistic).map(|x| x.0).or_else(|| ls.routing.get(e).copied()).unwrap_or(0);
            if rows < floor {
                match cold {
                    ColdPolicy::Pooled => match look("expert_act.pooled") {
                        Some(_) => pooled.entry(layer.unwrap_or(0)).or_default().push(e),
                        None => {
                            missing.push(miss(n, format!("{rows} rows < floor {floor} and the layer has no `expert_act.pooled`")))
                        }
                    },
                    ColdPolicy::Refuse => missing.push(miss(
                        n,
                        format!("{rows} rows < floor {floor} (cold expert; --cold pooled uses the layer's pooled statistic)"),
                    )),
                }
                continue;
            }
        }
        match look(&n.statistic) {
            None => missing.push(miss(n, format!("`{}` is not in {}", n.statistic, ls.dir.display()))),
            Some((_, Some(k))) if k != n.k => {
                missing.push(miss(n, format!("`{}` is {k} wide, the encode needs {}", n.statistic, n.k)))
            }
            Some((0, _)) => missing.push(miss(n, format!("`{}` has no rows", n.statistic))),
            Some(_) => {}
        }
    }
    Inventory { needs, missing, pooled }
}

impl Inventory {
    /// The refusal of an encode while anything is missing: grouped by the step that provides it.
    pub fn refusal(&self, stage: &str) -> Option<Refusal> {
        if self.missing.is_empty() {
            return None;
        }
        let mut by_step: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for m in &self.missing {
            let step = match &m.need.provider {
                _ if m.why.contains("< floor") => "under the row floor (add calibration rows, or --cold pooled)".to_string(),
                Provider::Step(s) => format!("recorded by {s}"),
                Provider::NotYet(_) => "no capture step yet".into(),
            };
            by_step.entry(step).or_default().push(format!(
                "{} layer {}: {} reads `{}`: {}",
                m.need.group,
                m.need.layer.map(|l| l.to_string()).unwrap_or("-".into()),
                m.need.readers,
                m.need.statistic,
                m.why
            ));
        }
        let mut lines = Vec::new();
        let mut remedy = Vec::new();
        for (step, l) in &by_step {
            remedy.push(format!("{} statistic(s) {step}", l.len()));
            lines.extend(l.iter().take(8).cloned());
            if l.len() > 8 {
                lines.push(format!("... {} more {step}", l.len() - 8));
            }
        }
        Some(Refusal {
            stage: stage.into(),
            missing: lines,
            remedy: format!(
                "{} uncovered: {}. Run the named capture step, add calibration rows, or leave the group out of the recipe.",
                self.missing.len(),
                remedy.join("; ")
            ),
        })
    }

    pub fn summary(&self) -> Value {
        let mut groups: BTreeMap<String, (usize, usize, BTreeSet<String>)> = BTreeMap::new();
        for n in &self.needs {
            let e = groups.entry(n.group.clone()).or_default();
            e.0 += 1;
            e.2.insert(
                n.statistic.split('.').next().unwrap_or("").to_string() + if n.statistic.contains('.') { ".*" } else { "" },
            );
        }
        for m in &self.missing {
            groups.entry(m.need.group.clone()).or_default().1 += 1;
        }
        json!({
            "needs": self.needs.len(),
            "missing": self.missing.len(),
            "groups": groups.iter().map(|(g, (n, m, s))| (g.clone(), json!({"statistics": n, "missing": m, "names": s}))).collect::<serde_json::Map<_, _>>(),
            "experts_on_pooled": self.pooled.iter().map(|(l, e)| (l.to_string(), json!(e.len()))).collect::<serde_json::Map<_, _>>(),
            "first_missing": self.missing.iter().take(20).map(|m| json!({"group": m.need.group, "layer": m.need.layer, "statistic": m.need.statistic, "why": m.why, "provider": m.need.provider})).collect::<Vec<_>>(),
        })
    }
}

/// The recipe's needs from `GROUP=BITS,...` (the `hy4-pack convert` form) or a JSON recipe whose `choices` name tensors.
pub fn needs_of(recipe: Option<&str>, per_expert_gate_up: bool, attention_other: bool) -> StageResult<RecipeNeeds> {
    let mut n = RecipeNeeds { per_expert_gate_up, attention_other, ..Default::default() };
    let Some(r) = recipe else { return Ok(n) };
    if Path::new(r).exists() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(r)?)?;
        for (k, c) in v["choices"].as_object().ok_or_else(|| StageFail::Failed(format!("{r}: no `choices`")))? {
            if c == "keep" {
                continue;
            }
            n.quantized.insert(group_of_key(k).to_string());
        }
    } else {
        for part in r.split(',').filter(|s| !s.is_empty()) {
            let (g, _) = part.split_once('=').ok_or_else(|| StageFail::Failed(format!("--recipe `{part}`: GROUP=BITS")))?;
            n.quantized.insert(g.to_string());
        }
    }
    if n.quantized.contains("attention_other") {
        n.attention_other = true;
    }
    Ok(n)
}

/// Recipe groups the family does not know: a refusal, never a silent pass.
pub fn unknown_groups(f: &dyn FamilyAdapter, needs: &RecipeNeeds) -> Option<Refusal> {
    let bad: Vec<String> = needs
        .quantized
        .iter()
        .filter(|g| !f.recipe_groups().contains(&g.as_str()))
        .map(|g| format!("recipe group `{g}` is not a group of `{}`", f.family()))
        .collect();
    (!bad.is_empty()).then(|| Refusal {
        stage: "encode".into(),
        missing: bad,
        remedy: format!("the groups of `{}` are: {}", f.family(), f.recipe_groups().join(", ")),
    })
}

/// The Hy4 flash recipe group of a tensor key.
pub fn group_of_key(k: &str) -> &'static str {
    if k.starts_with("lm_head") {
        "head"
    } else if k.contains("dfly") || k.contains("mtp") {
        "drafter"
    } else if k.contains(".mlp.experts.") {
        "routed_experts"
    } else if k.contains("shared_experts") {
        "shared_expert"
    } else if k.contains("routed_expert_down_proj") || k.contains("routed_expert_up_proj") {
        "latent_projections"
    } else if k.starts_with("model.layers.0.self_attn.") {
        "attention_other"
    } else if k.ends_with("linear_gate") || k.ends_with("q_b_proj") || k.ends_with("o_proj") {
        "attention_large"
    } else if k.contains("self_attn.") {
        "attention_other"
    } else if k.contains(".mlp.") {
        "dense_mlp"
    } else {
        "other"
    }
}

/// The encode refusal as one call: needs of the recipe against the captures, for one layer or all.
pub fn preflight(
    f: &dyn FamilyAdapter,
    needs: &RecipeNeeds,
    captures: &[PathBuf],
    floor: u64,
    cold: ColdPolicy,
    layer: Option<usize>,
    stage: &str,
) -> StageResult<Inventory> {
    if let Some(r) = unknown_groups(f, needs) {
        return Err(r.into());
    }
    let caps = read_captures(captures)?;
    let inv = inventory(f.stat_needs(needs), &caps, floor, cold, layer);
    match inv.refusal(stage) {
        Some(r) => Err(r.into()),
        None => Ok(inv),
    }
}

pub const HELP: &str =
    "rexl3-quant stats: which statistic each quantized group needs, whether the capture holds it, and which step records it

usage: rexl3-quant stats --model DIR --capture DIR [--capture DIR ...] [--recipe GROUP=BITS,... | --recipe RECIPE.json]
                         [--per-expert-gate-up] [--attention-other] [--floor ROWS] [--cold refuse|pooled] [--layer N]
                         [--out FILE] [--dry-run]

  --model      the source folder (config.json names the family)
  --capture    a capture folder (layer-NN/ or m<N>/); repeat for the second pass
  --recipe     the groups the recipe quantizes (routed_experts always); a JSON recipe's tensor keys are mapped to groups
  --floor      rows an expert needs for its own statistic (default: the input width)
  --cold       experts under the floor: refuse (default) or use the layer's pooled statistic
reads capture.json files and safetensors headers only. exit 0 covered, 4 something is uncovered (named, with the step
that records it), 1 failed.";

pub fn command(argv: impl Iterator<Item = String>) -> ExitCode {
    let a = match Args::parse(
        argv,
        &["model", "capture", "recipe", "floor", "cold", "layer", "out"],
        &["per-expert-gate-up", "attention-other", "dry-run"],
    ) {
        Ok(Parsed::Args(a)) => a,
        Ok(Parsed::Help) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(e) => return usage("stats", HELP, &e),
    };
    match run(&a) {
        Ok(c) => c,
        Err(e) => fail(e),
    }
}

fn run(a: &Args) -> StageResult<ExitCode> {
    let model = PathBuf::from(a.need("model").map_err(StageFail::Failed)?);
    let f = adapter_for(&read_config(&model)?).map_err(StageFail::Failed)?;
    let captures: Vec<PathBuf> = a.all("capture").into_iter().map(PathBuf::from).collect();
    if captures.is_empty() {
        return Err(StageFail::Failed("--capture DIR is required".into()));
    }
    let needs = needs_of(a.get("recipe"), a.flag("per-expert-gate-up"), a.flag("attention-other"))?;
    if let Some(r) = unknown_groups(f.as_ref(), &needs) {
        return Err(r.into());
    }
    let k = f
        .stat_needs(&RecipeNeeds::default())
        .iter()
        .filter(|n| n.statistic.starts_with("expert_act.") || minicpm5_expert_statistic(&n.statistic).is_some())
        .map(|n| n.k)
        .max()
        .unwrap_or(1);
    let floor: u64 = a.num("floor", crate::hy_v4_flash::coverage::rank_floor(k)).map_err(StageFail::Failed)?;
    let cold = match a.get("cold").unwrap_or("refuse") {
        "refuse" => ColdPolicy::Refuse,
        "pooled" => ColdPolicy::Pooled,
        c => return Err(StageFail::Failed(format!("--cold `{c}`: refuse or pooled"))),
    };
    let layer = match a.get("layer") {
        Some(l) => Some(l.parse::<usize>().map_err(|_| StageFail::Failed(format!("--layer `{l}`")))?),
        None => None,
    };
    if a.flag("dry-run") {
        print(&record::plan(
            "stats",
            &captures.iter().map(|c| c.display().to_string()).collect::<Vec<_>>(),
            &[a.get("out").unwrap_or("(stdout)").to_string()],
            &[format!("{} statistic needs; headers only", f.stat_needs(&needs).len())],
        ));
        return Ok(ExitCode::SUCCESS);
    }
    let caps = read_captures(&captures)?;
    let inv = inventory(f.stat_needs(&needs), &caps, floor, cold, layer);
    let mut v = inv.summary();
    v["family"] = json!(f.family());
    v["floor"] = json!(floor);
    v["layers_in_capture"] = json!(caps.len());
    if let Some(o) = a.get("out") {
        record::write_json(Path::new(o), &v)?;
    }
    print(&v);
    match inv.refusal("encode") {
        Some(r) => {
            eprintln!("{r}");
            Ok(ExitCode::from(4))
        }
        None => Ok(ExitCode::SUCCESS),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advanced::family::Tiny;

    fn write_layer(d: &Path, l: usize, qmaps: &[(&str, u64)], routing: &[u64]) {
        let p = d.join(format!("layer-{l:02}"));
        std::fs::create_dir_all(&p).unwrap();
        let q: serde_json::Map<String, Value> = qmaps.iter().map(|(n, c)| (n.to_string(), json!({"count": c, "k": 8}))).collect();
        std::fs::write(p.join("capture.json"), json!({"layer": l, "qmaps": q, "routing_counts": routing}).to_string()).unwrap();
    }

    #[test]
    fn uncovered_groups_are_refused_by_name_with_their_step() {
        let d = std::env::temp_dir().join(format!("stats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        write_layer(&d, 0, &[("latent_in", 100)], &[50, 2]);
        write_layer(&d, 1, &[("latent_in", 100), ("attn.hidden", 100)], &[50, 50]);
        let t = Tiny { layers: 2, experts: 2, top: 1, k: 8 };
        let caps = read_captures(std::slice::from_ref(&d)).unwrap();
        let ok = inventory(t.stat_needs(&RecipeNeeds::default()), &caps, 8, ColdPolicy::Refuse, None);
        assert!(ok.missing.is_empty() && ok.refusal("encode").is_none());
        let with_lin = RecipeNeeds { quantized: ["linears".to_string()].into(), ..Default::default() };
        let inv = inventory(t.stat_needs(&with_lin), &caps, 8, ColdPolicy::Refuse, None);
        let r = inv.refusal("encode").unwrap();
        assert_eq!(inv.missing.len(), 1);
        assert!(r.missing[0].contains("linears layer 0") && r.missing[0].contains("attn.hidden"), "{r}");
        assert!(r.remedy.contains("recorded by tiny capture --attention"), "{r}");
        // only layer 1 asked for: covered
        assert!(inventory(t.stat_needs(&with_lin), &caps, 8, ColdPolicy::Refuse, Some(1)).missing.is_empty());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn hy4_flash_cold_experts_need_the_pooled_statistic_or_rows() {
        let d = std::env::temp_dir().join(format!("stats-h-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let c: Value = serde_json::from_str(include_str!("../../testdata/hy_v4_flash/config_excerpt.json")).unwrap();
        let mut c = c;
        c["text_config"]["num_experts_per_tok"] = 16.into();
        let f = super::super::family::HyV4Flash::from_config(&c).unwrap();
        let mut q: Vec<(String, u64)> = (0..512).map(|e| (format!("expert_act.{e}"), if e == 7 { 3 } else { 2000 })).collect();
        q.push(("latent_in".into(), 99));
        let qr: Vec<(&str, u64)> = q.iter().map(|(a, b)| (a.as_str(), *b)).collect();
        write_layer(&d, 3, &qr, &[]);
        let caps = read_captures(std::slice::from_ref(&d)).unwrap();
        let inv = inventory(f.stat_needs(&RecipeNeeds::default()), &caps, 1536, ColdPolicy::Refuse, Some(3));
        assert_eq!(inv.missing.len(), 1);
        assert!(inv.missing[0].why.contains("3 rows < floor 1536"));
        let inv = inventory(f.stat_needs(&RecipeNeeds::default()), &caps, 1536, ColdPolicy::Pooled, Some(3));
        assert!(inv.missing[0].why.contains("no `expert_act.pooled`"));
        let pe = inventory(
            f.stat_needs(&RecipeNeeds { per_expert_gate_up: true, ..Default::default() }),
            &caps,
            1,
            ColdPolicy::Refuse,
            Some(3),
        );
        assert!(pe.refusal("encode").unwrap().remedy.contains("no capture step yet"));
        assert_eq!(group_of_key("model.layers.4.self_attn.q_b_proj"), "attention_large");
        assert_eq!(group_of_key("model.dfly_layers.0.mlp.down_proj"), "drafter");
        std::fs::remove_dir_all(&d).ok();
    }
}
