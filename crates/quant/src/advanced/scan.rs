//! The KL attribution scan (`rexl3-quant scan`): where a pack's loss comes from, measured on the model's output.
//!
//! A scan runs the reference forward of a family on development rows with a pack's decoded weights substituted for chosen
//! groups (routed experts, the other linears, the head, blocks by depth), and reports for each configuration the KL from
//! the reference's logits to the run's, with row-bootstrap intervals, top-1 agreement and the next-token log-probability.
//! With a floor (the same reference in a second precision, or a floor table from `rexl3-quant floor`) each damage is also
//! given as a multiple of the floor, per kind of row. This is the engine form of `tools/quant_attribution/scan.py`
//! (the same rows, configurations, selectors, control and additivity check); the arithmetic matches it to the last bit of
//! the point estimates (`tests/advanced_cli.rs` runs both on the tool's synthetic family).
//!
//! **Backends** produce the logits ([`Backend`]):
//! - `files`: a folder `DIR/<config>/<row>.npy` written by any producer: the shared tool's adapters through
//!   `tools/quant_attribution/emit.py` (the Hy4 adapter there runs the transformers reference), or a host reference;
//! - `python`: runs `emit.py` with a shared-tool adapter, then reads its folder (wrapping the tool as it is);
//! - `tiny`: the synthetic family of the shared tool's tests, in Rust;
//! - `served`: a served pack's `prompt_logprobs` (top-k only). Its KL is over the served top-k tokens with both
//!   distributions renormalised there; it is a different method, labelled so and never pooled with full-vocabulary KL;
//! - `host`: a family's host reference in this build. Hy4 flash's host forward is not in this build yet; the backend
//!   refuses by name and points at `files`.

use super::boot::{self, pooled};
use super::family::{FamilyAdapter, ScanGroup};
use super::npy;
use super::record::{Figure, Label, Refusal, StageFail, StageResult};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// A development row.
#[derive(Clone, Debug)]
pub struct Row {
    pub id: String,
    pub kind: String,
    pub tokens: Vec<i64>,
    /// scored positions: the logits after token p score token p + 1
    pub positions: Vec<usize>,
}

impl Row {
    pub fn next_tokens(&self) -> Vec<Option<usize>> {
        self.positions.iter().map(|&p| self.tokens.get(p + 1).map(|t| *t as usize)).collect()
    }
}

/// Reads `rows.json` (the shared tool's format): `[{"id", "kind", "tokens": [...] or "x.npy", "positions": [...] or "stride": n}]`.
pub fn load_rows(path: &Path) -> StageResult<Vec<Row>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let base = path.parent().unwrap_or(Path::new("."));
    let arr = v.as_array().ok_or_else(|| StageFail::Failed(format!("{}: not a list of rows", path.display())))?;
    let mut out = Vec::new();
    for x in arr {
        let id = x["id"].as_str().ok_or_else(|| StageFail::Failed(format!("{}: a row has no id", path.display())))?.to_string();
        let tokens: Vec<i64> = match &x["tokens"] {
            Value::String(p) => {
                let p = if Path::new(p).is_absolute() { PathBuf::from(p) } else { base.join(p) };
                npy::read(&p)?.data.iter().map(|t| *t as i64).collect()
            }
            Value::Array(a) => a.iter().map(|t| t.as_i64().unwrap_or(-1)).collect(),
            _ => return Err(StageFail::Failed(format!("row {id}: no tokens"))),
        };
        if tokens.iter().any(|t| *t < 0) {
            return Err(StageFail::Failed(format!("row {id}: a token id is not a non-negative integer")));
        }
        let positions: Vec<usize> = match &x["positions"] {
            Value::Array(a) => a.iter().map(|p| p.as_u64().unwrap_or(u64::MAX) as usize).collect(),
            _ => {
                let s = x["stride"].as_u64().unwrap_or(1).max(1) as usize;
                (0..tokens.len().saturating_sub(1)).step_by(s).collect()
            }
        };
        if positions.is_empty() || positions.iter().any(|p| *p >= tokens.len()) {
            return Err(StageFail::Failed(format!("row {id}: scored positions must be inside the row and not empty")));
        }
        out.push(Row { id, kind: x["kind"].as_str().unwrap_or("text").to_string(), tokens, positions });
    }
    if out.is_empty() {
        return Err(StageFail::Failed(format!("{}: no rows", path.display())));
    }
    let ids: BTreeSet<&str> = out.iter().map(|r| r.id.as_str()).collect();
    if ids.len() != out.len() {
        return Err(StageFail::Failed(format!("{}: row ids are not unique", path.display())));
    }
    Ok(out)
}

/// Resolves selectors to group names: a group name, a kind (`routed_experts`), a kind over a layer range
/// (`routed_experts@20-41`), or a range of a stacked group (`L3.routed_experts[0:64]`).
pub fn select(groups: &[ScanGroup], selectors: &[String]) -> Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    for s in selectors {
        if groups.iter().any(|g| &g.name == s) {
            out.insert(s.clone());
            continue;
        }
        if let Some((base, rest)) = s.split_once('[') {
            if groups.iter().any(|g| g.name == base) {
                let ok = rest
                    .strip_suffix(']')
                    .and_then(|r| r.split_once(':'))
                    .is_some_and(|(a, b)| matches!((a.parse::<usize>(), b.parse::<usize>()), (Ok(a), Ok(b)) if a < b));
                if !ok {
                    return Err(format!("selector `{s}`: bad range"));
                }
                out.insert(s.clone());
                continue;
            }
        }
        let (kind, range) = match s.split_once('@') {
            Some((k, r)) => {
                let (a, b) = r.split_once('-').ok_or_else(|| format!("selector `{s}`: a range is `kind@A-B`"))?;
                let a: usize = a.parse().map_err(|_| format!("selector `{s}`: bad range"))?;
                let b: usize = b.parse().map_err(|_| format!("selector `{s}`: bad range"))?;
                (k, Some((a, b)))
            }
            None => (s.as_str(), None),
        };
        let hit: Vec<&ScanGroup> = groups
            .iter()
            .filter(|g| g.kind == kind && range.is_none_or(|(a, b)| g.layer.is_some_and(|l| a <= l && l <= b)))
            .collect();
        if hit.is_empty() {
            return Err(format!("selector `{s}` matches no group"));
        }
        out.extend(hit.into_iter().map(|g| g.name.clone()));
    }
    Ok(out)
}

/// Reads `configs.json`: `{name: [selectors]}` with `CTRL: []` required.
pub fn load_configs(path: &Path, groups: &[ScanGroup]) -> StageResult<BTreeMap<String, BTreeSet<String>>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let m = v.as_object().ok_or_else(|| StageFail::Failed(format!("{}: not an object of configurations", path.display())))?;
    if !m.get("CTRL").and_then(Value::as_array).is_some_and(|a| a.is_empty()) {
        return Err(Refusal {
            stage: "scan".into(),
            missing: vec!["configs.json has no `CTRL: []`".into()],
            remedy: "add the control (the empty set): it must reproduce the reference, or nothing else is trusted".into(),
        }
        .into());
    }
    let mut out = BTreeMap::new();
    for (k, sels) in m {
        let sels: Vec<String> =
            sels.as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default();
        out.insert(k.clone(), select(groups, &sels).map_err(|e| StageFail::Failed(format!("config `{k}`: {e}")))?);
    }
    Ok(out)
}

/// The logits of one row at its scored positions: full vocabulary, or a served top-k.
pub enum Logits {
    Full(npy::Array),
    /// per scored position, as the server reports it (see [`served_positions`])
    TopK(Vec<TopKPos>),
}

/// One scored position as a served response gives it: the top-k as (token, log-probability), and the exact
/// log-probability of the token that follows, which the server gives whether or not that token is in the top-k.
#[derive(Clone, Debug, PartialEq)]
pub struct TopKPos {
    pub top: Vec<(usize, f64)>,
    pub next: f64,
}

/// Where a scan's logits come from.
pub trait Backend {
    fn name(&self) -> String;
    /// the method text of the KL this backend's logits give
    fn method(&self) -> String;
    /// calls `sink(config, row, logits)` for every configuration and row
    fn run(
        &mut self,
        rows: &[Row],
        configs: &BTreeMap<String, BTreeSet<String>>,
        sink: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()>;
}

/// Reads a logits file of a row: `DIR/<row>.npy` or `DIR/<row>/logits.npy`.
pub fn read_row_logits(dir: &Path, row: &Row) -> StageResult<npy::Array> {
    for p in [dir.join(format!("{}.npy", row.id)), dir.join(&row.id).join("logits.npy")] {
        if p.exists() {
            let a = npy::read(&p)?;
            return at_positions(a, row).map_err(StageFail::Failed);
        }
    }
    if dir.extension().is_some_and(|e| e == "safetensors") {
        return Err(StageFail::Failed(format!(
            "{}: safetensors logits are not read here; write one <row>.npy per row",
            dir.display()
        )));
    }
    Err(StageFail::Failed(format!("{}: no logits for row {}", dir.display(), row.id)))
}

/// A row's logits at its scored positions: the file holds exactly those positions, in order, or every position.
fn at_positions(a: npy::Array, row: &Row) -> Result<npy::Array, String> {
    let n = a.rows();
    if a.shape.len() != 2 {
        return Err(format!("row {}: logits are {:?}, expected [positions, vocab]", row.id, a.shape));
    }
    if n == row.positions.len() {
        return Ok(a);
    }
    if n > *row.positions.iter().max().unwrap_or(&0) {
        let w = a.cols();
        let mut data = Vec::with_capacity(row.positions.len() * w);
        for &p in &row.positions {
            data.extend_from_slice(a.row(p));
        }
        return Ok(npy::Array { shape: vec![row.positions.len(), w], data });
    }
    Err(format!("row {}: {n} logit rows fit neither the {} scored positions nor every position", row.id, row.positions.len()))
}

/// `files`: `DIR/<config>/<row>.npy`.
pub struct Files(pub PathBuf);

impl Backend for Files {
    fn name(&self) -> String {
        format!("files {}", self.0.display())
    }
    fn method(&self) -> String {
        "KL(reference || run) in float64 over the full vocabulary, logits from files".into()
    }
    fn run(
        &mut self,
        rows: &[Row],
        configs: &BTreeMap<String, BTreeSet<String>>,
        sink: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()> {
        for c in configs.keys() {
            for r in rows {
                sink(c, &r.id, Logits::Full(read_row_logits(&self.0.join(c), r)?))?;
            }
        }
        Ok(())
    }
}

/// `served`: `DIR/<config>/<row>.json`, a served response holding `prompt_logprobs` as `/v1/completions` returns it (see
/// [`served_positions`]).
pub struct Served(pub PathBuf);

impl Backend for Served {
    fn name(&self) -> String {
        format!("served {}", self.0.display())
    }
    fn method(&self) -> String {
        "top-k KL: reference and served distributions renormalised over the served top-k tokens, float64; \
         NOT comparable to full-vocabulary KL"
            .into()
    }
    fn run(
        &mut self,
        rows: &[Row],
        configs: &BTreeMap<String, BTreeSet<String>>,
        sink: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()> {
        for c in configs.keys() {
            for r in rows {
                let p = self.0.join(c).join(format!("{}.json", r.id));
                let v: Value = serde_json::from_str(
                    &std::fs::read_to_string(&p).map_err(|e| StageFail::Failed(format!("{}: {e}", p.display())))?,
                )?;
                let out = served_positions(&v, r).map_err(|e| StageFail::Failed(format!("{}: {e}", p.display())))?;
                sink(c, &r.id, Logits::TopK(out))?;
            }
        }
        Ok(())
    }
}

/// The scored positions of a row, read from a served response's `prompt_logprobs` as `/v1/completions` returns it: one
/// entry per prompt token, entry 0 null. The distribution after token `p` (which scores token `p + 1`) is in entry
/// `p + 1`: its top-k in `top_ids`/`top_logprobs`, and the exact log-probability of the following token in `logprob`.
/// The served request must be the row's tokens: entry `i` must name the row's token `i`, and the list must have one
/// entry per token. A position with no entry (the last token) is refused by name.
pub fn served_positions(v: &Value, row: &Row) -> Result<Vec<TopKPos>, String> {
    let list = v["prompt_logprobs"].as_array().ok_or("no prompt_logprobs")?;
    if list.len() != row.tokens.len() {
        return Err(format!("row {}: {} prompt_logprobs entries for {} tokens", row.id, list.len(), row.tokens.len()));
    }
    let finite = |x: &Value, what: &str, e: usize| -> Result<f64, String> {
        x.as_f64().filter(|x| x.is_finite()).ok_or_else(|| format!("row {}: entry {e} has no finite {what}", row.id))
    };
    row.positions
        .iter()
        .map(|&p| {
            let e = p + 1;
            let entry = match list.get(e) {
                Some(x) if x.is_object() => x,
                _ => {
                    return Err(format!(
                        "row {}: position {p} is the last token of the row, and the served response has no entry for it",
                        row.id
                    ))
                }
            };
            let tok = entry["token_id"].as_u64().ok_or_else(|| format!("row {}: entry {e} has no token_id", row.id))?;
            if tok != row.tokens[e] as u64 {
                return Err(format!(
                    "row {}: entry {e} names token {tok}, the row's token {e} is {}: the served request is not the row's tokens",
                    row.id, row.tokens[e]
                ));
            }
            let ids = entry["top_ids"].as_array().ok_or_else(|| format!("row {}: entry {e} has no top_ids", row.id))?;
            let lps = entry["top_logprobs"].as_array().ok_or_else(|| format!("row {}: entry {e} has no top_logprobs", row.id))?;
            if ids.is_empty() || ids.len() != lps.len() {
                return Err(format!("row {}: entry {e} has {} top ids and {} top logprobs", row.id, ids.len(), lps.len()));
            }
            let top = ids
                .iter()
                .zip(lps)
                .map(|(i, l)| {
                    let i = i.as_u64().ok_or_else(|| format!("row {}: entry {e} has a top id that is not an integer", row.id))?;
                    Ok((i as usize, finite(l, "top logprob", e)?))
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(TopKPos { top, next: finite(&entry["logprob"], "logprob", e)? })
        })
        .collect()
}

/// `python`: the shared tool's `emit.py` with one of its adapters writes a `files` folder, which is then read.
pub struct Python {
    pub tool: PathBuf,
    pub adapter: String,
    pub adapter_args: PathBuf,
    pub rows: PathBuf,
    pub configs: PathBuf,
    pub out: PathBuf,
    pub python: String,
}

impl Backend for Python {
    fn name(&self) -> String {
        format!("python {} adapter {}", self.tool.display(), self.adapter)
    }
    fn method(&self) -> String {
        format!(
            "KL(reference || run) in float64 over the full vocabulary, logits from the shared tool's `{}` adapter",
            self.adapter
        )
    }
    fn run(
        &mut self,
        rows: &[Row],
        configs: &BTreeMap<String, BTreeSet<String>>,
        sink: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()> {
        let emit = self.tool.join("emit.py");
        if !emit.exists() {
            return Err(Refusal {
                stage: "scan".into(),
                missing: vec![format!("{} does not exist", emit.display())],
                remedy: "pass --tool with the folder of tools/quant_attribution".into(),
            }
            .into());
        }
        let st = std::process::Command::new(&self.python)
            .arg(&emit)
            .args(["--adapter", &self.adapter, "--adapter-args"])
            .arg(&self.adapter_args)
            .arg("--rows")
            .arg(&self.rows)
            .arg("--configs")
            .arg(&self.configs)
            .arg("--out")
            .arg(&self.out)
            .status()
            .map_err(|e| StageFail::Failed(format!("{}: {e}", self.python)))?;
        if !st.success() {
            return Err(StageFail::Failed(format!("emit.py exited with {st}")));
        }
        Files(self.out.clone()).run(rows, configs, sink)
    }
}

/// `host`: a family's host reference forward in this build.
pub struct Host {
    pub family: String,
}

impl Backend for Host {
    fn name(&self) -> String {
        format!("host {}", self.family)
    }
    fn method(&self) -> String {
        "host reference".into()
    }
    fn run(
        &mut self,
        _: &[Row],
        _: &BTreeMap<String, BTreeSet<String>>,
        _: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()> {
        Err(Refusal {
            stage: "scan".into(),
            missing: vec![format!("this build has no host reference forward for `{}`", self.family)],
            remedy:
                "the Hy4 flash host forward (the capture's forward, `hy_v4_flash::capture::forward`) is not in this build yet. \
                     Write the logits of each configuration with a reference (for example the shared tool's adapters through \
                     tools/quant_attribution/emit.py) and run with --backend files --logits DIR"
                    .into(),
        }
        .into())
    }
}

/// `tiny`: the shared tool's synthetic family (`adapters/tiny.py`), re-expressed: a residual stack of a linear and a
/// two-expert top-1 MoE per layer; the pack is the reference plus seeded noise in the experts.
pub struct Tiny {
    pub layers: usize,
    pub dim: usize,
    pub vocab: usize,
    pub noise: f64,
    w: BTreeMap<String, Vec<f64>>,
    pack: BTreeMap<String, Vec<f64>>,
    emb: Vec<f64>,
    head: Vec<f64>,
    router: Vec<f64>,
}

impl Tiny {
    pub fn new(layers: usize, dim: usize, vocab: usize, seed: u64, noise: f64) -> Tiny {
        let mut g = boot::SplitMix64::new(seed);
        let mut normal = move || {
            // Box-Muller from two uniforms
            let u1 = ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((g.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        let s = (dim as f64).sqrt();
        let emb = (0..vocab * dim).map(|_| normal() / s).collect();
        let head = (0..dim * vocab).map(|_| normal() / s).collect();
        let router = (0..layers * dim * 2).map(|_| normal()).collect();
        let mut w = BTreeMap::new();
        for l in 0..layers {
            for n in ["A", "E0", "E1"] {
                w.insert(format!("L{l}.{n}"), (0..dim * dim).map(|_| normal() * 0.3 / s).collect::<Vec<_>>());
            }
        }
        let pack = w
            .iter()
            .map(|(k, v)| {
                let sc = if k.contains(".E") { noise } else { 0.0 };
                (k.clone(), v.iter().map(|x| x + normal() * sc / s).collect())
            })
            .collect();
        Tiny { layers, dim, vocab, noise, w, pack, emb, head, router }
    }

    pub fn family(&self) -> super::family::Tiny {
        super::family::Tiny { layers: self.layers, experts: 2, top: 1, k: self.dim }
    }

    fn forward(&self, tokens: &[i64], sel: &BTreeSet<String>) -> Vec<Vec<f64>> {
        let d = self.dim;
        let get = |l: usize, n: &str| {
            let k = format!("L{l}.{n}");
            let sub =
                if n == "A" { sel.contains(&format!("L{l}.linears")) } else { sel.contains(&format!("L{l}.routed_experts")) };
            if sub {
                &self.pack[&k]
            } else {
                &self.w[&k]
            }
        };
        let mv = |x: &[f64], m: &[f64], cols: usize| -> Vec<f64> {
            (0..cols).map(|j| (0..x.len()).map(|i| x[i] * m[i * cols + j]).sum()).collect()
        };
        tokens
            .iter()
            .map(|&t| {
                let mut x = self.emb[t as usize * d..(t as usize + 1) * d].to_vec();
                for l in 0..self.layers {
                    let a = mv(&x, get(l, "A"), d);
                    for i in 0..d {
                        x[i] += a[i].tanh();
                    }
                    let r = mv(&x, &self.router[l * d * 2..(l + 1) * d * 2], 2);
                    let e = if r[1] > r[0] { "E1" } else { "E0" };
                    let y = mv(&x, get(l, e), d);
                    for i in 0..d {
                        x[i] += y[i].tanh();
                    }
                }
                mv(&x, &self.head, self.vocab)
            })
            .collect()
    }
}

impl Backend for Tiny {
    fn name(&self) -> String {
        format!("tiny (layers {}, dim {}, vocab {}, expert noise {})", self.layers, self.dim, self.vocab, self.noise)
    }
    fn method(&self) -> String {
        "KL(reference || run) in float64 over the full vocabulary, synthetic family".into()
    }
    fn run(
        &mut self,
        rows: &[Row],
        configs: &BTreeMap<String, BTreeSet<String>>,
        sink: &mut dyn FnMut(&str, &str, Logits) -> StageResult<()>,
    ) -> StageResult<()> {
        for (c, sel) in configs {
            for r in rows {
                let all = self.forward(&r.tokens, sel);
                let data: Vec<f64> = r.positions.iter().flat_map(|&p| all[p].clone()).collect();
                sink(c, &r.id, Logits::Full(npy::Array { shape: vec![r.positions.len(), self.vocab], data }))?;
            }
        }
        Ok(())
    }
}

impl Tiny {
    /// Writes the reference logits (every configuration empty) of `rows` to `dir/<row>.npy`.
    pub fn write_reference(&self, rows: &[Row], dir: &Path) -> StageResult<()> {
        std::fs::create_dir_all(dir)?;
        for r in rows {
            let all = self.forward(&r.tokens, &BTreeSet::new());
            let data: Vec<f64> = all.concat();
            npy::write(&dir.join(format!("{}.npy", r.id)), &[r.tokens.len(), self.vocab], &data, npy::Dtype::F8)?;
        }
        Ok(())
    }
}

fn log_softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let s = x.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - m - s).collect()
}

fn argmax(x: &[f64]) -> usize {
    let mut b = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[b] {
            b = i;
        }
    }
    b
}

/// Per-position scores of a run against the reference: KL(ref || run), top-1 agreement, the run's next-token log-prob.
pub struct Scores {
    pub kl: Vec<f64>,
    pub top1: Vec<f64>,
    pub lp: Vec<f64>,
}

pub fn score_full(reference: &npy::Array, run: &npy::Array, next: &[Option<usize>]) -> Result<Scores, String> {
    if reference.shape != run.shape {
        return Err(format!("reference logits {:?} and run logits {:?} differ in shape", reference.shape, run.shape));
    }
    let mut s = Scores { kl: vec![], top1: vec![], lp: vec![] };
    for i in 0..reference.rows() {
        let pr = log_softmax(reference.row(i));
        let px = log_softmax(run.row(i));
        s.kl.push(pr.iter().zip(&px).map(|(a, b)| a.exp() * (a - b)).sum());
        s.top1.push(if argmax(&pr) == argmax(&px) { 1.0 } else { 0.0 });
        s.lp.push(next.get(i).copied().flatten().and_then(|t| px.get(t).copied()).unwrap_or(f64::NAN));
    }
    Ok(s)
}

pub fn score_topk(reference: &npy::Array, run: &[TopKPos], next: &[Option<usize>]) -> Result<Scores, String> {
    if reference.rows() != run.len() {
        return Err(format!("{} reference positions, {} served", reference.rows(), run.len()));
    }
    let mut s = Scores { kl: vec![], top1: vec![], lp: vec![] };
    for (i, pos) in run.iter().enumerate() {
        let top = &pos.top;
        let pr = log_softmax(reference.row(i));
        let lse = |v: &mut dyn Iterator<Item = f64>| {
            let v: Vec<f64> = v.collect();
            let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
        };
        let zr = lse(&mut top.iter().map(|(t, _)| pr.get(*t).copied().unwrap_or(f64::NEG_INFINITY)));
        let zq = lse(&mut top.iter().map(|(_, q)| *q));
        s.kl.push(
            top.iter()
                .map(|(t, q)| {
                    let a = pr.get(*t).copied().unwrap_or(f64::NEG_INFINITY) - zr;
                    if a.is_finite() {
                        a.exp() * (a - (q - zq))
                    } else {
                        0.0
                    }
                })
                .sum(),
        );
        let best = top.iter().cloned().fold((0usize, f64::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b }).0;
        s.top1.push(if best == argmax(&pr) { 1.0 } else { 0.0 });
        // the served log-probability of the row's next token: exact, whether or not that token is in the top-k
        s.lp.push(if next.get(i).copied().flatten().is_some() { pos.next } else { f64::NAN });
    }
    Ok(s)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// The floor a scan reports multiples of.
pub enum Floor {
    None,
    /// logits of the floor run (for example the reference in a second precision), read like the reference's
    Logits(PathBuf),
    /// a floor table from `rexl3-quant floor`: per kind of row, the floor KL
    Table {
        path: PathBuf,
        per_kind: BTreeMap<String, f64>,
        method: String,
    },
}

impl Floor {
    /// A floor from `rexl3-quant floor`: its `floor.json`, or a per-family floor table holding exactly one entry (a table
    /// with several entries is ambiguous: pass the floor.json of the rows instead).
    pub fn table(path: &Path) -> StageResult<Floor> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let (per, method) = match v["families"].as_object() {
            Some(f) => {
                let entries: Vec<&Value> = f.values().filter_map(Value::as_array).flatten().collect();
                if entries.len() != 1 {
                    return Err(StageFail::Failed(format!(
                        "{}: a floor table with {} entries: pass the floor.json of these rows (rexl3-quant floor --out DIR writes DIR/floor.json)",
                        path.display(),
                        entries.len()
                    )));
                }
                (&entries[0]["per_kind"], entries[0]["method"].as_str().unwrap_or("floor table").to_string())
            }
            None => (&v["per_kind"], v["method"].as_str().unwrap_or("floor table").to_string()),
        };
        let mut per_kind = BTreeMap::new();
        for (k, c) in per.as_object().into_iter().flatten() {
            if let Some(x) = c["kl"]["est"].as_f64() {
                per_kind.insert(k.clone(), x);
            }
        }
        if per_kind.is_empty() {
            return Err(StageFail::Failed(format!("{}: not a floor (no per_kind kl)", path.display())));
        }
        Ok(Floor::Table { path: path.into(), per_kind, method })
    }
}

/// Everything a scan needs.
pub struct ScanInput<'a> {
    pub groups: &'a [ScanGroup],
    pub rows: &'a [Row],
    pub configs: &'a BTreeMap<String, BTreeSet<String>>,
    pub reference: &'a Path,
    pub floor: &'a Floor,
    pub cache_form: Option<&'a str>,
    pub control_tol: Option<f64>,
}

/// Runs a scan: scores, the control, damages and floor multiples with intervals, per kind, and the additivity check.
pub fn run(input: &ScanInput, backend: &mut dyn Backend) -> StageResult<(Value, Vec<Figure>)> {
    let rows = input.rows;
    let by_id: BTreeMap<&str, &Row> = rows.iter().map(|r| (r.id.as_str(), r)).collect();
    let mut per: BTreeMap<String, BTreeMap<String, Scores>> = BTreeMap::new();
    let mut floor_rows: BTreeMap<String, f64> = BTreeMap::new();
    let mut topk = false;
    backend.run(rows, input.configs, &mut |c, rid, logits| {
        let r = by_id.get(rid).ok_or_else(|| StageFail::Failed(format!("the backend gave an unknown row `{rid}`")))?;
        // the reference is read again for each configuration: one row's logits are resident at a time, not every row's
        let reference = &read_row_logits(input.reference, r)?;
        let next = r.next_tokens();
        let s = match &logits {
            Logits::Full(a) => score_full(reference, a, &next),
            Logits::TopK(t) => {
                topk = true;
                score_topk(reference, t, &next)
            }
        }
        .map_err(|e| StageFail::Failed(format!("config `{c}` row `{rid}`: {e}")))?;
        if let Floor::Logits(d) = input.floor {
            if !floor_rows.contains_key(rid) {
                let f = read_row_logits(d, r)?;
                floor_rows.insert(rid.to_string(), mean(&score_full(reference, &f, &next).map_err(StageFail::Failed)?.kl));
            }
        }
        per.entry(c.to_string()).or_default().insert(rid.to_string(), s);
        // a configuration's scores are kept; its logits are dropped here
        Ok(())
    })?;
    for c in input.configs.keys() {
        for r in rows {
            if !per.get(c).is_some_and(|m| m.contains_key(&r.id)) {
                return Err(StageFail::Failed(format!("the backend gave no logits for config `{c}` row `{}`", r.id)));
            }
        }
    }
    let w: Vec<f64> = rows.iter().map(|r| r.positions.len() as f64).collect();
    let base: Vec<f64> = rows.iter().map(|r| floor_rows.get(&r.id).copied().unwrap_or(0.0)).collect();
    let row_mean = |c: &str, f: fn(&Scores) -> &Vec<f64>| -> Vec<f64> { rows.iter().map(|r| mean(f(&per[c][&r.id]))).collect() };
    let kinds: BTreeSet<&str> = rows.iter().map(|r| r.kind.as_str()).collect();
    let method = backend.method();
    let mut figures = Vec::new();
    let mut results = Map::new();
    let has_floor_logits = matches!(input.floor, Floor::Logits(_));
    if has_floor_logits {
        figures.push(
            Figure::new(
                "floor_kl",
                pooled(&base, &w),
                "nats",
                Label::Measured,
                format!("{method}; floor logits; position-weighted mean over rows"),
            )
            .ci(boot::interval(&base, &w)),
        );
    }
    for c in input.configs.keys() {
        let kl = row_mean(c, |s| &s.kl);
        let d: Vec<f64> = kl.iter().zip(&base).map(|(a, b)| a - b).collect();
        let dmg = pooled(&d, &w);
        let ci = boot::interval(&d, &w);
        let mut r = json!({
            "groups": input.configs[c].len(),
            "kl": pooled(&kl, &w),
            "damage": {"est": dmg, "ci95": ci},
            "top1": pooled(&row_mean(c, |s| &s.top1), &w),
            "next_token_logprob": pooled(&row_mean(c, |s| &s.lp), &w),
        });
        figures.push(
            Figure::new(
                format!("{c}.damage"),
                dmg,
                "nats",
                Label::Measured,
                format!("{method}; damage = KL minus the floor run's KL per row; {}", boot::METHOD),
            )
            .ci(ci),
        );
        let mut pk = Map::new();
        for k in &kinds {
            let m: Vec<usize> = (0..rows.len()).filter(|i| rows[*i].kind == *k).collect();
            let (dk, wk, bk): (Vec<f64>, Vec<f64>, Vec<f64>) =
                (m.iter().map(|i| d[*i]).collect(), m.iter().map(|i| w[*i]).collect(), m.iter().map(|i| base[*i]).collect());
            let mut cell = json!({"damage": pooled(&dk, &wk), "ci95": boot::interval(&dk, &wk), "rows": m.len()});
            match input.floor {
                Floor::Logits(_) => {
                    let x = pooled(&dk, &wk) / pooled(&bk, &wk);
                    let ci = boot::ratio_interval(&dk, &bk, &wk);
                    cell["floor_multiple"] =
                        json!({"est": x, "ci95": ci, "method": "damage / floor KL on the same rows, resampled jointly"});
                    figures.push(
                        Figure::new(
                            format!("{c}.{k}.floor_multiple"),
                            x,
                            "x floor",
                            Label::Measured,
                            format!("{method}; damage over the floor run's KL on the same rows; joint {}", boot::METHOD),
                        )
                        .ci(ci),
                    );
                }
                Floor::Table { per_kind, path, .. } => match per_kind.get(*k) {
                    Some(f) if *f > 0.0 => {
                        let ci = boot::interval(&dk, &wk);
                        cell["floor_multiple"] = json!({"est": pooled(&dk, &wk) / f, "ci95": [ci[0] / f, ci[1] / f],
                            "method": format!("damage / the floor table's KL for this kind ({}); the table's own interval is not propagated", path.display())});
                        figures.push(
                            Figure::new(
                                format!("{c}.{k}.floor_multiple"),
                                pooled(&dk, &wk) / f,
                                "x floor",
                                Label::Measured,
                                format!(
                                    "{method}; damage over the floor table's KL ({}), table interval not propagated; {}",
                                    path.display(),
                                    boot::METHOD
                                ),
                            )
                            .ci([ci[0] / f, ci[1] / f]),
                        );
                    }
                    _ => {
                        cell["floor_multiple"] = Value::String(format!(
                            "no floor for kind `{k}` in {}: run `rexl3-quant floor` on rows of this kind",
                            path.display()
                        ));
                    }
                },
                Floor::None => {}
            }
            pk.insert(k.to_string(), cell);
        }
        r["per_kind"] = Value::Object(pk);
        results.insert(c.clone(), r);
    }
    let ctrl = results["CTRL"]["damage"]["est"].as_f64().unwrap_or(f64::NAN);
    let tol = input.control_tol.unwrap_or(if input.cache_form.is_some() || topk { 0.01 } else { 1e-6 });
    let control_ok = ctrl.abs() <= tol;
    // additivity: two disjoint configurations against the configuration that is their union
    let names: Vec<&String> = input.configs.keys().filter(|c| *c != "CTRL").collect();
    let mut add = Vec::new();
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            let (sa, sb) = (&input.configs[*a], &input.configs[*b]);
            if !sa.is_disjoint(sb) {
                continue;
            }
            let un: BTreeSet<String> = sa.union(sb).cloned().collect();
            for u in &names {
                if input.configs[*u] == un {
                    let ka = row_mean(a, |s| &s.kl);
                    let kb = row_mean(b, |s| &s.kl);
                    let ku = row_mean(u, |s| &s.kl);
                    let v: Vec<f64> =
                        (0..rows.len()).map(|i| (ka[i] - base[i]) + (kb[i] - base[i]) - (ku[i] - base[i])).collect();
                    add.push(
                        json!({"parts": [a, b], "whole": u, "excess": {"est": pooled(&v, &w), "ci95": boot::interval(&v, &w)}}),
                    );
                }
            }
        }
    }
    let report = json!({
        "rows": rows.len(), "positions": w.iter().sum::<f64>() as u64, "cache_form": input.cache_form,
        "backend": backend.name(), "method": method, "bootstrap": boot::METHOD, "topk_only": topk,
        "configs": input.configs.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<_, _>>(),
        "floor": match input.floor { Floor::None => json!(null), Floor::Logits(p) => json!({"logits": p}), Floor::Table { path, method, .. } => json!({"table": path, "method": method}) },
        "results": results, "control_ok": control_ok, "control": {"damage": ctrl, "tolerance": tol}, "additivity": add,
    });
    Ok((report, figures))
}

/// The report as markdown.
pub fn markdown(rep: &Value) -> String {
    let mut out = vec![format!(
        "# KL attribution: {} rows, {} positions, cache form {}\n\nmethod: {}\n",
        rep["rows"],
        rep["positions"],
        rep["cache_form"].as_str().unwrap_or("none"),
        rep["method"].as_str().unwrap_or("")
    )];
    if rep["control_ok"] != true {
        out.push(format!(
            "**CONTROL FAILED**: CTRL damage {} (tolerance {}); the shares below are not valid.\n",
            rep["control"]["damage"], rep["control"]["tolerance"]
        ));
    }
    out.push("| config | groups | KL | damage (95% CI) | top-1 | next-token log-prob | floor multiple by kind |".into());
    out.push("|---|---|---|---|---|---|---|".into());
    for (c, r) in rep["results"].as_object().into_iter().flatten() {
        let d = &r["damage"];
        let fm: Vec<String> = r["per_kind"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(k, v)| v["floor_multiple"]["est"].as_f64().map(|x| format!("{k} {x:.2}x")))
            .collect();
        out.push(format!(
            "| {c} | {} | {:.5} | {:+.5} ({:+.5}, {:+.5}) | {:.4} | {:.4} | {} |",
            r["groups"],
            r["kl"].as_f64().unwrap_or(f64::NAN),
            d["est"].as_f64().unwrap_or(f64::NAN),
            d["ci95"][0].as_f64().unwrap_or(f64::NAN),
            d["ci95"][1].as_f64().unwrap_or(f64::NAN),
            r["top1"].as_f64().unwrap_or(f64::NAN),
            r["next_token_logprob"].as_f64().unwrap_or(f64::NAN),
            if fm.is_empty() { "-".into() } else { fm.join(", ") }
        ));
    }
    for a in rep["additivity"].as_array().into_iter().flatten() {
        out.push(format!(
            "\nadditivity: {} + {} - {} = {:+.5}",
            a["parts"][0],
            a["parts"][1],
            a["whole"],
            a["excess"]["est"].as_f64().unwrap_or(f64::NAN)
        ));
    }
    out.join("\n") + "\n"
}

/// The groups of the scan's family.
pub fn groups_of(f: &dyn FamilyAdapter) -> Vec<ScanGroup> {
    f.scan_groups()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Row> {
        (0..6)
            .map(|i| Row {
                id: format!("r{i}"),
                kind: if i % 2 == 0 { "books".into() } else { "code".into() },
                tokens: (0..12).map(|t| ((t * 7 + i * 3) % 32) as i64).collect(),
                positions: (0..11).collect(),
            })
            .collect()
    }

    fn configs(g: &[ScanGroup]) -> BTreeMap<String, BTreeSet<String>> {
        let s = |v: &[&str]| select(g, &v.iter().map(|x| x.to_string()).collect::<Vec<_>>()).unwrap();
        [
            ("CTRL", s(&[])),
            ("experts", s(&["routed_experts"])),
            ("linears", s(&["linears"])),
            ("all", s(&["routed_experts", "linears"])),
            ("deep", s(&["routed_experts@2-3"])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
    }

    #[test]
    fn the_control_reproduces_the_reference_and_damage_sits_in_the_noisy_groups() {
        let mut t = Tiny::new(4, 16, 32, 0, 0.05);
        let fam = t.family();
        let g = fam.scan_groups();
        let rs = rows();
        let d = std::env::temp_dir().join(format!("scan-tiny-{}", std::process::id()));
        t.write_reference(&rs, &d.join("ref")).unwrap();
        let cf = configs(&g);
        let input = ScanInput {
            groups: &g,
            rows: &rs,
            configs: &cf,
            reference: &d.join("ref"),
            floor: &Floor::None,
            cache_form: None,
            control_tol: None,
        };
        let (rep, figs) = run(&input, &mut t).unwrap();
        assert_eq!(rep["control_ok"], true, "{rep}");
        let dmg = |c: &str| rep["results"][c]["damage"]["est"].as_f64().unwrap();
        assert!(dmg("experts") > 0.0 && dmg("linears").abs() < 1e-12 && dmg("deep") < dmg("experts"));
        assert!(figs.iter().all(|f| !f.method.is_empty()));
        // experts and linears are disjoint and their union is `all`
        assert_eq!(rep["additivity"].as_array().unwrap().len(), 1);
        assert!(markdown(&rep).contains("| experts |"));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn selectors_resolve_or_are_refused_by_name() {
        let g = super::super::family::Tiny { layers: 4, experts: 2, top: 1, k: 16 }.scan_groups();
        let s = |v: &str| select(&g, &[v.to_string()]);
        assert_eq!(s("routed_experts@1-2").unwrap().len(), 2);
        assert_eq!(s("L3.routed_experts[0:1]").unwrap().len(), 1);
        assert!(s("L3.routed_experts[2:1]").unwrap_err().contains("bad range"));
        assert!(s("head").unwrap_err().contains("matches no group"));
    }

    #[test]
    fn topk_scores_are_zero_for_an_identical_distribution() {
        let a = npy::Array { shape: vec![1, 4], data: vec![1.0, 2.0, 3.0, 0.5] };
        let ls = log_softmax(a.row(0));
        let top = vec![TopKPos { top: vec![(2usize, ls[2]), (1, ls[1])], next: ls[2] }];
        let s = score_topk(&a, &top, &[Some(2)]).unwrap();
        assert!(s.kl[0].abs() < 1e-12 && s.top1[0] == 1.0 && (s.lp[0] - ls[2]).abs() < 1e-12);
    }

    #[test]
    fn served_reader_reads_the_server_format_at_entry_p_plus_one() {
        let row = Row { id: "r".into(), kind: "text".into(), tokens: vec![5, 7, 2], positions: vec![0, 1] };
        let v = json!({"prompt_logprobs": [
            {"position": 0, "token_id": null, "logprob": null, "top_ids": [], "top_logprobs": []},
            {"position": 1, "token_id": 7, "logprob": -0.5, "top_ids": [7, 3], "top_logprobs": [-0.5, -1.5]},
            {"position": 2, "token_id": 2, "logprob": -0.25, "top_ids": [2, 9], "top_logprobs": [-0.25, -2.0]}
        ]});
        assert_eq!(
            served_positions(&v, &row).unwrap(),
            vec![
                TopKPos { top: vec![(7, -0.5), (3, -1.5)], next: -0.5 },
                TopKPos { top: vec![(2, -0.25), (9, -2.0)], next: -0.25 },
            ]
        );
    }

    #[test]
    fn served_reader_refuses_a_last_position_and_a_request_that_is_not_the_row() {
        let v = json!({"prompt_logprobs": [
            {"position": 0, "token_id": null, "logprob": null, "top_ids": [], "top_logprobs": []},
            {"position": 1, "token_id": 7, "logprob": -0.5, "top_ids": [7], "top_logprobs": [-0.5]},
            {"position": 2, "token_id": 2, "logprob": -0.25, "top_ids": [2], "top_logprobs": [-0.25]}
        ]});
        let last = Row { id: "r".into(), kind: "text".into(), tokens: vec![5, 7, 2], positions: vec![2] };
        assert!(served_positions(&v, &last).unwrap_err().contains("last token"));
        let other = Row { id: "r".into(), kind: "text".into(), tokens: vec![5, 8, 2], positions: vec![0] };
        assert!(served_positions(&v, &other).unwrap_err().contains("not the row's tokens"));
        let short = Row { id: "r".into(), kind: "text".into(), tokens: vec![5, 7], positions: vec![0] };
        assert!(served_positions(&v, &short).unwrap_err().contains("prompt_logprobs entries"));
    }
}
