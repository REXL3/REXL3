//! The flash record: the saved inputs the refine stages read, as a folder of safetensors files and a manifest.
//!
//! ```text
//! record.json              schema, family, dims (checked against the config), layers, dev
//! layers/L{LL}.safetensors one file per listed MoE layer; for each listed expert E, three tensors:
//!                          eEEE.latent F32 [rows, latent]  the layer's routed latent input, one row per routed token
//!                          eEEE.weight F32 [rows]          the route weight of each row (finite)
//!                          eEEE.doc    I32 [rows]          the document of each row (not negative)
//! dev.safetensors          hidden F32 [rows, hidden]       the final hidden states at the head's input
//!                          doc    I32 [rows]               the document of each row (not negative)
//! ```
//!
//! `record.json`:
//!
//! ```json
//! {"schema": "rexl3.sage.flash-record.v1", "family": "hy_v4_flash",
//!  "dims": {"hidden": 3072, "latent": 1536, "expert_inter": 1536, "experts": 512, "layers": 42},
//!  "layers": [{"layer": 1, "file": "layers/L01.safetensors", "experts": [0, 1]}],
//!  "dev": {"file": "dev.safetensors", "rows": 256, "documents": 32}}
//! ```
//!
//! [`FlashRecord::open`] checks the whole record before any stage runs: the manifest against the config, every listed
//! file and tensor by name, dtypes and shapes, the documents and route weights, and no tensor the manifest does not
//! list. All problems come back in one refusal. Routed latent values are read when a stage asks for them; a value that
//! is not finite there is kept in [`FlashRecord::take_errors`], and the pass refuses.

use super::down_correction::{RoutedInputs, RoutedRows};
use super::head_refit::DevRows;
use gb_quant::advanced::record::{sha256_bytes, Refusal, StageFail, StageResult};
use gb_quant::hy_v4_flash::roles::Geometry;
use gb_quant::source::Source;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

/// The manifest's schema string.
pub const SCHEMA: &str = "rexl3.sage.flash-record.v1";
/// The family the record is for; the config must be this family.
pub const FAMILY: &str = "hy_v4_flash";
/// The manifest's file name in the record folder.
pub const MANIFEST: &str = "record.json";

const LATENT: &str = "latent";
const WEIGHT: &str = "weight";
const DOC: &str = "doc";
const REMEDY: &str = "the manifest must agree with the config, and list every file and tensor the record holds \
                      (the format is in `rexl3-sage refine --help`)";

fn refused(missing: Vec<String>, remedy: &str) -> StageFail {
    StageFail::Refused(Refusal { stage: "refine".into(), missing, remedy: remedy.into() })
}

fn tensor_name(expert: usize, field: &str) -> String {
    format!("e{expert:03}.{field}")
}

/// `eEEE.field` to `(expert, field)`; `None` for any other name.
fn expert_tensor(name: &str) -> Option<(usize, &str)> {
    let (e, field) = name.strip_prefix('e')?.split_once('.')?;
    if e.len() != 3 || !e.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((e.parse().ok()?, field))
}

/// A manifest file name: relative, and inside the record folder.
fn relative_ok(p: &str) -> bool {
    !p.is_empty() && Path::new(p).components().all(|c| matches!(c, Component::Normal(_)))
}

fn read_f32(src: &Source, file: &str, name: &str) -> Result<Vec<f32>, String> {
    src.raw(name).and_then(|r| r.to_f32()).map_err(|e| format!("{file}: tensor `{name}`: {e}"))
}

fn read_i32(src: &Source, file: &str, name: &str) -> Result<Vec<i32>, String> {
    let raw = src.raw(name).map_err(|e| format!("{file}: tensor `{name}`: {e}"))?;
    Ok(raw.bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Checks that `name` is in `src` with `dtype` and shape `[rows, cols]` (or `[rows]` when `cols` is `None`), and
/// returns `rows`.
fn tensor_rows(
    src: &Source,
    file: &str,
    name: &str,
    dtype: &str,
    cols: Option<usize>,
    problems: &mut Vec<String>,
) -> Option<usize> {
    let Some(shape) = src.shape(name).map(<[usize]>::to_vec) else {
        problems.push(format!("missing tensor `{name}` in {file}"));
        return None;
    };
    let got = src.dtype(name).unwrap_or("");
    let (shape_ok, want) = match cols {
        Some(c) => (shape.len() == 2 && shape[1] == c, format!("[rows, {c}]")),
        None => (shape.len() == 1, "[rows]".to_string()),
    };
    if got != dtype || !shape_ok {
        problems.push(format!("tensor `{name}` in {file} is {got} {shape:?}, want {dtype} {want}"));
        return None;
    }
    Some(shape[0])
}

/// One listed layer: its tensor file, each listed expert's row count, and the open file.
struct LayerFile {
    file: String,
    experts: BTreeMap<usize, usize>,
    src: Source,
}

/// A checked flash record. Its routed rows are read on demand; see the module docs.
pub struct FlashRecord {
    /// SHA-256 of `record.json`: the record's identity among a stage's inputs.
    pub manifest_sha256: String,
    latent: usize,
    hidden: usize,
    documents: usize,
    dev_file: String,
    dev_rows: usize,
    dev_src: Source,
    layers: BTreeMap<usize, LayerFile>,
    errors: RefCell<Vec<String>>,
}

impl FlashRecord {
    /// Opens and checks the record in `dir` against `g`, the geometry of its config.
    pub fn open(dir: &Path, g: &Geometry) -> StageResult<FlashRecord> {
        let bytes = std::fs::read(dir.join(MANIFEST))
            .map_err(|e| refused(vec![format!("{MANIFEST}: {e}")], "the folder is not a flash record: it needs a record.json"))?;
        let m: Value = serde_json::from_slice(&bytes).map_err(|e| refused(vec![format!("{MANIFEST}: {e}")], REMEDY))?;
        let mut problems = Vec::new();
        if m["schema"].as_str() != Some(SCHEMA) {
            problems.push(format!("schema is {}, the format is `{SCHEMA}`", m["schema"]));
        }
        if m["family"].as_str() != Some(FAMILY) {
            problems.push(format!("family is {}, the config is `{FAMILY}`", m["family"]));
        }
        let want = [
            ("hidden", g.hidden),
            ("latent", g.latent),
            ("expert_inter", g.expert_inter),
            ("experts", g.experts),
            ("layers", g.layers()),
        ];
        for (key, w) in want {
            match m["dims"][key].as_u64() {
                Some(v) if v == w as u64 => {}
                Some(v) => problems.push(format!("dims.{key} is {v}, the config has {w}")),
                None => problems.push(format!("dims.{key} is missing: the config has {w}")),
            }
        }
        let dev = check_dev(dir, &m["dev"], g, &mut problems);
        let mut layers = BTreeMap::new();
        let mut seen = BTreeSet::new();
        match m["layers"].as_array() {
            None => problems.push("layers is missing or not a list".into()),
            Some(list) => {
                for (i, entry) in list.iter().enumerate() {
                    if let Some((layer, lf)) = check_layer(dir, i, entry, g, &mut seen, &mut problems) {
                        layers.insert(layer, lf);
                    }
                }
            }
        }
        let (Some((dev_file, dev_src, dev_rows, documents)), true) = (dev, problems.is_empty()) else {
            return Err(refused(problems, REMEDY));
        };
        Ok(FlashRecord {
            manifest_sha256: sha256_bytes(&bytes),
            latent: g.latent,
            hidden: g.hidden,
            documents,
            dev_file,
            dev_rows,
            dev_src,
            layers,
            errors: RefCell::new(Vec::new()),
        })
    }

    /// The layers the record holds, in order.
    pub fn layers(&self) -> Vec<usize> {
        self.layers.keys().copied().collect()
    }

    /// The experts of `layer` the record holds, in order; empty when the record does not hold the layer.
    pub fn experts_of(&self, layer: usize) -> Vec<usize> {
        self.layers.get(&layer).map_or_else(Vec::new, |l| l.experts.keys().copied().collect())
    }

    /// Routed rows over every listed expert.
    pub fn total_rows(&self) -> usize {
        self.layers.values().map(|l| l.experts.values().sum::<usize>()).sum()
    }

    /// Reads the development rows: the hidden states and their documents.
    pub fn dev_rows(&self) -> StageResult<DevRows> {
        let hidden = read_f32(&self.dev_src, &self.dev_file, "hidden").map_err(StageFail::Failed)?;
        let doc = read_i32(&self.dev_src, &self.dev_file, "doc").map_err(StageFail::Failed)?;
        if hidden.len() != self.dev_rows * self.hidden || doc.len() != self.dev_rows {
            return Err(StageFail::Failed(format!("{}: the rows changed since the record was opened", self.dev_file)));
        }
        Ok(DevRows { hidden: hidden.into_iter().map(f64::from).collect(), doc })
    }

    /// The read errors of [`RoutedInputs::expert`] since the last call; taking them clears them.
    pub fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.errors.borrow_mut())
    }

    /// What the record holds, for the report.
    pub fn summary(&self) -> Value {
        let layers: Vec<Value> = self
            .layers
            .iter()
            .map(|(layer, lf)| {
                json!({
                    "layer": layer,
                    "file": lf.file,
                    "experts": lf.experts.len(),
                    "rows": lf.experts.values().sum::<usize>(),
                })
            })
            .collect();
        json!({
            "schema": SCHEMA,
            "family": FAMILY,
            "manifest_sha256": self.manifest_sha256,
            "layers": layers,
            "dev": {"file": self.dev_file, "rows": self.dev_rows, "documents": self.documents},
        })
    }
}

impl RoutedInputs for FlashRecord {
    fn expert(&self, layer: usize, expert: usize) -> Option<RoutedRows> {
        let lf = self.layers.get(&layer)?;
        let rows = *lf.experts.get(&expert)?;
        match read_routed(lf, expert, rows, self.latent) {
            Ok(r) => Some(r),
            Err(e) => {
                self.errors.borrow_mut().push(e);
                None
            }
        }
    }
}

fn read_routed(lf: &LayerFile, expert: usize, rows: usize, latent: usize) -> Result<RoutedRows, String> {
    let lat = read_f32(&lf.src, &lf.file, &tensor_name(expert, LATENT))?;
    let weight = read_f32(&lf.src, &lf.file, &tensor_name(expert, WEIGHT))?;
    let doc = read_i32(&lf.src, &lf.file, &tensor_name(expert, DOC))?;
    if lat.len() != rows * latent || weight.len() != rows || doc.len() != rows {
        return Err(format!(
            "{}: expert {expert} holds {} latent values, {} weights and {} documents for {rows} rows of width {latent}",
            lf.file,
            lat.len(),
            weight.len(),
            doc.len()
        ));
    }
    if let Some(i) = lat.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "{}: tensor `{}` holds a value that is not finite (element {i})",
            lf.file,
            tensor_name(expert, LATENT)
        ));
    }
    Ok(RoutedRows { latent: lat.into_iter().map(f64::from).collect(), weight, doc })
}

/// The development rows' section of the manifest and file. Returns the file, its source, its rows and its documents.
fn check_dev(dir: &Path, dev: &Value, g: &Geometry, problems: &mut Vec<String>) -> Option<(String, Source, usize, usize)> {
    let file = dev["file"].as_str().unwrap_or_default();
    if !relative_ok(file) {
        problems.push("dev.file is missing or not a file name inside the record".into());
        return None;
    }
    let (Some(rows), Some(documents)) = (dev["rows"].as_u64(), dev["documents"].as_u64()) else {
        problems.push("dev.rows and dev.documents are required".into());
        return None;
    };
    let (rows, documents) = (rows as usize, documents as usize);
    if !dir.join(file).is_file() {
        problems.push(format!("missing file {file} (dev.file of {MANIFEST})"));
        return None;
    }
    let src = match Source::open(&dir.join(file)) {
        Ok(s) => s,
        Err(e) => {
            problems.push(format!("{file}: {e}"));
            return None;
        }
    };
    let before = problems.len();
    let h = tensor_rows(&src, file, "hidden", "F32", Some(g.hidden), problems);
    let d = tensor_rows(&src, file, "doc", "I32", None, problems);
    for name in src.names() {
        if name != "hidden" && name != "doc" {
            problems.push(format!("unexpected tensor `{name}` in {file}: the record holds only hidden and doc"));
        }
    }
    if let (Some(h), Some(d)) = (h, d) {
        if h != d || h != rows {
            problems.push(format!("{file}: {h} hidden rows and {d} documents, the manifest says {rows} rows"));
        } else if rows == 0 {
            problems.push(format!("{file}: the development rows are empty"));
        } else {
            match read_i32(&src, file, "doc") {
                Ok(doc) => {
                    if doc.iter().any(|x| *x < 0) {
                        problems.push(format!("{file}: a document id is negative"));
                    }
                    let distinct = doc.iter().collect::<BTreeSet<_>>().len();
                    if distinct != documents {
                        problems.push(format!("{file}: {distinct} distinct documents, the manifest says {documents}"));
                    }
                }
                Err(e) => problems.push(e),
            }
            match read_f32(&src, file, "hidden") {
                Ok(v) if v.iter().all(|x| x.is_finite()) => {}
                Ok(_) => problems.push(format!("{file}: tensor `hidden` holds a value that is not finite")),
                Err(e) => problems.push(e),
            }
        }
    }
    (problems.len() == before).then(|| (file.to_string(), src, rows, documents))
}

/// One entry of the manifest's layer list, checked against the config and its file. Returns the layer and its file.
fn check_layer(
    dir: &Path,
    i: usize,
    entry: &Value,
    g: &Geometry,
    seen: &mut BTreeSet<usize>,
    problems: &mut Vec<String>,
) -> Option<(usize, LayerFile)> {
    let Some(layer) = entry["layer"].as_u64().map(|v| v as usize) else {
        problems.push(format!("layers[{i}].layer is missing"));
        return None;
    };
    if layer >= g.layers() {
        problems.push(format!("layers[{i}].layer {layer} is out of range: the config has {} layers", g.layers()));
        return None;
    }
    if !g.moe[layer] {
        problems.push(format!("layer {layer} is dense in the config: it has no routed experts"));
        return None;
    }
    if !seen.insert(layer) {
        problems.push(format!("layer {layer} is listed twice"));
        return None;
    }
    let file = entry["file"].as_str().unwrap_or_default();
    if !relative_ok(file) {
        problems.push(format!("layer {layer}: file is missing or not a file name inside the record"));
        return None;
    }
    let Some(list) = entry["experts"].as_array() else {
        problems.push(format!("layer {layer}: experts is missing or not a list"));
        return None;
    };
    let mut listed = BTreeSet::new();
    for x in list {
        match x.as_u64().map(|v| v as usize) {
            Some(ex) if ex < g.experts => {
                if !listed.insert(ex) {
                    problems.push(format!("layer {layer}: expert {ex} is listed twice"));
                }
            }
            Some(ex) => problems.push(format!("layer {layer}: expert {ex} is out of range: the config has {}", g.experts)),
            None => problems.push(format!("layer {layer}: an expert entry is not a number")),
        }
    }
    if !dir.join(file).is_file() {
        problems.push(format!("missing file {file} (layer {layer} of {MANIFEST})"));
        return None;
    }
    let src = match Source::open(&dir.join(file)) {
        Ok(s) => s,
        Err(e) => {
            problems.push(format!("{file}: {e}"));
            return None;
        }
    };
    let before = problems.len();
    let mut experts = BTreeMap::new();
    for &ex in &listed {
        let rows_lat = tensor_rows(&src, file, &tensor_name(ex, LATENT), "F32", Some(g.latent), problems);
        let rows_wt = tensor_rows(&src, file, &tensor_name(ex, WEIGHT), "F32", None, problems);
        let rows_doc = tensor_rows(&src, file, &tensor_name(ex, DOC), "I32", None, problems);
        let (Some(a), Some(b), Some(c)) = (rows_lat, rows_wt, rows_doc) else { continue };
        if a != b || b != c {
            problems.push(format!("{file}: expert {ex} has {a} latent rows, {b} weights and {c} documents"));
            continue;
        }
        if a == 0 {
            problems.push(format!("{file}: expert {ex} has no rows"));
            continue;
        }
        check_values(&src, file, ex, problems);
        experts.insert(ex, a);
    }
    for name in src.names() {
        match expert_tensor(name) {
            Some((ex, field)) if listed.contains(&ex) && [LATENT, WEIGHT, DOC].contains(&field) => {}
            _ => problems.push(format!("unexpected tensor `{name}` in {file}: the manifest does not list it")),
        }
    }
    (problems.len() == before).then(|| (layer, LayerFile { file: file.to_string(), experts, src }))
}

/// Route weights are finite and documents are not negative: both are read at open, since they are small.
fn check_values(src: &Source, file: &str, ex: usize, problems: &mut Vec<String>) {
    match read_f32(src, file, &tensor_name(ex, WEIGHT)) {
        Ok(w) if w.iter().all(|x| x.is_finite()) => {}
        Ok(_) => problems.push(format!("{file}: tensor `{}` holds a value that is not finite", tensor_name(ex, WEIGHT))),
        Err(e) => problems.push(e),
    }
    match read_i32(src, file, &tensor_name(ex, DOC)) {
        Ok(d) if d.iter().any(|x| *x < 0) => {
            problems.push(format!("{file}: tensor `{}` holds a negative document id", tensor_name(ex, DOC)))
        }
        Ok(_) => {}
        Err(e) => problems.push(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::support::{self as fx, Dims, Spec};
    use gb_quant::hy_v4_flash::roles::Geometry;
    use serde_json::json;

    fn geometry(d: Dims) -> Geometry {
        Geometry::from_config(&fx::config(d)).expect("the fixture config is a valid Hy4 config")
    }

    /// The problems a refusal names; panics when the record is accepted or fails for another reason.
    fn refused(r: StageResult<FlashRecord>) -> Vec<String> {
        match r {
            Err(StageFail::Refused(r)) => r.missing,
            Err(StageFail::Failed(m)) => panic!("failed, not refused: {m}"),
            Ok(_) => panic!("a bad record was accepted"),
        }
    }

    /// A valid record in a fresh folder: layer 1 (experts 0, 1), layer 2 (expert 0), 24 documents of 8 rows.
    fn valid(tag: &str) -> (std::path::PathBuf, Dims) {
        let dir = fx::scratch(tag);
        let d = Dims::default();
        fx::write_record(&dir, d, &Spec::small());
        (dir, d)
    }

    /// Replaces layer `layer`'s file with `parts`.
    fn rewrite_layer(dir: &Path, layer: usize, parts: &[gb_quant::pack::Part]) {
        fx::write_file(&dir.join(format!("layers/L{layer:02}.safetensors")), parts);
    }

    #[test]
    fn a_valid_record_opens_and_reads_its_routed_rows() {
        let (dir, d) = valid("valid");
        let rec = FlashRecord::open(&dir, &geometry(d)).expect("a valid record opens");
        assert_eq!(rec.layers(), vec![1, 2]);
        assert_eq!(rec.experts_of(1), vec![0, 1]);
        assert_eq!(rec.experts_of(0), Vec::<usize>::new(), "a layer the record does not hold has no experts");
        assert_eq!(rec.total_rows(), 3 * 24 * 8);
        let rows = rec.expert(1, 0).expect("expert 0 of layer 1 is in the record");
        assert_eq!((rows.weight.len(), rows.doc.len()), (192, 192));
        assert_eq!(rows.latent.len(), 192 * d.latent);
        assert!(rec.expert(1, 3).is_none(), "an expert the record does not hold reads as None");
        assert!(rec.take_errors().is_empty());
        let dev = rec.dev_rows().expect("the development rows read");
        assert_eq!((dev.doc.len(), dev.hidden.len()), (192, 192 * d.hidden));
        let summary = rec.summary();
        assert_eq!(summary["layers"][0]["experts"], json!(2));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_folder_without_a_manifest_is_refused_by_name() {
        let dir = fx::scratch("no-manifest");
        let p = refused(FlashRecord::open(&dir, &geometry(Dims::default())));
        assert!(p.iter().any(|m| m.starts_with("record.json:")), "{p:?}");
    }

    #[test]
    fn a_manifest_that_disagrees_with_the_config_names_each_dimension() {
        let (dir, d) = valid("dims");
        fx::edit_manifest(&dir, |m| {
            m["schema"] = json!("rexl3.sage.flash-record.v0");
            m["dims"]["latent"] = json!(7);
            m["dims"].as_object_mut().unwrap().remove("experts");
        });
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert!(p.iter().any(|m| m.contains("schema is \"rexl3.sage.flash-record.v0\"")), "{p:?}");
        assert!(p.contains(&"dims.latent is 7, the config has 8".to_string()), "{p:?}");
        assert!(p.contains(&"dims.experts is missing: the config has 4".to_string()), "{p:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_listed_file_that_is_not_there_is_named() {
        let (dir, d) = valid("missing-file");
        std::fs::remove_file(dir.join("layers/L02.safetensors")).unwrap();
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert_eq!(p, vec!["missing file layers/L02.safetensors (layer 2 of record.json)".to_string()]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_listed_tensor_that_is_not_there_is_named_with_its_expert_and_file() {
        let (dir, d) = valid("missing-tensor");
        let mut parts = fx::layer_parts(d, &Spec::small(), 1, &[0, 1]);
        parts.retain(|p| p.name != "e001.weight");
        rewrite_layer(&dir, 1, &parts);
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert_eq!(p, vec!["missing tensor `e001.weight` in layers/L01.safetensors".to_string()]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tensor_of_the_wrong_dtype_or_shape_is_named_with_both() {
        let (dir, d) = valid("dtype-shape");
        let mut parts = fx::layer_parts(d, &Spec::small(), 1, &[0, 1]);
        let rows = 192;
        let lat = parts.iter_mut().find(|p| p.name == "e000.latent").unwrap();
        lat.dtype = "F16";
        lat.bytes.truncate(rows * d.latent * 2);
        let w = parts.iter_mut().find(|p| p.name == "e001.latent").unwrap();
        w.shape = vec![rows, d.latent + 1];
        w.bytes.extend(vec![0u8; rows * 4]);
        rewrite_layer(&dir, 1, &parts);
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert!(
            p.contains(&"tensor `e000.latent` in layers/L01.safetensors is F16 [192, 8], want F32 [rows, 8]".to_string()),
            "{p:?}"
        );
        assert!(
            p.contains(&"tensor `e001.latent` in layers/L01.safetensors is F32 [192, 9], want F32 [rows, 8]".to_string()),
            "{p:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tensor_the_manifest_does_not_list_is_named() {
        let (dir, d) = valid("unlisted");
        let mut parts = fx::layer_parts(d, &Spec::small(), 1, &[0, 1]);
        parts.push(fx::part("e003.latent", "F32", &[1, d.latent], fx::f32_bytes(&vec![0.0; d.latent])));
        rewrite_layer(&dir, 1, &parts);
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert_eq!(
            p,
            vec!["unexpected tensor `e003.latent` in layers/L01.safetensors: the manifest does not list it".to_string()]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_negative_document_or_a_non_finite_route_weight_is_refused_at_open() {
        let (dir, d) = valid("values");
        let mut parts = fx::layer_parts(d, &Spec::small(), 1, &[0, 1]);
        let rows = 192;
        for p in parts.iter_mut() {
            if p.name == "e000.doc" {
                p.bytes = fx::i32_bytes(&vec![-1; rows]);
            }
            if p.name == "e001.weight" {
                p.bytes = fx::f32_bytes(&vec![f32::NAN; rows]);
            }
        }
        rewrite_layer(&dir, 1, &parts);
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert!(p.contains(&"layers/L01.safetensors: tensor `e000.doc` holds a negative document id".to_string()), "{p:?}");
        assert!(
            p.contains(&"layers/L01.safetensors: tensor `e001.weight` holds a value that is not finite".to_string()),
            "{p:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_non_finite_routed_latent_is_kept_as_a_read_error_and_no_rows_are_returned() {
        let (dir, d) = valid("latent-nan");
        let mut parts = fx::layer_parts(d, &Spec::small(), 1, &[0, 1]);
        for p in parts.iter_mut() {
            if p.name == "e000.latent" {
                p.bytes = fx::f32_bytes(&vec![f32::INFINITY; 192 * d.latent]);
            }
        }
        rewrite_layer(&dir, 1, &parts);
        let rec = FlashRecord::open(&dir, &geometry(d)).expect("latent values are read on demand, not at open");
        assert!(rec.expert(1, 0).is_none());
        let errors = rec.take_errors();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("tensor `e000.latent` holds a value that is not finite"), "{errors:?}");
        assert!(rec.take_errors().is_empty(), "taking the errors clears them");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_dense_or_out_of_range_layer_and_an_escaping_path_are_refused() {
        let (dir, d) = valid("layers");
        fx::edit_manifest(&dir, |m| {
            m["layers"][0]["layer"] = json!(0);
            m["layers"][1]["layer"] = json!(9);
            m["layers"][1]["file"] = json!("../escape.safetensors");
        });
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert!(p.contains(&"layer 0 is dense in the config: it has no routed experts".to_string()), "{p:?}");
        assert!(p.contains(&"layers[1].layer 9 is out of range: the config has 3 layers".to_string()), "{p:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_development_document_count_that_disagrees_is_named() {
        let (dir, d) = valid("dev-docs");
        fx::edit_manifest(&dir, |m| m["dev"]["documents"] = json!(5));
        let p = refused(FlashRecord::open(&dir, &geometry(d)));
        assert_eq!(p, vec!["dev.safetensors: 24 distinct documents, the manifest says 5".to_string()]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
