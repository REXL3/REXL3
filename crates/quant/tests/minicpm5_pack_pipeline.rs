//! MiniCPM5-MoE's full tensor population through the generic quantizer pipeline, on a sparse synthetic checkpoint.
//!
//! The checkpoint has the real checkpoint's 13,269 tensor names, dtypes and shapes but no weight payload (the one
//! safetensors file is sparse). The inventory, allocation, encode plan and pack check are therefore the real closed-world
//! ones. Encoding every real-width linear through the host stand-in would transpose about 29 GB of zeros in a CPU test;
//! instead a representative set of small linears is encoded through `encode_model::run`, and the rest of the zero-valued
//! parts store is completed mechanically as sparse zero files. Those files are not a quantization result: they exist so
//! the pack writer's closed-world header, shape, dtype and digest checks run over the full MiniCPM5 layout.

use gb_model::families::mimo::inventory::expand_table;
use gb_model::families::minicpm5_moe::{config::MiniCpm5MoeConfig, inventory as minicpm5_inventory};
use gb_model::pack_layout::Rule;
use gb_quant::alloc::{parse_widths, Allocation, Choice};
use gb_quant::encode_model::{self, Cold, Encoded, Encoder, Missing, Settings, Stat, Weight};
use gb_quant::inventory::{inventory, Inventory};
use gb_quant::pack_model::{Entry as PackEntry, Job, Layout};
use gb_quant::source::{dtype_bytes, Source};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const CONFIG: &str = include_str!("../../../testdata/minicpm5_moe/config.json");
static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

fn source_config() -> String {
    let mut v: Value = serde_json::from_str(CONFIG).unwrap();
    v.as_object_mut().unwrap().remove("quantization_config");
    v.to_string()
}

fn fixture_tensors() -> Vec<(String, &'static str, Vec<usize>)> {
    expand_table(include_str!("../../../testdata/minicpm5_moe/tensor_inventory.tsv"))
        .unwrap()
        .into_iter()
        .map(|(name, (dtype, shape))| {
            let dtype: &'static str = match dtype.as_str() {
                "BF16" => "BF16",
                "F32" => "F32",
                other => panic!("unexpected fixture dtype {other}"),
            };
            (name, dtype, shape)
        })
        .collect()
}

/// Write a sparse single-file safetensors checkpoint: the header and file length are real, the data holes are zeros.
fn write_sparse_checkpoint(tag: &str, config: &str, tensors: &[(String, &'static str, Vec<usize>)]) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-pipeline-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();

    let mut header = Map::new();
    let mut off = 0u64;
    for (name, dtype, shape) in tensors {
        let bytes = shape.iter().map(|&d| d as u64).product::<u64>() * dtype_bytes(dtype).unwrap() as u64;
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes]}));
        off += bytes;
    }
    let text = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&text).unwrap();
    f.set_len(8 + text.len() as u64 + off).unwrap();
    dir
}

/// A host encoder whose output shapes are the real EXL3 part shapes. It is a pipeline stand-in, not a quantizer.
struct HostEncoder {
    prepared: Vec<(String, u64, bool)>,
}

impl Encoder for HostEncoder {
    type Prepared = ();

    fn prepare(&mut self, label: &str, stat: &Stat, _bits: f64) -> Result<(), String> {
        self.prepared.push((label.to_string(), stat.rows, stat.h_sum.is_some()));
        Ok(())
    }

    fn encode_batch(&mut self, _prep: &(), items: &[(&str, &Weight)], bits: f64) -> Result<Vec<Encoded>, String> {
        let b = gb_quant::core::bits_of(bits).unwrap();
        Ok(items
            .iter()
            .map(|(_, w)| Encoded {
                bits: b,
                suh: vec![0; w.k],
                svh: vec![0x3c00; w.n],
                trellis: vec![0; (w.k / 16) * (w.n / 16) * b.tile_words()],
                proxy_err: Some(0.0),
            })
            .collect())
    }

    fn describe(&self) -> Value {
        json!({"encoder": "host-pipeline-probe"})
    }
}

fn sha256_file(path: &Path) -> String {
    let mut f = std::fs::File::open(path).unwrap();
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    format!("sha256:{:x}", h.finalize())
}

/// Write one all-zero EXL3 part as a sparse safetensors file, plus the record `pack --check-only` reads.
///
/// This is deliberately distinguishable from a real encode in the record's `encoder` and `fingerprint` fields. Only the
/// all-zero payload is sparse; the header and the scalar mul1 marker are real bytes.
fn write_sparse_zero_part(parts: &Path, key: &str, k: usize, n: usize, bits: usize) {
    let width = gb_quant::core::bits_of(bits as f64).unwrap();
    let trellis_shape = vec![k / 16, n / 16, width.tile_words()];
    let entries = [
        (format!("{key}.trellis"), "I16", trellis_shape.clone()),
        (format!("{key}.suh"), "F16", vec![k]),
        (format!("{key}.svh"), "F16", vec![n]),
        (format!("{key}.mul1"), "I32", vec![]),
    ];
    let mut header = Map::new();
    let mut off = 0u64;
    let mut mul1_off = 0u64;
    for (name, dtype, shape) in &entries {
        let bytes = shape.iter().map(|&d| d as u64).product::<u64>() * dtype_bytes(dtype).unwrap() as u64;
        if name.ends_with(".mul1") {
            mul1_off = off;
        }
        header.insert(name.clone(), json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes]}));
        off += bytes;
    }
    let mut text = serde_json::to_vec(&Value::Object(header)).unwrap();
    while text.len() % 8 != 0 {
        text.push(b' ');
    }
    let file = encode_model::part_paths(parts, key).0;
    let mut f = std::fs::File::create(&file).unwrap();
    f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&text).unwrap();
    let data_start = 8 + text.len() as u64;
    f.set_len(data_start + off).unwrap();
    f.seek(SeekFrom::Start(data_start + mul1_off)).unwrap();
    f.write_all(&gb_quant::core::MUL1_MARKER.to_le_bytes()).unwrap();
    drop(f);

    let record = json!({
        "schema": encode_model::PART_SCHEMA,
        "key": key,
        "bits": bits as f64,
        "k": k,
        "n": n,
        "source_shape": [n, k],
        "weight": {"tensor": format!("{key}.weight")},
        "statistic": {"kind": "identity"},
        "proxy_err": 0.0,
        "seconds": 0.0,
        "encoder": {"encoder": "sparse-zero-fill", "purpose": "closed-world pipeline shape check only"},
        "fingerprint": "sparse-zero-fill-not-an-encode-fingerprint",
        "file_sha256": sha256_file(&file),
    });
    let record_path = encode_model::part_paths(parts, key).1;
    std::fs::write(record_path, serde_json::to_string_pretty(&record).unwrap() + "\n").unwrap();
}

fn linear_keys(inv: &Inventory) -> BTreeSet<String> {
    inv.units.iter().flat_map(|u| u.linears()).map(|l| l.key.clone()).collect()
}

#[test]
fn the_sparse_minicpm5_checkpoint_reaches_a_full_closed_world_pack_check() {
    let cfg = MiniCpm5MoeConfig::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap();
    cfg.check_geometry().unwrap();
    let tensors = fixture_tensors();
    assert_eq!(tensors.len(), 13_269);
    let dir = write_sparse_checkpoint("source", &source_config(), &tensors);
    let work = dir.join("_pipeline_work");
    std::fs::create_dir_all(&work).unwrap();

    // Inventory: the full source population is closed, with the production counts and BF16 router weights / F32 biases.
    let inv = inventory(&dir).unwrap();
    assert_eq!(inv.tensors, 13_269);
    assert!(inv.unassigned.is_empty(), "unassigned: {:?}", inv.unassigned.iter().take(8).collect::<Vec<_>>());
    assert!(inv.sources.is_empty(), "MiniCPM5 experts are separate source tensors, not stacked slices");
    assert!(inv.padded.is_empty(), "the 130,560-row head is already a multiple of 128");
    assert_eq!(inv.stored.len(), 112);
    let quantized = linear_keys(&inv);
    assert_eq!(quantized.len(), 13_157);
    for layer in 1..28 {
        for (suffix, dtype, shape, role) in [
            ("mlp.gate.weight", "BF16", vec![160, 2048], "router"),
            ("mlp.gate.e_score_correction_bias", "F32", vec![160], "other"),
        ] {
            let name = format!("model.layers.{layer}.{suffix}");
            let kept = inv.stored.iter().find(|k| k.name == name).unwrap_or_else(|| panic!("{name} is not stored"));
            assert_eq!((kept.dtype.as_str(), kept.shape.as_slice(), kept.role.as_str()), (dtype, shape.as_slice(), role));
        }
    }

    // The generic inventory keys are the family layout's EXL3 keys, exactly.
    let layout = minicpm5_inventory::layout(&cfg);
    let declared: BTreeSet<String> = layout
        .entries
        .iter()
        .filter_map(|e| match &e.rule {
            Rule::Exl3 { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(quantized, declared);
    assert_eq!(layout.counts(), (13_157, 112));
    let layout_json = layout.to_json();
    let parsed_layout = Layout::parse(&layout_json).unwrap();
    assert_eq!(parsed_layout.entries.len(), 13_269);
    assert_eq!(parsed_layout.entries.iter().filter(|e| matches!(e, PackEntry::Exl3 { .. })).count(), 13_157);
    assert_eq!(parsed_layout.entries.iter().filter(|e| matches!(e, PackEntry::Stored { .. })).count(), 112);
    for entry in &parsed_layout.entries {
        if let PackEntry::Stored { name, dtypes, write, .. } = entry {
            if name.ends_with("mlp.gate.weight") {
                assert_eq!(dtypes, &vec!["F32".to_string(), "BF16".to_string()], "{name}");
                assert_eq!(write.as_deref(), Some("F32"), "{name}");
            } else if name.ends_with("mlp.gate.e_score_correction_bias") {
                assert_eq!(dtypes, &vec!["F32".to_string()], "{name}");
                assert_eq!(write.as_deref(), Some("F32"), "{name}");
            }
        }
    }

    // Allocation: the uniform role recipe covers every linear. The encode probe below keeps all but a representative set
    // so this CPU test does not transpose the full 14.4 billion zero parameters.
    let widths = parse_widths("expert=1,shared_expert=1,mlp=1,attention=1,head=1").unwrap();
    let uniform = Allocation::uniform(&inv, &widths).unwrap();
    assert!(uniform.coverage(&inv).is_empty());
    assert!(uniform.choices.values().all(|c| matches!(c, Choice::Bits(1.0))));

    let probes = BTreeSet::from([
        "model.layers.0.mlp.down_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.1.mlp.experts.0.down_proj",
        "model.layers.1.mlp.experts.0.gate_proj",
        "model.layers.1.mlp.experts.0.up_proj",
        "model.layers.1.mlp.shared_experts.down_proj",
    ]);
    let mut probe_alloc = uniform.clone();
    for (key, choice) in probe_alloc.choices.iter_mut() {
        if !probes.contains(key.as_str()) {
            *choice = Choice::Keep;
        }
    }
    assert!(probe_alloc.coverage(&inv).is_empty());

    let inv_path = work.join("inventory.json");
    let inv_text = serde_json::to_string_pretty(&inv.to_json()).unwrap() + "\n";
    std::fs::write(&inv_path, &inv_text).unwrap();
    let inv_sha = format!("sha256:{:x}", Sha256::digest(inv_text.as_bytes()));
    let alloc_path = work.join("allocation.json");
    std::fs::write(&alloc_path, probe_alloc.to_text()).unwrap();
    let layout_path = work.join("layout.json");
    std::fs::write(&layout_path, serde_json::to_string_pretty(&layout_json).unwrap() + "\n").unwrap();

    // Host-stand-in encode through the real encode planner/runner. With no capture, every probe uses the explicit
    // missing-statistic identity policy; this checks planning, source weight reads, transposition, part writing and resumable records.
    let src = Source::open(&dir).unwrap();
    let settings = Settings { floor: None, cold: Cold::Refuse, missing: Missing::Identity, limit: None, ..Settings::default() };
    let plan = encode_model::plan(&src, &inv, &inv_sha, &probe_alloc, None, &settings).unwrap();
    assert_eq!(plan.tasks.len(), probes.len());
    assert_eq!(plan.kept.len(), 13_157 - probes.len());
    assert!(plan.tasks.iter().all(|t| matches!(t.stat, encode_model::StatRef::Identity)));
    let parts = work.join("parts");
    let mut encoder = HostEncoder { prepared: vec![] };
    let summary = encode_model::run(&src, &plan, None, &parts, &settings, &mut encoder).unwrap();
    assert_eq!((summary.encoded, summary.resumed, summary.kept, summary.remaining), (probes.len(), 0, 13_157 - probes.len(), 0));
    assert_eq!(encoder.prepared.len(), probes.len());
    for key in &probes {
        assert!(encoder.prepared.iter().any(|(label, rows, has_h)| label == &format!("identity:{key}") && *rows == 1 && *has_h));
        let record: Value = serde_json::from_slice(&std::fs::read(encode_model::part_paths(&parts, key).1).unwrap()).unwrap();
        assert_eq!(record["statistic"]["kind"], "identity");
    }

    // Complete the zero-valued parts store mechanically for every linear outside the encode probe, then run the real
    // pack check through the CLI. The sparse files keep the test small on disk while exercising every header, shape,
    // dtype, record digest and closed-world layout lookup at production scale.
    let mut filled = 0usize;
    for unit in &inv.units {
        for linear in unit.linears() {
            if probes.contains(linear.key.as_str()) {
                continue;
            }
            write_sparse_zero_part(&parts, &linear.key, linear.inputs, linear.outputs, 1);
            filled += 1;
        }
    }
    assert_eq!(filled, 13_157 - probes.len());
    assert_eq!(
        std::fs::read_dir(parts.join("parts"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
            .count(),
        13_157
    );

    let out = Command::new(env!("CARGO_BIN_EXE_rexl3-quant"))
        .args([
            "pack",
            "--model",
            dir.to_str().unwrap(),
            "--layout",
            layout_path.to_str().unwrap(),
            "--parts",
            parts.to_str().unwrap(),
            "--check-only",
        ])
        .output()
        .expect("run rexl3-quant pack --check-only");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "pack --check-only failed: {}\n{stdout}", String::from_utf8_lossy(&out.stderr));
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["check"], "pass");
    assert_eq!(report["family"], "minicpm5_moe");
    assert_eq!(report["linears"], 13_157);
    assert_eq!(report["tensors"], 4 * 13_157 + 112);

    // Keep the in-process contract honest too: the same job object is accepted by the library entry point.
    let job = Job {
        source: &src,
        source_dir: &dir,
        layout: &parsed_layout,
        parts: &parts,
        out: &work,
        name: "MiniCPM5-pipeline-probe",
        shard_bytes: gb_quant::pack_model::SHARD_BYTES,
    };
    let checked = gb_quant::pack_model::check(&job).unwrap();
    assert_eq!((checked.linears, checked.tensors), (13_157, 4 * 13_157 + 112));

    std::fs::remove_dir_all(&dir).unwrap();
}
