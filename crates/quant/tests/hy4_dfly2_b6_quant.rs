//! The Hy4-flash-DFly2-B6 drafter: its released geometry, its 88-tensor inventory, a conversion to EXL3 and the CLI, on the
//! CPU; and one linear encoded on the device when there is one.
//!
//! `testdata/hy4_dfly2_b6/` holds the released `config.json` and the names, dtypes and shapes of the checkpoint's 88
//! tensors, read from its header (no weights). The conversion runs on a small synthetic checkpoint with the same tensor
//! set, through a host stand-in encoder that writes valid groups of zero weights; what the test proves is the path around
//! the encoder: names, shapes, widths, passthrough bytes, the engine scanner's readback and the verifier. The device test
//! checks the real encoder's fidelity on one linear.

use gb_exl3::{checkpoint, Bits};
use gb_quant::hy_v4_flash::dfly2_b6::{self, Class, Geometry, Job, Recipe, Tensor};
use gb_quant::hy_v4_flash::experts::Linear;
use gb_quant::hy_v4_flash::layer::{Encoded, Encoder, InputStat};
use gb_quant::pack::{write_safetensors, Part};
use gb_quant::source::Source;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

fn testdata(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/hy4_dfly2_b6").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn config() -> Value {
    serde_json::from_str(&testdata("config.json")).unwrap()
}

fn released() -> Geometry {
    Geometry::from_config(&config()).unwrap()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gbq-dfly2-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The released inventory's name, dtype and shape per tensor, from the testdata header listing.
fn header() -> Vec<(String, String, Vec<usize>)> {
    testdata("source_inventory.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            assert_eq!(f.len(), 3, "{l}");
            (f[0].to_string(), f[1].to_string(), f[2].split(',').map(|d| d.parse().unwrap()).collect())
        })
        .collect()
}

fn by_name(inv: &[Tensor]) -> BTreeMap<String, Tensor> {
    inv.iter().map(|t| (t.name.clone(), t.clone())).collect()
}

/// Deterministic values of roughly unit scale.
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let mut acc = 0f32;
            for _ in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                acc += ((s >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
            }
            acc * 1.7
        })
        .collect()
}

/// A geometry small enough for the CPU: the same tensor set, with tile-aligned and tile-failing linears in the same places.
fn tiny() -> Geometry {
    Geometry {
        hidden: 256,
        layers: 2,
        heads: 2,
        q_rank: 128,
        kv_rank: 128,
        nope: 64,
        rope: 64,
        v_dim: 128,
        experts: 4,
        expert_inter: 128,
        latent: 128,
        correction_inter: 256,
    }
}

/// A checkpoint with every tensor of `g`'s inventory, values from `seed`, in one shard.
fn write_checkpoint(dir: &Path, g: &Geometry, seed: u64) {
    let parts: Vec<Part> = dfly2_b6::inventory(g)
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let v = values(seed + i as u64, t.params() as usize);
            let bytes = if t.dtype == "F32" {
                v.iter().flat_map(|x| x.to_le_bytes()).collect()
            } else {
                v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
            };
            Part { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), bytes }
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &parts, None).unwrap();
}

/// The host stand-in: valid EXL3 groups of zero weights at the width it was set to; the statistic is not read.
struct Zero {
    bits: f64,
    prepared: Vec<usize>,
}

impl Encoder for Zero {
    type Prepared = ();

    fn prepare(&mut self, _label: &str, stat: &InputStat) -> Result<(), String> {
        self.prepared.push(stat.k);
        Ok(())
    }

    fn encode(&mut self, _prep: &(), _key: &str, w: &Linear) -> Result<Encoded, String> {
        let bits = Bits::from_twice((self.bits * 2.0) as u8).ok_or("width")?;
        let (kt, nt) = (w.k / 16, w.n / 16);
        Ok(Encoded {
            bits,
            suh: vec![0x3c00; w.k],
            svh: vec![0x3c00; w.n],
            trellis: vec![0i16; kt * nt * bits.tile_words()],
            proxy_err: None,
        })
    }

    fn describe(&self) -> Value {
        json!({"encoder": "zero trellis (host stand-in, test)", "bits": self.bits})
    }

    fn set_bits(&mut self, bits: f64) -> Result<(), String> {
        if gb_quant::core::bits_of(bits).is_none() {
            return Err(format!("unsupported width {bits}"));
        }
        self.bits = bits;
        Ok(())
    }
}

#[test]
fn the_released_config_reads_to_the_released_geometry_and_refuses_any_other_value() {
    let g = released();
    assert_eq!(
        (g.hidden, g.layers, g.heads, g.experts, g.expert_inter, g.latent, g.correction_inter),
        (3072, 3, 32, 128, 1536, 1536, 3072)
    );
    assert_eq!((g.q_rank, g.kv_rank, g.nope, g.rope, g.v_dim), (1024, 512, 192, 64, 256));

    let refuse = |edit: &dyn Fn(&mut Value)| -> String {
        let mut c = config();
        edit(&mut c);
        Geometry::from_config(&c).unwrap_err()
    };
    assert!(refuse(&|c| c["model_type"] = json!("hy_v4_flash")).contains("model_type"));
    assert!(refuse(&|c| c["architectures"] = json!(["Other"])).contains("architectures"));
    assert!(refuse(&|c| c["hidden_size"] = json!(3073)).contains("hidden_size"));
    assert!(refuse(&|c| c["num_hidden_layers"] = json!(4)).contains("num_hidden_layers"));
    assert!(refuse(&|c| c["num_experts"] = json!(256)).contains("num_experts"));
    assert!(refuse(&|c| c["moe_intermediate_size"] = json!(1024)).contains("moe_intermediate_size"));
    assert!(refuse(&|c| c["block_size"] = json!(4)).contains("block_size"));
    assert!(refuse(&|c| c["mtp_fusion"] = json!("slot1")).contains("mtp_fusion"));
    assert!(refuse(&|c| c["enable_hidden_correction"] = json!(false)).contains("enable_hidden_correction"));
    // malformed and zero fields name themselves
    assert!(refuse(&|c| c["hidden_size"] = json!("3072")).contains("hidden_size"));
    assert!(refuse(&|c| c["num_attention_heads"] = json!(0)).contains("num_attention_heads"));
    assert!(refuse(&|c| {
        c.as_object_mut().unwrap().remove("q_lora_rank");
    })
    .contains("q_lora_rank"));
}

#[test]
fn the_inventory_is_the_88_tensors_with_the_released_class_totals() {
    let inv = dfly2_b6::inventory(&released());
    assert_eq!(inv.len(), 88);
    assert_eq!(by_name(&inv).len(), 88, "a name listed twice");
    let count = |c: Class| inv.iter().filter(|t| t.class == c).count();
    assert_eq!((count(Class::Expert), count(Class::Backbone), count(Class::Correction), count(Class::Kept)), (6, 30, 8, 44));
    let params = |c: Class| -> u64 { inv.iter().filter(|t| t.class == c).map(Tensor::params).sum() };
    assert_eq!(params(Class::Expert), 2_717_908_992);
    assert_eq!(params(Class::Backbone), 278_396_928);
    assert_eq!(params(Class::Correction), 113_246_208);
    assert_eq!(params(Class::Kept), 9_105_408 + 1_181_216);
    let total: u64 = inv.iter().map(Tensor::params).sum();
    assert_eq!(total, 3_119_838_752, "the checkpoint's parameter count");
    let f32s = inv.iter().filter(|t| t.dtype == "F32").count();
    assert_eq!((f32s, inv.len() - f32s), (13, 75));
    // the bytes the checkpoint holds: 2 bytes per BF16 value and 4 per F32, plus the safetensors header
    let bytes: u64 = inv.iter().map(Tensor::bytes).sum();
    assert_eq!(bytes, 6_242_039_936);
}

#[test]
fn the_inventory_is_the_released_header_name_dtype_and_shape_for_shape() {
    let g = released();
    let have = header();
    assert_eq!(have.len(), 88);
    let problems = dfly2_b6::check_source(&g, have.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())));
    assert!(problems.is_empty(), "{} difference(s), first: {:?}", problems.len(), &problems[..problems.len().min(10)]);
    let want: BTreeSet<String> = dfly2_b6::inventory(&g).into_iter().map(|t| t.name).collect();
    let listed: BTreeSet<String> = have.into_iter().map(|(n, _, _)| n).collect();
    assert_eq!(want, listed);
}

#[test]
fn a_header_that_differs_from_the_inventory_is_reported_by_name() {
    let g = released();
    let mut have = header();
    have.retain(|(n, _, _)| n != "model.layers.1.mlp.experts.down_proj");
    have.push(("model.layers.1.extra".into(), "BF16".into(), vec![1]));
    for (n, _, s) in have.iter_mut() {
        if n == "model.layers.0.self_attn.o_proj.weight" {
            *s = vec![3072, 8192 + 1];
        }
    }
    let problems = dfly2_b6::check_source(&g, have.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())));
    assert_eq!(problems.len(), 3, "{problems:?}");
    assert!(problems.iter().any(|p| p == "model.layers.1.mlp.experts.down_proj: missing"));
    assert!(problems.iter().any(|p| p.starts_with("model.layers.1.extra: not a tensor")));
    assert!(problems.iter().any(|p| p.starts_with("model.layers.0.self_attn.o_proj.weight: is BF16 [3072, 8193]")));
}

#[test]
fn the_tile_rule_decides_which_linears_are_encoded_and_the_rest_are_kept() {
    let inv = by_name(&dfly2_b6::inventory(&released()));
    let class = |n: &str| inv[n].class;
    // encoded: the stacked experts, the backbone, and the acceptance path linears whose dimensions are tiles
    assert_eq!(class("model.layers.2.mlp.experts.gate_up_proj"), Class::Expert);
    assert_eq!(class("model.layers.2.mlp.experts.down_proj"), Class::Expert);
    assert_eq!(class("model.layers.0.self_attn.kv_b_proj.weight"), Class::Backbone);
    assert_eq!(class("model.layers.0.self_attn.linear_gate.weight"), Class::Backbone);
    assert_eq!(class("model.layers.1.mlp.shared_experts.up_proj.weight"), Class::Backbone);
    assert_eq!(class("model.hidden_correction.gate_proj.weight"), Class::Correction);
    assert_eq!(class("model.mtp_fusion.eh_proj.weight"), Class::Correction);
    // kept: the linears whose dimensions are not multiples of 128 (576 and 32 rows), norms, sinks, the router, the gate
    assert_eq!(class("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"), Class::Kept);
    assert_eq!(class("model.hidden_correction.attention.kv_in.weight"), Class::Kept);
    assert_eq!(class("model.hidden_correction.attention.block_gate.weight"), Class::Kept);
    assert_eq!(class("model.layers.0.mlp.gate.weight"), Class::Kept);
    assert_eq!(class("model.mtp_fusion.gate"), Class::Kept);
    assert_eq!(inv["model.layers.0.mlp.gate.weight"].dtype, "F32");
    assert_eq!(inv["model.layers.0.mlp.experts.down_proj"].dtype, "BF16");
}

#[test]
fn the_recipe_accepts_only_the_widths_the_format_stores() {
    assert_eq!(Recipe::default(), Recipe { experts_bits: 4.0, backbone_bits: 5.0 });
    assert!(Recipe::default().validate().is_ok());
    assert!(Recipe { experts_bits: 2.5, backbone_bits: 3.5 }.validate().is_ok());
    let err = Recipe { experts_bits: 4.5, backbone_bits: 5.0 }.validate().unwrap_err();
    assert!(err.contains("experts width 4.5"), "{err}");
    assert!(Recipe { experts_bits: 4.0, backbone_bits: 0.5 }.validate().unwrap_err().contains("backbone width 0.5"));
}

#[test]
fn a_small_drafter_converts_to_groups_the_scanner_reads_back_and_the_verifier_accepts() {
    let root = tmp("convert");
    let (g, src_dir, out) = (tiny(), root.join("source"), root.join("pack"));
    std::fs::create_dir_all(&src_dir).unwrap();
    write_checkpoint(&src_dir, &g, 11);
    let src = Source::open(&src_dir).unwrap();
    let cfg = json!({"model_type": dfly2_b6::MODEL_TYPE, "architectures": [dfly2_b6::ARCHITECTURE], "synthetic": true});
    let job = Job {
        source: &src,
        config: &cfg,
        geometry: &g,
        recipe: Recipe::default(),
        out_dir: &out,
        experts_per_file: 3,
        source_revision: "synthetic",
    };
    let mut enc = Zero { bits: 4.0, prepared: vec![] };
    let summary = dfly2_b6::convert(&job, &mut enc).unwrap();

    // the counts: experts 2 layers x 4 x 3, backbone 2 x 10; the rest is kept or on the acceptance path
    let inv = dfly2_b6::inventory(&g);
    let plain_expected = inv.iter().filter(|t| matches!(t.class, Class::Correction | Class::Kept)).count();
    assert_eq!(summary["tensors"]["encoded_groups"], json!(24 + 20));
    assert_eq!(summary["tensors"]["kept_written"], json!(plain_expected));
    assert_eq!(summary["nonfinite"], json!(0));
    // one input statistic per distinct input width: the latent, the hidden, the expert and kv / q ranks
    assert_eq!(
        enc.prepared.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([g.latent, g.hidden, g.expert_inter, g.q_rank, g.kv_rank, g.heads * g.v_dim])
    );
    assert!(summary["error"]["expert"]["rel_err_worst"].as_f64().unwrap().is_finite());

    // the engine's scanner sees every group under the names the drafter's expert and linear paths bind, and nothing extra
    let ck = checkpoint::scan(&out, false).unwrap();
    assert!(ck.bad.is_empty(), "{:?}", ck.bad);
    assert_eq!(ck.groups.len(), 44);
    assert_eq!(ck.plain.len(), plain_expected);
    let gate = &ck.groups["model.layers.1.mlp.experts.3.gate_proj"];
    assert_eq!((gate.k, gate.n, gate.bits.as_f64()), (g.latent, g.expert_inter, 4.0));
    let kvb = &ck.groups["model.layers.0.self_attn.kv_b_proj"];
    assert_eq!((kvb.k, kvb.n, kvb.bits.as_f64()), (g.kv_rank, g.heads * (g.nope + g.v_dim), 5.0));

    // kept tensors are the source's bytes, verbatim
    let out_src = Source::open(&out).unwrap();
    for t in inv.iter().filter(|t| matches!(t.class, Class::Correction | Class::Kept)) {
        assert_eq!(out_src.raw(&t.name).unwrap().bytes, src.raw(&t.name).unwrap().bytes, "{}", t.name);
        assert_eq!(out_src.dtype(&t.name), Some(t.dtype), "{}", t.name);
    }

    // the verifier decodes every group and reads every kept tensor, all finite and of the right shape
    let v = dfly2_b6::verify_pack_geometry(&out, &g).unwrap();
    assert_eq!(v["ok"], json!(true), "{v}");
    assert_eq!((v["groups_decoded"].as_u64(), v["groups_missing"].as_array().map(Vec::len)), (Some(44), Some(0)));

    // the output's own files: a config with the quantization block, a summary, a README and checksums of every file
    let written: Value = serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
    assert_eq!(written["quantization_config"]["quant_method"], json!("exl3"));
    assert_eq!(written["model_type"], json!(dfly2_b6::MODEL_TYPE));
    assert!(out.join("README.md").exists() && out.join("quant_summary.json").exists());
    let sums = std::fs::read_to_string(out.join("SHA256SUMS")).unwrap();
    assert_eq!(sums.lines().count(), summary["files"].as_array().unwrap().len() + 3);

    // a directory that already holds a pack is refused, not written over
    let mut again = Zero { bits: 4.0, prepared: vec![] };
    assert!(dfly2_b6::convert(&job, &mut again).unwrap_err().to_string().contains("already holds a pack"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_pack_with_a_missing_shard_fails_verification_by_name() {
    let root = tmp("missing");
    let (g, src_dir, out) = (tiny(), root.join("source"), root.join("pack"));
    std::fs::create_dir_all(&src_dir).unwrap();
    write_checkpoint(&src_dir, &g, 5);
    let src = Source::open(&src_dir).unwrap();
    let cfg = json!({"synthetic": true});
    let job = Job {
        source: &src,
        config: &cfg,
        geometry: &g,
        recipe: Recipe::default(),
        out_dir: &out,
        experts_per_file: 3,
        source_revision: "synthetic",
    };
    dfly2_b6::convert(&job, &mut Zero { bits: 4.0, prepared: vec![] }).unwrap();
    let shard = std::fs::read_dir(&out)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("layers-00-experts")))
        .unwrap();
    std::fs::remove_file(&shard).unwrap();
    let v = dfly2_b6::verify_pack_geometry(&out, &g).unwrap();
    assert_eq!(v["ok"], json!(false));
    let missing = v["groups_missing"].as_array().unwrap();
    assert!(!missing.is_empty() && missing.iter().all(|k| k.as_str().unwrap().starts_with("model.layers.0.mlp.experts.")), "{v}");
    let _ = std::fs::remove_dir_all(&root);
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rexl3-quant")).args(args).output().expect("run rexl3-quant")
}

#[test]
fn the_cli_checks_headers_refuses_bad_arguments_and_reports_a_missing_pack() {
    let d = tmp("cli");
    std::fs::write(d.join("config.json"), testdata("config.json")).unwrap();
    // one tensor of the released set, present with the right dtype and shape; the other 87 are missing
    let norm = Part { name: "model.norm.weight".into(), dtype: "BF16", shape: vec![3072], bytes: [0x80u8, 0x3f].repeat(3072) };
    write_safetensors(&d.join("model-00001-of-00001.safetensors"), &[norm], None).unwrap();
    let dir = d.to_str().unwrap();

    let out = run(&["hy4-dfly2-b6", "--model", dir, "--check-only"]);
    assert_eq!(out.status.code(), Some(1), "{}", String::from_utf8_lossy(&out.stderr));
    let v: Value = serde_json::from_str(&String::from_utf8_lossy(&out.stdout)).unwrap();
    assert_eq!((v["tensors"].as_u64(), v["differences"].as_u64()), (Some(1), Some(87)), "{v}");

    // a width the format does not store, a missing model, an unknown option: usage errors
    assert_eq!(run(&["hy4-dfly2-b6", "--model", dir, "--experts-bits", "4.5", "--check-only"]).status.code(), Some(2));
    assert_eq!(run(&["hy4-dfly2-b6", "--model", dir, "--backbone-bits", "0.5", "--check-only"]).status.code(), Some(2));
    assert_eq!(run(&["hy4-dfly2-b6", "--check-only"]).status.code(), Some(2));
    assert_eq!(run(&["hy4-dfly2-b6", "--model", dir, "--bogus"]).status.code(), Some(2));
    // a conversion needs an output directory; a verification needs a pack
    let no_out = run(&["hy4-dfly2-b6", "--model", dir]);
    assert_eq!(no_out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&no_out.stderr).contains("needs --out"));
    let nowhere = d.join("no-such-pack");
    assert_eq!(run(&["hy4-dfly2-b6", "--verify", nowhere.to_str().unwrap()]).status.code(), Some(1));
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(not(gb_quant_no_cuda))]
mod device {
    use super::*;
    use gb_exl3::Codebook;
    use gb_quant::core::dev::Gpu;
    use gb_quant::core::Options;
    use gb_quant::gpu::cublas::MathMode as Mode;
    use gb_quant::hy_v4_flash::layer::CoreEncoder;

    /// One linear encoded on the device at 4 bits, decoded with the format's host reference: its fidelity, and the width.
    #[test]
    fn a_linear_encoded_on_the_device_decodes_within_the_stated_error() {
        if !gb_cuda::rt::device_available() {
            eprintln!("not run: no CUDA device");
            return;
        }
        let (k, n) = (256usize, 256usize);
        let w = Linear { k, n, w: values(7, k * n) };
        let mut enc = CoreEncoder { gpu: Gpu::new(Mode::Pedantic).unwrap(), opts: Options::new(4.0), seed: 0 };
        let prep = enc.prepare("test/identity", &dfly2_b6::identity_stat(k)).unwrap();
        let e = enc.encode(&prep, "test.linear", &w).unwrap();
        assert_eq!(e.bits.as_f64(), 4.0);
        let table = gb_exl3::codebook(Codebook::Mul1);
        let suh: Vec<f64> = e.suh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
        let svh: Vec<f64> = e.svh.iter().map(|b| gb_exl3::f16::f16_to_f64(*b)).collect();
        let d = gb_exl3::decode_weight(&e.trellis, k / 16, n / 16, e.bits, &table, &suh, &svh);
        let f = dfly2_b6::fidelity(&d, &w).unwrap();
        eprintln!("device fidelity at 4 bits: {f:?}");
        assert!(f.snr_db > 12.0 && f.cos > 0.97, "{f:?}");
        assert!(enc.set_bits(4.5).is_err(), "a width the format does not store is refused");
    }
}
