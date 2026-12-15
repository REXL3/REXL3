//! One routed-expert layer end to end on the CPU: a stacked source shard and a capture folder in, pack files out, read
//! back with the engine's own checkpoint scanner and decoded with the format's host reference.
//!
//! The quantizer's core needs a GPU, so the encoder behind [`Encoder`] here is a plain host stand-in: it ignores the
//! statistics, rotates the weight into the stored basis and picks each value greedily. It writes valid EXL3 and is
//! much less accurate than the real encoder; the bounds below are this stand-in's, not the quantizer's. What the test
//! proves is the path around the encoder: which rows of the stacked tensors become which expert's gate, up and down,
//! the orientation, the names and shapes the engine reads, which statistic each tensor is encoded against, and the
//! handling of experts with too few calibration rows.

use gb_exl3::{checkpoint, Bits, Codebook};
use gb_quant::hy_v4_flash::coverage::{rank_floor, ColdPolicy};
use gb_quant::hy_v4_flash::experts::{down_name, gate_up_name, read_expert, Expert, Linear};
use gb_quant::hy_v4_flash::layer::{
    convert_experts, expert_prefix, CaptureDir, Encoded, Encoder, InputStat, LayerError, LayerJob, Stat,
};
use gb_quant::hy_v4_flash::roles::Geometry;
use gb_quant::pack::{write_safetensors, Part};
use gb_quant::source::Source;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const EXPERTS: usize = 8;
const WIDTH: usize = 256;
const LAYER: usize = 1;
/// the expert the capture gives too few rows
const COLD: usize = 5;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gbq-hy4-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The released model's geometry with a small expert bank.
fn geometry() -> Geometry {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/hy_v4_flash/config_excerpt.json");
    let mut g = Geometry::from_config(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap();
    (g.experts, g.latent, g.expert_inter) = (EXPERTS, WIDTH, WIDTH);
    g
}

/// Deterministic values of roughly unit scale, exact in bf16.
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            // the sum of four uniform draws, centred
            let mut acc = 0f32;
            for _ in 0..4 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                acc += ((s >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
            }
            f32::from_bits(((acc * 1.7).to_bits() >> 16) << 16)
        })
        .collect()
}

fn bf16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn f32_part(name: &str, k: usize, v: &[f32]) -> Part {
    Part { name: name.into(), dtype: "F32", shape: vec![k, k], bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
}

/// The source shard (two stacked tensors, in two files as the release has them) and the capture folder.
fn fixture(root: &Path) -> (PathBuf, PathBuf, Vec<f32>, Vec<f32>) {
    let (src, cap) = (root.join("source"), root.join("capture"));
    std::fs::create_dir_all(&src).unwrap();
    std::fs::create_dir_all(&cap).unwrap();
    let gate_up = values(1, EXPERTS * 2 * WIDTH * WIDTH);
    let down = values(2, EXPERTS * WIDTH * WIDTH);
    let gu = Part { name: gate_up_name(LAYER), dtype: "BF16", shape: vec![EXPERTS, 2 * WIDTH, WIDTH], bytes: bf16(&gate_up) };
    let dn = Part { name: down_name(LAYER), dtype: "BF16", shape: vec![EXPERTS, WIDTH, WIDTH], bytes: bf16(&down) };
    write_safetensors(&src.join("model-00001-of-00002.safetensors"), &[gu], None).unwrap();
    write_safetensors(&src.join("model-00002-of-00002.safetensors"), &[dn], None).unwrap();
    // statistics: the stand-in encoder does not read their values, so identities with distinct scales do
    let eye = |scale: f32| -> Vec<f32> { (0..WIDTH * WIDTH).map(|i| if i / WIDTH == i % WIDTH { scale } else { 0.0 }).collect() };
    let mut parts = vec![f32_part("latent_in", WIDTH, &eye(1.0)), f32_part("expert_act.pooled", WIDTH, &eye(2.0))];
    let mut qmaps = serde_json::Map::new();
    let mut routing = Vec::new();
    for e in 0..EXPERTS {
        let rows: u64 = if e == COLD { 40 } else { 1000 + 100 * e as u64 };
        routing.push(rows);
        parts.push(f32_part(&format!("expert_act.{e}"), WIDTH, &eye(3.0 + e as f32)));
        qmaps.insert(format!("expert_act.{e}"), json!({"count": rows, "dropped": 0, "k": WIDTH}));
    }
    let total: u64 = routing.iter().sum();
    qmaps.insert("latent_in".into(), json!({"count": 4000, "dropped": 0, "k": WIDTH}));
    qmaps.insert("expert_act.pooled".into(), json!({"count": total, "dropped": 0, "k": WIDTH}));
    write_safetensors(&cap.join("hessians.safetensors"), &parts, None).unwrap();
    let info = json!({"module": LAYER + 1, "qmaps": qmaps, "routing_counts": routing});
    std::fs::write(cap.join("capture.json"), serde_json::to_string_pretty(&info).unwrap()).unwrap();
    (src, cap, gate_up, down)
}

/// `x[0..128]` = H x / sqrt(128), the format's rotation.
fn fwht_128(x: &mut [f64]) {
    let mut h = 1;
    while h < 128 {
        for i in (0..128).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    x.iter_mut().for_each(|v| *v /= 128f64.sqrt());
}

/// The host stand-in: valid EXL3 at an integer width, greedy, statistics unused. It records which statistic each
/// tensor was encoded against.
struct Greedy {
    bits: u8,
    table: Vec<f64>,
    table_rms: f64,
    /// (statistic label, rows) per prepare call
    prepared: Vec<(String, u64)>,
    /// (tensor key, statistic label) per encode call
    encoded: Vec<(String, String)>,
}

impl Greedy {
    fn new(bits: u8) -> Greedy {
        let table: Vec<f64> = gb_exl3::codebook(Codebook::Mul1).into_iter().map(gb_exl3::f16::f16_to_f64).collect();
        let table_rms = (table.iter().map(|v| v * v).sum::<f64>() / table.len() as f64).sqrt();
        Greedy { bits, table, table_rms, prepared: vec![], encoded: vec![] }
    }
}

impl Encoder for Greedy {
    type Prepared = String;

    fn prepare(&mut self, label: &str, stat: &InputStat) -> Result<String, String> {
        assert_eq!(stat.h_sum.len(), stat.k * stat.k);
        self.prepared.push((label.to_string(), stat.rows));
        Ok(label.to_string())
    }

    fn encode(&mut self, prep: &String, key: &str, w: &Linear) -> Result<Encoded, String> {
        self.encoded.push((key.to_string(), prep.clone()));
        let (k, n) = (w.k, w.n);
        let bits = Bits::from_twice(2 * self.bits).ok_or("width")?;
        // the stored basis: H_K (W / g) H_N, with one scale g that brings the values to the codebook's range
        let rms = (w.w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w.w.len() as f64).sqrt();
        let g = gb_exl3::f16::f16_to_f64(gb_exl3::f16::f64_to_f16(rms / self.table_rms));
        let mut t: Vec<f64> = w.w.iter().map(|v| *v as f64 / g).collect();
        let mut col = [0f64; 128];
        for kb in (0..k).step_by(128) {
            for j in 0..n {
                for (i, c) in col.iter_mut().enumerate() {
                    *c = t[(kb + i) * n + j];
                }
                fwht_128(&mut col);
                for (i, c) in col.iter().enumerate() {
                    t[(kb + i) * n + j] = *c;
                }
            }
        }
        t.chunks_exact_mut(128).for_each(fwht_128);
        let (rows, cols) = gb_exl3::tile_positions();
        let b = self.bits as u32;
        let (kt, nt) = (k / 16, n / 16);
        let mut states = vec![0u16; kt * nt * 256];
        for kk in 0..kt {
            for nn in 0..nt {
                let tile = &mut states[(kk * nt + nn) * 256..][..256];
                let mut s = 0u16;
                // two laps, so the second starts from the ring's own tail
                for lap in 0..2 {
                    for p in 0..256 {
                        let x = t[(kk * 16 + rows[p] as usize) * n + nn * 16 + cols[p] as usize];
                        let base = s << b;
                        let best = (0..1u16 << b)
                            .min_by(|a, c| {
                                (self.table[(base | a) as usize] - x)
                                    .abs()
                                    .total_cmp(&(self.table[(base | c) as usize] - x).abs())
                            })
                            .unwrap();
                        s = base | best;
                        if lap == 1 {
                            tile[p] = s;
                        }
                    }
                }
            }
        }
        let trellis = gb_exl3::encode::pack_trellis(&states, kt, nt, bits);
        Ok(Encoded {
            bits,
            suh: vec![gb_exl3::f16::f64_to_f16(g); k],
            svh: vec![gb_exl3::f16::f64_to_f16(1.0); n],
            trellis,
            proxy_err: None,
        })
    }

    fn describe(&self) -> Value {
        json!({"encoder": "host stand-in (test)", "bits": self.bits})
    }
}

fn job<'a>(src: &'a Source, g: &'a Geometry, out: &'a Path, policy: ColdPolicy) -> LayerJob<'a> {
    LayerJob {
        source: src,
        geometry: g,
        layer: LAYER,
        floor: rank_floor(WIDTH),
        policy,
        experts_per_file: 3,
        out_dir: out,
        source_revision: "test-revision",
    }
}

/// Expert `e`'s gate, up and down in `[in, out]` orientation, indexed directly from the stacked `[experts, out, in]`
/// values: gate is output rows `0..WIDTH` of `gate_up`, up is rows `WIDTH..2 * WIDTH`.
fn expected(gate_up: &[f32], down: &[f32], e: usize) -> Expert {
    let pick = |v: &[f32], outs: usize, o0: usize| -> Linear {
        let mut w = vec![0f32; WIDTH * WIDTH];
        for i in 0..WIDTH {
            for o in 0..WIDTH {
                w[i * WIDTH + o] = v[(e * outs + o0 + o) * WIDTH + i];
            }
        }
        Linear { k: WIDTH, n: WIDTH, w }
    };
    Expert { gate: pick(gate_up, 2 * WIDTH, 0), up: pick(gate_up, 2 * WIDTH, WIDTH), down: pick(down, WIDTH, 0) }
}

/// The relative Frobenius distance between a decoded group (`[k, n]`) and a weight in the same orientation.
fn distance(decoded: &[f64], w: &Linear) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (d, x) in decoded.iter().zip(&w.w) {
        num += (d - *x as f64).powi(2);
        den += (*x as f64).powi(2);
    }
    (num / den).sqrt()
}

fn decode(ck: &checkpoint::Checkpoint, prefix: &str) -> Vec<f64> {
    let table = gb_exl3::codebook(Codebook::Mul1);
    let lg = ck.load_group(prefix).unwrap_or_else(|e| panic!("{prefix}: {e}"));
    assert_eq!((lg.group.k, lg.group.n, lg.group.codebook), (WIDTH, WIDTH, Codebook::Mul1), "{prefix}");
    gb_exl3::decode_weight(&lg.trellis, lg.kt, lg.nt, lg.group.bits, &table, &lg.suh, &lg.svh)
}

#[test]
fn a_stacked_expert_layer_becomes_pack_groups_the_engine_scanner_reads_back() {
    let root = tmp("layer");
    let (src_dir, cap_dir, gate_up, down) = fixture(&root);
    let (g, src) = (geometry(), Source::open(&src_dir).unwrap());
    let stats = CaptureDir::open(&cap_dir).unwrap();
    let out = root.join("pack");
    let mut enc = Greedy::new(4);
    let report = convert_experts(&job(&src, &g, &out, ColdPolicy::Pooled), &stats, &mut enc).unwrap();

    // files: runs of three experts, named by layer and expert range, with their hashes in the report
    let names: Vec<&str> = report["files"].as_array().unwrap().iter().map(|f| f["file"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "layers-01-experts-000-002.safetensors",
            "layers-01-experts-003-005.safetensors",
            "layers-01-experts-006-007.safetensors"
        ]
    );
    assert!(out.join("layers-01-experts.json").exists());

    // the engine's scanner sees 24 well-formed groups under the names its MoE families bind, and nothing else
    let ck = checkpoint::scan(&out, true).unwrap();
    assert!(ck.bad.is_empty(), "{:?}", ck.bad);
    assert_eq!(ck.groups.len(), EXPERTS * 3);
    assert!(ck.plain.is_empty(), "{:?}", ck.plain.keys().collect::<Vec<_>>());

    // every expert's three projections decode to that expert's rows of the stacked tensors, in the right orientation
    let mut worst = 0f64;
    for e in 0..EXPERTS {
        // the expected tensors come straight from the values the fixture wrote, not through the reader under test
        let x = expected(&gate_up, &down, e);
        let other = expected(&gate_up, &down, (e + 1) % EXPERTS);
        let read = read_expert(&src, LAYER, e, &g).unwrap();
        assert!(
            read.gate == x.gate && read.up == x.up && read.down == x.down,
            "expert {e}: the reader's split differs from the stored layout"
        );
        let p = expert_prefix(LAYER, e);
        for (proj, own, wrong) in [
            ("gate_proj", &x.gate, [&x.up, &other.gate]),
            ("up_proj", &x.up, [&x.gate, &other.up]),
            ("down_proj", &x.down, [&x.gate, &other.down]),
        ] {
            let d = decode(&ck, &format!("{p}{proj}"));
            let err = distance(&d, own);
            worst = worst.max(err);
            assert!(err < 0.4, "{p}{proj}: relative error {err:.3} against its own source rows");
            for w in wrong {
                let far = distance(&d, w);
                assert!(far > 1.0, "{p}{proj}: as close ({far:.3}) to another tensor as to its own ({err:.3})");
            }
            // the transposed weight is another tensor as well: the orientation is the quantizer's [in, out]
            let transposed =
                Linear { k: own.n, n: own.k, w: (0..own.k * own.n).map(|i| own.w[(i % own.k) * own.n + i / own.k]).collect() };
            assert!(distance(&d, &transposed) > 1.0, "{p}{proj}: matches its transpose");
        }
    }
    eprintln!("worst relative error of the host stand-in at 4 bits: {worst:.3}");

    // which statistic each tensor was encoded against
    let stem = format!("model.layers.{LAYER}.mlp.experts");
    assert_eq!(enc.prepared.iter().filter(|(l, _)| *l == format!("{stem}/latent_in")).count(), 1, "one shared gate/up statistic");
    assert_eq!(enc.prepared.iter().filter(|(l, _)| *l == format!("{stem}/expert_act.pooled")).count(), 1);
    assert!(
        !enc.prepared.iter().any(|(l, _)| *l == format!("{stem}/expert_act.{COLD}")),
        "the cold expert's thin statistic is not used"
    );
    for e in 0..EXPERTS {
        let p = expert_prefix(LAYER, e);
        let stat_of = |key: String| enc.encoded.iter().find(|(k, _)| *k == key).map(|(_, s)| s.clone()).unwrap();
        assert_eq!(stat_of(format!("{p}gate_proj")), format!("{stem}/latent_in"));
        assert_eq!(stat_of(format!("{p}up_proj")), format!("{stem}/latent_in"));
        let want = if e == COLD { Stat::ExpertActPooled.name() } else { Stat::ExpertAct(e).name() };
        assert_eq!(stat_of(format!("{p}down_proj")), format!("{stem}/{want}"));
        assert_eq!(report["experts"][e]["down_statistic"], json!(want));
        assert_eq!(report["experts"][e]["rows"], json!(if e == COLD { 40 } else { 1000 + 100 * e as u64 }));
    }
    assert_eq!(report["coverage"]["cold_experts"], json!([COLD]));
    assert_eq!(report["coverage"]["floor"], json!(WIDTH));
    assert_eq!(report["cold_policy"], json!("pooled"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_cold_expert_stops_the_layer_under_the_refuse_policy() {
    let root = tmp("refuse");
    let (src_dir, cap_dir, _, _) = fixture(&root);
    let (g, src) = (geometry(), Source::open(&src_dir).unwrap());
    let stats = CaptureDir::open(&cap_dir).unwrap();
    let out = root.join("pack");
    let mut enc = Greedy::new(4);
    match convert_experts(&job(&src, &g, &out, ColdPolicy::Refuse), &stats, &mut enc) {
        Err(LayerError::Cold { layer, floor, experts }) => {
            assert_eq!((layer, floor, experts), (LAYER, WIDTH as u64, vec![COLD]));
        }
        other => panic!("expected a cold-expert refusal, got {:?}", other.map(|_| "a report")),
    }
    assert!(enc.encoded.is_empty() && !out.exists(), "nothing is encoded or written before the refusal");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_same_job_writes_the_same_bytes() {
    let root = tmp("repeat");
    let (src_dir, cap_dir, _, _) = fixture(&root);
    let (g, src) = (geometry(), Source::open(&src_dir).unwrap());
    let stats = CaptureDir::open(&cap_dir).unwrap();
    let run = |name: &str| {
        let out = root.join(name);
        let r = convert_experts(&job(&src, &g, &out, ColdPolicy::Pooled), &stats, &mut Greedy::new(4)).unwrap();
        (std::fs::read_to_string(out.join("layers-01-experts.json")).unwrap(), r["files"].clone())
    };
    let (a, fa) = run("a");
    let (b, fb) = run("b");
    assert_eq!(a, b, "the report, with every file's SHA-256, is the same");
    assert_eq!(fa, fb);
    assert_eq!(fa.as_array().unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_capture_folder_that_does_not_fit_the_layer_is_refused_by_name() {
    let root = tmp("badcap");
    let (src_dir, cap_dir, _, _) = fixture(&root);
    let (g, src) = (geometry(), Source::open(&src_dir).unwrap());
    let out = root.join("pack");
    // routing counts for another expert count
    let path = cap_dir.join("capture.json");
    let mut info: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let saved = info.clone();
    info["routing_counts"].as_array_mut().unwrap().pop();
    std::fs::write(&path, info.to_string()).unwrap();
    let e = convert_experts(&job(&src, &g, &out, ColdPolicy::Pooled), &CaptureDir::open(&cap_dir).unwrap(), &mut Greedy::new(4))
        .unwrap_err();
    assert!(matches!(&e, LayerError::Stat(m) if m.contains("routing counts for 7 experts")), "{e}");
    // a statistic without its row count
    let mut info = saved;
    info["qmaps"].as_object_mut().unwrap().remove("expert_act.2");
    std::fs::write(&path, info.to_string()).unwrap();
    let e = convert_experts(&job(&src, &g, &out, ColdPolicy::Pooled), &CaptureDir::open(&cap_dir).unwrap(), &mut Greedy::new(4))
        .unwrap_err();
    assert!(matches!(&e, LayerError::Stat(m) if m.contains("expert_act.2") && m.contains("row count")), "{e}");
    // a geometry the source does not hold
    let mut wide = geometry();
    wide.experts = EXPERTS + 1;
    let e =
        convert_experts(&job(&src, &wide, &out, ColdPolicy::Pooled), &CaptureDir::open(&cap_dir).unwrap(), &mut Greedy::new(4))
            .unwrap_err();
    assert!(e.to_string().contains("the config implies"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(gb_quant_no_cuda)]
#[test]
fn the_device_core_refuses_by_name_in_a_build_without_cuda() {
    // CoreEncoder is the production encoder; without a device it cannot be built, and says so
    let e = gb_quant::core::dev::Gpu::new(gb_quant::gpu::cublas::MathMode::Pedantic).err().expect("a stub build has no device");
    assert!(!e.to_string().is_empty());
}

/// `REXL3_HY4_HOST_RATES=1 cargo test --release -p gb-quant --test hy4_expert_layer -- --ignored --nocapture`:
/// what one expert of the real shape (3072 x 1536 and 1536 x 1536) costs on the host around the encoder: reading and
/// splitting it, reading its statistic, and hashing its output.
#[test]
#[ignore = "a timing, not a check"]
fn host_side_rates_at_the_real_shape() {
    if std::env::var("REXL3_HY4_HOST_RATES").is_err() {
        eprintln!("not run: REXL3_HY4_HOST_RATES is not set");
        return;
    }
    let (n, inter, latent) = (8usize, 1536usize, 1536usize);
    let root = tmp("rates");
    let gu = Part {
        name: gate_up_name(LAYER),
        dtype: "BF16",
        shape: vec![n, 2 * inter, latent],
        bytes: bf16(&values(1, n * 2 * inter * latent)),
    };
    let dn = Part {
        name: down_name(LAYER),
        dtype: "BF16",
        shape: vec![n, latent, inter],
        bytes: bf16(&values(2, n * latent * inter)),
    };
    write_safetensors(&root.join("m.safetensors"), &[gu, dn], None).unwrap();
    let h: Vec<f32> = values(3, inter * inter);
    write_safetensors(&root.join("h").with_extension("st"), &[f32_part("expert_act.0", inter, &h)], None).unwrap();
    let mut g = geometry();
    (g.experts, g.latent, g.expert_inter) = (n, latent, inter);
    let src = Source::open(&root.join("m.safetensors")).unwrap();
    let t0 = std::time::Instant::now();
    for e in 0..n {
        let x = read_expert(&src, LAYER, e, &g).unwrap();
        assert_eq!(x.gate.w.len(), inter * latent);
    }
    let read_s = t0.elapsed().as_secs_f64() / n as f64;
    let hs = Source::open(&root.join("h.st")).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..n {
        assert_eq!(hs.f32("expert_act.0").unwrap().len(), inter * inter);
    }
    let stat_s = t0.elapsed().as_secs_f64() / n as f64;
    eprintln!(
        "per expert: read and split {:.1} ms ({:.0} MB of bf16), statistic read {:.1} ms (9.4 MB)",
        read_s * 1e3,
        (3 * inter * latent * 2) as f64 / 1e6,
        stat_s * 1e3
    );
    let _ = std::fs::remove_dir_all(&root);
}
