//! The Ling-3.2-Air vision tower on the device against the f32 host reference (`families::bailing_moe_v3::vision`).
//!
//! - `the_encoder_serves_the_host_reference_without_a_device` (every build): the synthetic tiny tower (the real head dim, patch width,
//!   merge and projector) through `BailingEncoder::new`. Without a device on this thread the encoder serves the host reference and says
//!   so; with one it runs on the device. Either way the features agree with the reference, and a non-finite image is refused as
//!   `Numeric`, not answered.
//! - `the_device_tower_matches_the_host_reference` (ignored: needs a CUDA device; fails, not skips, without one): the same tiny
//!   tower on the device against the reference on several grids: cosine >= 0.9999 per token, no non-finite value.
//! - `device_tower_matches_the_host_reference_on_the_pack` (ignored; a CUDA build with `REXL3_LING32_PACK=<pack dir>`, which it
//!   refuses to run without): the pack's 333
//!   tensors on the device against the host reference, with the timings. Its gate is `PACK_MIN_TOKEN_COSINE` (0.9995, see there).
//!   Run it with `cargo test --release -p gb-model --test bailing_ling32_device_tower -- --ignored --nocapture`.

use gb_model::error::ModelError;
use gb_model::families::bailing_moe_v3::config::VisionConfig;
use gb_model::families::bailing_moe_v3::vision::{synthetic, HostVision, ProjectedImage};
use gb_model::families::bailing_moe_v3::vision_device::DeviceTower;
use gb_model::families::bailing_moe_v3::vision_serve::{load_tower, BailingEncoder, HOST_FALLBACK_ENV};
use gb_model::serve::FeatureBudget;
use gb_model::serve::ImageEncoder;
use gb_vision::Preprocessed;
use std::path::PathBuf;
use std::time::Instant;

const TEXT: usize = 64;

/// A tiny tower with the real head dim (288 / 4 heads = 72), patch width (1536) and merge (2): the shapes the device kernels take.
fn tiny() -> VisionConfig {
    VisionConfig {
        depth: 2,
        hidden: 288,
        intermediate: 100,
        heads: 4,
        in_channels: 3,
        patch_size: 16,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 16,
        out_hidden_size: TEXT,
    }
}

/// fp16 patch rows in about [-1, 1): a deterministic hash of the index, not a smooth image (the towers' numerics are what is compared).
fn patches(gh: usize, gw: usize, pin: usize, seed: u32) -> Vec<u16> {
    (0..gh * gw * pin)
        .map(|i| {
            let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) as f64 / (1u64 << 24) as f64;
            gb_exl3::f16::f64_to_f16(v * 2.0 - 1.0)
        })
        .collect()
}

fn image(cfg: &VisionConfig, gh: usize, gw: usize, seed: u32) -> Preprocessed {
    Preprocessed {
        size: (gw * 16, gh * 16),
        grid: (1, gh, gw),
        patches: patches(gh, gw, cfg.patch_in(), seed),
        patch_dim: cfg.patch_in(),
        pixel_hash: seed as u64,
    }
}

/// The reference's input: the fp16 values the encoder reads, widened.
fn seen(pre: &Preprocessed) -> Vec<f32> {
    pre.patches.iter().map(|&h| gb_exl3::f16::f16_to_f64(h) as f32).collect()
}

/// (smallest per-row cosine, largest absolute difference, non-finite count) of `got` against `want`, `width` values a row.
fn compare(got: &[f32], want: &[f32], width: usize) -> (f64, f64, usize) {
    assert_eq!(got.len(), want.len(), "the outputs have different lengths");
    let (mut min_cos, mut max_abs, nonfinite) = (1f64, 0f64, got.iter().filter(|v| !v.is_finite()).count());
    for (a, b) in got.chunks(width).zip(want.chunks(width)) {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&p, &q) in a.iter().zip(b) {
            let (p, q) = (p as f64, q as f64);
            ab += p * q;
            aa += p * p;
            bb += q * q;
            max_abs = max_abs.max((p - q).abs());
        }
        min_cos = min_cos.min(ab / (aa.sqrt() * bb.sqrt()).max(1e-30));
    }
    (min_cos, max_abs, nonfinite)
}

fn device_here() -> bool {
    gb_cuda::rt::current_device().is_ok()
}

/// Both tests below touch the process environment (`REXL3_LING32_HOST_VISION`): run them one at a time.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_encoder_serves_the_host_reference_without_a_device() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let cfg = tiny();
    let host = synthetic(&cfg, TEXT, 11);
    // The f32 host reference is an explicit opt-in: without a device the constructor fails closed unless the switch is set.
    if !device_here() {
        std::env::set_var(HOST_FALLBACK_ENV, "1");
    }
    let mut enc = BailingEncoder::new(host.clone(), 64, FeatureBudget::new(64 * 64 * 2 * 8))
        .expect("the device tower, or the opted-in host reference");
    let pre = image(&cfg, 4, 6, 3);
    let out = enc.encode(&pre).expect("a 4 x 6 grid is 6 tokens");
    assert_eq!((out.tokens, out.merged), (6, (2, 3)));
    let want = host.forward(&seen(&pre), &[[1, 4, 6]]).unwrap();
    let feats = gb_model::serve::feature_ref::<ProjectedImage>(&*out.features).expect("the projected rows");
    assert_eq!((feats.tokens, feats.hidden), (want.tokens, TEXT));
    if enc.on_device() {
        // the device rounds its fp16 operands and returns bf16 features: the reference's numbers to bf16 precision
        let got: Vec<f32> = feats.bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let (min_cos, _, nonfinite) = compare(&got, &want.projector_out, TEXT);
        assert_eq!(nonfinite, 0);
        assert!(min_cos >= 0.9995, "device encoder token cosine {min_cos}");
    } else {
        // no device on this thread: the host reference itself, rounded to bf16 as the features are
        assert_eq!(feats, &ProjectedImage::from_f32(want.tokens, TEXT, &want.projector_out).unwrap());
    }
    // a non-finite image is refused as a numeric error, on either tower
    let mut bad = image(&cfg, 4, 4, 4);
    bad.patches[7] = 0x7e00; // fp16 NaN
    match enc.encode(&bad) {
        Err(ModelError::Numeric(m)) => assert!(m.contains("not finite"), "{m}"),
        other => panic!("expected a Numeric refusal, got {:?}", other.map(|e| e.tokens)),
    }
    // a grid that is not whole merge blocks is refused by name, before any launch
    let odd = Preprocessed { grid: (1, 3, 4), ..image(&cfg, 4, 4, 5) };
    assert!(enc.encode(&odd).is_err());
}

#[test]
fn without_a_device_the_host_reference_is_an_explicit_opt_in() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let cfg = tiny();
    let host = synthetic(&cfg, TEXT, 12);
    if device_here() {
        // With a device the tower builds there and nothing has to fail closed: the arm asserts that, rather than reading as a
        // pass. The fail-closed refusal is the no-device arm below.
        let dev = DeviceTower::new(&host).expect("the tiny tower builds on the device");
        assert!(dev.weight_bytes() > 0);
        return;
    }
    std::env::remove_var(HOST_FALLBACK_ENV);
    let e = BailingEncoder::new(host, 64, FeatureBudget::new(64 * 64 * 2 * 8))
        .err()
        .expect("fail closed without the opt-in")
        .to_string();
    assert!(e.contains("--no-vision") && e.contains("REXL3_LING32_HOST_VISION"), "unexpected refusal: {e}");
}

#[test]
#[ignore = "needs a CUDA device"]
#[cfg(not(rexl3_no_cuda))]
fn the_device_tower_matches_the_host_reference() {
    assert!(device_here(), "this test needs a CUDA device on this thread: run it on the GPU box (`--ignored`)");
    let cfg = tiny();
    let host: HostVision = synthetic(&cfg, TEXT, 12);
    let mut dev = DeviceTower::new(&host).expect("the tiny tower is built on the device");
    for (gh, gw) in [(4usize, 4usize), (4, 6), (8, 6)] {
        let pre = image(&cfg, gh, gw, 5);
        let want = host.forward(&seen(&pre), &[[1, gh, gw]]).unwrap();
        let got = dev.forward(&pre.patches, gh, gw).expect("the device tower");
        let (min_cos, max_abs, nonfinite) = compare(&got, &want.projector_out, TEXT);
        println!("grid {gh}x{gw}: token cosine min {min_cos:.6}, max abs {max_abs:.2e}, nonfinite {nonfinite}");
        assert_eq!(nonfinite, 0);
        assert!(min_cos >= 0.9999, "grid {gh}x{gw}: token cosine {min_cos}");
    }
}

/// Per-token cosine gate for the 28-block pack tower (the tiny synthetic tower keeps 0.9999). Measured on the real Ling-3.2-Air pack,
/// the minimum per-token cosine was 0.999882 at 16x16, 0.999874 at 12x20 and 0.999612 at 36x28; the 36x28 residual is attributed to
/// single-term FP16 GEMM weight rounding in the deeper tower, so the gate is 0.9995 on every grid.
const PACK_MIN_TOKEN_COSINE: f64 = 0.9995;

#[test]
#[ignore = "needs a CUDA build and the Ling-3.2-Air pack: REXL3_LING32_PACK=<pack dir>"]
#[cfg(not(rexl3_no_cuda))]
fn device_tower_matches_the_host_reference_on_the_pack() {
    let dir = std::env::var_os("REXL3_LING32_PACK").expect("REXL3_LING32_PACK must name the Ling-3.2-Air pack");
    let dir = PathBuf::from(dir);
    let cfg = gb_model::families::bailing_moe_v3::BailingConfig::from_dir(&dir).unwrap();
    let ck = gb_exl3::checkpoint::scan(&dir, false).unwrap();
    let inv = gb_model::families::bailing_moe_v3::inventory::PackInventory::from_checkpoint(&ck).unwrap();
    let pack = gb_model::families::bailing_moe_v3::load::BailingPack::from_inventory(&inv, cfg.clone()).unwrap();
    let vision = pack.weights.vision.as_ref().expect("the pack has a vision tower");
    let t0 = Instant::now();
    let host = load_tower(&cfg, &dir, &pack.weights.files, vision).unwrap();
    let mut dev = DeviceTower::new(&host).expect("the pack's tower is built on the device");
    println!("loaded in {:.1} s; device weights {} MiB", t0.elapsed().as_secs_f64(), dev.weight_bytes() >> 20);
    let pin = host.cfg.patch_in();
    for (i, &(gh, gw)) in [(16usize, 16usize), (12, 20), (36, 28)].iter().enumerate() {
        let x = patches(gh, gw, pin, 7 + i as u32);
        let pixels: Vec<f32> = x.iter().map(|&b| gb_exl3::f16::f16_to_f64(b) as f32).collect();
        let t = Instant::now();
        let want = host.forward(&pixels, &[[1, gh, gw]]).unwrap();
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        let _ = dev.forward(&x, gh, gw).unwrap();
        let t = Instant::now();
        let got = dev.forward(&x, gh, gw).unwrap();
        let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
        let (min_cos, max_abs, nonfinite) = compare(&got, &want.projector_out, TEXT);
        println!(
            "grid {gh}x{gw}: tokens {} cos min {min_cos:.6} max abs {max_abs:.2e} nonfinite {nonfinite} host {cpu_ms:.0} ms device {gpu_ms:.1} ms",
            want.tokens
        );
        assert_eq!(nonfinite, 0);
        assert!(min_cos >= PACK_MIN_TOKEN_COSINE, "grid {gh}x{gw}: token cosine {min_cos}");
    }
}
