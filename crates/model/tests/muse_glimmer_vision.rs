//! PyTorch golden-oracle parity for the Muse-Glimmer vision tower and preprocessing, plus exact cold encode latency.
//!
//! Runs when `$REXL3_MUSE_VISION_ORACLE_DIR` holds the staged fixtures (`DONE`, `manifest.json`,
//! `*_pixel_values.f32`, `*_final_features.bf16`) and the multimodal pack (`$REXL3_MUSE_VISION_PACK`) exists;
//! skips cleanly otherwise (no GPU / no fixtures).
//!
//! For each of the four images (`sq_224`, `wide_1120x560`, `ocr_480x960`, `odd_333x777`) it checks:
//! 1. `MuseGlimmerPreprocessing` patch bits equal `bf16(pixel_values.f32)` of the upstream `MuseGlimmerImageProcessor` (bit-exact);
//! 2. the GPU tower (50 ViT layers + adapter + projection + `perception_emb_norm`) written from the upstream `pixel_values`
//!    matches PyTorch's golden `final_features.bf16` with cosine similarity >= 0.9999 and BF16 rel-L2 <= 1e-2;
//! 3. the same through the end-to-end path raw PNG -> `MuseGlimmerPreprocessing` -> tower;
//! 4. the vision geometry (`window_index`, `cu_window_seqlens`) equals the manifest's.

use gb_model::families::muse_glimmer::config::MuseGlimmerConfig;
use gb_model::families::muse_glimmer::vision::{
    image_token_cap, MuseGlimmerVisionTower, MuseGlimmerVisionWeights, VisionGeometry, MAX_IMAGE_TOKENS, PATCHES_PER_TOKEN,
};
use gb_vision::f32_to_bf16_bits;
use gb_vision::muse_glimmer::MuseGlimmerPreprocessing;
use gb_vision::preprocessor::ImagePreprocessor;
use std::time::Instant;

const IMAGES: [&str; 4] = ["sq_224", "wide_1120x560", "ocr_480x960", "odd_333x777"];

fn bf16_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn dot_norms(a: &[u16], b: &[u16]) -> (f64, f64, f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut diff, mut maxd) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (fx, fy) = (bf16_f32(x) as f64, bf16_f32(y) as f64);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
        let d = fx - fy;
        diff += d * d;
        maxd = maxd.max(d.abs());
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    let rel = (diff / nb).sqrt();
    (cos, rel, maxd, na.sqrt(), nb.sqrt())
}

fn read_u16(path: &std::path::Path) -> Vec<u16> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(b.len() % 2, 0);
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn read_f32(path: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn preprocessing_and_tower_match_the_pytorch_oracle_on_all_four_images() {
    let oracle = match std::env::var("REXL3_MUSE_VISION_ORACLE_DIR") {
        Ok(v) => std::path::PathBuf::from(v),
        Err(_) => {
            eprintln!("muse vision oracle test skipped: REXL3_MUSE_VISION_ORACLE_DIR is not set");
            return;
        }
    };
    let pack_dir = match std::env::var("REXL3_MUSE_VISION_PACK") {
        Ok(v) => std::path::PathBuf::from(v),
        Err(_) => {
            eprintln!("muse vision oracle test skipped: REXL3_MUSE_VISION_PACK is not set");
            return;
        }
    };
    if !oracle.join("DONE").exists() || !oracle.join("manifest.json").exists() || !pack_dir.join("config.json").exists() {
        eprintln!("muse vision oracle test skipped: fixtures or pack missing ({} / {})", oracle.display(), pack_dir.display());
        return;
    }
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(oracle.join("manifest.json")).unwrap()).unwrap();

    let cfg = MuseGlimmerConfig::from_dir(&pack_dir).expect("pack config");
    let vcfg = cfg.vision.as_ref().expect("vision_config");
    let proc_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(pack_dir.join("processor_config.json")).unwrap()).unwrap();
    let pp = MuseGlimmerPreprocessing::from_processor_config(&proc_json, MAX_IMAGE_TOKENS).expect("processor_config");
    assert_eq!(image_token_cap(&cfg, MAX_IMAGE_TOKENS), 4096);

    let pack = gb_model::pack::Pack::open(&pack_dir).expect("open pack");
    let t0 = Instant::now();
    let vw = MuseGlimmerVisionWeights::load(&pack, vcfg, |_, _| {}).expect("load vision weights");
    eprintln!(
        "VISION_WEIGHTS bytes={} gib={:.3} load_ms={:.1}",
        vw.bytes,
        vw.bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut tower = MuseGlimmerVisionTower::new(vw, vcfg, MAX_IMAGE_TOKENS * PATCHES_PER_TOKEN).expect("tower");
    let st = gb_cuda::rt::Stream::new().expect("stream");
    let mut all_ok = true;

    for name in IMAGES {
        let im = &manifest["images"][name];
        let (gh, gw) = (im["grid_thw"][0][1].as_u64().unwrap() as usize, im["grid_thw"][0][2].as_u64().unwrap() as usize);
        let p = gh * gw;
        let n = p / 4;
        let geo = VisionGeometry::new(gh, gw);
        assert_eq!(geo.patches, p);
        assert_eq!(geo.merged, n);
        let wi: Vec<i32> = im["window_index"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        let cuw: Vec<i32> = im["cu_window_seqlens"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        assert_eq!(geo.window_index, wi, "{name}: window_index");
        assert_eq!(geo.cu_window, cuw, "{name}: cu_window_seqlens");

        // 1. preprocessing vs upstream pixel_values (BF16 bits)
        let pv = read_f32(&oracle.join(im["tensors"]["pixel_values"]["file"].as_str().unwrap()));
        assert_eq!(pv.len(), p * 1176, "{name}: pixel_values size");
        let pv_bf: Vec<u16> = pv.iter().map(|&x| f32_to_bf16_bits(x)).collect();

        let png = std::fs::read(oracle.join("images").join(format!("{name}.png"))).unwrap();
        let rgb = pp.decode(&png).unwrap();
        let pre = pp.preprocess(&rgb).unwrap();
        assert_eq!(pre.grid, (1, gh, gw), "{name}: preprocessing grid");
        assert_eq!(pre.patches.len(), p * 1176, "{name}: patches len");
        let mism = pre.patches.iter().zip(&pv_bf).filter(|(a, b)| a != b).count();
        let max_pix_diff =
            pre.patches.iter().zip(&pv_bf).map(|(&a, &b)| (bf16_f32(a) - bf16_f32(b)).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "PREPROC {name} grid={gh}x{gw} patch_mismatch_bits={mism}/{} max_bf16_diff={max_pix_diff:.6e} pixel_hash={:016x}",
            p * 1176,
            pre.pixel_hash
        );
        if mism != 0 {
            all_ok = false;
        }

        // 2. tower from upstream pixel_values
        let mut out_pv = gb_cuda::rt::DevBuf::alloc(n * 6656 * 2).unwrap();
        let t = Instant::now();
        tower.encode(&pv_bf, (gh, gw), &mut out_pv, &st).unwrap();
        let pv_ms = t.elapsed().as_secs_f64() * 1e3;
        let got_pv: Vec<u16> = out_pv.to_vec().unwrap();

        // 3. tower from raw PNG -> preprocessing
        let mut out_e2e = gb_cuda::rt::DevBuf::alloc(n * 6656 * 2).unwrap();
        let t = Instant::now();
        tower.encode(&pre.patches, (gh, gw), &mut out_e2e, &st).unwrap();
        let e2e_ms = t.elapsed().as_secs_f64() * 1e3;
        let got_e2e: Vec<u16> = out_e2e.to_vec().unwrap();

        let want: Vec<u16> = read_u16(&oracle.join(im["tensors"]["final_features"]["file"].as_str().unwrap()));
        assert_eq!(want.len(), n * 6656, "{name}: oracle features size");
        let (cos_pv, rel_pv, max_pv, _, _) = dot_norms(&got_pv, &want);
        let (cos_e2e, rel_e2e, max_e2e, _, _) = dot_norms(&got_e2e, &want);
        let (eq, _) = {
            let same = got_pv.iter().zip(&got_e2e).filter(|(a, b)| a == b).count();
            (same, got_pv.len())
        };
        eprintln!(
            "PARITY {name} tokens={n} pixel_values: cos={cos_pv:.8} rel_l2={rel_pv:.6e} max_abs={max_pv:.4} encode_ms={pv_ms:.1} | e2e: cos={cos_e2e:.8} rel_l2={rel_e2e:.6e} max_abs={max_e2e:.4} encode_ms={e2e_ms:.1} | pv_vs_e2e_bits_equal={eq}/{}",
            got_pv.len()
        );
        if cos_pv < 0.9999 || rel_pv > 1e-2 || cos_e2e < 0.9999 || rel_e2e > 1e-2 {
            all_ok = false;
        }
    }
    assert!(all_ok, "muse vision oracle parity failed (see PARITY / PREPROC lines above)");
}
