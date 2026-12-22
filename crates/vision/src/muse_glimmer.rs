//! CPU image preprocessing for the Muse-Glimmer vision tower (`MuseGlimmerImageProcessor`, transformers 5.15).
//!
//! The upstream processor resizes on a uint8 tensor through `torchvision.transforms.v2.functional.resize(..., resample=LANCZOS,
//! antialias=True)`, which dispatches to `torch.nn.functional.interpolate(mode="lanczos", antialias=True)` on the CPU. That kernel is
//! reproduced operation for operation in [`crate::torch_resample::lanczos_rgb_torch`]: int16 fixed-point coefficients of the Lanczos-3
//! filter (support 3, widened by the downscale factor; precision chosen per axis), a horizontal and a vertical pass with a uint8
//! intermediate, each rounded with the `2^(p-1)` bias and clipped to `0..=255`.
//!
//! Then the processor rescales and normalises in float32 with the *fused* statistics (`mean * (1 / rescale_factor)` and
//! `std * (1 / rescale_factor)`, because `TorchvisionBackend._fuse_mean_std_and_rescale_factor` folds `1/255` into the normalization)
//! and patchifies: `patches = images.view(b, c, gh, ph, gw, pw).permute(0, 2, 4, 1, 3, 5)` expanded over the temporal axis and
//! flattened, so every patch is `(temporal, channel, patch_h, patch_w)` = 2 x 3 x 14 x 14 = 1,176 values, raster order over the patch
//! grid. The static image repeats its `[3, 14, 14]` patch across both temporal slots. The tower reads the patches as BF16 (the
//! upstream patch embedding casts `pixel_values` to the weight dtype), so the emitted bits are BF16.

use crate::{f32_to_bf16_bits, Preprocessed, Rgb, VisionError};
use serde_json::Value;

/// Patch side in pixels.
pub const PATCH: usize = 14;
/// Temporal patch size of the tower's 3-D patch embedding.
pub const TEMPORAL: usize = 2;
/// Spatial merge (`2 x 2` patches become one language-model token).
pub const MERGE: usize = 2;
/// Values of one patch: `temporal * 3 * 14 * 14`.
pub const PATCH_DIM: usize = TEMPORAL * 3 * PATCH * PATCH;
/// Patch side the processor's `smart_resize` aligns to (`patch_size * merge_size`, 28 pixels).
pub const RESIZE_PATCH: usize = PATCH * MERGE;

/// `smart_resize` of `image_processing_muse_glimmer.py`: pick the integer patch grid (on 28-pixel cells) closest to the input aspect
/// ratio under the token cap. Returns `(target_height, target_width)` in pixels.
pub fn smart_resize(height: usize, width: usize, patch_size: usize, max_tokens: usize) -> (usize, usize) {
    let ps = patch_size as f64;
    let mut ideal_h = height as f64 / ps;
    let mut ideal_w = width as f64 / ps;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    // Python: list(set(itertools.product([floor(h), ceil(h)], [floor(w), ceil(w)]))) — the set order of four small integer
    // pairs; the minimum by aspect-ratio distance is unique for every realistic image, and we keep the product order on ties.
    let hs = [ideal_h.floor(), ideal_h.ceil()];
    let ws = [ideal_w.floor(), ideal_w.ceil()];
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(4);
    for &h in &hs {
        for &w in &ws {
            let (h, w) = (h.max(0.0) as usize, w.max(0.0) as usize);
            if h >= 1 && w >= 1 && h * w <= max_tokens && !candidates.contains(&(h, w)) {
                candidates.push((h, w));
            }
        }
    }
    if candidates.is_empty() {
        let h = (ideal_h.round_ties_even() as isize).max(1) as usize;
        let w = (ideal_w.round_ties_even() as isize).max(1) as usize;
        candidates.push((h, w));
    }
    let target = height as f64 / width as f64;
    let (ph, pw) = *candidates
        .iter()
        .min_by(|a, b| {
            let da = (a.0 as f64 / a.1 as f64 - target).abs();
            let db = (b.0 as f64 / b.1 as f64 - target).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap();
    (ph * patch_size, pw * patch_size)
}

/// Muse-Glimmer image preprocessing parameters, read from the pack's `processor_config.json` (`image_processor`).
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerPreprocessing {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub max_image_tokens: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The processor's `rescale_factor` (1/255): the fused normalization uses `mean / rescale_factor`, `std / rescale_factor`.
    pub rescale_factor: f64,
    /// Resize threads (`0`: `crate::resize::default_workers`).
    pub threads: usize,
}

impl MuseGlimmerPreprocessing {
    /// The pinned processor: patch 14, temporal 2, merge 2, mean = std = 0.5, rescale 1/255, with the operator's token budget
    /// (capped by the processor's own `max_image_tokens`, 4,096).
    pub fn new(max_image_tokens: usize) -> Self {
        Self {
            patch_size: PATCH,
            temporal_patch_size: TEMPORAL,
            merge_size: MERGE,
            max_image_tokens: max_image_tokens.max(1),
            mean: [0.5; 3],
            std: [0.5; 3],
            rescale_factor: 1.0 / 255.0,
            threads: 0,
        }
    }

    /// Read the `image_processor` block of a `processor_config.json`. Every field the recipe fixes is checked; a missing block or a
    /// different tower is refused by name.
    pub fn from_processor_config(json: &Value, requested_max_image_tokens: usize) -> Result<Self, String> {
        let ip = json.get("image_processor").ok_or("processor_config.json: no image_processor")?;
        if let Some(t) = ip.get("image_processor_type").and_then(Value::as_str) {
            if t != "MuseGlimmerImageProcessor" {
                return Err(format!(
                    "processor_config.json: image_processor_type is {t}, expected \"MuseGlimmerImageProcessor\""
                ));
            }
        }
        let usize_of = |k: &str, default: usize| -> Result<usize, String> {
            match ip.get(k) {
                None => Ok(default),
                Some(v) => v
                    .as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| format!("processor_config.json: image_processor.{k} is not a non-negative integer")),
            }
        };
        let patch_size = usize_of("patch_size", PATCH)?;
        let temporal_patch_size = usize_of("temporal_patch_size", TEMPORAL)?;
        let merge_size = usize_of("merge_size", MERGE)?;
        if (patch_size, temporal_patch_size, merge_size) != (PATCH, TEMPORAL, MERGE) {
            return Err(format!(
                "processor_config.json: patch_size/temporal_patch_size/merge_size = {patch_size}/{temporal_patch_size}/{merge_size}, the Muse-Glimmer tower is written for {PATCH}/{TEMPORAL}/{MERGE}"
            ));
        }
        match ip.get("resample") {
            None | Some(Value::Null) => {}
            Some(v) => {
                if v.as_u64() != Some(1) {
                    return Err(format!("processor_config.json: image_processor.resample is {v}, expected 1 (PIL LANCZOS)"));
                }
            }
        }
        let triple = |key: &str| -> Result<[f32; 3], String> {
            let a = ip
                .get(key)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("processor_config.json: no image_processor.{key}"))?;
            if a.len() != 3 {
                return Err(format!("processor_config.json: image_processor.{key} must have 3 values"));
            }
            let mut out = [0f32; 3];
            for (o, v) in out.iter_mut().zip(a) {
                *o = v.as_f64().ok_or_else(|| format!("processor_config.json: image_processor.{key} must be numbers"))? as f32;
            }
            Ok(out)
        };
        let mean = triple("image_mean")?;
        let std = triple("image_std")?;
        if std.iter().any(|&s| !(s > 0.0)) {
            return Err("processor_config.json: image_processor.image_std must be positive".into());
        }
        let rescale_factor = match ip.get("rescale_factor") {
            None | Some(Value::Null) => 1.0 / 255.0,
            Some(v) => {
                v.as_f64().filter(|x| *x > 0.0).ok_or("processor_config.json: image_processor.rescale_factor is not positive")?
            }
        };
        if (rescale_factor - 1.0 / 255.0).abs() > 1e-12 {
            return Err(format!("processor_config.json: image_processor.rescale_factor is {rescale_factor}, expected 1/255"));
        }
        let proc_cap = match ip.get("max_image_tokens") {
            None | Some(Value::Null) => 4096,
            Some(v) => v
                .as_u64()
                .map(|x| x as usize)
                .filter(|&x| x >= 1)
                .ok_or("processor_config.json: image_processor.max_image_tokens is not positive")?,
        };
        Ok(Self {
            patch_size,
            temporal_patch_size,
            merge_size,
            max_image_tokens: requested_max_image_tokens.clamp(1, proc_cap),
            mean,
            std,
            rescale_factor,
            threads: 0,
        })
    }

    /// The canvas `(width, height)` and patch grid `(1, grid_h, grid_w)` of a `width x height` image.
    pub fn geometry(&self, width: usize, height: usize) -> (usize, usize, usize, usize) {
        if width == 0 || height == 0 {
            return (0, 0, 0, 0);
        }
        let factor = self.patch_size * self.merge_size;
        let (rh, rw) = smart_resize(height, width, factor, self.max_image_tokens);
        (rw, rh, rh / self.patch_size, rw / self.patch_size)
    }

    /// Normalisation constants the processor's fused rescale+normalize uses, per channel (`mean / rescale`, `std / rescale`).
    fn norm_consts(&self, c: usize) -> (f32, f32) {
        let inv = (1.0f64 / self.rescale_factor) as f32;
        (self.mean[c] * inv, self.std[c] * inv)
    }
}

impl crate::preprocessor::ImagePreprocessor for MuseGlimmerPreprocessing {
    fn family(&self) -> &'static str {
        "muse-glimmer"
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        format!(
            "muse-glimmer-vision-v2:p{}m{}t{}:tok{}:rf{}:mean{}:std{}",
            self.patch_size,
            self.merge_size,
            self.temporal_patch_size,
            self.max_image_tokens,
            self.rescale_factor.to_bits(),
            bits(&self.mean),
            bits(&self.std)
        )
    }

    /// PNG, JPEG or WebP to 8-bit RGB with the alpha channel dropped (`Image.convert("RGB")`).
    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        crate::rgb_decode::decode_rgb(bytes, crate::rgb_decode::AlphaPolicy::Drop)
    }

    fn plan(&self, width: usize, height: usize) -> Result<crate::preprocessor::ImagePlan, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::Unsupported(format!("{width}x{height}: both sides must be at least 1 pixel")));
        }
        let (rw, rh, gh, gw) = self.geometry(width, height);
        let m2 = self.merge_size * self.merge_size;
        Ok(crate::preprocessor::ImagePlan { canvas: (rw, rh), grid: (1, gh, gw), tokens: gh * gw / m2 })
    }

    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        if img.data.len() != img.width * img.height * 3 {
            return Err(VisionError::Decode("RGB buffer does not match its size".into()));
        }
        let (rw, rh, gh, gw) = self.geometry(img.width, img.height);
        if gh % self.merge_size != 0 || gw % self.merge_size != 0 || gh == 0 || gw == 0 {
            return Err(VisionError::Unsupported(format!(
                "{width}x{height}: resized grid {gh}x{gw} is not a positive multiple of {}",
                self.merge_size,
                width = img.width,
                height = img.height
            )));
        }
        // LANCZOS on a uint8 tensor: byte-identical to tvF.resize (torch_resample::lanczos_rgb_torch).
        let resized;
        let rgb: &[u8] = if (rw, rh) != (img.width, img.height) {
            resized = crate::torch_resample::lanczos_rgb_torch_with(&img.data, img.width, img.height, rw, rh, self.threads);
            &resized
        } else {
            &img.data
        };
        let p = self.patch_size;
        let mut lut = [[0u16; 256]; 3];
        for c in 0..3 {
            let (m, s) = self.norm_consts(c);
            for v in 0..256 {
                lut[c][v] = f32_to_bf16_bits((v as f32 - m) / s);
            }
        }
        // Raster patch order (grid_h, grid_w); inner layout (temporal, channel, patch_h, patch_w), temporal repeated.
        let mut patches = vec![0u16; gh * gw * PATCH_DIM];
        let mut idx = 0usize;
        for pr in 0..gh {
            for pc in 0..gw {
                for _t in 0..self.temporal_patch_size {
                    for c in 0..3 {
                        let lt = &lut[c];
                        for r in 0..p {
                            let row = ((pr * p + r) * rw + pc * p) * 3 + c;
                            for k in 0..p {
                                patches[idx] = lt[rgb[row + k * 3] as usize];
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
        debug_assert_eq!(idx, patches.len());
        let pixel_hash = crate::pixel_hash(rw, rh, rgb);
        Ok(Preprocessed { size: (rw, rh), grid: (1, gh, gw), patches, patch_dim: PATCH_DIM, pixel_hash })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessor::ImagePreprocessor;

    #[test]
    fn smart_resize_matches_the_processor_on_known_shapes() {
        // (height, width) -> (resized_h, resized_w)
        for ((h, w), want) in
            [((224, 224), (224, 224)), ((560, 1120), (560, 1120)), ((960, 480), (952, 476)), ((777, 333), (784, 336))]
        {
            assert_eq!(smart_resize(h, w, RESIZE_PATCH, 4096), want, "{h}x{w}");
        }
    }

    #[test]
    fn the_processor_config_parses_and_refuses_another_tower() {
        let json: Value = serde_json::from_str(
            r#"{"image_processor":{"do_convert_rgb":true,"do_normalize":true,"do_rescale":true,"do_resize":true,
                "image_mean":[0.5,0.5,0.5],"image_processor_type":"MuseGlimmerImageProcessor","image_std":[0.5,0.5,0.5],
                "max_image_tokens":4096,"merge_size":2,"patch_size":14,"resample":1,
                "rescale_factor":0.00392156862745098,"temporal_patch_size":2}}"#,
        )
        .unwrap();
        let p = MuseGlimmerPreprocessing::from_processor_config(&json, 4096).unwrap();
        assert_eq!((p.patch_size, p.temporal_patch_size, p.merge_size, p.max_image_tokens), (14, 2, 2, 4096));
        assert_eq!(p.id().starts_with("muse-glimmer-vision-v2:p14m2t2:tok4096:"), true, "{}", p.id());
        let tight = MuseGlimmerPreprocessing::from_processor_config(&json, 1024).unwrap();
        assert_eq!(tight.max_image_tokens, 1024, "--max-image-tokens lowers the cap");
        let mut bad = json.clone();
        bad["image_processor"]["image_processor_type"] = Value::from("Qwen2VLImageProcessor");
        assert!(MuseGlimmerPreprocessing::from_processor_config(&bad, 4096).unwrap_err().contains("MuseGlimmer"));
        let mut bad = json.clone();
        bad["image_processor"]["resample"] = Value::from(3);
        assert!(MuseGlimmerPreprocessing::from_processor_config(&bad, 4096).unwrap_err().contains("LANCZOS"));
    }

    #[test]
    fn the_geometry_of_the_four_bench_images_matches_the_processor() {
        let p = MuseGlimmerPreprocessing::new(4096);
        for ((w, h), (rw, rh, gh, gw)) in [
            ((224usize, 224usize), (224, 224, 16, 16)),
            ((1120, 560), (1120, 560, 40, 80)),
            ((480, 960), (476, 952, 68, 34)),
            ((333, 777), (336, 784, 56, 24)),
        ] {
            assert_eq!(p.geometry(w, h), (rw, rh, gh, gw), "{w}x{h}");
            let plan = crate::preprocessor::ImagePreprocessor::plan(&p, w, h).unwrap();
            assert_eq!((plan.canvas, plan.grid, plan.tokens), ((rw, rh), (1, gh, gw), gh * gw / 4));
        }
    }
}
