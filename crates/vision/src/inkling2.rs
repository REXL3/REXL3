//! Inkling-2-Mini's image preprocessing as an [`ImagePreprocessor`]: the reference `Inkling2ImageProcessor` (`image_processing_inkling2.py`,
//! `transformers@046bdb8cc2`), with the server's token budget as its only limit.
//!
//! The image is not resized. It is padded on the right and the bottom to whole 40 px cells with -1.0 on the 0-255 scale, rescaled by
//! 1/255 and normalised. One 40 x 40 px cell is one image token, so the grid is `ceil(H / 40) x ceil(W / 40)`. An image with alpha is
//! composited onto the 8 px checkerboard of 204 and 153 first (`convert_to_rgb`): [`AlphaPolicy::CompositeCheckerboard8`].
//!
//! The patch layout is the tower's: the native patch grid `(2h, 2w)` in row-major order, each native patch (20 x 20 x 3) flattened as
//! (row, col, channel). Token `(i, j)` is the 2 x 2 native patches at `(2i..2i+2, 2j..2j+2)`. The 32 x 32 position table is resampled
//! on the host by [`interpolate_posemb`] (f64, `align_corners = False`).

use serde_json::Value;

use crate::posemb;
use crate::preprocessor::{ImagePlan, ImagePreprocessor};
use crate::rgb_decode::{decode_rgb, AlphaPolicy};
use crate::{f32_to_f16_bits, pixel_hash, Preprocessed, Rgb, VisionError};

/// The native ViT patch side of the Inkling-2-Mini tower (`vision_config.native_patch_size`).
pub const INKLING2_NATIVE_PATCH: usize = 20;
/// The adapter's spatial merge (`vision_config.adapter_merge_size`): 2 x 2 native patches become one language-model token.
pub const INKLING2_MERGE: usize = 2;
/// The pixel side of one merged cell (`native x merge`, 40): the processor's `size`.
pub const INKLING2_CELL_SIDE: usize = INKLING2_NATIVE_PATCH * INKLING2_MERGE;
/// Floats in one native patch: 3 channels x native x native (the tower's `patch_embedding` input width).
pub const INKLING2_PATCH_DIM: usize = 3 * INKLING2_NATIVE_PATCH * INKLING2_NATIVE_PATCH;
/// The value the reference pads an image with, on the 0-255 scale and before the rescale (`pad(..., fill_value=-1.0)`).
pub const INKLING2_PAD_VALUE: f32 = -1.0;
/// `processor_config.json` `rescale_factor` (1/255, as the reference spells it).
pub const INKLING2_RESCALE: f32 = 1.0 / 255.0;

/// Inkling-2-Mini's image preprocessing for one pack's statistics and one token budget.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Preprocessing {
    pub native_patch: usize,
    pub merge: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The most image tokens (merged cells) one image may take: `--max-image-tokens`. A larger grid is refused, never shrunk.
    pub max_cells: usize,
}

impl Inkling2Preprocessing {
    /// The preprocessing of `processor_config.json`: `image_processor.image_mean` and `image_std` (3 each), and `size` (height and width
    /// both equal to the cell side). A processor that says otherwise is refused by name.
    pub fn from_processor_config(json: &Value, max_cells: usize) -> Result<Self, String> {
        let ip = json.get("image_processor").ok_or("processor_config.json: no image_processor")?;
        let triple = |key: &str| -> Result<[f32; 3], String> {
            let a = ip.get(key).and_then(|v| v.as_array()).ok_or_else(|| format!("processor_config.json: no {key}"))?;
            if a.len() != 3 {
                return Err(format!("processor_config.json: {key} must have 3 values"));
            }
            let mut out = [0f32; 3];
            for (o, v) in out.iter_mut().zip(a) {
                *o = v.as_f64().ok_or_else(|| format!("processor_config.json: {key} must be numbers"))? as f32;
            }
            Ok(out)
        };
        let (mean, std) = (triple("image_mean")?, triple("image_std")?);
        if std.iter().any(|&s| !(s > 0.0)) {
            return Err("processor_config.json: image_std must be positive".into());
        }
        let side = |k: &str| ip.get("size").and_then(|s| s.get(k)).and_then(|v| v.as_u64());
        if side("height") != Some(INKLING2_CELL_SIDE as u64) || side("width") != Some(INKLING2_CELL_SIDE as u64) {
            return Err(format!(
                "processor_config.json: size must be {INKLING2_CELL_SIDE}x{INKLING2_CELL_SIDE} (the merged cell)"
            ));
        }
        Self::new(mean, std, max_cells)
    }

    /// The preprocessing of the pinned tower with these statistics and cell budget.
    pub fn new(mean: [f32; 3], std: [f32; 3], max_cells: usize) -> Result<Self, String> {
        if max_cells == 0 {
            return Err("the Inkling-2-Mini image cell budget must be at least 1".into());
        }
        Ok(Self { native_patch: INKLING2_NATIVE_PATCH, merge: INKLING2_MERGE, mean, std, max_cells })
    }

    /// The image-token grid `(rows, cols)` of a `width x height` image: `ceil(height / 40) x ceil(width / 40)`, the reference's own grid
    /// (no resize, no cap). A grid over the budget is refused by name.
    pub fn cell_grid(&self, width: usize, height: usize) -> Result<(usize, usize), VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::Unsupported(format!("{width}x{height}: both sides must be at least 1 pixel")));
        }
        let (rows, cols) = (height.div_ceil(INKLING2_CELL_SIDE), width.div_ceil(INKLING2_CELL_SIDE));
        if rows * cols > self.max_cells {
            return Err(VisionError::Unsupported(format!(
                "{width}x{height} is {} image tokens, over the budget of {} (--max-image-tokens)",
                rows * cols,
                self.max_cells
            )));
        }
        Ok((rows, cols))
    }
}

impl ImagePreprocessor for Inkling2Preprocessing {
    fn family(&self) -> &'static str {
        "inkling2-mini"
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        format!(
            "inkling2-mini-v3:p{}m{}:cells{}:mean{}:std{}",
            self.native_patch,
            self.merge,
            self.max_cells,
            bits(&self.mean),
            bits(&self.std)
        )
    }

    /// PNG, JPEG or WebP to RGB. An image with alpha is composited onto the 8 px checkerboard of 204 and 153 (the reference's
    /// `convert_to_rgb`); an image without alpha is `image.convert("RGB")`.
    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        decode_rgb(bytes, AlphaPolicy::CompositeCheckerboard8)
    }

    fn plan(&self, width: usize, height: usize) -> Result<ImagePlan, VisionError> {
        let (h, w) = self.cell_grid(width, height)?;
        let side = self.native_patch * self.merge;
        Ok(ImagePlan { canvas: (w * side, h * side), grid: (1, h * self.merge, w * self.merge), tokens: h * w })
    }

    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        if img.data.len() != img.width * img.height * 3 {
            return Err(VisionError::Decode("RGB buffer does not match its size".into()));
        }
        let plan = self.plan(img.width, img.height)?;
        let (cw, ch) = plan.canvas;
        let (iw, ih) = (img.width, img.height);
        let p = self.native_patch;
        let (gh, gw) = (plan.grid.1, plan.grid.2); // the native patch grid
        let mut patches = Vec::with_capacity(gh * gw * INKLING2_PATCH_DIM);
        for pr in 0..gh {
            for pc in 0..gw {
                for dy in 0..p {
                    for dx in 0..p {
                        let (y, x) = (pr * p + dy, pc * p + dx);
                        // the padding is outside the image, on the 0-255 scale (`fill_value = -1.0`); the rescale and the normalise follow it
                        let inside = y < ih && x < iw;
                        for c in 0..3 {
                            let raw = if inside { img.data[(y * iw + x) * 3 + c] as f32 } else { INKLING2_PAD_VALUE };
                            let v = (raw * INKLING2_RESCALE - self.mean[c]) / self.std[c];
                            patches.push(f32_to_f16_bits(v));
                        }
                    }
                }
            }
        }
        debug_assert_eq!(gh, ch / p);
        debug_assert_eq!(gw * p, cw);
        // the pixel hash of the padded canvas's size and the unpadded RGB bytes: the reference's cache identity of this image
        let h = pixel_hash(cw, ch, &img.data);
        Ok(Preprocessed { size: (cw, ch), grid: plan.grid, patches, patch_dim: INKLING2_PATCH_DIM, pixel_hash: h })
    }
}

/// The Inkling-2-Mini position table (`[32 * 32, dim]` row-major) resampled to a `rows x cols` patch grid, in f64: see [`posemb`].
pub fn interpolate_posemb(table: &[f32], dim: usize, rows: usize, cols: usize) -> Vec<f32> {
    posemb::interpolate(table, posemb::INKLING2_POSEMB_SIDE, dim, rows, cols)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pp() -> Inkling2Preprocessing {
        Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap()
    }

    /// The reference's normalised value of a 0-255 sample (`(x / 255 - mean) / std`), in f32 as the processor computes it.
    fn norm(raw: f32, mean: f32, std: f32) -> f32 {
        (raw * INKLING2_RESCALE - mean) / std
    }

    fn rgb(width: usize, height: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Rgb {
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                data.extend(f(x, y));
            }
        }
        Rgb { width, height, data }
    }

    fn rgba_png(width: u32, height: u32, px: &[[u8; 4]]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, width, height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let data: Vec<u8> = px.iter().flatten().copied().collect();
            writer.write_image_data(&data).unwrap();
        }
        buf
    }

    #[test]
    fn the_grid_is_the_reference_ceiling_over_forty_with_no_resize() {
        let p = pp();
        assert_eq!(p.cell_grid(1, 1).unwrap(), (1, 1));
        assert_eq!(p.cell_grid(40, 40).unwrap(), (1, 1));
        assert_eq!(p.cell_grid(41, 40).unwrap(), (1, 2));
        assert_eq!(p.cell_grid(100, 30).unwrap(), (1, 3));
        assert_eq!(p.cell_grid(81, 121).unwrap(), (4, 3));
        assert!(p.cell_grid(0, 40).is_err(), "an empty side is refused");
    }

    #[test]
    fn a_grid_over_the_budget_is_refused_by_name_and_never_shrunk() {
        let small = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 4).unwrap();
        let err = small.cell_grid(81, 81).unwrap_err().to_string();
        assert!(err.contains("9 image tokens") && err.contains("budget of 4"), "{err}");
        assert!(small.plan(81, 81).is_err());
        assert!(small.cell_grid(80, 80).is_ok(), "4 cells fit exactly");
        assert!(Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 0).is_err());
    }

    #[test]
    fn the_plan_describes_the_preprocessed_tensor_without_running_it() {
        let p = pp();
        for (w, h) in [(1usize, 1usize), (39, 41), (80, 80), (121, 47)] {
            let plan = p.plan(w, h).unwrap();
            let img = rgb(w, h, |x, y| [(x * 7) as u8, (y * 11) as u8, 3]);
            let out = p.preprocess(&img).unwrap();
            assert_eq!(out.size, plan.canvas, "{w}x{h}");
            assert_eq!(out.grid, plan.grid, "{w}x{h}");
            assert_eq!(out.n_patches(), 4 * plan.tokens, "four native patches per token ({w}x{h})");
            assert_eq!(out.patches.len(), out.n_patches() * INKLING2_PATCH_DIM);
            assert_eq!(out.patch_dim, INKLING2_PATCH_DIM);
        }
    }

    #[test]
    fn the_pixel_hash_is_over_the_padded_size_and_the_unpadded_bytes() {
        let p = pp();
        let img = rgb(3, 5, |x, y| [x as u8, y as u8, 9]);
        let out = p.preprocess(&img).unwrap();
        assert_eq!(out.size, (40, 40));
        assert_eq!(out.pixel_hash, pixel_hash(40, 40, &img.data));
        assert_ne!(out.pixel_hash, pixel_hash(3, 5, &img.data), "the size is the padded canvas");
    }

    #[test]
    fn padding_is_minus_one_on_the_0_255_scale_before_the_rescale_and_the_normalise() {
        let p = pp();
        let img = rgb(1, 1, |_, _| [255, 0, 128]);
        let out = p.preprocess(&img).unwrap();
        // native patch (0, 0): its first pixel is the image's, the other 399 are padding
        let first = &out.patches[..3];
        assert_eq!(
            first,
            &[
                f32_to_f16_bits(norm(255.0, 0.5, 0.5)),
                f32_to_f16_bits(norm(0.0, 0.5, 0.5)),
                f32_to_f16_bits(norm(128.0, 0.5, 0.5))
            ]
        );
        let pad = f32_to_f16_bits(norm(INKLING2_PAD_VALUE, 0.5, 0.5));
        assert_eq!(&out.patches[3..6], &[pad, pad, pad], "the pixel right of the image is padding");
        // the value itself: (-1/255 - 0.5) / 0.5 = -1.00784, not the normalised black of 0 (-1.0): the pad sits just outside the range
        assert!((norm(INKLING2_PAD_VALUE, 0.5, 0.5) + 1.007_843).abs() < 1e-5);
    }

    #[test]
    fn the_patch_layout_is_native_row_major_with_channels_innermost() {
        let p = pp();
        let img = rgb(40, 40, |x, y| [(x * 3 % 256) as u8, (y * 5 % 256) as u8, ((x + y) % 256) as u8]);
        let out = p.preprocess(&img).unwrap();
        assert_eq!(out.grid, (1, 2, 2), "a 40 x 40 cell is a 2 x 2 native patch grid");
        for pr in 0..2 {
            for pc in 0..2 {
                let patch = (pr * 2 + pc) * INKLING2_PATCH_DIM;
                for (dy, dx, c) in [(0usize, 0usize, 0usize), (3, 17, 2), (19, 19, 1), (10, 4, 0)] {
                    let (y, x) = (pr * 20 + dy, pc * 20 + dx);
                    let raw = img.data[(y * 40 + x) * 3 + c] as f32;
                    let want = f32_to_f16_bits(norm(raw, 0.5, 0.5));
                    assert_eq!(out.patches[patch + (dy * 20 + dx) * 3 + c], want, "patch ({pr},{pc}) at ({dy},{dx},{c})");
                }
            }
        }
    }

    #[test]
    fn an_rgba_png_is_composited_onto_the_eight_pixel_checkerboard() {
        // 16 x 16: the three 8 x 8 blocks that are not the bottom-right are transparent (their background is 204, 153, 153 by
        // (x // 8 + y // 8) parity); the bottom-right block is opaque
        let mut px = vec![[0u8, 0, 0, 0]; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                px[y * 16 + x] = if x >= 8 && y >= 8 { [200, 200, 200, 255] } else { [10, 10, 10, 0] };
            }
        }
        let bytes = rgba_png(16, 16, &px);
        let got = pp().decode(&bytes).unwrap();
        assert_eq!((got.width, got.height), (16, 16));
        let at = |x: usize, y: usize| &got.data[(y * 16 + x) * 3..(y * 16 + x) * 3 + 3];
        assert_eq!(at(0, 0), &[204, 204, 204], "transparent, cell (0, 0): background 204");
        assert_eq!(at(8, 0), &[153, 153, 153], "transparent, cell (1, 0): background 153");
        assert_eq!(at(0, 8), &[153, 153, 153], "transparent, cell (0, 1): background 153");
        assert_eq!(at(15, 15), &[200, 200, 200], "opaque keeps its colour");
        // the same bytes under the Qwen policy (white): the checkerboard is not white
        assert_eq!(decode_rgb(&bytes, AlphaPolicy::CompositeWhite).unwrap().data[0], 255);
    }

    #[test]
    fn the_identity_is_stable_and_names_every_parameter() {
        let a = Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 1024).unwrap();
        assert_eq!(a.id(), a.clone().id());
        assert!(a.id().starts_with("inkling2-mini-v3:p20m2:cells1024:"), "{}", a.id());
        assert_ne!(a.id(), Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 512).unwrap().id(), "the budget");
        assert_ne!(a.id(), Inkling2Preprocessing::new([0.25, 0.5, 0.5], [0.5; 3], 1024).unwrap().id(), "the mean");
        assert_eq!(a.family(), "inkling2-mini");
    }

    #[test]
    fn processor_config_is_read_and_a_different_cell_is_refused_by_name() {
        let good = json!({"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"height": 40, "width": 40}}});
        let pp = Inkling2Preprocessing::from_processor_config(&good, 99).unwrap();
        assert_eq!((pp.mean, pp.std, pp.max_cells), ([0.5; 3], [0.5; 3], 99));
        let wrong_size = json!({"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"height": 56, "width": 56}}});
        assert!(Inkling2Preprocessing::from_processor_config(&wrong_size, 99).unwrap_err().contains("size must be 40x40"));
        let no_std = json!({"image_processor": {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.0, 0.5], "size": {"height": 40, "width": 40}}});
        assert!(Inkling2Preprocessing::from_processor_config(&no_std, 99).unwrap_err().contains("positive"));
        assert!(Inkling2Preprocessing::from_processor_config(&json!({}), 99).is_err());
    }

    #[test]
    fn posemb_resamples_the_position_table_and_keeps_its_identity_at_32() {
        let side = posemb::INKLING2_POSEMB_SIDE;
        let table: Vec<f32> = (0..side * side * 2).map(|k| (k as f32 * 0.1).cos()).collect();
        assert_eq!(interpolate_posemb(&table, 2, side, side), table, "the 32 x 32 grid is the table");
        let big = interpolate_posemb(&table, 2, 52, 52);
        assert_eq!(big.len(), 52 * 52 * 2);
    }
}
