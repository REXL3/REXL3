//! The request-side half of image input: find the images in a chat request, check them against the limits, and expand the chat
//! template's single `<|image_pad|>` per image into the right number of pad tokens (one per merged 2x2 block of patches).
//! Decoding and encoding happen elsewhere (`gb-vision`, `gb-model`); everything here is pure and tested without a GPU.

use crate::api::ApiError;
use gb_vision::{decode, VisionError};
use serde_json::Value;

/// `<|image_pad|>` in the Qwen3.8 vocabulary.
pub const IMAGE_PAD: u32 = 248056;

/// What a request may carry (TensorFold's policy, `docs/VISION.md`): images per request, encoded bytes per image, and the
/// language-model tokens one image may occupy (the encoder's attention is quadratic in patches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_images: usize,
    pub max_bytes: usize,
    pub max_tokens_per_image: usize,
    pub max_total_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { max_images: 4, max_bytes: 10 << 20, max_tokens_per_image: 4096, max_total_bytes: 40 << 20 }
    }
}

impl Limits {
    /// Return a copy of `self` with `max_images` set and `max_total_bytes` scaled to `max_images * max_bytes`
    /// (clamped via saturating multiplication so aggregate byte budgets scale with the image count).
    pub fn with_max_images(mut self, max_images: usize) -> Self {
        self.max_images = max_images;
        self.max_total_bytes = max_images.saturating_mul(self.max_bytes);
        self
    }
}

/// The most bytes `image_input_reserve` charges for `max_images` images of `max_bytes` each, checked arithmetic throughout: one full-size
/// data URI (its base64 form plus the prefix and padding) and one decoded copy per image. `None` when the total overflows.
pub fn max_retained_bytes_for_images(max_images: usize, max_bytes: usize) -> Option<usize> {
    let max_url = max_bytes.checked_add(2)?.checked_div(3)?.checked_mul(4)?.checked_add(64)?;
    let per_image = max_url.checked_add(max_bytes)?.checked_add(64)?;
    per_image.checked_mul(max_images)
}

/// Where an image sits in the request, for error messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageRef {
    pub message: usize,
    pub part: usize,
    /// The `data:` URI (or whatever the client sent; non-data URLs are refused when decoded).
    pub url: String,
}

pub fn is_image_part(part: &Value) -> bool {
    // the chat template's own test, so the pads it renders and the images found here are always the same set
    part.get("image").is_some() || part.get("image_url").is_some() || part.get("type").and_then(|t| t.as_str()) == Some("image")
}

fn url_str(part: &Value) -> Option<&str> {
    let v = part.get("image_url").or_else(|| part.get("image"))?;
    match v {
        Value::String(s) => Some(s.as_str()),
        Value::Object(o) => o.get("url").and_then(|u| u.as_str()),
        _ => None,
    }
}
fn url_of(part: &Value) -> Option<String> {
    url_str(part).map(str::to_string)
}

/// Size the retained copies before allocating ImageRefs or entering the wait queue.
pub fn image_input_reserve(
    messages: &Value,
    limits: &Limits,
    is_image: impl Fn(&Value) -> bool,
) -> Result<Option<usize>, ApiError> {
    let mut retained = 0usize;
    let mut count = 0usize;
    for (i, m) in messages.as_array().into_iter().flatten().enumerate() {
        for (j, part) in m.get("content").and_then(|c| c.as_array()).into_iter().flatten().enumerate() {
            if !is_image(part) {
                continue;
            }
            count += 1;
            if count > limits.max_images {
                return Err(ApiError::bad(format!("at most {} images per request", limits.max_images)));
            }
            let url =
                url_str(part).ok_or_else(|| ApiError::bad(format!("messages[{i}].content[{j}]: an image part needs a url")))?;
            let max_url = if url.starts_with("data:") {
                limits
                    .max_bytes
                    .checked_add(2)
                    .and_then(|n| n.checked_div(3))
                    .and_then(|n| n.checked_mul(4))
                    .and_then(|n| n.checked_add(64))
            } else {
                Some(2048)
            };
            if max_url.is_none_or(|max| url.len() > max) {
                return Err(ApiError::status(
                    413,
                    "invalid_request_error",
                    format!("messages[{i}].content[{j}]: image URL exceeds size limit"),
                ));
            }
            retained = retained
                .checked_add(url.len())
                .and_then(|n| n.checked_add(limits.max_bytes))
                .and_then(|n| n.checked_add(64))
                .ok_or_else(|| ApiError::bad("image retained size overflow"))?;
        }
    }
    Ok((count > 0).then_some(retained))
}

/// Every image part of `messages`, in order of appearance (the order the template renders its pads in), by the Qwen template's own
/// test of what an image part is.
pub fn extract_images(messages: &Value, limits: &Limits) -> Result<Vec<ImageRef>, ApiError> {
    extract_images_with(messages, limits, is_image_part)
}

/// [`extract_images`] with the model family's own test of what its template renders as an image (`ChatFormat::is_image_part`).
pub fn extract_images_with(
    messages: &Value,
    limits: &Limits,
    is_image: impl Fn(&Value) -> bool,
) -> Result<Vec<ImageRef>, ApiError> {
    let mut out = Vec::new();
    for (i, m) in messages.as_array().into_iter().flatten().enumerate() {
        for (j, part) in m.get("content").and_then(|c| c.as_array()).into_iter().flatten().enumerate() {
            if !is_image(part) {
                continue;
            }
            let url = url_of(part)
                .ok_or_else(|| ApiError::bad(format!("messages[{i}].content[{j}]: an image part needs a `url` (a data: URI)")))?;
            if out.len() == limits.max_images {
                return Err(ApiError::bad(format!("at most {} images per request", limits.max_images)));
            }
            out.push(ImageRef { message: i, part: j, url });
        }
    }
    Ok(out)
}

fn vision_error(r: &ImageRef, e: VisionError) -> ApiError {
    ApiError::bad(format!("messages[{}].content[{}]: {e}", r.message, r.part))
}

/// Decode and preprocess one image, enforcing the size limits before the encoder sees it. `pp` is the family's preprocessing
/// (`gb_vision::preprocessor::ImagePreprocessor`): its decode (alpha and orientation rules), its `plan` (the canvas and the number of placeholder tokens,
/// from the size alone, so an image over the token limit is refused before the resize) and its `preprocess`.
pub fn prepare(
    r: &ImageRef,
    limits: &Limits,
    pp: &dyn gb_vision::preprocessor::ImagePreprocessor,
) -> Result<gb_vision::Preprocessed, ApiError> {
    if r.url.len() > limits.max_bytes / 3 * 4 + 64 {
        return Err(ApiError::bad(format!(
            "messages[{}].content[{}]: image is larger than {} bytes",
            r.message, r.part, limits.max_bytes
        )));
    }
    let bytes = decode::data_uri_bytes(&r.url).map_err(|e| vision_error(r, e))?;
    if bytes.len() > limits.max_bytes {
        return Err(ApiError::bad(format!(
            "messages[{}].content[{}]: image is larger than {} bytes",
            r.message, r.part, limits.max_bytes
        )));
    }
    prepare_bytes(r, &bytes, limits, pp, None)
}

/// Remote and data images use exactly the same decoder and preprocessing pipeline.
pub fn prepare_bytes(
    r: &ImageRef,
    bytes: &[u8],
    limits: &Limits,
    pp: &dyn gb_vision::preprocessor::ImagePreprocessor,
    work: Option<&crate::preparation::RequestWork>,
) -> Result<gb_vision::Preprocessed, ApiError> {
    let check = || work.map_or(Ok(()), |w| w.check());
    check()?;
    if bytes.len() > limits.max_bytes {
        return Err(ApiError::status(
            413,
            "invalid_request_error",
            format!("messages[{}].content[{}]: image is larger than {} bytes", r.message, r.part, limits.max_bytes),
        ));
    }
    let img = pp.decode(bytes).map_err(|e| vision_error(r, e))?;
    check()?;
    // refuse before the (expensive) resize when the canvas would exceed the token budget
    let plan = pp.plan(img.width, img.height).map_err(|e| vision_error(r, e))?;
    if plan.tokens > limits.max_tokens_per_image {
        return Err(ApiError::bad(format!(
            "messages[{}].content[{}]: the image would occupy {} tokens ({}x{} after resizing); the limit is {}",
            r.message, r.part, plan.tokens, plan.canvas.0, plan.canvas.1, limits.max_tokens_per_image
        )));
    }
    check()?;
    let pre = pp.preprocess(&img).map_err(|e| vision_error(r, e))?;
    check()?;
    Ok(pre)
}

/// One image's placeholder run in the expanded prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Index of the first pad token in the prompt.
    pub start: usize,
    pub tokens: usize,
}

/// Replace the i-th `<|image_pad|>` of `ids` with `counts[i]` copies and report where each run landed. The rendered prompt has exactly
/// one pad per image; any other count (a user typing the literal token, a template change) is refused.
pub fn expand_pads(ids: &[u32], counts: &[usize]) -> Result<(Vec<u32>, Vec<Span>), ApiError> {
    expand_placeholders(ids, IMAGE_PAD, "<|image_pad|>", counts)
}

/// [`expand_pads`] for any family: `token` (spelled `literal` in text) is the placeholder the family's template renders once per image.
pub fn expand_placeholders(ids: &[u32], token: u32, literal: &str, counts: &[usize]) -> Result<(Vec<u32>, Vec<Span>), ApiError> {
    let pads = ids.iter().filter(|&&t| t == token).count();
    if pads != counts.len() {
        return Err(ApiError::bad(format!(
            "the prompt has {pads} image placeholders but {} images were sent (the literal text {literal} is not allowed in messages)",
            counts.len()
        )));
    }
    let mut out = Vec::with_capacity(ids.len() + counts.iter().sum::<usize>());
    let mut spans = Vec::with_capacity(counts.len());
    let mut k = 0;
    for &t in ids {
        if t == token {
            spans.push(Span { start: out.len(), tokens: counts[k] });
            out.extend(std::iter::repeat_n(token, counts[k]));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, spans))
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Inkling-2-Mini image preprocessing (`vision.py`, `processor_config.json`, `sglang_inkling2_vision.py`).

/// The native ViT patch side of the Inkling-2-Mini tower (`vision_config.native_patch_size`).
pub const INKLING2_NATIVE_PATCH: usize = 20;
/// The adapter's spatial merge (`vision_config.adapter_merge_size`): 2 x 2 native patches become one LM token.
pub const INKLING2_MERGE: usize = 2;
/// The pixel side of one merged cell (`native x merge`, 40): the processor resizes to whole cells (`processor_config.size`).
pub const INKLING2_CELL_SIDE: usize = INKLING2_NATIVE_PATCH * INKLING2_MERGE;
/// Floats in one native patch: 3 channels x native x native (the tower's `patch_embedding` input width).
pub const INKLING2_PATCH_DIM: usize = 3 * INKLING2_NATIVE_PATCH * INKLING2_NATIVE_PATCH;
/// `vision.py`'s default cell budget (`image_patches(max_cells=256)`), the reference's own setting; the server passes its
/// `--max-image-tokens` instead, and any image is shrunk to fit it, never refused for size.
pub const INKLING2_REFERENCE_MAX_CELLS: usize = 256;

/// `vision.py` `choose_grid`: the `(h, w)` of merged cells with `h * w <= max_cells` whose aspect `w / h` is closest to the image's
/// (`height`, `width` in pixels); ties go to the most cells. Python's `round` (half to even) is reproduced.
pub fn inkling2_choose_grid(height: usize, width: usize, max_cells: usize) -> (usize, usize) {
    let aspect = width as f64 / height as f64;
    let mut best: Option<((f64, i64), (usize, usize))> = None;
    for h in 1..=max_cells {
        let w = (max_cells / h).min((h as f64 * aspect).round_ties_even() as usize).max(1);
        let key = (((w as f64 / h as f64) / aspect).ln().abs(), -((h * w) as i64));
        if best.is_none_or(|(k, _)| key < k) {
            best = Some((key, (h, w)));
        }
    }
    best.map_or((1, 1), |(_, hw)| hw)
}

/// Inkling-2-Mini's image preprocessing for a server whose cell budget is `max_cells` (one LM token per merged cell).
///
/// The contract is `vision.py` (`image_patches`): the image is resized (PIL bicubic) to `h x w` cells of 40 px, `h * w <= max_cells`,
/// scaled to [0, 1] and normalised by `mean` / `std`. The tower's own input is `2 * p - 1` (its `_renormalize` maps CLIP-normalised
/// patches back to [-1, 1] before the patch embedding, and REXL3's encoder takes the renormalised patches), so the values emitted here
/// are `(p - mean) / std` with the processor's `mean = std = 0.5`, which is the same `2p - 1`. The CLIP statistics of `vision.py` cancel
/// in that round trip; the only numerical difference is the reference's bf16 rounding of the intermediate.
///
/// The patch layout is the tower's: the `(h, m, w, m)` order of the 2 x 2 native patches of each cell, each patch flattened as
/// `(row, col, channel)`, so `patches` is the native patch grid `(2h, 2w)` in row-major order (`n_patches = 4 h w`).
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Preprocessing {
    pub native_patch: usize,
    pub merge: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub max_cells: usize,
}

impl Inkling2Preprocessing {
    /// The preprocessing of `processor_config.json`: `image_processor.image_mean` / `image_std` (3 each) and `size` (height and width
    /// both equal to the cell side, `native x merge`). A processor that says otherwise is refused by name.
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

    /// The merged-cell grid `(h, w)` of an image of `width x height` pixels under this budget.
    pub fn cell_grid(&self, width: usize, height: usize) -> Result<(usize, usize), VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::Unsupported(format!("{width}x{height}: both sides must be at least 1 pixel")));
        }
        Ok(inkling2_choose_grid(height, width, self.max_cells))
    }
}

impl gb_vision::preprocessor::ImagePreprocessor for Inkling2Preprocessing {
    fn family(&self) -> &'static str {
        "inkling2-mini"
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        format!(
            "inkling2-mini-v1:p{}m{}:cells{}:mean{}:std{}",
            self.native_patch,
            self.merge,
            self.max_cells,
            bits(&self.mean),
            bits(&self.std)
        )
    }

    /// PNG, JPEG or WebP to RGB with the alpha channel dropped (`vision.py`: `image.convert("RGB")`).
    fn decode(&self, bytes: &[u8]) -> Result<gb_vision::Rgb, VisionError> {
        gb_vision::rgb_decode::decode_rgb(bytes, gb_vision::rgb_decode::AlphaPolicy::Drop)
    }

    fn plan(&self, width: usize, height: usize) -> Result<gb_vision::preprocessor::ImagePlan, VisionError> {
        let (h, w) = self.cell_grid(width, height)?;
        let side = self.native_patch * self.merge;
        Ok(gb_vision::preprocessor::ImagePlan {
            canvas: (w * side, h * side),
            grid: (1, h * self.merge, w * self.merge),
            tokens: h * w,
        })
    }

    fn preprocess(&self, img: &gb_vision::Rgb) -> Result<gb_vision::Preprocessed, VisionError> {
        if img.data.len() != img.width * img.height * 3 {
            return Err(VisionError::Decode("RGB buffer does not match its size".into()));
        }
        let plan = self.plan(img.width, img.height)?;
        let (cw, ch) = plan.canvas;
        let resized = gb_vision::resize::bicubic_rgb(&img.data, img.width, img.height, cw, ch);
        let p = self.native_patch;
        let (gh, gw) = (plan.grid.1, plan.grid.2); // native patch grid
        let normalized: [[u16; 256]; 3] = std::array::from_fn(|c| {
            // Round each possible byte once using this channel's statistics.
            std::array::from_fn(|byte| gb_vision::f32_to_f16_bits((byte as f32 / 255.0 - self.mean[c]) / self.std[c]))
        });
        let mut patches = Vec::with_capacity(gh * gw * INKLING2_PATCH_DIM);
        for pr in 0..gh {
            for pc in 0..gw {
                for dy in 0..p {
                    let start = ((pr * p + dy) * cw + pc * p) * 3;
                    for rgb in resized[start..start + p * 3].chunks_exact(3) {
                        patches.extend_from_slice(&[
                            normalized[0][rgb[0] as usize],
                            normalized[1][rgb[1] as usize],
                            normalized[2][rgb[2] as usize],
                        ]);
                    }
                }
            }
        }
        debug_assert_eq!(gh, plan.canvas.1 / p);
        debug_assert_eq!(gw * p, cw);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for bytes in [&(cw as u64).to_le_bytes()[..], &(ch as u64).to_le_bytes()[..], &resized[..]] {
            for &b in bytes {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Ok(gb_vision::Preprocessed { size: (cw, ch), grid: plan.grid, patches, patch_dim: INKLING2_PATCH_DIM, pixel_hash: h })
    }
}

/// The registry id of the Inkling-2-Mini family (`families::inkling2_loop`).
pub const INKLING2_FAMILY: &str = "inkling2_loop";

/// The image preprocessing of the family `family_id` for the pack at `dir`, when the family's preprocessing is built in this crate.
///
/// `gb_model::serve::image_preprocessor` asks the family itself, but `gb-model` cannot depend on this crate, so a family whose
/// preprocessing is here is dispatched by the server (`main.rs`, when the family answers `None`). `Ok(None)` for every other family.
/// The Inkling-2-Mini processor is read from the pack's `processor_config.json` (its mean, std and cell size, refused by name when
/// they differ from the tower's), with `max_cells` the server's per-image token budget (one language-model token per merged cell).
pub fn family_image_preprocessor(
    family_id: &str,
    dir: &std::path::Path,
    max_cells: usize,
) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, String> {
    if family_id != INKLING2_FAMILY {
        return Ok(None);
    }
    let path = dir.join("processor_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let pp = Inkling2Preprocessing::from_processor_config(&json, max_cells)?;
    Ok(Some(std::sync::Arc::new(pp)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inkling2_normalizes_every_byte_per_channel_in_native_patch_order() {
        use gb_vision::preprocessor::ImagePreprocessor;

        let pp = Inkling2Preprocessing::new([0.1, 0.5, 0.85], [0.2, 0.35, 0.7], 2).unwrap();
        let (width, height) = (80, 40);
        let data = (0..width * height * 3).map(|i| i as u8).collect();
        let img = gb_vision::Rgb { width, height, data };
        let out = pp.preprocess(&img).unwrap();
        assert_eq!(out.size, (width, height));
        assert_eq!(out.patches.len(), img.data.len());
        let p = INKLING2_NATIVE_PATCH;
        for (i, &byte) in img.data.iter().enumerate() {
            let (x, y, c) = (i / 3 % width, i / 3 / width, i % 3);
            let patch = (y / p) * (width / p) + x / p;
            let offset = patch * INKLING2_PATCH_DIM + (y % p * p + x % p) * 3 + c;
            let value = (byte as f32 / 255.0 - pp.mean[c]) / pp.std[c];
            assert_eq!(out.patches[offset], gb_vision::f32_to_f16_bits(value));
        }
    }

    #[test]
    fn with_max_images_scales_the_aggregate_budget_and_leaves_the_rest_alone() {
        let d = Limits::default();
        assert_eq!((d.max_images, d.max_total_bytes), (4, 40 << 20));
        let eight = d.with_max_images(8);
        assert_eq!((eight.max_images, eight.max_total_bytes), (8, 8 * d.max_bytes), "the aggregate budget follows the count");
        assert_eq!((eight.max_bytes, eight.max_tokens_per_image), (d.max_bytes, d.max_tokens_per_image));
        assert_eq!((d.max_images, d.max_total_bytes), (4, 40 << 20), "the receiver is taken by value");
        // a count whose product overflows saturates instead of wrapping to a smaller budget
        assert_eq!(d.with_max_images(usize::MAX).max_total_bytes, usize::MAX);
        assert_eq!(d.with_max_images(0).max_total_bytes, 0);
    }

    #[test]
    fn max_retained_bytes_prices_every_image_at_the_worst_case_data_uri() {
        // the same arithmetic as `image_input_reserve`: the longest data URI that carries `max_bytes` decoded bytes, plus the decoded copy
        let per = |max_bytes: usize| ((max_bytes + 2) / 3) * 4 + 64 + max_bytes + 64;
        for max_bytes in [1usize, 4096, 10 << 20] {
            assert_eq!(max_retained_bytes_for_images(1, max_bytes), Some(per(max_bytes)), "{max_bytes}");
            assert_eq!(max_retained_bytes_for_images(4, max_bytes), Some(4 * per(max_bytes)), "{max_bytes}");
        }
        assert_eq!(max_retained_bytes_for_images(0, 4096), Some(0));
        assert_eq!(max_retained_bytes_for_images(usize::MAX, 10 << 20), None, "overflow is reported, never wrapped");
    }

    #[test]
    fn n_full_size_images_reserve_no_more_than_the_scaled_budget_and_n_plus_one_is_refused() {
        // small images keep the worst-case URIs cheap to build; the relation is the claim, not the byte counts
        let base = Limits { max_bytes: 4096, ..Limits::default() };
        let max_url = (base.max_bytes + 2) / 3 * 4 + 64;
        let uri = format!("data:image/png;base64,{}", "A".repeat(max_url - "data:image/png;base64,".len()));
        assert_eq!(uri.len(), max_url);
        for n in [1usize, 4, 8] {
            let m = json!([{"role": "user", "content": (0..n)
                .map(|_| json!({"type": "image_url", "image_url": {"url": uri}}))
                .collect::<Vec<_>>()}]);
            let limits = base.with_max_images(n);
            let reserve = image_input_reserve(&m, &limits, is_image_part).unwrap().unwrap();
            let cap = max_retained_bytes_for_images(n, base.max_bytes).unwrap();
            assert_eq!(reserve, cap, "{n} images at {max_url} bytes a URI are priced at the worst case");
            assert_eq!(extract_images(&m, &limits).unwrap().len(), n);
            let e = image_input_reserve(&m, &limits.with_max_images(n - 1), is_image_part).unwrap_err();
            assert!(e.message.contains(&format!("at most {} images per request", n - 1)), "{}", e.message);
        }
    }

    #[test]
    fn finds_images_in_template_order_across_url_shapes() {
        let m = json!([
            {"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "input_image", "image_url": "data:image/png;base64,BB"},
                {"type": "image", "image": "data:image/png;base64,CC"},
            ]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,DD"}}]},
        ]);
        let v = extract_images(&m, &Limits { max_images: 9, ..Limits::default() }).unwrap();
        assert_eq!(v.iter().map(|r| (r.message, r.part)).collect::<Vec<_>>(), vec![(0, 1), (0, 2), (0, 3), (2, 0)]);
        assert_eq!(v[1].url, "data:image/png;base64,BB");
        assert!(extract_images(&m, &Limits::default()).is_ok(), "four images is exactly the default limit");
        assert!(extract_images(&m, &Limits { max_images: 3, ..Limits::default() }).is_err());
    }

    #[test]
    fn an_image_part_without_a_url_is_an_error() {
        let m = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]);
        let e = extract_images(&m, &Limits::default()).unwrap_err();
        assert!(e.message.contains("messages[0].content[0]"), "{}", e.message);
    }

    #[test]
    fn pads_expand_per_image_and_spans_are_reported() {
        let ids = vec![1, 2, IMAGE_PAD, 3, IMAGE_PAD, 4];
        let (out, spans) = expand_pads(&ids, &[3, 2]).unwrap();
        assert_eq!(out, vec![1, 2, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 3, IMAGE_PAD, IMAGE_PAD, 4]);
        assert_eq!(spans, vec![Span { start: 2, tokens: 3 }, Span { start: 6, tokens: 2 }]);
        assert!(expand_pads(&ids, &[3]).is_err(), "more placeholders than images");
        assert!(expand_pads(&[1, 2], &[3]).is_err(), "more images than placeholders");
        assert_eq!(expand_pads(&[1, 2], &[]).unwrap(), (vec![1, 2], vec![]));
    }

    #[test]
    fn limits_and_bad_data_are_clear_400s() {
        let pp = gb_vision::Preprocessing::qwen38();
        let r = |url: &str| ImageRef { message: 0, part: 1, url: url.to_string() };
        let e = prepare(&r("https://example.com/a.png"), &Limits::default(), &pp).unwrap_err();
        assert!(e.message.contains("data: URIs") && e.message.contains("messages[0].content[1]"), "{}", e.message);
        let e = prepare(&r("data:image/png;base64,AAAA"), &Limits::default(), &pp).unwrap_err();
        assert_eq!(e.status, 400);
        let tiny = Limits { max_bytes: 100, ..Limits::default() };
        let big = format!("data:image/png;base64,{}", "A".repeat(400));
        assert!(prepare(&r(&big), &tiny, &pp).unwrap_err().message.contains("larger than"));
    }

    #[test]
    fn a_real_png_is_preprocessed_and_the_token_budget_is_enforced() {
        let pp = gb_vision::Preprocessing::qwen38();
        let bytes =
            std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/vision/check_512x512.png"))
                .unwrap();
        let uri = format!("data:image/png;base64,{}", b64(&bytes));
        let r = ImageRef { message: 0, part: 0, url: uri };
        let p = prepare(&r, &Limits::default(), &pp).unwrap();
        assert_eq!((p.grid.1, p.grid.2, p.n_tokens(&pp)), (32, 32, 256));
        let tight = Limits { max_tokens_per_image: 255, ..Limits::default() };
        assert!(prepare(&r, &tight, &pp).unwrap_err().message.contains("256 tokens"));
    }

    #[test]
    fn the_glm_preprocessing_goes_through_the_same_prepare_and_its_own_canvas_decides_the_tokens() {
        // 512x512: a canvas of 532x532 (aligned up to 28), 38x38 patches, 361 tokens; the fork's profile, padded on the right and bottom
        let pp = gb_vision::glm::GlmPreprocessing::default();
        let bytes =
            std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/vision/check_512x512.png"))
                .unwrap();
        let r = ImageRef { message: 0, part: 0, url: format!("data:image/png;base64,{}", b64(&bytes)) };
        let limits = Limits { max_tokens_per_image: 8000, ..Limits::default() };
        let p = prepare(&r, &limits, &pp).unwrap();
        assert_eq!((p.grid, p.size, p.patch_dim, p.n_patches() / 4), ((1, 38, 38), (532, 532), 1176, 361));
        // the placeholder count the prompt is expanded with is the plan's, and is what the preprocessing made
        assert_eq!(gb_vision::preprocessor::ImagePreprocessor::plan(&pp, 512, 512).unwrap().tokens, 361);
        // a limit under it refuses before the resize, naming the numbers
        let tight = Limits { max_tokens_per_image: 360, ..limits };
        let e = prepare(&r, &tight, &pp).unwrap_err();
        assert!(
            e.message.contains("361 tokens") && e.message.contains("532x532") && e.message.contains("limit is 360"),
            "{}",
            e.message
        );
        // the same image under the Qwen preprocessing is still 256 tokens through the same function
        let q = gb_vision::Preprocessing::qwen38();
        assert_eq!(prepare(&r, &Limits::default(), &q).unwrap().n_tokens(&q), 256);
    }

    fn b64(b: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in b.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            s.push(T[(n >> 18) as usize & 63] as char);
            s.push(T[(n >> 12) as usize & 63] as char);
            s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
            s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
        }
        s
    }
}
