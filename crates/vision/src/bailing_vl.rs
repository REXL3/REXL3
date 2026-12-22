//! BailingMM2 image preprocessing for `bailing_moe_v3_vl` (Ling-3.2-Air-VL, Pack Contract §6): `image_processing_bailingmm2.py`
//! for the pixels and `_expand_image_tokens` of `processing_bailingmm2.py` for the placeholders.
//!
//! The pixel path is this crate's PIL-exact bicubic resize, `x * (1/255)` then `(x - mean) / std`, and the block-major patchify
//! ([`crate::preprocess_at`]), with the processor's parameters: patch 16, temporal 2, merge 2, `min_pixels` 4,096, `max_pixels`
//! 4,194,304, the CLIP mean and std. The canvas comes from the processor's own [`smart_resize`], which is not the ExLlamaV3 rule in
//! [`crate::smart_resize`]: it has no minimum side (a small image is scaled up to `min_pixels`) and a `max(factor, ..)` floor on the
//! shrink path.
//!
//! Multi-image prompts: [`ImageBatch`] concatenates the images' patch rows in prompt order (the processor's `torch.cat`) with one
//! `[t, h, w]` grid per image, and [`expand_image_tokens`] writes each image's placeholder run into the prompt, in the same order.

use std::fmt;
use std::ops::Range;

use crate::decode;
use crate::preprocessor::{ImagePlan, ImagePreprocessor};
use crate::{preprocess_at, Preprocessed, Preprocessing, Rgb, VisionError};

/// The family name the server prints for this processor.
pub const FAMILY: &str = "bailing-3.1-vl";
/// `preprocessor_config.json`: `patch_size`.
pub const PATCH_SIZE: usize = 16;
/// `temporal_patch_size`: a single image is repeated to fill one temporal patch.
pub const TEMPORAL_PATCH_SIZE: usize = 2;
/// `merge_size`: patches per side folded into one language-model token.
pub const MERGE_SIZE: usize = 2;
/// `min_pixels` (`size.shortest_edge`).
pub const MIN_PIXELS: usize = 4096;
/// `max_pixels` (`size.longest_edge`).
pub const MAX_PIXELS: usize = 4_194_304;
/// `image_mean` (CLIP).
pub const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
/// `image_std` (CLIP).
pub const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
/// `patch_size * merge_size`: both sides of the canvas are multiples of it.
pub const FACTOR: usize = PATCH_SIZE * MERGE_SIZE;
/// One patch row: `3 * temporal * patch * patch` (1536).
pub const PATCH_DIM: usize = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE;

/// `smart_resize` of `image_processing_bailingmm2.py` for a `height x width` image: the `(height, width)` of the canvas. Python's `round`
/// (ties to even), the `max(factor, ..)` floor on the shrink path, and the same two float operations in the same order as the processor.
/// Refuses an empty image and an aspect ratio above 200 (the processor's `ValueError`).
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), VisionError> {
    if height == 0 || width == 0 {
        return Err(VisionError::Unsupported(format!("{width}x{height}: an empty image")));
    }
    let (hi, lo) = (height.max(width) as f64, height.min(width) as f64);
    if hi / lo > 200.0 {
        return Err(VisionError::Unsupported(format!("absolute aspect ratio must be smaller than 200, got {}", hi / lo)));
    }
    let (f, h, w) = (factor as f64, height as f64, width as f64);
    let mut h_bar = (h / f).round_ties_even() as usize * factor;
    let mut w_bar = (w / f).round_ties_even() as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = (((h / beta) / f).floor() as usize * factor).max(factor);
        w_bar = (((w / beta) / f).floor() as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ((h * beta) / f).ceil() as usize * factor;
        w_bar = ((w * beta) / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// The BailingMM2 processor of Ling-3.2-Air-VL. `params` carries the shared patch layout and normalisation; its
/// `min_pixels` / `max_pixels` are the processor's bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct BailingVlPreprocessing {
    pub params: Preprocessing,
}

impl BailingVlPreprocessing {
    /// The processor of `preprocessor_config.json` in Ling-3.2-Air-VL.
    pub fn air_vl() -> Self {
        Self {
            params: Preprocessing {
                patch_size: PATCH_SIZE,
                temporal_patch_size: TEMPORAL_PATCH_SIZE,
                merge_size: MERGE_SIZE,
                min_pixels: MIN_PIXELS,
                max_pixels: MAX_PIXELS,
                mean: MEAN,
                std: STD,
            },
        }
    }

    /// The `(height, width)` canvas of a `height x width` image under this processor's bounds.
    pub fn canvas(&self, height: usize, width: usize) -> Result<(usize, usize), VisionError> {
        let p = &self.params;
        smart_resize(height, width, p.patch_size * p.merge_size, p.min_pixels, p.max_pixels)
    }
}

impl ImagePreprocessor for BailingVlPreprocessing {
    fn family(&self) -> &'static str {
        FAMILY
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        let p = &self.params;
        format!(
            "bailing-3.1-vl-v1:p{}m{}t{}:px{}-{}:mean{}:std{}",
            p.patch_size,
            p.merge_size,
            p.temporal_patch_size,
            p.min_pixels,
            p.max_pixels,
            bits(&p.mean),
            bits(&p.std)
        )
    }

    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        decode::decode(bytes)
    }

    fn plan(&self, width: usize, height: usize) -> Result<ImagePlan, VisionError> {
        let (h, w) = self.canvas(height, width)?;
        let (gh, gw) = (h / self.params.patch_size, w / self.params.patch_size);
        Ok(ImagePlan { canvas: (w, h), grid: (1, gh, gw), tokens: gh * gw / (MERGE_SIZE * MERGE_SIZE) })
    }

    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        let (h, w) = self.canvas(img.height, img.width)?;
        preprocess_at(img, &self.params, (w, h), 0)
    }
}

/// Why a prompt's images and its placeholders do not line up.
#[derive(Debug, PartialEq, Eq)]
pub enum BatchError {
    /// The images' patch rows are not all `PATCH_DIM` wide.
    PatchDim(usize),
    /// The prompt has a different number of image placeholders than images.
    Placeholders { placeholders: usize, images: usize },
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BatchError::PatchDim(d) => write!(f, "an image has {d}-wide patch rows, the processor makes {PATCH_DIM}"),
            BatchError::Placeholders { placeholders, images } => {
                write!(f, "the prompt has {placeholders} image placeholders for {images} images")
            }
        }
    }
}

impl std::error::Error for BatchError {}

/// One prompt's images as the tower takes them (the processor's `pixel_values` and `image_grid_thw`): the patch rows of every image in
/// prompt order, `PATCH_DIM` wide, and one `[t, h, w]` grid per image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageBatch {
    /// fp16 bit patterns, `[sum of t*h*w, PATCH_DIM]` row-major.
    pub patches: Vec<u16>,
    pub grid_thw: Vec<[usize; 3]>,
}

impl ImageBatch {
    /// The images' patches concatenated in the given (prompt) order.
    pub fn from_images(images: &[Preprocessed]) -> Result<Self, BatchError> {
        let mut patches = Vec::with_capacity(images.iter().map(|i| i.patches.len()).sum());
        let mut grid_thw = Vec::with_capacity(images.len());
        for img in images {
            if img.patch_dim != PATCH_DIM {
                return Err(BatchError::PatchDim(img.patch_dim));
            }
            patches.extend_from_slice(&img.patches);
            grid_thw.push([img.grid.0, img.grid.1, img.grid.2]);
        }
        Ok(Self { patches, grid_thw })
    }

    /// Patch rows in the batch.
    pub fn n_patches(&self) -> usize {
        self.grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum()
    }

    /// Language-model tokens of each image, in prompt order: `t * h * w / merge²`.
    pub fn tokens(&self) -> Vec<usize> {
        self.grid_thw.iter().map(|g| g[0] * g[1] * g[2] / (MERGE_SIZE * MERGE_SIZE)).collect()
    }
}

/// The special tokens the placeholder expansion reads and writes, and the token of the newline the processor appends after
/// `<|vision_end|>` (from the tokenizer; `processing_bailingmm2.py` adds it as text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionTokens {
    pub vision_start: u32,
    pub image_pad: u32,
    pub vision_end: u32,
    pub newline: u32,
}

/// `_expand_image_tokens` on token ids for one prompt. Each image placeholder becomes `<|vision_start|>` + `counts[k]` pads + `<|vision_end|>`
/// + newline. The processor replaces the first wrapped `<|vision_start|><|image_pad|><|vision_end|>` while any remain, and only then the
/// first bare `<|image_pad|>`, and `counts[k]` goes to the k-th replacement in that order, so this does the same. Returns the expanded
/// ids and, per image in prompt order, the id range of its pad run.
pub fn expand_image_tokens(
    ids: &[u32],
    counts: &[usize],
    tok: VisionTokens,
) -> Result<(Vec<u32>, Vec<Range<usize>>), BatchError> {
    let n = ids.len();
    let wrapped_at =
        |j: usize| j + 2 < n && ids[j] == tok.vision_start && ids[j + 1] == tok.image_pad && ids[j + 2] == tok.vision_end;
    let (mut wrapped, mut bare) = (Vec::new(), Vec::new());
    let mut j = 0;
    while j < n {
        if wrapped_at(j) {
            wrapped.push(j);
            j += 3;
            continue;
        }
        if ids[j] == tok.image_pad {
            bare.push(j);
        }
        j += 1;
    }
    let sites = wrapped.len() + bare.len();
    if sites != counts.len() {
        return Err(BatchError::Placeholders { placeholders: sites, images: counts.len() });
    }
    // (position, consumed tokens, pads) in the processor's replacement order, then back in prompt order for the splice
    let mut by_pos: Vec<(usize, usize, usize)> = wrapped
        .iter()
        .map(|&p| (p, 3))
        .chain(bare.iter().map(|&p| (p, 1)))
        .enumerate()
        .map(|(k, (p, used))| (p, used, counts[k]))
        .collect();
    by_pos.sort_unstable_by_key(|s| s.0);
    let mut out = Vec::with_capacity(n + counts.iter().map(|c| c + 2).sum::<usize>());
    let mut ranges = Vec::with_capacity(by_pos.len());
    let mut cur = 0;
    for (p, used, pads) in by_pos {
        out.extend_from_slice(&ids[cur..p]);
        out.push(tok.vision_start);
        let start = out.len();
        out.extend(std::iter::repeat_n(tok.image_pad, pads));
        ranges.push(start..out.len());
        out.push(tok.vision_end);
        out.push(tok.newline);
        cur = p + used;
    }
    out.extend_from_slice(&ids[cur..]);
    Ok((out, ranges))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The processor's `smart_resize` run on the upstream source (`image_processing_bailingmm2.py`, factor 32, min 4096, max 4194304):
    /// `(height, width) -> (height_bar, width_bar)`.
    const PROCESSOR_TABLE: [((usize, usize), (usize, usize)); 20] = [
        ((384, 512), (384, 512)),
        ((480, 640), (480, 640)),
        ((10, 10), (64, 64)),
        ((1, 1), (64, 64)),
        ((31, 31), (64, 64)),
        ((64, 64), (64, 64)),
        ((100, 300), (96, 288)),
        ((333, 517), (320, 512)),
        ((2000, 2160), (1952, 2112)),
        ((6000, 4000), (2496, 1664)),
        ((4000, 6000), (1664, 2496)),
        ((3, 600), (32, 928)),
        ((32, 6400), (32, 6400)),
        ((1080, 1920), (1088, 1920)),
        ((16, 16), (64, 64)),
        ((47, 53), (64, 96)),
        ((640, 480), (640, 480)),
        ((512, 384), (512, 384)),
        ((768, 1024), (768, 1024)),
        ((2, 2), (64, 64)),
    ];

    fn air() -> BailingVlPreprocessing {
        BailingVlPreprocessing::air_vl()
    }

    /// A `w x h` image whose red is the column, green the row, blue `(x + y) mod 256`.
    fn gradient(w: usize, h: usize) -> Rgb {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[x as u8, y as u8, ((x + y) & 255) as u8]);
            }
        }
        Rgb { width: w, height: h, data }
    }

    fn uniform(w: usize, h: usize, v: u8) -> Rgb {
        Rgb { width: w, height: h, data: vec![v; w * h * 3] }
    }

    /// `(v * (1/255) - mean[c]) / std[c]` in f32, to fp16 bits: the processor's element for a byte `v` in channel `c`.
    fn element(v: u8, c: usize) -> u16 {
        let rescale = (1.0f64 / 255.0) as f32;
        crate::f32_to_f16_bits(((v as f32) * rescale - MEAN[c]) / STD[c])
    }

    #[test]
    fn smart_resize_matches_the_processor_on_its_own_table() {
        for ((h, w), want) in PROCESSOR_TABLE {
            assert_eq!(smart_resize(h, w, FACTOR, MIN_PIXELS, MAX_PIXELS).unwrap(), want, "{w}x{h}");
        }
    }

    #[test]
    fn smart_resize_refuses_what_the_processor_refuses() {
        // aspect ratio 250 > 200 raises in the processor; an empty side has no canvas
        assert!(smart_resize(500, 2, FACTOR, MIN_PIXELS, MAX_PIXELS).is_err());
        assert!(smart_resize(0, 10, FACTOR, MIN_PIXELS, MAX_PIXELS).is_err());
        // a tiny image is upscaled, not refused (the ExLlamaV3 rule would refuse a side under the factor)
        assert_eq!(air().canvas(10, 10).unwrap(), (64, 64));
    }

    #[test]
    fn a_512x384_image_is_192_tokens_and_768_patch_rows() {
        let proc = air();
        let img = gradient(512, 384);
        let plan = proc.plan(512, 384).unwrap();
        assert_eq!(plan.canvas, (512, 384));
        assert_eq!(plan.grid, (1, 24, 32));
        assert_eq!(plan.tokens, 192);
        let p = proc.preprocess(&img).unwrap();
        assert_eq!(p.size, (512, 384));
        assert_eq!(p.grid, (1, 24, 32));
        assert_eq!(p.patch_dim, 1536);
        assert_eq!(p.patches.len(), 768 * 1536, "pixel_values shape [768, 1536]");
        assert_eq!(p.n_tokens(&proc.params), 192);
    }

    #[test]
    fn two_images_concatenate_to_1968_patch_rows_and_492_tokens() {
        let proc = air();
        let a = proc.preprocess(&gradient(512, 384)).unwrap();
        let b = proc.preprocess(&gradient(640, 480)).unwrap();
        assert_eq!(b.grid, (1, 30, 40));
        let batch = ImageBatch::from_images(&[a, b]).unwrap();
        assert_eq!(batch.grid_thw, vec![[1, 24, 32], [1, 30, 40]]);
        assert_eq!(batch.patches.len(), 1968 * 1536, "pixel_values shape [1968, 1536]");
        assert_eq!(batch.n_patches(), 1968);
        assert_eq!(batch.tokens(), vec![192, 300]);
        assert_eq!(batch.tokens().iter().sum::<usize>(), 492);
    }

    #[test]
    fn plan_describes_the_preprocessed_image_for_any_size() {
        let proc = air();
        for (w, h) in [(333usize, 517usize), (64, 64), (100, 300), (3, 600), (1080, 1920), (47, 53)] {
            let plan = proc.plan(w, h).unwrap();
            let p = proc.preprocess(&gradient(w, h)).unwrap();
            assert_eq!(plan.canvas, p.size, "{w}x{h} canvas");
            assert_eq!(plan.grid, p.grid, "{w}x{h} grid");
            assert_eq!(plan.tokens, p.n_tokens(&proc.params), "{w}x{h} tokens");
        }
    }

    #[test]
    fn patch_rows_are_block_major_with_channel_temporal_row_col_inside() {
        // 64x64 needs no resize: the canvas is the image, so the bytes are the layout's own
        let proc = air();
        let p = proc.preprocess(&gradient(64, 64)).unwrap();
        assert_eq!(p.grid, (1, 4, 4));
        let row = |patch: usize| &p.patches[patch * PATCH_DIM..(patch + 1) * PATCH_DIM];
        // element index inside a row: channel * 512 + temporal * 256 + row * 16 + col
        // patch 1 is block (0,0) row 0 col 1: pixels x 16.., y 0..
        assert_eq!(row(1)[0 * 512 + 0 * 256 + 3 * 16 + 5], element(16 + 5, 0), "red = column");
        // the temporal copy is the same frame
        assert_eq!(row(1)[0 * 512 + 1 * 256 + 3 * 16 + 5], row(1)[0 * 512 + 0 * 256 + 3 * 16 + 5]);
        // patch 2 is block (0,0) row 1 col 0: pixels x 0.., y 16..  (green = row)
        assert_eq!(row(2)[1 * 512 + 0 * 256 + 0], element(16, 1), "green = row");
        // patch 4 is block (0,1) row 0 col 0: pixels x 32.., y 0..  (blue = (x + y) mod 256)
        assert_eq!(row(4)[2 * 512 + 0], element(32, 2), "blue at the block origin");
    }

    #[test]
    fn a_uniform_image_normalises_every_channel_with_its_own_mean_and_std() {
        let proc = air();
        let p = proc.preprocess(&uniform(64, 64, 200)).unwrap();
        for c in 0..3 {
            assert_eq!(p.patches[c * 512], element(200, c), "channel {c}");
        }
    }

    #[test]
    fn the_processor_id_names_the_bailing_parameters_and_is_not_the_qwen_one() {
        let id = air().id();
        assert!(id.starts_with("bailing-3.1-vl-v1:p16m2t2:px4096-4194304:"), "{id}");
        assert_eq!(air().family(), "bailing-3.1-vl");
        assert_ne!(id, crate::Preprocessing::qwen38().id());
    }

    const VS: u32 = 157158;
    const IP: u32 = 157157;
    const VE: u32 = 157159;
    const NL: u32 = 9001;
    const TOK: VisionTokens = VisionTokens { vision_start: VS, image_pad: IP, vision_end: VE, newline: NL };

    #[test]
    fn two_placeholders_expand_in_prompt_order_with_the_processor_newline() {
        let ids = [10, VS, IP, VE, 11, 12, VS, IP, VE, 13];
        let (out, ranges) = expand_image_tokens(&ids, &[192, 300], TOK).unwrap();
        // text, <|vision_start|>, 192 pads, <|vision_end|>, newline, text, text, <|vision_start|>, 300 pads, end, newline, text
        assert_eq!(ranges, vec![2..194, 199..499]);
        assert_eq!(out.len(), 502);
        assert_eq!(out[0], 10);
        assert_eq!(out[1], VS);
        assert!(out[2..194].iter().all(|&t| t == IP));
        assert_eq!(&out[194..196], &[VE, NL]);
        assert_eq!(&out[196..198], &[11, 12]);
        assert_eq!(out[198], VS);
        assert!(out[199..499].iter().all(|&t| t == IP));
        assert_eq!(&out[499..502], &[VE, NL, 13]);
        assert_eq!(out.iter().filter(|&&t| t == IP).count(), 192 + 300);
    }

    #[test]
    fn a_bare_placeholder_is_wrapped_like_the_processor_does() {
        let (out, ranges) = expand_image_tokens(&[10, IP, 11], &[3], TOK).unwrap();
        assert_eq!(out, vec![10, VS, IP, IP, IP, VE, NL, 11]);
        assert_eq!(ranges, vec![2..5]);
    }

    #[test]
    fn a_wrapped_placeholder_is_replaced_before_a_bare_one_as_the_processor_does() {
        // the processor takes the first wrapped placeholder while one remains, so counts[0] goes to the wrapped one
        // prompt: bare pad at 0, wrapped placeholder at 2; counts[0] = 2 goes to the wrapped one, counts[1] = 5 to the bare one
        let ids = [IP, 10, VS, IP, VE];
        let (out, ranges) = expand_image_tokens(&ids, &[2, 5], TOK).unwrap();
        assert_eq!(out, vec![VS, IP, IP, IP, IP, IP, VE, NL, 10, VS, IP, IP, VE, NL]);
        assert_eq!(ranges, vec![1..6, 10..12]);
    }

    #[test]
    fn a_prompt_with_the_wrong_number_of_images_is_refused() {
        let err = expand_image_tokens(&[VS, IP, VE, VS, IP, VE], &[4], TOK).unwrap_err();
        assert_eq!(err, BatchError::Placeholders { placeholders: 2, images: 1 });
        assert!(expand_image_tokens(&[10, 11], &[], TOK).is_ok(), "no image, no placeholder");
    }

    #[test]
    fn an_image_with_the_wrong_patch_width_is_refused() {
        let mut p = air().preprocess(&uniform(64, 64, 9)).unwrap();
        p.patch_dim = 1024;
        assert_eq!(ImageBatch::from_images(&[p]).unwrap_err(), BatchError::PatchDim(1024));
    }
}
