//! Images for the NemoChonk vision tower: decoded pixels to normalised 14-pixel patches in the order the tower reads them.
//!
//! The rule is the one of the model's own tokenizer library (`mistral_common`), written here from its behaviour and checked against it
//! on 24 images (`testdata/vision/nemochonk/golden.json`, made by `tools/gen_nemochonk_vision_fixtures.py`):
//!
//! - **RGB**: an RGB image is used as it is; every other mode is composited on white. An EXIF orientation is applied, as for every
//!   family of this crate (the library leaves such an image turned).
//! - **Size**: with `r = max(width, height) / 1540`, both sides are divided by `r` when it is above 1 (rounded half to even, at least
//!   1). The grid is the number of 28-pixel cells that cover each side, and the original image is resized to exactly that grid.
//! - **Resize**: float samples 0..255, the horizontal pass first. When neither side grows: the average over the area a target pixel
//!   covers. Otherwise, on both sides: the source sample at the target pixel's left edge, mixed with the next one only where the
//!   target pixel's right edge passes a source edge.
//! - **Values**: `(x / 255 - mean) / std` in float32, then fp16.
//! - **Tokens**: every row of cells takes one token a cell and one more that ends the row, so `rows * (cols + 1)` prompt tokens for
//!   `rows * cols` image rows.
//!
//! The patches leave in **block order**: the four patches of a cell together (top left, top right, bottom left, bottom right), the cells
//! in reading order, and inside a patch channel, row, column.

use crate::key::{fnv1a64_update as fnv, FNV1A64_OFFSET};
use crate::preprocessor::{ImagePlan, ImagePreprocessor};
use crate::resample::par_rows;
use crate::resize::{default_workers, resize_workers};
use crate::rgb_decode::{decode_rgb, AlphaPolicy};
use crate::{f32_to_f16_bits, Preprocessed, Rgb, VisionError};

/// Pixels of a patch's side.
pub const PATCH: usize = 14;
/// Patches of a cell's side: one image row (and one `[IMG]` token) is made of `MERGE * MERGE` patches.
pub const MERGE: usize = 2;
/// Pixels of a cell's side.
pub const CELL: usize = PATCH * MERGE;
/// Values of one patch.
pub const PATCH_DIM: usize = 3 * PATCH * PATCH;
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
/// Overlaps under this part of a source sample are left out of an area average.
const LEAST_OVERLAP: f64 = 1e-3;

/// Prompt tokens of an image of `rows x cols` cells: each row of cells and the token that ends it.
pub fn prompt_tokens(rows: usize, cols: usize) -> usize {
    rows * (cols + 1)
}

/// The preprocessing of one server: the longest side an image keeps, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pixtral {
    max_side: usize,
}

impl Pixtral {
    /// For a model whose images are at most `max_image` pixels a side, on a server that lets an image take `max_tokens` prompt tokens:
    /// when the largest image would take more, the longest side is lowered to the most cells whose square fits, so an image is scaled
    /// down, never refused for its size.
    pub fn new(max_image: usize, max_tokens: usize) -> Result<Self, VisionError> {
        let whole = max_image / CELL;
        let cells = (1..=whole).rev().find(|&s| prompt_tokens(s, s) <= max_tokens).ok_or_else(|| {
            VisionError::Unsupported(format!(
                "no image fits: at most {max_image} pixels a side and {max_tokens} tokens an image (one {CELL}-pixel cell takes 2)"
            ))
        })?;
        Ok(Self { max_side: if cells == whole { max_image } else { cells * CELL } })
    }

    /// The cells along the longest side: no image has more rows or columns.
    pub fn side_cells(&self) -> usize {
        self.max_side.div_ceil(CELL)
    }

    /// The grid of an image, in cells: (rows, columns).
    pub fn cells(&self, width: usize, height: usize) -> Result<(usize, usize), VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::Unsupported(format!("{width}x{height}: an image needs at least one pixel")));
        }
        let side = self.max_side as f64;
        let r = (height as f64 / side).max(width as f64 / side);
        let fit = |v: usize| if r > 1.0 { ((v as f64 / r).round_ties_even() as usize).max(1) } else { v };
        Ok((fit(height).div_ceil(CELL), fit(width).div_ceil(CELL)))
    }

    /// The image resized to its grid: (rows, columns) in cells and the samples 0..255, `[height][width][3]`.
    fn resized(&self, img: &Rgb, step: Step, workers: usize) -> Result<((usize, usize), Vec<f32>), VisionError> {
        let (rows, cols) = self.cells(img.width, img.height)?;
        if img.data.len() != img.width * img.height * 3 {
            return Err(VisionError::Decode(format!("{}x{} RGB in {} bytes", img.width, img.height, img.data.len())));
        }
        Ok(((rows, cols), resize(img, cols * CELL, rows * CELL, step, workers)))
    }
}

/// One sample of channel `c`, normalised.
fn value(c: usize, v: f32) -> f32 {
    ((v / 255.0) - MEAN[c]) / STD[c]
}

/// How far one target pixel moves in the source when an image is enlarged. The reference takes the double `1 / (dst / src)`; the
/// tests also run `src / dst`, which rounds differently and picks another sample wherever `i * src / dst` is a whole number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    OfRatio,
    #[cfg(test)]
    Plain,
}

/// The source samples of every target position along one axis: consecutive ones, each with its weight.
struct Taps {
    first: Vec<usize>,
    /// Position `i` reads `weights[at[i]..at[i + 1]]`.
    at: Vec<usize>,
    weights: Vec<f32>,
}

impl Taps {
    fn new(dst: usize) -> Self {
        Self { first: Vec::with_capacity(dst), at: vec![0], weights: Vec::new() }
    }

    fn of(&self, i: usize) -> (usize, &[f32]) {
        (self.first[i], &self.weights[self.at[i]..self.at[i + 1]])
    }

    fn push(&mut self, first: usize, weights: impl IntoIterator<Item = f32>) {
        self.first.push(first);
        self.weights.extend(weights);
        self.at.push(self.weights.len());
    }

    /// `dst <= src`: target `i` covers the source interval `[i s, (i + 1) s)`, and each source sample weighs its overlap over the
    /// interval's length (cut at the image's end).
    fn area(src: usize, dst: usize) -> Self {
        let mut taps = Self::new(dst);
        let s = 1.0 / (dst as f64 / src as f64);
        for i in 0..dst {
            let a = i as f64 * s;
            let b = a + s;
            let length = s.min(src as f64 - a);
            let last = (b.floor() as usize).min(src - 1);
            let first = (a.ceil() as usize).min(last);
            let (head, tail) = (first as f64 - a, b - last as f64);
            let head = (head > LEAST_OVERLAP).then_some((head / length) as f32);
            let tail = (tail > LEAST_OVERLAP).then_some((tail.min(1.0).min(length) / length) as f32);
            let whole = std::iter::repeat_n((1.0 / length) as f32, last - first);
            taps.push(first - head.is_some() as usize, head.into_iter().chain(whole).chain(tail));
        }
        taps
    }

    /// Any size: target `i` takes the source sample `k = floor(i s)`, and the next one by the part of the target pixel that lies
    /// beyond the scaled right edge of `k`.
    fn edge(src: usize, dst: usize, step: Step) -> Self {
        let mut taps = Self::new(dst);
        let inv = dst as f64 / src as f64;
        let s = match step {
            Step::OfRatio => 1.0 / inv,
            #[cfg(test)]
            Step::Plain => src as f64 / dst as f64,
        };
        for i in 0..dst {
            let k = (i as f64 * s).floor() as usize;
            let over = ((i + 1) as f64 - (k + 1) as f64 * inv) as f32;
            let f = if over <= 0.0 { 0.0 } else { (over as f64 - (over as f64).floor()) as f32 };
            if k >= src - 1 {
                taps.push(src - 1, [1.0]);
            } else {
                taps.push(k, [1.0 - f, f]);
            }
        }
        taps
    }
}

/// `img` at `width x height` as float samples, `[height][width][3]`. The horizontal pass runs on the source rows a target row needs, so
/// no second image is held; the sums are float32 and take the samples in order, first tap first.
fn resize(img: &Rgb, width: usize, height: usize, step: Step, workers: usize) -> Vec<f32> {
    let line = width * 3;
    let mut out = vec![0f32; line * height];
    let source = |y: usize| &img.data[y * img.width * 3..(y + 1) * img.width * 3];
    if (img.width, img.height) == (width, height) {
        par_rows(&mut out, line, resize_workers(workers, line * height), |y, dst| {
            for (d, &s) in dst.iter_mut().zip(source(y)) {
                *d = s as f32;
            }
        });
        return out;
    }
    let taps = |src: usize, dst: usize| {
        if img.width >= width && img.height >= height {
            Taps::area(src, dst)
        } else {
            Taps::edge(src, dst, step)
        }
    };
    let (across, down) = (taps(img.width, width), taps(img.height, height));
    let work = down.weights.len() * (across.weights.len() + width) * 3;
    par_rows(&mut out, line, resize_workers(workers, work), |y, dst| {
        let (first, weights) = down.of(y);
        for (j, &w) in weights.iter().enumerate() {
            let row = source(first + j);
            for (x, d) in dst.chunks_exact_mut(3).enumerate() {
                let (at, ws) = across.of(x);
                let px = &row[at * 3..(at + ws.len()) * 3];
                let mut sum = [px[0] as f32 * ws[0], px[1] as f32 * ws[0], px[2] as f32 * ws[0]];
                for (p, &v) in px.chunks_exact(3).zip(ws).skip(1) {
                    for c in 0..3 {
                        sum[c] += p[c] as f32 * v;
                    }
                }
                for c in 0..3 {
                    if j == 0 {
                        d[c] = sum[c] * w;
                    } else {
                        d[c] += sum[c] * w;
                    }
                }
            }
        }
    });
    out
}

/// The normalised samples as fp16 patches in block order, `[4 * rows * cols, PATCH_DIM]`.
fn patches(samples: &[f32], rows: usize, cols: usize, workers: usize) -> Vec<u16> {
    let line = cols * CELL * 3;
    let mut out = vec![0u16; rows * cols * MERGE * MERGE * PATCH_DIM];
    let workers = resize_workers(workers, 8 * out.len());
    par_rows(&mut out, cols * MERGE * MERGE * PATCH_DIM, workers, |row, dst| {
        for (p, patch) in dst.chunks_exact_mut(PATCH_DIM).enumerate() {
            let (cell, dy, dx) = (p / (MERGE * MERGE), p % (MERGE * MERGE) / MERGE, p % MERGE);
            let (top, left) = ((row * MERGE + dy) * PATCH, (cell * MERGE + dx) * PATCH);
            for (c, plane) in patch.chunks_exact_mut(PATCH * PATCH).enumerate() {
                for (y, d) in plane.chunks_exact_mut(PATCH).enumerate() {
                    let at = (top + y) * line + left * 3 + c;
                    for (d, s) in d.iter_mut().zip(samples[at..].iter().step_by(3)) {
                        *d = f32_to_f16_bits(value(c, *s));
                    }
                }
            }
        }
    });
    out
}

/// `Preprocessed::pixel_hash`: FNV-1a over the canvas size and over the hash of every row of cells, which are hashed on up to `workers`
/// threads. The value does not depend on how many ran. It tells two inputs of the tower apart in tests and logs; the prompt cache does not
/// use it ([`ImagePreprocessor::named_by_bytes`]).
fn content_hash(patches: &[u16], (rows, cols): (usize, usize), workers: usize) -> u64 {
    let per = patches.len() / rows;
    let mut hashes = vec![0u64; rows];
    par_rows(&mut hashes, 1, resize_workers(workers, 8 * patches.len()), |r, h| {
        h[0] = patches[r * per..(r + 1) * per].iter().fold(FNV1A64_OFFSET, |h, v| fnv(h, &v.to_le_bytes()));
    });
    let size = [(cols * CELL) as u64, (rows * CELL) as u64];
    size.iter().chain(&hashes).fold(FNV1A64_OFFSET, |h, v| fnv(h, &v.to_le_bytes()))
}

impl ImagePreprocessor for Pixtral {
    fn family(&self) -> &'static str {
        "nemochonk"
    }

    fn id(&self) -> String {
        format!("pixtral-v1:side{}p{PATCH}m{MERGE}", self.max_side)
    }

    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        decode_rgb(bytes, AlphaPolicy::CompositeWhite)
    }

    /// `tokens` counts every prompt token of the image, the ones that end its rows included ([`prompt_tokens`]).
    fn plan(&self, width: usize, height: usize) -> Result<ImagePlan, VisionError> {
        let (rows, cols) = self.cells(width, height)?;
        Ok(ImagePlan {
            canvas: (cols * CELL, rows * CELL),
            grid: (1, rows * MERGE, cols * MERGE),
            tokens: prompt_tokens(rows, cols),
        })
    }

    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        let workers = default_workers();
        let ((rows, cols), samples) = self.resized(img, Step::OfRatio, workers)?;
        let patches = patches(&samples, rows, cols, workers);
        let pixel_hash = content_hash(&patches, (rows, cols), workers);
        Ok(Preprocessed {
            size: (cols * CELL, rows * CELL),
            grid: (1, rows * MERGE, cols * MERGE),
            patches,
            patch_dim: PATCH_DIM,
            pixel_hash,
        })
    }

    fn named_by_bytes(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    const FULL: Pixtral = Pixtral { max_side: 1540 };

    fn dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/vision/nemochonk")
    }

    fn golden() -> Vec<Value> {
        let text = std::fs::read_to_string(dir().join("golden.json")).unwrap();
        let images = serde_json::from_str::<Value>(&text).unwrap()["images"].as_array().unwrap().clone();
        assert_eq!(images.len(), 24);
        images
    }

    fn sha(b: impl AsRef<[u8]>) -> String {
        Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The generator's `pattern(w, h)`: high frequencies in every channel, no two neighbours alike.
    fn pattern(width: usize, height: usize) -> Rgb {
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height as u32 {
            for x in 0..width as u32 {
                for c in 0..3u32 {
                    let v = ((37 + 22 * c).wrapping_mul(x))
                        .wrapping_add((101 + 14 * c).wrapping_mul(y))
                        .wrapping_add((7 + 2 * c).wrapping_mul(x ^ y))
                        .wrapping_add((3 + c).wrapping_mul(x.wrapping_mul(y)));
                    data.push((v >> c) as u8);
                }
            }
        }
        Rgb { width, height, data }
    }

    /// Turned a quarter: clockwise, or back.
    fn turned(a: &Rgb, clockwise: bool) -> Rgb {
        let (width, height) = (a.height, a.width);
        let mut data = Vec::with_capacity(a.data.len());
        for y in 0..height {
            for x in 0..width {
                let (sx, sy) = if clockwise { (y, a.height - 1 - x) } else { (a.width - 1 - y, x) };
                data.extend(&a.data[(sy * a.width + sx) * 3..][..3]);
            }
        }
        Rgb { width, height, data }
    }

    fn file(name: &str) -> Vec<u8> {
        std::fs::read(dir().join(name)).unwrap()
    }

    /// The RGB samples a golden entry starts from. A JPEG starts from the reference's decoded pixels (decoders differ by a few levels),
    /// which `jpeg_upright_112x160.png` holds turned a quarter clockwise.
    fn source(e: &Value) -> Rgb {
        let name = e["name"].as_str().unwrap();
        let path = dir().join(format!("{name}.png"));
        let img = if e["format"] == "jpeg" {
            turned(&FULL.decode(&file("jpeg_upright_112x160.png")).unwrap(), false)
        } else if path.exists() {
            FULL.decode(&std::fs::read(path).unwrap()).unwrap()
        } else {
            pattern(e["width"].as_u64().unwrap() as usize, e["height"].as_u64().unwrap() as usize)
        };
        assert_eq!(
            (img.width as u64, img.height as u64),
            (e["width"].as_u64().unwrap(), e["height"].as_u64().unwrap()),
            "{name}"
        );
        assert_eq!(sha(&img.data), e["rgb_sha256"].as_str().unwrap(), "{name}: the RGB samples");
        img
    }

    /// The normalised image in channel planes: the tensor the reference returns.
    fn planes(samples: &[f32]) -> Vec<f32> {
        (0..3).flat_map(|c| samples[c..].iter().step_by(3).map(move |&v| value(c, v))).collect()
    }

    /// The largest difference between our tensor and the reference's at its 32 recorded positions.
    fn off(ours: &[f32], e: &Value) -> f64 {
        let samples = e["mistral_common"]["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 32);
        let at = |k: usize| (k as u64 * 2_654_435_761 % ours.len() as u64) as usize;
        samples.iter().enumerate().map(|(k, v)| (ours[at(k)] as f64 - v.as_f64().unwrap()).abs()).fold(0.0, f64::max)
    }

    fn le(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn every_golden_image_has_the_references_grid_tokens_and_values() {
        let (mut worst, mut exact) = (0f64, 0);
        for e in golden() {
            let (name, mc) = (e["name"].as_str().unwrap(), &e["mistral_common"]);
            let img = source(&e);
            let ((rows, cols), samples) = FULL.resized(&img, Step::OfRatio, 8).unwrap();
            assert_eq!(serde_json::json!([rows, cols]), mc["grid"], "{name}");
            let plan = FULL.plan(img.width, img.height).unwrap();
            assert_eq!((plan.canvas, plan.grid), ((cols * CELL, rows * CELL), (1, rows * 2, cols * 2)), "{name}");
            assert_eq!(plan.tokens as u64, mc["tokens"].as_u64().unwrap(), "{name}");
            let ours = planes(&samples);
            assert_eq!(serde_json::json!([3, rows * CELL, cols * CELL]), mc["shape"], "{name}");
            let d = off(&ours, &e);
            assert!(d <= 2e-6, "{name}: {d:e} from the reference");
            worst = worst.max(d);
            // the generator's own copy of the rule, written apart from this one: the same bits on every image
            assert_eq!(sha(le(&ours)), e["own"]["sha256"].as_str().unwrap(), "{name}: our rule");
            if e["own"]["bits_equal"] == true {
                assert_eq!(sha(le(&ours)), mc["sha256"].as_str().unwrap(), "{name}: the reference's bits");
                exact += 1;
            }
        }
        assert_eq!(exact, 6, "images where our rule and the reference agree to the bit");
        println!("largest difference from the reference at the recorded positions: {worst:e}");
    }

    #[test]
    fn the_step_of_the_enlargement_is_the_references_double() {
        // 640 -> 644 columns: `src / dst` takes another sample wherever `i * 640 / 644` is a whole number
        let (a, b) = (Taps::edge(640, 644, Step::OfRatio), Taps::edge(640, 644, Step::Plain));
        let differ: Vec<usize> = (0..644).filter(|&i| a.of(i) != b.of(i)).collect();
        assert_eq!(differ, [161, 322, 483]);
        // and the golden image sees it
        let e = golden().into_iter().find(|e| e["name"] == "rgb_640x480").unwrap();
        let img = source(&e);
        let run = |step| sha(le(&planes(&FULL.resized(&img, step, 8).unwrap().1)));
        assert_eq!(run(Step::OfRatio), e["own"]["sha256"].as_str().unwrap());
        assert_ne!(run(Step::Plain), e["own"]["sha256"].as_str().unwrap());
    }

    #[test]
    fn a_tagged_jpeg_is_turned_upright() {
        let plain = FULL.decode(&file("jpeg_plain_160x112.jpg")).unwrap();
        let tagged = FULL.decode(&file("jpeg_exif6_160x112.jpg")).unwrap();
        assert_eq!(tagged, turned(&plain, true));
        let e = golden().into_iter().find(|e| e["name"] == "jpeg_upright_112x160").unwrap();
        assert_eq!(serde_json::json!(FULL.cells(tagged.width, tagged.height).unwrap()), e["mistral_common"]["grid"]);
        // another JPEG decoder than the reference's: a few levels a sample
        let upright = source(&e);
        let far = tagged.data.iter().zip(&upright.data).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(far <= 4, "{far} levels from the reference's decoded pixels");
    }

    #[test]
    fn patches_leave_in_block_order() {
        // 3 x 2 cells whose samples say where they come from
        let (rows, cols) = (3, 2);
        let (gh, gw) = (rows * MERGE, cols * MERGE);
        let (h, w) = (rows * CELL, cols * CELL);
        let samples: Vec<f32> = (0..h * w * 3).map(|i| i as f32 / 64.0).collect();
        let got = patches(&samples, rows, cols, 3);
        assert_eq!(got.len(), gh * gw * PATCH_DIM);
        for (i, &v) in got.iter().enumerate() {
            let (p, c, y, x) = (i / PATCH_DIM, i % PATCH_DIM / 196, i % 196 / PATCH, i % PATCH);
            let (b, dy, dx) = (p / 4, p % 4 / 2, p % 2);
            let (row, col) = (2 * (b / (gw / 2)) + dy, 2 * (b % (gw / 2)) + dx);
            let at = ((row * PATCH + y) * w + col * PATCH + x) * 3 + c;
            assert_eq!(v, f32_to_f16_bits(value(c, samples[at])), "patch {p}, channel {c}, row {y}, column {x}");
        }
    }

    #[test]
    fn the_result_does_not_depend_on_the_threads() {
        for (w, h) in [(700, 300), (1700, 1600), (1600, 90), (28, 28)] {
            let img = pattern(w, h);
            let run = |n| {
                let ((r, c), s) = FULL.resized(&img, Step::OfRatio, n).unwrap();
                let p = patches(&s, r, c, n);
                let h = content_hash(&p, (r, c), n);
                (r, c, le(&s), p, h)
            };
            let one = run(1);
            assert_eq!(one, run(7), "{w}x{h}");
            let p = FULL.preprocess(&img).unwrap();
            assert_eq!((p.pixel_hash, &p.patches), (one.4, &one.3));
            assert_eq!((p.n_patches(), p.patch_dim, p.size), (4 * one.0 * one.1, PATCH_DIM, (one.1 * CELL, one.0 * CELL)));
        }
        // another image, another hash; the same values in another shape too
        let hash = |w, h| FULL.preprocess(&Rgb { width: w, height: h, data: vec![9; w * h * 3] }).unwrap().pixel_hash;
        assert_ne!(hash(28, 56), hash(56, 28));
        assert_ne!(hash(28, 28), FULL.preprocess(&pattern(28, 28)).unwrap().pixel_hash);
    }

    #[test]
    fn a_lower_token_limit_scales_images_down() {
        assert_eq!(Pixtral::new(1540, 4096).unwrap(), FULL);
        assert_eq!(Pixtral::new(1540, 3080).unwrap(), FULL);
        let p = Pixtral::new(1540, 3079).unwrap();
        assert_eq!(p.max_side, 54 * CELL);
        assert_ne!(p.id(), FULL.id());
        for limit in [2, 3, 6, 100, 1000, 3079] {
            let p = Pixtral::new(1540, limit).unwrap();
            for (w, h) in [(1, 1), (5000, 5000), (8000, 40), (1540, 1540), (777, 3001)] {
                let tokens = p.plan(w, h).unwrap().tokens;
                assert!(tokens <= limit, "{w}x{h} takes {tokens} of {limit}");
            }
        }
        assert!(Pixtral::new(1540, 1).is_err());
        assert!(Pixtral::new(27, 4096).is_err());
        assert!(FULL.plan(0, 5).is_err());
    }
}
