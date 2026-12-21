//! The Ling-3.2-Air image path of `bailing_moe_v3`: the vision tower as the server's image encoder, on the device when the tower can be
//! built there. When the device tower is refused the boot fails closed (images off, by name) unless `REXL3_LING32_HOST_VISION=1`
//! explicitly opts into the f32 host reference, which takes a minute or more an image. The boot log names which one runs
//! (`event=vision_tower path=device|cpu`).
//!
//! An encode runs on the caller's thread, behind `VisionService`'s lock (`ImageEncoder::encode`). The device path binds the calling
//! thread to the tower's device for each call (`vision_device`), so the request thread does not matter. The features are the
//! projector's rows as `ProjectedImage` (bf16); the prefill splices them over the image rows (`backend.rs`).

use super::config::{BailingConfig, VisionConfig};
use super::vision::{f16_to_f32, HostVision, ProjectedImage};
use super::vision_device::{ensure_finite, DeviceTower};
use super::weights::{PlainDtype, PlainTensor, VisionWeights};
use crate::error::ModelError;
use crate::serve::{EncodedImage, FeatureBudget, ImageEncoder};
use gb_vision::bailing_vl::BailingVlPreprocessing;
use gb_vision::Preprocessed;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The most placeholder tokens one image takes at the family's cap: 2,048 x 2,048 px, merged 2 x 2 over 16-px patches (`(2048 / 32)^2`).
pub const MAX_IMAGE_TOKENS: usize = 4096;

/// The image preprocessing for a server limited to `max_image_tokens` tokens an image: BailingMM2's `smart_resize` with the pack's bounds,
/// its pixel ceiling lowered to the token cap (one token is one 32 x 32 px merged block, 1,024 px).
pub fn preprocessor(max_image_tokens: usize) -> BailingVlPreprocessing {
    let mut pp = BailingVlPreprocessing::air_vl();
    pp.params.max_pixels = (max_image_tokens * 1024).clamp(gb_vision::bailing_vl::MIN_PIXELS, gb_vision::bailing_vl::MAX_PIXELS);
    pp
}

/// Where the tower runs.
enum Tower {
    Device(DeviceTower),
    /// The host reference: the device refused the tower (named at boot), or the encoder was asked for it.
    Host(HostVision),
}

/// The Ling-3.2-Air tower as the server's image encoder.
pub struct BailingEncoder {
    tower: Tower,
    cfg: VisionConfig,
    text_hidden: usize,
    max_tokens: usize,
    /// The bound on the feature bytes alive at once: every encode takes a permit for its image's rows until they are dropped.
    budget: Arc<FeatureBudget>,
}

/// The opt-in switch for the f32 host reference tower: only `1` serves the host reference when the device tower is refused.
pub const HOST_FALLBACK_ENV: &str = "REXL3_LING32_HOST_VISION";

impl BailingEncoder {
    /// The encoder on the device. A device tower the runtime refuses fails closed with the reason and the two ways out (start with
    /// `--no-vision`, or set [`HOST_FALLBACK_ENV`] to `1` to serve the f32 host reference, a minute or more an image on the request
    /// thread). The host tower is dropped when the device tower is built: its f32 copy of the weights is not needed to serve.
    pub fn new(tower: HostVision, max_tokens: usize, budget: Arc<FeatureBudget>) -> Result<Self, ModelError> {
        let (cfg, text_hidden) = (tower.cfg.clone(), tower.text_hidden);
        let tower = match DeviceTower::new(&tower) {
            Ok(mut dev) => {
                // the encoder's workspace is allocated NOW, for an image at the token cap: the plan reserved it (the tower's
                // device bytes plus this workspace are `MemoryProfile::vision_reserve_bytes`), so taking it lazily on the first
                // image would spend memory the plan had already given to the KV pool
                let merge = cfg.spatial_merge_size.max(1);
                let cap = max_tokens.min(MAX_IMAGE_TOKENS) * merge * merge;
                let t0 = std::time::Instant::now();
                dev.reserve_workspace(cap)?;
                eprintln!(
                    "rexl3 event=vision_tower path=device weights_mib={} workspace_mib={} workspace_ms={:.1}",
                    dev.weight_bytes() >> 20,
                    super::vision::scratch_bytes(&cfg, cap, text_hidden) >> 20,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                gb_engine::boot::fact("vision_tower", "device");
                Tower::Device(dev)
            }
            Err(e) => {
                if std::env::var("REXL3_LING32_HOST_VISION").ok().as_deref() != Some("1") {
                    return Err(ModelError::Config(format!(
                        "the Ling-3.2-Air vision tower did not build on the device ({e}); images are refused rather than served on \
                         the f32 host reference (a minute or more an image): restart with --no-vision, or set \
                         {HOST_FALLBACK_ENV}=1 to opt into the host reference"
                    )));
                }
                eprintln!("rexl3 level=warn event=vision_tower path=cpu reason=\"{e}\" opt_in={HOST_FALLBACK_ENV}");
                gb_engine::boot::fact("vision_tower", "cpu (REXL3_LING32_HOST_VISION=1)");
                Tower::Host(tower)
            }
        };
        Ok(Self { tower, cfg, text_hidden, max_tokens, budget })
    }

    /// The encoder on the host reference, whatever the device could do (the parity reference, small test towers). The budget is
    /// unlimited (the rows are held only as long as the test's handle).
    pub fn host(tower: HostVision, max_tokens: usize) -> Self {
        Self::host_with_budget(tower, max_tokens, FeatureBudget::new(u64::MAX))
    }

    /// [`BailingEncoder::host`] leasing the features on `budget` (the lease's test seam; serving reaches the host tower only through
    /// [`BailingEncoder::new`] with `REXL3_LING32_HOST_VISION=1`).
    pub fn host_with_budget(tower: HostVision, max_tokens: usize, budget: Arc<FeatureBudget>) -> Self {
        let (cfg, text_hidden) = (tower.cfg.clone(), tower.text_hidden);
        Self { tower: Tower::Host(tower), cfg, text_hidden, max_tokens, budget }
    }

    /// Whether the tower runs on the device.
    pub fn on_device(&self) -> bool {
        matches!(self.tower, Tower::Device(_))
    }
}

impl ImageEncoder for BailingEncoder {
    fn encode(&mut self, pre: &Preprocessed) -> Result<EncodedImage, ModelError> {
        let (t, gh, gw) = pre.grid;
        let (pin, merge) = (self.cfg.patch_in(), self.cfg.spatial_merge_size);
        if t != 1 || gh == 0 || gw == 0 || gh % merge != 0 || gw % merge != 0 || pre.patch_dim != pin {
            return Err(ModelError::Request(format!(
                "image grid {:?} (patch width {}): the encoder takes a still image on a grid of whole {merge} x {merge} blocks of {pin} values a patch",
                pre.grid, pre.patch_dim
            )));
        }
        let tokens = (gh / merge) * (gw / merge);
        if tokens > self.max_tokens {
            return Err(ModelError::Request(format!(
                "image of {tokens} tokens; the server takes at most {} an image (--max-image-tokens)",
                self.max_tokens
            )));
        }
        // the rows are held until the sequence that owns the image ends: lease their bytes BEFORE the encode runs, so a request the
        // budget cannot hold is refused without paying a full tower pass (the plan prices this lease as the vision reserve's
        // feature term, `MemoryProfile::vision_reserve_bytes`)
        let bytes = (tokens * self.text_hidden * 2) as u64;
        let permit = self.budget.acquire(bytes).ok_or_else(|| {
            ModelError::Request(format!(
                "image features of {:.1} MiB: the image-feature budget has {:.1} of {:.1} MiB free (the features of the images \
                 already in flight); retry when a request finishes",
                bytes as f64 / 1048576.0,
                self.budget.free() as f64 / 1048576.0,
                self.budget.total() as f64 / 1048576.0
            ))
        })?;
        let rows = match &mut self.tower {
            Tower::Device(dev) => dev.forward(&pre.patches, gh, gw)?,
            Tower::Host(t) => {
                let pixels: Vec<f32> = pre.patches.iter().map(|&h| f16_to_f32(h)).collect();
                let out = t.forward(&pixels, &[[1, gh, gw]]).map_err(ModelError::Request)?;
                ensure_finite(&out.projector_out)?;
                out.projector_out
            }
        };
        debug_assert_eq!(rows.len(), tokens * self.text_hidden);
        let features = ProjectedImage::from_f32(tokens, self.text_hidden, &rows).map_err(ModelError::Request)?;
        let features = features.with_permit(permit);
        Ok(EncodedImage { tokens, merged: (gh / merge, gw / merge), features: Arc::new(features) })
    }
}

/// The Ling-3.2-Air tower as f32 on the host, read from the pack. `dir` is the pack folder and `files` the shard names the tensors'
/// [`Src::file`](super::weights::Src) indexes (the weight map's `files`). Each tensor is read as stored (bf16) and widened once.
pub fn load_tower(cfg: &BailingConfig, dir: &Path, files: &[String], vision: &VisionWeights) -> Result<HostVision, String> {
    let vc = cfg.vision.as_ref().ok_or("the pack has no vision tower")?;
    let mut values = HashMap::new();
    for t in vision.plain_tensors() {
        values.insert(t.name.clone(), read_f32(dir, files, t)?);
    }
    // `from_tensors` asks for each name once, so a tensor moves out of the map into the tower (no second copy of the 1.6 GB)
    let map = RefCell::new(values);
    HostVision::from_tensors(vc, cfg.hidden, &|name| map.borrow_mut().remove(name))
}

/// One bf16 tensor of the pack as f32, read from its shard.
fn read_f32(dir: &Path, files: &[String], t: &PlainTensor) -> Result<Vec<f32>, String> {
    if !matches!(t.dtype, PlainDtype::Bf16) {
        return Err(format!("tensor {}: the vision tower reads bf16 tensors", t.name));
    }
    let file = files
        .get(t.src.file as usize)
        .ok_or_else(|| format!("tensor {}: shard {} is not in the pack's inventory", t.name, t.src.file))?;
    let raw = super::load::read_range(&dir.join(file), t.src.offset, t.bytes as usize)
        .map_err(|e| format!("tensor {} ({file}): {e}", t.name))?;
    Ok(raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
}

#[cfg(test)]
mod tests {
    use super::super::vision::synthetic;
    use super::*;
    use gb_vision::Preprocessed;

    const TEXT: usize = 64;

    /// A tiny tower with the real head dim (288 / 4 heads = 72), patch width (1536) and merge (2): what the device kernels take.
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

    fn patches(gh: usize, gw: usize, pin: usize, seed: u32) -> Vec<u16> {
        (0..gh * gw * pin)
            .map(|i| {
                let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) as f64 / (1u64 << 24) as f64;
                gb_exl3::f16::f64_to_f16(v * 2.0 - 1.0)
            })
            .collect()
    }

    #[test]
    fn the_host_encoder_returns_the_reference_projection_of_its_image_as_bf16() {
        let cfg = tiny();
        let tower = synthetic(&cfg, TEXT, 4);
        let mut enc = BailingEncoder::host(tower.clone(), 64);
        assert!(!enc.on_device());
        let patches = patches(4, 4, cfg.patch_in(), 8);
        // the reference sees exactly the fp16 values the encoder reads
        let seen: Vec<f32> = patches.iter().map(|&h| f16_to_f32(h)).collect();
        let want = tower.forward(&seen, &[[1, 4, 4]]).unwrap();
        let pre = Preprocessed { size: (8, 8), grid: (1, 4, 4), patches, patch_dim: cfg.patch_in(), pixel_hash: 0 };
        let out = enc.encode(&pre).unwrap();
        assert_eq!((out.tokens, out.merged), (4, (2, 2)));
        let got = crate::serve::feature_ref::<ProjectedImage>(&*out.features).expect("the projected rows");
        assert_eq!(got, &ProjectedImage::from_f32(want.tokens, TEXT, &want.projector_out).unwrap());
        // a patch width the tower does not take is refused by name
        let bad = Preprocessed { patch_dim: cfg.patch_in() + 1, ..pre };
        let e = enc.encode(&bad).err().expect("a patch width the tower does not take").to_string();
        assert!(e.contains("values a patch"), "{e}");
    }

    #[test]
    fn a_non_finite_image_is_refused_as_numeric_not_answered() {
        let cfg = tiny();
        let mut enc = BailingEncoder::host(synthetic(&cfg, TEXT, 5), 64);
        let mut patches = patches(4, 4, cfg.patch_in(), 9);
        patches[7] = 0x7e00; // fp16 NaN
        let pre = Preprocessed { size: (8, 8), grid: (1, 4, 4), patches, patch_dim: cfg.patch_in(), pixel_hash: 0 };
        match enc.encode(&pre) {
            Err(ModelError::Numeric(m)) => assert!(m.contains("not finite"), "{m}"),
            other => panic!("expected a Numeric refusal, got {:?}", other.map(|e| e.tokens)),
        }
    }

    #[test]
    fn the_token_cap_and_the_grid_are_refused_by_name() {
        let cfg = tiny();
        let mut enc = BailingEncoder::host(synthetic(&cfg, TEXT, 6), 3);
        let big = Preprocessed {
            size: (8, 8),
            grid: (1, 4, 4),
            patches: patches(4, 4, cfg.patch_in(), 1),
            patch_dim: cfg.patch_in(),
            pixel_hash: 0,
        };
        let e = enc.encode(&big).err().expect("4 tokens over a cap of 3").to_string();
        assert!(e.contains("at most 3"), "{e}");
        let odd = Preprocessed { grid: (1, 3, 4), ..big };
        assert!(enc.encode(&odd).is_err());
    }

    #[test]
    fn the_preprocessor_caps_the_canvas_at_the_token_budget() {
        let full = preprocessor(4096);
        assert_eq!(full.params.max_pixels, gb_vision::bailing_vl::MAX_PIXELS);
        let small = preprocessor(256);
        assert_eq!(small.params.max_pixels, 256 * 1024);
        assert_eq!(preprocessor(1).params.max_pixels, gb_vision::bailing_vl::MIN_PIXELS);
    }

    #[test]
    fn the_feature_budget_leases_the_rows_and_takes_them_back_on_drop() {
        let cfg = tiny();
        let tower = synthetic(&cfg, TEXT, 7);
        let image_bytes = 4 * TEXT * 2; // the 4 x 4 grid is 4 tokens of TEXT bf16
        let budget = FeatureBudget::new(image_bytes as u64);
        let mut enc = BailingEncoder::host_with_budget(tower, 64, budget.clone());
        let pre = Preprocessed {
            size: (8, 8),
            grid: (1, 4, 4),
            patches: patches(4, 4, cfg.patch_in(), 3),
            patch_dim: cfg.patch_in(),
            pixel_hash: 0,
        };
        let first = enc.encode(&pre).expect("the first image fits the budget");
        assert_eq!(budget.free(), 0, "the rows lease their bytes while the image is alive");
        let e = match enc.encode(&pre) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a second image must be refused while the first holds the budget"),
        };
        assert!(e.contains("image-feature budget"), "unexpected refusal: {e}");
        assert_eq!(budget.free(), 0, "a refused acquire holds nothing and frees nothing");
        drop(first);
        assert_eq!(budget.free(), image_bytes as u64, "dropping the image returns its permit");
        let again = enc.encode(&pre).expect("the budget is free again");
        assert_eq!(budget.free(), 0);
        drop(again);
    }
}
