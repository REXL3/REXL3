//! Serving side of the Muse-Glimmer vision tower: what an encoded image is on the device ([`MuseGlimmerImageFeatures`],
//! BF16 `[tokens, 6656]` already after `perception_emb_norm`), the feature-byte budget (`crate::feature_budget`), the rows
//! an image writes over a prefill chunk's embeddings ([`SpliceOp`]), and the tower as the server's image encoder
//! ([`MuseGlimmerEncoder`], running on one worker thread that owns its stream and cuBLAS handle).

use super::vision::{self, MuseGlimmerVisionTower, MAX_IMAGE_TOKENS, PATCHES_PER_TOKEN, PATCH_DIM};
use crate::error::ModelError;
use gb_cuda::rt::{DevBuf, Stream};

/// An image's encoder output on the device: BF16 `[tokens, 6656]`, one row per 2x2 merged patch block in row-major order of
/// the merged grid, written once by the encoder and only read afterwards by the engine thread's prefill.
pub struct MuseGlimmerImageFeatures {
    pub buf: DevBuf,
    pub tokens: usize,
    /// The merged grid (rows, columns); `tokens == merged.0 * merged.1`.
    pub merged: (usize, usize),
    /// Cache-key material: `sched::image_content_hash(pixel_hash, canvas width, canvas height, preprocessing key)` — the
    /// server passes the same value as `ImageSpan::key`, so two different images can never share a cached prefix.
    pub key: u64,
    /// The share of the image-feature budget this image holds until dropped (`None` outside the server's encoder).
    pub permit: Option<FeaturePermit>,
}

// SAFETY: the buffer is immutable after encoding and device memory is not tied to a host thread.
unsafe impl Sync for MuseGlimmerImageFeatures {}

pub use crate::feature_budget::{FeatureBudget, FeaturePermit};

/// One image's feature rows onto a prefill chunk's residual rows: `feats` rows `src_row..src_row+n` overwrite chunk rows
/// `dst_row..dst_row+n` right after the embedding lookup + `embed_norm`.
#[derive(Clone)]
pub struct SpliceOp {
    pub feats: std::sync::Arc<MuseGlimmerImageFeatures>,
    pub dst_row: usize,
    pub src_row: usize,
    pub n: usize,
}

/// FNV-1a of `ImagePreprocessor::id()`, compared only for equality.
pub fn preprocessing_key(id: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in id.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h
}

/// Cache-key material of an image: its resized canvas hash, canvas size and preprocessing identity.
pub fn image_key(pixel_hash: u64, canvas: (usize, usize), preprocessing_key: u64) -> u64 {
    gb_sched::image_content_hash(pixel_hash, canvas.0 as u32, canvas.1 as u32, preprocessing_key)
}

struct Job {
    patches: Vec<u16>,
    grid: (usize, usize),
    bytes: usize,
    reply: std::sync::mpsc::Sender<Result<DevBuf, ModelError>>,
}

/// The vision tower as the server's `ImageEncoder`: one worker thread owns the tower, its stream and its cuBLAS handle;
/// callers take a budget permit before work starts and get the BF16 features back.
pub struct MuseGlimmerEncoder {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    worker: Option<std::thread::JoinHandle<()>>,
    budget: std::sync::Arc<FeatureBudget>,
    max_patches: usize,
    pub preprocessing_key: u64,
}

impl MuseGlimmerEncoder {
    pub fn new(
        tower: MuseGlimmerVisionTower,
        budget: std::sync::Arc<FeatureBudget>,
        preprocessing_id: &str,
    ) -> Result<Self, ModelError> {
        let max_patches = tower.max_patches;
        let st = Stream::new()?;
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let worker = std::thread::Builder::new()
            .name("rexl3-muse-vision".into())
            .spawn(move || {
                let mut tower = tower;
                for job in rx {
                    let r = (|| -> Result<DevBuf, ModelError> {
                        let mut buf = DevBuf::alloc(job.bytes)?;
                        tower.encode(&job.patches, job.grid, &mut buf, &st)?;
                        st.sync()?;
                        Ok(buf)
                    })();
                    let _ = job.reply.send(r);
                }
            })
            .map_err(|e| ModelError::Config(format!("cannot start the muse vision worker thread: {e}")))?;
        Ok(Self {
            jobs: Some(tx),
            worker: Some(worker),
            budget,
            max_patches,
            preprocessing_key: preprocessing_key(preprocessing_id),
        })
    }
}

impl Drop for MuseGlimmerEncoder {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

impl crate::serve::ImageEncoder for MuseGlimmerEncoder {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<crate::serve::EncodedImage, ModelError> {
        let (gh, gw) = (pre.grid.1, pre.grid.2);
        let p = pre.n_patches();
        if pre.grid.0 != 1 || p == 0 || p > self.max_patches || gh % 2 != 0 || gw % 2 != 0 || pre.patch_dim != PATCH_DIM {
            return Err(ModelError::Request(format!(
                "muse vision image of {p} patches ({gh}x{gw}, patch width {}); the encoder takes still images of up to {} patches",
                pre.patch_dim, self.max_patches
            )));
        }
        let tokens = p / PATCHES_PER_TOKEN;
        let bytes = tokens * vision::FEATURE_ROW_BYTES;
        let permit = self.budget.acquire(bytes as u64).ok_or_else(|| {
            ModelError::Busy(format!(
                "the memory for image features is in use ({:.0} MiB free of {:.0} MiB, this image needs {:.0} MiB); retry shortly",
                self.budget.free() as f64 / 1048576.0,
                self.budget.total() as f64 / 1048576.0,
                bytes as f64 / 1048576.0
            ))
        })?;
        let patches = pre.patches.clone();
        let (reply, rx) = std::sync::mpsc::channel();
        let gone = || ModelError::Request("the vision worker thread has stopped".into());
        self.jobs.as_ref().ok_or_else(gone)?.send(Job { patches, grid: (gh, gw), bytes, reply }).map_err(|_| gone())?;
        let buf = rx.recv().map_err(|_| gone())??;
        let key = image_key(pre.pixel_hash, pre.size, self.preprocessing_key);
        let merged = (gh / 2, gw / 2);
        Ok(crate::serve::EncodedImage {
            tokens,
            merged,
            features: std::sync::Arc::new(MuseGlimmerImageFeatures { buf, tokens, merged, key, permit: Some(permit) }),
        })
    }
}

/// The effective max tokens a tower scratch of `max_patches` patches can encode.
pub fn max_tokens_of(max_patches: usize) -> usize {
    (max_patches / PATCHES_PER_TOKEN).min(MAX_IMAGE_TOKENS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_images_key_changes_with_pixels_size_and_preprocessing() {
        let id = "muse-glimmer-vision-v2:p14m2t2:tok4096";
        let k = preprocessing_key(id);
        let base = image_key(0x1234, (644, 448), k);
        assert_ne!(base, image_key(0x1235, (644, 448), k));
        assert_ne!(base, image_key(0x1234, (645, 448), k));
        assert_ne!(base, image_key(0x1234, (644, 448), preprocessing_key("other")));
        assert_eq!(base, image_key(0x1234, (644, 448), preprocessing_key(id)));
        assert_ne!(
            gb_sched::image_token(base, 0),
            gb_sched::image_token(image_key(0x1235, (644, 448), k), 0),
            "an image token is distinct per key"
        );
    }
}
