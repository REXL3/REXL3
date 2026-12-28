//! Images in a NemoChonk request: from the decoded picture to the feature rows the trunk reads in place of the `[IMG]` tokens.
//!
//! **What an image is in the prompt.** An image of `rows x cols` cells takes `rows * (cols + 1)` tokens: every row of cells is `cols`
//! times `[IMG]` and one `[IMG_BREAK]`, and the last row ends with `[IMG_END]` instead ([`span_tokens`], [`span_ids`]). The tower
//! gives one row of the model's width a cell, in reading order. Those rows replace the embeddings of the `[IMG]` positions; the
//! breaks and the end keep theirs, and positions count on through the image as through text.
//!
//! **Slices.** A prompt is fed in calls of a bounded size, so a call may begin and end anywhere, also inside an image.
//! [`image_runs`] says which image rows a call takes and where they go; it has at most three pieces for an image, because whole rows
//! of cells are one copy with a pitch. Where a call ends is [`slice_end`]: the one rule for the backend, and for rank 0 of a group,
//! which has to know the rows a call takes before it sends the call ([`slice_images`]).
//!
//! **The encoder** ([`Encoder`]) is the tower as the server calls it, one image at a time on a thread of its own. An image's rows are
//! charged to the budget the memory plan set aside before any work is done, and give it back when the last holder drops them.
//!
//! Images are encoded while the engine decodes, and the engine captures its graphs on a stream that orders with the legacy default stream. A
//! synchronous copy of another thread at that moment is refused and spoils the capture, or crashes inside the driver. So the encoder's
//! thread makes none: it reads its rows back through pinned memory of its own ([`READ_BACK`]). Its stream is non-blocking for another
//! reason: the engine's own synchronous reads would else wait for a whole encode.

use super::forward::ForwardError;
use super::vision::ImageTower;
use crate::error::ModelError;
use crate::serve::{EncodedImage, FeatureBudget, ImageEncoder, LeasedFeatures};
use crate::vision_worker::{check_finite_bf16, settle, DrainOnDrop, PinnedVisionWorker};
use gb_cuda::rt::{Block, DevBuf, Stream};
use gb_engine::{ImageSpan, PrefillStep, RowOutput};
use gb_vision::pixtral::{MERGE, PATCH_DIM};
use std::sync::Arc;

/// The tokens of an image: a cell, the end of a row of cells, the end of the last row.
pub const IMG: u32 = 10;
pub const IMG_BREAK: u32 = 12;
pub const IMG_END: u32 = 13;

type R<T> = Result<T, ForwardError>;

fn refuse<T>(why: String) -> R<T> {
    Err(ForwardError::Shape(why))
}

/// Prompt tokens of an image of `rows x cols` cells.
pub fn span_tokens((rows, cols): (usize, usize)) -> usize {
    rows * (cols + 1)
}

/// The prompt tokens of an image of `rows x cols` cells, in order.
pub fn span_ids((rows, cols): (usize, usize)) -> impl Iterator<Item = u32> {
    (0..rows).flat_map(move |r| {
        let end = if r + 1 == rows { IMG_END } else { IMG_BREAK };
        std::iter::repeat_n(IMG, cols).chain([end])
    })
}

/// Where the prompt slice that starts at `done` ends: `rows` further on, or at the prompt's end (`len`), or at the first planned cut
/// before that.
pub fn slice_end(done: usize, len: usize, rows: usize, cuts: &[usize]) -> usize {
    let end = (done + rows).min(len);
    cuts.iter().copied().find(|&c| c > done && c <= end).unwrap_or(end)
}

/// Image rows that go into a call: `lines` pieces of `width` rows. The first piece starts at image row `from` and lands on the call's
/// row `at`; the next one starts `cols` image rows and `cols + 1` call rows further on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub at: usize,
    pub from: usize,
    pub width: usize,
    pub lines: usize,
}

/// The image rows of the prompt positions `done..end`, for an image of `rows x cols` cells whose span begins at position `start`: the
/// rest of a row of cells, whole rows of cells, the beginning of one. Empty when the slice holds none of the image's cells.
pub fn image_runs(start: usize, (rows, cols): (usize, usize), done: usize, end: usize) -> Vec<Run> {
    let pitch = cols + 1;
    let (a, b) = (done.max(start), end.min(start + rows * pitch));
    if a >= b {
        return Vec::new();
    }
    let mut runs = Vec::new();
    // the cells of span positions `p..q`, `lines` rows of cells of them
    let mut take = |p: usize, q: usize, lines: usize| {
        let (row, col) = (p / pitch, p % pitch);
        let width = (q - p).min(cols - col.min(cols));
        if width > 0 && lines > 0 {
            runs.push(Run { at: start + p - done, from: row * cols + col, width, lines });
        }
    };
    let (mut p, q) = (a - start, b - start);
    if p % pitch > 0 {
        let next = (p / pitch + 1) * pitch;
        take(p, q.min(next), 1);
        p = next;
    }
    if p < q {
        let whole = (q - p) / pitch;
        take(p, p + pitch, whole);
        p += whole * pitch;
        take(p, q, 1);
    }
    runs
}

/// An image's rows, BF16 `[rows * cols][dim]`.
pub enum ImageRows {
    /// The tower's output.
    Device(DevBuf),
    /// Rows `first..` as they came from another rank, the device's bytes: only those one slice takes.
    Host { first: usize, rows: Vec<u8> },
}

/// What the tower made of one image, for the splice.
pub struct ImageFeatures {
    grid: (usize, usize),
    dim: usize,
    rows: ImageRows,
}

// SAFETY: the rows are only read once the features are made (by the engine's stream, after the tower's work is done), and device memory
// belongs to no host thread.
unsafe impl Sync for ImageFeatures {}

impl ImageFeatures {
    /// Rows of a model `dim` wide for an image of `grid` cells (rows, columns).
    pub fn new(grid: (usize, usize), dim: usize, rows: ImageRows) -> R<Self> {
        let (cells, row) = (grid.0 * grid.1, dim * 2);
        let fits = cells > 0
            && row > 0
            && match &rows {
                ImageRows::Device(b) => b.bytes() >= cells * row,
                ImageRows::Host { first, rows } => rows.len() % row == 0 && first + rows.len() / row <= cells,
            };
        if !fits {
            let held = match &rows {
                ImageRows::Device(b) => format!("{} bytes", b.bytes()),
                ImageRows::Host { first, rows } => format!("{} bytes from row {first}", rows.len()),
            };
            return refuse(format!("{held} for the rows of {}x{} cells, {dim} wide", grid.0, grid.1));
        }
        Ok(Self { grid, dim, rows })
    }

    pub fn grid(&self) -> (usize, usize) {
        self.grid
    }

    pub fn rows(&self) -> &ImageRows {
        &self.rows
    }

    /// Whether the image rows `from..to` are held here.
    fn holds(&self, from: usize, to: usize) -> bool {
        match &self.rows {
            ImageRows::Device(_) => to <= self.grid.0 * self.grid.1,
            ImageRows::Host { first, rows } => *first <= from && to <= first + rows.len() / (self.dim * 2),
        }
    }

    /// The bytes of the image rows `from..to`.
    fn read(&self, from: usize, to: usize) -> R<Vec<u8>> {
        let row = self.dim * 2;
        Ok(match &self.rows {
            ImageRows::Device(b) => {
                let mut v = vec![0u8; (to - from) * row];
                b.download_range(from * row, &mut v)?;
                v
            }
            ImageRows::Host { first, rows } => rows[(from - first) * row..(to - first) * row].to_vec(),
        })
    }
}

/// The rows one image gives to one call.
pub struct ImagePart<'a> {
    pub features: &'a ImageFeatures,
    pub runs: Vec<Run>,
}

/// The images of a prompt slice: checks every span of `images` against the prompt (`dim`: the model's width), then the parts the
/// positions `done..end` take. Nothing for a slice that holds no cell. A refusal comes before anything is touched.
pub fn image_parts<'a>(prompt: &[u32], images: &'a [ImageSpan], dim: usize, done: usize, end: usize) -> R<Vec<ImagePart<'a>>> {
    let mut parts = Vec::new();
    let mut free = 0;
    for (i, im) in images.iter().enumerate() {
        let Some(features) = crate::serve::feature_ref::<ImageFeatures>(im.features.as_ref()) else {
            return refuse(format!("image {i} carries no rows of this model's tower"));
        };
        let grid = im.merged;
        if features.grid != grid || features.dim != dim || im.tokens != span_tokens(grid) {
            return refuse(format!(
                "image {i} is {}x{} cells in {} tokens; its rows are {}x{} cells, {} wide (the model is {dim} wide)",
                grid.0, grid.1, im.tokens, features.grid.0, features.grid.1, features.dim
            ));
        }
        let span = im.start.checked_add(im.tokens).and_then(|to| prompt.get(im.start..to));
        let Some(span) = span.filter(|_| im.start >= free) else {
            return refuse(format!(
                "image {i} takes the tokens {}..{} of a prompt of {}; the one before it ends at {free}",
                im.start,
                im.start.saturating_add(im.tokens),
                prompt.len()
            ));
        };
        if let Some(p) = span.iter().copied().zip(span_ids(grid)).position(|(have, want)| have != want) {
            return refuse(format!("image {i}: token {} at {} is not the one its grid has there", span[p], im.start + p));
        }
        free = im.start + im.tokens;
        let runs = image_runs(im.start, grid, done, end);
        if let (Some(a), Some(b)) = (runs.first(), runs.last()) {
            let to = b.from + (b.lines - 1) * grid.1 + b.width;
            if !features.holds(a.from, to) {
                return refuse(format!("image {i}: the slice {done}..{end} takes its rows {}..{to}, which are not here", a.from));
            }
            parts.push(ImagePart { features, runs });
        }
    }
    Ok(parts)
}

/// One image's rows of one prompt slice, as rank 0 of a group sends them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceImage {
    /// Where the image's span begins in the prompt, and its grid of cells (rows, columns).
    pub start: u32,
    pub grid: (u32, u32),
    /// The first image row in `rows` (the bytes of whole BF16 rows of the model's width).
    pub first: u32,
    pub rows: Vec<u8>,
}

impl SliceImage {
    /// The span a follower's backend takes for these rows.
    pub fn span(self, dim: usize) -> R<ImageSpan> {
        let grid = (self.grid.0 as usize, self.grid.1 as usize);
        let rows = ImageRows::Host { first: self.first as usize, rows: self.rows };
        Ok(ImageSpan {
            start: self.start as usize,
            tokens: span_tokens(grid),
            merged: grid,
            features: Arc::new(ImageFeatures::new(grid, dim, rows)?),
            key: 0,
        })
    }
}

/// A hash of the rows of a slice and of where they go (`None`: a slice without images), for the ranks to compare: a row that reached a
/// follower as another one would make its half of the model another model, and nothing in a call's own result need show it.
///
/// Pieces of 64 bytes, each the sum of its eight words, go into the hash in order, and each step is a bijection of the hash and of the sum:
/// one changed word always shows, and so do rows or cells that moved. Only changes that cancel in the sum of one piece do not, two swapped
/// words of it for one. That is what keeps it at the speed of the memory: 0.6 to 0.75 ms for the 23 MB of a 2,048-row slice of the 422B
/// model (`bench_the_hash_of_image_rows`), where a hash that multiplies every word took 1.3 to 1.7 ms.
pub fn images_hash(images: &[SliceImage]) -> Option<u64> {
    const PIECE: usize = 64;
    fn step(h: u64, x: u64) -> u64 {
        (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23)
    }
    fn sum(piece: &[u8]) -> u64 {
        let words = piece.chunks_exact(8).map(|w| u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]));
        words.fold(0, u64::wrapping_add)
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for im in images {
        let pieces = im.rows.chunks_exact(PIECE);
        let rest = pieces.remainder();
        h = [im.start, im.grid.0, im.grid.1, im.first].into_iter().fold(step(h, im.rows.len() as u64), |h, x| step(h, x as u64));
        h = pieces.fold(h, |h, p| step(h, sum(p)));
        let mut last = [0u8; PIECE];
        last[..rest.len()].copy_from_slice(rest);
        h = step(h, sum(&last));
    }
    (!images.is_empty()).then_some(h)
}

/// The rows of `images` the slice `done..end` takes, read back for the other ranks (only the images it touches). The checks are
/// [`image_parts`]', so what this accepts every rank accepts.
pub fn slice_images(prompt: &[u32], images: &[ImageSpan], dim: usize, done: usize, end: usize) -> R<Vec<SliceImage>> {
    image_parts(prompt, images, dim, done, end)?;
    let mut out = Vec::new();
    for im in images {
        let runs = image_runs(im.start, im.merged, done, end);
        let (Some(a), Some(b)) = (runs.first(), runs.last()) else { continue };
        let features = crate::serve::feature_ref::<ImageFeatures>(im.features.as_ref()).expect("checked by image_parts");
        out.push(SliceImage {
            start: im.start as u32,
            grid: (im.merged.0 as u32, im.merged.1 as u32),
            first: a.from as u32,
            rows: features.read(a.from, b.from + (b.lines - 1) * im.merged.1 + b.width)?,
        });
    }
    Ok(out)
}

/// A whole prompt with images through `slice` (given how many tokens are done, runs the next slice): the row after its last token.
pub fn prefill_by_slices(mut slice: impl FnMut(usize) -> PrefillStep) -> RowOutput {
    let mut done = 0;
    loop {
        let step = slice(done);
        if let Some(row) = step.row {
            return row;
        }
        done = step.done;
    }
}

/// What the encoder asks of a tower: the rows of one image, its patches in block order and its grid in cells ([`ImageTower::encode`]).
pub trait Tower: Send + 'static {
    fn encode(&mut self, patches: &[u16], grid: (usize, usize), out: &mut DevBuf, st: &Stream) -> Result<(), ModelError>;
}

impl Tower for ImageTower {
    fn encode(&mut self, patches: &[u16], grid: (usize, usize), out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        ImageTower::encode(self, patches, grid, out, st)
    }
}

/// The encoder's pinned memory, through which it reads the rows back to check them; the memory plan counts it with the tower's.
pub const READ_BACK: usize = 1 << 20;

/// What the encoder's thread owns beside its stream.
struct Seat<T> {
    tower: T,
    /// A view of a pinned block of [`READ_BACK`] bytes.
    read_back: DevBuf,
}

/// Refuses rows with a value that is not finite. `st` has made them; the copies are queued on it and nothing touches the default stream.
fn check_rows(rows: &DevBuf, read_back: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
    let mut host = vec![0u16; rows.bytes() / 2];
    for (i, part) in host.chunks_mut(READ_BACK / 2).enumerate() {
        let at = i * READ_BACK;
        read_back.copy_from_at(0, rows, at, part.len() * 2, st)?;
        st.sync()?;
        read_back.download_range(0, part)?;
    }
    check_finite_bf16(&host)
}

/// The refusal of an image whose rows find no room in the memory the plan gives them. The server's cache of encoded images gives entries
/// back for a refusal that names image features, and the image is encoded after all.
pub fn no_room(budget: &FeatureBudget, bytes: u64) -> ModelError {
    let mib = |b: u64| b as f64 / 1048576.0;
    ModelError::Busy(format!(
        "the memory for image features is in use ({:.1} MiB free of {:.1} MiB, this image needs {:.1} MiB); retry shortly",
        mib(budget.free()),
        mib(budget.total()),
        mib(bytes)
    ))
}

/// A tower as the server's image encoder.
pub struct Encoder<T: Tower> {
    worker: PinnedVisionWorker<Seat<T>, Stream, DevBuf>,
    budget: Arc<FeatureBudget>,
    dim: usize,
    side: usize,
}

impl<T: Tower> Encoder<T> {
    /// `dim`: the text model's width. `side`: the most cells along a side of an image.
    pub fn new(tower: T, budget: Arc<FeatureBudget>, dim: usize, side: usize) -> Result<Self, ModelError> {
        let make = move || {
            let read_back = DevBuf::view(&Arc::new(Block::alloc_mapped_host(READ_BACK)?), 0, READ_BACK);
            // the tower's weights went up on the default stream, which the encoder's does not wait for
            gb_cuda::rt::device_sync()?;
            Ok((Seat { tower, read_back }, Stream::new_nonblocking()?))
        };
        // the rows are checked in the job, which has the stream
        let worker = PinnedVisionWorker::spawn("rexl3-nemochonk-vision", make, |_: &DevBuf| Ok(()))?;
        Ok(Self { worker, budget, dim, side })
    }
}

impl<T: Tower> ImageEncoder for Encoder<T> {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let (frames, h, w) = pre.grid;
        let grid = (h / MERGE, w / MERGE);
        let fits = |patches: usize| patches > 0 && patches % MERGE == 0 && patches / MERGE <= self.side;
        if frames != 1 || !fits(h) || !fits(w) || pre.patch_dim != PATCH_DIM || pre.patches.len() != h * w * PATCH_DIM {
            return Err(ModelError::Request(format!(
                "an image of {frames}x{h}x{w} patches of {} values, {} in all; the tower takes one of up to {} patches a side, {PATCH_DIM} \
                 values each",
                pre.patch_dim,
                pre.patches.len(),
                self.side * MERGE
            )));
        }
        let cells = grid.0 * grid.1;
        let bytes = cells * self.dim * 2;
        let permit = self.budget.acquire(bytes as u64).ok_or_else(|| no_room(&self.budget, bytes as u64))?;
        let patches = pre.patches.clone();
        let rows = self.worker.submit(move |seat, st| {
            // declared before the guard, so that a panic drains the stream before the buffer is freed
            let mut rows = DevBuf::alloc(bytes)?;
            let drain = DrainOnDrop::new(st);
            let queued = seat.tower.encode(&patches, grid, &mut rows, st);
            settle(st, queued)?;
            check_rows(&rows, &mut seat.read_back, st)?;
            drain.defuse();
            Ok(rows)
        })?;
        let features = ImageFeatures::new(grid, self.dim, ImageRows::Device(rows))
            .map_err(|e| ModelError::Request(format!("the tower's rows: {e}")))?;
        Ok(EncodedImage { tokens: cells, merged: grid, features: Arc::new(LeasedFeatures::new(features, permit)) })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A prompt with images, and the text prompt it must equal.
    pub(crate) struct Twin {
        /// The prompt with its `[IMG]` tokens, and the images' spans.
        pub ids: Vec<u32>,
        pub images: Vec<ImageSpan>,
        /// The same prompt with the token each image row stands for.
        pub text: Vec<u32>,
    }

    pub(crate) enum Part {
        Text(usize),
        Image(usize, usize),
    }

    /// The token the `i`-th image row of a prompt stands for: another one for every row (3,989 is a prime), and none of the image tokens.
    pub(crate) fn stand_in(i: usize) -> u32 {
        assert!(i < 3989, "a test's prompt has at most 3,989 image rows");
        100 + (i as u32 * 1009) % 3989
    }

    /// The rows of `embed` (BF16 `[vocab][dim]`) for `tokens`.
    pub(crate) fn rows_of(embed: &DevBuf, dim: usize, tokens: &[u32]) -> Vec<u16> {
        let mut out = vec![0u16; tokens.len() * dim];
        for (row, &t) in out.chunks_exact_mut(dim).zip(tokens) {
            embed.download_range(t as usize * dim * 2, row).unwrap();
        }
        out
    }

    impl Twin {
        /// `parts` in order; `next` gives text tokens, `embed` holds the rows of a model `dim` wide.
        pub fn new(parts: &[Part], mut next: impl FnMut(usize) -> Vec<u32>, embed: &DevBuf, dim: usize) -> Self {
            let mut twin = Twin { ids: Vec::new(), images: Vec::new(), text: Vec::new() };
            let mut used = 0;
            for part in parts {
                match *part {
                    Part::Text(n) => {
                        let t = next(n);
                        twin.ids.extend(&t);
                        twin.text.extend(&t);
                    }
                    Part::Image(rows, cols) => {
                        let tokens: Vec<u32> = (used..used + rows * cols).map(stand_in).collect();
                        used += rows * cols;
                        let start = twin.ids.len();
                        twin.ids.extend(span_ids((rows, cols)));
                        let mut t = tokens.iter();
                        twin.text.extend(span_ids((rows, cols)).map(|id| if id == IMG { *t.next().unwrap() } else { id }));
                        let held = DevBuf::from_slice(&rows_of(embed, dim, &tokens)).unwrap();
                        let features = ImageFeatures::new((rows, cols), dim, ImageRows::Device(held)).unwrap();
                        twin.images.push(ImageSpan {
                            start,
                            tokens: span_tokens((rows, cols)),
                            merged: (rows, cols),
                            features: Arc::new(features),
                            key: 1 + used as u64,
                        });
                    }
                }
            }
            twin
        }
    }

    const DIM: usize = 2;

    /// Rows whose values say which row they are.
    fn row(r: usize) -> [u8; 4] {
        (r as u32 | 0xabcd_0000).to_le_bytes()
    }

    /// A tower whose row for a cell repeats the cell's first patch, with the answers a broken one may give.
    struct Fake {
        dim: usize,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Fake {
        fn row(patches: &[u16], cell: usize, dim: usize) -> Vec<u16> {
            let first = &patches[cell * 4 * PATCH_DIM..][..PATCH_DIM];
            (0..dim).map(|i| (first[i % PATCH_DIM] & 0x3FFF).wrapping_add(cell as u16)).collect()
        }
    }

    impl Tower for Fake {
        fn encode(&mut self, patches: &[u16], grid: (usize, usize), out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut rows: Vec<u16> = (0..grid.0 * grid.1).flat_map(|c| Self::row(patches, c, self.dim)).collect();
            match grid {
                (1, 1) => rows[3] = 0x7F80,
                (1, 2) => return Err(ModelError::Request("the tower failed".into())),
                (1, 3) => panic!("a bug in the tower"),
                _ => {}
            }
            let mut stage = gb_cuda::rt::HostStage::new();
            stage.upload(out, &rows, st)?;
            Ok(stage.sync(st)?)
        }
    }

    /// The encoder's whole path over a stand-in tower: the picture's own patches reach the tower, its rows reach the splice, and an image
    /// that fails (a number that is not finite, an error, a panic, no memory left, a picture the tower can not take) fails alone and gives
    /// its memory back.
    #[test]
    fn the_encoder_hands_on_the_towers_rows_and_an_image_that_fails_fails_alone() {
        use gb_vision::preprocessor::ImagePreprocessor;
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let dim = 64;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let budget = FeatureBudget::new((12 * dim * 2 + 7) as u64);
        let mut e = Encoder::new(Fake { dim, calls: calls.clone() }, budget.clone(), dim, 5).unwrap();
        let pp = gb_vision::pixtral::Pixtral::new(140, 30).unwrap();
        assert_eq!(pp.side_cells(), 5);
        let picture = |rows: usize, cols: usize| {
            let (width, height) = (cols * 28, rows * 28);
            let data = (0..width * height * 3).map(|i| (i * 31 % 251) as u8).collect();
            pp.preprocess(&gb_vision::Rgb { width, height, data }).unwrap()
        };
        let good = picture(3, 4);
        let got = e.encode(&good).unwrap();
        assert_eq!((got.tokens, got.merged, budget.free()), (12, (3, 4), 7));
        let f = crate::serve::feature_ref::<ImageFeatures>(got.features.as_ref()).expect("the splice finds the rows");
        let want: Vec<u8> = (0..12).flat_map(|c| Fake::row(&good.patches, c, dim)).flat_map(u16::to_le_bytes).collect();
        assert_eq!((f.grid(), f.read(0, 12).unwrap()), ((3, 4), want));
        // no memory is left while the rows are held, and the tower is not asked
        let before = calls.load(std::sync::atomic::Ordering::SeqCst);
        assert!(matches!(e.encode(&picture(2, 2)), Err(ModelError::Busy(why)) if why.contains("retry shortly")));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before);
        drop(got);
        assert_eq!(budget.free(), budget.total());
        for (cols, says) in [(1, "non-finite"), (2, "the tower failed"), (3, "panicked")] {
            let why = e.encode(&picture(1, cols)).err().unwrap().to_string();
            assert!(why.contains(says), "{why}");
            assert_eq!(budget.free(), budget.total());
        }
        // what the preprocessing never makes: more cells than the tower holds, two frames, half a cell, missing values
        let bend = |f: fn(&mut gb_vision::Preprocessed)| {
            let mut p = picture(2, 2);
            f(&mut p);
            p
        };
        let before = calls.load(std::sync::atomic::Ordering::SeqCst);
        for p in [
            bend(|p| (p.grid, p.patches) = ((1, 12, 2), vec![0; 24 * PATCH_DIM])),
            bend(|p| (p.grid, p.patches) = ((2, 2, 2), vec![0; 8 * PATCH_DIM])),
            bend(|p| (p.grid, p.patches) = ((1, 3, 4), vec![0; 12 * PATCH_DIM])),
            bend(|p| p.patches.truncate(100)),
            bend(|p| p.patch_dim = 1176),
        ] {
            assert!(e.encode(&p).err().unwrap().to_string().contains("the tower takes one of up to 10 patches a side"));
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before);
        assert_eq!(e.encode(&good).unwrap().tokens, 12, "the encoder still serves");
    }

    /// The rows of a large image are read back in pieces: a value that is not finite is found in each of them, at its own place.
    #[test]
    fn a_value_that_is_not_finite_is_found_anywhere_in_the_rows() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let st = Stream::new_nonblocking().unwrap();
        let mut read_back = DevBuf::view(&Arc::new(Block::alloc_mapped_host(READ_BACK).unwrap()), 0, READ_BACK);
        let (piece, n) = (READ_BACK / 2, READ_BACK / 2 * 2 + 1234);
        let good: Vec<u16> = (0..n).map(|i| (i % 0x7F80) as u16).collect();
        check_rows(&DevBuf::from_slice(&good).unwrap(), &mut read_back, &st).unwrap();
        for (at, value) in [(0, 0x7F80), (piece - 1, 0xFF80), (piece, 0x7FC0), (2 * piece, 0x7F81), (n - 1, 0xFFFF)] {
            let mut bad = good.clone();
            bad[at] = value;
            let e = check_rows(&DevBuf::from_slice(&bad).unwrap(), &mut read_back, &st).unwrap_err().to_string();
            assert!(e.contains("produced 1 non-finite") && e.contains(&format!("the first at element {at})")), "{at}: {e}");
        }
    }

    /// Captures graphs, on a stream that orders with the default stream as the engine's does, while `e` encodes `pictures` in turn and other
    /// threads drop their rows, until there were at least `captures` and `images` of them. A spoiled capture, a wrong replay, a failed
    /// image or `seconds` gone by fails the test.
    fn encode_beside_captures<T: Tower>(
        mut e: Encoder<T>,
        pictures: &[gb_vision::Preprocessed],
        (captures, images): (usize, usize),
        seconds: u64,
    ) {
        use gb_cuda::graph::Graph;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let (done, encoded, freed) = (AtomicBool::new(false), AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            // the server's threads: rows go when a request ends or the cache of encoded images gives them up, on whichever thread that is
            let (freed, mut drops) = (&freed, Vec::new());
            for late in [0, 7] {
                let (tx, rx) = std::sync::mpsc::sync_channel::<EncodedImage>(2);
                s.spawn(move || {
                    for image in rx {
                        std::thread::sleep(std::time::Duration::from_millis(late));
                        drop(image);
                        freed.fetch_add(1, Ordering::SeqCst);
                    }
                });
                drops.push(tx);
            }
            let (done, encoded) = (&done, &encoded);
            let encoding = s.spawn(move || {
                for (i, picture) in pictures.iter().cycle().enumerate() {
                    if done.load(Ordering::SeqCst) {
                        break;
                    }
                    drops[i % 2].send(e.encode(picture).unwrap()).unwrap();
                    encoded.fetch_add(1, Ordering::SeqCst);
                }
            });
            let st = Stream::new().unwrap();
            let mut b = DevBuf::alloc(4096).unwrap();
            let mut captured = 0;
            let started = std::time::Instant::now();
            let refused = loop {
                let fill = |v: i32| b.memset_range_async(0, 4096, v as u8, &st);
                let replayed = Graph::capture(&st, || (0..=200).try_for_each(fill)).map_err(|e| e.to_string());
                match replayed.and_then(|g| g.launch(&st).and_then(|_| st.sync()).map_err(|e| e.to_string())) {
                    Err(e) => break Some(e),
                    Ok(()) => captured += 1,
                }
                if captured >= captures && encoded.load(Ordering::SeqCst) >= images {
                    break None;
                }
                if started.elapsed().as_secs() > seconds || encoding.is_finished() {
                    break Some(format!("the images stopped, or {seconds} s went by"));
                }
            };
            // whatever happened: the other threads end on it
            done.store(true, Ordering::SeqCst);
            encoding.join().expect("no image fails");
            assert_eq!(refused, None, "after {captured} captures and {encoded:?} images");
            assert_eq!(b.to_vec::<u8>().unwrap(), [200u8; 4096]);
            eprintln!("{captured} captures beside {encoded:?} images in {:.1} s", started.elapsed().as_secs_f64());
        });
        assert!(freed.load(Ordering::SeqCst) >= images, "every image's rows were dropped by another thread");
    }

    fn plain(side: usize) -> gb_vision::Preprocessed {
        use gb_vision::preprocessor::ImagePreprocessor;
        let pp = gb_vision::pixtral::Pixtral::new(1540, 4096).unwrap();
        pp.preprocess(&gb_vision::Rgb { width: side, height: side, data: vec![90; side * side * 3] }).unwrap()
    }

    /// The engine captures its graphs while the encoder works: no capture is spoiled and no image fails.
    #[test]
    fn images_are_encoded_while_the_engine_captures_graphs() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let tower = Fake { dim: 64, calls: Default::default() };
        let e = Encoder::new(tower, FeatureBudget::new(1 << 24), 64, 20).unwrap();
        encode_beside_captures(e, &[plain(560)], (3000, 1000), 60);
    }

    /// The same with the tower of the pack `REXL3_NCK_VISION_NANO` names, on the largest image and smaller ones in turn.
    #[test]
    fn a_real_tower_encodes_while_the_engine_captures_graphs() {
        use super::super::engine::ImageTerms;
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let Some(dir) = std::env::var_os("REXL3_NCK_VISION_NANO").map(std::path::PathBuf::from) else {
            eprintln!("REXL3_NCK_VISION_NANO is not set: not run");
            return;
        };
        let cfg = super::super::config::NemoChonkConfig::from_dir(&dir).unwrap();
        let pack = crate::pack::Pack::open(&dir).unwrap();
        let mut o = crate::serve::ServeOptions::new(dir);
        o.vision = Some(Default::default());
        let terms = ImageTerms::of(&cfg, &o).unwrap();
        let tower = terms.load(&pack, &cfg, &o).unwrap().expect("the pack has a tower");
        let e = Encoder::new(tower, FeatureBudget::new(2 * terms.rows(1)), cfg.geom.dim, 55).unwrap();
        encode_beside_captures(e, &[1540, 28, 560, 56, 1120, 112].map(plain), (3000, 60), 240);
    }

    fn host(grid: (usize, usize), first: usize, n: usize) -> ImageFeatures {
        let rows = (first..first + n).flat_map(row).collect();
        ImageFeatures::new(grid, DIM, ImageRows::Host { first, rows }).unwrap()
    }

    fn span(start: usize, grid: (usize, usize)) -> ImageSpan {
        ImageSpan { start, tokens: span_tokens(grid), merged: grid, features: Arc::new(host(grid, 0, grid.0 * grid.1)), key: 1 }
    }

    #[test]
    fn a_span_is_rows_of_cells_with_a_break_each_and_an_end() {
        assert_eq!(span_ids((2, 3)).collect::<Vec<_>>(), [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END]);
        assert_eq!(span_ids((1, 1)).collect::<Vec<_>>(), [IMG, IMG_END]);
        for grid in [(1, 1), (1, 55), (55, 1), (55, 55), (3, 2)] {
            assert_eq!(span_ids(grid).count(), span_tokens(grid));
        }
        assert_eq!(span_tokens((55, 55)), 3080);
    }

    /// Every slice of an image, for many shapes: the runs name exactly the cells of the slice, each once, at its place.
    #[test]
    fn image_runs_are_the_slices_cells() {
        for grid in [(1, 1), (1, 5), (5, 1), (2, 2), (3, 4), (4, 3)] {
            let (rows, cols) = grid;
            let (start, len) = (3, 3 + span_tokens(grid) + 2);
            // the image row each prompt position takes
            let cell = |p: usize| {
                let at = p.checked_sub(start).filter(|&s| s < rows * (cols + 1))?;
                (at % (cols + 1) < cols).then_some(at / (cols + 1) * cols + at % (cols + 1))
            };
            for done in 0..len {
                for end in done + 1..=len {
                    let runs = image_runs(start, grid, done, end);
                    assert!(runs.len() <= 3, "{grid:?} {done}..{end}: {runs:?}");
                    let mut got = vec![None; end - done];
                    for r in &runs {
                        assert!(r.width > 0 && r.lines > 0, "{runs:?}");
                        for l in 0..r.lines {
                            for c in 0..r.width {
                                let to = &mut got[r.at + l * (cols + 1) + c];
                                assert_eq!(*to, None, "{grid:?} {done}..{end}: a position filled twice");
                                *to = Some(r.from + l * cols + c);
                            }
                        }
                    }
                    let want: Vec<_> = (done..end).map(cell).collect();
                    assert_eq!(got, want, "{grid:?} {done}..{end}");
                }
            }
        }
    }

    #[test]
    fn a_slice_ends_at_its_rows_the_prompt_or_the_first_cut_inside() {
        assert_eq!(slice_end(0, 100, 40, &[]), 40);
        assert_eq!(slice_end(80, 100, 40, &[]), 100);
        assert_eq!(slice_end(0, 100, 40, &[40, 41]), 40);
        assert_eq!(slice_end(0, 100, 40, &[7, 9]), 7);
        assert_eq!(slice_end(7, 100, 40, &[7, 9]), 9);
        assert_eq!(slice_end(9, 100, 40, &[7, 9, 50]), 49);
    }

    fn prompt(images: &[(usize, (usize, usize))], len: usize) -> Vec<u32> {
        let mut p = vec![500; len];
        for &(start, grid) in images {
            for (d, t) in p[start..].iter_mut().zip(span_ids(grid)) {
                *d = t;
            }
        }
        p
    }

    #[test]
    fn spans_that_do_not_fit_their_prompt_are_refused_whatever_the_slice() {
        let at = [(2, (2, 3)), (10, (1, 2))];
        let p = prompt(&at, 20);
        let good = || vec![span(2, (2, 3)), span(10, (1, 2))];
        // the slice does not matter for the checks: 14..20 holds no cell
        let parts = |p: &[u32], im: &[ImageSpan]| image_parts(p, im, DIM, 14, 20).map(|v| v.len()).map_err(|e| e.to_string());
        assert_eq!(parts(&p, &good()), Ok(0));
        assert_eq!(image_parts(&p, &good(), DIM, 0, 20).unwrap().len(), 2);
        assert_eq!(image_parts(&p, &good(), DIM, 0, 10).unwrap().len(), 1);
        let refused = |edit: &dyn Fn(&mut Vec<u32>, &mut Vec<ImageSpan>), why: &str| {
            let (mut p, mut im) = (p.clone(), good());
            edit(&mut p, &mut im);
            let e = parts(&p, &im).expect_err(why);
            assert!(e.contains(why), "{e}: expected {why:?}");
        };
        refused(&|_, im| im[0].features = Arc::new(5u32), "carries no rows");
        refused(&|_, im| im[0].merged = (3, 2), "its rows are 2x3 cells");
        refused(&|_, im| im[0].tokens = 6, "in 6 tokens");
        refused(&|_, im| im.swap(0, 1), "the one before it ends at 13");
        refused(&|p, _| p.truncate(12), "of a prompt of 12");
        refused(&|_, im| im[1].start = usize::MAX, "of a prompt of 20");
        refused(&|p, _| p[5] = IMG, "at 5 is not the one");
        refused(&|p, _| p[9] = IMG_BREAK, "at 9 is not the one");
        refused(&|p, _| p[3] = 500, "at 3 is not the one");
        let wide = image_parts(&p, &good(), DIM + 1, 0, 20).err().unwrap().to_string();
        assert!(wide.contains("the model is 3 wide"), "{wide}");
    }

    #[test]
    fn rows_that_are_not_whole_or_not_the_grids_are_refused() {
        let new = |first, n: usize| ImageFeatures::new((2, 3), DIM, ImageRows::Host { first, rows: vec![0; n] });
        assert!(new(0, 24).is_ok() && new(4, 8).is_ok() && new(6, 0).is_ok());
        for (first, n) in [(0, 28), (5, 8), (0, 22), (0, 23), (7, 0)] {
            assert!(new(first, n).is_err(), "{first} {n}");
        }
        assert!(ImageFeatures::new((0, 3), DIM, ImageRows::Host { first: 0, rows: vec![] }).is_err());
    }

    /// What rank 0 sends for a slice is what a follower needs for it: the same runs, and the rows they name.
    #[test]
    fn a_follower_gets_the_rows_of_its_slice_and_no_others() {
        let at = [(2, (3, 3)), (14, (2, 2)), (22, (1, 4))];
        let p = prompt(&at, 30);
        let images: Vec<ImageSpan> = at.iter().map(|&(s, g)| span(s, g)).collect();
        for done in 0..p.len() {
            for end in done + 1..=p.len() {
                let whole = image_parts(&p, &images, DIM, done, end).unwrap();
                let sent = slice_images(&p, &images, DIM, done, end).unwrap();
                assert_eq!(sent.len(), whole.len());
                let spans: Vec<ImageSpan> = sent.iter().cloned().map(|s| s.span(DIM).unwrap()).collect();
                let theirs = image_parts(&p, &spans, DIM, done, end).unwrap();
                for ((w, t), s) in whole.iter().zip(&theirs).zip(&sent) {
                    assert_eq!(w.runs, t.runs);
                    let cells: usize = w.runs.iter().map(|r| r.width * r.lines).sum();
                    assert_eq!(s.rows.len(), cells * DIM * 2, "{done}..{end}: only the slice's rows travel");
                    let ImageRows::Host { first, rows } = t.features.rows() else { panic!("host rows") };
                    for r in &t.runs {
                        for l in 0..r.lines {
                            let from = r.from + l * t.features.grid().1;
                            for c in from..from + r.width {
                                assert_eq!(rows[(c - first) * DIM * 2..][..DIM * 2], row(c));
                            }
                        }
                    }
                }
                // a follower that was sent another slice's rows says so
                if end < p.len() && slice_images(&p, &images, DIM, done, end + 1).unwrap() != sent {
                    let e = image_parts(&p, &spans, DIM, done, end + 1).map(|v| v.len());
                    assert!(e.is_err() || e.unwrap() < image_parts(&p, &images, DIM, done, end + 1).unwrap().len());
                }
            }
        }
    }

    #[test]
    fn a_prompt_is_run_slice_by_slice_to_its_row() {
        let mut seen = Vec::new();
        let row = prefill_by_slices(|done| {
            seen.push(done);
            let row = (done == 20).then(|| RowOutput { ids: vec![3], values: vec![1.0] });
            PrefillStep { done: done + 10, row }
        });
        assert_eq!((seen, row.ids), (vec![0, 10, 20], vec![3]));
    }
}
