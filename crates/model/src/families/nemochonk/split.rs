//! Where the forward can be cut between the ranks of a tensor-parallel group, and what one rank holds ([`Share`]).
//!
//! **What is cut.** Only outputs, never inputs: a rank runs a slice of a linear's output columns (or whole heads of a kernel that
//! works head by head) on rows every rank holds whole, and the ranks' slices are put side by side before anything reads across
//! them. Streams, norms, the router, the indexer, the caches and the picks are whole on every rank.
//!
//! | work | a rank runs | put together at |
//! |---|---|---|
//! | Gated DeltaProduct `wq`, `wk`, `wv`, `wo_gate`, decay, beta, convolution, state, output norm | its heads | [`Columns::GdpOut`], before `wo` |
//! | sparse attention `wq` and the attention itself (the whole K/V and index caches) | its heads | [`Columns::AttnOut`], before `wo` |
//! | dense feed-forward `w1` and its activation | its hidden columns | [`Columns::DenseHidden`], before `w2` |
//! | dense feed-forward `w2` | its output columns | [`Columns::DenseOut`] |
//! | routed experts | the pairs of the experts it owns | [`Gather::routed`], which also combines them |
//! | shared expert `w2` (`w1` is whole) | its output columns | [`Gather::routed`], in the same message |
//! | head | its vocabulary rows | [`Gather::logits`] |
//!
//! **One rank** ([`OneRank`]) holds everything: every width below is the whole one, the producing kernel writes the whole row, and
//! every hook returns without queueing anything, so the launches are those of a forward without this module.
//!
//! **A slice keeps its bits only under its parent's reduction plan** (some slices would pick another split of the sum by
//! themselves), so a linear that can be cut is a [`Linear`], which runs a cut with the plan of the matrix it came from.

use super::config::{GdpShape, NemoChonkConfig, STREAMS};
use super::forward::{shape, MAX_ROWS, R};
use gb_cuda::exl3_big::PROMPT_BAND;
use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::exl3_split::PlannedExl3;
use gb_cuda::nck_geom::Geom;
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// Columns of an EXL3 tile group: every column cut falls on one.
pub const TILE: usize = 128;

/// What one rank of `ranks` holds of a model of geometry `geom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    /// The whole model's sizes.
    pub geom: Geom,
    pub gdp: GdpShape,
    /// Width of one attention head, and experts of a layer.
    head_dim: usize,
    experts: usize,
    pub rank: usize,
    pub ranks: usize,
}

impl Share {
    /// Everything: a forward on one node.
    pub fn whole(cfg: &NemoChonkConfig) -> Self {
        let geom = Geom { dense_hidden: cfg.dense_hidden, ..cfg.geom };
        Self { geom, gdp: cfg.gdp, head_dim: cfg.dsa.head_dim, experts: cfg.moe.experts, rank: 0, ranks: 1 }
    }

    /// Rank `rank` of `ranks`. Every cut must fall on whole tiles with equal parts, so the rank counts a geometry can be cut
    /// for are few; another is refused by the width that does not divide.
    pub fn of(cfg: &NemoChonkConfig, rank: usize, ranks: usize) -> Result<Self, String> {
        let s = Self { rank, ranks, ..Self::whole(cfg) };
        if ranks == 0 || rank >= ranks {
            return Err(format!("rank {rank} of {ranks}"));
        }
        for (what, n, unit) in [
            // two heads of 64 values fill a tile of the output gate
            ("the Gated DeltaProduct heads", s.geom.gdp_heads, TILE / s.gdp.value_dim),
            ("the attention heads", s.geom.attn_heads, 1),
            ("the dense hidden width", s.geom.dense_hidden, TILE),
            ("the stream width", s.geom.dim, TILE),
            ("the experts", s.experts, 1),
        ] {
            if n % (unit * ranks) != 0 {
                return Err(format!("{what} ({n}) do not divide into {ranks} equal parts of whole units of {unit}"));
            }
        }
        Ok(s)
    }

    /// Whether this is a share of `cfg`'s model.
    pub fn is_of(&self, cfg: &NemoChonkConfig) -> bool {
        *self == Self { rank: self.rank, ranks: self.ranks, ..Self::whole(cfg) }
    }

    pub fn is_whole(&self) -> bool {
        self.ranks == 1
    }

    /// This rank's part of `n` equal units.
    fn part(&self, n: usize) -> Range<usize> {
        n * self.rank / self.ranks..n * (self.rank + 1) / self.ranks
    }

    /// This rank's Gated DeltaProduct heads.
    pub fn gdp_heads(&self) -> Range<usize> {
        self.part(self.geom.gdp_heads)
    }
    /// This rank's attention heads.
    pub fn attn_heads(&self) -> Range<usize> {
        self.part(self.geom.attn_heads)
    }
    /// The experts this rank runs.
    pub fn experts(&self) -> Range<usize> {
        self.part(self.experts)
    }
    /// This rank's hidden columns of the dense feed-forward.
    pub fn dense_hidden(&self) -> Range<usize> {
        self.part(self.geom.dense_hidden)
    }
    /// This rank's output columns of a feed-forward (the dense `w2`, the shared expert's `w2`).
    pub fn ffn_out(&self) -> Range<usize> {
        self.part(self.geom.dim)
    }
    /// This rank's rows of a head over `vocab` tokens (whole tiles of it).
    pub fn head(&self, vocab: usize) -> Range<usize> {
        let t = self.part(vocab / TILE);
        t.start * TILE..t.end * TILE
    }

    /// The columns this rank writes at `at`, of [`Share::whole_width`].
    pub fn columns(&self, at: Columns) -> Range<usize> {
        let by = |r: Range<usize>, w: usize| r.start * w..r.end * w;
        match at {
            Columns::GdpOut => by(self.gdp_heads(), self.gdp.value_dim),
            Columns::AttnOut => by(self.attn_heads(), self.head_dim),
            Columns::DenseHidden => self.dense_hidden(),
            Columns::DenseOut => self.ffn_out(),
        }
    }
    /// The width of a row once every rank's columns are in it.
    pub fn whole_width(&self, at: Columns) -> usize {
        match at {
            Columns::GdpOut => self.geom.gdp_heads * self.gdp.value_dim,
            Columns::AttnOut => self.geom.attn_heads * self.head_dim,
            Columns::DenseHidden => self.geom.dense_hidden,
            Columns::DenseOut => self.geom.dim,
        }
    }

    // Widths of this rank's Gated DeltaProduct, in values a row.
    pub fn q_dim(&self) -> usize {
        self.gdp_heads().len() * self.gdp.key_dim
    }
    pub fn k_dim(&self) -> usize {
        self.q_dim() * self.gdp.updates
    }
    pub fn v_dim(&self) -> usize {
        self.gdp_heads().len() * self.gdp.updates * self.gdp.value_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }
    pub fn gdp_out(&self) -> usize {
        self.columns(Columns::GdpOut).len()
    }
    /// Values of one sequence's state matrices in one layer (fp32).
    pub fn state_elems(&self) -> usize {
        self.gdp_heads().len() * self.gdp.value_dim * self.gdp.key_dim
    }
    /// Values of one sequence's convolution history in one layer (BF16).
    pub fn history_elems(&self) -> usize {
        self.conv_dim() * (self.gdp.conv_taps - 1)
    }
    /// Width of this rank's attention queries and outputs.
    pub fn attn_q(&self) -> usize {
        self.columns(Columns::AttnOut).len()
    }
    /// Values of a row's streams.
    pub fn row_elems(&self) -> usize {
        STREAMS * self.geom.dim
    }
}

/// A row whose columns the ranks computed in parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Columns {
    /// The Gated DeltaProduct mixer's gated and normed output (BF16), which `wo` reads.
    GdpOut,
    /// The attention's output (BF16), which `wo` reads.
    AttnOut,
    /// The dense feed-forward's activated hidden row (BF16), which `w2` reads.
    DenseHidden,
    /// The dense feed-forward's output (BF16).
    DenseOut,
}

/// What [`Gather::routed`] reads: a call's routing, the same on every rank, and this rank's expert outputs.
pub struct Routed<'a> {
    /// i32 `[rows][top]`
    pub pick: &'a DevBuf,
    /// fp32 `[rows][top]`
    pub weights: &'a DevBuf,
    /// fp32 `[rows][top][latent]`: the outputs of the pairs whose expert this rank holds. The others are not read.
    pub pairs: &'a DevBuf,
    /// The combined latent row's norm weight, fp32 `[latent]`, and its epsilon.
    pub norm: &'a DevBuf,
    pub eps: f32,
}

/// The exchanges of a rank with its peers. A hook queues device work on `st` and returns (no wait, no allocation, no host copy: a
/// graph captures it), except that [`Gather::routed`] waits once in a call of more than [`MAX_ROWS`] rows, which no graph holds.
/// Every rank calls the same hooks in the same order with the same `rows`.
pub trait Gather: Send + Sync {
    /// What this rank holds. Fixed for the forward's life.
    fn share(&self) -> &Share;

    /// On entry `buf` holds this rank's columns packed: BF16 `[rows][share.columns(at).len()]`. On return it holds the whole
    /// rows, BF16 `[rows][share.whole_width(at)]`, the bits each column's rank wrote. `buf` has room for the whole rows.
    fn columns(&self, st: &Stream, at: Columns, buf: &mut DevBuf, rows: usize) -> R<()>;

    /// The one exchange of an MoE block, with the weighted combine and its norm: on return `zn` holds the rows BF16
    /// `[rows][latent]`, the bits of [`gb_cuda::nmc_ffn::combine_norm_for`] over every pair. `shared`: the shared expert's output, on
    /// entry this rank's columns packed (BF16 `[rows][share.ffn_out().len()]`), on return whole (BF16 `[rows][dim]`). `None` (on every
    /// rank alike): the caller exchanges it by itself, and `zn` is the only output. One rank has nothing to exchange and refuses.
    fn routed(&self, st: &Stream, r: Routed<'_>, zn: &mut DevBuf, shared: Option<&mut DevBuf>, rows: usize) -> R<()>;

    /// On entry `logits` holds this rank's vocabulary rows packed, fp32 `[rows][share.head(vocab).len()]`; on return whole, fp32
    /// `[rows][vocab]`. `logits` has room for the whole rows.
    fn logits(&self, st: &Stream, logits: &mut DevBuf, rows: usize, vocab: usize) -> R<()>;

    /// The rows this rank scores of a piece of `rows` attention rows whose indexer reads up to `keys` keys, when the ranks share
    /// the scan; `None`: every rank scores them all. The ranges of the ranks are disjoint and cover the piece, and every rank
    /// decides alike, because both arguments are the piece's.
    fn scan(&self, rows: usize, keys: usize) -> Option<Range<usize>>;

    /// The exchange of a shared scan: on entry `idx` (i32 `[rows][2048]`) and `count` (i32 `[rows]`) hold the rows `own` that
    /// [`Gather::scan`] gave this rank, on return every row, the bytes the rank that scored it wrote.
    fn selection(&self, st: &Stream, own: Range<usize>, idx: &mut DevBuf, count: &mut DevBuf, rows: usize) -> R<()>;
}

/// The whole model on one node: every hook returns at once.
pub struct OneRank(Share);

impl OneRank {
    pub fn new(cfg: &NemoChonkConfig) -> Self {
        Self(Share::whole(cfg))
    }
}

impl Gather for OneRank {
    fn share(&self) -> &Share {
        &self.0
    }
    fn columns(&self, _: &Stream, _: Columns, _: &mut DevBuf, _: usize) -> R<()> {
        Ok(())
    }
    fn routed(&self, _: &Stream, _: Routed<'_>, _: &mut DevBuf, _: Option<&mut DevBuf>, _: usize) -> R<()> {
        shape("one rank has no peer to exchange experts with".into())
    }
    fn logits(&self, _: &Stream, _: &mut DevBuf, _: usize, _: usize) -> R<()> {
        Ok(())
    }
    fn scan(&self, _: usize, _: usize) -> Option<Range<usize>> {
        None
    }
    fn selection(&self, _: &Stream, _: Range<usize>, _: &mut DevBuf, _: &mut DevBuf, _: usize) -> R<()> {
        shape("one rank has no peer to share an indexer scan with".into())
    }
}

/// The faster ways through a prompt call. None changes a bit, so equal output does not show that one ran: the log says so, once a path
/// and process.
#[derive(Clone, Copy, Debug)]
pub enum Path {
    /// A large-row linear in bands of strips.
    Banded,
    /// Sixteen query heads a block of the attention.
    Heads16,
    /// An indexer scan the ranks shared.
    SharedScan,
}

static LOGGED: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];

#[cfg(test)]
thread_local! { static TAKEN: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) }; }

impl Path {
    /// Notes a use, by a call of `rows` rows.
    pub fn taken(self, rows: usize) {
        if !LOGGED[self as usize].swap(true, Ordering::Relaxed) {
            eprintln!("rexl3 event=nemochonk_path path={self:?} first_rows={rows}");
        }
        #[cfg(test)]
        TAKEN.with(|t| {
            let mut n = t.get();
            n[self as usize] += 1;
            t.set(n);
        });
    }

    /// The uses this thread noted so far: banded linears, attention pieces of sixteen heads a block, shared scans.
    #[cfg(test)]
    pub fn uses() -> [usize; 3] {
        TAKEN.with(|t| t.get())
    }
}

/// A quantized linear of the model: the whole matrix, or a rank's output columns of it run with the whole matrix's plan.
pub struct Linear {
    pub k: usize,
    /// Output columns held here.
    pub n: usize,
    held: Held,
}

enum Held {
    Whole(Exl3Weights),
    Cut(PlannedExl3),
}

impl From<Exl3Weights> for Linear {
    fn from(w: Exl3Weights) -> Self {
        Self { k: w.k, n: w.n, held: Held::Whole(w) }
    }
}

impl From<PlannedExl3> for Linear {
    fn from(p: PlannedExl3) -> Self {
        Self { k: p.w.k, n: p.w.n, held: Held::Cut(p) }
    }
}

impl Linear {
    /// The matrix's buffers and width, for accounting. Never run a cut through it: its columns' bits depend on the parent's plan.
    pub fn weights(&self) -> &Exl3Weights {
        match &self.held {
            Held::Whole(w) => w,
            Held::Cut(p) => &p.w,
        }
    }

    /// Workspace of a call of up to `rows` rows (more than [`MAX_ROWS`] are run by the large-row kernel).
    pub fn workspace_bytes(&self, rows: usize) -> usize {
        let decode = match &self.held {
            Held::Whole(w) => w.workspace_bytes(rows.min(MAX_ROWS)),
            Held::Cut(p) => p.workspace_bytes(rows.min(MAX_ROWS)),
        };
        if rows <= MAX_ROWS || self.weights().k2 % 2 != 0 {
            return decode;
        }
        decode.max(match &self.held {
            Held::Whole(w) => w.big_workspace_bytes(rows),
            Held::Cut(p) => p.big_workspace_bytes(rows),
        })
    }

    /// `y = self(x)` for up to [`MAX_ROWS`] rows; a row's bits do not depend on the others.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &DevBuf,
        y: &mut DevBuf,
        rows: usize,
        x_dtype: Dtype,
        y_dtype: Dtype,
        ws: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        match &self.held {
            Held::Whole(w) => w.forward_any(x, y, rows, x_dtype, y_dtype, ws, st),
            Held::Cut(p) => p.forward(x, y, rows, x_dtype, y_dtype, ws, st),
        }
    }

    /// `y = self(x)`, BF16 in and out, for any row count, each row's bits those of [`Linear::forward`]. `geom`: the model's, which
    /// chooses only the order of a prompt call's blocks: the 422B model's linears read an input that leaves the cache.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, geom: Geom, st: &Stream, x: &DevBuf, y: &mut DevBuf, ws: &mut DevBuf, rows: usize) -> R<()> {
        let b = Dtype::BF16;
        if rows <= MAX_ROWS {
            return Ok(self.forward(x, y, rows, b, b, ws, st)?);
        }
        // a prompt call: the large-row kernel, each row's bits those of the decode kernel (`gb_cuda::exl3_big`); a half-integer
        // width has none, so it runs the decode kernel a piece of MAX_ROWS rows at a time
        if self.weights().k2 % 2 == 0 {
            if geom == Geom::FLASH {
                Path::Banded.taken(rows);
                return Ok(match &self.held {
                    Held::Whole(w) => w.forward_big_banded(x, y, rows, b, b, PROMPT_BAND, ws, st)?,
                    Held::Cut(p) => p.forward_big_banded(x, y, rows, b, b, PROMPT_BAND, ws, st)?,
                });
            }
            return Ok(match &self.held {
                Held::Whole(w) => w.forward_big(x, y, rows, b, b, ws, st)?,
                Held::Cut(p) => p.forward_big(x, y, rows, b, b, ws, st)?,
            });
        }
        for at in (0..rows).step_by(MAX_ROWS) {
            let n = MAX_ROWS.min(rows - at);
            let xs = x.slice(at * self.k * 2, n * self.k * 2);
            let mut ys = y.slice(at * self.n * 2, n * self.n * 2);
            self.forward(&xs, &mut ys, n, b, b, ws, st)?;
        }
        Ok(())
    }

    /// Refuses a linear that is not `k -> n`.
    pub fn check(&self, what: &str, k: usize, n: usize) -> R<()> {
        if self.k != k || self.n != n {
            return shape(format!("{what} is {} -> {}, expected {k} -> {n}", self.k, self.n));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{flash, real};
    use super::*;

    #[test]
    fn one_rank_holds_the_whole_model() {
        for cfg in [real(), flash()] {
            let s = Share::whole(&cfg);
            assert_eq!(Share::of(&cfg, 0, 1).unwrap(), s);
            assert!(s.is_whole());
            assert_eq!((s.conv_dim(), s.state_elems()), (cfg.gdp.conv_channels(), cfg.gdp.state_elems()));
            assert_eq!(s.head(262_144), 0..262_144);
            for at in [Columns::GdpOut, Columns::AttnOut, Columns::DenseHidden, Columns::DenseOut] {
                assert_eq!(s.columns(at), 0..s.whole_width(at));
            }
        }
    }

    #[test]
    fn two_ranks_of_flash_by_hand() {
        let cfg = flash();
        let (a, b) = (Share::of(&cfg, 0, 2).unwrap(), Share::of(&cfg, 1, 2).unwrap());
        assert_eq!((a.gdp_heads(), b.gdp_heads()), (0..20, 20..40));
        assert_eq!((b.q_dim(), b.k_dim(), b.v_dim(), b.gdp_out(), b.conv_dim()), (2560, 7680, 3840, 1280, 14_080));
        assert_eq!((b.state_elems(), b.history_elems()), (163_840, 42_240));
        assert_eq!((b.attn_heads(), b.attn_q(), b.experts()), (16..32, 4096, 256..512));
        assert_eq!((b.columns(Columns::DenseHidden), b.ffn_out()), (11_264..22_528, 2816..5632));
        assert_eq!(b.head(262_144), 131_072..262_144);
        // every cut of a linear's columns falls on a tile
        for n in [a.q_dim(), a.k_dim(), a.v_dim(), a.gdp_out(), a.attn_q(), a.dense_hidden().end, a.ffn_out().end] {
            assert_eq!(n % TILE, 0, "{n}");
        }
        let e = Share::of(&cfg, 0, 3).unwrap_err();
        assert!(e.contains("Gated DeltaProduct heads (40)"), "{e}");
        assert!(Share::of(&cfg, 2, 2).is_err());
    }
}
