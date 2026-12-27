//! The exchanges of one rank of a two-rank NemoChonk group: [`Gather`] over a [`TpComm`].
//!
//! * **Columns and logits**: the rank's packed half is swapped with the peer's as bytes, and both are placed at their columns. No
//!   arithmetic touches a value, so the rows are the single-node ones byte for byte in any element type, at a quarter of the bytes
//!   of a BF16 array widened to fp32 and summed.
//! * **The routed experts' pairs**: the combine reads of a (row, pick) output only its product with the pick's weight, rounded to
//!   BF16 ([`gb_cuda::nck_pairs`]). The rank that holds the expert computes that product, the products are swapped as bytes, and both
//!   ranks then combine all ten of a row in the pick order. A call of at most [`MAX_ROWS`] rows sends a place for every pair, so its
//!   sizes are fixed and a graph may hold it; a longer one reads the picks and sends only the pairs a rank computed. The shared
//!   expert's columns follow in the same message.
//! * **The indexer's scan** of a prompt piece ([`Gather::scan`]): the selection of a row is a function of the row and the keys, and both
//!   ranks hold every key, so each scores half of the rows and the finished selections are swapped as bytes, in place.
//!
//! Both ranks issue every call in the same order, and each knows both sizes: from the row count, where the two halves are equal
//! ([`Share::of`] refuses a geometry where they are not), or from the picks, which are the same on both. Only an expert exchange of more
//! than [`MAX_ROWS`] rows waits for the host, so a CUDA graph may capture any shorter call when the communicator allows
//! ([`Arms::capturable`]).
//!
//! **One caller at a time.** The staging is shared by every call of the rank, so the trunk and the drafter may share an [`Arms`] only
//! because the backend never has both of their streams in flight.

use super::config::NemoChonkConfig;
use super::forward::{shape, MAX_ROWS, R};
use super::split::{Columns, Gather, Routed, Share};
use crate::error::ModelError;
use crate::families::nemotron_h_omni::tp::TpComm;
use gb_cuda::nck_pairs::{self, Pairs};
use gb_cuda::{nck_dsa, DevBuf, Stream};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The fewest rows and keys of a piece whose indexer scan the ranks share. Rows: each half keeps the 16 the many-row scan needs.
/// Keys: arithmetic, not a timing: at 28.6 us a row and layer for 262,144 keys, the ranks each save about 29, 57 and 114 us at 16,384
/// keys on pieces of 32, 64 and 128 rows. The exchange is two messages, of an assumed 15 us each, and 512 KiB at 24.5 GB/s for 128
/// rows: about 35, 41 and 51 us. So the shortest piece may lose a few us there, and a prompt call's usual 128 rows gain.
const SCAN_ROWS: usize = 32;
const SCAN_KEYS: usize = 16_384;

pub struct Arms {
    comm: Arc<dyn TpComm>,
    share: Share,
    /// Picks a row and values a pick of the experts' exchange.
    top: usize,
    latent: usize,
    /// This rank's half and the peer's of the widest exchange. The packed half overlaps the columns it is placed at, so it is
    /// copied out first.
    staging: Mutex<[DevBuf; 2]>,
    /// u32 `[call_rows * top]`: each pair's place among its owner's in a call of more than [`MAX_ROWS`] rows.
    places: Mutex<DevBuf>,
    /// The fewest keys of a shared scan ([`SCAN_KEYS`]), and the scans shared so far.
    scan_keys: AtomicUsize,
    scans: AtomicUsize,
    /// A test's control: shared scans are not exchanged, so each rank keeps stale rows where the peer's belong.
    #[cfg(test)]
    drop_scans: std::sync::atomic::AtomicBool,
}

impl Arms {
    /// The exchanges of the rank `comm` is, for calls of up to `call_rows` rows over `vocab` tokens.
    pub fn new(comm: Arc<dyn TpComm>, cfg: &NemoChonkConfig, call_rows: usize, vocab: usize) -> Result<Self, ModelError> {
        let topo = comm.topology();
        if topo.ranks != 2 {
            return Err(ModelError::Config(format!("nemochonk: a group is two ranks, not {}", topo.ranks)));
        }
        let share = Share::of(cfg, topo.rank, topo.ranks).map_err(ModelError::Config)?;
        if !comm.supports_swap() {
            return Err(ModelError::Config("nemochonk: the group's communicator cannot exchange bytes".into()));
        }
        let half = Self::half_bytes(cfg, &share, call_rows, vocab);
        Ok(Self {
            comm,
            share,
            top: cfg.moe.top,
            latent: cfg.moe.latent,
            staging: Mutex::new([DevBuf::zeroed(half)?, DevBuf::zeroed(half)?]),
            places: Mutex::new(DevBuf::zeroed(call_rows * cfg.moe.top * 4)?),
            scan_keys: AtomicUsize::new(SCAN_KEYS),
            scans: AtomicUsize::new(0),
            #[cfg(test)]
            drop_scans: Default::default(),
        })
    }

    /// Shares scans from `keys` keys on, the same number on both ranks.
    #[cfg(test)]
    pub fn share_scans_from(&self, keys: usize) {
        self.scan_keys.store(keys, Ordering::Relaxed);
    }

    /// Leaves shared scans unexchanged (`true`), the same on both ranks.
    #[cfg(test)]
    pub fn drop_scans(&self, drop: bool) {
        self.drop_scans.store(drop, Ordering::Relaxed);
    }

    /// The indexer scans this rank has shared.
    #[cfg(test)]
    pub fn scans(&self) -> usize {
        self.scans.load(Ordering::Relaxed)
    }

    /// The device bytes [`Arms::new`] allocates (the memory plan's line).
    pub fn staging_bytes(cfg: &NemoChonkConfig, share: &Share, call_rows: usize, vocab: usize) -> usize {
        2 * Self::half_bytes(cfg, share, call_rows, vocab) + call_rows * cfg.moe.top * 4
    }

    /// The most bytes one rank sends in an exchange. Every pick of a call may fall on one rank.
    fn half_bytes(cfg: &NemoChonkConfig, share: &Share, call_rows: usize, vocab: usize) -> usize {
        let routed = (cfg.moe.top * cfg.moe.latent + share.ffn_out().len()) * 2;
        let hidden = [Columns::GdpOut, Columns::AttnOut, Columns::DenseHidden, Columns::DenseOut]
            .map(|at| share.columns(at).len() * 2)
            .into_iter()
            .max()
            .unwrap_or(0);
        (call_rows * hidden.max(routed)).max(MAX_ROWS * share.head(vocab).len() * 4)
    }

    /// Whether a CUDA graph may hold these exchanges. Both ranks run the same kind of communicator, so both answer alike.
    pub fn capturable(&self) -> bool {
        self.comm.capturable()
    }

    /// `buf`, on entry this rank's `[rows][half]` bytes packed, on return `[rows][2 * half]`.
    fn whole(&self, st: &Stream, what: &str, buf: &mut DevBuf, rows: usize, half: usize) -> R<()> {
        let bytes = rows * half;
        let mut staging = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        let [mine, peer] = &mut *staging;
        if bytes == 0 || mine.bytes() < bytes || buf.bytes() < 2 * bytes {
            return shape(format!(
                "the exchange of {what}: {rows} rows of {half} bytes a rank, staging {}, buffer {}",
                mine.bytes(),
                buf.bytes()
            ));
        }
        mine.copy_2d_from(0, bytes, buf, 0, bytes, bytes, 1, st)?;
        self.comm.swap_bytes(mine, 0, bytes, peer, 0, bytes, st)?;
        let (at, peer_at) = if self.share.rank == 0 { (0, half) } else { (half, 0) };
        buf.copy_2d_from(at, 2 * half, mine, 0, half, half, rows, st)?;
        buf.copy_2d_from(peer_at, 2 * half, peer, 0, half, half, rows, st)?;
        Ok(())
    }
}

impl Gather for Arms {
    fn share(&self) -> &Share {
        &self.share
    }

    fn columns(&self, st: &Stream, at: Columns, buf: &mut DevBuf, rows: usize) -> R<()> {
        self.whole(st, &format!("{at:?}"), buf, rows, self.share.columns(at).len() * 2)
    }

    fn routed(&self, st: &Stream, r: Routed<'_>, zn: &mut DevBuf, shared: Option<&mut DevBuf>, rows: usize) -> R<()> {
        let (own, pair) = (self.share.experts(), self.latent * 2);
        let half = self.share.ffn_out().len() * 2;
        let mut places = self.places.lock().unwrap_or_else(|p| p.into_inner());
        let mut staging = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        let [mine, peer] = &mut *staging;
        let n = rows * self.top;
        let tail = if shared.is_some() { rows * half } else { 0 };
        if rows == 0 || mine.bytes() < n * pair + tail || shared.as_ref().is_some_and(|s| s.bytes() < 2 * tail) {
            return shape(format!("the exchange of the experts: {rows} rows, staging {}", mine.bytes()));
        }
        let (place, to_send, to_come) = if rows > MAX_ROWS {
            st.sync()?;
            let pick: Vec<i32> = r.pick.slice(0, n * 4).to_vec()?;
            let mut at = vec![0u32; n];
            let (a, b) = nck_pairs::places(&pick, &own, &mut at);
            places.upload(&at)?;
            (Some(&*places), a * pair, b * pair)
        } else {
            (None, n * pair, n * pair)
        };
        let p = Pairs { latent: self.latent, pick: r.pick, own: &own, place, rows };
        nck_pairs::pack(st, p, r.pairs, r.weights, mine)?;
        if let Some(s) = &shared {
            mine.copy_2d_from(to_send, tail, s, 0, tail, tail, 1, st)?;
        }
        self.comm.swap_bytes(mine, 0, to_send + tail, peer, 0, to_come + tail, st)?;
        if let Some(s) = shared {
            let (at, peer_at) = if self.share.rank == 0 { (0, half) } else { (half, 0) };
            s.copy_2d_from(at, 2 * half, mine, to_send, half, half, rows, st)?;
            s.copy_2d_from(peer_at, 2 * half, peer, to_come, half, half, rows, st)?;
        }
        Ok(nck_pairs::combine_norm(st, p, mine, peer, r.norm, r.eps, zn)?)
    }

    fn logits(&self, st: &Stream, logits: &mut DevBuf, rows: usize, vocab: usize) -> R<()> {
        self.whole(st, "the logits", logits, rows, self.share.head(vocab).len() * 4)
    }

    fn scan(&self, rows: usize, keys: usize) -> Option<Range<usize>> {
        if rows < SCAN_ROWS || keys < self.scan_keys.load(Ordering::Relaxed).max(nck_dsa::TOPK + 1) {
            return None;
        }
        let first = rows.div_ceil(2);
        Some(if self.share.rank == 0 { 0..first } else { first..rows })
    }

    fn selection(&self, st: &Stream, own: Range<usize>, idx: &mut DevBuf, count: &mut DevBuf, rows: usize) -> R<()> {
        let peer = if own.start == 0 { own.end..rows } else { 0..own.start };
        #[cfg(test)]
        if self.drop_scans.load(Ordering::Relaxed) {
            self.scans.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        // two messages: the positions of 64 rows are exactly one 512 KiB site of the RoCE transport
        for (buf, row) in [(idx, nck_dsa::TOPK * 4), (count, 4)] {
            if own.is_empty() || peer.is_empty() || own.len() + peer.len() != rows || buf.bytes() < rows * row {
                return shape(format!("the exchange of the selections: rows {own:?} of {rows}, buffer {}", buf.bytes()));
            }
            // the two ranges are disjoint
            let mine = buf.slice(own.start * row, own.len() * row);
            self.comm.swap_bytes(&mine, 0, own.len() * row, buf, peer.start * row, peer.len() * row, st)?;
        }
        self.scans.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::flash;
    use super::*;
    use crate::families::nemotron_h_omni::tp_comm::LoopbackGroup;
    use std::time::Duration;

    /// Runs `f(rank, arms, stream)` on two threads of one device, for calls of up to `rows` rows.
    fn pair(rows: usize, vocab: usize, f: impl Fn(usize, &Arms, &Stream) + Sync) {
        let (a, b) = LoopbackGroup::pair_with_timeout(Duration::from_secs(20));
        let cfg = flash();
        std::thread::scope(|s| {
            for (rank, c) in [a, b].into_iter().enumerate() {
                let (f, cfg) = (&f, &cfg);
                s.spawn(move || {
                    let arms = Arms::new(Arc::new(c), cfg, rows, vocab).unwrap();
                    let st = Stream::new().unwrap();
                    f(rank, &arms, &st);
                    st.sync().unwrap();
                });
            }
        });
    }

    /// `want` `[rows][cols]`'s half of `rank`, packed at the front of a buffer of the whole size.
    fn packed<T: Copy + Default>(want: &[T], cols: usize, rank: usize) -> DevBuf {
        let half = cols / 2;
        let mut v: Vec<T> = want.chunks(cols).flat_map(|r| r[rank * half..(rank + 1) * half].iter().copied()).collect();
        v.resize(want.len(), T::default());
        DevBuf::from_slice(&v).unwrap()
    }

    /// Every bit pattern of a 16-bit value (NaN payloads, both zeros, subnormals) crosses unchanged and lands at its column, in
    /// place, at every exchange point and from one row to a prompt call; the logits likewise.
    #[test]
    fn a_gather_is_the_whole_rows_bytes() {
        if !gb_cuda::rt::device_available() {
            return;
        }
        let whole = Share::whole(&flash());
        for rows in [1usize, 5, 128, 1000] {
            pair(rows, 1024, |rank, arms, st| {
                for at in [Columns::GdpOut, Columns::AttnOut, Columns::DenseHidden, Columns::DenseOut] {
                    let cols = whole.whole_width(at);
                    let want: Vec<u16> = (0..rows * cols).map(|i| (i as u32).wrapping_mul(40_503) as u16).collect();
                    let mut buf = packed(&want, cols, rank);
                    arms.columns(st, at, &mut buf, rows).unwrap();
                    st.sync().unwrap();
                    assert!(buf.to_vec::<u16>().unwrap() == want, "rank {rank}: {rows} rows at {at:?}");
                }
                let n = rows.min(MAX_ROWS);
                let want: Vec<u32> = (0..n * 1024).map(|i| (i as u32).wrapping_mul(2_654_435_761)).collect();
                let mut buf = packed(&want, 1024, rank);
                arms.logits(st, &mut buf, n, 1024).unwrap();
                st.sync().unwrap();
                assert!(buf.to_vec::<u32>().unwrap() == want, "rank {rank}: {n} rows of logits");
            });
        }
    }

    /// The combined rows of two ranks are the single-node combine's bits, whatever the split of the picks, on both sides of
    /// [`MAX_ROWS`], with products that round to either zero; the peer's pairs are never read; the shared output comes back whole.
    #[test]
    fn the_experts_of_two_ranks_combine_to_one_nodes_rows() {
        if !gb_cuda::rt::device_available() {
            return;
        }
        let cfg = flash();
        let (top, latent, dim, eps) = (cfg.moe.top, cfg.moe.latent, cfg.geom.dim, 1e-5f32);
        let value = |i: usize| match i % 11 {
            0 => -0.0f32,
            1 => 0.0,
            2 => f32::from_bits(1),
            3 => -f32::from_bits(1),
            _ => (i as f32 * 0.37).sin() * 3.0,
        };
        // the share of the first rank's picks, percent
        for (rows, low) in [(1usize, 50usize), (4, 0), (MAX_ROWS, 50), (MAX_ROWS + 1, 50), (300, 0), (300, 100), (1000, 35)] {
            let n = rows * top;
            let pick: Vec<i32> = (0..n)
                .map(|p| {
                    let h = (p as u32).wrapping_mul(2_654_435_761) >> 8;
                    (h % 256) as i32 + if (h >> 8) as usize % 100 < low { 0 } else { 256 }
                })
                .collect();
            let weights: Vec<f32> = (0..n).map(|p| if p % 9 == 4 { 0.0 } else { (p % 97) as f32 * 0.013 }).collect();
            let norm: Vec<f32> = (0..latent).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
            let all: Vec<f32> = (0..n * latent).map(value).collect();
            let whole: Vec<u16> = (0..rows * dim).map(|i| (i as u32).wrapping_mul(40_503) as u16).collect();
            let want = {
                let st = Stream::new().unwrap();
                let [y, w, wn] = [&all, &weights, &norm].map(|v| DevBuf::from_slice(v).unwrap());
                let mut zn = DevBuf::zeroed(rows * latent * 2).unwrap();
                gb_cuda::nmc_ffn::combine_norm_for(cfg.geom, &st, &y, &w, &wn, eps, &mut zn, rows).unwrap();
                st.sync().unwrap();
                zn.to_vec::<u16>().unwrap()
            };
            pair(rows, 1024, |rank, arms, st| {
                let own = arms.share().experts();
                let mut y = all.clone();
                for (p, e) in pick.iter().enumerate().filter(|(_, e)| !own.contains(&(**e as usize))) {
                    assert!(*e >= 0);
                    y[p * latent..(p + 1) * latent].fill(f32::NAN);
                }
                let dpick = DevBuf::from_slice(&pick).unwrap();
                let [y, w, wn] = [&y, &weights, &norm].map(|v| DevBuf::from_slice(v).unwrap());
                for with_shared in [true, false] {
                    let mut shared = packed(&whole, dim, rank);
                    let mut zn = DevBuf::zeroed(rows * latent * 2).unwrap();
                    let r = Routed { pick: &dpick, weights: &w, pairs: &y, norm: &wn, eps };
                    arms.routed(st, r, &mut zn, with_shared.then_some(&mut shared), rows).unwrap();
                    st.sync().unwrap();
                    assert!(zn.to_vec::<u16>().unwrap() == want, "rank {rank}: {rows} rows, {low} % on rank 0");
                    if with_shared {
                        assert!(shared.to_vec::<u16>().unwrap() == whole, "rank {rank}: {rows} rows of the shared expert");
                    }
                }
            });
        }
    }

    /// Which pieces the ranks share: 32 rows and 16,384 keys and up, each rank at least 16 rows, one row never.
    #[test]
    fn the_ranks_share_long_scans_only() {
        if !gb_cuda::rt::device_available() {
            return;
        }
        pair(1, 1024, |rank, arms, _| {
            for (rows, keys) in [(1usize, 1 << 20), (31, 1 << 20), (128, 2048), (128, 16_383)] {
                assert_eq!(arms.scan(rows, keys), None, "{rows} rows, {keys} keys");
            }
            for (rows, first) in [(32usize, 16usize), (33, 17), (127, 64), (128, 64)] {
                assert_eq!(arms.scan(rows, 16_384), Some(if rank == 0 { 0..first } else { first..rows }), "{rows} rows");
            }
            // never a piece whose rows all read every key
            arms.share_scans_from(0);
            assert_eq!((arms.scan(128, 2048), arms.scan(128, 2049).is_some()), (None, true));
        });
    }

    /// The selections each rank scored come back whole, in place; without the exchange the peer's rows are not there.
    #[test]
    fn a_shared_scan_is_every_rows_selection() {
        if !gb_cuda::rt::device_available() {
            return;
        }
        for rows in [32usize, 33, 127, 128] {
            let idx: Vec<i32> = (0..rows * nck_dsa::TOPK).map(|i| (i as i32).wrapping_mul(40_503)).collect();
            let count: Vec<i32> = (0..rows as i32).map(|r| 2048 - r).collect();
            pair(1, 1024, |rank, arms, st| {
                let own = arms.scan(rows, 1 << 20).unwrap();
                let mine = |v: &[i32], row: usize| {
                    let mut m = vec![-7; v.len()];
                    m[own.start * row..own.end * row].copy_from_slice(&v[own.start * row..own.end * row]);
                    m
                };
                let (mi, mc) = (mine(&idx, nck_dsa::TOPK), mine(&count, 1));
                assert!(mi != idx && mc != count, "the control: half of the rows is not all of them");
                let (mut di, mut dc) = (DevBuf::from_slice(&mi).unwrap(), DevBuf::from_slice(&mc).unwrap());
                arms.selection(st, own.clone(), &mut di, &mut dc, rows).unwrap();
                st.sync().unwrap();
                assert!(di.to_vec::<i32>().unwrap() == idx, "rank {rank}: the positions of {rows} rows");
                assert!(dc.to_vec::<i32>().unwrap() == count, "rank {rank}: the counts of {rows} rows");
                assert_eq!(arms.scans(), 1);
            });
        }
    }

    #[test]
    fn a_call_past_the_staging_is_refused() {
        if !gb_cuda::rt::device_available() {
            return;
        }
        pair(1, 1024, |_, arms, st| {
            let mut buf = DevBuf::zeroed(400 * 22_528 * 2).unwrap();
            assert!(arms.columns(st, Columns::DenseHidden, &mut buf, 400).is_err());
        });
    }
}
