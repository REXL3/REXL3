//! Speculative windows of the NemoChonk trunk: [`Forward::verify`] runs rows through the trunk without moving any sequence's
//! state, and [`Forward::commit`] then keeps the first rows of each sequence's window and drops the rest.
//!
//! **What a window changes, and how it is undone.**
//! - A Gated DeltaProduct block runs `gdp::pre` (the convolution history is read, not written) and `gdp::window` (the
//!   recurrent state is read, not written) into a per-block record, and keeps the window's pre-convolution rows. A commit
//!   replays the kept rows into the state and the history (`gdp::commit`). A row that is not kept never reaches either.
//! - A sparse-attention block writes each row's key, value and indexer-key rows at its position, as [`Forward::advance`]
//!   does. A row reads only positions up to its own, and every row at or past a position writes that position before it
//!   reads it, so a row past the kept position is overwritten before anything reads it: nothing is copied or cleared.
//! - A sequence's position moves by its kept rows at the commit.
//!
//! **The contract** (tests below): the logits of a window's rows are the bits one-row-a-call decode gives them; after
//! `commit(keep)` the sequence is in the state a forward that only ever saw the kept rows is in, for every keep from none to
//! all; several sequences in one window give each the bits it gets alone. The window kernels are the ones the recurrence's
//! own tests hold to `window + commit == serial decode` (`gb_cuda::gdp`).
//!
//! A window is one call of at most [`Forward::enable_verify`]'s row count. Between a window and its commit the forward
//! takes no other call.

use super::forward::{recurrence_of, shape, Forward, MAX_ROWS, R};
use gb_cuda::gdn::Batch;
use gb_cuda::gdp::{Gdp, PreInputs, PreWeights, Record};
use gb_cuda::rt::{DevBuf, HostStage, Stream};

/// One Gated DeltaProduct block's window: the recurrence's record and the window's pre-convolution rows (BF16
/// `[rows][conv width]`), until the commit.
pub struct GdpWindow {
    rec: Record,
    qkv: DevBuf,
    /// Values of a pre-convolution row.
    conv: usize,
}

/// The forward's speculative-window state (allocated by [`Forward::enable_verify`]).
pub struct SpecState {
    max_rows: usize,
    /// By block: `Some` for a Gated DeltaProduct block.
    windows: Vec<Option<GdpWindow>>,
    /// Set while [`Forward::verify`] is inside the trunk.
    running: bool,
    /// The window awaiting its commit: the sequences' row counts and slots, in call order.
    open: Option<(Vec<usize>, Vec<usize>)>,
    /// i32 `[MAX_ROWS]`: the kept rows of each sequence, for the commit kernels.
    pub(super) keep: DevBuf,
    /// The keep counts' host copies, written in the stream's order (no wait at the commit); released at the next verify.
    pub(super) stage: HostStage,
    /// This allocation of the window state among the process's (graphs captured over it replay only on it).
    pub(super) id: u64,
    /// The open window was run by a captured graph (`super::graph`): its row arrays are the graph's, so only the graph's
    /// commit takes it.
    pub(super) graphed: bool,
}

impl SpecState {
    /// The window of block `bi` while a verify runs; `None` otherwise (the block then advances its state as usual).
    pub(super) fn window_of(&mut self, bi: usize) -> Option<&mut GdpWindow> {
        if self.running {
            self.windows[bi].as_mut()
        } else {
            None
        }
    }

    /// Device bytes the window state holds: what `memory::verify_window_lines` prices for its row count.
    pub fn allocated_bytes(&self) -> usize {
        let windows = self.windows.iter().flatten().map(|w| {
            let r = &w.rec;
            [&r.q, &r.k, &r.v, &r.g_decay, &r.beta, &w.qkv].iter().map(|d| d.bytes()).sum::<usize>()
        });
        windows.sum::<usize>() + self.keep.bytes()
    }

    /// Whether a verify is inside the trunk (positions do not move).
    pub(super) fn running(&self) -> bool {
        self.running
    }

    /// Marks a verify as inside the trunk (`super::graph` runs the trunk itself).
    pub(super) fn set_running(&mut self, on: bool) {
        self.running = on;
    }

    /// Opens the window just run, for its commit.
    pub(super) fn open_window(&mut self, lens: &[usize], slots: &[usize], graphed: bool) {
        self.open = Some((lens.to_vec(), slots.to_vec()));
        self.graphed = graphed;
    }

    /// The rows a window may hold.
    pub(super) fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The open window's sequences (row counts and slots), after checking `keep` against them, and whether a graph ran it.
    pub(super) fn check_keep(&self, keep: &[usize]) -> R<(Vec<usize>, Vec<usize>, bool)> {
        let Some((lens, slots)) = self.open.as_ref() else {
            return shape("commit with no verify window".into());
        };
        if keep.len() != lens.len() {
            return shape(format!("{} keep counts for a window of {} sequences", keep.len(), lens.len()));
        }
        if let Some(i) = (0..keep.len()).find(|&i| keep[i] > lens[i]) {
            return shape(format!("sequence {i} keeps {} of its {} rows", keep[i], lens[i]));
        }
        Ok((lens.clone(), slots.clone(), self.graphed))
    }

    /// Whether a window waits for its commit (the forward takes no other call).
    pub(super) fn awaiting(&self) -> bool {
        self.open.is_some()
    }
}

/// The Gated DeltaProduct recurrence of one block for the call: `gdp::prefill` (every row advances the state) or, inside a
/// verify, `gdp::pre` + `gdp::window` (the state and the convolution history are only read) with the rows kept for the commit.
#[allow(clippy::too_many_arguments)]
pub(super) fn recurrence(
    kernels: Gdp,
    st: &Stream,
    x: &PreInputs<'_>,
    pw: &PreWeights<'_>,
    s_pool: &mut DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    ws: &mut DevBuf,
    o: &mut DevBuf,
    window: Option<&mut GdpWindow>,
) -> R<()> {
    let b = batch;
    match window {
        None => kernels.prefill(st, x, pw, s_pool, conv_pool, b, ws, o)?,
        Some(w) => {
            if b.rows > w.rec.rows {
                return shape(format!("a verify window of {} rows; the forward was enabled for {}", b.rows, w.rec.rows));
            }
            kernels.pre(st, x, pw, conv_pool, b, &mut w.rec)?;
            kernels.window(st, &w.rec, s_pool, b, o)?;
            let pitch = w.conv * 2;
            w.qkv.copy_2d_from(0, pitch, x.qkv, 0, pitch, pitch, b.rows, st)?;
        }
    }
    Ok(())
}

impl<'w> Forward<'w> {
    /// Allocates the speculative-window state for windows of up to `max_rows` rows (all sequences of one window together):
    /// per Gated DeltaProduct block a record and the pre-convolution rows, about 92 KB a row a block.
    pub fn enable_verify(&mut self, max_rows: usize) -> R<()> {
        if max_rows == 0 || max_rows > MAX_ROWS {
            return shape(format!("a verify window of {max_rows} rows; a call takes 1 to {MAX_ROWS}"));
        }
        self.check_sound()?;
        if self.spec.as_ref().is_some_and(SpecState::awaiting) {
            return shape("a verify window awaits its commit".into());
        }
        let conv = self.share.conv_dim();
        let kernels = recurrence_of(&self.cfg, &self.share);
        let mut windows = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            windows.push(match b.gdp_pools {
                Some(_) => Some(GdpWindow { rec: kernels.record(max_rows)?, qkv: DevBuf::alloc(max_rows * conv * 2)?, conv }),
                None => None,
            });
        }
        let keep = DevBuf::zeroed(MAX_ROWS * 4)?;
        self.spec = Some(SpecState {
            max_rows,
            windows,
            running: false,
            open: None,
            keep,
            stage: HostStage::new(),
            graphed: false,
            id: super::graph::next_id(),
        });
        Ok(())
    }

    /// Runs a window: like [`Forward::advance`] (same arguments, same logits for every row, every bit), but no sequence's
    /// state or position moves until [`Forward::commit`] says how many of each sequence's rows to keep.
    pub fn verify(&mut self, st: &Stream, ids: &[u32], lens: &[usize], slots: &[usize]) -> R<()> {
        let Some(sp) = self.spec.as_mut() else {
            return shape("verify before enable_verify".into());
        };
        if sp.awaiting() {
            return shape("a verify window awaits its commit".into());
        }
        if ids.len() > sp.max_rows {
            return shape(format!("a verify window of {} rows; the forward was enabled for {}", ids.len(), sp.max_rows));
        }
        // the last commit's keep copies are done once the stream is (`advance` waits for it next)
        sp.stage.sync(st)?;
        sp.running = true;
        let done = self.advance(st, ids, lens, slots);
        let sp = self.spec.as_mut().expect("set above");
        sp.running = false;
        if done.is_ok() {
            sp.open_window(lens, slots, false);
        }
        done
    }

    /// Keeps the first `keep[i]` rows (0 to all) of sequence `i` of the last [`Forward::verify`] (its order) and drops the
    /// rest: the kept rows enter the recurrent state and the convolution history and the position moves by them.
    pub fn commit(&mut self, st: &Stream, keep: &[usize]) -> R<()> {
        self.check_sound()?;
        let Some(sp) = self.spec.as_mut() else {
            return shape("commit before enable_verify".into());
        };
        let (_, slots, graphed) = sp.check_keep(keep)?;
        if graphed {
            return shape("a window run by a graph is committed by the graph (commit_graphed)".into());
        }
        self.stage_keep(st, keep)?;
        let held = self.held.take().expect("a verify window holds its call's rows");
        let done = self.commit_kernels(st, &held.0.view());
        // the commit's kernels read the row arrays after this returns
        self.held = Some(held);
        done?;
        self.close_window(&slots, keep);
        Ok(())
    }

    /// Writes the keep counts into the device row the commit kernels read, in the stream's order: after the window's
    /// kernels and the last commit's, with no wait.
    pub(super) fn stage_keep(&mut self, st: &Stream, keep: &[usize]) -> R<()> {
        let sp = self.spec.as_mut().expect("checked by the caller");
        let k: Vec<i32> = keep.iter().map(|&k| k as i32).collect();
        sp.stage.upload(&mut sp.keep, &k, st)?;
        Ok(())
    }

    /// The commit's kernels: every Gated DeltaProduct block replays the kept rows (the keep counts on the device) of the
    /// window run over `batch`. Only queues device work, so a graph can capture it.
    pub(super) fn commit_kernels(&mut self, st: &Stream, batch: &Batch<'_>) -> R<()> {
        let kernels = recurrence_of(&self.cfg, &self.share);
        let sp = self.spec.as_ref().expect("checked by the caller");
        for (block, w) in self.blocks.iter_mut().zip(&sp.windows) {
            if let (Some((s_pool, conv_pool)), Some(w)) = (block.gdp_pools.as_mut(), w) {
                kernels.commit(st, &w.rec, &w.qkv, s_pool, conv_pool, batch, &sp.keep)?;
            }
        }
        Ok(())
    }

    /// Moves the positions by the kept rows and closes the window.
    pub(super) fn close_window(&mut self, slots: &[usize], keep: &[usize]) {
        for (&s, &n) in slots.iter().zip(keep) {
            self.pos[s] += n;
        }
        let sp = self.spec.as_mut().expect("checked by the caller");
        sp.open = None;
        sp.graphed = false;
    }

    /// Undoes [`Forward::close_window`] of a graphed window whose commit did not run: the positions move back and the window
    /// awaits its commit again.
    pub(super) fn reopen_window(&mut self, lens: &[usize], slots: &[usize], keep: &[usize]) {
        for (&s, &n) in slots.iter().zip(keep) {
            self.pos[s] -= n;
        }
        self.spec.as_mut().expect("checked by the caller").open_window(lens, slots, true);
    }
}

#[cfg(test)]
mod tests {
    use super::super::forward::tests::{assert_same, ids, run, small, Rng, VOCAB, WINDOW};
    use super::*;

    /// fp32 logits of the last call's `rows` rows, as bits.
    fn logits(f: &Forward, st: &Stream, rows: usize) -> Vec<u32> {
        st.sync().unwrap();
        f.logits().to_vec::<u32>().unwrap()[..rows * VOCAB].to_vec()
    }

    /// The recurrent state and convolution history of `slot` in every Gated DeltaProduct block, as bytes.
    fn gdp_state(f: &Forward, st: &Stream, slot: usize) -> Vec<u8> {
        st.sync().unwrap();
        let mut out = Vec::new();
        for b in &f.blocks {
            if let Some((s, c)) = &b.gdp_pools {
                let (sb, cb) = (f.share.state_elems() * 4, f.share.history_elems() * 2);
                out.extend_from_slice(&s.to_vec::<u8>().unwrap()[slot * sb..(slot + 1) * sb]);
                out.extend_from_slice(&c.to_vec::<u8>().unwrap()[slot * cb..(slot + 1) * cb]);
            }
        }
        out
    }

    /// Serial decode, one row a call, of `ids` after `prefix` (run in 128-row calls: chunking is proven bit-free by the
    /// forward's own tests): the logits of the `ids` rows.
    fn serial(f: &mut Forward, st: &Stream, prefix: &[u32], ids: &[u32], slot: usize) -> Vec<u32> {
        f.reset_slot(st, slot).unwrap();
        if !prefix.is_empty() {
            run(f, st, prefix, slot, &[128]);
        }
        run(f, st, ids, slot, &[1])
    }

    /// For one prompt (cut unevenly) and one window: the window's logits equal serial decode's, and for every keep from none
    /// to all, the rows after the commit and the recurrent state equal those of a forward that only saw the kept rows.
    fn window_case(prompt_len: usize, width: usize, keeps: &[usize], seed: u64) {
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let mut reference = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.enable_verify(16).unwrap();
        let mut r = Rng(seed);
        let prompt = ids(&mut r, prompt_len);
        let window = ids(&mut r, width);
        // longer than the widest window: every dropped position is written again and then read
        let after = ids(&mut r, 9);
        let want_window = serial(&mut reference, &st, &prompt, &window, 0);
        for &keep in keeps {
            f.reset_slot(&st, 0).unwrap();
            run(&mut f, &st, &prompt, 0, &[5, 1, 17, 2, 97, 128]);
            f.verify(&st, &window, &[width], &[0]).unwrap();
            assert_same(&format!("window of {width} at {prompt_len}"), &logits(&f, &st, width), &want_window);
            f.commit(&st, &[keep]).unwrap();
            assert_eq!(f.position(0), prompt_len + keep);
            let got_after = run(&mut f, &st, &after, 0, &[2, 3, 4]);
            let state = gdp_state(&f, &st, 0);
            let mut kept = prompt.clone();
            kept.extend_from_slice(&window[..keep]);
            let want_after = serial(&mut reference, &st, &kept, &after, 0);
            assert_same(&format!("rows after keeping {keep} of {width} at {prompt_len}"), &got_after, &want_after);
            assert!(
                state == gdp_state(&reference, &st, 0),
                "keep {keep} of {width} at {prompt_len}: the recurrent state differs"
            );
        }
    }

    #[test]
    fn a_window_equals_serial_decode_and_commit_keeps_exactly_the_kept_rows() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        window_case(41, 4, &[0, 1, 2, 3, 4], 0x7665_7231);
        window_case(3, 7, &[0, 3, 7], 0x7665_7232);
    }

    /// Windows that cross the selection size (2,048 positions): the rows below select everything, the rows at and above select.
    #[test]
    fn a_window_across_the_selection_size_equals_serial_decode() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let sel = gb_cuda::nck_dsa::TOPK;
        window_case(sel - 2, 6, &[0, 2, 3, 6], 0x7665_7233);
    }

    /// Windows in a row with no advance between them: round `i` verifies `rounds[i].0` rows (fresh ids, or with
    /// `rounds[i].2` the ids the last round dropped) and keeps `rounds[i].1` of them. A round after a partial keep runs over
    /// positions whose sparse-attention rows were written by dropped rows, through the window path itself. Every window's
    /// logits, the rows after the last commit and the recurrent state equal serial decode of the kept rows.
    fn reverify_case(prompt_len: usize, rounds: &[(usize, usize, bool)], seed: u64) {
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        let mut reference = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.enable_verify(16).unwrap();
        let mut r = Rng(seed);
        let prompt = ids(&mut r, prompt_len);
        let after = ids(&mut r, 9);
        run(&mut f, &st, &prompt, 0, &[5, 1, 17, 2, 97, 128]);
        let mut kept = prompt.clone();
        let mut dropped: Vec<u32> = Vec::new();
        for (i, &(width, keep, reuse)) in rounds.iter().enumerate() {
            let window = if reuse {
                assert_eq!(width, dropped.len(), "round {i} reuses the {} dropped ids", dropped.len());
                dropped.clone()
            } else {
                ids(&mut r, width)
            };
            let what = format!("round {i} (width {width}, keep {keep}) at {}", kept.len());
            f.verify(&st, &window, &[width], &[0]).unwrap();
            let got = logits(&f, &st, width);
            let want = serial(&mut reference, &st, &kept, &window, 0);
            assert_same(&format!("{what}: window"), &got, &want);
            f.commit(&st, &[keep]).unwrap();
            assert_eq!(f.position(0), kept.len() + keep, "{what}: position");
            kept.extend_from_slice(&window[..keep]);
            dropped = window[keep..].to_vec();
        }
        let got_after = run(&mut f, &st, &after, 0, &[2, 3, 4]);
        let state = gdp_state(&f, &st, 0);
        let want_after = serial(&mut reference, &st, &kept, &after, 0);
        assert_same(&format!("rows after the windows at {prompt_len}"), &got_after, &want_after);
        assert!(state == gdp_state(&reference, &st, 0), "the recurrent state differs after the windows at {prompt_len}");
    }

    /// commit(keep < all), then a second verify (not an advance) over the dropped positions, then commit(all) == serial
    /// decode (logits bits, recurrent state bytes). Also: chains of partial keeps, a re-verify of the very ids that were
    /// dropped, a window wider than the dropped run, and dropped runs across the selection size (2,048).
    #[test]
    fn a_second_window_over_dropped_positions_equals_serial_decode() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        reverify_case(41, &[(5, 1, false), (4, 4, false)], 0x7265_7631);
        reverify_case(41, &[(5, 2, false), (7, 7, false)], 0x7265_7632);
        reverify_case(41, &[(6, 2, false), (4, 4, true)], 0x7265_7633);
        reverify_case(3, &[(7, 0, false), (7, 3, false), (5, 5, false)], 0x7265_7634);
        let sel = gb_cuda::nck_dsa::TOPK;
        reverify_case(sel - 3, &[(6, 1, false), (6, 6, false)], 0x7265_7635);
        reverify_case(sel - 3, &[(6, 2, false), (4, 4, true)], 0x7265_7636);
    }

    /// Two sequences in one window, each its own keep, give each the bits it gets alone.
    #[test]
    fn a_window_of_two_sequences_gives_each_its_own_bits() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut r = Rng(0x7665_7234);
        let (pa, pb) = (ids(&mut r, 30), ids(&mut r, 11));
        let (wa, wb) = (ids(&mut r, 4), ids(&mut r, 3));
        let (aa, ab) = (ids(&mut r, 3), ids(&mut r, 3));
        let (ka, kb) = (2, 3);
        // together: slot 1 holds a, slot 0 holds b; the window lists b first
        let mut f = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
        f.enable_verify(16).unwrap();
        run(&mut f, &st, &pa, 1, &[7]);
        run(&mut f, &st, &pb, 0, &[3]);
        let both: Vec<u32> = wb.iter().chain(&wa).copied().collect();
        f.verify(&st, &both, &[3, 4], &[0, 1]).unwrap();
        let lw = logits(&f, &st, 7);
        f.commit(&st, &[kb, ka]).unwrap();
        let after: Vec<u32> = ab.iter().chain(&aa).copied().collect();
        f.advance(&st, &after, &[3, 3], &[0, 1]).unwrap();
        let la = logits(&f, &st, 6);
        // alone
        for (slot, p, win, keep, aft, wrow, arow) in [(1usize, &pa, &wa, ka, &aa, 3usize, 3usize), (0, &pb, &wb, kb, &ab, 0, 0)] {
            let mut g = Forward::new(&cfg, &w, 2, WINDOW).unwrap();
            g.enable_verify(16).unwrap();
            run(&mut g, &st, p, slot, &[128]);
            g.verify(&st, win, &[win.len()], &[slot]).unwrap();
            let n = win.len();
            assert_same(&format!("slot {slot} window"), &lw[wrow * VOCAB..(wrow + n) * VOCAB], &logits(&g, &st, n));
            g.commit(&st, &[keep]).unwrap();
            g.advance(&st, aft, &[3], &[slot]).unwrap();
            assert_same(&format!("slot {slot} after"), &la[arow * VOCAB..(arow + 3) * VOCAB], &logits(&g, &st, 3));
        }
    }

    /// The memory plan prices what `enable_verify` allocates, byte for byte, at every width.
    #[test]
    fn the_priced_window_bytes_equal_the_allocated_bytes() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let mut f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        for width in [1usize, 4, 16, 37, MAX_ROWS] {
            f.enable_verify(width).unwrap();
            let lines = super::super::memory::verify_window_lines(&cfg, width as u64);
            let priced: u64 = lines.iter().map(|l| l.1).sum();
            let got = f.spec.as_ref().unwrap().allocated_bytes() as u64;
            assert_eq!(got, priced, "width {width}: {lines:?}");
        }
    }

    #[test]
    fn calls_out_of_order_are_refused() {
        if !gb_cuda::rt::device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
        let (cfg, w) = small();
        let st = Stream::new().unwrap();
        let mut f = Forward::new(&cfg, &w, 1, WINDOW).unwrap();
        let err = |e: R<()>| e.unwrap_err().to_string();
        assert!(err(f.verify(&st, &[1, 2], &[2], &[0])).contains("before enable_verify"));
        f.enable_verify(4).unwrap();
        assert!(err(f.commit(&st, &[0])).contains("no verify window"));
        assert!(err(f.verify(&st, &[1; 5], &[5], &[0])).contains("enabled for 4"));
        f.verify(&st, &[1, 2, 3], &[3], &[0]).unwrap();
        assert!(err(f.advance(&st, &[4], &[1], &[0])).contains("awaits its commit"));
        assert!(err(f.verify(&st, &[4], &[1], &[0])).contains("awaits its commit"));
        assert!(err(f.reset_slot(&st, 0)).contains("awaits its commit"));
        assert!(err(f.commit(&st, &[4])).contains("keeps 4 of its 3"));
        assert!(err(f.commit(&st, &[1, 1])).contains("2 keep counts"));
        f.commit(&st, &[3]).unwrap();
        assert_eq!(f.position(0), 3);
        f.advance(&st, &[4], &[1], &[0]).unwrap();
        assert_eq!(f.position(0), 4);
    }

    use crate::families::nemochonk::forward::tests::also_on_flash;
    also_on_flash! {
        a_window_equals_serial_decode_and_commit_keeps_exactly_the_kept_rows,
        a_window_across_the_selection_size_equals_serial_decode,
        a_second_window_over_dropped_positions_equals_serial_decode,
        a_window_of_two_sequences_gives_each_its_own_bits,
        the_priced_window_bytes_equal_the_allocated_bytes,
    }
}
