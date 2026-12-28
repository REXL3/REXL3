//! Which full logits row answers `Backend::full_row` for LFM3: the sampling penalties' exact fallback reads it.
//!
//! The head writes every pass's rows at the start of one buffer (`Scratch::logits`, bf16). A step runs one pass per tree or verify
//! window and one for the one-row requests together, so a pass overwrites the rows of the one before it, while the engine samples
//! only after the whole step. [`HeadRows`] records which rows the buffer holds. Before a pass overwrites them, the rows of a
//! *watched* slot (`Backend::watch_full_rows`: its request has penalties) go to the host; the last pass's rows stay in the buffer
//! and are downloaded only if the engine asks. A prompt's last row goes to the host as its pass ends, because the engine samples a
//! burst of prompts after all of them ran. While no slot is watched nothing is recorded or copied.
use super::config::Lfm3Config;
use crate::full_row::{HostRows, RowDtype, RowLayout};

/// The head's logits rows: bf16, unpadded.
pub fn head_layout(cfg: &Lfm3Config) -> RowLayout {
    RowLayout { dtype: RowDtype::Bf16, stride: cfg.vocab, valid: cfg.vocab }
}

/// The host entry of a prompt's last row; row `j` of a step's request is entry `STEP + j`.
const PROMPT: usize = 0;
const STEP: usize = 1;

/// One request of the last step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepReq {
    slot: usize,
    rows: usize,
    /// The buffer row of its first row while the buffer still holds them; `None` once they went to the host.
    at: Option<usize>,
}

/// See the module documentation.
#[derive(Debug, Default)]
pub struct HeadRows {
    host: HostRows,
    reqs: Vec<Option<StepReq>>,
}

impl HeadRows {
    pub fn new(slots: usize, layout: RowLayout) -> Self {
        Self { host: HostRows::new(slots, layout), reqs: Vec::new() }
    }

    pub fn watch(&mut self, slot: usize, on: bool) {
        self.host.watch(slot, on);
    }

    /// Host copies made since the backend was built.
    pub fn copies(&self) -> u64 {
        self.host.copies()
    }

    /// A new step of `reqs` requests, or a prefill (`0`): the last step's rows are not asked for again.
    pub fn begin(&mut self, reqs: usize) {
        for r in self.reqs.iter().flatten() {
            self.host.forget_from(r.slot, STEP);
        }
        self.reqs.clear();
        if self.host.any() {
            self.reqs.resize(reqs, None);
        }
    }

    /// A pass is about to overwrite the buffer: `fetch(row)` reads a buffer row, for the watched slots' rows still in it.
    pub fn before_pass<E>(&mut self, mut fetch: impl FnMut(usize) -> Result<Vec<f32>, E>) -> Result<(), E> {
        for r in self.reqs.iter_mut().flatten() {
            let Some(at) = r.at.take() else { continue };
            for j in 0..r.rows {
                self.host.keep_with(r.slot, STEP + j, || fetch(at + j))?;
            }
        }
        Ok(())
    }

    /// Request `req` of this step wrote `rows` rows of `slot`, the first at buffer row `at`.
    pub fn wrote(&mut self, req: usize, slot: usize, rows: usize, at: usize) {
        if let Some(r) = self.reqs.get_mut(req) {
            *r = Some(StepReq { slot, rows, at: Some(at) });
        }
    }

    /// `slot`'s prompt ended: `fetch` reads its last row, called only when the slot is watched.
    pub fn prompt_ended<E>(&mut self, slot: usize, fetch: impl FnOnce() -> Result<Vec<f32>, E>) -> Result<(), E> {
        self.host.keep_with(slot, PROMPT, fetch).map(|_| ())
    }

    /// The last row of `slot`'s prompt.
    pub fn prompt_row(&self, slot: usize) -> Result<Vec<f32>, String> {
        self.host.get(slot, PROMPT)
    }

    /// Row `row` of request `req` of the last step; `fetch(row)` reads a buffer row.
    pub fn step_row(
        &self,
        req: usize,
        row: usize,
        fetch: impl FnOnce(usize) -> Result<Vec<f32>, String>,
    ) -> Result<Vec<f32>, String> {
        let r = self.reqs.get(req).copied().flatten().ok_or_else(|| format!("no request {req} in the last step"))?;
        if !self.host.watched(r.slot) {
            return Err(format!("slot {}'s request did not ask for full rows (Backend::watch_full_rows)", r.slot));
        }
        if row >= r.rows {
            return Err(format!("no row {row} of request {req} in the last step"));
        }
        match r.at {
            Some(at) => fetch(at + row),
            None => self.host.get(r.slot, STEP + row),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(slots: usize) -> HeadRows {
        HeadRows::new(slots, RowLayout { dtype: RowDtype::Bf16, stride: 1, valid: 1 })
    }

    /// A pass writes `slot * 100 + j` into buffer row `j`, after the rows it overwrites were offered to the host.
    fn pass(h: &mut HeadRows, buf: &mut Vec<f32>, writes: &[(usize, usize, usize)]) {
        h.before_pass(|i| Ok::<_, String>(vec![buf[i]])).unwrap();
        buf.fill(f32::NAN);
        let mut at = 0;
        for &(req, slot, n) in writes {
            for j in 0..n {
                buf[at + j] = (slot * 100 + j) as f32;
            }
            h.wrote(req, slot, n, at);
            at += n;
        }
    }

    fn read(h: &HeadRows, buf: &[f32], req: usize, row: usize) -> Result<f32, String> {
        h.step_row(req, row, |i| Ok(vec![buf[i]])).map(|v| v[0])
    }

    #[test]
    fn every_watched_row_of_a_step_of_several_passes_reads_back() {
        let mut h = rows(4);
        for s in 1..4 {
            h.watch(s, true);
        }
        let mut buf = vec![f32::NAN; 8];
        // two windows (requests 1 and 3), then the one-row requests 0 and 2 together
        h.begin(4);
        pass(&mut h, &mut buf, &[(1, 1, 5)]);
        pass(&mut h, &mut buf, &[(3, 3, 3)]);
        pass(&mut h, &mut buf, &[(0, 0, 1), (2, 2, 1)]);
        assert_eq!(h.copies(), 8, "only the two overwritten windows went to the host");
        for j in 0..5 {
            assert_eq!(read(&h, &buf, 1, j), Ok(100.0 + j as f32));
        }
        for j in 0..3 {
            assert_eq!(read(&h, &buf, 3, j), Ok(300.0 + j as f32));
        }
        assert_eq!(read(&h, &buf, 2, 0), Ok(200.0));
        assert!(read(&h, &buf, 0, 0).unwrap_err().contains("did not ask"), "slot 0 is not watched");
        assert!(read(&h, &buf, 3, 3).unwrap_err().contains("no row 3"));
        assert!(read(&h, &buf, 4, 0).unwrap_err().contains("no request 4"));
    }

    #[test]
    fn a_step_of_one_pass_copies_nothing_until_it_is_read() {
        let mut h = rows(2);
        h.watch(1, true);
        let mut buf = vec![f32::NAN; 8];
        for _ in 0..3 {
            h.begin(1);
            pass(&mut h, &mut buf, &[(0, 1, 4)]);
            assert_eq!(read(&h, &buf, 0, 3), Ok(103.0));
        }
        assert_eq!(h.copies(), 0);
    }

    #[test]
    fn a_row_of_an_earlier_step_is_refused_not_answered_with_a_newer_one() {
        let mut h = rows(2);
        h.watch(0, true);
        h.watch(1, true);
        let mut buf = vec![f32::NAN; 8];
        h.begin(2);
        pass(&mut h, &mut buf, &[(0, 0, 3)]);
        pass(&mut h, &mut buf, &[(1, 1, 3)]);
        // the next step names slot 0 alone, with one row
        h.begin(1);
        pass(&mut h, &mut buf, &[(0, 0, 1)]);
        assert!(read(&h, &buf, 0, 1).is_err());
        assert!(read(&h, &buf, 1, 0).is_err());
        assert!(h.host.get(0, STEP + 1).is_err(), "the overwritten rows of the last step are gone");
        // a prefill overwrites the buffer without a step
        h.begin(0);
        assert!(read(&h, &buf, 0, 0).is_err());
    }

    #[test]
    fn a_request_whose_pass_failed_has_no_row() {
        let mut h = rows(1);
        h.watch(0, true);
        h.begin(1);
        assert!(read(&h, &[7.0], 0, 0).unwrap_err().contains("no request 0"));
    }

    #[test]
    fn a_prompt_row_outlives_the_next_prompt_and_the_steps_and_ends_with_its_request() {
        let mut h = rows(2);
        h.watch(1, true);
        h.prompt_ended(0, || -> Result<_, String> { panic!("slot 0 is not watched") }).unwrap();
        h.prompt_ended(1, || Ok::<_, String>(vec![5.0])).unwrap();
        h.begin(1);
        let mut buf = vec![f32::NAN; 2];
        pass(&mut h, &mut buf, &[(0, 1, 2)]);
        h.begin(0);
        assert_eq!(h.prompt_row(1), Ok(vec![5.0]));
        assert!(h.prompt_row(0).is_err());
        h.watch(1, false);
        h.watch(1, true);
        assert!(h.prompt_row(1).is_err(), "the next request of the slot does not see the last one's row");
    }

    #[test]
    fn nothing_is_recorded_while_no_slot_is_watched() {
        let mut h = rows(2);
        let mut buf = vec![f32::NAN; 4];
        h.begin(2);
        pass(&mut h, &mut buf, &[(0, 0, 2)]);
        h.before_pass(|_| -> Result<_, String> { panic!("no row is fetched") }).unwrap();
        assert!(h.reqs.is_empty());
        assert_eq!(h.copies(), 0);
    }
}
