//! Bidirectional decision attention layouts.
//!
//! These are the two layouts the checkpoint defines. `StateSeesOwnQuestion` is a complete independent read: every token
//! attends to every token of that one prompt. `StateSeesNoQuestions` is the packed shared-state layout: token layout
//! `[shared, question_tail...]`; shared-state query rows see only the shared state, while every question-tail query row
//! sees the shared state plus its own tail. Question tails never see one another. Positions in a tail continue after
//! the shared state, exactly as they would in that question's independent prompt.

/// The checkpoint's two attention layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionLayout {
    /// Accurate mode: full bidirectional attention inside each independent question prompt.
    StateSeesOwnQuestion,
    /// Fast mode: shared-state packed attention; state rows do not attend to any question.
    StateSeesNoQuestions,
}

impl DecisionLayout {
    pub fn name(self) -> &'static str {
        match self {
            Self::StateSeesOwnQuestion => "state_sees_own_question",
            Self::StateSeesNoQuestions => "state_sees_no_questions",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "state_sees_own_question" => Some(Self::StateSeesOwnQuestion),
            "state_sees_no_questions" => Some(Self::StateSeesNoQuestions),
            _ => None,
        }
    }
}

/// One packed sequence and its query positions. `layout[0]` is the shared-state length and the rest are question-tail
/// lengths, all in tokens. The layout sums to `len`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedMask {
    pub layout: Vec<usize>,
    pub len: usize,
    /// RoPE position of every token in the packed sequence.
    pub positions: Vec<usize>,
    /// The last row of every question tail, in tail order.
    pub readout_positions: Vec<usize>,
    /// `(start, end)` of every question tail in the packed sequence, in tail order.
    pub question_ranges: Vec<(usize, usize)>,
}

impl PackedMask {
    pub fn new(layout: Vec<usize>) -> Result<Self, String> {
        if layout.len() < 2 || layout.iter().any(|&n| n == 0) {
            return Err("a packed decision layout needs a positive shared length and positive question lengths".into());
        }
        let len = layout.iter().try_fold(0usize, |a, &n| a.checked_add(n)).ok_or("packed decision layout length overflow")?;
        let shared = layout[0];
        let mut positions = Vec::with_capacity(len);
        positions.extend(0..shared);
        let mut ranges = Vec::with_capacity(layout.len() - 1);
        let mut readouts = Vec::with_capacity(layout.len() - 1);
        let mut start = shared;
        for &tail in &layout[1..] {
            let end = start.checked_add(tail).ok_or("packed decision layout length overflow")?;
            positions.extend(shared..shared + tail);
            ranges.push((start, end));
            readouts.push(end - 1);
            start = end;
        }
        Ok(Self { layout, len, positions, readout_positions: readouts, question_ranges: ranges })
    }

    /// Whether query row `query` may attend key row `key` in the packed layout.
    pub fn allows(&self, query: usize, key: usize) -> bool {
        if query >= self.len || key >= self.len {
            return false;
        }
        let shared = self.layout[0];
        if query < shared {
            return key < shared;
        }
        let Some(&(start, end)) = self.question_ranges.iter().find(|&&(_, end)| query < end) else {
            return false;
        };
        key < shared || (start..end).contains(&key)
    }

    /// One query row's allowed-key bitset (`len` bits, little-endian within each u64). This is the host reference
    /// layout the CUDA packed-attention kernel consumes; it is intended for validation and small fixtures, not as the
    /// production memory representation.
    pub fn row_bits(&self, query: usize) -> Vec<u64> {
        let words = self.len.div_ceil(64);
        let mut out = vec![0u64; words];
        for key in 0..self.len {
            if self.allows(query, key) {
                out[key / 64] |= 1u64 << (key % 64);
            }
        }
        out
    }

    /// The whole mask as row-major bytes (1 allowed, 0 disallowed), for exact small-fixture assertions.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.len * self.len];
        for q in 0..self.len {
            for k in 0..self.len {
                out[q * self.len + k] = u8::from(self.allows(q, k));
            }
        }
        out
    }

    /// The same mask as the two key ranges of every row, the form the attention kernel reads.
    pub fn row_keys(&self) -> RowKeys {
        let shared = self.layout[0];
        let mut tail_start = vec![shared as u32; self.len];
        let mut tail_end = vec![shared as u32; self.len];
        for &(start, end) in &self.question_ranges {
            for row in start..end {
                tail_start[row] = start as u32;
                tail_end[row] = end as u32;
            }
        }
        RowKeys { shared: shared as u32, tail_start, tail_end }
    }
}

/// The keys every query row of one read may attend, as two contiguous ranges: `0 .. shared`, then
/// `tail_start[row] .. tail_end[row]`. Both layouts of the checkpoint have this form, and neither needs a dense
/// `rows x rows` mask:
///
/// - the accurate read ([`RowKeys::full`]): `shared` is the prompt length and every tail is empty;
/// - the packed read ([`PackedMask::row_keys`]): `shared` is the state length, a state row's tail is empty (the state
///   reads only the state), and a question row's tail is its own question. A question's tail does NOT start where the
///   state ends unless it is the first question: one end per row could not say that, and a later question would read
///   the questions packed before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowKeys {
    pub shared: u32,
    pub tail_start: Vec<u32>,
    pub tail_end: Vec<u32>,
}

impl RowKeys {
    /// Every row reads every row.
    pub fn full(len: usize) -> Self {
        Self { shared: len as u32, tail_start: vec![len as u32; len], tail_end: vec![len as u32; len] }
    }

    pub fn rows(&self) -> usize {
        self.tail_start.len()
    }

    /// Whether query row `query` may attend key row `key`.
    pub fn allows(&self, query: usize, key: usize) -> bool {
        query < self.rows()
            && key < self.rows()
            && (key < self.shared as usize || (self.tail_start[query] as usize..self.tail_end[query] as usize).contains(&key))
    }

    /// Refuse ranges a kernel must not be handed: a tail outside the rows, reversed, or reaching back into the shared keys
    /// (which would count those keys twice).
    pub fn validate(&self) -> Result<(), String> {
        let rows = self.rows();
        if rows == 0 || self.tail_end.len() != rows || self.shared as usize > rows || self.shared == 0 {
            return Err("decision key ranges need rows and a nonempty shared range inside them".into());
        }
        for row in 0..rows {
            let (start, end) = (self.tail_start[row], self.tail_end[row]);
            if start > end || end as usize > rows || start < self.shared {
                return Err(format!(
                    "decision key range of row {row} ({start}..{end}) is not behind the {} shared keys",
                    self.shared
                ));
            }
        }
        Ok(())
    }
}

/// One packed group of question prompts sharing one state prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedGroup {
    pub layout: Vec<usize>,
    /// Indices of the questions in the original request order.
    pub question_indices: Vec<usize>,
}

/// Group question tails under one shared prefix, preserving order. A group never exceeds `max_tokens` packed tokens or
/// `max_candidates` candidate options in all (`decision.json`'s `max_candidates_per_read`, which the checkpoint counts
/// across the questions of one shared read). `tails[i]` is the token count of question `i` AFTER the shared prefix and
/// `candidates[i]` its option count. A question that cannot fit a read on its own is refused by name; this function
/// only decides the group boundaries.
pub fn pack_tail_lengths(
    shared: usize,
    tails: &[usize],
    candidates: &[usize],
    max_tokens: usize,
    max_candidates: usize,
) -> Result<Vec<PackedGroup>, String> {
    if shared == 0 || tails.is_empty() || tails.iter().any(|&n| n == 0) {
        return Err("packed decision prompts need a nonempty shared state and nonempty question tails".into());
    }
    if candidates.len() != tails.len() {
        return Err("packed decision prompts need one candidate count per question".into());
    }
    if shared > max_tokens {
        return Err("the shared decision state exceeds the input token limit".into());
    }
    let mut groups = Vec::new();
    let mut lengths: Vec<usize> = Vec::new();
    let mut indices: Vec<usize> = Vec::new();
    let (mut used, mut options) = (shared, 0usize);
    for (i, (&tail, &count)) in tails.iter().zip(candidates).enumerate() {
        if shared + tail > max_tokens {
            return Err(format!("question {i}'s complete prompt exceeds the input token limit"));
        }
        if count > max_candidates {
            return Err(format!("question {i} has {count} options, more than the {max_candidates} one read scores"));
        }
        if !indices.is_empty() && (used + tail > max_tokens || options + count > max_candidates) {
            groups.push(PackedGroup {
                layout: std::iter::once(shared).chain(lengths.iter().copied()).collect(),
                question_indices: std::mem::take(&mut indices),
            });
            lengths.clear();
            used = shared;
            options = 0;
        }
        lengths.push(tail);
        indices.push(i);
        used += tail;
        options += count;
    }
    groups.push(PackedGroup { layout: std::iter::once(shared).chain(lengths).collect(), question_indices: indices });
    Ok(groups)
}

/// Row-major bytes of the accurate independent-read mask: every query sees every key.
pub fn full_bidirectional_bytes(len: usize) -> Vec<u8> {
    vec![1u8; len * len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accurate_layout_is_fully_bidirectional() {
        assert_eq!(full_bidirectional_bytes(4), vec![1; 16]);
    }

    #[test]
    fn packed_layout_matches_state_only_plus_own_question_visibility() {
        // state rows 0..2; q0 rows 2..4; q1 rows 4..6.
        let m = PackedMask::new(vec![2, 2, 2]).unwrap();
        let want: &[u8] = &[
            1, 1, 0, 0, 0, 0, // state row 0: state only
            1, 1, 0, 0, 0, 0, // state row 1: state only
            1, 1, 1, 1, 0, 0, // q0 row 0: state + q0
            1, 1, 1, 1, 0, 0, // q0 row 1 (readout)
            1, 1, 0, 0, 1, 1, // q1 row 0: state + q1
            1, 1, 0, 0, 1, 1, // q1 row 1 (readout)
        ];
        assert_eq!(m.bytes(), want);
        assert_eq!(m.positions, vec![0, 1, 2, 3, 2, 3]);
        assert_eq!(m.readout_positions, vec![3, 5]);
        assert_eq!(m.question_ranges, vec![(2, 4), (4, 6)]);
    }

    #[test]
    fn packed_row_bitset_is_little_endian_and_exact() {
        let m = PackedMask::new(vec![2, 2, 2]).unwrap();
        assert_eq!(m.row_bits(0)[0] & 0b111111, 0b000011);
        assert_eq!(m.row_bits(3)[0] & 0b111111, 0b001111);
        assert_eq!(m.row_bits(5)[0] & 0b111111, 0b110011);
    }

    #[test]
    fn tail_grouping_splits_at_the_complete_read_budget_without_reordering() {
        // a read holds 13 tokens: the state's 5 and tails of 4 + 4, then 3 (a fourth 8 would not fit beside it), then 8
        let groups = pack_tail_lengths(5, &[4, 4, 3, 8], &[2, 2, 2, 2], 13, 1024).unwrap();
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0], PackedGroup { layout: vec![5, 4, 4], question_indices: vec![0, 1] });
        assert_eq!(groups[1], PackedGroup { layout: vec![5, 3], question_indices: vec![2] });
        assert_eq!(groups[2], PackedGroup { layout: vec![5, 8], question_indices: vec![3] });
        // a question whose own complete prompt is over the limit is refused, never split or truncated
        let e = pack_tail_lengths(5, &[4, 9], &[2, 2], 13, 1024).unwrap_err();
        assert!(e.contains("question 1"), "{e}");
        assert!(pack_tail_lengths(14, &[1], &[2], 13, 1024).is_err());
    }

    #[test]
    fn tail_grouping_also_splits_at_the_candidate_budget_of_one_read() {
        // `max_candidates_per_read` counts the options of every question of a shared read
        let groups = pack_tail_lengths(5, &[2, 2, 2, 2], &[600, 400, 100, 1024], 1000, 1024).unwrap();
        assert_eq!(groups.iter().map(|g| g.question_indices.clone()).collect::<Vec<_>>(), vec![vec![0, 1], vec![2], vec![3]]);
        let e = pack_tail_lengths(5, &[2], &[1025], 1000, 1024).unwrap_err();
        assert!(e.contains("1025 options"), "{e}");
        assert!(pack_tail_lengths(5, &[2, 2], &[2], 1000, 1024).is_err());
    }

    #[test]
    fn row_key_ranges_are_the_mask_and_a_later_question_never_reads_an_earlier_one() {
        for layout in [vec![2, 2, 2], vec![3, 1, 4, 2], vec![1, 1], vec![5, 3]] {
            let m = PackedMask::new(layout.clone()).unwrap();
            let keys = m.row_keys();
            keys.validate().unwrap();
            assert_eq!(keys.rows(), m.len);
            for q in 0..m.len {
                for k in 0..m.len {
                    assert_eq!(keys.allows(q, k), m.allows(q, k), "layout {layout:?} query {q} key {k}");
                }
            }
        }
        // state rows 0..3, question 0 rows 3..5, question 1 rows 5..7: question 1's keys are 0..3 and 5..7, NOT 0..7
        let keys = PackedMask::new(vec![3, 2, 2]).unwrap().row_keys();
        assert_eq!(keys.shared, 3);
        assert_eq!(keys.tail_start, vec![3, 3, 3, 3, 3, 5, 5]);
        assert_eq!(keys.tail_end, vec![3, 3, 3, 5, 5, 7, 7]);
        assert!(!keys.allows(5, 3) && !keys.allows(6, 4), "question 1 must not read question 0");
        assert!(!keys.allows(3, 5) && !keys.allows(0, 3), "question 0 and the state must not read what is packed behind them");
    }

    #[test]
    fn the_accurate_read_is_one_shared_range_over_every_row() {
        let keys = RowKeys::full(5);
        keys.validate().unwrap();
        assert!((0..5).all(|q| (0..5).all(|k| keys.allows(q, k))));
        assert_eq!(full_bidirectional_bytes(5), (0..25).map(|i| u8::from(keys.allows(i / 5, i % 5))).collect::<Vec<_>>());
    }

    #[test]
    fn malformed_key_ranges_are_refused() {
        let mut keys = PackedMask::new(vec![3, 2, 2]).unwrap().row_keys();
        keys.tail_start[5] = 2; // reaches back into the shared keys: they would be counted twice
        assert!(keys.validate().is_err());
        let mut keys = RowKeys::full(4);
        keys.tail_end[1] = 9;
        assert!(keys.validate().is_err());
        assert!(RowKeys { shared: 0, tail_start: vec![], tail_end: vec![] }.validate().is_err());
    }

    #[test]
    fn malformed_layouts_are_refused() {
        assert!(PackedMask::new(vec![]).is_err());
        assert!(PackedMask::new(vec![3]).is_err());
        assert!(PackedMask::new(vec![3, 0]).is_err());
        let m = PackedMask::new(vec![2, 1]).unwrap();
        assert!(!m.allows(0, 2));
        assert!(!m.allows(2, 3));
        assert!(!m.allows(3, 0));
    }
}
