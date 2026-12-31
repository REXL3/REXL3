//! Interleaved M-RoPE positions for a prompt with images (`docs/VISION.md`, HF `get_rope_index`, ExLlamaV3 `gen_mrope_pos_ids`).
//!
//! Text tokens advance all three position streams together. An image's placeholder run is laid out on its merged patch grid
//! (`rows x cols`): token k sits at (T, H, W) = (b, b + k / cols, b + k % cols) where `b` is the next free position, and the next
//! text token continues at `b + max(rows, cols)`, so an image occupies far fewer positions than it has tokens. The KV cache
//! index stays the token index; only RoPE sees these positions.

/// One image's placeholder run: first token index, token count and merged grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub start: usize,
    pub tokens: usize,
    pub rows: usize,
    pub cols: usize,
}

/// (T, H, W) rope positions of every token of a prompt of `n` tokens, and the next free position after it (the rope position
/// of the first generated token). `runs` must be sorted, non-overlapping, inside `n`, with `tokens == rows * cols`.
pub fn positions(n: usize, runs: &[Run]) -> (Vec<[i32; 3]>, i32) {
    let mut out = Vec::with_capacity(n);
    let mut next = 0i32;
    let mut t = 0usize;
    for r in runs {
        assert!(r.start >= t && r.start + r.tokens <= n && r.tokens == r.rows * r.cols, "malformed image run {r:?}");
        while t < r.start {
            out.push([next; 3]);
            next += 1;
            t += 1;
        }
        for k in 0..r.tokens {
            out.push([next, next + (k / r.cols) as i32, next + (k % r.cols) as i32]);
        }
        next += r.rows.max(r.cols) as i32;
        t += r.tokens;
    }
    while t < n {
        out.push([next; 3]);
        next += 1;
        t += 1;
    }
    (out, next)
}

/// The rope positions of one sequence at any cache index, one at a time: what [`positions`] lists for the prompt, and the generated text
/// after it. A step that holds only some of a sequence's rows asks this for the position of a token outside them (the first token of a
/// sparse-attention block, which may lie many steps back). Empty for a text-only sequence, whose positions are its cache indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    /// The runs in order, each with its base: the first free position before it.
    runs: Vec<(Run, i32)>,
}

impl Layout {
    /// `runs` as [`positions`] takes them: sorted, non-overlapping, with `tokens == rows * cols`.
    pub fn new(runs: &[Run]) -> Layout {
        let (mut next, mut t) = (0i32, 0usize);
        let runs = runs.iter().map(|r| {
            assert!(r.start >= t && r.tokens == r.rows * r.cols, "malformed image run {r:?}");
            let base = next + (r.start - t) as i32;
            next = base + r.rows.max(r.cols) as i32;
            t = r.start + r.tokens;
            (*r, base)
        });
        Layout { runs: runs.collect() }
    }

    /// The (T, H, W) rope position of the token at cache index `t`.
    pub fn at(&self, t: usize) -> [i32; 3] {
        let Some(&(r, base)) = self.runs.iter().rev().find(|(r, _)| r.start <= t) else {
            return [t as i32; 3];
        };
        let k = t - r.start;
        if k < r.tokens {
            return [base, base + (k / r.cols) as i32, base + (k % r.cols) as i32];
        }
        [base + r.rows.max(r.cols) as i32 + (k - r.tokens) as i32; 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_only_is_the_identity_with_no_delta() {
        let (p, next) = positions(5, &[]);
        assert_eq!(p, vec![[0; 3], [1; 3], [2; 3], [3; 3], [4; 3]]);
        assert_eq!(next, 5);
    }

    #[test]
    fn an_image_is_laid_out_on_its_grid_and_later_text_resumes_behind_the_token_index() {
        // 2 text tokens, a 2 x 3 image (6 tokens), 2 text tokens: 10 tokens
        let (p, next) = positions(10, &[Run { start: 2, tokens: 6, rows: 2, cols: 3 }]);
        assert_eq!(&p[..2], &[[0; 3], [1; 3]]);
        // base 2: rows 0..2, cols 0..3
        assert_eq!(&p[2..8], &[[2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4]]);
        // the next text token continues at 2 + max(2, 3) = 5, although its token index is 8
        assert_eq!(&p[8..], &[[5; 3], [6; 3]]);
        assert_eq!(next, 7);
        assert_eq!(next - 10, -3, "rope delta for the generated tokens");
    }

    #[test]
    fn two_images_chain_their_bases() {
        let runs = [Run { start: 1, tokens: 4, rows: 2, cols: 2 }, Run { start: 6, tokens: 1, rows: 1, cols: 1 }];
        let (p, next) = positions(8, &runs);
        assert_eq!(p[0], [0; 3]);
        assert_eq!(&p[1..5], &[[1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]]);
        assert_eq!(p[5], [3; 3]); // 1 + max(2, 2) = 3
        assert_eq!(p[6], [4, 4, 4]); // a 1x1 image: base 4
        assert_eq!(p[7], [5; 3]);
        assert_eq!(next, 6);
    }

    #[test]
    fn a_layout_answers_for_each_index_what_the_whole_list_says_and_goes_on_past_the_prompt() {
        let run = |start, rows, cols| Run { start, tokens: rows * cols, rows, cols };
        let prompts: [(usize, Vec<Run>); 6] = [
            (9, vec![]),
            (10, vec![run(2, 2, 3)]),
            // an image at the very start, and one that ends the prompt
            (20, vec![run(0, 3, 2), run(8, 3, 4)]),
            // two images without text between them, wide and tall
            (60, vec![run(5, 1, 20), run(25, 9, 3)]),
            (2_000, vec![run(100, 40, 31), run(1_400, 12, 12), run(1_600, 1, 1)]),
            // an empty run moves nothing
            (12, vec![run(3, 0, 0), run(4, 2, 2)]),
        ];
        for (n, runs) in prompts {
            let (all, next) = positions(n, &runs);
            let l = Layout::new(&runs);
            for (t, want) in all.iter().enumerate() {
                assert_eq!(l.at(t), *want, "token {t} of {n} with {runs:?}");
            }
            // the generated tokens continue at the next free position, one by one
            for k in 0..5 {
                assert_eq!(l.at(n + k), [next + k as i32; 3], "generated token {k} after {n} with {runs:?}");
            }
        }
        assert_eq!(Layout::default(), Layout::new(&[]), "text is the empty layout");
        assert_eq!(Layout::default().at(262_143), [262_143; 3]);
    }
}
