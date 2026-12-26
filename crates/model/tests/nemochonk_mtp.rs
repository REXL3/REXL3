//! Host tests of the NemoChonk MTP drafter glue (`crates/model/src/families/nemochonk/mtp.rs`) against stub arithmetic: the order the
//! step feeds its parts, the chain's hidden rows and tokens at depths 2 and 3, the cursor's catch-up and speculative rows, speculative
//! rows rewritten by position, and batch invariance. No GPU, no weights: the sparse-attention and latent-MoE entry points are stubs
//! behind `MtpOps` until their kernels land.
use gb_model::families::nemochonk::mtp::*;
use std::collections::HashMap;

/// Stub arithmetic: row-wise, deterministic, small integers and halves so every value is exact in BF16. Attention reads the
/// stream's cache (rows at positions below the written one), so a wrong position or a stale row changes the answer.
struct Stub {
    d: usize,
    cache: HashMap<(usize, usize), Vec<f32>>,
}

impl Stub {
    fn new(d: usize) -> Self {
        Stub { d, cache: HashMap::new() }
    }
}

impl MtpOps for Stub {
    fn dim(&self) -> usize {
        self.d
    }
    fn embed_norm(&mut self, tokens: &[u32]) -> Vec<f32> {
        tokens.iter().flat_map(|t| (0..self.d).map(move |i| ((*t as usize * 3 + i) % 7) as f32 - 3.0)).collect()
    }
    fn norm(&mut self, norm: Norm, x: &[f32]) -> Vec<f32> {
        let k = match norm {
            Norm::Hidden => 1.0,
            Norm::Attention => 0.5,
            Norm::Ffn => 2.0,
            Norm::Shortcut => -1.0,
            Norm::Out => 0.25,
        };
        // not rounded: a rounding stub would hide whether the residual and the feed-forward norm see the rounded or the unrounded sum
        x.iter().map(|v| v * k).collect()
    }
    fn act_quant(&mut self, x: &mut [f32], _width: usize) {
        for v in x {
            *v = v.round();
        }
    }
    fn mtp_linear(&mut self, cat: &[f32]) -> Vec<f32> {
        let d = self.d;
        cat.chunks_exact(2 * d).flat_map(|r| (0..d).map(move |i| bf16(r[i] + 2.0 * r[d + i]))).collect()
    }
    fn attention(&mut self, class: KvClass, rows: &[(usize, usize)], x: &[f32]) -> Vec<f32> {
        assert_eq!(class, KvClass::Mtp);
        let d = self.d;
        let mut out = vec![];
        for ((slot, pos), r) in rows.iter().zip(x.chunks_exact(d)) {
            self.cache.insert((*slot, *pos), r.to_vec());
            let mut acc = vec![0.0f32; d];
            for p in 0..=*pos {
                if let Some(c) = self.cache.get(&(*slot, p)) {
                    for (a, c) in acc.iter_mut().zip(c) {
                        *a += c * 0.5;
                    }
                }
            }
            // not rounded, and not a BF16 value: the sum x0 + A then has bits a BF16 residual drops
            out.extend(acc.iter().map(|v| v + 1.0 / 1000.0));
        }
        out
    }
    fn moe_routed(&mut self, shortcut: &[f32]) -> Vec<f32> {
        shortcut.iter().map(|v| v * 3.0).collect()
    }
    fn moe_shared(&mut self, n2: &[f32]) -> Vec<f32> {
        n2.iter().map(|v| v - 1.0).collect()
    }
    fn head(&mut self, o: &[f32]) -> Vec<(u32, f32)> {
        o.chunks_exact(self.d)
            .map(|r| {
                let s: f32 = r.iter().enumerate().map(|(i, v)| v * (i as f32 + 1.0)).sum();
                ((s.abs() as u32) % 97, 1.0)
            })
            .collect()
    }
}

#[test]
fn bf16_rounds_to_nearest_even() {
    assert_eq!(bf16(1.0), 1.0);
    // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: ties to the even mantissa (1.0)
    assert_eq!(bf16(1.0 + 1.0 / 256.0), 1.0);
    // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: ties to 1 + 2^-6
    assert_eq!(bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
    assert!(bf16(f32::NAN).is_nan());
    assert_eq!(bf16(-0.0).to_bits(), (-0.0f32).to_bits());
}

#[test]
fn rms_plain_is_the_reference_formula() {
    let x = [3.0f32, -4.0, 0.0, 1.0];
    let w = [1.0f32, 0.5, 2.0, 1.0];
    let mut o = [0.0f32; 4];
    rms_plain(&x, &w, 1e-6, &mut o);
    let r = 1.0 / ((9.0f32 + 16.0 + 0.0 + 1.0) / 4.0 + 1e-6).sqrt();
    for i in 0..4 {
        assert_eq!(o[i], bf16(bf16(x[i] * r) * w[i]));
    }
}

/// The step by hand, with the stub's arithmetic spelled out: pins which value each part reads (shortcut from x0, feed-forward
/// norm from the unrounded sum, residual rounded, output norm last).
#[test]
fn the_step_feeds_each_part_the_value_the_reference_does() {
    let d = 4;
    let mut s = Stub::new(d);
    let row = StepRow { slot: 0, position: 0, token: 5, h: vec![0.5, -1.25, 2.0, 0.75], pick: true };
    let got = step(&mut s, std::slice::from_ref(&row));
    // by hand
    let e = s.embed_norm(&[5]);
    let h = s.norm(Norm::Hidden, &row.h);
    let mut cat = [e.clone(), h.clone()].concat();
    s.act_quant(&mut cat, 2 * d);
    let x0 = s.mtp_linear(&cat);
    let ain = s.norm(Norm::Attention, &x0);
    let att: Vec<f32> = ain.iter().map(|v| v * 0.5 + 1.0 / 1000.0).collect(); // the first row of the stream: only itself
    let sum: Vec<f32> = x0.iter().zip(&att).map(|(a, b)| a + b).collect();
    let mut n2 = s.norm(Norm::Ffn, &sum);
    s.act_quant(&mut n2, d);
    let short = s.norm(Norm::Shortcut, &x0);
    let routed = s.moe_routed(&short);
    let shared = s.moe_shared(&n2);
    let fin: Vec<f32> = (0..d).map(|i| bf16(routed[i] + shared[i]) + bf16(sum[i])).collect();
    let o = s.norm(Norm::Out, &fin);
    assert_eq!(got[0].o, o);
    assert_eq!(got[0].pick, s.head(&o)[0].0);
    // the stub's attention is not zero, so reading the sum where the reference reads x0 (or the reverse) would show
    assert!(att.iter().any(|v| *v != 0.0));
    // and the sum is not a BF16 value, so rounding the residual (or norming the rounded sum) shows
    assert!(sum.iter().any(|v| bf16(*v) != *v));
}

#[test]
fn the_cursor_plans_catch_up_then_speculative_rows() {
    let c = MtpCursor::default();
    // after a prefill of 10 tokens: depth 1 over positions 0..=8, speculative rows at 9 and 10
    assert_eq!(c.plan(10, 3), Some(RoundPlan { catch_up: 0..9, spec: vec![9, 10] }));
    let mut c = MtpCursor { done: 9 };
    // two drafts accepted plus the bonus token: 13 tokens; rows 9..=11 now come from the trunk
    assert_eq!(c.plan(13, 3), Some(RoundPlan { catch_up: 9..12, spec: vec![12, 13] }));
    c.finish(13);
    assert_eq!(c.done, 12);
    // nothing accepted: one new token, one catch-up row
    assert_eq!(c.plan(14, 3), Some(RoundPlan { catch_up: 12..13, spec: vec![13, 14] }));
    c.truncate(8);
    assert_eq!(c.done, 7);
    assert_eq!(MtpCursor::default().plan(1, 3), None);
    assert_eq!(MtpCursor::default().plan(5, 1), Some(RoundPlan { catch_up: 0..4, spec: vec![] }));
}

fn hidden_for(tokens: &[u32], range: std::ops::Range<usize>, d: usize) -> Vec<f32> {
    range.flat_map(|p| (0..d).map(move |i| ((tokens[p] as usize + p + i) % 5) as f32 * 0.5 - 1.0)).collect()
}

#[test]
fn depth_two_and_three_take_the_previous_output_and_pick() {
    let d = 4;
    let tokens: Vec<u32> = vec![1, 7, 3, 9, 4, 2];
    let mut s = Stub::new(d);
    let mut cur = vec![MtpCursor::default()];
    let p = cur[0].plan(tokens.len(), 3).unwrap();
    let hid = hidden_for(&tokens, p.catch_up.clone(), d);
    let got = draft_round(&mut s, &mut cur, &[DraftJob { slot: 0, tokens: &tokens, hidden: &hid, depth: 3 }]);
    let got = got[0].clone().unwrap();
    assert_eq!(got.tokens.len(), 3);
    // by hand on a fresh stub: depth 1 over 0..=4, then depth 2 at 5 from (o, pick) of position 4, depth 3 at 6
    let mut r = Stub::new(d);
    let rows: Vec<StepRow> = (0..5)
        .map(|q| StepRow { slot: 0, position: q, token: tokens[q + 1], h: hid[q * d..(q + 1) * d].to_vec(), pick: true })
        .collect();
    let one = step(&mut r, &rows).pop().unwrap();
    let two = step(&mut r, &[StepRow { slot: 0, position: 5, token: one.pick, h: one.o.clone(), pick: true }]).pop().unwrap();
    let three = step(&mut r, &[StepRow { slot: 0, position: 6, token: two.pick, h: two.o.clone(), pick: true }]).pop().unwrap();
    assert_eq!(got.tokens, vec![one.pick, two.pick, three.pick]);
    assert_eq!(cur[0].done, 5);
}

#[test]
fn speculative_rows_are_rewritten_by_the_next_catch_up() {
    let d = 4;
    let mut tokens: Vec<u32> = vec![1, 7, 3, 9, 4, 2];
    let mut s = Stub::new(d);
    let mut cur = vec![MtpCursor::default()];
    let hid = hidden_for(&tokens, 0..5, d);
    draft_round(&mut s, &mut cur, &[DraftJob { slot: 0, tokens: &tokens, hidden: &hid, depth: 3 }]);
    // the trunk rejected every draft and sampled 8: positions 5 (spec row of round 1) must now hold a trunk-fed row
    tokens.push(8);
    let hid2 = hidden_for(&tokens, 5..6, d);
    let a = draft_round(&mut s, &mut cur, &[DraftJob { slot: 0, tokens: &tokens, hidden: &hid2, depth: 3 }]);
    // a drafter that never saw round 1's speculative rows
    let mut fresh = Stub::new(d);
    let mut c2 = vec![MtpCursor::default()];
    let hid_all = hidden_for(&tokens, 0..6, d);
    let b = draft_round(&mut fresh, &mut c2, &[DraftJob { slot: 0, tokens: &tokens, hidden: &hid_all, depth: 3 }]);
    assert_eq!(a, b);
}

#[test]
fn a_stream_drafts_the_same_alone_and_in_a_batch() {
    let d = 4;
    let seqs: Vec<Vec<u32>> = vec![vec![1, 7, 3, 9, 4, 2], vec![5, 5, 6], vec![2, 8, 1, 1, 0, 3, 3, 9]];
    let depths = [3usize, 2, 1];
    let hid: Vec<Vec<f32>> = seqs.iter().map(|t| hidden_for(t, 0..t.len() - 1, d)).collect();
    let mut s = Stub::new(d);
    let mut cur = vec![MtpCursor::default(); 3];
    let jobs: Vec<DraftJob> = (0..3).map(|i| DraftJob { slot: i, tokens: &seqs[i], hidden: &hid[i], depth: depths[i] }).collect();
    let together = draft_round(&mut s, &mut cur, &jobs);
    for i in 0..3 {
        let mut alone = Stub::new(d);
        let mut c = vec![MtpCursor::default(); 3];
        let one = draft_round(&mut alone, &mut c, &[DraftJob { slot: i, tokens: &seqs[i], hidden: &hid[i], depth: depths[i] }]);
        assert_eq!(together[i], one[0], "stream {i}");
        assert_eq!(together[i].as_ref().unwrap().tokens.len(), depths[i]);
    }
}

#[test]
fn the_row_bytes_are_the_settled_fp8_total() {
    assert_eq!(MTP_KV_ROW_BYTES, 660);
}
