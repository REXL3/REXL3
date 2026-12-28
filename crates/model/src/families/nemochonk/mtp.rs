//! The NemoChonk MTP drafter (`mtp_nemochonk`): one MTP block, run at depth 1 to 3 on the same weights, as the profile's speculative
//! drafter. This module is the family-side glue: the order of the block's arithmetic, which hidden row and token feed each depth, which
//! cache rows a round writes and which it may overwrite, and the shape of the answer the engine's `Backend::draft_batch` returns.
//! The arithmetic it calls (the block's sparse attention, its latent MoE, the trunk head, the FP8 activation rounding) comes through
//! [`MtpOps`], so the sparse-attention and MoE kernels plug in when they land and the glue is tested now against stubs.
//!
//! # The step (one depth, one row)
//!
//! Written from the reference's arithmetic as REXL3's teacher states it (`gb_quant::nemochonk::teacher::mtp`, read against
//! Mistral's vLLM fork, which is a reference only). For a row at position `P` with hidden row `h` and token `t`:
//!
//! 1. `x0 = mtp_linear . q8([rms(embed(t), mtp_norm_e) ; rms(h, mtp_norm_h)])`: an FP8 linear of the FP8-rounded concatenation,
//!    BF16 out;
//! 2. `A = DSA(rms(x0, attention_norm))` over the block's own cache (class [`KvClass::Mtp`]), writing the row at `P`;
//! 3. `s = x0 + A` in fp32; the residual keeps `r1 = bf16(s)`; the shared expert reads `q8(rms(s, ffn_norm))` (the norm of the
//!    **unrounded** sum); the router and routed experts read `rms(x0, shortcut_moe_pre_norm)` (the block's input, not `s`);
//! 4. `f = bf16(routed + shared) + r1`; the output is `o = rms(f, mtp_norm)`, and the trunk's head turns `o` into logits.
//!
//! A checkpoint that does not quantize its linears ([`MtpOps::fp8_linears`]) has no `q8` in 1 and 3, and a model without the MoE
//! shortcut ([`MtpOps::shortcut`]) gives the routed experts `rms(s, ffn_norm)` too.
//!
//! The logits at `P` predict the token at `P + 2`. `rms` is the plain RMS norm ([`rms_plain`]).
//!
//! # The chain (settled with the teacher lane, ARCHITECTURE.md section 13)
//!
//! - Depth 1 at `P`: `h` = the trunk's output row at `P` after the final norm, `t` = the committed token at `P + 1`.
//! - Depth `k > 1` at `P + k - 1`: `h` = the previous depth's output `o` (after `mtp_norm`), `t` = the previous depth's pick.
//!
//! # Cache rows
//!
//! The block's cache holds one row per position. A row written from a trunk hidden row is final; a row written at depth 2 or 3 is
//! speculative (its `h` is a draft output) and is overwritten, by position, by the next round's catch-up, which re-runs depth 1 over
//! every newly committed position with the trunk's own rows ([`MtpCursor::plan`]). Nothing is copied or rolled back: a rejection only
//! means those positions are rewritten. A row is FP8 (`528 + 132 = 660` bytes a token, [`MTP_KV_ROW_BYTES`]): the reference writes the
//! block's rows in the model's one cache format whatever `params.json` says (teacher, step 1 on held-out rows, FP8 vs BF16 rows: KL
//! 2.7e-3). `config::DrafterKv` can keep BF16 K and V rows instead (1,024 + 132 bytes).
//!
//! # Drafts are never output
//!
//! The engine verifies every draft with the trunk and commits the trunk's own tokens, so this module can change speed, never bytes.
//! The picks are greedy (the head's argmax) at every temperature; the engine's verifier decides acceptance.

use gb_engine::Proposal;

/// Bytes of one MTP cache row for one token in the default form: FP8 K and V with their scales (528) and the FP8 indexer key with its scale (132).
pub const MTP_KV_ROW_BYTES: usize = 528 + 132;

/// The deepest chain the drafter runs (`params.json` `mtp.depth`; the profile drafts at most this many tokens a round).
pub const MAX_DEPTH: usize = 8;

/// `x` rounded to bfloat16 (nearest, ties to even) and widened back to f32. NaN stays NaN.
#[inline]
pub fn bf16(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let b = x.to_bits();
    let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(r)
}

/// The plain RMS norm the block uses everywhere: `bf16(bf16(x * r) * w)` with `r = 1 / sqrt(mean(x^2) + eps)`, the mean summed in
/// order in f32 (the host reference; a kernel must match its bits).
pub fn rms_plain(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let var = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (var + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(w) {
        *o = bf16(bf16(v * r) * w);
    }
}

/// The block's RMS norms, by weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// `mtp_norm_h`, on the incoming hidden row.
    Hidden,
    /// `mtp_layers.0.attention_norm`.
    Attention,
    /// `mtp_layers.0.ffn_norm`, on the unrounded `x0 + A`.
    Ffn,
    /// `mtp_layers.0.shortcut_moe_pre_norm`, on `x0`.
    Shortcut,
    /// `mtp_norm`, the block's output.
    Out,
}

/// Which cache a sparse-attention call reads and writes: a trunk attention layer or the drafter's block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvClass {
    Trunk(usize),
    Mtp,
}

/// One row of a step: the stream's slot, the position its cache row is written at, its token and its incoming hidden row, and
/// whether its pick is wanted (a catch-up row that only fills the cache skips the head: [`NO_PICK`]).
#[derive(Debug, Clone, PartialEq)]
pub struct StepRow {
    pub slot: usize,
    pub position: usize,
    pub token: u32,
    pub h: Vec<f32>,
    pub pick: bool,
}

/// The pick of a row that did not ask for one (its margin is NaN).
pub const NO_PICK: u32 = u32::MAX;

/// What a step gives for one row: the block output `o` (after `mtp_norm`), the head's pick and how far it is ahead of the runner-up
/// (raw logit gap).
#[derive(Debug, Clone, PartialEq)]
pub struct StepOut {
    pub o: Vec<f32>,
    pub pick: u32,
    pub margin: f32,
}

/// The arithmetic the step calls, row-major over `n` rows of width [`MtpOps::dim`]. Every entry point must give each row the bits
/// it gives that row alone (no batch-dependent reduction), so a stream's drafts never depend on the other streams in the round.
///
/// - `attention` is the sparse-attention layer's entry point (lane E) with the cache class and each row's slot and write position;
/// - `moe_routed` / `moe_shared` are the latent MoE's entry points (lane B) for the MTP block's weights (`mtp_layers.0.*`);
/// - `head` is the trunk's output head and `act_quant` the model's FP8 activation rounding (1 x 32 blocks, power-of-two scales).
pub trait MtpOps {
    fn dim(&self) -> usize;
    /// Whether the checkpoint quantizes its linears: their inputs are then FP8-rounded first.
    fn fp8_linears(&self) -> bool {
        true
    }
    /// Whether the routed experts read `rms(x0, shortcut_moe_pre_norm)`; without the shortcut they read the shared expert's input.
    fn shortcut(&self) -> bool {
        true
    }
    /// `rms(embed(token), mtp_norm_e)` for each token, `[n, dim]`.
    fn embed_norm(&mut self, tokens: &[u32]) -> Vec<f32>;
    /// `rms(x, norm)` row by row.
    fn norm(&mut self, norm: Norm, x: &[f32]) -> Vec<f32>;
    /// The FP8 activation rounding, in place, rows of `width`.
    fn act_quant(&mut self, x: &mut [f32], width: usize);
    /// `mtp_linear` on `[n, 2 * dim]` (FP8 weight), BF16 out `[n, dim]`.
    fn mtp_linear(&mut self, cat: &[f32]) -> Vec<f32>;
    /// Sparse attention of `x` (`[n, dim]`, already normed) for `rows` (slot, write position), in cache `class`.
    fn attention(&mut self, class: KvClass, rows: &[(usize, usize)], x: &[f32]) -> Vec<f32>;
    /// The routed experts of the MTP block on the shortcut input, `[n, dim]`.
    fn moe_routed(&mut self, shortcut: &[f32]) -> Vec<f32>;
    /// The shared expert of the MTP block on the FP8-rounded feed-forward input, `[n, dim]`.
    fn moe_shared(&mut self, n2: &[f32]) -> Vec<f32>;
    /// The trunk head's argmax of each row and the gap to the runner-up logit (only the rows whose pick is wanted).
    fn head(&mut self, o: &[f32]) -> Vec<(u32, f32)>;
}

/// One depth of the block for every row in `rows` (any mix of streams), in the order the module comment states.
pub fn step<O: MtpOps>(ops: &mut O, rows: &[StepRow]) -> Vec<StepOut> {
    let d = ops.dim();
    let n = rows.len();
    if n == 0 {
        return vec![];
    }
    let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
    let e = ops.embed_norm(&tokens);
    let mut hin = Vec::with_capacity(n * d);
    for r in rows {
        assert_eq!(r.h.len(), d, "a hidden row is {} wide, the model is {d}", r.h.len());
        hin.extend_from_slice(&r.h);
    }
    let h = ops.norm(Norm::Hidden, &hin);
    drop(hin);
    let mut cat = Vec::with_capacity(n * 2 * d);
    for (er, hr) in e.chunks_exact(d).zip(h.chunks_exact(d)) {
        cat.extend_from_slice(er);
        cat.extend_from_slice(hr);
    }
    let fp8 = ops.fp8_linears();
    if fp8 {
        ops.act_quant(&mut cat, 2 * d);
    }
    let x0 = ops.mtp_linear(&cat);
    drop(cat);
    let at_in = ops.norm(Norm::Attention, &x0);
    let place: Vec<(usize, usize)> = rows.iter().map(|r| (r.slot, r.position)).collect();
    let att = ops.attention(KvClass::Mtp, &place, &at_in);
    let sum: Vec<f32> = x0.iter().zip(&att).map(|(x, a)| x + a).collect();
    let mut n2 = ops.norm(Norm::Ffn, &sum);
    let r1: Vec<f32> = sum.iter().map(|v| bf16(*v)).collect();
    // without the shortcut the routed experts read the norm itself, before any rounding
    let routed_in = if ops.shortcut() { ops.norm(Norm::Shortcut, &x0) } else { n2.clone() };
    if fp8 {
        ops.act_quant(&mut n2, d);
    }
    let routed = ops.moe_routed(&routed_in);
    let shared = ops.moe_shared(&n2);
    let fin: Vec<f32> = routed.iter().zip(&shared).zip(&r1).map(|((x, y), r)| bf16(x + y) + r).collect();
    let o = ops.norm(Norm::Out, &fin);
    let wanted: Vec<f32> = o.chunks_exact(d).zip(rows).filter(|(_, r)| r.pick).flat_map(|(o, _)| o.iter().copied()).collect();
    let mut picks = if wanted.is_empty() { vec![] } else { ops.head(&wanted) }.into_iter();
    o.chunks_exact(d)
        .zip(rows)
        .map(|(o, r)| {
            let (pick, margin) = if r.pick { picks.next().expect("one pick a wanted row") } else { (NO_PICK, f32::NAN) };
            StepOut { o: o.to_vec(), pick, margin }
        })
        .collect()
}

/// Where a stream's drafter cache stands: rows below `done` were written from the trunk's own hidden rows and are final.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpCursor {
    pub done: usize,
}

/// What one round runs for one stream whose sequence holds `len` tokens (the last one sampled, its hidden row not computed yet).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundPlan {
    /// Positions `P` that run depth 1 with the trunk's row at `P` and the token at `P + 1`. The last one (`len - 2`) is the round's
    /// first draft; the others only fill the cache (they follow an accepted run, or a prefill).
    pub catch_up: std::ops::Range<usize>,
    /// Positions of depths 2..: `len - 1`, `len`, ... (speculative rows, rewritten next round).
    pub spec: Vec<usize>,
}

impl MtpCursor {
    /// The round for a sequence of `len` tokens drafting `depth` tokens. `None` when there is nothing to draft from (`len < 2`).
    pub fn plan(&self, len: usize, depth: usize) -> Option<RoundPlan> {
        if len < 2 || depth == 0 {
            return None;
        }
        let last = len - 2;
        let start = self.done.min(last);
        Some(RoundPlan { catch_up: start..last + 1, spec: (1..depth.min(MAX_DEPTH)).map(|k| last + k).collect() })
    }
    /// After a round on `len` tokens: every row up to `len - 2` is final.
    pub fn finish(&mut self, len: usize) {
        self.done = len.saturating_sub(1);
    }
    /// The sequence was cut to `len` tokens (a prefix-cache restore or a cancelled tail): rows from `len - 1` on are no longer final.
    pub fn truncate(&mut self, len: usize) {
        self.done = self.done.min(len.saturating_sub(1));
    }
}

/// One stream's request to the drafter: its sequence, the trunk's hidden rows for the catch-up positions (`[catch_up.len(), dim]`,
/// in position order), and how many tokens it wants.
pub struct DraftJob<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub hidden: &'a [f32],
    pub depth: usize,
}

/// One round of drafting for several streams: the catch-up rows of every stream go through depth 1 together, then each deeper depth
/// runs once for every stream still drafting. Returns one proposal per job (`None` when a job has nothing to draft from) and moves
/// each stream's cursor.
pub fn draft_round<O: MtpOps>(ops: &mut O, cursors: &mut [MtpCursor], jobs: &[DraftJob<'_>]) -> Vec<Option<Proposal>> {
    let d = ops.dim();
    let plans: Vec<Option<RoundPlan>> = jobs.iter().map(|j| cursors[j.slot].plan(j.tokens.len(), j.depth)).collect();
    // depth 1: every catch-up row of every stream
    let mut rows = vec![];
    let mut last_of = vec![None; jobs.len()];
    for (i, (j, p)) in jobs.iter().zip(&plans).enumerate() {
        let Some(p) = p else { continue };
        assert_eq!(
            j.hidden.len(),
            p.catch_up.len() * d,
            "slot {}: {} hidden values for {} catch-up rows",
            j.slot,
            j.hidden.len(),
            p.catch_up.len()
        );
        for (k, pos) in p.catch_up.clone().enumerate() {
            rows.push(StepRow {
                slot: j.slot,
                position: pos,
                token: j.tokens[pos + 1],
                h: j.hidden[k * d..(k + 1) * d].to_vec(),
                pick: pos + 1 == p.catch_up.end,
            });
        }
        last_of[i] = Some(rows.len() - 1);
    }
    let first = step(ops, &rows);
    drop(rows);
    let mut out: Vec<Option<Proposal>> = jobs.iter().map(|_| None).collect();
    let mut live: Vec<(usize, StepOut)> = vec![];
    for (i, at) in last_of.iter().enumerate() {
        if let Some(at) = at {
            let s = first[*at].clone();
            out[i] = Some(Proposal { tokens: vec![s.pick], margin: vec![s.margin], ..Default::default() });
            live.push((i, s));
        }
    }
    // depths 2..: one step for every stream that wants another token
    for k in 1..MAX_DEPTH {
        live.retain(|(i, _)| plans[*i].as_ref().is_some_and(|p| p.spec.len() >= k));
        if live.is_empty() {
            break;
        }
        let rows: Vec<StepRow> = live
            .iter()
            .map(|(i, prev)| {
                let p = plans[*i].as_ref().unwrap();
                StepRow { slot: jobs[*i].slot, position: p.spec[k - 1], token: prev.pick, h: prev.o.clone(), pick: true }
            })
            .collect();
        let next = step(ops, &rows);
        for ((i, prev), s) in live.iter_mut().zip(next) {
            let pr = out[*i].as_mut().unwrap();
            pr.tokens.push(s.pick);
            pr.margin.push(s.margin);
            *prev = s;
        }
    }
    for (j, p) in jobs.iter().zip(&plans) {
        if p.is_some() {
            cursors[j.slot].finish(j.tokens.len());
        }
    }
    out
}
