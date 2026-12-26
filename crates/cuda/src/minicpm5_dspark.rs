//! The MiniCPM5 DSpark draft's attention: a composition of the target's kernels, not a new kernel.
//!
//! The draft's attention geometry is exactly the target's — 32 query heads over 2 KV heads of 128, bf16 paged KV at
//! 256 tokens a page, `1/sqrt(128)` scaling — because the draft checkpoint was trained as a miniature of the same
//! attention block. What differs is only *which keys a query row may see*: the draft is the non-causal DSpark block
//! attention, where every query row of a 7-row draft block attends over the committed context **and the whole block**
//! (the reference DSpark draft — and MiniCPM-V-4.7's, `families::minicpmv4_7::dspark` — does the same at block 15).
//!
//! The composed mechanism, proven in the v4.7 integration:
//!
//! * every row's K/V is written at its **true** absolute position ([`crate::minicpm5_attn::kv_write`], which is
//!   position-agnostic — it writes the row it is given at the position it is given);
//! * the query rows are then run through [`crate::minicpm5_attn::decode`] with every row's position bound set to the
//!   block's last position (`P + BLOCK - 1` where `P` is the committed length). The kernel's visibility rule is
//!   "keys `0..=pos`", so the whole block is visible to every block row — non-causal attention — while nothing past
//!   the block ever participates. RoPE is not inside the attention kernel: the query and key rows carry their true
//!   positions' rotation from the prep step ([`crate::glue::attn_prep`]), so the attention positions are visibility
//!   bounds and nothing else.
//!
//! Because the kernel is causal only through its position bound, this composition *is* the DSpark block attention
//! exactly, and it inherits the target kernel's fixed-order split-K arithmetic, its bit-exact host mirror
//! ([`crate::minicpm5_attn::cpu`]) and its row invariance — no new CUDA is compiled, and the numerics gate of
//! `crates/cuda/tests/minicpm5_dspark_attn.rs` pins the composition rather than a duplicate kernel. (The port plan's
//! original sketch assumed a fork of the inkling2 kernels; reusing the target kernel is strictly more faithful — same
//! head geometry, same page layout, already bitwise-gated — and drops a whole kernel file. REPORT.md carries the
//! deviation note.)
//!
//! What this module adds on the host side:
//!
//! * [`host::block_attention_ref`]: an independent plain-fp32 reference of the *semantics* (non-causal softmax
//!   attention over the visible keys of a paged bf16 cache), used by the test to validate that the composition
//!   attends over exactly the committed context plus the whole block — the bit mirror validates the transcription,
//!   this validates the meaning;
//! * the visibility-bound helpers the draft uses to build its row indices.

/// One stream's attention workspace rows: the DSpark block length. MiniCPM5's draft config fixes `block_size` 7, and
/// the draft runs one launch per stream so the split-K workspace scales with seven rows rather than the whole batch.
pub const BLOCK_ROWS: usize = 7;

/// The visibility bound every row of a draft block carries: the block's last true position. `committed` is the number
/// of committed tokens (the anchor sits at position `committed`), and the block covers positions
/// `committed..committed + block`.
pub fn block_visibility(committed: usize, block: usize) -> usize {
    committed + block - 1
}

/// The split-K workspace bytes of one stream's block attention at positions below `max_context`
/// ([`crate::minicpm5_attn::decode_workspace_bytes`] at [`BLOCK_ROWS`] rows).
pub fn block_workspace_bytes(max_context: usize) -> usize {
    crate::minicpm5_attn::decode_workspace_bytes(BLOCK_ROWS, max_context)
}

pub mod host {
    //! The independent plain-fp32 reference of the draft attention's semantics. Nothing here mirrors the kernel's
    //! fixed reduction order — that is [`crate::minicpm5_attn::cpu`]'s job — so agreement with the device within a
    //! bf16 tolerance pins the *meaning* (which keys participate), and bitwise agreement with the mirror pins the
    //! arithmetic.

    use crate::minicpm5_attn::{bf16_to_f32, f32_to_bf16, BLOCK_TOKENS, HEADS, HEAD_DIM, KV_HEADS};

    /// Non-causal softmax attention of `rows` query rows over a paged bf16 cache, plain fp32 arithmetic.
    ///
    /// `q` is `[rows][32][128]` bf16; `k_cache`/`v_cache` are the pool planes (`[page][256][2][128]` bf16); `table`
    /// is `slots × max_blocks` row-major with -1 for unused entries; `slots`/`vis` give each row's slot and visibility
    /// bound (keys `0..=vis` participate). Keys on a -1 page read as zeros, exactly as the kernel's page walk reads
    /// them. Returns `[rows][32][128]` bf16.
    pub fn block_attention_ref(
        q: &[u16],
        k_cache: &[u16],
        v_cache: &[u16],
        table: &[i32],
        max_blocks: usize,
        slots: &[i32],
        vis: &[i32],
    ) -> Vec<u16> {
        let rows = slots.len();
        assert_eq!(vis.len(), rows);
        assert!(q.len() >= rows * HEADS * HEAD_DIM);
        let mut out = vec![0u16; rows * HEADS * HEAD_DIM];
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for r in 0..rows {
            let slot = slots[r] as usize;
            let keys = vis[r].max(-1) + 1;
            for h in 0..HEADS {
                let kvh = h / 16; // contiguous GQA grouping: q heads 0..15 use KV head 0, 16..31 KV head 1
                let mut acc = [0f32; HEAD_DIM];
                let mut m = f32::NEG_INFINITY;
                let mut l = 0f32;
                for t in 0..keys as usize {
                    let page = table[slot * max_blocks + t / BLOCK_TOKENS];
                    let (ko, vo) = if page < 0 {
                        (0, 0)
                    } else {
                        let off = (page as usize * BLOCK_TOKENS + t % BLOCK_TOKENS) * KV_HEADS * HEAD_DIM + kvh * HEAD_DIM;
                        (off, off)
                    };
                    let mut score = 0f32;
                    for d in 0..HEAD_DIM {
                        let kf = if page < 0 { 0.0 } else { bf16_to_f32(k_cache[ko + d]) };
                        score += bf16_to_f32(q[(r * HEADS + h) * HEAD_DIM + d]) * kf;
                    }
                    score *= scale;
                    let nm = m.max(score);
                    let factor = if m.is_finite() { (m - nm).exp() } else { 0.0 };
                    let p = (score - nm).exp();
                    l = l * factor + p;
                    for d in 0..HEAD_DIM {
                        let vf = if page < 0 { 0.0 } else { bf16_to_f32(v_cache[vo + d]) };
                        acc[d] = acc[d] * factor + p * vf;
                    }
                    m = nm;
                }
                for d in 0..HEAD_DIM {
                    out[(r * HEADS + h) * HEAD_DIM + d] = f32_to_bf16(if l > 0.0 { acc[d] / l } else { 0.0 });
                }
            }
        }
        out
    }
}
