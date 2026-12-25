//! Five-layer DFly2 query construction and target-cache reuse contracts.

use super::config::DflyConfig;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DflyMode {
    Exl3,
    Plain,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetBinding {
    pub draft: usize,
    pub target_kv: usize,
    pub target_index: usize,
    pub external_topk: usize,
    pub padded_indices: usize,
    pub has_draft_indexer: bool,
}

#[derive(Clone, Debug)]
pub struct TargetReuse {
    bindings: Vec<TargetBinding>,
}

impl TargetReuse {
    pub fn new(config: &DflyConfig) -> Result<Self, String> {
        if config.layers != 5
            || !matches!(config.predictions, 5 | 7)
            || config.target_kv_layers.len() != 5
            || config.target_index_layers.len() != 5
        {
            return Err("DFly2 requires exactly five draft layers and five or seven predictions".into());
        }
        let distinct: BTreeSet<usize> = config.target_kv_layers.iter().copied().collect();
        if distinct.len() != 5 || config.target_kv_layers != config.target_index_layers {
            return Err("DFly2 target KV/index layers must be identical and distinct".into());
        }
        let bindings = (0..5)
            .map(|draft| TargetBinding {
                draft,
                target_kv: config.target_kv_layers[draft],
                target_index: config.target_index_layers[draft],
                external_topk: config.target_index_topk,
                padded_indices: config.padded_index_entries(),
                has_draft_indexer: false,
            })
            .collect();
        Ok(Self { bindings })
    }

    pub fn bindings(&self) -> &[TargetBinding] {
        &self.bindings
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryBlock {
    pub tokens: Vec<u32>,
    pub positions: Vec<usize>,
}

impl QueryBlock {
    /// Query rows of one DFly block: the anchor token followed by mask tokens for the remaining slots. DFly2.0 has
    /// `predictions + 1` slots (anchor included); DFly2.1 with `sample_from_anchor` has `predictions` slots.
    pub fn new(anchor_token: u32, anchor_position: usize, config: &DflyConfig) -> Result<Self, String> {
        let slots = config.query_slots();
        if !matches!(config.predictions, 5 | 7) || !(2..=8).contains(&slots) {
            return Err("DFly2 query blocks contain an anchor and five or seven prediction slots".into());
        }
        let mut tokens = vec![config.mask_token_id; slots];
        tokens[0] = anchor_token;
        let positions = (0..slots).map(|j| anchor_position + j).collect();
        Ok(Self { tokens, positions })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CacheMetadata {
    pub ptr: u64,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub dtype: &'static str,
    pub rope_theta: f64,
    pub tp_heads: usize,
}

pub struct CacheAlias {
    #[allow(dead_code)]
    target: CacheMetadata,
    #[allow(dead_code)]
    draft: CacheMetadata,
    enabled: bool,
}

impl CacheAlias {
    pub fn new(target: CacheMetadata, draft: CacheMetadata) -> Result<Self, String> {
        if target != draft {
            return Err(format!("DFly cache alias metadata mismatch: target {target:?}, draft {draft:?}"));
        }
        Ok(Self { target, draft, enabled: true })
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Historical target KV/index remain readable, while DFly writes its six
    /// newly projected positions rather than recomputing target history.
    pub fn disable_for_query_block(&mut self) {
        self.enabled = false;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DflyState {
    pub hidden: Vec<f32>,
    pub carry: Vec<f32>,
}

impl DflyState {
    pub fn new(hidden: Vec<f32>) -> Self {
        let carry = vec![0.0; hidden.len()];
        Self { hidden, carry }
    }

    /// `z=h+s_prev`, `r=z`, `s=attn(R_input(z))+r`, `h'=FFN(R_post(s))`.
    pub fn block(self, attention: impl FnOnce(&[f32]) -> Vec<f32>, ffn: impl FnOnce(&[f32]) -> Vec<f32>) -> Self {
        let z: Vec<f32> = self.hidden.iter().zip(&self.carry).map(|(h, s)| h + s).collect();
        let carry: Vec<f32> = attention(&z).iter().zip(&z).map(|(a, r)| a + r).collect();
        assert_eq!(carry.len(), self.hidden.len(), "DFly attention width changed");
        let hidden = ffn(&carry);
        assert_eq!(hidden.len(), self.hidden.len(), "DFly FFN width changed");
        Self { hidden, carry }
    }

    pub fn final_pre_norm(&self) -> Vec<f32> {
        self.hidden.iter().zip(&self.carry).map(|(h, s)| h + s).collect()
    }
}

/// DFly2.1 `fuse012`: add `gate * fused` to slot 0, `gate1 * fused` to slot 1 (when the block has one) and
/// `gate2 * fused` to slot 2 (when the block has one). `fused` is `eh_proj(cat(enorm(anchor), hnorm(target_hidden)))`.
pub fn apply_fuse012_ref(
    slots: &mut [Vec<f32>],
    fused: &[f32],
    gate: &[f32],
    gate1: Option<&[f32]>,
    gate2: Option<&[f32]>,
) -> Result<(), String> {
    let d = fused.len();
    if gate.len() != d || gate1.is_some_and(|g| g.len() != d) || gate2.is_some_and(|g| g.len() != d) {
        return Err("fuse012 gate width differs from the fused hidden".into());
    }
    if slots.is_empty() || slots.iter().any(|s| s.len() != d) {
        return Err("fuse012 slots do not match the fused hidden width".into());
    }
    for (slot, g) in [(0usize, Some(gate)), (1, gate1), (2, gate2)] {
        let Some(g) = g else { continue };
        let Some(row) = slots.get_mut(slot) else { continue };
        for ((r, &f), &g) in row.iter_mut().zip(fused).zip(g) {
            *r += g * f;
        }
    }
    Ok(())
}

fn rmsnorm_ref(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    if x.len() != weight.len() {
        return Err(format!("rmsnorm width {} != weight {}", x.len(), weight.len()));
    }
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    Ok(x.iter().zip(weight).map(|(&v, &w)| v * inv * w).collect())
}

fn linear_ref(x: &[f32], weight: &[f32], out: usize, inp: usize) -> Result<Vec<f32>, String> {
    if x.len() != inp || weight.len() != out * inp {
        return Err(format!("linear shape mismatch: x {} weight {} for {out}x{inp}", x.len(), weight.len()));
    }
    Ok((0..out).map(|o| weight[o * inp..(o + 1) * inp].iter().zip(x).map(|(&w, &v)| w * v).sum()).collect())
}

/// DFly2.1 logit correction reference: `corrected = logits + out_proj(slot_scale * down_proj(swiglu(gate_proj(combined)) * up_proj(combined)))`
/// with `combined = cat(hidden_norm(h), embed_norm(E(prev)))`. `logits` is updated in place; the returned vector is the
/// rank-wide `low` that the confidence head also consumes.
#[allow(clippy::too_many_arguments)]
pub fn apply_logit_correction_ref(
    logits: &mut [f32],
    hidden: &[f32],
    prev_embed: &[f32],
    hidden_norm: &[f32],
    embed_norm: &[f32],
    gate_proj: &[f32],
    up_proj: &[f32],
    down_proj: &[f32],
    out_proj: &[f32],
    slot_scale: f32,
    rank: usize,
    intermediate: usize,
    eps: f32,
) -> Result<Vec<f32>, String> {
    let d = hidden.len();
    if prev_embed.len() != d || hidden_norm.len() != d || embed_norm.len() != d {
        return Err("logit correction: hidden, embedding and norms must share the hidden width".into());
    }
    let hn = rmsnorm_ref(hidden, hidden_norm, eps)?;
    let en = rmsnorm_ref(prev_embed, embed_norm, eps)?;
    let combined: Vec<f32> = hn.into_iter().chain(en).collect();
    let gate = linear_ref(&combined, gate_proj, intermediate, 2 * d)?;
    let up = linear_ref(&combined, up_proj, intermediate, 2 * d)?;
    let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let mut low = linear_ref(&act, down_proj, rank, intermediate)?;
    for v in &mut low {
        *v *= slot_scale;
    }
    let delta = linear_ref(&low, out_proj, logits.len(), rank)?;
    for (l, d) in logits.iter_mut().zip(delta) {
        *l += d;
    }
    Ok(low)
}

/// Hidden correction for slots 1..=5, in order. Slot 0 is neither corrected
/// nor emitted; each next correction embeds the token just sampled.
pub fn correct_and_sample(
    anchor_token: u32,
    hbar: &[Vec<f32>],
    embed: impl Fn(u32) -> Vec<f32>,
    correction: impl Fn(&[f32], &[f32]) -> Vec<f32>,
    sample: impl Fn(&[f32]) -> u32,
) -> Result<Vec<u32>, String> {
    if hbar.len() != 6 {
        return Err(format!("DFly correction needs six hidden slots, got {}", hbar.len()));
    }
    let mut previous = anchor_token;
    let mut drafts = Vec::with_capacity(5);
    for hidden in &hbar[1..] {
        let previous_embedding = embed(previous);
        let delta = correction(hidden, &previous_embedding);
        if delta.len() != hidden.len() {
            return Err("DFly hidden-correction width differs from h_bar".into());
        }
        let corrected: Vec<f32> = hidden.iter().zip(&delta).map(|(h, d)| h + d).collect();
        previous = sample(&corrected);
        drafts.push(previous);
    }
    Ok(drafts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::config::HyV4FlashConfig;

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap()
    }

    fn config_hy41() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config_hy41.json")).unwrap()).unwrap()
    }

    #[test]
    fn hy41_query_block_has_seven_anchor_sampled_slots() {
        let c = config_hy41();
        let reuse = TargetReuse::new(&c.dfly).unwrap();
        assert_eq!(reuse.bindings().len(), 5);
        assert!(reuse.bindings().iter().all(|b| b.external_topk == 2_048 && b.padded_indices == 2_176));
        let q = QueryBlock::new(99, 123, &c.dfly).unwrap();
        assert_eq!(q.tokens, [99, 120009, 120009, 120009, 120009, 120009, 120009]);
        assert_eq!(q.positions, [123, 124, 125, 126, 127, 128, 129]);
        // Hy4.0 stays a six-row block (anchor plus five predictions).
        let c0 = config();
        assert_eq!(QueryBlock::new(99, 123, &c0.dfly).unwrap().tokens.len(), 6);
    }

    #[test]
    fn fuse012_adds_the_gated_fused_row_to_slots_zero_one_and_two() {
        let mut slots = vec![vec![0.0f32; 2]; 3];
        let fused = [2.0, -4.0];
        let gate = [1.0, 0.5];
        let gate1 = [0.25, 2.0];
        let gate2 = [-1.0, 0.5];
        apply_fuse012_ref(&mut slots, &fused, &gate, Some(&gate1), Some(&gate2)).unwrap();
        assert_eq!(slots[0], [2.0, -2.0]);
        assert_eq!(slots[1], [0.5, -8.0]);
        assert_eq!(slots[2], [-2.0, -2.0]);
        // A block of one slot only updates slot 0.
        let mut one = vec![vec![0.0f32; 2]];
        apply_fuse012_ref(&mut one, &fused, &gate, Some(&gate1), Some(&gate2)).unwrap();
        assert_eq!(one[0], [2.0, -2.0]);
    }

    #[test]
    fn logit_correction_reference_matches_the_low_rank_equation() {
        // hidden=embed=[1, -1], unit norms, one hidden intermediate and rank 1, vocab 3.
        let hidden = [1.0f32, -1.0];
        let prev = [1.0f32, -1.0];
        let norm = [1.0f32, 1.0];
        // combined = [1,-1,1,-1]; gate_proj = up_proj = [1,0,1,0] -> 2 each.
        let gate_proj = [1.0f32, 0.0, 1.0, 0.0];
        let up_proj = [1.0f32, 0.0, 1.0, 0.0];
        // silu(2) * 2, down_proj picks intermediate 0, scaled by slot_scale 0.5.
        let down_proj = [1.0f32];
        let out_proj = [1.0f32, 1.0, -1.0]; // vocab 3 x rank 1
        let mut logits = [0.1f32, 0.2, 0.3];
        let low = apply_logit_correction_ref(
            &mut logits,
            &hidden,
            &prev,
            &norm,
            &norm,
            &gate_proj,
            &up_proj,
            &down_proj,
            &out_proj,
            0.5,
            1,
            1,
            0.0,
        )
        .unwrap();
        let silu2 = 2.0 / (1.0 + (-2.0f32).exp());
        let low0 = 0.5 * silu2 * 2.0;
        assert!((low[0] - low0).abs() < 1e-6, "low {low:?}");
        assert!((logits[0] - (0.1 + low0)).abs() < 1e-5);
        assert!((logits[1] - (0.2 + low0)).abs() < 1e-5);
        assert!((logits[2] - (0.3 - low0)).abs() < 1e-5);
    }

    #[test]
    fn target_reuse_pairs_all_five_layers_and_query_slots() {
        let c = config();
        let reuse = TargetReuse::new(&c.dfly).unwrap();
        let pairs: Vec<(usize, usize, usize)> = reuse.bindings().iter().map(|b| (b.draft, b.target_kv, b.target_index)).collect();
        assert_eq!(pairs, [(0, 25, 25), (1, 29, 29), (2, 33, 33), (3, 37, 37), (4, 41, 41)]);
        assert!(reuse.bindings().iter().all(|b| b.external_topk == 2_048 && b.padded_indices == 2_176));
        assert!(!reuse.bindings().iter().any(|b| b.has_draft_indexer));
        let q = QueryBlock::new(99, 123, &c.dfly).unwrap();
        assert_eq!(q.tokens, [99, 120009, 120009, 120009, 120009, 120009]);
        assert_eq!(q.positions, [123, 124, 125, 126, 127, 128]);
    }

    #[test]
    fn alias_requires_identical_metadata_and_is_disabled_for_query_writes() {
        let c = config();
        let meta = CacheMetadata {
            ptr: 0x1000,
            shape: vec![2, 16],
            strides: vec![16, 1],
            dtype: "BF16",
            rope_theta: 10_000_000.0,
            tp_heads: 32,
        };
        let mut alias = CacheAlias::new(meta.clone(), meta.clone()).unwrap();
        assert!(alias.enabled());
        alias.disable_for_query_block();
        assert!(!alias.enabled());
        let mut wrong = meta.clone();
        wrong.strides[1] = 2;
        assert!(CacheAlias::new(meta.clone(), wrong).is_err());
        let mut wrong_rope = meta.clone();
        wrong_rope.rope_theta = 10_000.0;
        assert!(CacheAlias::new(meta, wrong_rope).is_err());
        let _ = &c;
    }

    #[test]
    fn five_blocks_use_ordinary_residual_and_correction_consumes_sampled_previous_tokens() {
        let mut state = DflyState::new(vec![1.0, 2.0]);
        for _ in 0..5 {
            state = state.block(|z| vec![1.0; z.len()], |z| z.iter().map(|x| 2.0 * x).collect());
        }
        assert_eq!(state.hidden, vec![404.0, 566.0]);
        assert_eq!(state.carry, vec![202.0, 283.0]);
        assert_eq!(state.final_pre_norm(), vec![606.0, 849.0]);
        let hbar = vec![vec![0.0]; 6];
        let drafts =
            correct_and_sample(99, &hbar, |token| vec![token as f32], |_, embed| embed.to_vec(), |hidden| hidden[0] as u32 + 1)
                .unwrap();
        assert_eq!(drafts, [100, 101, 102, 103, 104]);
    }
}
