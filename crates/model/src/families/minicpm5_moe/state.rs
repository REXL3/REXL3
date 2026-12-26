//! The persistent device state of a MiniCPM5-MoE engine: paged bf16 K/V of all 28 attention layers.
//!
//! MiniCPM5 is a pure-attention model. There is no recurrent state, no convolution history, no per-slot state buffer and
//! no window replay record: a sequence's whole persistent state is the set of KV pages its page table names. This makes
//! the accounting unusually direct — one 256-token page of one layer holds K and V of `2 x 128` bf16, and all 28 layers
//! hold one such page pair per pool page.

use super::config::MiniCpm5MoeConfig;
use crate::error::ModelError;
use gb_cuda::minicpm5_attn::{KvPool, BLOCK_TOKENS, HEAD_DIM, KV_HEADS};

/// bf16 bytes of one token of K and V across every layer: `28 x 2 x 2 x 128 x 2 = 28,672`.
pub fn kv_bytes_per_token(cfg: &MiniCpm5MoeConfig) -> u64 {
    cfg.layers as u64 * 2 * KV_HEADS as u64 * HEAD_DIM as u64 * 2
}

/// Device bytes of one pool page across every layer.
pub fn kv_bytes_per_page(cfg: &MiniCpm5MoeConfig) -> u64 {
    kv_bytes_per_token(cfg) * BLOCK_TOKENS as u64
}

pub struct ModelState {
    pub slots: usize,
    /// KV pages (256 tokens each), shared by every slot and every layer.
    pub kv_pages: usize,
    /// Paged K/V pools in layer order.
    pub kv: Vec<KvPool>,
}

/// What the device holds, by allocation kind. Pure attention has only `kv_target`; the zero recurrent items are explicit
/// in tests rather than silent omissions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateBytes {
    pub kv_target: u64,
}

impl ModelState {
    /// Allocate the KV pools of `slots` sequence slots over a shared pool of `kv_pages` pages. `slots` does not change the
    /// device bytes (page tables are small and model-owned); it is retained because admission and the block table are
    /// per-slot state.
    pub fn alloc(cfg: &MiniCpm5MoeConfig, slots: usize, kv_pages: usize) -> Result<Self, ModelError> {
        if cfg.hidden != 2048 || cfg.heads != 32 || cfg.kv_heads != KV_HEADS || cfg.head_dim != HEAD_DIM {
            return Err(ModelError::Config(format!(
                "attention {} query x {} KV heads of {} at hidden {} (the cache is laid out for 32 x {KV_HEADS} of {HEAD_DIM} at hidden 2048)",
                cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.hidden
            )));
        }
        if slots == 0 || kv_pages == 0 {
            return Err(ModelError::Config(format!("state of {slots} slots and {kv_pages} KV pages")));
        }
        let kv = (0..cfg.layers).map(|_| KvPool::new(kv_pages)).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { slots, kv_pages, kv })
    }

    /// Bytes the device really holds.
    pub fn bytes(&self) -> StateBytes {
        StateBytes { kv_target: self.kv.iter().map(|p| (p.k.bytes() + p.v.bytes()) as u64).sum() }
    }

    /// The bytes [`Self::alloc`] asks for, without a device. Used by host-only plan tests.
    pub fn planned_bytes(cfg: &MiniCpm5MoeConfig, kv_pages: usize) -> StateBytes {
        StateBytes { kv_target: kv_bytes_per_page(cfg) * kv_pages as u64 }
    }
}

/// Compare the device-held bytes with the plan, item by item. Every difference is a sentence naming the kind; empty means
/// plan and device agree exactly.
pub fn compare_with_plan(state: &StateBytes, cfg: &MiniCpm5MoeConfig, kv_pages: usize) -> Vec<String> {
    let want = ModelState::planned_bytes(cfg, kv_pages).kv_target;
    if state.kv_target == want {
        Vec::new()
    } else {
        vec![format!(
            "kv_target: the device holds {} B, the plan prices {} pages x {} B = {} B",
            state.kv_target,
            kv_pages,
            kv_bytes_per_page(cfg),
            want
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    #[test]
    fn kv_sizes_are_the_memory_model_by_hand() {
        let c = real();
        assert_eq!(kv_bytes_per_token(&c), 28_672);
        assert_eq!(kv_bytes_per_page(&c), 28_672 * 256);
        assert_eq!(kv_bytes_per_page(&c), 7_340_032);
        let full = ModelState::planned_bytes(&c, 524_288 / 256);
        assert_eq!(full.kv_target, 15_032_385_536);
    }

    #[test]
    fn plan_comparison_names_a_wrong_pool_size() {
        let c = real();
        assert!(compare_with_plan(&ModelState::planned_bytes(&c, 7), &c, 7).is_empty());
        let d = compare_with_plan(&ModelState::planned_bytes(&c, 6), &c, 7);
        assert_eq!(d.len(), 1);
        assert!(d[0].starts_with("kv_target: the device holds"), "{d:?}");
    }
}
