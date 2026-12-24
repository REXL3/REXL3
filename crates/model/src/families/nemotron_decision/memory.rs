//! The Nemotron Decision memory model.
//!
//! The checkpoint is prefill-only: there is no KV cache, no recurrent state and no decode window. What a request
//! costs is the activation buffers of its one read, which the device holds for every row of the prompt while the
//! forward runs (`trunk::Slot`, `device::CudaOps`): nine fp32 buffers and one fp16 staging buffer, 233,472 bytes a row
//! at the served geometry. That is the per-token cost the planner and admission are given, in the place a generation
//! family states its KV planes: it is what bounds the tokens that can be in flight.
//!
//! Reads run one at a time, so the buffers are allocated once for the longest read the plan admits and reused; the
//! plan prices them per token so that a boot that cannot hold a full-length read is refused or given a shorter limit
//! by name, never an allocation failure at request time.

use super::config::NemotronDecisionConfig;
use super::trunk::{Geometry, Slot};
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape};

pub const PAGE_TOKENS: u64 = crate::kvtables::BLOCK_TOKENS as u64;
/// What is held outside the per-row buffers: the readout's logits (one full-vocabulary fp32 row per question of a read,
/// 512 questions at most: 256 MiB), the RoPE tables (64 MiB at 131,072 positions), and room for the allocator.
pub const ACTIVATION_RESERVE: u64 = 1 << 30;

pub struct NemotronDecisionMemory<'a> {
    pub cfg: &'a NemotronDecisionConfig,
    pub opts: MemoryOptions,
}

impl MemoryModel for NemotronDecisionMemory<'_> {
    fn family(&self) -> &str {
        "nemotron_decision"
    }

    /// One "layer" whose planes are the read's buffers: the fp32 activation slots, the fp16 staging row of the widest
    /// projection input, and the five 4-byte row tables (token id, position, gain and the two key-range bounds).
    fn kv_layout(&self) -> KvLayout {
        let g = Geometry::of(self.cfg);
        let slots: usize = Slot::ALL.iter().map(|&s| g.width(s)).sum();
        let widest = g.hidden.max(g.q_width()).max(g.intermediate);
        KvLayout::new().with(KvLayerClass {
            name: "decision_read",
            layers: 1,
            planes: vec![
                KvPlane::per_token("activations", slots as u64, 4),
                KvPlane::per_token("quantized_staging", widest as u64, 2),
                KvPlane::per_token("row_tables", 5, 4),
            ],
        })
    }

    fn recurrent_layers(&self) -> u64 {
        0
    }

    fn state_bytes_per_seq(&self) -> u64 {
        0
    }

    /// No autoregressive window exists; the decision read is prefill-only.
    fn window_record_bytes_per_row(&self) -> u64 {
        0
    }

    /// Nothing scales with the step's rows: a read's rows are its tokens, priced above. One hidden row stands for the
    /// readout's gathered rows.
    fn scratch_bytes(&self, rows: u64) -> u64 {
        rows.saturating_mul(self.cfg.hidden as u64 * 8)
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        0
    }

    fn vision(&self) -> Option<gb_sched::VisionMemory> {
        None
    }
}

pub fn memory_profile(cfg: &NemotronDecisionConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    if opts.mtp {
        return Err(MemoryError::Inconsistent("nemotron_decision: the checkpoint is prefill-only and has no MTP drafter".into()));
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&NemotronDecisionMemory { cfg, opts: *opts }, shape)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::reference_config;
    use super::*;

    #[test]
    fn a_token_costs_the_reads_buffers_for_one_row() {
        let c = reference_config();
        let p = memory_profile(&c, &MemoryOptions::serving_defaults()).unwrap();
        // the device's buffers (`Geometry::row_bytes`) and the five row tables
        assert_eq!(p.kv_bytes_per_token(), Geometry::of(&c).row_bytes() + 20);
        assert_eq!(p.kv_bytes_per_token(), 233_492);
        assert_eq!(p.family(), "nemotron_decision");
        // a full 131,072-token read: 28.5 GiB of buffers beside the 15.8 GiB of weights
        let full = p.kv_bytes_per_token() * 131_072;
        assert!((28u64 << 30..29u64 << 30).contains(&full), "{full}");
    }

    #[test]
    fn mtp_is_refused_for_a_prefill_only_checkpoint() {
        let c = reference_config();
        let e = memory_profile(&c, &MemoryOptions { mtp: true, ..MemoryOptions::serving_defaults() }).unwrap_err();
        assert!(format!("{e}").contains("prefill-only"), "{e}");
    }
}
