//! The Qwen4-MoE memory model: what a token, a sequence slot, a window row and a step's rows cost at the serving settings.
//!
//! The engine is the Flash-Next engine at this model's widths, so the arithmetic is that family's
//! ([`FlashNextMemory`], every term a function of the config's shapes) evaluated at this config. One term there is priced for the
//! Flash-Next table (a gathered n-gram row of 160 codes at 5 bits, 51 words) where this model's row is 128 codes: the model
//! over-reserves 16 rows x 10 words x 2 B = 320 B a scratch row until the n-gram stage lands here with its own sizing. The GPU test
//! that checks the plan against the real allocations arrives with the engine, as it did for that family.

use super::config::Qwen4MoeConfig;
use crate::families::qwen_flash_next::memory::{FlashNextMemory, PAGE_TOKENS, WINDOW_ROWS};
use crate::memory::MemoryOptions;
use gb_cuda::qfn_kv::QfnKvFmt;
use gb_sched::{KvLayout, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

pub struct Qwen4MoeMemory<'a> {
    pub cfg: &'a Qwen4MoeConfig,
    pub opts: MemoryOptions,
}

impl Qwen4MoeMemory<'_> {
    fn twin(&self) -> FlashNextMemory<'_> {
        FlashNextMemory { cfg: &self.cfg.text, opts: self.opts }
    }
}

impl MemoryModel for Qwen4MoeMemory<'_> {
    fn family(&self) -> &str {
        "qwen4_moe"
    }
    /// bf16 K and V of 2 heads x 256 and the QSA pooled key (128 fp16 per 4 tokens) on every attention layer, the MTP layer's in
    /// the same pages when it drafts.
    fn kv_layout(&self) -> KvLayout {
        self.twin().kv_layout()
    }
    fn recurrent_layers(&self) -> u64 {
        self.twin().recurrent_layers()
    }
    /// Per GDN layer the fp32 state (32 x 128 x 128) and the bf16 conv history (3 x 8,192); then the slot's n-gram conv ring
    /// (128 positions x 4 streams x 2,048, fp16) and a raw indexer key ring per attention layer (128 x 128, fp16).
    fn state_bytes_per_seq(&self) -> u64 {
        self.twin().state_bytes_per_seq()
    }
    fn window_record_bytes_per_row(&self) -> u64 {
        self.twin().window_record_bytes_per_row()
    }
    fn scratch_bytes(&self, rows: u64) -> u64 {
        self.twin().scratch_bytes(rows)
    }
    fn activation_reserve(&self) -> u64 {
        self.twin().activation_reserve()
    }
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        self.twin().drafter_state_bytes_per_slot()
    }
    fn vision(&self) -> Option<VisionMemory> {
        self.twin().vision()
    }
}

/// [`Qwen4MoeMemory`] with its paged KV in `kv_fmt`: every term is the same, and the format's cache layout
/// ([`FlashNextMemory::kv_layout_with`]) replaces the bf16 one. No workspace depends on the format, so only the layout differs.
struct Qwen4MoeKvMemory<'a> {
    mem: Qwen4MoeMemory<'a>,
    kv_fmt: QfnKvFmt,
}

impl MemoryModel for Qwen4MoeKvMemory<'_> {
    fn family(&self) -> &str {
        self.mem.family()
    }
    fn kv_layout(&self) -> KvLayout {
        self.mem.twin().kv_layout_with(self.kv_fmt)
    }
    fn recurrent_layers(&self) -> u64 {
        self.mem.recurrent_layers()
    }
    fn state_bytes_per_seq(&self) -> u64 {
        self.mem.state_bytes_per_seq()
    }
    fn window_record_bytes_per_row(&self) -> u64 {
        self.mem.window_record_bytes_per_row()
    }
    fn scratch_bytes(&self, rows: u64) -> u64 {
        self.mem.scratch_bytes(rows)
    }
    fn activation_reserve(&self) -> u64 {
        self.mem.activation_reserve()
    }
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        self.mem.drafter_state_bytes_per_slot()
    }
    fn vision(&self) -> Option<VisionMemory> {
        self.mem.vision()
    }
}

/// The validated profile of `cfg` at `opts` with the paged KV in `kv_fmt` (the engine passes `QfnKvFmt::configured()`).
pub fn memory_profile_with_kv(
    cfg: &Qwen4MoeConfig,
    opts: &MemoryOptions,
    kv_fmt: QfnKvFmt,
) -> Result<MemoryProfile, MemoryError> {
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(WINDOW_ROWS as u64),
    };
    MemoryProfile::new(&Qwen4MoeKvMemory { mem: Qwen4MoeMemory { cfg, opts: *opts }, kv_fmt }, shape)
}

/// The validated profile of `cfg` at `opts` with the bf16 cache, the format `--kv-dtype` states: [`memory_profile_with_kv`] at
/// `Bf16`.
pub fn memory_profile(cfg: &Qwen4MoeConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_with_kv(cfg, opts, QfnKvFmt::Bf16)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::*;

    fn opts() -> MemoryOptions {
        MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }
    }

    #[test]
    fn the_cache_and_the_state_by_hand() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        assert_eq!(p.family(), "qwen4_moe");
        // per layer and token: K and V 2 x 2 x 256 x 2 B = 2,048, the pool 128 x 2 B / 4 tokens = 64; 10 trunk layers + the MTP layer
        assert_eq!(p.kv_bytes_per_token(), 11 * (2048 + 64));
        let no_mtp = memory_profile(&c, &MemoryOptions { mtp: false, ..opts() }).unwrap();
        assert_eq!(no_mtp.kv_bytes_per_token(), 10 * 2112);
        // 30 GDN layers x (32 x 128 x 128 x 4 + 3 x 8,192 x 2) + the n-gram ring 128 x 8,192 x 2 + 11 indexer rings of 128 x 128 x 2
        assert_eq!(p.state_bytes_per_seq(), 30 * (2_097_152 + 49_152) + 2_097_152 + 11 * 32_768);
        assert_eq!(p.recurrent_layers(), 30);
        // per GDN layer and row: q, k 2 x 4,096 + v 8,192 + decay, beta 2 x 128 + raw qkv 16,384 = 33,024
        assert_eq!(p.window_record_bytes_per_row(), 30 * 33_024);
    }

    #[test]
    fn a_million_token_window_is_a_cache_of_about_twenty_one_gib() {
        let c = real();
        let p = memory_profile(&c, &MemoryOptions { mtp: false, max_context: 1_048_576, ..opts() }).unwrap();
        assert_eq!(p.kv_bytes_per_token() * 1_048_576, 22_145_925_120);
    }
}
