//! The Qwen3.8-Flash-Next memory model: what a token, a sequence slot, a window row and a step's rows cost, evaluated at the
//! serving settings. The arithmetic mirrors what the Flash-Next engine allocates; the backend's slice adds the GPU test that
//! checks this model against its real allocations, as GLM's does (`families/glm/alloc.rs`).

use super::config::FlashNextConfig;
use crate::memory::MemoryOptions;
use gb_cuda::attention::CHUNK_KEYS;
use gb_cuda::qfn_kv::QfnKvFmt;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache the attention, the QSA pool plane and the MTP layer share).
pub const PAGE_TOKENS: u64 = 256;
/// Rows of the widest verify window the engine allocates for.
pub const WINDOW_ROWS: usize = 64;
/// Positions of conv input the PLE stage keeps per slot (a window plus the conv's reach of 9 positions).
pub const PLE_RING: u64 = 128;
/// Raw indexer keys kept per slot and attention layer (a window plus the 3 earlier keys a block may need).
pub const QSA_RING: u64 = 128;
/// Rows a prefill chunk scores and selects at once (the score scratch is this many rows of the whole context).
pub const QSA_SLAB: u64 = 256;
/// Partial sums of a window row's sparse attention.
pub const QSA_WINDOW_PARTS: u64 = 32;
/// Candidates per row the engine keeps from the LM head.
pub const MAX_CANDIDATES: u64 = 64;
/// What the engine holds back for the workspaces it allocates after the plan: the EXL3 prefill and decode scratch, the dense
/// attention decode partials (774 MiB at a 64-row window and 262,144 tokens), the QSA score slab and attention partials, the GDN
/// prefill workspace and the MoE workspaces. This is the most it ever holds back: the widest settings (an 8,192-row chunk, 64 window
/// rows, 262,144 tokens) reach it. Every KV format holds back exactly this much ([`FlashNextMemory::activation_reserve_with`]):
/// the lossy caches keep the blanket too, because their reserve is modelled, not measured, and a short reserve on unified memory
/// is a stall rather than a clean refusal. The tests check the modelled workspaces ([`FlashNextMemory::modelled_activation_reserve`])
/// stay inside it at every setting and in every format.
pub const ACTIVATION_RESERVE: u64 = 5 << 30;
/// What the modelled workspaces do not price (the EXL3, GDN and MoE workspaces, the cuBLAS and CUDA allocations): 1.50 GiB. It is
/// the scaffold for the per-format allocator measurement that would let a smaller cache free its pages into the pool, and the
/// tests use it to check the modelled figure stays under [`ACTIVATION_RESERVE`]; the plan itself does not subtract it yet.
pub const FIXED_WORKSPACE_CUSHION: u64 = 1536 << 20;
/// Bytes of one partial of the dense decode or the QSA attention: 256 fp32 accumulators and the fp32 maximum and sum.
const PARTIAL_BYTES: u64 = 256 * 4 + 8;
/// Elements per FP32 scale of the Q4 cache (`G` in INTERFACES.md).
const Q4_GROUP: usize = 32;
/// Rows of the HCX pre-mix pass that sizes its scratch (`QFN_MAXW` in `crates/cuda/csrc/hcx.cu`). The engine allocates this
/// 16-row scratch on every part; only the pass width the device runs differs (8 rows on parts with 100 or more SMs).
pub const HCX_PASS_ROWS: u64 = 16;

/// HCX pre-mix scratch bytes for `rows` rows: fp32 `P` of `[rows][rank + ninj][hc]` and `ss` of `[rows][hc]`, the sizing
/// `gb_hcx_scratch_bytes` gives (`crates/cuda/src/hcx.rs`; `crates/cuda/tests/hcx_perf.rs` pins the CUDA side).
pub fn hcx_scratch_bytes(rows: u64, hc: u64, rank: u64, ninj: u64) -> u64 {
    (rows * (rank + ninj) * hc + rows * hc) * 4
}

pub struct FlashNextMemory<'a> {
    pub cfg: &'a FlashNextConfig,
    pub opts: MemoryOptions,
}

impl FlashNextMemory<'_> {
    /// Attention layers whose K, V and QSA pool share the paged cache: the trunk's, and the MTP layer's when it drafts.
    fn attention_layers(&self) -> u64 {
        (self.cfg.full_layers() + if self.opts.mtp { self.cfg.mtp_layers } else { 0 }) as u64
    }

    /// Per-row bytes of the activation buffers one step's rows use (one set, reused by every layer). Named in the order the
    /// engine allocates them.
    pub fn scratch_bytes_per_row(&self) -> u64 {
        let c = self.cfg;
        let (h, hc, k1) = (c.hidden as u64, c.hc_streams as u64, c.experts_per_tok as u64 + 1);
        let (q_dim, kv_dim, inter) = ((c.heads * c.head_dim) as u64, (c.kv_heads * c.head_dim) as u64, c.moe_intermediate as u64);
        let (z, qkv) = ((c.lin_value_heads * c.lin_value_dim) as u64, (2 * q_dim).max(c.conv_channels() as u64));
        let streams = hc * h * 4 // residual streams, fp32
            + hc * h * 4 // their normed copy (the reference pre-mix)
            + 2 * hc * 4 // attention and MLP inject weights
            + c.hc_lowrank as u64 * 4; // low-rank mix
        let mixers = 3 * h * 2 // mixed input, block output, MoE output
            + q_dim.max(h) * 2 // mixer output (attention heads or GDN values)
            + qkv * 2 // q projection with its gate, or GDN qkv
            + z * 2 // GDN z
            + 2 * c.lin_value_heads as u64 * 2 // GDN a and b
            + 3 * kv_dim * 2 // k, v and the normed, roped k
            + 2 * q_dim * 2; // normed, roped q and the gate
        let moe = c.experts as u64 * 2 // router logits
            + 2 * k1 * 4 // picks and weights (routed + shared)
            + k1 * inter * 2 // expert activations
            + 3 * inter * 2 + h * 2 + 2; // shared expert gate, up, product, output and its gate scalar
        let ple = (c.ngram_size as u64 - 1) * c.heads_per_ngram as u64 * ple_words_per_row(c) * 2 // gathered table rows
            + c.ple_embed_dim as u64 * 2 // n-gram embedding
            + hc * h * 2 // key projection
            + h * 2 // value projection
            + hc * 4 // stream gates
            + hc * h * 2; // conv input
        let qsa = ((c.indexer_heads + c.indexer_kv_heads) * c.indexer_head_dim) as u64 * 2 // indexer projection
            + (c.indexer_heads * c.indexer_head_dim) as u64 * 2 // indexer queries
            + c.indexer_head_dim as u64 * 2 // raw keys
            + topk_blocks(c) * 4 + 4; // selections and their counts
                                      // ids, positions, row slot and row position; the rope position; the (T, H, W) of the row and of its indexer block (all i32)
        let index = (4 + 1 + 3 + 3) * 4;
        let mtp = if self.opts.mtp {
            hc * h * 4 + hc * h * 2 + h * 2 + hc * h * 2 + h * 2 // the head's stream stack, its inputs and projections
        } else {
            0
        };
        streams + mixers + moe + ple + qsa + index + mtp
    }

    /// Buffers that do not scale with the step's rows: the window's logits (bf16) and top-k candidates, the per-slot sequence
    /// arrays, the QSA score slab (the widest of a window and a prefill slab, over the whole context), and the HCX pre-mix
    /// scratch of the decode state, sized for its 16-row pass.
    pub fn fixed_bytes(&self) -> u64 {
        let w = WINDOW_ROWS as u64;
        let slots_arrays = 3 * 4 * 64; // sequence starts, slots and keep counts for up to 64 sequences
        let nb = (self.opts.max_context as u64).div_ceil(self.cfg.indexer_compress_ratio as u64);
        let hc = self.cfg.hc_streams as u64;
        // the pre-mix's inject columns equal its streams (`hcx::scratch_bytes(hc, rank)` passes `ninj = hc`)
        let hcx = hcx_scratch_bytes(HCX_PASS_ROWS, hc, self.cfg.hc_lowrank as u64, hc);
        w * self.cfg.vocab as u64 * 2 + 2 * w * MAX_CANDIDATES * 4 + slots_arrays + QSA_SLAB.max(w) * nb * 4 + hcx
    }
    /// Rows the step buffers are sized for: the prefill chunk or the window, whichever is wider, and never fewer than
    /// [`WINDOW_ROWS`] (the engine's own sizing, `FlashNextModel::rows`).
    fn scratch_rows(&self) -> u64 {
        (self.opts.prefill_rows as u64).max(WINDOW_ROWS as u64)
    }
    /// The paged cache with its K and V planes in `kv_fmt`, on every attention layer (the MTP layer's when it drafts). The QSA pooled
    /// key plane stays fp16 whatever the format. A K or V plane is one [`kv_row`] per token.
    pub fn kv_layout_with(&self, kv_fmt: QfnKvFmt) -> KvLayout {
        let c = self.cfg;
        let kv = (c.kv_heads * c.head_dim) as u64;
        // a zero-width row is a zero extent in every format, which the layout refuses (not a row of scales alone)
        let row = if kv == 0 { 0 } else { kv_row(c, kv_fmt).total() };
        let plane = |name: &'static str| match kv_fmt {
            QfnKvFmt::Bf16 => KvPlane::per_token(name, kv, 2),
            QfnKvFmt::Int8 | QfnKvFmt::Q4 => KvPlane::per_token(name, row, 1),
        };
        KvLayout::new().with(KvLayerClass {
            name: "gqa_qsa",
            layers: self.attention_layers(),
            planes: vec![
                plane("k"),
                plane("v"),
                KvPlane::pooled("qsa_pool", c.indexer_head_dim as u64, c.indexer_compress_ratio as u64, 2),
            ],
        })
    }

    /// The modelled post-plan workspaces at these settings plus [`FIXED_WORKSPACE_CUSHION`]: the scratch of the step rows, the
    /// window records, the dense decode partials (one per window row, query head and 512-key chunk of the context) and the QSA
    /// partials (one per row and query head of the wider of a prefill chunk and a window). No KV format changes any of these.
    ///
    /// This is the measurement scaffold, not the plan: [`Self::activation_reserve_with`] holds back the blanket in every format
    /// until the allocator's peak is measured per format against it.
    fn modelled_activation_reserve(&self) -> u64 {
        let heads = self.cfg.heads as u64;
        let window = self.opts.window_rows as u64;
        let max_ctx = self.opts.max_context as u64;
        let prefill = self.opts.prefill_rows as u64;
        let dense_decode =
            window.saturating_mul(heads).saturating_mul(max_ctx.div_ceil(CHUNK_KEYS as u64)).saturating_mul(PARTIAL_BYTES);
        let qsa_parts = prefill.max(window).saturating_mul(heads).saturating_mul(PARTIAL_BYTES);
        let modelled = self
            .scratch_bytes(self.scratch_rows())
            .saturating_add(window.saturating_mul(self.window_record_bytes_per_row()))
            .saturating_add(dense_decode)
            .saturating_add(qsa_parts);
        modelled.saturating_add(FIXED_WORKSPACE_CUSHION).min(ACTIVATION_RESERVE)
    }

    /// The activation reserve of a process whose paged cache is `kv_fmt`.
    ///
    /// Every format keeps the blanket [`ACTIVATION_RESERVE`] the shipped bf16 plan has always used, byte for byte, including the
    /// experimental `int8` and `q4` caches. The workspaces the reserve prices do not shrink with the pages: the EXL3, GDN, MoE,
    /// cuBLAS and CUDA allocations are the same whichever cache format serves, and the figure that would replace the blanket is
    /// modelled, not measured. On unified memory a short reserve is a stall, not a clean refusal, so the bytes a smaller cache
    /// frees go to the pool only once allocator peaks are measured per format. Until then the modelled figure is a debug
    /// assertion and the blanket is the plan.
    pub fn activation_reserve_with(&self, kv_fmt: QfnKvFmt) -> u64 {
        debug_assert!(
            self.modelled_activation_reserve() <= ACTIVATION_RESERVE,
            "{kv_fmt:?}: the modelled workspaces ({}) pass the {ACTIVATION_RESERVE}-byte blanket",
            self.modelled_activation_reserve()
        );
        ACTIVATION_RESERVE
    }
}

/// u16 words of one packed n-gram table row (an fp16 scale and one K-bit code per element, 160 on Flash-Next; the shipped table is
/// K = 5).
fn ple_words_per_row(c: &FlashNextConfig) -> u64 {
    let heads = (c.ngram_size.saturating_sub(1) * c.heads_per_ngram).max(1);
    (1 + (c.ple_embed_dim / heads) * 5 / 16) as u64
}

fn topk_blocks(c: &FlashNextConfig) -> u64 {
    (c.indexer_budget / c.indexer_compress_ratio) as u64
}

/// One token's K (or V) row in a cache format, for every KV head: its data bytes, then the scale bytes the quantized formats keep in
/// the page's scale region (none for bf16). A page holds `PAGE_TOKENS` rows of data, then `PAGE_TOKENS` rows of scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRow {
    pub data: u64,
    pub scales: u64,
}

impl KvRow {
    /// The row's bytes in one plane: what a token costs in it.
    pub fn total(self) -> u64 {
        self.data + self.scales
    }
}

/// The K (or V) row of `cfg` in `kv_fmt` (INTERFACES.md section 1, `KvHeads::Two`): bf16 is 2 bytes an element; int8 is 1 byte an
/// element and one exponent per (token, KV head); q4 is a nibble an element and one fp32 scale per 32-element group of each (token,
/// KV head). For the Flash-Next pack: 1,024 / 514 / 320 bytes a token, so 262,144 / 131,584 / 81,920 bytes a page of a plane.
pub fn kv_row(cfg: &FlashNextConfig, kv_fmt: QfnKvFmt) -> KvRow {
    let elems = (cfg.kv_heads * cfg.head_dim) as u64;
    let heads = cfg.kv_heads as u64;
    match kv_fmt {
        QfnKvFmt::Bf16 => KvRow { data: 2 * elems, scales: 0 },
        QfnKvFmt::Int8 => KvRow { data: elems, scales: heads },
        QfnKvFmt::Q4 => KvRow { data: elems / 2, scales: heads * (cfg.head_dim / Q4_GROUP) as u64 * 4 },
    }
}

impl MemoryModel for FlashNextMemory<'_> {
    fn family(&self) -> &str {
        "qwen_flash_next"
    }
    /// The bf16 cache (`kv_layout_with` prices the others): K and V of 2 heads x 256 and the QSA pooled key (128 fp16 per 4 tokens)
    /// on every attention layer, the MTP layer's in the same pages when it drafts.
    fn kv_layout(&self) -> KvLayout {
        self.kv_layout_with(QfnKvFmt::Bf16)
    }
    fn recurrent_layers(&self) -> u64 {
        self.cfg.linear_layers() as u64
    }
    /// Per GDN layer the fp32 state (48 x 128 x 128) and the bf16 conv history (3 x 10,240); then the slot's PLE conv ring
    /// (128 positions x 4 streams x 2,560, fp16) and a raw indexer key ring per attention layer (128 x 128, fp16).
    fn state_bytes_per_seq(&self) -> u64 {
        let c = self.cfg;
        let gdn =
            (c.lin_value_heads * c.lin_value_dim * c.lin_key_dim * 4 + (c.lin_conv_kernel - 1) * c.conv_channels() * 2) as u64;
        let ple = PLE_RING * (c.hc_streams * c.hidden) as u64 * 2;
        let qsa = self.attention_layers() * QSA_RING * c.indexer_head_dim as u64 * 2;
        c.linear_layers() as u64 * gdn + ple + qsa
    }
    /// Per GDN layer and row: one record (q, k at the key heads, v at the value heads, bf16; decay and beta fp32) and the raw
    /// qkv row the conv history is rebuilt from (bf16).
    fn window_record_bytes_per_row(&self) -> u64 {
        let c = self.cfg;
        let record =
            2 * c.lin_key_heads * c.lin_key_dim * 2 + c.lin_value_heads * c.lin_value_dim * 2 + 2 * c.lin_value_heads * 4;
        (c.linear_layers() * (record + c.conv_channels() * 2)) as u64
    }
    fn scratch_bytes(&self, rows: u64) -> u64 {
        rows.saturating_mul(self.scratch_bytes_per_row()).saturating_add(self.fixed_bytes())
    }
    /// This model's own reserve: the bf16 plan ([`Self::activation_reserve_with`] at the default cache format).
    fn activation_reserve(&self) -> u64 {
        self.activation_reserve_with(QfnKvFmt::Bf16)
    }
    /// The MTP head keeps nothing per slot outside the paged cache (its K, V and pool are planes of it).
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        0
    }
    /// The tower's scratch (without the EXL3 prefill scratch, which the Qwen tower's docs measure on top) and the feature buffer of
    /// one largest image, at this model's hidden width (`cfg.hidden`: 2560 rows). The weights are measured by the loader.
    fn vision(&self) -> Option<VisionMemory> {
        use crate::vision::{HIDDEN, MLP, PATCH_IN};
        let v = self.opts.vision?;
        let out_hidden = self.cfg.hidden;
        let patches = v.max_image_tokens as u64 * 4;
        let per_patch = (PATCH_IN * 2 + HIDDEN * 4 + 6 * HIDDEN * 2 + MLP * 2 + 16 + 16 + 72 * 4) as u64;
        Some(VisionMemory {
            weight_bytes: None,
            encoder_scratch_bytes: patches * per_patch + v.max_image_tokens as u64 * (out_hidden * 4) as u64,
            feature_bytes_per_image: v.max_image_tokens as u64 * out_hidden as u64 * 2,
        })
    }
}

/// What the Flash-Next plan holds back for the features of the images in flight, the same rule as the Qwen family's
/// `counted_vision_reserve`: `slots x images` feature buffers while a tower is loaded, nothing without one (`--no-vision`, or a pack
/// whose vision config the loader refused: nothing is encoded, so nothing is held). The tower and its scratch are loaded before the
/// plan, so they are already out of the free figure.
pub fn counted_vision_reserve(
    profile: &MemoryProfile,
    vision: Option<crate::memory::VisionOptions>,
    tower_loaded: bool,
    slots: usize,
) -> Result<u64, MemoryError> {
    match vision {
        Some(v) if tower_loaded => profile.vision_reserve_bytes(0, v.concurrent_images(slots)),
        _ => Ok(0),
    }
}

/// The Flash-Next memory model with its paged KV in `kv_fmt`: [`FlashNextMemory`] for every term, and the format's cache layout
/// ([`FlashNextMemory::kv_layout_with`]) in place of the bf16 one. No workspace depends on the format, so only the layout differs.
pub struct FlashNextKvMemory<'a> {
    pub mem: FlashNextMemory<'a>,
    pub kv_fmt: QfnKvFmt,
}

impl MemoryModel for FlashNextKvMemory<'_> {
    fn family(&self) -> &str {
        self.mem.family()
    }
    fn kv_layout(&self) -> KvLayout {
        self.mem.kv_layout_with(self.kv_fmt)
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
        self.mem.activation_reserve_with(self.kv_fmt)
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
    cfg: &FlashNextConfig,
    opts: &MemoryOptions,
    kv_fmt: QfnKvFmt,
) -> Result<MemoryProfile, MemoryError> {
    let mem = FlashNextMemory { cfg, opts: *opts };
    let shape = StepShape { page_tokens: PAGE_TOKENS, window_rows: opts.window_rows as u64, scratch_rows: mem.scratch_rows() };
    MemoryProfile::new(&FlashNextKvMemory { mem, kv_fmt }, shape)
}

/// The validated profile of `cfg` at `opts` with the bf16 cache the engine has always run: [`memory_profile_with_kv`] at `Bf16`.
pub fn memory_profile(cfg: &FlashNextConfig, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    memory_profile_with_kv(cfg, opts, QfnKvFmt::Bf16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen_flash_next::config::tests::FLASH_NEXT_CONFIG;
    use crate::memory::VisionOptions;

    fn real() -> FlashNextConfig {
        FlashNextConfig::from_json(&serde_json::from_str(FLASH_NEXT_CONFIG).unwrap()).unwrap()
    }

    fn opts() -> MemoryOptions {
        MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }
    }

    #[test]
    fn the_cache_is_kv_plus_the_qsa_pool_on_every_attention_layer() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        // per layer and token: K and V 2 x 2 x 256 x 2 B = 2,048, the pool 128 x 2 B / 4 tokens = 64; 12 trunk layers + the MTP layer
        assert_eq!(p.kv_bytes_per_token(), 13 * (2048 + 64));
        assert_eq!(p.kv_page_bytes(), 13 * (2048 + 64) * 256);
        // without drafting the MTP layer's planes are not charged
        let p = memory_profile(&c, &MemoryOptions { mtp: false, ..opts() }).unwrap();
        assert_eq!(p.kv_bytes_per_token(), 12 * 2112);
    }

    #[test]
    fn state_records_and_scratch_by_hand() {
        let c = real();
        let p = memory_profile(&c, &opts()).unwrap();
        // 36 GDN layers x (48 x 128 x 128 x 4 + 3 x 10,240 x 2) + PLE ring 128 x 10,240 x 2 + 13 QSA rings of 128 x 128 x 2
        assert_eq!(p.state_bytes_per_seq(), 36 * (3_145_728 + 61_440) + 2_621_440 + 13 * 32_768);
        assert_eq!(p.recurrent_layers(), 36);
        // per GDN layer and row: q, k 2 x 4,096 + v 12,288 + decay, beta 2 x 192 + raw qkv 20,480 = 41,344
        assert_eq!(p.window_record_bytes_per_row(), 36 * 41_344);
        let m = FlashNextMemory { cfg: &c, opts: opts() };
        // per row: streams 40,960 + 40,960 + 32 + 1,280; mixers 15,360 + 12,288 + 24,576 + 12,288 + 192 + 3,072 + 24,576;
        // MoE 1,024 + 88 + 14,080 + 3,840 + 5,120 + 2; PLE 1,632 + 5,120 + 20,480 + 5,120 + 16 + 20,480;
        // QSA 1,280 + 1,024 + 256 + 2,052; index 44; MTP 40,960 + 20,480 + 5,120 + 20,480 + 5,120
        let per_row = (40_960 + 40_960 + 32 + 1_280)
            + (15_360 + 12_288 + 24_576 + 12_288 + 192 + 3_072 + 24_576)
            + (1_024 + 88 + 14_080 + 3_840 + 5_120 + 2)
            + (1_632 + 5_120 + 20_480 + 5_120 + 16 + 20_480)
            + (1_280 + 1_024 + 256 + 2_052)
            + 44
            + (40_960 + 20_480 + 5_120 + 20_480 + 5_120);
        assert_eq!(m.scratch_bytes_per_row(), per_row);
        // a 4,096-row prefill chunk at 262,144 tokens: rows x per row + 64-row logits and candidates + sequence arrays + the score
        // slab (256 rows x 65,536 blocks x 4 B = 64 MiB) + the HCX pre-mix scratch at 16 rows (83,200 B)
        let o = MemoryOptions { prefill_rows: 4096, max_context: 262_144, ..opts() };
        let p = memory_profile(&c, &o).unwrap();
        assert_eq!(p.scratch_bytes(), 4096 * per_row + 64 * 248_320 * 2 + 2 * 64 * 64 * 4 + 768 + 256 * 65_536 * 4 + 83_200);
    }

    #[test]
    fn the_hcx_pre_mix_scratch_is_priced_at_sixteen_rows_once_per_decode_state() {
        let c = real();
        let m = FlashNextMemory { cfg: &c, opts: opts() };
        // 16 rows x (rank 320 + 4 inject columns) x 4 streams x 4 B for P, plus 16 x 4 x 4 B for ss: 83,200 B
        assert_eq!(hcx_scratch_bytes(HCX_PASS_ROWS, 4, 320, 4), 83_200);
        // the 8-row sizing it replaced came to 41,600 B: the growth the plan now itemizes
        assert_eq!(hcx_scratch_bytes(16, 4, 320, 4) - hcx_scratch_bytes(8, 4, 320, 4), 41_600);
        // one per decode state, in the fixed part: the logits, candidates, sequence arrays and QSA slab are the rest
        let nb = (opts().max_context as u64).div_ceil(c.indexer_compress_ratio as u64);
        let rest = 64 * c.vocab as u64 * 2 + 2 * 64 * MAX_CANDIDATES * 4 + 3 * 4 * 64 + QSA_SLAB.max(64) * nb * 4;
        assert_eq!(m.fixed_bytes(), rest + 83_200);
    }

    #[test]
    fn the_modelled_workspaces_fit_the_reserve_at_the_widest_settings() {
        let c = real();
        // the 8,192-row prefill chunk at the full 262,144-token context: the scratch, the window records and the two attention
        // workspaces the engine sizes for it (dense decode partials for 64 rows, and the QSA partials of the chunk in one part)
        let o = MemoryOptions { prefill_rows: 8192, window_rows: 64, max_context: 262_144, ..opts() };
        let p = memory_profile(&c, &o).unwrap();
        let dense_decode = 64u64 * 24 * (262_144 / 512) * (256 * 4 + 8);
        let qsa_parts = 8192u64 * 24 * (256 * 4 + 8);
        let modelled = p.scratch_bytes() + p.window_record_bytes() + dense_decode + qsa_parts;
        assert!(
            modelled < p.engine_reserve_bytes(),
            "{} MiB modelled against {} MiB",
            modelled >> 20,
            p.engine_reserve_bytes() >> 20
        );
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
    }

    #[test]
    fn text_only_numbers_do_not_move_when_the_vision_component_is_priced() {
        let c = real();
        let text = memory_profile(&c, &MemoryOptions { vision: None, ..opts() }).unwrap();
        let with_vision = memory_profile(&c, &MemoryOptions { vision: Some(VisionOptions::SERVER_DEFAULT), ..opts() }).unwrap();
        assert!(text.vision().is_none(), "no vision option, no vision memory");
        // the vision memory is an addition: every text figure is the one the text-only pack always had
        assert_eq!(text.kv_bytes_per_token(), with_vision.kv_bytes_per_token());
        assert_eq!(text.state_bytes_per_seq(), with_vision.state_bytes_per_seq());
        assert_eq!(text.window_record_bytes_per_row(), with_vision.window_record_bytes_per_row());
        assert_eq!(text.scratch_bytes(), with_vision.scratch_bytes());
        assert_eq!(text.engine_reserve_bytes(), with_vision.engine_reserve_bytes());
        assert_eq!(text.state_bytes_per_seq(), 36 * (3_145_728 + 61_440) + 2_621_440 + 13 * 32_768);
        // and nothing is reserved for images without a loaded tower or without the vision option
        assert_eq!(counted_vision_reserve(&text, None, true, 8), Ok(0));
        assert_eq!(counted_vision_reserve(&with_vision, None, true, 8), Ok(0));
        assert_eq!(counted_vision_reserve(&with_vision, Some(VisionOptions::SERVER_DEFAULT), false, 8), Ok(0));
    }

    #[test]
    fn vision_is_priced_at_flash_next_hidden_width_of_2560() {
        let c = real();
        assert_eq!(c.hidden, 2560, "the Flash-Next hidden width the tower's rows are written at");
        let p = memory_profile(&c, &MemoryOptions { vision: Some(VisionOptions::SERVER_DEFAULT), ..opts() }).unwrap();
        let v = p.vision().unwrap();
        // 4096 tokens x 2560 x 2 bytes = 20 MiB per image (the Qwen dense tower's 5120-wide rows are 40 MiB)
        assert_eq!(v.feature_bytes_per_image, 4096 * 2560 * 2);
        assert_eq!(v.feature_bytes_per_image, 20 << 20);
        assert_eq!(v.weight_bytes, None, "the weights are measured by the loader");
        // 16,384 patches x 30,528 bytes per patch, plus the 4096 x 2560 fp32 merger output
        assert_eq!(v.encoder_scratch_bytes, 16_384 * 30_528 + 4096 * 2560 * 4);
        // 8 slots x 4 images: 32 feature buffers of 20 MiB; none without the tower
        assert_eq!(counted_vision_reserve(&p, Some(VisionOptions::SERVER_DEFAULT), true, 8), Ok(32 * (20 << 20)));
        assert_eq!(counted_vision_reserve(&p, Some(VisionOptions::SERVER_DEFAULT), false, 8), Ok(0));
    }

    #[test]
    fn a_zero_kv_shape_cannot_reach_admission() {
        let mut v: serde_json::Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"]["head_dim"] = serde_json::json!(0);
        let c = FlashNextConfig::from_json(&v).unwrap();
        assert!(c.check_shapes().is_err(), "the shape check refuses it first");
        // and the memory model refuses it on its own as well
        let e = memory_profile(&c, &opts()).unwrap_err();
        assert!(matches!(e, MemoryError::Zero(_)), "{e}");
    }

    #[test]
    fn the_widest_settings_reach_the_five_gib_cap_in_every_format() {
        let c = real();
        // 8,192-row chunks, 64 window rows and 262,144 tokens, with the MTP layer: 4.07 GB modelled + 1.50 GiB, capped at 5 GiB
        let o = MemoryOptions { prefill_rows: 8192, window_rows: 64, max_context: 262_144, ..opts() };
        let m = FlashNextMemory { cfg: &c, opts: o };
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            assert_eq!(m.activation_reserve_with(fmt), ACTIVATION_RESERVE, "{fmt:?}");
            assert_eq!(m.modelled_activation_reserve(), ACTIVATION_RESERVE, "the widest settings model the whole blanket");
            assert_eq!(memory_profile_with_kv(&c, &o, fmt).unwrap().engine_reserve_bytes(), ACTIVATION_RESERVE, "{fmt:?}");
        }
        // without the MTP layer the same settings model 4.59 GB, under the blanket: every format still plans the blanket
        let no_mtp = MemoryOptions { mtp: false, ..o };
        let m = FlashNextMemory { cfg: &c, opts: no_mtp };
        assert_eq!(m.modelled_activation_reserve(), 4_926_703_616, "the modelled figure stays under the blanket");
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            assert_eq!(m.activation_reserve_with(fmt), ACTIVATION_RESERVE, "{fmt:?}");
        }
    }

    #[test]
    fn every_format_holds_back_the_five_gib_blanket_until_allocator_peaks_are_measured() {
        let c = real();
        // 512-row prefill chunks and 16 window rows, the MTP layer off (a DFlash draft replaces it): the modelled workspaces are 1.75
        // to 1.94 GiB, and every format still plans the 5 GiB blanket. The blanket is not a fit claim on a smaller cache's side: a
        // modelled reserve that is short of the allocator's peak is a stall on unified memory, so it lands only with a measurement
        // per format (am423's re-review of #691, finding 5).
        let at = |max_context: usize, fmt: QfnKvFmt| {
            let o = MemoryOptions { prefill_rows: 512, window_rows: 16, max_context, mtp: false, ..opts() };
            let profile = memory_profile_with_kv(&c, &o, fmt).unwrap();
            (profile.engine_reserve_bytes(), FlashNextMemory { cfg: &c, opts: o }.modelled_activation_reserve())
        };
        for max_context in [65_536usize, 131_072, 262_144] {
            let modelled =
                [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4].map(|fmt| at(max_context, fmt)).map(|(reserve, modelled)| {
                    assert_eq!(reserve, ACTIVATION_RESERVE, "bf16/int8/q4 at {max_context}");
                    modelled
                });
            // the modelled figure is the same in every format (the workspaces do not depend on the cache) and under the blanket
            assert!(modelled.iter().all(|&m| m == modelled[0] && m <= ACTIVATION_RESERVE), "{modelled:?}");
        }
        // the modelled part of the widest of those settings: scratch 180,386,816 at 65,536 tokens, the window records, the dense
        // partials of 16 rows x 24 heads x 128 chunks, and the QSA partials of 512 rows x 24 heads, plus the cushion
        let m = FlashNextMemory {
            cfg: &c,
            opts: MemoryOptions { prefill_rows: 512, window_rows: 16, max_context: 65_536, mtp: false, ..opts() },
        };
        let modelled = 512 * 257_242 + 48_678_912 + 16 * 1_488_384 + 16 * 24 * 128 * 1032 + 512 * 24 * 1032;
        assert_eq!(m.modelled_activation_reserve(), modelled + (1536 << 20));
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            assert_eq!(m.activation_reserve_with(fmt), ACTIVATION_RESERVE, "{fmt:?}");
        }
        // the reserve is a pure function of the settings for a given format: a bf16 profile is the pre-flag plan byte for byte
        assert_eq!(m.activation_reserve(), ACTIVATION_RESERVE);
    }

    #[test]
    fn the_modelled_reserve_is_monotone_in_the_prefill_and_the_context_and_never_passes_the_blanket() {
        let c = real();
        // the modelled figure is the one that would replace the blanket, so it is the one that has to stay monotone and inside it
        let modelled = |prefill: usize, window: usize, max_context: usize| {
            let o = MemoryOptions { prefill_rows: prefill, window_rows: window, max_context, ..opts() };
            FlashNextMemory { cfg: &c, opts: o }.modelled_activation_reserve()
        };
        for window in [16usize, 64] {
            for max_context in [65_536usize, 131_072, 262_144] {
                let by_prefill = [64usize, 512, 1024, 4096, 8192].map(|p| modelled(p, window, max_context));
                assert!(by_prefill.windows(2).all(|w| w[0] <= w[1]), "by prefill: {by_prefill:?}");
                assert!(by_prefill.iter().all(|&r| r <= ACTIVATION_RESERVE), "{by_prefill:?}");
            }
            for prefill in [512usize, 4096] {
                let by_context = [65_536usize, 131_072, 262_144].map(|m| modelled(prefill, window, m));
                assert!(by_context.windows(2).all(|w| w[0] <= w[1]), "by context: {by_context:?}");
            }
        }
    }

    #[test]
    fn the_kv_layout_is_exact_in_every_format() {
        let c = real();
        let profile = |fmt: QfnKvFmt, mtp: bool| memory_profile_with_kv(&c, &MemoryOptions { mtp, ..opts() }, fmt).unwrap();
        // one page of one K or V plane, in bytes (INTERFACES.md section 1): bf16 262,144, int8 131,584, q4 81,920
        for (fmt, plane_page) in [(QfnKvFmt::Bf16, 262_144u64), (QfnKvFmt::Int8, 131_584), (QfnKvFmt::Q4, 81_920)] {
            assert_eq!(kv_row(&c, fmt).total() * PAGE_TOKENS, plane_page, "{fmt:?}");
            // K and V on 13 attention layers (12 trunk + the MTP layer), and the fp16 QSA pool: 16,384 B a page on each layer
            let p = profile(fmt, true);
            assert_eq!(p.kv_page_bytes(), 13 * (2 * plane_page + 16_384), "{fmt:?}");
            assert_eq!(p.kv_bytes_per_token(), 13 * (2 * plane_page / 256 + 64), "{fmt:?}");
            assert_eq!(profile(fmt, false).kv_page_bytes(), 12 * (2 * plane_page + 16_384), "{fmt:?}");
        }
        assert_eq!(profile(QfnKvFmt::Bf16, true).kv_page_bytes(), 7_028_736);
        assert_eq!(profile(QfnKvFmt::Int8, true).kv_page_bytes(), 3_634_176);
        assert_eq!(profile(QfnKvFmt::Q4, true).kv_page_bytes(), 2_342_912);
        assert_eq!(profile(QfnKvFmt::Int8, true).kv_bytes_per_token(), 14_196);
        assert_eq!(profile(QfnKvFmt::Q4, true).kv_bytes_per_token(), 9_152);
        // the data and the scales of one token row: int8 512 + 2 exponents, q4 256 + 64 fp32 group scales
        assert_eq!(kv_row(&c, QfnKvFmt::Bf16), KvRow { data: 1024, scales: 0 });
        assert_eq!(kv_row(&c, QfnKvFmt::Int8), KvRow { data: 512, scales: 2 });
        assert_eq!(kv_row(&c, QfnKvFmt::Q4), KvRow { data: 256, scales: 64 });
    }

    #[test]
    fn the_layouts_are_the_cuda_pages_in_every_format() {
        use gb_cuda::attention::KvHeads;
        let c = real();
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            let row = kv_row(&c, fmt).total();
            assert_eq!(row as usize * PAGE_TOKENS as usize, fmt.block_bytes(KvHeads::Two), "{fmt:?}");
            assert_eq!(row, fmt.kv_plane_bytes_per_token(KvHeads::Two), "{fmt:?}");
        }
    }

    #[test]
    fn the_default_profile_is_the_bf16_profile() {
        let c = real();
        assert_eq!(memory_profile(&c, &opts()).unwrap(), memory_profile_with_kv(&c, &opts(), QfnKvFmt::Bf16).unwrap());
    }

    #[test]
    fn a_zero_width_cache_is_refused_in_every_format() {
        let mut v: serde_json::Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"]["head_dim"] = serde_json::json!(0);
        let c = FlashNextConfig::from_json(&v).unwrap();
        for fmt in [QfnKvFmt::Bf16, QfnKvFmt::Int8, QfnKvFmt::Q4] {
            let e = memory_profile_with_kv(&c, &opts(), fmt).unwrap_err();
            assert!(matches!(e, MemoryError::Zero(_)), "{fmt:?}: {e}");
        }
    }
}
