//! Exact one-DGX-Spark unified-memory admission for HY4-Flash.

use super::alloc::{
    fast_decode_scratch_bytes, forward_workspace_bytes, index_rows, logits_bytes, prefill_chunk, shared_scratch_pool_bytes,
    swa_ring_stride, valid_prefill_chunk, DECODE_MOE_ROWS, DFLY_GATE_BYTES, MLA_INNER_ROWS, MLA_SPLITS, MLA_SPLIT_MAX_ROWS,
    SELECTION_STRIDE,
};
use super::config::HyV4FlashConfig;
use gb_cuda::moe::MoeDims;
use gb_cuda::moe_prefill::PrefillScratch;

pub const GIB: u64 = 1 << 30;
/// The Engram plane at the default cache budget, and its floor: `engram_lru_plane_bytes` never returns less.
pub const ENGRAM_LRU_BYTES: u64 = 2 * GIB;
/// Headroom above the cache budget inside the Engram plane, for the staged-admission buffers and the pool queues (not cache).
pub const ENGRAM_PLANE_SLACK_BYTES: u64 = 512 << 20;
/// The `MemAvailable` a plan leaves free. `device.rs` refuses a weight load that would drop below it (2.50 GiB).
pub const MEM_AVAILABLE_FLOOR_BYTES: u64 = 2560 << 20;
/// The SWA rings at the 512-row chunk: 30 SWA layers x (512 window + 512 chunk) slots x 576 x 2 B. The chunk sets the ring's extra slots
/// (see [`swa_ring_bytes`]); this is the wave-5 size.
pub const SWA_RING_BYTES_512: u64 = 35_389_440;
pub const SPARSE_Q4_BYTES_PER_TOKEN_PER_LAYER: u64 = 400;
pub const INDEX_VALUES_PER_TOKEN_PER_LAYER: u64 = 128;

pub const fn gib_tenths(tenths: u64) -> u64 {
    tenths * GIB / 10
}

pub const fn gib_hundredths(hundredths: u64) -> u64 {
    hundredths * GIB / 100
}

pub const SPARK_MEM_AVAILABLE: u64 = gib_hundredths(12_168);

/// The Engram plane for a cache budget of `cache_bytes`: 2 GiB, or the budget plus 512 MiB when a larger budget is set.
pub fn engram_lru_plane_bytes(cache_bytes: u64) -> u64 {
    ENGRAM_LRU_BYTES.max(cache_bytes.saturating_add(ENGRAM_PLANE_SLACK_BYTES))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexPool {
    Unpooled,
    Pooled4,
}

impl IndexPool {
    fn ratio(self) -> u64 {
        match self {
            Self::Unpooled => 1,
            Self::Pooled4 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorState {
    BusyCold,
    BusyWarm,
    Idle,
}

impl AnchorState {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::BusyCold => gib_tenths(162),
            Self::BusyWarm => gib_tenths(183),
            Self::Idle => gib_tenths(205),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::BusyCold => "busy-cold",
            Self::BusyWarm => "busy-warm",
            Self::Idle => "idle",
        }
    }
}

pub fn sparse_q4_bytes(c: &HyV4FlashConfig, context: u64) -> u64 {
    c.sparse_layers().len() as u64 * SPARSE_Q4_BYTES_PER_TOKEN_PER_LAYER * context
}

pub fn index_bytes(c: &HyV4FlashConfig, context: u64, pool: IndexPool) -> u64 {
    c.sparse_layers().len() as u64 * INDEX_VALUES_PER_TOKEN_PER_LAYER * 2 * context / pool.ratio()
}

/// The SWA rings of one slot: every SWA layer holds `swa_ring_stride(window, chunk)` slots of `kv_rank + qk_rope` bf16. The chunk sets the
/// extra slots (F1): 512 rows add 512 slots per layer, 1024 add 1024 and 2048 add 2048.
pub fn swa_ring_bytes(c: &HyV4FlashConfig, chunk: usize) -> u64 {
    c.swa_layers().len() as u64 * swa_ring_stride(c.sliding_window, chunk) as u64 * (c.kv_rank + c.qk_rope) as u64 * 2
}

/// F2 rollback state: per sparse layer, one `prev_current` snapshot per slot (4 members x 128 bf16) and one shared
/// `verify_cur` (DECODE_MOE_ROWS rows x 128 bf16). Allocated in `alloc::State`.
pub fn indexer_rollback_bytes(c: &HyV4FlashConfig, slots: u64) -> u64 {
    let per_layer = slots * 4 * 128 * 2 + DECODE_MOE_ROWS as u64 * 128 * 2;
    c.sparse_layers().len() as u64 * per_layer
}

pub fn dfly_query_bytes(c: &HyV4FlashConfig) -> u64 {
    c.dfly.layers as u64
        * (c.dfly.query_slots() as u64 * SPARSE_Q4_BYTES_PER_TOKEN_PER_LAYER + c.dfly.padded_index_entries() as u64 * 2)
}

/// Device bytes of the MoE prefill scratch for `rows`: [`PrefillScratch::bytes_for`] within its row cap, or the same
/// buffer layout priced directly for the 8192 tier (the unowned `moe_prefill::MAX_ROWS` guard currently stops at 4096).
pub fn moe_prefill_scratch_bytes(dims: &MoeDims, rows: usize) -> u64 {
    if let Ok(bytes) = PrefillScratch::bytes_for(dims, rows) {
        return bytes as u64;
    }
    let (hidden, inter, experts, topk) = (dims.hidden, dims.inter, dims.experts, dims.topk);
    let p = rows * topk;
    let cap = gb_cuda::moe_prefill::item_cap(p, experts);
    let s = gb_cuda::moe_prefill::padded_rows(p, experts);
    let b = p.div_ceil(gb_cuda::moe_prefill::PLAN_CHUNK);
    (rows * experts * 2
        + p * 4 // pick
        + p * 2 // wts
        + p * 4 // wts_f32
        + p * 4 // pick_local
        + s * 4 // spair
        + 3 * cap * 16 // items
        + 16 // nitems
        + b * experts * 4 // plan_hist
        + experts * 4 // plan_toff
        + experts * 4 // plan_cnt
        + 3 * experts * 4 // plan_cls
        + s * hidden * 2 // xs_g
        + s * hidden * 2 // xs_u
        + s * inter * 2 // xd
        + p * hidden * 4) as u64 // y_pairs
}

/// Device bytes of the [`alloc::Scratch`] buffers that a forward `chunk` rows wide sizes, over a `capacity`-token context. Every buffer
/// that scales with the chunk is here, with the exact sizes `Scratch::alloc` makes: the residual stream and the attention rows, the
/// routed-expert and Engram rows, the index selection, the MoE prefill scratch ([`PrefillScratch::bytes_for`]) and the EXL3 workspace
/// ([`forward_workspace_bytes`]). Three are capped and do not grow with the chunk: the logits (one decode block), the head rows (one decode
/// block) and the indexer's `scores` and `idx_q` (one [`INDEX_BATCH_ROWS`] piece). The chunk-independent buffers are in
/// [`fixed_scratch_bytes`].
pub fn chunk_scratch_bytes(c: &HyV4FlashConfig, chunk: usize, capacity: usize) -> u64 {
    let (r, h) = (chunk as u64, c.hidden as u64);
    let ir = index_rows(chunk) as u64;
    let dims = MoeDims {
        hidden: c.moe.latent,
        inter: c.moe.intermediate,
        experts: c.moe.experts,
        topk: c.moe.top_k,
        scale: 1.0,
        limit: 1.0,
    };
    let moe_prefill = moe_prefill_scratch_bytes(&dims, chunk);
    r * 16 // ids, slots, positions, alive
        + r * h * 2 // embedded
        + r * 4 * h * 4 // streams
        + r * h * 2 // norm
        + r * c.q_rank as u64 * 2 // q_a
        + shared_scratch_pool_bytes(c, chunk) as u64 // q, gate, attn, a, b, c, f32a, f32b, eng_k, eng_v pool
        + r * 576 * 2 // kv
        + r * c.moe.latent as u64 * 2 // latent
        + r * 4 * 4 // post
        + logits_bytes(c.vocab) as u64 // logits: one decode block
        + 2 * r * 64 * 4 // top_ids, top_vals
        + DECODE_MOE_ROWS as u64 * h * 2 // head_norm: one decode block of normalised rows
        + r * SELECTION_STRIDE as u64 * 4 // indices
        + r * 2 * 4 // meta
        + ir * capacity.div_ceil(4) as u64 * 4 // scores
        + (r + 4) * 128 * 2 // idx_cur
        + ir * 16 * 128 * 4 // idx_q
        + r * 16 * 96 * 2 // engram
        + forward_workspace_bytes(c, chunk) as u64 // ws
        + moe_prefill
}

/// Device bytes of the [`alloc::Scratch`] buffers that do not depend on the chunk: the MLA `ql`, `ov` and split scratch, the decode fast
/// paths' top-k and iHC partials ([`fast_decode_scratch_bytes`]), the DFly buffers and the draft and argmax slots. Not priced: the decode
/// MoE scratch (a plan-dependent few MiB, `MoeScratch::bytes_for`) and the sigmoid table.
pub fn fixed_scratch_bytes(c: &HyV4FlashConfig) -> u64 {
    let h = c.hidden as u64;
    let heads = c.swa_heads.max(c.heads) as u64;
    let q = c.dfly.query_slots().max(6) as u64;
    let lc = if c.dfly.enable_logit_correction {
        let rank = c.dfly.logit_correction_rank as u64;
        let inter = c.dfly.logit_correction_intermediate_size as u64;
        2 * rank * 2 + inter * 2 + (h + rank) * 2 + c.vocab as u64 * 4
    } else {
        0
    };
    fast_decode_scratch_bytes() as u64
        + MLA_INNER_ROWS as u64 * c.swa_heads as u64 * 512 * 2 // mla_ql (fp16 rows; fp32 q16-off capped at half)
        + MLA_INNER_ROWS as u64 * c.swa_heads as u64 * 512 * 2 // mla_ov
        + MLA_SPLIT_MAX_ROWS as u64 * heads * MLA_SPLITS as u64 * 514 * 4 // mla_split (also holds mla_gnorm: 8 * heads * 4 B)
        + 8 * 4 + 2 * 256 * 4 // draft_ids, argmax_vals, argmax_ids
        + 5 * q * h * 2 // dfly_h, dfly_carry, dfly_z, dfly_f, dfly_e
        + 8 * 4 // dfly_conf
        + DFLY_GATE_BYTES as u64 // dfly_gate
        + lc // logit-correction scratch
}

/// Device bytes a prefill chunk costs at build: its chunk scratch, the fixed scratch, and one SWA ring per slot (`State::alloc` allocates
/// every slot's rings up front).
pub fn chunk_build_bytes(c: &HyV4FlashConfig, chunk: usize, slots: usize, context: usize) -> u64 {
    chunk_scratch_bytes(c, chunk, context) + fixed_scratch_bytes(c) + slots as u64 * swa_ring_bytes(c, chunk)
}

/// `Ok` when the chunk's build bytes fit in `budget`, the memory free above the server's floor. The engine admits the first chunk of the
/// ladder that passes (`alloc::first_fitting`).
pub fn prefill_chunk_fits(c: &HyV4FlashConfig, chunk: usize, slots: usize, context: usize, budget: u64) -> Result<(), String> {
    let need = chunk_build_bytes(c, chunk, slots, context);
    if need <= budget {
        return Ok(());
    }
    Err(format!("needs {need} B of scratch and rings, {budget} B free above the floor"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotPlanes {
    pub swa_ring: u64,
    pub sparse_q4: u64,
    pub index: u64,
    pub dfly_query: u64,
}

impl SlotPlanes {
    pub fn new(c: &HyV4FlashConfig, context: u64, pool: IndexPool, chunk: usize) -> Self {
        Self {
            swa_ring: swa_ring_bytes(c, chunk),
            sparse_q4: sparse_q4_bytes(c, context),
            index: index_bytes(c, context, pool),
            dfly_query: dfly_query_bytes(c),
        }
    }

    pub fn total(self) -> u64 {
        self.swa_ring + self.sparse_q4 + self.index + self.dfly_query
    }
}

#[derive(Clone, Debug)]
pub struct SparkAdmission<'a> {
    pub config: &'a HyV4FlashConfig,
    pub mem_available: u64,
    /// Sum of actual primary pack payload bytes selected by the bind plan.
    pub weight_bytes: u64,
    /// Actual bind-plan device scratch, not a pack-size estimate.
    pub bind_scratch_bytes: u64,
    pub slots: usize,
    pub context: u64,
    pub index_pool: IndexPool,
    pub anchor: AnchorState,
    pub vision_bytes: u64,
    pub activation_bytes: u64,
    pub prefix_cache_bytes: u64,
    /// The Engram cache budget in bytes (`engram::engram_cache_bytes()`), which sizes the Engram plane.
    pub engram_cache_bytes: u64,
    /// The prefill chunk (512, 1024, 2048, 4096 or 8192 rows) the rings and the `Scratch` are sized for (`alloc::prefill_chunk`).
    pub prefill_chunk: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneBytes {
    pub name: &'static str,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct SparkPlan {
    pub context: u64,
    pub slots: usize,
    pub engram_lru: u64,
    pub per_slot: SlotPlanes,
    pub planes: Vec<PlaneBytes>,
    pub required: u64,
    pub headroom: u64,
}

impl SparkPlan {
    pub fn admit(input: SparkAdmission<'_>) -> Result<Self, String> {
        if input.slots == 0 || input.context == 0 {
            return Err("HY4-Flash admission requires at least one slot and one context token".into());
        }
        if input.context > input.config.max_positions as u64 {
            return Err(format!("context {} exceeds max_position_embeddings {}", input.context, input.config.max_positions));
        }
        if !valid_prefill_chunk(input.prefill_chunk) {
            return Err(format!("HY4-Flash prefill chunk must be 512, 1024, 2048, 4096 or 8192, not {}", input.prefill_chunk));
        }
        let per_slot = SlotPlanes::new(input.config, input.context, input.index_pool, input.prefill_chunk);
        let engram_lru = engram_lru_plane_bytes(input.engram_cache_bytes);
        let scratch =
            chunk_scratch_bytes(input.config, input.prefill_chunk, input.context as usize) + fixed_scratch_bytes(input.config);
        let planes = vec![
            PlaneBytes { name: "weights", bytes: input.weight_bytes },
            PlaneBytes { name: "bind scratch", bytes: input.bind_scratch_bytes },
            PlaneBytes { name: "prefill chunk scratch", bytes: scratch },
            PlaneBytes { name: "Engram LRU", bytes: engram_lru },
            PlaneBytes { name: "SWA rings", bytes: per_slot.swa_ring * input.slots as u64 },
            PlaneBytes { name: "Sparse MLA Q4 KV", bytes: per_slot.sparse_q4 * input.slots as u64 },
            PlaneBytes { name: "IndexPool", bytes: per_slot.index * input.slots as u64 },
            PlaneBytes { name: "indexer rollback", bytes: indexer_rollback_bytes(input.config, input.slots as u64) },
            PlaneBytes { name: "DFly query blocks", bytes: per_slot.dfly_query * input.slots as u64 },
            PlaneBytes { name: "vision", bytes: input.vision_bytes },
            PlaneBytes { name: "activation", bytes: input.activation_bytes },
            PlaneBytes { name: "prefix cache", bytes: input.prefix_cache_bytes },
            PlaneBytes { name: "anchor", bytes: input.anchor.bytes() },
        ];
        let required = planes.iter().try_fold(0u64, |sum, p| sum.checked_add(p.bytes)).ok_or("memory plan overflow")?;
        let needed = required.checked_add(MEM_AVAILABLE_FLOOR_BYTES).ok_or("memory plan overflow")?;
        if needed > input.mem_available {
            return Err(format!(
                "HY4-Flash admission exceeds MemAvailable: planes {required} B + {MEM_AVAILABLE_FLOOR_BYTES} B floor > available {} B (context {}, slots {}, anchor {}, engram cache {} B, prefill chunk {}); planes: {}",
                input.mem_available,
                input.context,
                input.slots,
                input.anchor.name(),
                input.engram_cache_bytes,
                input.prefill_chunk,
                planes.iter().map(|p| format!("{}={} B", p.name, p.bytes)).collect::<Vec<_>>().join(", ")
            ));
        }
        Ok(Self {
            context: input.context,
            slots: input.slots,
            engram_lru,
            per_slot,
            planes,
            required,
            headroom: input.mem_available - needed,
        })
    }

    pub fn log_line(&self) -> String {
        format!(
            "rexl3 event=hy4_memory context={} slots={} required_bytes={} headroom_bytes={} {}",
            self.context,
            self.slots,
            self.required,
            self.headroom,
            self.planes.iter().map(|p| format!("{}={}", p.name, p.bytes)).collect::<Vec<_>>().join(" ")
        )
    }
}

use crate::family::MemorySource;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape};

pub struct HyV4FlashMemorySource(pub HyV4FlashConfig);

impl HyV4FlashMemorySource {
    /// The profile at the prefill chunk `chunk`: the rings and the scratch are priced for it. The engine admits each chunk of the auto
    /// ladder through this.
    pub fn profile_for_chunk(&self, opts: &MemoryOptions, chunk: usize) -> Result<MemoryProfile, MemoryError> {
        if opts.mtp && self.0.dfly.layers != 5 {
            return Err(MemoryError::Inconsistent("hy_v4_flash: DFly2 speculation requires five layers".into()));
        }
        // HY4 prefills and steps in the chunk it is sized for, whatever the server's `--prefill-chunk` says: the rings and the scratch
        // are sized for that chunk, so the plan prices it.
        let opts = MemoryOptions { prefill_rows: chunk, ..*opts };
        let shape = StepShape {
            page_tokens: crate::kvtables::BLOCK_TOKENS as u64,
            window_rows: opts.window_rows as u64,
            scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
        };
        MemoryProfile::new(&HyV4FlashMemory { cfg: &self.0, opts }, shape)
    }
}

impl MemorySource for HyV4FlashMemorySource {
    /// The profile at the default prefill chunk (2048).
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        self.profile_for_chunk(opts, prefill_chunk())
    }
}

struct HyV4FlashMemory<'a> {
    cfg: &'a HyV4FlashConfig,
    opts: MemoryOptions,
}

impl MemoryModel for HyV4FlashMemory<'_> {
    fn family(&self) -> &str {
        "hy_v4_flash"
    }

    fn kv_layout(&self) -> KvLayout {
        let sparse = self.cfg.sparse_layers().len() as u64;
        KvLayout::new()
            .with(KvLayerClass {
                name: "sparse_mla_q4",
                layers: sparse,
                planes: vec![KvPlane::per_token("q4_latent_rope_scaling", SPARSE_Q4_BYTES_PER_TOKEN_PER_LAYER, 1)],
            })
            .with(KvLayerClass {
                name: "compressed_index",
                layers: sparse,
                planes: vec![KvPlane::pooled("index_key", INDEX_VALUES_PER_TOKEN_PER_LAYER, 4, 2)],
            })
    }

    fn recurrent_layers(&self) -> u64 {
        self.cfg.swa_layers().len() as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        swa_ring_bytes(self.cfg, self.opts.prefill_rows)
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        self.cfg.swa_layers().len() as u64 * (self.cfg.kv_rank + self.cfg.qk_rope) as u64 * 2
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        // `rows` is the chunk (or a decode window, which the chunk covers): the chunk's buffers, over the context the scores index.
        chunk_scratch_bytes(self.cfg, rows as usize, self.opts.max_context) + fixed_scratch_bytes(self.cfg)
    }

    fn activation_reserve(&self) -> u64 {
        0 // the serving admission charges the actual bind-plan scratch explicitly
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.opts.mtp {
            dfly_query_bytes(self.cfg)
        } else {
            0
        }
    }

    fn vision(&self) -> Option<gb_sched::VisionMemory> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::alloc::{first_fitting, INDEX_BATCH_ROWS, PREFILL_CHUNK_LADDER};
    use crate::families::hy_v4_flash::config::HyV4FlashConfig;

    const CHUNKS: [usize; 5] = [512, 1024, 2048, 4096, 8192];
    const MIB: u64 = 1 << 20;

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap()
    }

    fn admission(c: &HyV4FlashConfig, chunk: usize, mem_available: u64) -> SparkAdmission<'_> {
        SparkAdmission {
            config: c,
            mem_available,
            weight_bytes: 70 * GIB,
            bind_scratch_bytes: 123_456,
            slots: 1,
            context: 262_144,
            index_pool: IndexPool::Pooled4,
            anchor: AnchorState::BusyWarm,
            vision_bytes: 111,
            activation_bytes: 222,
            prefix_cache_bytes: 333,
            engram_cache_bytes: 512 << 20,
            prefill_chunk: chunk,
        }
    }

    #[test]
    fn spark_planes_match_the_exact_262k_contract_and_scale_to_512k_and_1m() {
        let c = config();
        assert_eq!(ENGRAM_LRU_BYTES, 2 * GIB);
        assert_eq!(SWA_RING_BYTES_512, 35_389_440);
        assert_eq!(swa_ring_bytes(&c, 512), SWA_RING_BYTES_512, "30 SWA layers x (512 + 512) slots x 1152 B");
        assert_eq!(swa_ring_bytes(&c, 1024), 53_084_160, "30 x (512 + 1024) x 1152");
        assert_eq!(swa_ring_bytes(&c, 2048), 88_473_600, "30 x (512 + 2048) x 1152");
        assert_eq!(indexer_rollback_bytes(&c, 1), 12 * (4 * 128 * 2 + 16 * 128 * 2));
        assert_eq!(sparse_q4_bytes(&c, 262_144), 1_258_291_200);
        assert_eq!(index_bytes(&c, 262_144, IndexPool::Unpooled), 805_306_368);
        assert_eq!(index_bytes(&c, 262_144, IndexPool::Pooled4), 201_326_592);
        for (context, q4, index) in [
            (262_144, 1_258_291_200, 201_326_592),
            (524_288, 2_516_582_400, 402_653_184),
            (1_048_576, 5_033_164_800, 805_306_368),
        ] {
            for chunk in CHUNKS {
                let planes = SlotPlanes::new(&c, context, IndexPool::Pooled4, chunk);
                assert_eq!(planes.sparse_q4, q4);
                assert_eq!(planes.index, index);
                assert_eq!(planes.swa_ring, swa_ring_bytes(&c, chunk));
            }
        }
    }

    #[test]
    fn one_spark_admits_all_three_context_caps_and_fails_one_byte_early_at_every_chunk() {
        let c = config();
        for chunk in CHUNKS {
            for (context, anchor) in [
                (262_144, AnchorState::BusyCold),
                (262_144, AnchorState::BusyWarm),
                (262_144, AnchorState::Idle),
                (524_288, AnchorState::BusyCold),
                (524_288, AnchorState::BusyWarm),
                (524_288, AnchorState::Idle),
                (1_048_576, AnchorState::BusyCold),
                (1_048_576, AnchorState::BusyWarm),
                (1_048_576, AnchorState::Idle),
            ] {
                let input = SparkAdmission { context, anchor, ..admission(&c, chunk, SPARK_MEM_AVAILABLE) };
                let plan = SparkPlan::admit(input.clone()).unwrap();
                assert_eq!(plan.context, context);
                assert_eq!(plan.engram_lru, ENGRAM_LRU_BYTES);
                let exact = SparkAdmission { mem_available: plan.required + MEM_AVAILABLE_FLOOR_BYTES, ..input.clone() };
                assert!(SparkPlan::admit(exact).is_ok(), "chunk {chunk} context {context}");
                let early = SparkAdmission { mem_available: plan.required + MEM_AVAILABLE_FLOOR_BYTES - 1, ..input };
                let error = SparkPlan::admit(early).unwrap_err();
                assert!(
                    error.contains("MemAvailable") && error.contains("Engram LRU") && error.contains("prefill chunk scratch"),
                    "{error}"
                );
            }
        }
        assert_eq!(AnchorState::BusyCold.bytes(), gib_tenths(162));
        assert_eq!(AnchorState::BusyWarm.bytes(), gib_tenths(183));
        assert_eq!(AnchorState::Idle.bytes(), gib_tenths(205));
    }

    #[test]
    fn the_engram_plane_follows_the_cache_budget_and_the_floor_stays_free() {
        assert_eq!(MEM_AVAILABLE_FLOOR_BYTES, 2_684_354_560, "2.50 GiB, the floor device.rs keeps during a weight load");
        assert_eq!(engram_lru_plane_bytes(0), 2 * GIB);
        assert_eq!(engram_lru_plane_bytes(512 * MIB), 2 * GIB, "the default budget sits inside the 2 GiB plane");
        assert_eq!(engram_lru_plane_bytes(4096 * MIB), 4096 * MIB + 512 * MIB);
        assert_eq!(engram_lru_plane_bytes(8192 * MIB), 8192 * MIB + 512 * MIB);
        let c = config();
        let admit = |cache_bytes: u64, mem_available: u64| {
            SparkPlan::admit(SparkAdmission {
                engram_cache_bytes: cache_bytes,
                mem_available,
                anchor: AnchorState::BusyWarm,
                ..admission(&c, 1024, mem_available)
            })
        };
        let small = admit(512 * MIB, SPARK_MEM_AVAILABLE).unwrap();
        let big = admit(4096 * MIB, SPARK_MEM_AVAILABLE).unwrap();
        assert_eq!(big.engram_lru, 4096 * MIB + 512 * MIB);
        assert_eq!(
            big.required - small.required,
            big.engram_lru - small.engram_lru,
            "only the Engram plane grows with the cache budget"
        );
        // With a 4 GiB cache the plan keeps 2.50 GiB of MemAvailable free: the exact fit admits, one byte less refuses.
        assert!(admit(4096 * MIB, big.required + MEM_AVAILABLE_FLOOR_BYTES).is_ok());
        let error = admit(4096 * MIB, big.required + MEM_AVAILABLE_FLOOR_BYTES - 1).unwrap_err();
        assert!(error.contains("floor") && error.contains("Engram LRU=4831838208 B"), "{error}");
    }

    /// The prices of the chunk-dependent scratch at the 262K contract, and what the chunk adds over 512. The 512 column is the wave-5
    /// layout except for the logits, which now hold one decode block (16 rows) where wave 5 held 512 rows.
    #[test]
    fn the_prefill_chunk_scratch_is_priced_per_chunk_and_the_logits_stay_one_decode_block() {
        let c = config();
        let mut priced = Vec::new();
        for chunk in CHUNKS {
            priced.push((chunk, chunk_scratch_bytes(&c, chunk, 262_144), fixed_scratch_bytes(&c)));
        }
        let (_, s512, fixed) = priced[0];
        let (_, s1024, _) = priced[1];
        let (_, s2048, _) = priced[2];
        let (_, s4096, _) = priced[3];
        let (_, s8192, _) = priced[4];
        // Print the table so a run records the exact numbers (cargo test -- --nocapture).
        eprintln!("hy4 chunk scratch @262144: 512={s512} 1024={s1024} 2048={s2048} 4096={s4096} 8192={s8192} fixed={fixed}");
        assert!(
            s512 < s1024 && s1024 < s2048 && s2048 < s4096 && s4096 < s8192,
            "the chunk-dependent scratch grows with the chunk"
        );
        // The logits are the one decode block at every chunk: the wave-5 512-row logits (247_463_936 B) are gone.
        assert_eq!(logits_bytes(c.vocab), 7_733_248);
        assert_eq!(512 * c.vocab * 4, 247_463_936, "the wave-5 logits held 512 rows");
        assert!(logits_bytes(c.vocab) * 32 == 512 * c.vocab * 4, "one decode block is 1/32 of the wave-5 512-row logits");
        // The indexer's scores and idx_q stop growing at INDEX_BATCH_ROWS: a 2048-row chunk costs the same index scratch as a 512-row one.
        assert_eq!(index_rows(2048), INDEX_BATCH_ROWS);
        assert_eq!(index_rows(512), 512);
    }

    #[test]
    fn the_chunk_budget_is_pinned_at_every_tier_including_the_opt_in_4096_and_8192() {
        let c = config();
        let ctx = 262_144;
        assert_eq!(fixed_scratch_bytes(&c), 277_600_336, "the chunk-independent scratch (MLA_INNER_ROWS 2048: +160 MiB)");
        for (chunk, scratch, ring) in [
            (512, 502_219_456, 35_389_440),
            (1024, 720_235_200, 53_084_160),
            (2048, 1_156_266_688, 88_473_600),
            (4096, 2_095_438_528, 159_252_480),
            (8192, 3_973_782_208, 300_810_240),
        ] {
            assert_eq!(chunk_scratch_bytes(&c, chunk, ctx), scratch, "chunk {chunk}: the chunk-priced scratch at 262,144 tokens");
            assert_eq!(swa_ring_bytes(&c, chunk), ring, "chunk {chunk}: the SWA rings of one slot");
        }
        assert_eq!(chunk_build_bytes(&c, 2048, 1, ctx), 1_522_340_624, "the 2048 build: scratch, fixed scratch and one ring");
        assert_eq!(chunk_build_bytes(&c, 4096, 1, ctx), 2_532_291_344, "the 4096 build");
        assert_eq!(chunk_build_bytes(&c, 4096, 1, 1_048_576), 2_934_944_528, "the 4096 build at 1M ctx");
        assert_eq!(chunk_build_bytes(&c, 8192, 1, ctx), 4_552_192_784, "the 8192 build");
        assert_eq!(chunk_build_bytes(&c, 8192, 1, 1_048_576), 4_954_845_968, "the 8192 build at 1M ctx");
    }

    /// The auto ladder at the budgets, then the explicit tier: the first tier whose build bytes fit above the floor, a refusal naming
    /// every tier when none does, and no fallback for an explicit request.
    #[test]
    fn the_auto_ladder_takes_the_first_chunk_whose_build_bytes_fit_above_the_floor() {
        let c = config();
        let ladder =
            |budget: u64| first_fitting(&PREFILL_CHUNK_LADDER, |chunk| prefill_chunk_fits(&c, chunk, 1, 262_144, budget));
        assert_eq!(ladder(5 * GIB), Ok(8192), "8192 builds 4,552,192,784 B: the auto ladder takes it when it fits");
        assert_eq!(ladder(4 * GIB), Ok(4096), "4096 builds 2,532,291,344 B");
        assert_eq!(ladder(2 * GIB), Ok(2048), "2048 builds 1,522,340,624 B");
        assert_eq!(ladder(1_100_000_000), Ok(1024), "1024 builds 1,050,919,696 B");
        assert_eq!(ladder(900_000_000), Ok(512), "512 builds 815,209,232 B");
        assert!(ladder(700_000_000).unwrap_err().starts_with("no prefill chunk fits"), "not even 512 fits in 700 MB");
        let explicit = first_fitting(&[8192], |chunk| prefill_chunk_fits(&c, chunk, 1, 262_144, 4 * GIB));
        assert!(explicit.unwrap_err().starts_with("prefill chunk 8192 does not fit"), "an explicit tier never falls back");
    }

    #[test]
    fn the_admission_charges_the_chunk_scratch_and_the_profile_prices_the_chunk() {
        let c = config();
        for chunk in CHUNKS {
            let plan = SparkPlan::admit(admission(&c, chunk, SPARK_MEM_AVAILABLE)).unwrap();
            let scratch = plan.planes.iter().find(|p| p.name == "prefill chunk scratch").unwrap().bytes;
            assert_eq!(scratch, chunk_scratch_bytes(&c, chunk, 262_144) + fixed_scratch_bytes(&c), "chunk {chunk}");
            let rings = plan.planes.iter().find(|p| p.name == "SWA rings").unwrap().bytes;
            assert_eq!(rings, swa_ring_bytes(&c, chunk), "one slot");
        }
        // A plan whose chunk is not a prefill chunk is refused by name.
        let bad = SparkPlan::admit(admission(&c, 16_384, SPARK_MEM_AVAILABLE)).unwrap_err();
        assert!(bad.contains("prefill chunk must be 512, 1024, 2048, 4096 or 8192"), "{bad}");
    }

    #[test]
    fn the_capped_index_scratch_is_constant_and_the_workspace_follows_the_chunk() {
        let c = config();
        let cap = 262_144;
        // Doubling the context doubles `scores` per indexer piece only: at a 2048-row chunk that is 512 rows x 65536 more groups x 4 B,
        // not 2048 rows' worth (which would be 537 MB). This is the capped-scores claim.
        let per_context_doubling = chunk_scratch_bytes(&c, 2048, 2 * cap) - chunk_scratch_bytes(&c, 2048, cap);
        assert_eq!(per_context_doubling, INDEX_BATCH_ROWS as u64 * (cap as u64 / 4) * 4, "scores hold one 512-row piece at 2048");
        assert_eq!(per_context_doubling, 134_217_728, "128 MiB");
        assert!(
            chunk_scratch_bytes(&c, 2048, cap) - chunk_scratch_bytes(&c, 512, cap) < 2 * GIB,
            "the chunk adds under 2 GiB over 512"
        );
        assert_eq!(forward_workspace_bytes(&c, 512), 64 << 20);
        assert!(forward_workspace_bytes(&c, 4096) > forward_workspace_bytes(&c, 2048));
    }
}
