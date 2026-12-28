//! The load plan: every tensor of a DeepSeek-V4.1-Flash pack, classified into exactly one of three kinds of memory, and the
//! arithmetic that decides whether the result fits a device.
//!
//! ## Why the plan is partial
//!
//! The pack is 332.5 GB of tensors and the device has 121 GiB. No plan that loads it whole exists, so a plan that pretended to
//! would be a plan that lies. [`LoadPlan`] therefore *classifies* rather than enumerates allocations:
//!
//! * [`Placement::Resident`] — in device memory for the life of the process: the embedding and head, the MLA projections, the
//!   compressors and indexers, the shared experts, the routers, the mHC coefficients, the norms, the engram branch's eight
//!   projections, all three NextN layers and the vision tower with its aligner. 18,750,160,200 B (18.750 GB).
//! * [`Placement::ExpertCache`] — the 46,080 routed EXL3 experts: 111,005,061,120 B (111.005 GB) that a *budget* decides how much
//!   of to keep. [`LoadPlan::expert_budget_bytes`] is that budget, and everything above it is streamed per token.
//! * [`Placement::Sidecar`] — the two engram tables: 202,758,032,400 B (202.758 GB) addressed through an `mmap` of the shard, never
//!   copied to the device. They are load *items* in the sense that they must be readable; they are not device bytes.
//!
//! ## Admission
//!
//! [`admit`] takes the plan, the device's available bytes, a context length and a slot count and returns either a full accounting
//! (`resident + slab + window + KV + scratch + rope + runtime reserve + headroom`, every term named and every term an allocation)
//! or an [`AdmissionError`] that says which term overflowed and by how many bytes. Two rules it keeps, because every alternative is
//! a silent failure:
//!
//! * it never shrinks the context unless the caller asked it to ([`AdmissionRequest::shrink_context`]), and when it does the
//!   admitted length is in [`Admission::context`] next to the requested one;
//! * it never shrinks the expert slab silently: a slab that does not fit is [`AdmissionError::ExpertSlabOverflow`] carrying the
//!   largest slab that does, unless the caller asked for [`AdmissionRequest::shrink_slab`].
//!
//! **Every term is a constructor.** The KV is [`gb_cuda::dsv4_attn::Dsv4Planes`] — this pack allocates no paged latent, so the
//! latent/compressed/indexer formulas in [`super::alloc`] are *not* charged on top of it; the scratch is
//! [`super::model::Scratch::bytes_for`], the buffers `Dsv41Model::new` allocates, not the nominal [`super::alloc::scratch_bytes`]
//! workspace nothing allocates; the headroom defaults to zero because the floor already is the margin; and the runtime reserve is
//! the measured [`runtime_reserve_for`] (0.68 GiB + 1.5% of the allocated bytes) rather than a flat guess.
//!
//! The measured starting point (121 GiB device, 32,768-token context, one slot, fp16): resident 18.750 GB + KV 1.446 GB +
//! scratch 0.101 GB + rope 0.017 GB + the measured reserve leaves 108,823,634,856 B of expert slab — 98.0% of the experts, so
//! about 7 experts a layer stream. On the Spark's 118.118 GiB of `MemAvailable` less a 0.5 GiB floor it is 93.98 GiB of slab,
//! 13,665 of the 15,360 experts resident and 9.40 GiB streamed (q4: 94.77 GiB of slab, 13,796 resident, 8.61 GiB streamed).

use super::alloc::{self, KvQuant};
use super::config::DeepseekV41Config;
use super::inventory::Component;
use super::weights::{
    DeepseekV41Weights, Engram, Exl3Linear, Fp8Linear, Hc, Indexer, LmHead, Mla, MtpExpert, MtpLayer, Router, SharedExperts,
    Tensor, TrunkLayer, Vision, VisionLinear, WkvProj,
};
use std::collections::BTreeMap;

/// The default headroom: **zero**. The margin a boot needs at the bottom of the pool is the floor the allocator
/// ([`load::allocate`]) and the planner ([`super::engine::usable_bytes`]) already hold back — 0.5 GiB `MemAvailable` on the
/// Spark, measured — so charging a second gigabyte here double-counted it. Overridable with `REXL3_DSV41_HEADROOM_GIB`.
pub const DEFAULT_HEADROOM_BYTES: u64 = 0;

/// [`DEFAULT_HEADROOM_BYTES`], or `REXL3_DSV41_HEADROOM_GIB` when it is set to a number of GiB.
pub fn headroom_from_env() -> u64 {
    std::env::var("REXL3_DSV41_HEADROOM_GIB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|g| g.is_finite() && *g >= 0.0)
        .map(|g| (g * (1u64 << 30) as f64) as u64)
        .unwrap_or(DEFAULT_HEADROOM_BYTES)
}

/// Device bytes reserved for the expert streaming window: the slab the non-resident tail is paged through.
///
/// This is the term that makes a DeepSeek-V4.1-Flash pack bootable on a GB10. The tail is 24.7 GiB of experts and it is **disk**; the only
/// device memory it costs is this window, and the window is a constant. 4 GiB is 555 records of 7.72 MB — 13 per layer, against a 384-way
/// router, which is the point at which a decode token's 240 touches stop being pure misses; and on unified memory it is 4 GiB of the same
/// 110 GiB the trunk and the resident experts come out of, so it is priced, not free.
pub const DEFAULT_STREAM_WINDOW_BYTES: u64 = 4 << 30;

/// The **measured** runtime reserve: a boot pays a base plus a percentage of the device bytes it allocates, for everything no
/// constructor of ours names — the CUDA context and its kernel images, the host heap the pack's bindings are read through (a
/// 167 MB `wq_b` is a `Vec<u8>` before it is a `DevBuf`), the loader's staging slots, and the GPU page tables that scale with
/// the allocation.
///
/// The measurement it comes from (DGX Spark GB10, 32K context, 1 slot, 0.5 GiB `MemAvailable` floor, one boot):
///
/// ```text
/// consumed 116.868 GiB  (stage=admitted 118.118 -> stage=model_built 1.250)
///   regions 105.242 + uploads 6.705 + window 3.303 + planes 0.874 + model 0.086 + rope 0.016 = 116.226
///   residual 0.642 GiB, of which the CUDA context is 0.207
/// ```
///
/// The flat 1.5 GiB this replaces over-charged that boot by 0.86 GiB and under-charged a boot with a bigger slab; the
/// residual tracks the allocated bytes (page tables), which is what the percentage is (0.4% then; [`RUNTIME_RESERVE_PER_MILLE`] now). At the measured boot's own shape (113.62 GiB
/// allocated: 91.182 of slab, 17.462 resident, 4.0 of window, 0.874 of planes, 0.086 of model scratch, 0.016 of rope) the model
/// gives 0.25 + 0.45 = 0.704 GiB against the measured 0.642 — 0.06 GiB of margin, on the safe side.
/// Overridable with `REXL3_DSV41_RUNTIME_RESERVE_GIB`.
///
/// Re-measured on the Spark at a 0.5 GiB floor, window priced as allocated: two boots of the same pack left
/// +0.368 GiB and +0.086 GiB unpriced over a 0.25 GiB base (the boot-to-boot spread is the driver's and the page cache's, not the
/// plan's), and the second ended at 0.43 GiB of `MemAvailable` - under the floor. The base is therefore 0.70 GiB: the worse boot's
/// residual plus 0.1 GiB, so a boot lands on or above the floor.
pub const RUNTIME_RESERVE_BASE_BYTES: u64 = 700 << 20;

/// Parts per 1,000 of the allocated device bytes the runtime reserve charges: 1.5%.
///
/// Measured over the expert slab's allocation alone: 98.483 GiB of `cudaMalloc` regions took 99.946 GiB of `MemAvailable` (+1.49%), and
/// the same boot's kernel counters rose by that much (`VmallocUsed` +0.87, `SUnreclaim` +0.34, `SecPageTables` +0.21 GiB): the driver's
/// and the kernel's books for the pages. Four boots of 111.6 GiB consumed 1.89-1.99 GiB more than their named terms; base + 1.5% is 2.31.
pub const RUNTIME_RESERVE_PER_MILLE: u64 = 15;

/// The runtime reserve for a boot that allocates `allocated_bytes` of device memory
/// ([`RUNTIME_RESERVE_BASE_BYTES`] + [`RUNTIME_RESERVE_PER_MILLE`] of it).
pub fn runtime_reserve_for(allocated_bytes: u64) -> u64 {
    RUNTIME_RESERVE_BASE_BYTES + allocated_bytes / 1_000 * RUNTIME_RESERVE_PER_MILLE
}

/// [`runtime_reserve_for`], unless `REXL3_DSV41_RUNTIME_RESERVE_GIB` names a flat reserve in GiB.
pub fn runtime_reserve_from_env() -> Option<u64> {
    std::env::var("REXL3_DSV41_RUNTIME_RESERVE_GIB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|g| g.is_finite() && *g >= 0.0)
        .map(|g| (g * (1u64 << 30) as f64) as u64)
}

/// Where a tensor lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Placement {
    /// Device memory, allocated up front and held for the life of the process.
    Resident,
    /// A NextN (MTP) routed expert: device memory, always, and **outside the slab budget**. The drafter's 384 experts are 3.18 GiB
    /// of EXL3 records in the re-upload; they are resident by construction and nothing ever streams them, so they are neither
    /// counted in [`LoadPlan::expert_bytes`] (what a budget buys) nor walked by the LFU cache. They live in a region of their own
    /// ([`super::load::RegionKind::MtpExperts`]) so that "always resident" is a placement, not a habit.
    MtpExpert,
    /// A routed expert: device memory if [`LoadPlan::expert_budget_bytes`] reaches it, streamed per token otherwise.
    ExpertCache,
    /// An engram table: `mmap`ped from the shard and addressed in place, never copied to the device.
    Sidecar,
}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Placement::Resident => "resident",
            Placement::MtpExpert => "mtp-expert",
            Placement::ExpertCache => "expert-cache",
            Placement::Sidecar => "sidecar",
        })
    }
}

/// One tensor of the plan, placed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanItem {
    pub name: String,
    pub bytes: u64,
    pub placement: Placement,
    pub component: Component,
}

/// Why a plan could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// The expert budget is larger than the experts the pack holds.
    ExpertBudget { requested: u64, available: u64 },
    /// A tensor of the tree was not classified: the walk and the tree disagree (a bug, not a pack problem).
    Unclassified { name: String },
    /// The walk saw a different number of tensors (or bytes) than the tree holds.
    Incomplete { walked: usize, walked_bytes: u64, tree: usize, tree_bytes: u64 },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::ExpertBudget { requested, available } => write!(
                f,
                "deepseek_v41: an expert budget of {requested} B exceeds the {available} B of routed experts the pack holds"
            ),
            PlanError::Unclassified { name } => write!(f, "deepseek_v41: `{name}` is in the tree and the plan did not place it"),
            PlanError::Incomplete { walked, walked_bytes, tree, tree_bytes } => write!(
                f,
                "deepseek_v41: the plan walked {walked} tensors ({walked_bytes} B) of a tree of {tree} ({tree_bytes} B)"
            ),
        }
    }
}

impl std::error::Error for PlanError {}

/// Every tensor of a pack, placed; and the two totals admission needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    /// In tree order, one item a tensor.
    pub items: Vec<PlanItem>,
    /// Device bytes that are resident whatever the context and the slab: 18,750,160,200 B for the real pack.
    pub resident_bytes: u64,
    /// Device bytes of the NextN (MTP) routed experts: always resident, never part of the slab a budget buys.
    pub mtp_expert_bytes: u64,
    /// Device bytes of the decode workspace the trunk's EXL3 projections share ([`projection_workspace_bytes`]): zero for a pack whose trunk is
    /// FP8. Allocated at bind, on top of the tensors.
    pub workspace_bytes: u64,
    /// Device bytes of the routed experts, all of them: 111,005,061,120 B.
    pub expert_bytes: u64,
    /// Bytes addressed through the `mmap` sidecar: 202,758,032,400 B.
    pub sidecar_bytes: u64,
    /// How many of [`LoadPlan::expert_bytes`] the plan keeps resident. Bounded by `expert_bytes`.
    pub expert_budget_bytes: u64,
    /// How many whole experts that budget buys (layer-major order), and how many bytes that leaves streaming.
    pub resident_experts: usize,
    pub streamed_expert_bytes: u64,
}

impl LoadPlan {
    /// Place every tensor of `w`, keeping at most `expert_budget` bytes of routed experts resident.
    ///
    /// The walk is exhaustive by construction and checked: it must see the same number of tensors and the same bytes as the tree,
    /// so a tensor added to [`DeepseekV41Weights`] without a placement here is [`PlanError::Incomplete`] rather than a silent hole.
    pub fn build(w: &DeepseekV41Weights, expert_budget: u64) -> Result<Self, PlanError> {
        Self::build_with(w, expert_budget, None)
    }

    /// [`build`](Self::build) for one rank of a tensor-parallel group: the rank's own routed experts — the trunk's
    /// and every NextN stage's — are planned, and the other ranks' are ABSENT, never read and never allocated (the
    /// mirror of nemotron's `Piece::Skip`, `tp_shard`: the plan is where "absent" becomes "never planned"). Everything
    /// the [`tp::ShardTable`] does not cut is planned exactly as `build` plans it — replicated, whole, on every rank.
    /// The walk stays exhaustive: the absent tensors are COUNTED (not lost), so the incomplete check still proves the
    /// walk saw every tensor of the tree. The budget buys whole experts of the rank's own range only.
    pub fn build_tp(w: &DeepseekV41Weights, expert_budget: u64, shard: &super::tp::ShardTable) -> Result<Self, PlanError> {
        Self::build_with(w, expert_budget, Some(shard))
    }

    /// [`LoadPlan::build_tp`] over an optional table: `None` is [`LoadPlan::build`] (every tensor placed). The engine's
    /// seam — its options may or may not carry a topology — so a boot's planning calls are one call.
    pub fn build_maybe(
        w: &DeepseekV41Weights,
        expert_budget: u64,
        shard: Option<&super::tp::ShardTable>,
    ) -> Result<Self, PlanError> {
        Self::build_with(w, expert_budget, shard)
    }

    /// The full plan: every expert resident. Fails admission on a 121 GiB device (the pack does not fit), which is the point.
    pub fn full(w: &DeepseekV41Weights) -> Result<Self, PlanError> {
        // every expert's aligned record, not just its parts: the padding is device memory too
        let all = super::alloc::expert_records_bytes(w);
        Self::build_with(w, all, None)
    }

    /// [`full`](Self::full) for one rank of a group: every expert THE RANK OWNS, resident; the other half is the
    /// other rank's.
    pub fn full_tp(w: &DeepseekV41Weights, shard: &super::tp::ShardTable) -> Result<Self, PlanError> {
        Self::build_with(w, owned_expert_records(w, Some(shard)), Some(shard))
    }

    /// The walk behind [`LoadPlan::build`] and [`LoadPlan::build_tp`]: `shard` is `None` for the single node (every
    /// tensor placed) and `Some` for one rank of a group (the other ranks' routed experts counted as absent instead).
    fn build_with(w: &DeepseekV41Weights, expert_budget: u64, shard: Option<&super::tp::ShardTable>) -> Result<Self, PlanError> {
        let mut items: Vec<PlanItem> = Vec::with_capacity(w.len());
        // the tensors this rank does not hold: the other ranks' routed experts, (count, bytes)
        let mut absent = (0usize, 0u64);
        push_tensor(&mut items, &w.embed, Placement::Resident, Component::Embed);
        match &w.head {
            LmHead::Bf16(t) => push_tensor(&mut items, t, Placement::Resident, Component::Head),
            LmHead::Exl3(g) => {
                for t in [&g.trellis, &g.mul1, &g.suh, &g.svh] {
                    push_tensor(&mut items, t, Placement::Resident, Component::Head);
                }
            }
        }
        push_tensor(&mut items, &w.norm, Placement::Resident, Component::Norm);
        for (li, l) in w.layers.iter().enumerate() {
            push_trunk_layer(&mut items, li, l, shard, &mut absent);
        }
        for m in &w.mtp {
            push_mtp_layer(&mut items, m, shard, &mut absent);
        }
        if let Some(v) = &w.vision {
            push_vision(&mut items, v);
        }
        if let Some(a) = &w.aligner {
            push_vision_linear(&mut items, &a.w1, Component::Vision);
            push_vision_linear(&mut items, &a.w2, Component::Vision);
        }

        let walked_bytes: u64 = items.iter().map(|i| i.bytes).sum();
        // the absent tensors are part of the walk (seen and deliberately not placed), so the check counts them
        if items.len() + absent.0 != w.len() || walked_bytes + absent.1 != w.bytes() {
            return Err(PlanError::Incomplete {
                walked: items.len() + absent.0,
                walked_bytes: walked_bytes + absent.1,
                tree: w.len(),
                tree_bytes: w.bytes(),
            });
        }

        let resident_bytes: u64 = items.iter().filter(|i| i.placement == Placement::Resident).map(|i| i.bytes).sum();
        // the drafter's experts: device memory, but not part of the slab a budget buys
        let mtp_expert_bytes: u64 = items.iter().filter(|i| i.placement == Placement::MtpExpert).map(|i| i.bytes).sum();
        let expert_bytes: u64 = items.iter().filter(|i| i.placement == Placement::ExpertCache).map(|i| i.bytes).sum();
        let sidecar_bytes: u64 = items.iter().filter(|i| i.placement == Placement::Sidecar).map(|i| i.bytes).sum();
        // the most a budget can buy is every expert's aligned record (parts plus padding), slightly more than the parts alone
        let expert_records = owned_expert_records(w, shard);
        if expert_budget > expert_records {
            return Err(PlanError::ExpertBudget { requested: expert_budget, available: expert_records });
        }
        // the budget buys whole experts and nothing else: walk them in layer-major order, taking every expert that fits. An expert that does
        // not fit is skipped rather than ending the walk, which is the same rule `Layout::new` uses — the two must agree or the layout's
        // slab is not the plan's. An expert is fitted by its aligned record (what it occupies in the slab) and counted by its parts (what
        // the pack holds), so the budget covers the padding and every byte total still matches the pack's. A rank walks only its own
        // range (`ShardTable::owns_trunk_expert`): the other half is never a candidate.
        let mut left = expert_budget;
        let mut resident_experts = 0usize;
        let mut resident_expert_bytes = 0u64;
        for (li, l) in w.layers.iter().enumerate() {
            for (e, ex) in l.experts.experts.iter().enumerate() {
                if !shard.is_none_or(|s| s.owns_trunk_expert_layer(li, e)) {
                    continue;
                }
                let rec = ex.record_bytes();
                if rec <= left {
                    left -= rec;
                    resident_experts += 1;
                    resident_expert_bytes += ex.projections().iter().map(|g| g.bytes()).sum::<u64>();
                }
            }
        }
        Ok(Self {
            items,
            resident_bytes,
            mtp_expert_bytes,
            workspace_bytes: projection_workspace_bytes(w),
            expert_bytes,
            sidecar_bytes,
            expert_budget_bytes: resident_expert_bytes,
            resident_experts,
            streamed_expert_bytes: expert_bytes - resident_expert_bytes,
        })
    }

    /// Every byte that has to be read: the resident set and the experts, but not the `mmap` sidecar.
    ///
    /// 129,755,221,320 B (129.755 GB) for the real pack — 99.87% of the device's 129,922,760,704 B, which is why the expert slab
    /// is a budget and not a given.
    pub fn load_item_bytes(&self) -> u64 {
        self.resident_bytes + self.mtp_expert_bytes + self.expert_bytes
    }

    /// Every byte the pack holds, sidecar included: 332,513,253,720 B.
    pub fn total_bytes(&self) -> u64 {
        self.resident_bytes + self.mtp_expert_bytes + self.expert_bytes + self.sidecar_bytes
    }

    pub fn items_in(&self, p: Placement) -> impl Iterator<Item = &PlanItem> {
        self.items.iter().filter(move |i| i.placement == p)
    }

    /// Bytes by placement, in the order [`Placement`] declares them.
    pub fn by_placement(&self) -> BTreeMap<Placement, u64> {
        let mut m = BTreeMap::new();
        for i in &self.items {
            *m.entry(i.placement).or_insert(0u64) += i.bytes;
        }
        m
    }

    /// Bytes by component, the classification the pack's own inventory uses.
    pub fn by_component(&self) -> BTreeMap<Component, u64> {
        let mut m = BTreeMap::new();
        for i in &self.items {
            *m.entry(i.component).or_insert(0u64) += i.bytes;
        }
        m
    }

    /// The items whose bytes are not device memory: the sidecar, named, so a caller can check it has the shards it needs.
    pub fn sidecar(&self) -> impl Iterator<Item = &PlanItem> {
        self.items_in(Placement::Sidecar)
    }
}

fn push_tensor(items: &mut Vec<PlanItem>, t: &Tensor, placement: Placement, component: Component) {
    items.push(PlanItem { name: t.name.clone(), bytes: t.bytes(), placement, component });
}

fn push_fp8(items: &mut Vec<PlanItem>, g: &Fp8Linear, component: Component) {
    if let Some(ex) = &g.exl3 {
        for t in [&ex.trellis, &ex.mul1, &ex.suh, &ex.svh] {
            push_tensor(items, t, Placement::Resident, component);
        }
        return;
    }
    push_tensor(items, &g.weight, Placement::Resident, component);
    push_tensor(items, &g.scale, Placement::Resident, component);
}

/// `whose` is `None` for a trunk layer (the inventory's `mla_q` / `mla_kv` / `mla_o` classes) and `Some(Mtp)` for a NextN layer,
/// whose whole block the inventory books as `mtp`.
fn push_mla(items: &mut Vec<PlanItem>, m: &Mla, whose: Option<Component>) {
    let (q, kv, o) = (whose.unwrap_or(Component::MlaQ), whose.unwrap_or(Component::MlaKv), whose.unwrap_or(Component::MlaO));
    push_fp8(items, &m.wq_a, q);
    push_fp8(items, &m.wq_b, q);
    push_fp8(items, &m.wkv, kv);
    push_fp8(items, &m.wo_a, o);
    push_fp8(items, &m.wo_b, o);
    push_tensor(items, &m.q_norm, Placement::Resident, q);
    push_tensor(items, &m.kv_norm, Placement::Resident, kv);
    push_tensor(items, &m.attn_sink, Placement::Resident, o);
}

fn push_hc(items: &mut Vec<PlanItem>, h: &Hc, component: Component) {
    push_tensor(items, &h.fn_, Placement::Resident, component);
    push_tensor(items, &h.base, Placement::Resident, component);
    push_tensor(items, &h.scale, Placement::Resident, component);
}

fn push_router(items: &mut Vec<PlanItem>, r: &Router, component: Component) {
    push_tensor(items, &r.weight, Placement::Resident, component);
    push_tensor(items, &r.bias, Placement::Resident, component);
    push_tensor(items, &r.bias_vl, Placement::Resident, component);
}

fn push_shared(items: &mut Vec<PlanItem>, s: &SharedExperts, component: Component) {
    for g in [&s.w1, &s.w2, &s.w3] {
        push_fp8(items, g, component);
    }
}

fn push_indexer(items: &mut Vec<PlanItem>, i: &Indexer) {
    push_fp8(items, &i.wq_b, Component::DsaIndex);
    push_tensor(items, &i.weights_proj, Placement::Resident, Component::DsaIndex);
    for t in [&i.wk, &i.k_norm].into_iter().flatten() {
        push_tensor(items, t, Placement::Resident, Component::DsaIndex);
    }
}

fn push_engram(items: &mut Vec<PlanItem>, e: &Engram) {
    // the table is the sidecar: two tensors addressed through the shard's mapping
    push_tensor(items, &e.table.embed, Placement::Sidecar, Component::Engram);
    push_tensor(items, &e.table.scale, Placement::Sidecar, Component::Engram);
    // the branch around it is ordinary resident weight
    push_tensor(items, &e.q_weight, Placement::Resident, Component::Engram);
    push_tensor(items, &e.k_weight, Placement::Resident, Component::Engram);
    match &e.wkv {
        WkvProj::Plain(w) => push_fp8(items, w, Component::Engram),
        // the EXL3 group form is read once at boot by the engine's own loader (`Checkpoint::load_group`)
        // and decoded into the host `Fp8Matrix` (`Fp8Matrix::from_group`): never device-resident, never
        // uploaded, addressed like the sidecar so the loader leaves it to the engine
        WkvProj::Group(g) => {
            push_tensor(items, &g.trellis, Placement::Sidecar, Component::Engram);
            push_tensor(items, &g.suh, Placement::Sidecar, Component::Engram);
            push_tensor(items, &g.svh, Placement::Sidecar, Component::Engram);
            push_tensor(items, &g.mul1, Placement::Sidecar, Component::Engram);
        }
    }
}

fn push_expert(items: &mut Vec<PlanItem>, g: &Exl3Linear) {
    for t in [&g.trellis, &g.mul1, &g.suh, &g.svh] {
        push_tensor(items, t, Placement::ExpertCache, Component::MoeExperts);
    }
}

/// Device bytes of the decode workspaces a bind allocates, whatever the rank: the trunk's EXL3 projections share one of
/// `MAX_DECODE_ROWS` rows per stream, as large as the largest on it needs ([`gb_cuda::fp8_linear::Fp8Weights::from_exl3_in`]): one for
/// the attention and engram projections, one for the shared experts.
fn projection_workspace_bytes(w: &DeepseekV41Weights) -> u64 {
    use gb_cuda::exl3_linear::{linear_workspace_bytes, MAX_DECODE_ROWS};
    let need = |g: &super::weights::Exl3Linear| {
        linear_workspace_bytes(MAX_DECODE_ROWS, g.k, g.n, (g.k2 / 2).max(1) as usize).max(256) as u64
    };
    let engrams = w.layers.iter().filter_map(|l| l.engram.as_ref()).filter_map(|e| match &e.wkv {
        WkvProj::Group(g) => Some(g),
        WkvProj::Plain(_) => None,
    });
    let main = w.layers.iter().flat_map(|l| [&l.mla.wq_b, &l.mla.wo_b]).filter_map(|p| p.exl3.as_ref()).chain(engrams);
    let shared = w.layers.iter().flat_map(|l| [&l.shared.w1, &l.shared.w2, &l.shared.w3]).filter_map(|p| p.exl3.as_ref());
    main.map(need).max().unwrap_or(0) + shared.map(need).max().unwrap_or(0)
}

/// The aligned record bytes of the routed trunk experts `shard` owns — all of them when it is `None`: the most a
/// budget can buy, and the cap [`PlanError::ExpertBudget`] names. A rank's cap is its own range's records, not the
/// pack's (the other half is never a candidate). `pub(crate)` for the layout's slab cap, which must be the same figure.
pub(crate) fn owned_expert_records(w: &DeepseekV41Weights, shard: Option<&super::tp::ShardTable>) -> u64 {
    match shard {
        None => super::alloc::expert_records_bytes(w),
        Some(s) => w
            .layers
            .iter()
            .enumerate()
            .flat_map(|(li, l)| l.experts.experts.iter().enumerate().map(move |(e, ex)| (li, e, ex)))
            .filter(|&(li, e, _)| s.owns_trunk_expert_layer(li, e))
            .map(|(_, _, e)| e.record_bytes())
            .sum(),
    }
}

fn push_trunk_layer(
    items: &mut Vec<PlanItem>,
    layer: usize,
    l: &TrunkLayer,
    shard: Option<&super::tp::ShardTable>,
    absent: &mut (usize, u64),
) {
    push_tensor(items, &l.attn_norm, Placement::Resident, Component::Norm);
    push_tensor(items, &l.ffn_norm, Placement::Resident, Component::Norm);
    push_mla(items, &l.mla, None);
    push_router(items, &l.router, Component::MoeRouter);
    push_shared(items, &l.shared, Component::MoeShared);
    // the routed experts of the OTHER ranks are absent: counted here (the walk's exhaustiveness check needs them),
    // never placed, never read, never allocated
    for (e, ex) in l.experts.experts.iter().enumerate() {
        if !shard.is_none_or(|s| s.owns_trunk_expert_layer(layer, e)) {
            for g in ex.projections() {
                absent.0 += 4;
                absent.1 += g.bytes();
            }
            continue;
        }
        for g in ex.projections() {
            push_expert(items, g);
        }
    }
    push_hc(items, &l.hc_attn, Component::HcAttn);
    push_hc(items, &l.hc_ffn, Component::HcFfn);
    if let Some(c) = &l.compressor {
        push_tensor(items, &c.wkv, Placement::Resident, Component::DsaCompressor);
        push_tensor(items, &c.norm, Placement::Resident, Component::DsaCompressor);
        if let Some(g) = &c.gate {
            push_tensor(items, g, Placement::Resident, Component::DsaCompressor);
        }
    }
    if let Some(i) = &l.indexer {
        push_indexer(items, i);
    }
    if let Some(e) = &l.engram {
        push_engram(items, e);
    }
}

fn push_mtp_layer(items: &mut Vec<PlanItem>, m: &MtpLayer, shard: Option<&super::tp::ShardTable>, absent: &mut (usize, u64)) {
    push_tensor(items, &m.attn_norm, Placement::Resident, Component::Mtp);
    push_tensor(items, &m.ffn_norm, Placement::Resident, Component::Mtp);
    push_mla(items, &m.mla, Some(Component::Mtp));
    push_router(items, &m.router, Component::Mtp);
    push_shared(items, &m.shared, Component::Mtp);
    // the drafter's experts: int8 in the first upload, EXL3 K2 in the re-upload. Either way they are resident — a drafter that
    // streamed its own experts would fault a token of lookahead through a 20 MiB read — so they are booked as `MtpExpert`, which
    // no budget and no LFU walk sees. A rank of a group holds its own range only; the others' are absent (counted, never placed).
    for (e, ex) in m.experts.iter().enumerate() {
        let owned = shard.is_none_or(|s| s.owns_nextn_expert(e));
        match ex {
            MtpExpert::Int4(ex) => {
                for g in ex.projections() {
                    if !owned {
                        absent.0 += 2;
                        absent.1 += g.bytes();
                        continue;
                    }
                    push_tensor(items, &g.weight, Placement::MtpExpert, Component::Mtp);
                    push_tensor(items, &g.scale, Placement::MtpExpert, Component::Mtp);
                }
            }
            MtpExpert::Exl3(ex) => {
                for g in ex.projections() {
                    if !owned {
                        absent.0 += 4;
                        absent.1 += g.bytes();
                        continue;
                    }
                    for t in [&g.trellis, &g.mul1, &g.suh, &g.svh] {
                        push_tensor(items, t, Placement::MtpExpert, Component::Mtp);
                    }
                }
            }
        }
    }
    push_hc(items, &m.hc_attn, Component::Mtp);
    push_hc(items, &m.hc_ffn, Component::Mtp);
    if let Some(g) = &m.main_proj {
        push_fp8(items, g, Component::Mtp);
    }
    for t in [&m.main_norm, &m.markov_embed, &m.markov_head, &m.confidence, &m.norm].into_iter().flatten() {
        push_tensor(items, t, Placement::Resident, Component::Mtp);
    }
}

fn push_vision_linear(items: &mut Vec<PlanItem>, g: &VisionLinear, component: Component) {
    push_tensor(items, &g.weight, Placement::Resident, component);
    push_tensor(items, &g.bias, Placement::Resident, component);
}

fn push_vision(items: &mut Vec<PlanItem>, v: &Vision) {
    push_vision_linear(items, &v.patch_embed, Component::Vision);
    for b in &v.blocks {
        push_tensor(items, &b.norm1, Placement::Resident, Component::Vision);
        push_tensor(items, &b.norm2, Placement::Resident, Component::Vision);
        push_vision_linear(items, &b.qkv, Component::Vision);
        push_vision_linear(items, &b.wo, Component::Vision);
        push_tensor(items, &b.mlp_w1, Placement::Resident, Component::Vision);
        push_tensor(items, &b.mlp_w2, Placement::Resident, Component::Vision);
    }
    for t in [&v.norm, &v.image_start, &v.image_end, &v.image_newline] {
        push_tensor(items, t, Placement::Resident, Component::Vision);
    }
}

// -------------------------------------------------------------------------------------------------------------------- admission

/// What admission is asked, and under what policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// Bytes the device has for this process (`121 GiB` on the target box: 129,922,760,704 B).
    pub device_bytes: u64,
    /// The context length asked for, in tokens.
    pub context: usize,
    /// Sequences served concurrently: the KV is priced for `context * slots` tokens.
    pub slots: usize,
    /// The cache's format: the one admission priced and the one the model must allocate ([`KvQuant`], from `--kv-dtype` /
    /// `REXL3_DSV41_KV`, `q4` on a serve boot and `fp16` the opt-in). The DSA planes are priced at it
    /// ([`attn_planes_bytes`]), so it moves the KV term by 2.8x; it is carried on the [`Admission`] so the build cannot
    /// allocate a different format from the one priced.
    pub kv: KvQuant,
    /// How many bytes of routed experts the caller wants resident (whole experts).
    pub expert_slab_bytes: u64,
    /// Device bytes for the cache that streams the rest. Zero when every expert is resident; [`DEFAULT_STREAM_WINDOW_BYTES`] when a tail
    /// streams. The tail itself is never a term here: it is disk.
    pub window_bytes: u64,
    /// Rows of the widest forward call: the model's scratch is priced at this width.
    pub prefill_rows: usize,
    /// Reserved on top of everything else ([`DEFAULT_HEADROOM_BYTES`]: zero — the floor already is the margin).
    pub headroom_bytes: u64,
    /// Host/unified bytes reserved for the encoder's concurrent image-feature budget (`0` when `--no-vision` or no vision tower).
    pub vision_feature_bytes: u64,
    /// Host bytes the prefix cache may grow to while serving ([`prefix_cache_bytes`]; 0 with the cache off). It is charged last, from what the
    /// experts and the context left free, so it never takes an expert out of memory.
    pub prefix_cache_bytes: u64,
    /// `None`: the measured model, [`runtime_reserve_for`] — 0.68 GiB plus 1.5% of the device bytes the boot allocates.
    /// `Some`: a flat reserve (`REXL3_DSV41_RUNTIME_RESERVE_GIB`).
    pub runtime_reserve_bytes: Option<u64>,
    /// Admit a shorter context rather than failing, reporting the length. Off by default: a server that silently serves less
    /// context than it was asked for is worse than one that refuses to start.
    pub shrink_context: bool,
    /// Admit a smaller expert slab rather than failing, reporting the slab. Off by default: the slab is a speed decision.
    pub shrink_slab: bool,
}

impl AdmissionRequest {
    /// A request at the target device (121 GiB), one slot, the default headroom, failing closed on both shrink decisions.
    pub fn at_121_gib(context: usize, expert_slab_bytes: u64) -> Self {
        Self {
            device_bytes: 121 << 30,
            context,
            slots: 1,
            // fp16: the largest the cache can be, so a plan admitted here fits a q4 boot with room (a serve boot sets
            // `--kv-dtype q4` and the request carries that instead)
            kv: KvQuant::F16,
            expert_slab_bytes,
            window_bytes: 0,
            prefill_rows: 512,
            headroom_bytes: headroom_from_env(),
            vision_feature_bytes: 0,
            prefix_cache_bytes: 0,
            runtime_reserve_bytes: runtime_reserve_from_env(),
            shrink_context: false,
            shrink_slab: false,
        }
    }

    /// The serve this family runs: the largest whole-expert slab that fits, and the streaming window reserved out of the same device.
    pub fn serving(context: usize, slots: usize, device_bytes: u64) -> Self {
        Self { device_bytes, context, slots, window_bytes: DEFAULT_STREAM_WINDOW_BYTES, ..Self::at_121_gib(context, 0) }
    }
}

/// The full accounting of an admitted plan: every byte, by term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Admission {
    pub device_bytes: u64,
    /// The context actually admitted (equal to the request unless `shrink_context`).
    pub context: usize,
    pub requested_context: usize,
    pub slots: usize,
    /// The cache's format: the one admission priced and the one the model must allocate ([`KvQuant`], from `--kv-dtype` /
    /// `REXL3_DSV41_KV`, `q4` by default). Carried here so the build cannot allocate a different format from the one priced.
    pub kv: KvQuant,
    pub resident_bytes: u64,
    /// The NextN (MTP) routed experts: resident by construction, outside the slab. 3.180 GiB in the re-upload, 6.724 GiB in the
    /// first one.
    pub mtp_expert_bytes: u64,
    /// The decode workspace the trunk's EXL3 projections share ([`LoadPlan::workspace_bytes`]).
    pub workspace_bytes: u64,
    pub expert_slab_bytes: u64,
    /// The streaming window: device bytes, and the *only* device charge the non-resident tail carries. It is one region of
    /// the layout ([`super::load::Layout::window_region`]) and the cache's slab is a view of it, so this is charged once.
    pub expert_window_bytes: u64,
    pub streamed_expert_bytes: u64,
    /// The KV the model allocates: `layers x slots` of [`gb_cuda::dsv4_attn::Dsv4Planes`] — the window ring, the compressed
    /// plane, the indexer's keys, the level-1 candidate mask and the published selection. There is no paged latent and therefore
    /// no second KV charge: this *is* the KV.
    pub kv_bytes: u64,
    /// The model's own [`super::model::Scratch`] ([`super::model::Scratch::bytes_for`]): the activations and workspaces
    /// `Dsv41Model::new` allocates. The old nominal [`alloc::scratch_bytes`] is not charged — nothing ever allocated it.
    pub scratch_bytes: u64,
    /// Rows of the widest prefill chunk this admission was priced at (`req.prefill_rows`, the chunk the rank's model
    /// is built at). Carried so the boot gate and the build read the one resolved number ([`AdmissionRequest::prefill_rows`]).
    pub prefill_rows: usize,
    /// The shared RoPE tables: one `cos`/`sin` pair a distinct rotation, not one a layer.
    pub rope_bytes: u64,
    /// The CUDA context, kernel images, host heap and page tables ([`runtime_reserve_for`]).
    pub runtime_reserve_bytes: u64,
    pub headroom_bytes: u64,
    /// Bytes reserved for the vision encoder's concurrent feature budget (`0` when `--no-vision`).
    pub vision_feature_bytes: u64,
    /// Bytes charged for the prefix cache's host pool: the request, or what was left free when that is less.
    pub prefix_cache_bytes: u64,
    /// Device bytes the boot allocates: `resident + slab + window + kv`. The runtime reserve is a percentage of this.
    pub allocated_bytes: u64,
    /// `resident + slab + window + kv + scratch + rope + runtime reserve + headroom + prefix cache`.
    pub total_bytes: u64,
    /// `device - total`, the slack left for nothing to fall over into.
    pub free_bytes: u64,
}

impl Admission {
    /// The terms, in the order they are charged. `streamed_expert_bytes` is deliberately not one of them: it is disk.
    pub fn terms(&self) -> [(&'static str, u64); 10] {
        [
            ("resident", self.resident_bytes),
            ("mtp_experts", self.mtp_expert_bytes),
            ("projection_workspaces", self.workspace_bytes),
            ("expert_slab", self.expert_slab_bytes),
            ("expert_window", self.expert_window_bytes),
            ("kv", self.kv_bytes),
            ("scratch", self.scratch_bytes),
            ("rope", self.rope_bytes),
            ("runtime_reserve", self.runtime_reserve_bytes),
            ("prefix_cache", self.prefix_cache_bytes),
        ]
    }

    /// `true` when nothing is streamed: the whole expert set is resident.
    pub fn all_experts_resident(&self) -> bool {
        self.streamed_expert_bytes == 0
    }

    /// `true` when the admitted context is the one that was asked for.
    pub fn context_honoured(&self) -> bool {
        self.context == self.requested_context
    }
}

impl std::fmt::Display for Admission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "resident {:.3} GB + MTP experts {:.3} GB + slab {:.3} GB + window {:.3} GB (streaming {:.3} GB from disk) + KV {:.3} GB (the DSA planes) + \
             scratch {:.3} GB + rope {:.3} GB + runtime reserve {:.3} GB + headroom {:.3} GB = {:.3} of {:.3} GB, {:.3} GB free, \
             context {} x {} slot(s)",
            gb(self.resident_bytes),
            gb(self.mtp_expert_bytes),
            gb(self.expert_slab_bytes),
            gb(self.expert_window_bytes),
            gb(self.streamed_expert_bytes),
            gb(self.kv_bytes),
            gb(self.scratch_bytes),
            gb(self.rope_bytes),
            gb(self.runtime_reserve_bytes),
            gb(self.headroom_bytes),
            gb(self.total_bytes),
            gb(self.device_bytes),
            gb(self.free_bytes),
            self.context,
            self.slots,
        )
    }
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Why a plan cannot be served at the settings asked for. Every variant names the term and the bytes, so a failed start says what
/// to change rather than "out of memory".
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// The context is longer than the model's own maximum: a rope/position problem before it is a memory one.
    ContextBeyondModel { context: usize, max_positions: usize },
    /// Zero slots, or zero context, or zero rows: nothing to price.
    Empty { what: &'static str },
    /// The resident set alone does not fit.
    ResidentOverflow { resident_bytes: u64, device_bytes: u64, over_by: u64 },
    /// The context asked for does not fit with the rest of the plan: the KV term is the one that overflowed.
    ContextOverflow {
        context: usize,
        slots: usize,
        device_bytes: u64,
        resident_bytes: u64,
        expert_slab_bytes: u64,
        scratch_bytes: u64,
        headroom_bytes: u64,
        kv_bytes: u64,
        kv_per_token: u64,
        over_by: u64,
        /// The longest context that does fit at these settings (`0` if not even one page does).
        largest_context: usize,
    },
    /// The expert slab asked for does not fit: the slab term overflowed.
    ExpertSlabOverflow { requested: u64, largest: u64, over_by: u64 },
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmissionError::ContextBeyondModel { context, max_positions } => write!(
                f,
                "deepseek_v41: a context of {context} tokens exceeds the model's {max_positions} positions"
            ),
            AdmissionError::Empty { what } => write!(f, "deepseek_v41: admission was asked for zero {what}"),
            AdmissionError::ResidentOverflow { resident_bytes, device_bytes, over_by } => write!(
                f,
                "deepseek_v41: the resident set ({resident_bytes} B) alone exceeds the device ({device_bytes} B) by {over_by} B"
            ),
            AdmissionError::ContextOverflow {
                context,
                slots,
                kv_bytes,
                kv_per_token,
                over_by,
                largest_context,
                ..
            } => write!(
                f,
                "deepseek_v41: a context of {context} tokens over {slots} slot(s) needs {kv_bytes} B of KV ({kv_per_token} B a \
                 token) and overflows the device by {over_by} B; the longest context that fits is {largest_context} tokens"
            ),
            AdmissionError::ExpertSlabOverflow { requested, largest, over_by } => write!(
                f,
                "deepseek_v41: an expert slab of {requested} B overflows the device by {over_by} B; the largest slab that fits is \
                 {largest} B"
            ),
        }
    }
}

impl std::error::Error for AdmissionError {}

/// The row depth the model's scratch is allocated at: the executor's chunk (capped at the kernel's `MAX_ROWS`) or a window, whichever is
/// wider — [`super::model::scratch_rows`], the function [`super::model::Dsv41Model::new`] uses.
pub(super) fn model_rows(req: &AdmissionRequest) -> usize {
    super::model::scratch_rows(req.prefill_rows)
}

/// The kernel crate's view of this pack's geometry. A config that does not translate is refused by name at bind ([`super::device`]);
/// admission is not the step that does it, and every field it reads is the family config's own.
fn kernel_cfg(cfg: &DeepseekV41Config) -> gb_cuda::dsv4_attn::Dsv4Config {
    super::device::dsv4_config(cfg).unwrap_or_else(|_| gb_cuda::dsv4_attn::Dsv4Config::v41())
}

/// The context a layer's planes are allocated at: the full context on the four KV source layers, a one-position stub on every
/// other layer — exactly `super::model::Dsv41Model::new`'s rule (`model.rs:682`). A layer that is not a KV source reads its
/// source's arena through [`gb_cuda::dsv4_attn::Dsv4Planes`] and owns no compressed history of its own.
fn plane_context(cfg: &gb_cuda::dsv4_attn::Dsv4Config, layer: usize, context: usize) -> usize {
    if cfg.is_kv_source(layer) {
        context
    } else {
        1
    }
}

/// The DSA planes of every layer over every slot: the window ring, the compressed plane, the indexer's keys, the level-1 candidate mask
/// and the published selection, from [`gb_cuda::dsv4_attn::Dsv4Planes::bytes`]. **This is the pack's KV**, and the only term
/// admission charges for it.
///
/// The context is allocated **only on the KV source layers** (`[2, 8, 14, 20]` on the V4.1 pack): every other layer gets a
/// one-position stub plane and reads its source's arena, so pricing 40 full planes at `1M` over-charged the device by
/// **12.48 GiB** — enough to force a 15.25 GiB expert tail onto NVMe. This is the same rule the constructor runs
/// ([`plane_context`] against `model.rs:682`), so the price and the allocation cannot drift again.
pub fn attn_planes_bytes(cfg: &DeepseekV41Config, context: usize, slots: usize, kv: KvQuant) -> u64 {
    let dcfg = kernel_cfg(cfg);
    let fmt = kv.fmt();
    let per_slot: u64 = (0..cfg.layers)
        .map(|l| gb_cuda::dsv4_attn::Dsv4Planes::bytes(&dcfg, plane_context(&dcfg, l, context), l, fmt) as u64)
        .sum();
    per_slot * slots as u64
}

/// Bytes a token of context adds to the device, from the same planes formula as [`attn_planes_bytes`]: on every **KV source**
/// layer one compressed entry (`head_dim` at the cache's format) and one index key, plus one candidate-mask column
/// (`PLANE_ROWS` bytes), each `ratio` tokens. Non-source layers hold a one-position stub and add nothing. The window ring and
/// the published selection are constant in the context. The scheduler prices its KV with this, so `gb_sched`'s admission and
/// ours cannot disagree.
pub fn kv_bytes_per_token(cfg: &DeepseekV41Config, slots: usize, kv: KvQuant) -> u64 {
    let k = kernel_cfg(cfg);
    let fmt = kv.fmt();
    let per_slot: u64 = (0..cfg.layers)
        .filter(|&l| k.is_kv_source(l))
        .map(|l| {
            let per_pos = gb_cuda::dsv4_attn::Dsv4Planes::bytes_per_position_for_layer(&k, l, fmt) as u64;
            per_pos.div_ceil(k.ratio(l).max(1) as u64)
        })
        .sum();
    per_slot * slots as u64
}

/// The shared RoPE tables: one `cos`/`sin` pair a distinct rotation ([`gb_cuda::dsv4_attn::SharedRope`]).
pub fn rope_bytes(cfg: &DeepseekV41Config, context: usize) -> u64 {
    gb_cuda::dsv4_attn::shared_rope_bytes(&kernel_cfg(cfg), context)
}

/// Host bytes of the source layers' compressed entries and indexer keys over `tokens` tokens, at the cache's format, from the
/// device's own row sizes ([`gb_cuda::dsv4_kvq4::KvFmt::row_bytes`]), one entry per that layer's own ratio: 368 + 80 B an entry at
/// q4 against 1,024 + 256 B at fp16. This is what the snapshots' shared pages hold ([`snapshot_layout`]).
pub fn snapshot_bytes(cfg: &DeepseekV41Config, tokens: usize, kv: KvQuant) -> u64 {
    let fmt = kv.fmt();
    let cmp_row = fmt.row_bytes(cfg.head_dim, gb_cuda::dsv4_kvq4::ROPE_DIMS) as u64;
    let ik_row = fmt.row_bytes(cfg.indexer.head_dim, 0) as u64;
    cfg.compress
        .source_layer_ids
        .iter()
        .map(|&l| {
            let ratio = (cfg.compress.ratio(l) as u64).max(1);
            (tokens as u64 / ratio) * (cmp_row + ik_row)
        })
        .sum()
}

/// The page the prefix snapshots keep those rows in ([`super::snap_pages`]), at the cache's format. Refused by name when a source
/// layer's ratio does not divide it.
pub fn snapshot_layout(cfg: &DeepseekV41Config, fmt: gb_cuda::dsv4_kvq4::KvFmt) -> Result<super::snap_pages::PageLayout, String> {
    let cmp_row = fmt.row_bytes(cfg.head_dim, gb_cuda::dsv4_kvq4::ROPE_DIMS);
    let ik_row = fmt.row_bytes(cfg.indexer.head_dim, 0);
    let sources: Vec<_> =
        cfg.compress.source_layer_ids.iter().map(|&l| (l, (cfg.compress.ratio(l) as usize).max(1), cmp_row, ik_row)).collect();
    super::snap_pages::PageLayout::new(&sources)
}

/// Host bytes one snapshot holds besides its pages, whatever its length: every layer's sliding window, the compressors' carry, the MTP
/// taps, the engram rings and the CED tail ([`super::model::Dsv41Snapshot::fixed_bytes`] counts a real one).
pub fn snapshot_fixed_bytes(cfg: &DeepseekV41Config) -> u64 {
    use gb_cuda::dsv4_kvq4::{KvFmt, ROPE_DIMS};
    let (h, hc) = (cfg.hidden, cfg.hc.mult);
    let windows = cfg.layers * cfg.sliding_window * KvFmt::F16.row_bytes(cfg.head_dim, ROPE_DIMS);
    let carry: usize =
        cfg.compress.source_layer_ids.iter().map(|&l| (cfg.compress.ratio(l) as usize).max(1) * cfg.head_dim * 4 * 2).sum();
    let taps = cfg.sliding_window.max(64) * cfg.dspark.target_layer_ids.len().max(1) * h * 2;
    let rings = 2 * std::mem::size_of::<super::engram::Slot>();
    // streams, MoE output, hidden, pre, post and comb of the last `PLANE_ROWS` rows, their token ids, and the tail's own taps
    let tail = gb_cuda::dsv4_attn::PLANE_ROWS * (2 * (hc * h * 2 + h * 2 + h + hc * 2 + hc * 2 + hc * hc * 2) + 4) + taps;
    (windows + carry + taps + rings + tail) as u64
}

/// What a boot's prefix cache may hold at most, for admission: the slots' fixed state and one window (and an eighth) of pages, before a
/// measurement can grant more ([`super::backend::prefix_budget`]).
pub fn prefix_cache_bytes(cfg: &DeepseekV41Config, kv: KvQuant, context: usize, slots: usize, explicit: Option<u64>) -> u64 {
    let page = snapshot_layout(cfg, kv.fmt()).map_or(0, |l| l.bytes as u64);
    super::backend::prefix_budget(explicit, None, snapshot_fixed_bytes(cfg), page, context, slots).bytes()
}

/// Every term that moves with the context, in one place: the DSA planes (the KV) and the model's own [`super::model::Scratch`],
/// plus the RoPE tables. Every one of them is a constructor's own formula, and every one of them is allocated.
#[derive(Clone, Copy, Debug)]
struct Moved {
    kv: u64,
    scratch: u64,
    rope: u64,
}

impl Moved {
    fn at(cfg: &DeepseekV41Config, req: &AdmissionRequest, context: usize) -> Self {
        Self {
            kv: attn_planes_bytes(cfg, context, req.slots, req.kv),
            scratch: super::model::Scratch::bytes_for(cfg, model_rows(req), context),
            rope: rope_bytes(cfg, context),
        }
    }

    /// Everything but the slab, the window and the headroom: what a context costs before any expert is resident.
    fn fixed(&self) -> u64 {
        self.kv + self.scratch + self.rope
    }
}

/// The runtime reserve for a boot whose allocations total `allocated_bytes`: the flat environment override if there is one, the
/// measured model ([`runtime_reserve_for`]) otherwise.
fn reserve(req: &AdmissionRequest, allocated_bytes: u64) -> u64 {
    req.runtime_reserve_bytes.unwrap_or_else(|| runtime_reserve_for(allocated_bytes))
}

/// The expert terms: whole resident experts and the streaming window. The window exists only when a tail does, and it is never larger than
/// what the caller asked for.
fn expert_terms(plan: &LoadPlan, slab: u64, window_bytes: u64) -> (u64, u64) {
    let slab = slab.min(plan.expert_bytes);
    let window = if slab >= plan.expert_bytes { 0 } else { window_bytes.min(slab) };
    (slab, window)
}

/// Everything a boot spends that is not the slab and not the window.
fn baseline(plan: &LoadPlan, req: &AdmissionRequest, m: &Moved) -> u64 {
    plan.resident_bytes
        .saturating_add(plan.mtp_expert_bytes)
        .saturating_add(plan.workspace_bytes)
        .saturating_add(m.fixed())
        .saturating_add(req.headroom_bytes)
        .saturating_add(req.vision_feature_bytes)
}

/// The longest context that fits at `req`'s settings with `req.expert_slab_bytes` resident, in whole pages, capped at the model's
/// maximum.
pub fn largest_context(plan: &LoadPlan, cfg: &DeepseekV41Config, req: &AdmissionRequest) -> usize {
    let (slots, rows) = (req.slots, req.prefill_rows);
    if slots == 0 || rows == 0 {
        return 0;
    }
    let device_bytes = req.device_bytes;
    let (slab, window) = expert_terms(plan, req.expert_slab_bytes, req.window_bytes);
    // the reserve is a percentage of the allocation, so price it at this shape's allocation once and then walk down in pages
    let base = |m: &Moved| baseline(plan, req, m).saturating_add(slab).saturating_add(window);
    let per_token = kv_bytes_per_token(cfg, slots, req.kv).max(1);
    let at_zero = Moved::at(cfg, req, 0);
    let fixed = base(&at_zero) + reserve(req, base(&at_zero));
    if fixed >= device_bytes {
        return 0;
    }
    // the KV term is linear in the context and the scratch's block scores are too: divide, then walk down in pages until it fits
    let pages = alloc::PAGE_TOKENS.max(1) as u64;
    let mut ctx = ((device_bytes - fixed) / per_token).min(cfg.max_positions as u64);
    ctx -= ctx % pages; // whole pages: a context is a page count
    let mut ctx = ctx as usize;
    while ctx > 0 {
        let m = Moved::at(cfg, req, ctx);
        let b = base(&m);
        if b + reserve(req, b) <= device_bytes {
            break;
        }
        ctx = ctx.saturating_sub(alloc::PAGE_TOKENS.max(1));
    }
    let _ = rows;
    ctx
}

/// The largest expert slab that fits at `req`'s settings (0 when even the resident set and the cache do not).
///
/// The runtime reserve is a percentage of the allocation, so the slab is solved for rather than subtracted: with `k = 15/1000`,
/// `total = base + C + k * (resident + window + kv + slab) + slab`, which inverts in one step. The answer is then checked
/// against [`admit`]'s own arithmetic, which floors, so it never over-states.
pub fn largest_slab(plan: &LoadPlan, cfg: &DeepseekV41Config, req: &AdmissionRequest) -> u64 {
    let m = Moved::at(cfg, req, req.context);
    // every expert resident: no streaming window is charged (`expert_terms`), so check `window = 0` first
    let all_b = baseline(plan, req, &m).saturating_add(plan.expert_bytes);
    let all_alloc =
        plan.resident_bytes.saturating_add(plan.mtp_expert_bytes).saturating_add(plan.expert_bytes).saturating_add(m.kv);
    if all_b.saturating_add(reserve(req, all_alloc)) <= req.device_bytes {
        return plan.expert_bytes;
    }
    // a slab that leaves a tail pays for the window; one that holds every expert returned above, with no window
    let window = req.window_bytes;
    let rest = baseline(plan, req, &m).saturating_add(window);
    let allocated = plan.resident_bytes.saturating_add(plan.mtp_expert_bytes).saturating_add(window).saturating_add(m.kv);
    let room = match req.runtime_reserve_bytes {
        Some(flat) => req.device_bytes.saturating_sub(rest).saturating_sub(flat),
        None => {
            let reserve_at_zero = runtime_reserve_for(allocated);
            let num = req.device_bytes.saturating_sub(rest).saturating_sub(reserve_at_zero);
            // total = rest + reserve_at_zero + slab * (1 + k): one division, floored
            (num as u128 * 1_000 / (1_000 + RUNTIME_RESERVE_PER_MILLE as u128)) as u64
        }
    };
    let slab = room.min(plan.expert_bytes);
    // every expert resident: the window is no longer charged, and whatever the slab did not need is free
    if slab >= plan.expert_bytes {
        return plan.expert_bytes;
    }
    // the flooring above can leave the total a few hundred bytes over on a device that is exactly full; walk back by the overage
    let mut slab = slab;
    for _ in 0..4 {
        let (s, w) = expert_terms(plan, slab, req.window_bytes);
        let b = baseline(plan, req, &m).saturating_add(s).saturating_add(w);
        let total = b.saturating_add(reserve(req, b));
        if total <= req.device_bytes {
            break;
        }
        slab = slab.saturating_sub(total - req.device_bytes);
    }
    slab
}

/// Decide whether `plan` can be served at `req` on `cfg`, and return every byte of the answer.
///
/// The order of the checks is the order a failure is worth reporting in: the model's own position limit, the resident set, the
/// context, then the expert slab. Nothing is reduced without being asked to be, and every reduction is in the result.
pub fn admit(plan: &LoadPlan, cfg: &DeepseekV41Config, req: &AdmissionRequest) -> Result<Admission, AdmissionError> {
    if req.context == 0 {
        return Err(AdmissionError::Empty { what: "context" });
    }
    if req.slots == 0 {
        return Err(AdmissionError::Empty { what: "slots" });
    }
    if req.prefill_rows == 0 {
        return Err(AdmissionError::Empty { what: "prefill rows" });
    }
    if req.context > cfg.max_positions {
        return Err(AdmissionError::ContextBeyondModel { context: req.context, max_positions: cfg.max_positions });
    }
    if plan
        .resident_bytes
        .saturating_add(plan.mtp_expert_bytes)
        .saturating_add(req.headroom_bytes)
        .saturating_add(req.vision_feature_bytes)
        > req.device_bytes
    {
        return Err(AdmissionError::ResidentOverflow {
            resident_bytes: plan.resident_bytes + plan.mtp_expert_bytes,
            device_bytes: req.device_bytes,
            over_by: plan
                .resident_bytes
                .saturating_add(plan.mtp_expert_bytes)
                .saturating_add(req.headroom_bytes)
                .saturating_add(req.vision_feature_bytes)
                - req.device_bytes,
        });
    }
    let (slab, window) = expert_terms(plan, req.expert_slab_bytes, req.window_bytes);
    let t = Moved::at(cfg, req, req.context);

    let build = |context: usize, slab: u64, window: u64, t: &Moved| {
        let allocated = plan
            .resident_bytes
            .saturating_add(plan.mtp_expert_bytes)
            .saturating_add(slab)
            .saturating_add(window)
            .saturating_add(t.kv);
        let runtime = reserve(req, allocated);
        let before_cache = allocated
            .saturating_add(plan.workspace_bytes)
            .saturating_add(t.scratch)
            .saturating_add(t.rope)
            .saturating_add(runtime)
            .saturating_add(req.headroom_bytes)
            .saturating_add(req.vision_feature_bytes);
        let cache = req.prefix_cache_bytes.min(req.device_bytes.saturating_sub(before_cache));
        let total = before_cache.saturating_add(cache);
        Admission {
            device_bytes: req.device_bytes,
            context,
            requested_context: req.context,
            slots: req.slots,
            kv: req.kv,
            resident_bytes: plan.resident_bytes,
            mtp_expert_bytes: plan.mtp_expert_bytes,
            workspace_bytes: plan.workspace_bytes,
            expert_slab_bytes: slab,
            expert_window_bytes: window,
            streamed_expert_bytes: plan.expert_bytes - slab,
            kv_bytes: t.kv,
            scratch_bytes: t.scratch,
            prefill_rows: req.prefill_rows,
            rope_bytes: t.rope,
            runtime_reserve_bytes: runtime,
            headroom_bytes: req.headroom_bytes,
            vision_feature_bytes: req.vision_feature_bytes,
            prefix_cache_bytes: cache,
            allocated_bytes: allocated,
            total_bytes: total,
            free_bytes: req.device_bytes.saturating_sub(total),
        }
    };

    // the context is judged on the terms it moves (resident + KV + scratch + rope + reserve + headroom); the slab is judged after
    // it, so a slab that does not fit is never reported as a context problem
    let fits_kv = |context: usize| {
        let b = baseline(plan, req, &Moved::at(cfg, req, context));
        b + reserve(req, b) <= req.device_bytes
    };

    if !fits_kv(req.context) {
        // the term that overflowed is the KV one (the context is the only thing that moved): name it, and the context that would fit
        let per_token = kv_bytes_per_token(cfg, req.slots, req.kv).max(1);
        let b = baseline(plan, req, &t);
        let over_by = b + reserve(req, b) - req.device_bytes;
        let largest = largest_context(plan, cfg, req);
        if req.shrink_context && largest > 0 {
            return Ok(build(largest, slab, window, &Moved::at(cfg, req, largest)));
        }
        return Err(AdmissionError::ContextOverflow {
            context: req.context,
            slots: req.slots,
            device_bytes: req.device_bytes,
            resident_bytes: plan.resident_bytes,
            expert_slab_bytes: slab,
            scratch_bytes: t.scratch,
            headroom_bytes: req.headroom_bytes,
            kv_bytes: t.kv,
            kv_per_token: per_token,
            over_by,
            largest_context: largest,
        });
    }
    let admitted = build(req.context, slab, window, &t);
    if admitted.total_bytes > req.device_bytes {
        let largest = largest_slab(plan, cfg, req);
        if req.shrink_slab {
            let (slab, window) = expert_terms(plan, largest, req.window_bytes);
            return Ok(build(req.context, slab, window, &t));
        }
        return Err(AdmissionError::ExpertSlabOverflow {
            requested: slab,
            largest,
            over_by: admitted.total_bytes - req.device_bytes,
        });
    }
    Ok(admitted)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::bind::bind;
    use crate::families::deepseek_v41::inventory::{MtpExpertFormat, PackInventory};
    use crate::families::deepseek_v41::load::{self, Layout};
    use serde_json::Value;

    const CONFIG: &str = include_str!("../../../../../testdata/deepseek_v41/config.json");
    const PACK: &str = "/tmp/dsv41_inventory.json";
    const GIB: u64 = 1 << 30;

    fn real() -> DeepseekV41Config {
        DeepseekV41Config::from_json(&serde_json::from_str(CONFIG).unwrap()).unwrap()
    }

    /// The pack's bound tree, or `None` when this machine does not have its listing.
    fn weights() -> Option<DeepseekV41Weights> {
        let text = std::fs::read_to_string(PACK).ok()?;
        let listing: Value = serde_json::from_str(&text).unwrap();
        let cfg = real();
        let inv = PackInventory::from_json(&cfg, &listing).unwrap();
        Some(bind(&inv, &cfg).unwrap())
    }

    fn plan() -> Option<LoadPlan> {
        let w = weights()?;
        Some(LoadPlan::build(&w, 0).unwrap())
    }

    /// The measured budget: every class, and the pack's own 332,513,253,720 B.
    #[test]
    fn the_plan_sums_to_the_measured_pack() {
        let Some(w) = weights() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let p = LoadPlan::build(&w, 0).unwrap();
        assert_eq!(p.total_bytes(), 332_513_253_720, "309.7 GiB of tensors");
        assert_eq!(p.items.len(), 188_245, "one item a tensor");
        // the three placements, exactly
        assert_eq!(p.sidecar_bytes, 202_758_032_400, "the two engram tables");
        assert_eq!(p.expert_bytes, 111_005_061_120, "46,080 routed EXL3 experts");
        assert_eq!(p.resident_bytes, 11_530_714_440, "everything but the routed and the NextN experts");
        assert_eq!(p.mtp_expert_bytes, 7_219_445_760, "the first upload's 384 int8 NextN experts");
        // and they add up both ways
        assert_eq!(p.resident_bytes + p.mtp_expert_bytes + p.expert_bytes + p.sidecar_bytes, p.total_bytes());
        assert_eq!(p.load_item_bytes(), 129_755_221_320, "the pack minus its mmap sidecar");
        // 4 sidecar tensors, 184,320 expert tensors, the rest resident
        assert_eq!(p.items_in(Placement::Sidecar).count(), 4);
        assert_eq!(p.items_in(Placement::ExpertCache).count(), 40 * 384 * 3 * 4);
        assert_eq!(p.items_in(Placement::Resident).count(), 188_245 - 4 - 184_320 - 2_304);
        assert_eq!(p.items_in(Placement::MtpExpert).count(), 2_304, "384 int8 experts x 3 projections x 2 parts");
        let by = p.by_placement();
        assert_eq!(by[&Placement::Resident], 11_530_714_440);
        assert_eq!(by[&Placement::MtpExpert], 7_219_445_760);
        assert_eq!(p.sidecar().count(), 4);
        // the classes the alloc arithmetic derives from the config alone agree with the bound tree, item for item
        let c = real();
        let comp = p.by_component();
        let cfg_bytes: u64 = alloc::config_classes(&c, MtpExpertFormat::Int4).iter().map(|i| i.bytes).sum();
        assert_eq!(cfg_bytes + p.expert_bytes, p.total_bytes());
        assert_eq!(comp[&Component::MlaQ] + comp[&Component::MlaKv] + comp[&Component::MlaO], alloc::mla_bytes(&c));
        assert_eq!(comp[&Component::Norm], alloc::norm_bytes(&c));
        assert_eq!(comp[&Component::MoeShared], alloc::shared_expert_bytes(&c));
        assert_eq!(comp[&Component::DsaIndex], alloc::indexer_bytes(&c));
        assert_eq!(comp[&Component::DsaCompressor], alloc::compressor_bytes(&c));
        assert_eq!(comp[&Component::MoeRouter], alloc::router_bytes(&c));
        assert_eq!(comp[&Component::Engram], alloc::engram_table_bytes(&c) + alloc::engram_branch_bytes(&c));
        assert_eq!(comp[&Component::Mtp], alloc::mtp_bytes(&c, MtpExpertFormat::Int4));
    }

    /// **The re-upload, end to end.** The complete header listing of
    /// `vcruz305/DSV4.1-Flash-1017-SAGE-EXL3-1.62bpw` (190,549 tensors, EXL3 `K2` NextN experts) when this machine has it:
    /// inventory, bind, plan and layout, with the drafter's 384 experts resident and outside the slab.
    #[test]
    fn the_reuploaded_pack_inventories_binds_and_prices_as_exl3() {
        const PACK_V2: &str = "/tmp/dsv41_inventory_v2.json";
        let Ok(text) = std::fs::read_to_string(PACK_V2) else {
            eprintln!("not run: {PACK_V2} is not on this machine");
            return;
        };
        let listing: Value = serde_json::from_str(&text).unwrap();
        let c = real();
        let inv = PackInventory::from_json(&c, &listing).unwrap();
        assert_eq!(inv.mtp_experts(), MtpExpertFormat::Exl3, "the re-upload's NextN experts are EXL3 groups");
        assert_eq!(
            inv.len(),
            190_549,
            "2,304 more tensors than the first upload: four parts an EXL3 projection, two an int8 one"
        );
        let w = bind(&inv, &c).unwrap();
        let p = LoadPlan::build(&w, 0).unwrap();
        assert_eq!(p.total_bytes(), 328_708_303_704, "the pack is 3.545 GiB smaller than the first upload");
        assert_eq!(p.mtp_expert_bytes, 3_414_495_744, "384 K2 experts, 3.180 GiB");
        assert_eq!(p.expert_bytes, 111_005_061_120, "the trunk's experts are unchanged");
        assert_eq!(p.resident_bytes, 11_530_714_440, "every non-expert tensor, byte for byte the first upload's");
        // the format is priced as EXL3: the config classes agree with the bound tree
        let classes: u64 = alloc::config_classes(&c, MtpExpertFormat::Exl3).iter().map(|i| i.bytes).sum();
        assert_eq!(classes + p.expert_bytes, p.total_bytes());
        // every NextN expert is resident, in a region of its own, and none of them is a slab decision
        let layout = Layout::new(&w, &p, 0, 0).unwrap();
        load::check_agreement(&w, &p, &layout).unwrap();
        // the regions hold whole records: 252 B of part alignment padding an expert, 290,304 B over the 384
        assert_eq!(layout.mtp_expert_bytes, 3_414_786_048);
        assert_eq!(layout.slab_bytes, 0, "no budget: the trunk's experts all stream, the drafter's do not");
        assert_eq!(layout.streamed_bytes, p.expert_bytes);
        let mtp = layout.regions.iter().filter(|r| matches!(r.kind, load::RegionKind::MtpExperts(_))).count();
        assert_eq!(mtp, 3, "one region a NextN layer");
        let views = layout
            .bindings
            .iter()
            .filter(|(n, _)| n.starts_with("mtp.") && n.contains(".ffn.experts."))
            .filter(|(_, b)| b.is_region())
            .count();
        assert_eq!(views, 4_608, "3 layers x 128 experts x 3 projections x 4 parts are views, not uploads");
    }

    /// **The re-upload's admission table**, printed: every term admission charges at 32K over one slot, and how far short of
    /// all-experts-resident it is. The numbers the boot's `dsv41_slab` line is read against.
    #[test]
    fn the_reuploads_admission_table() {
        const PACK_V2: &str = "/tmp/dsv41_inventory_v2.json";
        let Ok(text) = std::fs::read_to_string(PACK_V2) else {
            eprintln!("not run: {PACK_V2} is not on this machine");
            return;
        };
        let listing: Value = serde_json::from_str(&text).unwrap();
        let c = real();
        let inv = PackInventory::from_json(&c, &listing).unwrap();
        let w = bind(&inv, &c).unwrap();
        // the Spark's idle `MemAvailable` at stage=admitted, less the 0.5 GiB floor
        let device = (118.118f64 * (1u64 << 30) as f64) as u64 - (1u64 << 29);
        let probe = LoadPlan::build(&w, 0).unwrap();
        let mut req = AdmissionRequest::serving(32_768, 1, device);
        req.expert_slab_bytes = largest_slab(&probe, &c, &req);
        let plan = LoadPlan::build(&w, req.expert_slab_bytes).unwrap();
        let a = admit(&plan, &c, &req).unwrap();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for (name, bytes) in a.terms() {
            eprintln!("  {name:>16} {:>15} B  {:.3} GiB", bytes, gib(bytes));
        }
        eprintln!(
            "  slab {:.3} GiB, {} of {} experts, streamed {:.3} GiB, window {:.3} GiB",
            gib(a.expert_slab_bytes),
            plan.resident_experts,
            c.layers * c.moe.routed_experts,
            gib(a.streamed_expert_bytes),
            gib(a.expert_window_bytes)
        );
        let all = plan.resident_bytes + plan.mtp_expert_bytes + plan.expert_bytes + a.kv_bytes + a.scratch_bytes + a.rope_bytes;
        eprintln!(
            "  all-resident short by {:.3} GiB",
            (all + runtime_reserve_for(all)) as f64 / (1u64 << 30) as f64 - gib(device)
        );
        let layout = Layout::new(&w, &plan, a.expert_slab_bytes, a.expert_window_bytes).unwrap();
        eprintln!(
            "  layout regions {:.3} GiB = views {:.3} + window {:.3} + padding {:.3} ({:.2}% of the views)",
            gib(layout.device_bytes()),
            gib(layout.view_bytes),
            gib(layout.window_bytes),
            gib(layout.padding_bytes()),
            100.0 * layout.padding_bytes() as f64 / layout.view_bytes as f64
        );
        assert!(a.expert_slab_bytes > 95u64 << 30, "{}", a.expert_slab_bytes);
        assert!(a.mtp_expert_bytes == 3_414_495_744);
    }

    /// A budget buys whole experts and the plan says which and how many.
    #[test]
    fn an_expert_budget_buys_whole_experts_and_reports_what_streams() {
        let Some(w) = weights() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let full = LoadPlan::full(&w).unwrap();
        assert_eq!(full.expert_budget_bytes, full.expert_bytes);
        assert_eq!(full.streamed_expert_bytes, 0);
        assert_eq!(full.resident_experts, 40 * 384);

        // a gigabyte: 138 whole experts at the pack's 7.2 MB average, and the rest streams
        let p = LoadPlan::build(&w, 1 << 30).unwrap();
        assert!(p.expert_budget_bytes <= 1 << 30);
        assert!(p.resident_experts > 100 && p.resident_experts < 160, "{} experts", p.resident_experts);
        assert_eq!(p.expert_budget_bytes + p.streamed_expert_bytes, p.expert_bytes);
        // the resident set does not move with the budget
        assert_eq!(p.resident_bytes, full.resident_bytes);
        assert_eq!(p.sidecar_bytes, full.sidecar_bytes);
        // a budget larger than every expert's aligned record is a plan error, not a silent clamp; exactly that much is every expert
        let records = super::super::alloc::expert_records_bytes(&w);
        assert!(records > full.expert_bytes, "the aligned records carry padding");
        assert!(matches!(LoadPlan::build(&w, records + 1), Err(PlanError::ExpertBudget { .. })));
        assert_eq!(LoadPlan::build(&w, records).unwrap().resident_experts, 40 * 384);
    }

    /// **What admission charges is what the boot allocates.** The KV is the DSA planes (there is no paged latent), the scratch is
    /// the model's own `Scratch`, the headroom is the floor's job and so defaults to zero, and the reserve is the measured model.
    #[test]
    fn admission_prices_only_what_is_allocated() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let device = 121 * GIB;
        assert_eq!(device, 129_922_760_704);

        let a = admit(&p, &c, &AdmissionRequest::at_121_gib(32_768, 0)).unwrap();
        assert_eq!(a.resident_bytes, 11_530_714_440);
        assert_eq!(a.mtp_expert_bytes, 7_219_445_760);
        assert_eq!(a.expert_slab_bytes, 0);
        // the KV *is* the planes: the five buffers of all 40 layers, charged once, at the cache's format — and the
        // context only on the four KV source layers, a one-position stub on the other 36 (`model.rs:682`)
        let f16 = attn_planes_bytes(&c, 32_768, 1, KvQuant::F16);
        let q4 = attn_planes_bytes(&c, 32_768, 1, KvQuant::Q4);
        assert_eq!(a.kv_bytes, f16, "the request's format: fp16 here, where a serve boot defaults to q4");
        // by hand: 40 x (the 128-row ring + the published selection) + 1,015,848 compressed positions x (entry + key + mask
        // byte) on each source layer, and the stub's own few hundred bytes on the other 36; a selection row holds the
        // window's slots and then the compressed top-k (`window + index_topk` entries, i32)
        let dcfg = kernel_cfg(&c);
        let ring_and_selection =
            (c.sliding_window * c.head_dim) as u64 * 2 + 128 * (c.sliding_window + c.indexer.topk) as u64 * 4;
        let by_hand: u64 = (0..c.layers)
            .map(|l| {
                let ctx = if dcfg.is_kv_source(l) { 32_768 } else { 1 };
                gb_cuda::dsv4_attn::Dsv4Planes::bytes(&dcfg, ctx, l, KvQuant::F16.fmt()) as u64
            })
            .sum();
        assert_eq!(f16, by_hand);
        // the four planes are the whole context term: 40 rings are a constant, and the entries are 1,015,848 on each of
        // the three ratio-2 sources and 1,015,848 on layer 20 (ratio 1 puts twice the positions in the same entries)
        let entries = f16 - (c.layers as u64) * ring_and_selection;
        assert!(entries < 2_000_000_000, "{entries} B of entries");
        assert!(q4 < f16, "{q4} vs {f16}");
        // the scratch is the model's own Scratch at the model's row depth, not the nominal 270,295,040 B workspace nothing allocates
        assert_eq!(
            a.scratch_bytes,
            super::super::model::Scratch::bytes_for(&c, model_rows(&AdmissionRequest::at_121_gib(32_768, 0)), 32_768)
        );
        // 101,157,376 B before the routed block moved onto the device; +24,584,704 B is the routed block's own arena
        // (`gb_cuda::dsv4_moe::MoeScratch`: the gathered input, the three packed expert activations at `rows * topk`
        // slots, the grouping, and the gemv workspace) net of the fp16 shared expert's gate/up/act and the `gather_idx`
        // buffer it replaces.
        assert_eq!(a.scratch_bytes, 125_742_080);
        assert!(a.scratch_bytes < 270_295_040, "the nominal workspace is gone");
        assert_eq!(a.rope_bytes, 16_777_216);
        // the floor is the margin: no second gigabyte
        assert_eq!(a.headroom_bytes, DEFAULT_HEADROOM_BYTES);
        assert_eq!(a.headroom_bytes, 0);
        // the runtime reserve is the measured model over the bytes this boot allocates
        assert_eq!(
            a.allocated_bytes,
            a.resident_bytes + a.mtp_expert_bytes + a.expert_slab_bytes + a.expert_window_bytes + a.kv_bytes
        );
        assert_eq!(a.runtime_reserve_bytes, runtime_reserve_for(a.allocated_bytes));
        assert_eq!(a.runtime_reserve_bytes, RUNTIME_RESERVE_BASE_BYTES + a.allocated_bytes / 1_000 * 15);
        // 0.68 GiB plus 1.5% of ~19.8 GB, not the flat 1.5 GiB this replaces
        assert!((1.02e9..1.04e9).contains(&(a.runtime_reserve_bytes as f64)), "{} B", a.runtime_reserve_bytes);
        // and the total is exactly the named terms
        assert_eq!(a.terms().iter().map(|(_, b)| b).sum::<u64>() + a.headroom_bytes, a.total_bytes);
        assert_eq!(a.free_bytes, device - a.total_bytes);
        assert!(!a.all_experts_resident());
        assert!(a.context_honoured());
        // no term is charged twice: the KV appears once, and the window is the slab's business
        let names: Vec<&str> = a.terms().iter().map(|(n, _)| *n).collect();
        assert_eq!(
            names,
            ["resident", "mtp_experts", "expert_slab", "expert_window", "kv", "scratch", "rope", "runtime_reserve"]
        );
        for (name, bytes) in a.terms() {
            assert!(bytes != a.streamed_expert_bytes, "`{name}` is charged the tail");
        }
    }

    /// The scheduler prices its KV from the same planes formula admission charges: the per-token figure is the derivative of
    /// [`attn_planes_bytes`], so `gb_sched`'s budget and ours cannot drift.
    #[test]
    fn the_per_token_kv_is_the_planes_derivative() {
        let c = real();
        let dcfg = kernel_cfg(&c);
        for slots in [1usize, 8] {
            for kv in [KvQuant::F16, KvQuant::Q4] {
                let per_token = kv_bytes_per_token(&c, slots, kv);
                // one page of context, through the constructor's own formula
                let a = attn_planes_bytes(&c, 65_536 + alloc::PAGE_TOKENS, slots, kv);
                let b = attn_planes_bytes(&c, 65_536, slots, kv);
                let measured = (a - b) / alloc::PAGE_TOKENS as u64;
                assert_eq!(per_token, measured, "{slots} slot(s), {kv:?}");
                // per layer: one compressed entry + one index key (+ one mask column on candidate_source_layer), over that layer's
                // own ratio — and only on the four KV source layers, which are the only ones that own a plane
                let by_hand: u64 = (0..c.layers)
                    .filter(|&l| dcfg.is_kv_source(l))
                    .map(|l| {
                        (gb_cuda::dsv4_attn::Dsv4Planes::bytes_per_position_for_layer(&dcfg, l, kv.fmt()) as u64)
                            / dcfg.ratio(l).max(1) as u64
                    })
                    .sum();
                assert_eq!(per_token, by_hand * slots as u64);
            }
        }
        // fp16: the three ratio-2 KV sources (2, 8, 14) at 640 B and candidate_source_layer (20) at 1,408 B;
        // q4: 224 B and 576 B. 41,216 B a token at fp16 was the price of *forty* planes — 12.48 GiB at 1M of memory
        // no boot ever allocates.
        assert_eq!(kv_bytes_per_token(&c, 1, KvQuant::F16), 3 * 640 + 1_408);
        assert_eq!(kv_bytes_per_token(&c, 1, KvQuant::Q4), 3 * 224 + 576);
        // and the non-sources are exactly the layers that add nothing
        assert_eq!(c.compress.source_layer_ids, vec![2, 8, 14, 20]);
    }

    /// **F1: the KV price is the KV allocation — four planes, not forty.** `attn_planes_bytes` priced a full context on all
    /// 40 layers while `Dsv41Model::new` allocates one only on the four KV source layers (`[2, 8, 14, 20]`) and a
    /// one-position stub on the other 36 (`model.rs:682`). At `1M` that over-charged a serve boot by **12.48 GiB** of memory
    /// nothing allocates: `largest_slab` left room for it, so ~2,300 experts that fit went to NVMe instead. No pack needed.
    #[test]
    fn the_kv_price_is_the_four_planes_the_model_allocates() {
        let c = real();
        let dcfg = kernel_cfg(&c);
        // 1M, q4 (the serve default), one slot
        let priced = attn_planes_bytes(&c, 1_048_576, 1, KvQuant::Q4);
        let old: u64 =
            (0..c.layers).map(|l| gb_cuda::dsv4_attn::Dsv4Planes::bytes(&dcfg, 1_048_576, l, KvQuant::Q4.fmt()) as u64).sum();
        assert_eq!(priced, 1_315_877_760, "four q4 planes at 1M");
        assert_eq!(old, 14_715_214_336, "what forty planes were charged");
        assert_eq!(old - priced, 13_399_336_576, "12.48 GiB of phantom KV");
        // the price is the constructor, layer for layer, at the context each layer is allocated at
        let allocated: u64 = (0..c.layers)
            .map(|l| {
                let ctx = if dcfg.is_kv_source(l) { 1_048_576 } else { 1 };
                gb_cuda::dsv4_attn::Dsv4Planes::bytes(&dcfg, ctx, l, KvQuant::Q4.fmt()) as u64
            })
            .sum();
        assert_eq!(priced, allocated, "the price and the allocation cannot drift");
        // and the four real arenas are the four the model holds
        assert_eq!(c.compress.source_layer_ids, vec![2, 8, 14, 20]);
        assert_eq!(dcfg.is_kv_source(20), true);
        assert_eq!(dcfg.is_kv_source(19), false);

        // --- the boot this buys: 1M + vision, the pack's own resident/MTP/expert figures, q4 KV, one slot
        let bank: u64 = 111_005_061_120;
        let p = LoadPlan {
            items: Vec::new(),
            resident_bytes: 11_530_714_440,
            mtp_expert_bytes: 7_219_445_760,
            workspace_bytes: 0,
            expert_bytes: bank,
            sidecar_bytes: 202_758_032_400,
            expert_budget_bytes: bank,
            resident_experts: 40 * 384,
            streamed_expert_bytes: 0,
        };
        let vision = 163_840_000; // 1,000 tokens x 5,120 x f32 x 8 in flight (engine.rs:767)
        let per_expert = bank / 15_360;
        let at = |device: u64| AdmissionRequest {
            device_bytes: device,
            kv: KvQuant::Q4,
            expert_slab_bytes: bank,
            window_bytes: 0,
            vision_feature_bytes: vision,
            ..AdmissionRequest::at_121_gib(1_048_576, bank)
        };
        // a 121 GiB Spark: 14,700 of 15,360 experts resident, 4.44 GiB streamed (the 1.5% reserve took 1.3 GiB of it) — where F1's 12.48 GiB used to put a
        // 15.25 GiB tail on NVMe at 580-700 ms a token
        let slab = largest_slab(&p, &c, &at(121 * GIB));
        let a = admit(&p, &c, &AdmissionRequest { expert_slab_bytes: slab, ..at(121 * GIB) }).unwrap();
        assert_eq!(a.context, 1_048_576);
        assert_eq!(a.kv_bytes, 1_315_877_760);
        // the aliased scratch pricing (own Dsv4 block + MoE arena views) moved the slab up ~75 MB (10 more experts);
        // in a CUDA build `exl3_linear::linear_workspace_bytes` adds its real decode workspace inside `MoeScratch`
        // (vs 0 in a stub build)
        // +1.25 MiB out-of-place `compact_idxs` (512 * 640 * 4 B) from #411
        // +256 B `chosen_dev` (`HEAD_ROWS * 4`) for compact prompt_logprobs readout
        let (expected_streamed, expected_experts, expected_old_experts) = if gb_cuda::rt::kernels_built()
            && gb_cuda::exl3_linear::prefill_fp8_ok()
            && gb_cuda::exl3_linear::prefill_fp8_c_bf16()
        {
            // +34.23 MiB floored MoE arena at rows=512 so MLA's aliased EXL3 E4M3 prefill stays chunk-grid invariant
            (4_765_825_073u64, 14_700u64, 12_846u64)
        } else if gb_cuda::rt::kernels_built() {
            // derived from the other two, not observed: every GB10 takes the arm above
            (4_729_929_502u64, 14_705u64, 12_851u64)
        } else {
            (4_725_562_708u64, 14_706u64, 12_852u64)
        };
        assert_eq!(a.streamed_expert_bytes, expected_streamed);
        assert_eq!(a.expert_slab_bytes / per_expert, expected_experts, "experts resident");
        let old_slab = a.expert_slab_bytes - 13_399_336_576;
        assert_eq!(old_slab / per_expert, expected_old_experts, "what the 12.48 GiB charged instead");
        // ... and a device that holds the whole bank does so with the KV term at its true size
        let full = admit(&p, &c, &at(134_900_000_000)).unwrap();
        assert_eq!(full.streamed_expert_bytes, 0, "every expert resident");
        assert!(full.all_experts_resident());
        assert_eq!(full.expert_slab_bytes, bank);
        assert!(full.free_bytes > 0, "{} B spare", full.free_bytes);
        assert_eq!(full.expert_window_bytes, 0, "no tail, no window");
    }

    /// **The format a serve runs is `q4`, and it prices the KV 2.6x under `fp16` at the two contexts the profile publishes.**
    /// Config-only arithmetic (no pack, no device): the DSA planes at 262,144 and 1,048,576 tokens, one slot and eight.
    #[test]
    fn a_q4_cache_prices_the_planes_two_point_six_times_under_fp16_at_262k_and_1m() {
        let c = real();
        for ctx in [262_144usize, 1_048_576] {
            for slots in [1usize, 8] {
                let f16 = attn_planes_bytes(&c, ctx, slots, KvQuant::F16);
                let q4 = attn_planes_bytes(&c, ctx, slots, KvQuant::Q4);
                let ratio = f16 as f64 / q4 as f64;
                // the ring (fp16 in both layouts) is a constant, and only four planes now carry a context, so the
                // whole-plane ratio tracks the compressed entries' 2.86x: 2.63x at 262K and at 1M
                assert!((2.4..2.9).contains(&ratio), "ctx {ctx}, {slots} slot(s): {ratio}");
                // and the per-token price moves with it, because it is the same formula's derivative
                let (pf, pq) = (kv_bytes_per_token(&c, slots, KvQuant::F16), kv_bytes_per_token(&c, slots, KvQuant::Q4));
                assert_eq!((pf, pq), (slots as u64 * 3_328, slots as u64 * 1_248));
                assert!((pf as f64 / pq as f64 - 2.667).abs() < 0.01, "{}", pf as f64 / pq as f64);
                // the planes are linear in the context and in the slots, in both formats
                assert!(attn_planes_bytes(&c, 2 * ctx, slots, KvQuant::Q4) > q4);
                assert_eq!(
                    attn_planes_bytes(&c, ctx, slots, KvQuant::Q4),
                    attn_planes_bytes(&c, ctx, 1, KvQuant::Q4) * slots as u64
                );
            }
        }
    }

    /// **A prefix-cache snapshot is priced at the cache's format.** `snapshot_bytes` is the host copy's own bytes — the
    /// source layers' compressed entries and index keys — so a q4 page is 2.8x smaller than an fp16 one.
    #[test]
    fn a_snapshot_is_priced_at_the_caches_format() {
        let c = real();
        let q4 = snapshot_bytes(&c, 4_096, KvQuant::Q4);
        let f16 = snapshot_bytes(&c, 4_096, KvQuant::F16);
        // 4 source layers (one entry an index key per `ratio` tokens each) at 368 + 80 B against 1,024 + 256 B an entry
        let rows: u64 = c.compress.source_layer_ids.iter().map(|&l| 4_096 / (c.compress.ratio(l) as u64).max(1)).sum();
        assert_eq!(q4, rows * (368 + 80));
        assert_eq!(f16, rows * (1_024 + 256));
        assert!((f16 as f64 / q4 as f64 - 2.857).abs() < 0.01, "{}", f16 as f64 / q4 as f64);
        // the pages hold exactly those rows, and a slot's fixed state is priced apart from them
        assert_eq!(snapshot_layout(&c, KvQuant::Q4.fmt()).unwrap().bytes as u64 * 16, q4);
        assert_eq!(snapshot_layout(&c, KvQuant::F16.fmt()).unwrap().bytes as u64 * 16, f16);
        assert!((20 << 20..40 << 20).contains(&snapshot_fixed_bytes(&c)), "{}", snapshot_fixed_bytes(&c));
        // and a longer prefix holds proportionally more, in both formats
        assert_eq!(snapshot_bytes(&c, 8_192, KvQuant::Q4), 2 * q4);
        assert_eq!(snapshot_bytes(&c, 0, KvQuant::Q4), 0);
    }

    /// **q4 buys 2.66x on the KV, and at a million tokens x four slots both formats are now admitted.** Before F1 this
    /// test's premise was that fp16 *refuses* four 1M slots: at forty planes that was 57.3 GB of phantom KV. Four planes
    /// make it 13.99 GB, so the format is a cost decision again rather than an admission cliff. Pack-gated.
    #[test]
    fn four_slots_at_a_million_tokens_are_admitted_in_both_formats_and_q4_prices_them_two_point_six_six_times_under_fp16() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let at = |kv| AdmissionRequest { kv, slots: 4, ..AdmissionRequest::at_121_gib(1_048_576, 0) };
        let a = admit(&p, &c, &at(KvQuant::Q4)).unwrap();
        assert_eq!((a.kv, a.slots, a.context), (KvQuant::Q4, 4, 1_048_576));
        assert!(a.context_honoured());
        assert_eq!(a.kv_bytes, attn_planes_bytes(&c, 1_048_576, 4, KvQuant::Q4));
        assert_eq!(a.kv_bytes, 5_263_511_040, "four q4 planes at 1M");
        assert!(a.free_bytes > 0);
        let f = admit(&p, &c, &at(KvQuant::F16)).unwrap();
        assert_eq!(f.kv_bytes, 13_987_916_288, "four fp16 planes at 1M");
        assert!((f.kv_bytes as f64 / a.kv_bytes as f64 - 2.6576).abs() < 0.01);
        // 32 slots x 1M at fp16 is where the device runs out, by name, with the planes charged
        let wide = AdmissionRequest { kv: KvQuant::F16, slots: 32, ..AdmissionRequest::at_121_gib(1_048_576, 0) };
        match admit(&p, &c, &wide) {
            Err(AdmissionError::ContextOverflow { kv_bytes, kv_per_token, largest_context, .. }) => {
                assert_eq!(kv_bytes, attn_planes_bytes(&c, 1_048_576, 32, KvQuant::F16));
                assert_eq!(kv_per_token, 32 * 3_328, "3,328 B a token at fp16");
                assert_eq!(largest_context, 1_021_952);
            }
            other => panic!("expected ContextOverflow at 32 fp16 slots, got {other:?}"),
        }
        // and the longest context that fits is the whole window at q4
        assert_eq!(largest_context(&p, &c, &at(KvQuant::Q4)), 1_048_576);
    }

    /// **Every expert resident: no tail, and therefore no window.** A device that holds the whole bank pays for the bank and
    /// nothing else — the streaming window is not a fixed cost of the model, it is the price of a tail.
    #[test]
    fn a_device_that_holds_every_expert_charges_no_window_and_streams_nothing() {
        let Some(w) = weights() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let full = LoadPlan::full(&w).unwrap();
        let records = super::super::alloc::expert_records_bytes(&w);
        let probe = AdmissionRequest::serving(32_768, 1, 121 * GIB);
        let rest = full.resident_bytes
            + full.mtp_expert_bytes
            + attn_planes_bytes(&c, 32_768, 1, KvQuant::F16)
            + super::super::model::Scratch::bytes_for(&c, model_rows(&probe), 32_768)
            + rope_bytes(&c, 32_768);
        // a device large enough for the whole bank plus every other term
        let device = rest + records + runtime_reserve_for(rest + records) + (1 << 20);
        let req = AdmissionRequest { expert_slab_bytes: records, ..AdmissionRequest::serving(32_768, 1, device) };
        let a = admit(&full, &c, &req).unwrap();
        assert_eq!(a.expert_window_bytes, 0, "no tail, no window");
        assert_eq!(a.streamed_expert_bytes, 0);
        assert!(a.all_experts_resident());
        assert_eq!(a.expert_slab_bytes, full.expert_bytes);
        assert_eq!(a.total_bytes, a.allocated_bytes + a.scratch_bytes + a.rope_bytes + a.runtime_reserve_bytes);
        // and the same request on a device a gigabyte short of the bank streams, and pays for a window
        let short = AdmissionRequest {
            expert_slab_bytes: records - GIB,
            ..AdmissionRequest::serving(32_768, 1, device + DEFAULT_STREAM_WINDOW_BYTES)
        };
        let a = admit(&full, &c, &short).unwrap();
        assert!(a.expert_window_bytes > 0, "a tail needs somewhere to land");
        assert!(!a.all_experts_resident());
    }

    /// The arithmetic admission is judged by, at the target device, written out.
    #[test]
    fn admission_at_121_gib_and_32k_prices_every_term() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let device = 121 * GIB;
        let req = AdmissionRequest::at_121_gib(32_768, 0);
        // the shape is admitted with no cache at all
        admit(&p, &c, &req).unwrap();

        // the largest slab that fits at those settings: every term but the slab, solved for the 1.5% reserve
        let slab = largest_slab(&p, &c, &req);
        let a2 = admit(&p, &c, &AdmissionRequest { expert_slab_bytes: slab, ..req }).unwrap();
        assert!(a2.total_bytes <= device, "{} > {device}", a2.total_bytes);
        assert!(device - a2.total_bytes < 1 << 20, "{} B of slack", device - a2.total_bytes);
        assert_eq!(a2.expert_slab_bytes, slab);
        assert_eq!(a2.streamed_expert_bytes, p.expert_bytes - slab);
        // 2.2 GB of experts stream: about 7 of the 384 experts of a layer. With the duplicate window, the double-priced KV, the
        // nominal scratch, the headroom and the flat reserve all gone, 121 GiB holds 98.0% of the bank
        // (the 0.70 GiB reserve base, measured on the Spark, streams ~0.48 GB more than the earlier 0.25 GiB base did)
        assert!((2.2e9..3.1e9).contains(&(a2.streamed_expert_bytes as f64)), "{} B streams", a2.streamed_expert_bytes);

        // and the whole pack resident does not fit: the slab term overflows, by name
        let e = admit(&p, &c, &AdmissionRequest { expert_slab_bytes: p.expert_bytes, ..req }).unwrap_err();
        match e {
            AdmissionError::ExpertSlabOverflow { requested, largest, over_by } => {
                assert_eq!(requested, 111_005_061_120);
                assert_eq!(largest, slab);
                assert!(over_by > 1_000_000_000, "{over_by}");
            }
            other => panic!("expected ExpertSlabOverflow, got {other}"),
        }
        // asked to shrink, it admits and says what it shrank to
        let a = admit(&p, &c, &AdmissionRequest { shrink_slab: true, expert_slab_bytes: p.expert_bytes, ..req }).unwrap();
        assert_eq!(a.expert_slab_bytes, slab);
        assert!(a.total_bytes <= device);
    }

    /// **Why the pack boots at all.** On a GB10 the usable pool is `MemAvailable` less a 0.5 GiB floor, shared with the host. The
    /// tail is 20+ GiB of experts and it is *disk*. Charging it — the shape of the old layout, which staged the tail in a
    /// host-RAM region — does not fit; charging the 4 GiB window does, with room for the slab the tail displaced.
    #[test]
    fn the_gb10_boot_charges_the_window_and_never_the_tail() {
        let Some(w) = weights() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let usable = 110u64 << 30;
        let probe = LoadPlan::build(&w, 0).unwrap();
        let mut req = AdmissionRequest::serving(32_768, 1, usable);
        let slab = largest_slab(&probe, &c, &req);
        req.expert_slab_bytes = slab;
        let plan = LoadPlan::build(&w, slab).unwrap();
        let a = admit(&plan, &c, &req).unwrap();

        // the boot is admitted, and the terms add up exactly
        assert!(a.total_bytes <= usable, "{} > {usable}", a.total_bytes);
        assert_eq!(a.terms().iter().map(|(_, b)| b).sum::<u64>() + a.headroom_bytes, a.total_bytes);
        assert_eq!(a.resident_bytes, 11_530_714_440);
        assert_eq!(a.mtp_expert_bytes, 7_219_445_760);
        assert_eq!(a.expert_window_bytes, DEFAULT_STREAM_WINDOW_BYTES);
        // the tail is what streams from disk, and it is nowhere in the total
        assert!(a.streamed_expert_bytes > 17_000_000_000, "{} B", a.streamed_expert_bytes);
        // AND the old arithmetic — the tail as a staging region — would not have fitted here
        let charged_tail = a.total_bytes - a.expert_window_bytes + a.streamed_expert_bytes;
        assert!(charged_tail > usable, "the tail-sized region fits, so this test proves nothing: {charged_tail}");
        // the message says so in as many words
        let text = a.to_string();
        assert!(text.contains("window") && text.contains("from disk"), "{text}");
    }

    /// 32K fits with no expert cache and with one: the plan is admissible, and the slack is reported rather than spent.
    #[test]
    fn a_32k_context_is_admitted_with_zero_experts_cached() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        // slab 0 is the minimum: admission succeeds there, and the accounting is complete
        let a = admit(&p, &c, &AdmissionRequest::at_121_gib(32_768, 0)).unwrap();
        assert_eq!(a.terms().iter().map(|(_, b)| b).sum::<u64>() + a.headroom_bytes, a.total_bytes);
        assert!(a.free_bytes > 100_000_000_000);
        // the full 1,048,576-token model context also fits with no expert cache
        let a = admit(&p, &c, &AdmissionRequest::at_121_gib(1_048_576, 0)).unwrap();
        assert!(a.context_honoured());
        // the planes are 3.26 GiB at a 1M context (four of them, not forty), so a 1M-token boot is 22.6 GB of
        // non-expert terms before an expert is resident
        assert_eq!(a.kv_bytes, attn_planes_bytes(&c, 1_048_576, 1, KvQuant::F16));
        assert_eq!(a.kv_bytes, 3_496_979_072);
        assert!(a.free_bytes > 25_000_000_000, "{} B free", a.free_bytes);
        assert!(a.scratch_bytes < 1_000_000_000, "{} B of scratch", a.scratch_bytes);
    }

    /// 1M tokens over 32 slots does not fit: a named context overflow, and the largest context that does. (Eight slots
    /// fit at 1M in both formats now — forty phantom planes were most of what made this refusal; four planes are 3.5 GB.)
    #[test]
    fn a_million_token_context_overflows_by_name_and_is_not_silently_shrunk() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let req = AdmissionRequest { slots: 32, ..AdmissionRequest::at_121_gib(1_048_576, 0) };
        let e = admit(&p, &c, &req).unwrap_err();
        match e {
            AdmissionError::ContextOverflow {
                context,
                slots,
                kv_bytes,
                kv_per_token,
                over_by,
                largest_context,
                scratch_bytes,
                ..
            } => {
                assert_eq!((context, slots), (1_048_576, 32));
                assert_eq!(kv_per_token, 32 * 3_328, "3,328 B a token at fp16");
                assert_eq!(kv_bytes, attn_planes_bytes(&c, 1_048_576, 32, KvQuant::F16));
                assert_eq!(scratch_bytes, super::super::model::Scratch::bytes_for(&c, super::model_rows(&req), 1_048_576));
                // every term that is not the slab, plus the reserve over it
                let b = 18_750_160_200 + kv_bytes + scratch_bytes + rope_bytes(&c, 1_048_576);
                assert_eq!(over_by, b + runtime_reserve_for(b) - (121 * GIB));
                // the planes are priced per slot — 3.5 GB x 32 at a 1M context — so 32 slots share a little under the window
                assert_eq!(largest_context, 1_021_952);
                assert_eq!(largest_context % alloc::PAGE_TOKENS, 0);
                // the message names the term and the two numbers
                let text = AdmissionError::ContextOverflow {
                    context,
                    slots,
                    device_bytes: 121 * GIB,
                    resident_bytes: 18_750_160_200,
                    expert_slab_bytes: 0,
                    scratch_bytes,
                    headroom_bytes: 0,
                    kv_bytes,
                    kv_per_token,
                    over_by,
                    largest_context,
                }
                .to_string();
                assert!(text.contains("KV") && text.contains("overflows the device by"), "{text}");
                assert!(text.contains(&largest_context.to_string()), "{text}");
            }
            other => panic!("expected ContextOverflow, got {other}"),
        }
        // asked to shrink, it admits the longest context that fits and says which one it admitted
        let a =
            admit(&p, &c, &AdmissionRequest { shrink_context: true, slots: 32, ..AdmissionRequest::at_121_gib(1_048_576, 0) })
                .unwrap();
        assert_eq!(a.context, 1_021_952);
        assert_eq!((a.requested_context, a.context_honoured()), (1_048_576, false));
        // on ONE slot, 1M fits with no expert cache; with the slab admitted at 32K it is the slab term that overflows, by name
        let slab = largest_slab(&p, &c, &AdmissionRequest::at_121_gib(32_768, 0));
        assert!(admit(&p, &c, &AdmissionRequest::at_121_gib(1_048_576, 0)).is_ok());
        match admit(&p, &c, &AdmissionRequest::at_121_gib(1_048_576, slab)).unwrap_err() {
            AdmissionError::ExpertSlabOverflow { requested, largest, over_by } => {
                assert_eq!(requested, slab);
                // every term at 1M and one slot, over the device
                let m = Moved::at(&c, &AdmissionRequest::at_121_gib(1_048_576, 0), 1_048_576);
                let allocated = 18_750_160_200 + slab + m.kv;
                assert_eq!(over_by, allocated + m.scratch + m.rope + runtime_reserve_for(allocated) - 121 * GIB);
                assert!(over_by > 0);
                assert_eq!(largest, largest_slab(&p, &c, &AdmissionRequest::at_121_gib(1_048_576, 0)));
                assert!(largest < slab);
            }
            other => panic!("expected ExpertSlabOverflow, got {other}"),
        }
    }

    /// The priced table of this pack, printed: every term admission charges at 32K over one slot, and at the model's full context.
    /// This is the number an operator reads off a boot, and the one the 0.5 GiB floor is spent against.
    #[test]
    fn the_priced_table_of_this_pack() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        for ctx in [32_768usize, 1_048_576] {
            let req = AdmissionRequest::at_121_gib(ctx, 0);
            let a = admit(&p, &c, &req).unwrap();
            let mut sum = 0u64;
            for (name, bytes) in a.terms() {
                eprintln!("  {name:>16} {bytes:>15} B  {:.3} GiB", bytes as f64 / (1u64 << 30) as f64);
                sum += bytes;
            }
            eprintln!(
                "  ctx {ctx}: terms {sum} + headroom {} = {} (total {}), free {}",
                a.headroom_bytes,
                sum + a.headroom_bytes,
                a.total_bytes,
                a.free_bytes
            );
            // the priced total is exactly the sum of the named terms
            assert_eq!(sum + a.headroom_bytes, a.total_bytes);
            // the helpers are the constructors' own formulas, term by term
            assert_eq!(a.kv_bytes, super::attn_planes_bytes(&c, ctx, 1, KvQuant::F16));
            assert_eq!(a.scratch_bytes, super::super::model::Scratch::bytes_for(&c, super::model_rows(&req), ctx));
            assert_eq!(a.rope_bytes, super::rope_bytes(&c, ctx));
        }
        // 32K, one slot: the rope tables are two distinct rotations, not 43 layers of them
        let a = admit(&p, &c, &AdmissionRequest::at_121_gib(32_768, 0)).unwrap();
        assert_eq!(a.rope_bytes, 2 * 2 * 32_768 * 32 * 4, "two tables of 32K x (64/2) f32, cos and sin");
        assert!(a.kv_bytes > 900_000_000, "{} B of DSA planes", a.kv_bytes);
        assert_eq!(a.runtime_reserve_bytes, runtime_reserve_for(a.allocated_bytes));
    }

    /// The longest context that fits is a function of the slab: each gigabyte of experts costs tokens at one slot.
    #[test]
    fn the_largest_context_trades_against_the_expert_slab() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        let at = |slab: u64| largest_context(&p, &c, &AdmissionRequest::at_121_gib(32_768, slab));
        // no cache: the model's whole 1,048,576 positions fit
        assert_eq!(at(0), 1_048_576);
        // 100 GB of experts leaves 121 GiB - 18.75 - 100 - scratch - reserve for the planes: 43,648 B a token of compressed
        // entries, indexer keys and mask columns, so ~245,000 tokens
        let ctx = at(100_000_000_000);
        assert!((200_000..300_000).contains(&ctx), "{ctx}");
        assert_eq!(ctx % alloc::PAGE_TOKENS, 0);
        // 10 GB of cache still leaves more than the model's positions
        assert_eq!(at(10_000_000_000), 1_048_576);
        let mut last = usize::MAX;
        for gb in [40u64, 80, 100, 108] {
            let ctx = at(gb * 1_000_000_000);
            assert!(ctx <= last, "{gb} GB: {ctx} against {last}");
            last = ctx;
        }
        // and a device too small for the resident set admits nothing
        assert_eq!(
            largest_context(
                &p,
                &c,
                &AdmissionRequest { device_bytes: 1 << 30, headroom_bytes: 0, ..AdmissionRequest::at_121_gib(4_096, 0) }
            ),
            0
        );
        assert!(matches!(
            admit(&p, &c, &AdmissionRequest { device_bytes: 1 << 30, ..AdmissionRequest::at_121_gib(4_096, 0) }),
            Err(AdmissionError::ResidentOverflow { .. })
        ));
    }

    /// A context longer than the model's positions is refused before any memory is priced.
    #[test]
    fn a_context_past_the_models_positions_is_refused() {
        let Some(p) = plan() else {
            eprintln!("not run: {PACK} is not on this machine");
            return;
        };
        let c = real();
        assert_eq!(c.max_positions, 1_048_576);
        let e = admit(&p, &c, &AdmissionRequest::at_121_gib(1_048_577, 0)).unwrap_err();
        assert!(matches!(e, AdmissionError::ContextBeyondModel { context: 1_048_577, max_positions: 1_048_576 }));
        for bad in [
            AdmissionRequest { context: 0, ..AdmissionRequest::at_121_gib(1_024, 0) },
            AdmissionRequest { slots: 0, ..AdmissionRequest::at_121_gib(1_024, 0) },
            AdmissionRequest { prefill_rows: 0, ..AdmissionRequest::at_121_gib(1_024, 0) },
        ] {
            assert!(matches!(admit(&p, &c, &bad), Err(AdmissionError::Empty { .. })), "{bad:?}");
        }
    }
}
