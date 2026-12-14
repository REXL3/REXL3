//! Inkling-2-Mini's plan: the facts the family's probe hands the engine (the pass schedule, the vision spec, the chat format, the
//! drafters and the components the family still needs), the load classes of a validated pack, and the fit math for the devices the
//! family runs on: discrete GPUs of 12 to 96 GiB, and the GB10 (DGX Spark) unified memory.
//!
//! The schedule. 48 logical passes over 24 physical layers: the prelude `L00..L05` once, the core `L06..L17` three times, the coda
//! `L18..L23` once. A pass is full attention when its physical layer is one of `L05`, `L11`, `L17`, `L23`, and sliding-window
//! (`w = 1024`) otherwise.

use super::config::Inkling2Config;
use super::inventory::{ShardRows, TensorRow};
use super::memory::KvDtype;
use crate::family::{Mixer, VisionSpec};
use crate::memory::{VisionOptions, ENCODERS_IN_FLIGHT};
use crate::plan::{plan_memory, MemoryPlan};
use gb_sched::MemoryProfile;

/// The chat format's id (`formats::inkling2`).
pub const CHAT_FORMAT: &str = "inkling2";
/// The vision tower's name. The tower is not built, so the server refuses images for this family until it is.
pub const VISION_TOWER: &str = "vision_inkling2";
/// The image placeholder token id, see [`super::memory::IMAGE_TOKEN_ID`].
pub use super::memory::IMAGE_TOKEN_ID;
/// The drafters this family can run: the DSpark head (served as `mtp`, the pack's own NextN-style head) and the copy drafter.
pub const DRAFTERS: [&str; 2] = ["mtp", "copy"];
/// The components the family needs and that are not built. A family whose required components are not all built is probed and
/// planned, and its `build` refuses by name (`FamilyPlan::not_built`); the names join `BUILT_COMPONENTS` with their kernels.
pub const REQUIRED_COMPONENTS: [&str; 7] = [
    "exl3_linear",
    "inkling2_loop_forward",
    "inkling2_sliding_attention",
    "inkling2_sconv",
    "inkling2_attn_res",
    "inkling2_routed_moe",
    "inkling2_dspark_drafter",
];

/// Where a pass sits in the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Segment {
    Prelude,
    /// The `pass`-th run of the core (0, 1 or 2).
    Core {
        pass: usize,
    },
    Coda,
}

/// What a pass attends over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    /// Full attention: a paged K and V cache of the whole context.
    Full,
    /// Sliding-window attention: a ring of the last `sliding_window` tokens.
    SlidingWindow,
}

/// One logical pass through the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    /// The pass's position in the 48, in order.
    pub index: usize,
    /// The physical layer whose weights the pass uses.
    pub physical: usize,
    pub attention: Attention,
    pub segment: Segment,
}

/// The 48 passes of `cfg`, in execution order.
pub fn passes(cfg: &Inkling2Config) -> Vec<Pass> {
    let full = cfg.full_attention_layers();
    let attention = |l: usize| if full.contains(&l) { Attention::Full } else { Attention::SlidingWindow };
    let mut out = Vec::with_capacity(cfg.logical_passes());
    let mut push = |physical: usize, segment: Segment| {
        out.push(Pass { index: out.len(), physical, attention: attention(physical), segment });
    };
    let lc = &cfg.loop_config;
    for l in 0..lc.core_start {
        push(l, Segment::Prelude);
    }
    for pass in 0..lc.num_passes {
        for l in lc.core_start..lc.core_end {
            push(l, Segment::Core { pass });
        }
    }
    for l in lc.core_end..cfg.layers {
        push(l, Segment::Coda);
    }
    out
}

/// The mixer a pass runs. The engine's layer vocabulary has no sliding-window mixer yet, so the family cannot hand its layers to
/// `FamilyPlan::layers` until `family.rs` gains one; this is the loop's own description of the 48 passes for the forward to use.
pub fn mixer_of(p: &Pass) -> Option<Mixer> {
    match p.attention {
        Attention::Full => Some(Mixer::Gqa),
        Attention::SlidingWindow => None,
    }
}

/// The vision spec the engine core reads. `max_image_tokens` is the position table's own cap, `(grid / merge)^2` (256 tokens): the
/// tower's `posemb_grid_size` is 32. The tower's interpolation to larger images is not verified.
pub fn vision_spec(cfg: &Inkling2Config) -> VisionSpec {
    VisionSpec {
        tower: VISION_TOWER,
        patch_size: cfg.vision.native_patch_size,
        merge_size: cfg.vision.adapter_merge_size,
        temporal_patch_size: cfg.vision.temporal_patch_size,
        out_hidden: cfg.hidden,
        image_token_id: IMAGE_TOKEN_ID,
        max_image_tokens: native_image_tokens(cfg),
    }
}

/// Language-model tokens of the largest image the position table covers: `(posemb_grid / merge)^2`, 256.
pub fn native_image_tokens(cfg: &Inkling2Config) -> usize {
    let side = cfg.vision.posemb_grid_size / cfg.vision.adapter_merge_size;
    side * side
}

// ----------------------------------------------------------------------------------------------------- load classes

/// How a tensor is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadClass {
    /// The trunk, the attention groups, the head, the vision tower: on device for the life of the process.
    Resident,
    /// A routed expert's tensors: 9,216 groups in the main shard.
    RoutedExpert,
    /// The DSpark drafter (`mtp.safetensors`).
    Sidecar,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadItem {
    pub name: String,
    /// The main shard's index (0 for the first), or the sidecar's, which follows the main shards.
    pub shard: u32,
    pub bytes: u64,
    pub class: LoadClass,
}

/// The actual bytes of a validated pack, by load class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    pub items: Vec<LoadItem>,
    pub resident_bytes: u64,
    pub routed_bytes: u64,
    pub sidecar_bytes: u64,
}

impl LoadPlan {
    /// The plan of the validated main shards and their sidecar (see [`super::inventory::check_main_shards`]). Classes come from the
    /// names: `.mlp.experts.` tensors are routed, everything else in the main shards is resident.
    pub fn new(main: &[ShardRows], sidecar: Option<&ShardRows>) -> Self {
        let n: usize = main.iter().map(|s| s.tensors.len()).sum();
        let mut items = Vec::with_capacity(n + sidecar.map_or(0, |s| s.tensors.len()));
        let (mut resident_bytes, mut routed_bytes) = (0u64, 0u64);
        for (si, shard) in main.iter().enumerate() {
            for t in &shard.tensors {
                let class = if t.name.contains(".mlp.experts.") { LoadClass::RoutedExpert } else { LoadClass::Resident };
                match class {
                    LoadClass::RoutedExpert => routed_bytes += t.bytes(),
                    _ => resident_bytes += t.bytes(),
                }
                items.push(item(t, si as u32, class));
            }
        }
        let mut sidecar_bytes = 0u64;
        if let Some(s) = sidecar {
            for t in &s.tensors {
                sidecar_bytes += t.bytes();
                items.push(item(t, main.len() as u32, LoadClass::Sidecar));
            }
        }
        Self { items, resident_bytes, routed_bytes, sidecar_bytes }
    }

    /// The main shard's bytes: resident plus routed.
    pub fn primary_bytes(&self) -> u64 {
        self.resident_bytes + self.routed_bytes
    }
}

fn item(t: &TensorRow, shard: u32, class: LoadClass) -> LoadItem {
    LoadItem { name: t.name.clone(), shard, bytes: t.bytes(), class }
}

// ----------------------------------------------------------------------------------------------------- fit math

/// One GiB.
pub const GIB: u64 = 1 << 30;
/// The discrete GPUs the family is sized for, in GiB of device memory.
pub const DISCRETE_GPU_GIB: [u64; 6] = [12, 16, 24, 32, 48, 96];
/// The GB10 (DGX Spark) unified memory, in GiB. The planner is given the runtime's `MemAvailable`, which is less than this.
pub const GB10_UNIFIED_GIB: u64 = 128;

/// A memory the family is planned against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A discrete GPU of this many GiB.
    Discrete(u64),
    /// The GB10's unified memory: this many GiB are what the host reports as available.
    Gb10Unified(u64),
}

impl Target {
    pub fn bytes(self) -> u64 {
        match self {
            Target::Discrete(g) | Target::Gb10Unified(g) => g * GIB,
        }
    }

    pub fn name(self) -> String {
        match self {
            Target::Discrete(g) => format!("discrete {g} GiB"),
            Target::Gb10Unified(g) => format!("GB10 unified {g} GiB"),
        }
    }
}

/// Every target of the fit table, in order: the discrete GPUs, then the GB10 at its nominal 128 GiB.
pub fn targets() -> Vec<Target> {
    DISCRETE_GPU_GIB.iter().map(|&g| Target::Discrete(g)).chain([Target::Gb10Unified(GB10_UNIFIED_GIB)]).collect()
}

/// One target's plan: what the resident weights leave, and the engine's plan on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fit {
    pub target: Target,
    pub weights: u64,
    /// `target - weights`, or `None` when the weights do not fit at all.
    pub free_after_weights: Option<u64>,
    pub plan: Result<MemoryPlan, String>,
}

/// Plan the family on `target` with `weights` resident (the pack's own bytes, [`LoadPlan::primary_bytes`] plus the sidecar when
/// drafting). `floor` is kept free for the OS, the driver and the page cache. `vision` reserves the tower's scratch and features
/// for `slots` concurrent images; `None` reserves nothing.
pub fn fit(
    profile: &MemoryProfile,
    target: Target,
    weights: u64,
    floor: u64,
    slots: usize,
    context: u64,
    vision: Option<VisionOptions>,
) -> Fit {
    let free_after_weights = target.bytes().checked_sub(weights);
    let plan = match free_after_weights {
        None => Err(format!("the weights ({weights} B) do not fit {} ({} B)", target.name(), target.bytes())),
        Some(free) => {
            let vision_reserve = match vision {
                None => Ok(0),
                Some(v) => {
                    profile.vision_reserve_bytes(ENCODERS_IN_FLIGHT, v.concurrent_images(slots)).map_err(|e| e.to_string())
                }
            };
            vision_reserve.and_then(|vr| plan_memory(profile, free, floor, slots, context, vr).map_err(|e| e.to_string()))
        }
    };
    Fit { target, weights, free_after_weights, plan }
}

/// [`fit`] on every target of [`targets`].
pub fn fit_table(
    profile: &MemoryProfile,
    weights: u64,
    floor: u64,
    slots: usize,
    context: u64,
    vision: Option<VisionOptions>,
) -> Vec<Fit> {
    targets().into_iter().map(|t| fit(profile, t, weights, floor, slots, context, vision)).collect()
}

/// The KV dtype the family plans with by default (BF16, the largest, so the fit is an upper bound).
pub fn default_kv_dtype() -> KvDtype {
    KvDtype::Bf16
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::real;
    use super::super::inventory::tests::{synthetic_main, synthetic_sidecar};
    use super::super::inventory::{main_tensor_count, SidecarMode};
    use super::super::memory::{memory_profile, KvDtype};
    use super::*;
    use crate::memory::MemoryOptions;

    #[test]
    fn the_schedule_is_six_prelude_passes_then_the_core_three_times_then_the_coda() {
        let c = real();
        let ps = passes(&c);
        assert_eq!(ps.len(), 48);
        assert!(ps.iter().enumerate().all(|(i, p)| p.index == i));
        assert!(ps[..6].iter().all(|p| p.segment == Segment::Prelude));
        assert_eq!(ps[..6].iter().map(|p| p.physical).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
        for pass in 0..3 {
            let core = &ps[6 + 12 * pass..6 + 12 * (pass + 1)];
            assert_eq!(core.iter().map(|p| p.physical).collect::<Vec<_>>(), (6..18).collect::<Vec<_>>());
            assert!(core.iter().all(|p| p.segment == Segment::Core { pass }));
        }
        assert!(ps[42..].iter().all(|p| p.segment == Segment::Coda));
        assert_eq!(ps[42..].iter().map(|p| p.physical).collect::<Vec<_>>(), (18..24).collect::<Vec<_>>());
    }

    #[test]
    fn eight_passes_are_full_attention_at_layers_5_11_17_23_and_forty_are_sliding() {
        let c = real();
        let ps = passes(&c);
        let full: Vec<usize> = ps.iter().filter(|p| p.attention == Attention::Full).map(|p| p.physical).collect();
        assert_eq!(full, vec![5, 11, 17, 11, 17, 11, 17, 23], "each core pass runs L11 then L17");
        let mut sorted = full.clone();
        sorted.sort();
        assert_eq!(sorted, vec![5, 11, 11, 11, 17, 17, 17, 23], "three passes each of L11 and L17");
        assert_eq!(ps.iter().filter(|p| p.attention == Attention::SlidingWindow).count(), 40);
        assert!(ps.iter().filter(|p| p.attention == Attention::Full).all(|p| mixer_of(p) == Some(Mixer::Gqa)));
        assert!(ps.iter().filter(|p| p.attention == Attention::SlidingWindow).all(|p| mixer_of(p).is_none()));
    }

    #[test]
    fn the_vision_spec_names_the_tower_and_its_position_table_cap() {
        let c = real();
        let v = vision_spec(&c);
        assert_eq!(
            (v.tower, v.patch_size, v.merge_size, v.temporal_patch_size, v.out_hidden),
            ("vision_inkling2", 20, 2, 2, 2304)
        );
        assert_eq!((v.image_token_id, v.max_image_tokens), (200_054, 256));
        assert_eq!(native_image_tokens(&c), 256);
    }

    #[test]
    fn every_required_component_is_built() {
        let missing = crate::family::missing_components(&REQUIRED_COMPONENTS);
        assert!(missing.is_empty(), "all inkling2_loop components are built: {missing:?}");
        assert_eq!(CHAT_FORMAT, "inkling2");
        assert_eq!(DRAFTERS, ["mtp", "copy"]);
    }

    #[test]
    fn the_load_plan_is_the_pack_by_class() {
        let c = real();
        let main = synthetic_main(&c, 12);
        let side = synthetic_sidecar(&c, SidecarMode::Exl3, 8);
        let lp = LoadPlan::new(std::slice::from_ref(&main), Some(&side));
        assert_eq!(lp.items.len(), main.tensors.len() + side.tensors.len());
        assert_eq!(main_tensor_count(&c), 38_787);
        assert_eq!(lp.items.iter().filter(|i| i.class == LoadClass::RoutedExpert).count(), 9216 * 4);
        assert_eq!(lp.primary_bytes(), main.tensors.iter().map(|t| t.bytes()).sum::<u64>());
        assert_eq!(lp.resident_bytes + lp.routed_bytes, lp.primary_bytes());
        assert_eq!(lp.sidecar_bytes, side.tensors.iter().map(|t| t.bytes()).sum::<u64>());
        assert!(lp.items.iter().filter(|i| i.class == LoadClass::Sidecar).all(|i| i.shard == 1));
        let alone = LoadPlan::new(std::slice::from_ref(&main), None);
        assert_eq!(alone.sidecar_bytes, 0);
    }

    #[test]
    fn targets_are_the_six_discrete_gpus_and_the_gb10() {
        let t = targets();
        assert_eq!(t.len(), 7);
        assert_eq!(t[0], Target::Discrete(12));
        assert_eq!(t[5], Target::Discrete(96));
        assert_eq!(t[6], Target::Gb10Unified(128));
        assert_eq!(Target::Discrete(12).bytes(), 12 * GIB);
    }

    #[test]
    fn the_weights_that_do_not_fit_a_device_are_refused_before_the_engine_plan() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &MemoryOptions::serving_defaults()).unwrap();
        // a 20 GiB pack does not fit a 12 GiB or a 16 GiB card
        let w = 20 * GIB;
        for dev in [Target::Discrete(12), Target::Discrete(16)] {
            let f = fit(&p, dev, w, GIB, 1, 262_144, None);
            assert_eq!(f.free_after_weights, None);
            assert!(f.plan.unwrap_err().contains("do not fit"), "{dev:?}");
        }
    }

    #[test]
    fn a_bigger_device_holds_at_least_as_many_tokens_and_the_96_gib_card_holds_the_full_context() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &MemoryOptions::serving_defaults()).unwrap();
        let w = 20 * GIB;
        let table = fit_table(&p, w, GIB, 1, 262_144, None);
        let tokens: Vec<Option<u64>> = table.iter().map(|f| f.plan.as_ref().ok().map(|m| m.kv_tokens)).collect();
        // the table is in device order; every plan that fits holds at least as many tokens as the one before it
        let fitted: Vec<u64> = tokens.iter().flatten().copied().collect();
        assert!(fitted.windows(2).all(|w| w[0] <= w[1]), "{tokens:?}");
        let card96 = table.iter().find(|f| f.target == Target::Discrete(96)).unwrap();
        let plan = card96.plan.as_ref().unwrap();
        assert!(plan.kv_tokens >= 262_144, "the 262,144-token context fits 96 GiB: {}", plan.kv_tokens);
        // the plan never asks for more than the device left after the weights and the floor
        assert!(plan.planned_bytes(1) <= 96 * GIB - w - GIB, "{} vs {}", plan.planned_bytes(1), 96 * GIB - w - GIB);
    }

    #[test]
    fn the_gb10_plans_from_its_available_memory_not_its_nominal_capacity() {
        let c = real();
        let p = memory_profile(&c, KvDtype::Bf16, &MemoryOptions::serving_defaults()).unwrap();
        let spark = fit(&p, Target::Gb10Unified(128), 20 * GIB, 2 * GIB, 1, 262_144, None);
        let plan = spark.plan.unwrap();
        assert!(plan.kv_tokens >= 262_144);
        // the same pack on a host with 10 GiB available does not fit
        let tight = fit(&p, Target::Gb10Unified(10), 20 * GIB, 2 * GIB, 1, 262_144, None);
        assert!(tight.plan.is_err());
    }

    #[test]
    fn the_vision_reserve_takes_its_share_of_the_plan() {
        let c = real();
        let text = memory_profile(&c, KvDtype::Bf16, &MemoryOptions::serving_defaults()).unwrap();
        let with = MemoryOptions {
            vision: Some(VisionOptions { max_image_tokens: 256, max_images_per_request: 4 }),
            ..MemoryOptions::serving_defaults()
        };
        let vis = memory_profile(&c, KvDtype::Bf16, &with).unwrap();
        let w = 20 * GIB;
        let a = fit(&text, Target::Discrete(96), w, GIB, 1, 262_144, None).plan.unwrap();
        let b = fit(
            &vis,
            Target::Discrete(96),
            w,
            GIB,
            1,
            262_144,
            Some(VisionOptions { max_image_tokens: 256, max_images_per_request: 4 }),
        )
        .plan
        .unwrap();
        assert!(b.vision_reserve_bytes > 0 && b.vision_reserve_bytes > a.vision_reserve_bytes);
        assert!(b.kv_tokens <= a.kv_tokens);
    }
}
