//! LFM3-1.7B / LFM3-VL-2B's plan: the facts the family's probe hands the
//! engine — the chat format, the drafters it offers, the components it still
//! needs and the vision specification — plus the load classes of a validated
//! pack.
//!
//! The text trunk is a hybrid of 13 short-convolution layers, 6 full-attention
//! layers (`2, 6, 10, 14, 18, 22`) and 5 sliding-window attention layers
//! (`4, 8, 12, 16, 20`). The VL checkpoint wraps the same trunk with a 14-layer
//! vision tower and a two-layer projector (`model.vision_tower.*`,
//! `model.multi_modal_projector.*`).

use super::config::Lfm3Config;
use super::inventory::ShardRows;
use crate::family::VisionSpec;

/// The chat format's id (`formats::lfm3`).
pub const CHAT_FORMAT: &str = "lfm3";
/// The vision tower's name (`VISION_TOWER`); built as `"vision_lfm3"` when the tower lands.
pub const VISION_TOWER: &str = "vision_lfm3";
/// The DFlash2 drafters this family runs: the shared DFlash2 draft (`LFM3-*-DFlash2`) and the copy drafter.
pub const DRAFTERS: [&str; 2] = ["dflash2", "copy"];
/// Components every LFM3 trunk needs.
pub const REQUIRED_COMPONENTS: [&str; 5] = ["exl3_linear", "lfm3_forward", "lfm3_conv7", "lfm3_gqa_gated", "lfm3_tree_verify"];
/// Extra component the VL checkpoint needs.
pub const REQUIRED_COMPONENTS_VL: [&str; 6] =
    ["exl3_linear", "lfm3_forward", "lfm3_conv7", "lfm3_gqa_gated", "lfm3_tree_verify", "vision_lfm3"];
/// The vision placeholder token id (`<|image|>`).
pub const IMAGE_TOKEN_ID: u32 = super::config::IMAGE_TOKEN_ID;
/// The video placeholder token id (`<|video|>`).
pub const VIDEO_TOKEN_ID: u32 = super::config::VIDEO_TOKEN_ID;
/// The vision span delimiters (`<|vision_start|>`, `<|vision_end|>`).
pub const VISION_START_TOKEN_ID: u32 = super::config::VISION_START_TOKEN_ID;
pub const VISION_END_TOKEN_ID: u32 = super::config::VISION_END_TOKEN_ID;
/// The largest image the served tower accepts, in language-model tokens (`VisionOptions::SERVER_DEFAULT`).
pub const MAX_IMAGE_TOKENS: usize = crate::memory::VisionOptions::SERVER_DEFAULT.max_image_tokens;

/// The required components for `cfg`: the five trunk components, plus `vision_lfm3` for the VL checkpoint.
pub fn required_components(cfg: &Lfm3Config) -> Vec<&'static str> {
    if cfg.is_vl() {
        REQUIRED_COMPONENTS_VL.to_vec()
    } else {
        REQUIRED_COMPONENTS.to_vec()
    }
}

/// The vision spec the engine core reads: `None` for a text-only checkpoint, `Some` for LFM3-VL-2B. One language token covers a
/// `spatial_merge_size^2 = 2 x 2` block of `patch_size = 16` patches (32 x 32 pixels); two temporal frames per patch
/// (`temporal_patch_size = 2`).
pub fn vision_spec(cfg: &Lfm3Config) -> Option<VisionSpec> {
    let v = cfg.vision.as_ref()?;
    Some(VisionSpec {
        tower: VISION_TOWER,
        patch_size: v.patch_size,
        merge_size: v.spatial_merge_size,
        temporal_patch_size: v.temporal_patch_size,
        out_hidden: cfg.hidden,
        image_token_id: cfg.image_token_id.unwrap_or(IMAGE_TOKEN_ID),
        max_image_tokens: MAX_IMAGE_TOKENS,
    })
}

// ----------------------------------------------------------------------------------------------------- load classes

/// How a tensor is loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadClass {
    /// Text trunk, attention groups, untied head: resident on device for the process.
    Resident,
    /// Vision tower and projector (VL only): resident in the vision component's own arena.
    Vision,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadItem {
    pub name: String,
    /// The main shard's index (0 for the first).
    pub shard: u32,
    pub bytes: u64,
    pub class: LoadClass,
}

/// The actual bytes of a validated pack, by load class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    pub items: Vec<LoadItem>,
    pub resident_bytes: u64,
    pub vision_bytes: u64,
}

impl LoadPlan {
    /// The plan of the validated main shards (see [`super::inventory::check_main_shards`]). Names under `model.vision_tower.`
    /// and `model.multi_modal_projector.` are [`LoadClass::Vision`]; everything else is [`LoadClass::Resident`].
    pub fn new(main: &[ShardRows]) -> Self {
        let n: usize = main.iter().map(|s| s.tensors.len()).sum();
        let mut items = Vec::with_capacity(n);
        let (mut resident_bytes, mut vision_bytes) = (0u64, 0u64);
        for (si, shard) in main.iter().enumerate() {
            for t in &shard.tensors {
                let class = if t.name.starts_with("model.vision_tower.") || t.name.starts_with("model.multi_modal_projector.") {
                    LoadClass::Vision
                } else {
                    LoadClass::Resident
                };
                match class {
                    LoadClass::Vision => vision_bytes += t.bytes(),
                    LoadClass::Resident => resident_bytes += t.bytes(),
                }
                items.push(LoadItem { name: t.name.clone(), shard: si as u32, bytes: t.bytes(), class });
            }
        }
        Self { items, resident_bytes, vision_bytes }
    }

    /// All pack payload bytes: resident plus vision.
    pub fn primary_bytes(&self) -> u64 {
        self.resident_bytes + self.vision_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{real, real_vl};
    use super::super::inventory::tests::synthetic_main;
    use super::*;

    #[test]
    fn the_plan_constants_are_the_family_contract() {
        assert_eq!(CHAT_FORMAT, "lfm3");
        assert_eq!(DRAFTERS, ["dflash2", "copy"]);
        assert_eq!(VISION_TOWER, "vision_lfm3");
        assert_eq!(MAX_IMAGE_TOKENS, 4096);
        assert_eq!(IMAGE_TOKEN_ID, 125_030);
        assert_eq!(VIDEO_TOKEN_ID, 125_029);
        assert_eq!((VISION_START_TOKEN_ID, VISION_END_TOKEN_ID), (125_009, 125_010));
    }

    #[test]
    fn the_required_components_are_five_for_text_and_six_with_vision_for_vl() {
        let c = real();
        assert_eq!(required_components(&c), REQUIRED_COMPONENTS.to_vec());
        assert_eq!(required_components(&c).len(), 5);
        assert_eq!(
            required_components(&c),
            vec!["exl3_linear", "lfm3_forward", "lfm3_conv7", "lfm3_gqa_gated", "lfm3_tree_verify"]
        );
        let v = real_vl();
        assert_eq!(required_components(&v), REQUIRED_COMPONENTS_VL.to_vec());
        assert_eq!(required_components(&v).len(), 6);
        assert!(required_components(&v).contains(&"vision_lfm3"));
        assert!(!required_components(&c).contains(&"vision_lfm3"));
    }

    #[test]
    fn the_vision_spec_is_absent_for_text_and_pinned_for_vl() {
        assert_eq!(vision_spec(&real()), None);
        let s = vision_spec(&real_vl()).expect("the VL config has a vision spec");
        assert_eq!(s.tower, "vision_lfm3");
        assert_eq!(s.patch_size, 16);
        assert_eq!(s.merge_size, 2);
        assert_eq!(s.temporal_patch_size, 2);
        assert_eq!(s.out_hidden, 2048);
        assert_eq!(s.image_token_id, 125_030);
        assert_eq!(s.max_image_tokens, 4096);
        // the config's convenience method delegates to the same spec
        assert_eq!(real_vl().vision_spec(), Some(s));
        assert_eq!(real().vision_spec(), None);
    }

    #[test]
    fn the_load_plan_splits_resident_text_from_vision_tensors() {
        let c = real();
        let main = synthetic_main(&c, 16);
        let lp = LoadPlan::new(std::slice::from_ref(&main));
        assert_eq!(lp.items.len(), 716);
        assert_eq!(lp.vision_bytes, 0);
        assert_eq!(lp.resident_bytes, lp.primary_bytes());
        assert!(lp.items.iter().all(|i| i.class == LoadClass::Resident));

        let v = real_vl();
        let main = synthetic_main(&v, 16);
        let lp = LoadPlan::new(std::slice::from_ref(&main));
        assert_eq!(lp.items.len(), 854);
        assert_eq!(lp.items.iter().filter(|i| i.class == LoadClass::Vision).count(), 138);
        assert_eq!(lp.vision_bytes, 378_760_704);
        // the pack's payload at K=8 is the documented census
        assert_eq!(lp.primary_bytes(), 2_634_872_380);
        let text_only = LoadPlan::new(std::slice::from_ref(&synthetic_main(&real(), 16)));
        assert_eq!(text_only.primary_bytes(), 2_256_111_676);
    }
}
