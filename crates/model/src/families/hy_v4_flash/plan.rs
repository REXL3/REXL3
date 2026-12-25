//! Actual-byte load planning: resident, whole-expert, and NVMe-only classes.

use super::config::HyV4FlashConfig;
use super::inventory::{Expected, PackInventory, SIDECAR_TENSORS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadClass {
    Resident,
    RoutedExpert,
    EngramSidecar,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadItem {
    pub name: String,
    pub shard: u32,
    pub bytes: u64,
    pub class: LoadClass,
}

#[derive(Clone, Debug)]
pub struct LoadPlan {
    pub items: Vec<LoadItem>,
    pub primary_bytes: u64,
    pub resident_bytes: u64,
    pub routed_bytes: u64,
    pub engram_sidecar_bytes: u64,
    pub bind_scratch_bytes: u64,
}

impl LoadPlan {
    pub fn new(config: &HyV4FlashConfig, inventory: &PackInventory, bind_scratch_bytes: u64) -> Result<Self, String> {
        let want_primary = Expected::expected_exl3_primary_count(config);
        if inventory.primary.len() != want_primary || inventory.sidecar.len() != SIDECAR_TENSORS {
            return Err(format!(
                "HY4-Flash load plan requires {want_primary} primary + {SIDECAR_TENSORS} sidecar tensors, got {} + {}",
                inventory.primary.len(),
                inventory.sidecar.len()
            ));
        }
        let mut items = Vec::with_capacity(inventory.primary.len() + inventory.sidecar.len());
        let mut resident_bytes = 0u64;
        let mut routed_bytes = 0u64;
        for (name, tensor) in &inventory.primary {
            let class = if name.contains(".mlp.experts.") { LoadClass::RoutedExpert } else { LoadClass::Resident };
            match class {
                LoadClass::Resident => {
                    resident_bytes = resident_bytes.checked_add(tensor.bytes).ok_or("resident byte overflow")?
                }
                LoadClass::RoutedExpert => routed_bytes = routed_bytes.checked_add(tensor.bytes).ok_or("routed byte overflow")?,
                LoadClass::EngramSidecar => unreachable!(),
            }
            items.push(LoadItem { name: name.clone(), shard: tensor.shard, bytes: tensor.bytes, class });
        }
        let primary_bytes = resident_bytes.checked_add(routed_bytes).ok_or("primary byte overflow")?;
        let mut engram_sidecar_bytes = 0u64;
        for (name, tensor) in &inventory.sidecar {
            engram_sidecar_bytes = engram_sidecar_bytes.checked_add(tensor.bytes).ok_or("Engram sidecar byte overflow")?;
            items.push(LoadItem {
                name: name.clone(),
                shard: tensor.shard,
                bytes: tensor.bytes,
                class: LoadClass::EngramSidecar,
            });
        }
        Ok(Self { items, primary_bytes, resident_bytes, routed_bytes, engram_sidecar_bytes, bind_scratch_bytes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::hy_v4_flash::config::HyV4FlashConfig;
    use crate::families::hy_v4_flash::inventory::{Expected, PackInventory, ENGRAM_Q_BYTES, ENGRAM_SCALE_BYTES};
    use crate::families::hy_v4_flash::weights::HyV4FlashWeights;

    #[test]
    fn plan_uses_actual_inventory_bytes_and_keeps_engram_off_device() {
        let c = HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap();
        let expected = Expected::new(&c).unwrap();
        let inv = PackInventory::from_rows(&c, expected.primary_rows(0), expected.sidecar_rows()).unwrap();
        let weights = HyV4FlashWeights::new(c.clone(), inv.clone());
        let unit = weights.expert_unit(1, 0).unwrap();
        let names: Vec<&str> = unit.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "model.layers.1.mlp.experts.0.gate_proj.trellis",
                "model.layers.1.mlp.experts.0.gate_proj.suh",
                "model.layers.1.mlp.experts.0.gate_proj.svh",
                "model.layers.1.mlp.experts.0.gate_proj.mul1",
                "model.layers.1.mlp.experts.0.up_proj.trellis",
                "model.layers.1.mlp.experts.0.up_proj.suh",
                "model.layers.1.mlp.experts.0.up_proj.svh",
                "model.layers.1.mlp.experts.0.up_proj.mul1",
                "model.layers.1.mlp.experts.0.down_proj.trellis",
                "model.layers.1.mlp.experts.0.down_proj.suh",
                "model.layers.1.mlp.experts.0.down_proj.svh",
                "model.layers.1.mlp.experts.0.down_proj.mul1",
            ]
        );
        let plan = LoadPlan::new(&c, &inv, 987_654).unwrap();
        assert_eq!(plan.bind_scratch_bytes, 987_654);
        assert_eq!(plan.primary_bytes, inv.primary.values().map(|t| t.bytes).sum::<u64>());
        assert_eq!(plan.resident_bytes + plan.routed_bytes, plan.primary_bytes);
        assert_eq!(plan.engram_sidecar_bytes, ENGRAM_Q_BYTES + ENGRAM_SCALE_BYTES);
        assert_eq!(plan.items.iter().filter(|i| i.class == LoadClass::EngramSidecar).count(), 8);
    }
}
