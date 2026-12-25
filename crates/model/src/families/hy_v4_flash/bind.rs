//! Bind a validated configuration and inventory into weights plus an actual-byte plan.

use super::config::HyV4FlashConfig;
use super::inventory::PackInventory;
use super::plan::LoadPlan;
use super::weights::HyV4FlashWeights;

#[derive(Clone, Debug)]
pub struct BoundPack {
    pub weights: HyV4FlashWeights,
    pub plan: LoadPlan,
}

pub fn bind(config: HyV4FlashConfig, inventory: PackInventory, bind_scratch_bytes: u64) -> Result<BoundPack, String> {
    let plan = LoadPlan::new(&config, &inventory, bind_scratch_bytes)?;
    Ok(BoundPack { weights: HyV4FlashWeights::new(config, inventory), plan })
}
