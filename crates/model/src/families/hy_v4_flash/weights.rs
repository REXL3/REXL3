//! Typed access to the validated pack inventory.

use super::config::HyV4FlashConfig;
use super::inventory::{PackInventory, TensorInfo};

#[derive(Clone, Debug)]
pub struct NamedTensor<'a> {
    pub name: String,
    pub info: &'a TensorInfo,
}

#[derive(Clone, Debug)]
pub struct HyV4FlashWeights {
    pub config: HyV4FlashConfig,
    pub inventory: PackInventory,
}

impl HyV4FlashWeights {
    pub fn new(config: HyV4FlashConfig, inventory: PackInventory) -> Self {
        Self { config, inventory }
    }

    /// The indivisible 12-tensor routed-expert shard unit, in converter order.
    pub fn expert_unit(&self, layer: usize, expert: usize) -> Result<Vec<NamedTensor<'_>>, String> {
        if layer == 0 || layer >= self.config.layers || expert >= self.config.moe.experts {
            return Err(format!("expert {expert} of layer {layer} is outside the routed trunk"));
        }
        let mut out = Vec::with_capacity(12);
        let mut shard = None;
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            for part in ["trellis", "suh", "svh", "mul1"] {
                let name = format!("model.layers.{layer}.mlp.experts.{expert}.{projection}.{part}");
                let info = self.inventory.primary.get(&name).ok_or_else(|| format!("{name}: missing expert-unit tensor"))?;
                if shard.replace(info.shard).is_some_and(|s| s != info.shard) {
                    return Err(format!("expert {expert} of layer {layer} crosses shards"));
                }
                out.push(NamedTensor { name, info });
            }
        }
        Ok(out)
    }
}
