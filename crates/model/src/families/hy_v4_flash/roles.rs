//! What each tensor of a Hy4 flash checkpoint is to the engine and to a quantizer, and what the engine can run today: the
//! one place a tool outside this crate reads the family's capabilities from.
//!
//! A [`Role`] says how a tensor may be stored in a pack. [`capability`] says which of those storage forms the engine has
//! kernels for. While the family's kernels are not built the answer is "none", and a quantizer that asks must be told so
//! rather than be handed a guess.

/// How a tensor of the checkpoint may be stored in a pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// Routed experts stacked along the first dimension (`[experts, out, in]`). Each expert's gate, up and down matrix is a
    /// linear of its own and is quantized on its own.
    ExpertStack,
    /// A linear whose two dimensions are multiples of 128, the tile grid of the shared EXL3 kernels.
    Linear,
    /// A linear with a dimension that is not a multiple of 128 (`kv_a_proj_with_mqa`, 576 wide): stored padded to the grid or
    /// kept as it is.
    LinearOddWidth,
    /// Kept in the stored dtype: norms, biases, routers, the fp32 hyper-connection and pooling tensors, sinks, token maps.
    Kept,
    /// The token embedding.
    Embedding,
    /// The output head, which the reference evaluates in fp32.
    Head,
    /// An Engram table: rows read by hashed index, never multiplied as a matrix. Its pack form is its own row format.
    EngramTable,
    /// A tensor of the drafter. Kept as stored until the drafter is built.
    Drafter,
    /// A tensor of the vision tower or its projector. Kept as stored until the tower is built.
    Vision,
}

impl Role {
    /// Every role, in a fixed order.
    pub const ALL: [Role; 9] = [
        Role::ExpertStack,
        Role::Linear,
        Role::LinearOddWidth,
        Role::Kept,
        Role::Embedding,
        Role::Head,
        Role::EngramTable,
        Role::Drafter,
        Role::Vision,
    ];

    /// A stable name for reports and for tools that read the capability description.
    pub fn name(self) -> &'static str {
        match self {
            Role::ExpertStack => "expert_stack",
            Role::Linear => "linear",
            Role::LinearOddWidth => "linear_odd_width",
            Role::Kept => "kept",
            Role::Embedding => "embedding",
            Role::Head => "head",
            Role::EngramTable => "engram_table",
            Role::Drafter => "drafter",
            Role::Vision => "vision",
        }
    }

    /// Whether the role's tensors are candidates for EXL3 quantization at all (the grid fits, and the tensor is a matrix that
    /// is multiplied). Whether the engine can decode a given width is [`Capability::exl3_bits`].
    pub fn exl3_candidate(self) -> bool {
        matches!(self, Role::ExpertStack | Role::Linear)
    }
}

/// What the engine runs for this family today.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    /// EXL3 widths, in bits per weight, the family's kernels decode for a role. Empty: no kernel is built for the role.
    pub exl3_bits: &'static [(Role, &'static [u8])],
    /// Roles the engine can serve in the checkpoint's own dtype.
    pub kept_precision: &'static [Role],
    /// Whether an Engram table format is defined and readable.
    pub engram_table_format: bool,
}

/// The capability description. Nothing is built yet: every list is empty, and the lists grow in the changes that land each
/// kernel with its tests.
pub fn capability() -> Capability {
    Capability { exl3_bits: &[], kept_precision: &[], engram_table_format: false }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_names_are_distinct_and_only_grid_matrices_are_exl3_candidates() {
        let mut names: Vec<&str> = Role::ALL.iter().map(|r| r.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Role::ALL.len());
        let candidates: Vec<Role> = Role::ALL.into_iter().filter(|r| r.exl3_candidate()).collect();
        assert_eq!(candidates, [Role::ExpertStack, Role::Linear]);
    }

    #[test]
    fn nothing_is_claimed_before_it_is_built() {
        let c = capability();
        assert!(c.exl3_bits.is_empty() && c.kept_precision.is_empty() && !c.engram_table_format);
    }
}
