//! The sizes of the NemoChonk models whose kernels are compiled. A wrapper of this family takes a [`Geom`] (or, for a rank's
//! slice, a head count), picks the instantiation compiled for it and refuses any other by name; nothing here is a runtime
//! loop bound.

/// The widths that differ between the family's models. Everything else (3 streams, key 128, value 64, 3 updates a token, 4
/// conv taps, attention heads of 256, indexer heads of 128, 512 experts with 10 picked) is the same in each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geom {
    /// Width of a residual stream.
    pub dim: usize,
    /// Gated DeltaProduct heads.
    pub gdp_heads: usize,
    /// Query heads of the sparse attention.
    pub attn_heads: usize,
    /// Latent width of the routed experts.
    pub latent: usize,
    /// Hidden width of a routed expert, and of one shared expert.
    pub expert_hidden: usize,
    /// Hidden width of the dense feed-forward.
    pub dense_hidden: usize,
    /// Heads of the sparse attention's token indexer.
    pub index_heads: usize,
}

impl Geom {
    /// NemoChonk-Nano-95B-A7B.
    pub const NANO: Geom =
        Geom { dim: 3072, gdp_heads: 24, attn_heads: 16, latent: 768, expert_hidden: 4096, dense_hidden: 12288, index_heads: 4 };
    /// NemoChonk-Flash-422B.
    pub const FLASH: Geom =
        Geom { dim: 5632, gdp_heads: 40, attn_heads: 32, latent: 1536, expert_hidden: 7168, dense_hidden: 22528, index_heads: 8 };
}

/// Refuses a size no kernel is compiled for, by name.
pub(crate) fn refuse<T>(kernel: &str, what: &str, got: usize, built: &[usize]) -> Result<T, crate::rt::CudaError> {
    eprintln!("{kernel}: refused: no kernel is compiled for {what} {got} (built: {built:?})");
    Err(crate::rt::CudaError(1))
}

/// [`refuse`] unless `got` is one of `built`.
pub(crate) fn check(kernel: &str, what: &str, got: usize, built: &[usize]) -> Result<(), crate::rt::CudaError> {
    if built.contains(&got) {
        return Ok(());
    }
    refuse(kernel, what, got, built)
}
