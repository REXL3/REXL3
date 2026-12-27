//! Tensor + Expert Parallelism (TP+EP) for Tencent HY4.1-Flash (`R in {1, 2, 4}`).
//!
//! Shards across `R` ranks:
//! - SWA MLA heads (`64 / R` -> `32` at R=2, `16` at R=4): `q_b`, `linear_gate`, `uk`, `uvt`, `sinks`, row-parallel `o_proj`.
//! - Sparse MLA heads (`32 / R` -> `16` at R=2, `8` at R=4): `q_b`, `linear_gate`, `uk`, `uvt`, `sinks`, row-parallel `o_proj`.
//! - Layer-0 Dense MLP (`13824 / R` -> `6912` at R=2, `3456` at R=4): col-parallel `gate`/`up`, row-parallel `down`.
//! - Routed MoE experts (`512 / R` -> `256` at R=2, `128` at R=4): EP-sharded `B300Fp8Moe` (only local shard loaded/repacked).
//!
//! Replicated on every rank (zero collectives):
//! - `q_a`, `kv_a`, `kv_write`, latent KV cache, `indexer`, `iHC`, `router`, `shared_experts` (overlapped on `stream_aux`),
//!   `latent_down`, `latent_up`, `engram` (GPU-resident), `embed`, `lm_head`, and `dfly` (runs solo on rank 0).
//!
//! Collectives: 2 tiny f32->f16 AllReduces per layer (`rows * 3072` after `o_proj` + `rows * 1536` after routed MoE),
//! using single-kernel NVLink P2P (`TpP2p`) for decode/verify windows (`count <= 65536`) and `NcclTp` for large prefills.

use super::config::HyV4FlashConfig;
use crate::error::ModelError;
use crate::serve::ServeOptions;
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_cuda::tp_p2p::TpP2p;
use std::ops::Range;
use std::sync::Arc;

pub use crate::families::nemotron_h_omni::tp::{TpComm, TpTopology};

/// Per-rank shard table for HY4.1-Flash TP+EP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4ShardTable {
    pub topo: TpTopology,
    pub swa_heads: Range<usize>,
    pub sparse_heads: Range<usize>,
    pub dense_inter: Range<usize>,
    pub moe_inter: Range<usize>,
    pub experts: Range<usize>,
}

impl Hy4ShardTable {
    pub fn for_config(topo: TpTopology, cfg: &HyV4FlashConfig) -> Result<Self, String> {
        let r = topo.ranks;
        if !matches!(r, 1 | 2 | 4) {
            return Err(format!("hy_v4_flash TP supports 1, 2, or 4 ranks, got {r}"));
        }
        if topo.rank >= r {
            return Err(format!("hy_v4_flash TP rank {} out of range for {r} ranks", topo.rank));
        }
        if r > 1 && !gb_cuda::b300_fp8::enabled() {
            return Err("hy_v4_flash multi-GPU TP+EP requires B300 native FP8 (REXL3_B300_FP8=1/auto on discrete sm_10x)".into());
        }
        if cfg.swa_heads % r != 0 || (cfg.swa_heads / r) % 16 != 0 {
            return Err(format!(
                "hy_v4_flash SWA heads {} do not divide cleanly into 16-head groups across {r} ranks",
                cfg.swa_heads
            ));
        }
        if cfg.heads % r != 0 || (cfg.heads / r) % 8 != 0 {
            return Err(format!(
                "hy_v4_flash sparse heads {} do not divide cleanly into 8-head groups across {r} ranks",
                cfg.heads
            ));
        }
        if cfg.dense_intermediate % (r * 128) != 0 {
            return Err(format!(
                "hy_v4_flash dense intermediate {} does not divide by {} ({r} x 128)",
                cfg.dense_intermediate,
                r * 128
            ));
        }
        if cfg.moe.intermediate % (r * 128) != 0 {
            return Err(format!(
                "hy_v4_flash routed MoE intermediate {} does not divide by {} ({r} x 128)",
                cfg.moe.intermediate,
                r * 128
            ));
        }
        let split = |total: usize| -> Range<usize> {
            let per = total / r;
            (topo.rank * per)..((topo.rank + 1) * per)
        };
        Ok(Self {
            topo,
            swa_heads: split(cfg.swa_heads),
            sparse_heads: split(cfg.heads),
            dense_inter: split(cfg.dense_intermediate),
            moe_inter: split(cfg.moe.intermediate),
            experts: 0..cfg.moe.experts,
        })
    }

    pub fn is_sharded(&self) -> bool {
        self.topo.ranks > 1
    }

    pub fn head_range(&self, sparse: bool) -> Range<usize> {
        if sparse {
            self.sparse_heads.clone()
        } else {
            self.swa_heads.clone()
        }
    }
}

/// Validates group-boot options before listener/connect setup.
pub fn check_tp_plain(o: &ServeOptions) -> Result<(), ModelError> {
    let Some(tp) = o.tp.as_ref().filter(|t| t.is_group()) else {
        return Ok(());
    };
    if !matches!(tp.ranks, 2 | 4) {
        return Err(ModelError::Config(format!("hy_v4_flash tensor parallelism supports --tp-ranks 2 or 4, got {}", tp.ranks)));
    }
    if o.vision.is_some() {
        return Err(ModelError::Config("hy_v4_flash multi-GPU TP does not yet support vision serves".into()));
    }
    Ok(())
}

/// Combined collective handle: single-kernel NVLink P2P (`TpP2p`) for small decode/verify windows + `NcclTp` fallback.
pub struct Hy4TpComm {
    nccl: Arc<dyn TpComm>,
    p2p: Option<TpP2p>,
}

impl Hy4TpComm {
    pub fn new(nccl: Arc<dyn TpComm>, p2p: Option<TpP2p>) -> Self {
        Self { nccl, p2p }
    }

    pub fn topology(&self) -> TpTopology {
        self.nccl.topology()
    }

    pub fn has_p2p(&self) -> bool {
        self.p2p.is_some()
    }

    /// In-place f32 AllReduce sum over `count` elements at byte offset `off_bytes`.
    pub fn allreduce_sum_f32(&self, buf: &mut DevBuf, off_bytes: usize, count: usize, st: &Stream) -> Result<(), CudaError> {
        if let Some(p2p) = &self.p2p {
            if p2p.can_handle_f32(buf, off_bytes, count) {
                return p2p.allreduce_sum_f32(buf, off_bytes, count, st);
            }
        }
        self.nccl.allreduce_sum_f32(buf, off_bytes, count, st)
    }

    /// Fused f32 AllReduce sum + cast to f16 (`out_f16`): 1 single NVLink P2P kernel for decode/verify,
    /// or NCCL AllReduce + `cast_f32_f16` for large prefill chunks / multi-node.
    pub fn allreduce_sum_f32_to_f16(
        &self,
        in_f32: &mut DevBuf,
        out_f16: &mut DevBuf,
        count: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if let Some(p2p) = &self.p2p {
            if p2p.can_handle_f32_to_f16(in_f32, out_f16, count) {
                return p2p.allreduce_sum_f32_to_f16(in_f32, out_f16, count, st);
            }
        }
        self.nccl.allreduce_sum_f32(in_f32, 0, count, st)?;
        unsafe { gb_cuda::hy_v4_flash::cast_f32_f16(in_f32.ptr().cast(), out_f16.ptr().cast(), count, st) }
    }

    pub fn abort(&self) {
        self.nccl.abort();
    }

    pub fn async_error(&self) -> Option<String> {
        self.nccl.async_error()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> HyV4FlashConfig {
        HyV4FlashConfig::from_json(&serde_json::from_str(include_str!("testdata/config.json")).unwrap()).unwrap()
    }

    #[test]
    fn shard_table_single_rank_is_full_range() {
        let cfg = config();
        let st = Hy4ShardTable::for_config(TpTopology { rank: 0, ranks: 1 }, &cfg).unwrap();
        assert!(!st.is_sharded());
        assert_eq!(st.swa_heads, 0..cfg.swa_heads);
        assert_eq!(st.sparse_heads, 0..cfg.heads);
        assert_eq!(st.dense_inter, 0..cfg.dense_intermediate);
        assert_eq!(st.moe_inter, 0..cfg.moe.intermediate);
        assert_eq!(st.experts, 0..cfg.moe.experts);
    }

    #[test]
    fn shard_table_tp2_and_tp4_partition_cleanly() {
        if !gb_cuda::b300_fp8::enabled() {
            return;
        }
        let cfg = config();
        for ranks in [2usize, 4usize] {
            let mut swa = 0usize;
            let mut sp = 0usize;
            let mut dn = 0usize;
            let mut mi = 0usize;
            for rank in 0..ranks {
                let st = Hy4ShardTable::for_config(TpTopology { rank, ranks }, &cfg).unwrap();
                assert!(st.is_sharded());
                assert_eq!(st.swa_heads.start, swa);
                swa = st.swa_heads.end;
                assert_eq!(st.sparse_heads.start, sp);
                sp = st.sparse_heads.end;
                assert_eq!(st.dense_inter.start, dn);
                dn = st.dense_inter.end;
                assert_eq!(st.moe_inter.start, mi);
                mi = st.moe_inter.end;
                assert_eq!(st.experts, 0..cfg.moe.experts);
            }
            assert_eq!(swa, cfg.swa_heads);
            assert_eq!(sp, cfg.heads);
            assert_eq!(dn, cfg.dense_intermediate);
            assert_eq!(mi, cfg.moe.intermediate);
        }
    }

    #[test]
    fn shard_table_rejects_unsupported_rank_counts() {
        let cfg = config();
        assert!(Hy4ShardTable::for_config(TpTopology { rank: 0, ranks: 3 }, &cfg).is_err());
        assert!(Hy4ShardTable::for_config(TpTopology { rank: 0, ranks: 8 }, &cfg).is_err());
        assert!(Hy4ShardTable::for_config(TpTopology { rank: 4, ranks: 4 }, &cfg).is_err());
    }
}
