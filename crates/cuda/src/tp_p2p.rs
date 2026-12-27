//! Single-node NVLink P2P 1-shot AllReduce (`csrc/tp_p2p.cu`).
//!
//! Uses `cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` exchanged once at boot via an existing [`NcclComm`].
//! Automatically returns `Ok(None)` on multi-node setups, unsupported rank counts, or when disabled via
//! `REXL3_HY4_TP_P2P=0`. Fully CUDA-Graph capturable with deterministic left-to-right IEEE `add.rn.f32`.

use crate::nccl::NcclComm;
use crate::rt::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_tp_p2p_max_floats() -> usize;
        pub fn gb_tp_p2p_alloc(out_ptr: *mut *mut c_void, out_handle_64: *mut c_void, out_bytes: *mut usize) -> i32;
        pub fn gb_tp_p2p_open_peer(handle_64: *const c_void, out_ptr: *mut *mut c_void) -> i32;
        pub fn gb_tp_p2p_close_peer(ptr: *mut c_void) -> i32;
        pub fn gb_tp_p2p_free(ptr: *mut c_void) -> i32;
        pub fn gb_tp_p2p_allreduce_sum_f32(
            peer_bases: *const *mut c_void,
            rank: i32,
            ranks: i32,
            buf: *mut c_void,
            count: i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_tp_p2p_allreduce_sum_f32_to_f16(
            peer_bases: *const *mut c_void,
            rank: i32,
            ranks: i32,
            in_f32: *const c_void,
            out_f16: *mut c_void,
            count: i64,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Whether P2P NVLink AllReduce is enabled by env (`REXL3_HY4_TP_P2P=1|0|auto`, default `auto` = on for single-node).
pub fn env_enabled() -> bool {
    !matches!(std::env::var("REXL3_HY4_TP_P2P").ok().as_deref().map(str::trim), Some("0" | "false" | "off" | "no" | "nccl"))
}

fn local_host_hash() -> u64 {
    let raw = std::fs::read_to_string("/etc/machine-id")
        .or_else(|_| std::fs::read_to_string("/proc/sys/kernel/hostname"))
        .unwrap_or_else(|_| "unknown".into());
    // FNV-1a 64-bit
    let mut h: u64 = 0xcbf29ce484222325;
    for b in raw.trim().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Active symmetric NVLink P2P AllReduce channel across `ranks` GPUs on one host.
pub struct TpP2p {
    rank: usize,
    ranks: usize,
    local_ptr: *mut c_void,
    peer_ptrs: Vec<*mut c_void>, // len == ranks; peer_ptrs[rank] == local_ptr
    max_floats: usize,
}

// SAFETY: device pointers opened via cudaIpcOpenMemHandle are valid across threads in this process for the active context.
unsafe impl Send for TpP2p {}
unsafe impl Sync for TpP2p {}

impl Drop for TpP2p {
    fn drop(&mut self) {
        #[cfg(not(gb_no_cuda))]
        unsafe {
            for (r, &p) in self.peer_ptrs.iter().enumerate() {
                if r != self.rank && !p.is_null() {
                    let _ = ffi::gb_tp_p2p_close_peer(p);
                }
            }
            if !self.local_ptr.is_null() {
                let _ = ffi::gb_tp_p2p_free(self.local_ptr);
            }
        }
    }
}

impl TpP2p {
    /// Attempt to establish direct NVLink P2P IPC mappings across all ranks of `comm`.
    /// Returns `Ok(None)` cleanly (never fails boot) if disabled, multi-node, or IPC open fails on any rank.
    pub fn try_init_over_nccl(comm: &NcclComm, st: &Stream) -> Result<Option<Self>, CudaError> {
        let ranks = comm.ranks();
        let rank = comm.rank();
        if !env_enabled() || !matches!(ranks, 2 | 4 | 8) {
            return Ok(None);
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (st, rank);
            return Ok(None);
        }
        #[cfg(not(gb_no_cuda))]
        {
            const PAYLOAD: usize = 80; // 8B host_hash + 4B ok + 4B pad + 64B cudaIpcMemHandle_t
            let mut local_ptr: *mut c_void = core::ptr::null_mut();
            let mut handle = [0u8; 64];
            let mut alloc_bytes: usize = 0;
            let alloc_rc = unsafe { ffi::gb_tp_p2p_alloc(&mut local_ptr, handle.as_mut_ptr().cast(), &mut alloc_bytes) };
            let ok_u32: u32 = if alloc_rc == 0 && !local_ptr.is_null() { 1 } else { 0 };

            let mut send_host = [0u8; PAYLOAD];
            send_host[0..8].copy_from_slice(&local_host_hash().to_le_bytes());
            send_host[8..12].copy_from_slice(&ok_u32.to_le_bytes());
            send_host[16..80].copy_from_slice(&handle);

            let mut gather_host = vec![0u8; ranks * PAYLOAD];
            gather_host[rank * PAYLOAD..(rank + 1) * PAYLOAD].copy_from_slice(&send_host);
            let mut gather_dev = DevBuf::from_slice(&gather_host)?;
            comm.allgather_bytes(&mut gather_dev, 0, PAYLOAD, st)?;
            st.sync()?;
            let recv_host: Vec<u8> = gather_dev.to_vec()?;

            let mut same_host_and_alloc = ok_u32 == 1;
            let host0 = u64::from_le_bytes(recv_host[0..8].try_into().unwrap());
            for r in 0..ranks {
                let off = r * PAYLOAD;
                let h = u64::from_le_bytes(recv_host[off..off + 8].try_into().unwrap());
                let ok = u32::from_le_bytes(recv_host[off + 8..off + 12].try_into().unwrap());
                if h != host0 || ok != 1 {
                    same_host_and_alloc = false;
                }
            }
            if !same_host_and_alloc {
                if !local_ptr.is_null() {
                    unsafe {
                        let _ = ffi::gb_tp_p2p_free(local_ptr);
                    }
                }
                return Ok(None);
            }

            let mut peer_ptrs = vec![core::ptr::null_mut(); ranks];
            peer_ptrs[rank] = local_ptr;
            let mut open_ok: u32 = 1;
            for r in 0..ranks {
                if r == rank {
                    continue;
                }
                let off = r * PAYLOAD + 16;
                let mut p: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { ffi::gb_tp_p2p_open_peer(recv_host[off..off + 64].as_ptr().cast(), &mut p) };
                if rc != 0 || p.is_null() {
                    open_ok = 0;
                    break;
                }
                peer_ptrs[r] = p;
            }

            // Confirm every rank opened all peers before any rank uses P2P or frees memory.
            let mut ok_host = vec![0u8; ranks * 4];
            ok_host[rank * 4..(rank + 1) * 4].copy_from_slice(&open_ok.to_le_bytes());
            let mut ok_dev = DevBuf::from_slice(&ok_host)?;
            comm.allgather_bytes(&mut ok_dev, 0, 4, st)?;
            st.sync()?;
            let ok_all: Vec<u8> = ok_dev.to_vec()?;
            let all_opened = (0..ranks).all(|r| u32::from_le_bytes(ok_all[r * 4..r * 4 + 4].try_into().unwrap()) == 1);

            if !all_opened {
                for (r, &p) in peer_ptrs.iter().enumerate() {
                    if r != rank && !p.is_null() {
                        unsafe {
                            let _ = ffi::gb_tp_p2p_close_peer(p);
                        }
                    }
                }
                unsafe {
                    let _ = ffi::gb_tp_p2p_free(local_ptr);
                }
                return Ok(None);
            }

            let max_floats = unsafe { ffi::gb_tp_p2p_max_floats() };
            let p2p = Self { rank, ranks, local_ptr, peer_ptrs, max_floats };

            // Prewarm both f32 and f32->f16 P2P kernels and verify bit-exactness across all ranks before capture.
            let mut test_f32 = DevBuf::from_slice(&[(rank + 1) as f32; 4])?;
            let mut test_f16 = DevBuf::zeroed(8)?;
            p2p.allreduce_sum_f32(&mut test_f32, 0, 4, st)?;
            p2p.allreduce_sum_f32_to_f16(&test_f32, &mut test_f16, 4, st)?;
            st.sync()?;
            let got: Vec<f32> = test_f32.to_vec()?;
            let want = (ranks * (ranks + 1) / 2) as f32;
            if got.iter().any(|&v| v != want) {
                eprintln!("rexl3 level=warn event=tp_p2p_selftest_failed rank={rank} got={got:?} want={want}");
                return Ok(None);
            }
            eprintln!("rexl3 event=tp_p2p_ready rank={rank} ranks={ranks} ipc_bytes={alloc_bytes} max_floats={max_floats}");
            Ok(Some(p2p))
        }
    }

    pub fn max_floats(&self) -> usize {
        self.max_floats
    }

    pub fn can_handle_f32(&self, buf: &DevBuf, off_bytes: usize, count: usize) -> bool {
        if count == 0 || count > self.max_floats || (count & 3) != 0 {
            return false;
        }
        if off_bytes + count * 4 > buf.bytes() {
            return false;
        }
        let addr = (buf.ptr() as usize).wrapping_add(off_bytes);
        (addr & 15) == 0
    }

    pub fn can_handle_f32_to_f16(&self, in_f32: &DevBuf, out_f16: &DevBuf, count: usize) -> bool {
        if count == 0 || count > self.max_floats || (count & 3) != 0 {
            return false;
        }
        if count * 4 > in_f32.bytes() || count * 2 > out_f16.bytes() {
            return false;
        }
        ((in_f32.ptr() as usize) & 15) == 0 && ((out_f16.ptr() as usize) & 7) == 0
    }

    pub fn allreduce_sum_f32(&self, buf: &mut DevBuf, off_bytes: usize, count: usize, st: &Stream) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        #[cfg(not(gb_no_cuda))]
        {
            let ptr = buf.ptr_at(off_bytes);
            let rc = unsafe {
                ffi::gb_tp_p2p_allreduce_sum_f32(
                    self.peer_ptrs.as_ptr(),
                    self.rank as i32,
                    self.ranks as i32,
                    ptr,
                    count as i64,
                    st.raw(),
                )
            };
            CudaError::check(rc)
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (buf, off_bytes, count, st);
            Err(CudaError(-1))
        }
    }

    pub fn allreduce_sum_f32_to_f16(
        &self,
        in_f32: &DevBuf,
        out_f16: &mut DevBuf,
        count: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if count == 0 {
            return Ok(());
        }
        #[cfg(not(gb_no_cuda))]
        {
            let rc = unsafe {
                ffi::gb_tp_p2p_allreduce_sum_f32_to_f16(
                    self.peer_ptrs.as_ptr(),
                    self.rank as i32,
                    self.ranks as i32,
                    in_f32.ptr(),
                    out_f16.ptr(),
                    count as i64,
                    st.raw(),
                )
            };
            CudaError::check(rc)
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (in_f32, out_f16, count, st);
            Err(CudaError(-1))
        }
    }
}
