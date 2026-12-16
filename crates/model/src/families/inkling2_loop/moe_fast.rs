//! Zero-sync decode MoE for Inkling-2-Mini (`rows` <= 8; always on, larger batches take the grouped path): the routed experts of one layer run from device-side router output with
//! no host round trip (see `gb_cuda::inkling2_moe` and `csrc/inkling2_moe.cu`).
//!
//! [`build_tables`] runs once per layer at load: it collects each expert's gate / up / down trellis and sign device addresses and
//! K2 widths into the device tables the kernel indexes by expert id. [`FastMoeScratch`] holds the per-slot activation and down
//! buffers for up to [`MAX_ROWS`] rows. [`decode_forward`] takes the normalised MLP input and the router's device output and
//! writes the routed-expert sum (bf16 `[rows, hidden]`) to `out`, with no stream synchronisation and no host copy.
//!
//! The math is the reference's: bf16 gate / up / down tensors, softcapped SwiGLU, bf16 activation, FP32 weighted sum over the
//! top-8 slots in slot order, bf16 out (the same steps as the grouped path in `model.rs`).

use super::device::LayerDeviceWeights;
use gb_cuda::inkling2_moe::{self, Tables, HIDDEN, INTER, TOPK};
use gb_cuda::{CudaError, DevBuf, Stream};

/// Largest row count the zero-sync path takes (decode and small speculative batches). Larger batches keep the grouped path.
pub const MAX_ROWS: usize = 8;

/// Builds one layer's device tables from its EXL3 experts. Errors on a shape or count the kernel does not take.
pub fn build_tables(lw: &LayerDeviceWeights) -> Result<Tables, String> {
    let e = lw.experts_gate.len();
    if e == 0 || lw.experts_up.len() != e || lw.experts_down.len() != e {
        return Err(format!(
            "inkling2 fast MoE: expert counts gate {e}, up {}, down {}",
            lw.experts_up.len(),
            lw.experts_down.len()
        ));
    }
    let mut ptrs = vec![0u64; 9 * e];
    let mut ktab = vec![0i32; 3 * e];
    for (i, w) in [&lw.experts_gate, &lw.experts_up, &lw.experts_down].into_iter().enumerate() {
        for (x, ex) in w.iter().enumerate() {
            if i == 0 || i == 1 {
                if ex.k != HIDDEN || ex.n != INTER {
                    return Err(format!("inkling2 fast MoE: expert {x} projection is {}x{}, want {HIDDEN}x{INTER}", ex.k, ex.n));
                }
            } else if ex.k != INTER || ex.n != HIDDEN {
                return Err(format!("inkling2 fast MoE: expert {x} down is {}x{}, want {INTER}x{HIDDEN}", ex.k, ex.n));
            }
            let mut tr = None;
            let mut su = None;
            let mut sv = None;
            for (name, b) in ex.buffers() {
                match name {
                    "trellis" => tr = Some(b.ptr() as u64),
                    "suh" => su = Some(b.ptr() as u64),
                    "svh" => sv = Some(b.ptr() as u64),
                    _ => {}
                }
            }
            let (Some(tr), Some(su), Some(sv)) = (tr, su, sv) else {
                return Err(format!("inkling2 fast MoE: expert {x} is missing a trellis or sign buffer"));
            };
            // Layout: [gate t, gate su, gate sv, up t, up su, up sv, down t, down su, down sv], each `e` entries.
            ptrs[(3 * i) * e + x] = tr;
            ptrs[(3 * i + 1) * e + x] = su;
            ptrs[(3 * i + 2) * e + x] = sv;
            ktab[x * 3 + i] = ex.k2 as i32;
        }
    }
    Tables::from_host(&ptrs, &ktab, e).map_err(|c| format!("inkling2 fast MoE: table upload failed ({c:?})"))
}

/// Per-slot scratch for the zero-sync MoE, sized for [`MAX_ROWS`] rows. Allocated once at model construction.
#[derive(Debug)]
pub struct FastMoeScratch {
    pub act: DevBuf,
    pub down: DevBuf,
}

impl FastMoeScratch {
    pub fn alloc() -> Result<Self, CudaError> {
        let (a, d) = inkling2_moe::scratch_bytes(MAX_ROWS);
        Ok(Self { act: DevBuf::zeroed(a)?, down: DevBuf::zeroed(d)? })
    }
}

/// The routed-expert sum for `rows` (1..=[`MAX_ROWS`]) rows. `h_in` bf16 `[rows, HIDDEN]` (normalised MLP input), `router_idx` i32
/// `[rows, TOPK]` and `router_w` f32 `[rows, TOPK]` (device, from `route_topk8`), `out` bf16 `[rows, HIDDEN]`. Launch only.
pub fn decode_forward(
    t: &Tables,
    h_in: &DevBuf,
    router_idx: &DevBuf,
    router_w: &DevBuf,
    out: &mut DevBuf,
    s: &mut FastMoeScratch,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    debug_assert!(rows <= MAX_ROWS && TOPK == 8);
    inkling2_moe::decode(h_in, router_idx, router_w, t, &mut s.act, &mut s.down, out, rows, st)
}
