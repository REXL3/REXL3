//! GPU parity and multi-replay CUDA-graph tests for `gb_cuda::inkling2_moe` and `gb_cuda::inkling2_loop::message_gate`.
//!
//! Runs against synthetic mixed-K EXL3 experts (covering both half-integer K2 = 3, 5, 7 and integer K2 = 4, 6, 8, 10, 12) so no
//! model pack is required. On a no-CUDA build or host without a GPU each test skips cleanly.

use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::graph::Graph;
use gb_cuda::inkling2_loop::{cast_f32_to_bf16, message_gate, moe_combine, softcapped_swiglu};
use gb_cuda::inkling2_moe::{self, Tables, HIDDEN, INTER, TOPK};
use gb_cuda::rt::{DevBuf, Stream};
use gb_exl3::checkpoint::Group;
use gb_exl3::{Bits, Codebook};

const NUM_EXPERTS: usize = 12;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn rand_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            let u = ((next_u64(&mut s) >> 40) as f32) * (1.0 / (1u32 << 24) as f32) * 2.0 - 1.0;
            let bits = (u * scale).to_bits();
            let round = 0x7fffu32 + ((bits >> 16) & 1);
            (bits.wrapping_add(round) >> 16) as u16
        })
        .collect()
}

fn rand_f16_signs(len: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    // fp16 +1.0 = 0x3c00, -1.0 = 0xbc00, with tiny scale variety (0.5 = 0x3800, -0.5 = 0xb800)
    const VALS: [u16; 4] = [0x3c00, 0xbc00, 0x3800, 0xb800];
    (0..len).map(|_| VALS[(next_u64(&mut s) >> 62) as usize]).collect()
}

fn make_exl3(k: usize, n: usize, k2: usize, seed: u64) -> Exl3Weights {
    let bits = Bits::from_twice(k2 as u8).expect("valid k2");
    let group = Group {
        prefix: "test.expert".into(),
        k,
        n,
        bits,
        codebook: Codebook::Mul1,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: Vec::new(),
        bytes: 0,
    };
    let n_u16 = (k / 16) * (n / 16) * 16 * k2 / 2;
    let mut s = seed;
    let trel: Vec<u16> = (0..n_u16).map(|_| (next_u64(&mut s) >> 48) as u16).collect();
    let suh = rand_f16_signs(k, seed ^ 0x1111);
    let svh = rand_f16_signs(n, seed ^ 0x2222);
    let d_trel = DevBuf::from_slice(&trel).expect("upload trellis");
    let d_suh = DevBuf::from_slice(&suh).expect("upload suh");
    let d_svh = DevBuf::from_slice(&svh).expect("upload svh");
    Exl3Weights::from_parts(&group, d_trel, d_suh, d_svh, None).expect("Exl3Weights::from_parts")
}

/// How each expert's gate and up K2 relate. `Same` is the packs' atomic (gate, up) lock (the kernel's same-K fast path);
/// `Alternating` mixes both paths in one launch (even experts share K2, odd experts do not); `Mixed` gives every expert
/// a gate K2 different from its up K2 (the general path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuMode {
    Same,
    Alternating,
    Mixed,
}

struct SyntheticExperts {
    gate: Vec<Exl3Weights>,
    up: Vec<Exl3Weights>,
    down: Vec<Exl3Weights>,
    tables: Tables,
}

impl SyntheticExperts {
    fn new(mode: GuMode) -> Self {
        // Mix half-integer (3, 5, 7) and integer (4, 6, 8, 10, 12) widths across experts and projections.
        const K2_POOL: [usize; 8] = [3, 4, 5, 6, 7, 8, 10, 12];
        let mut gate = Vec::with_capacity(NUM_EXPERTS);
        let mut up = Vec::with_capacity(NUM_EXPERTS);
        let mut down = Vec::with_capacity(NUM_EXPERTS);
        for e in 0..NUM_EXPERTS {
            let k_gate = K2_POOL[e % K2_POOL.len()];
            let k_up = match mode {
                GuMode::Same => k_gate,
                GuMode::Alternating if e % 2 == 0 => k_gate,
                GuMode::Alternating | GuMode::Mixed => K2_POOL[(e + 1) % K2_POOL.len()],
            };
            let k_d = K2_POOL[(e + 3) % K2_POOL.len()];
            gate.push(make_exl3(HIDDEN, INTER, k_gate, 0x1000 + e as u64 * 17));
            up.push(make_exl3(HIDDEN, INTER, k_up, 0x2000 + e as u64 * 19));
            down.push(make_exl3(INTER, HIDDEN, k_d, 0x3000 + e as u64 * 23));
        }
        let mut ptrs = vec![0u64; 9 * NUM_EXPERTS];
        let mut ktab = vec![0i32; 3 * NUM_EXPERTS];
        for (i, list) in [&gate, &up, &down].into_iter().enumerate() {
            for (e, ex) in list.iter().enumerate() {
                let mut tr = 0u64;
                let mut su = 0u64;
                let mut sv = 0u64;
                for (name, b) in ex.buffers() {
                    match name {
                        "trellis" => tr = b.ptr() as u64,
                        "suh" => su = b.ptr() as u64,
                        "svh" => sv = b.ptr() as u64,
                        _ => {}
                    }
                }
                ptrs[(3 * i) * NUM_EXPERTS + e] = tr;
                ptrs[(3 * i + 1) * NUM_EXPERTS + e] = su;
                ptrs[(3 * i + 2) * NUM_EXPERTS + e] = sv;
                ktab[e * 3 + i] = ex.k2 as i32;
            }
        }
        let tables = Tables::from_host(&ptrs, &ktab, NUM_EXPERTS).expect("Tables::from_host");
        Self { gate, up, down, tables }
    }

    fn run_reference(&self, x_host: &[u16], sel_host: &[i32], rw_host: &[f32], rows: usize, st: &Stream) -> Vec<u16> {
        let ws_gu_sz = self.gate.iter().map(|w| w.workspace_bytes(1)).max().unwrap_or(65536).max(65536);
        let ws_d_sz = self.down.iter().map(|w| w.workspace_bytes(1)).max().unwrap_or(65536).max(65536);
        let mut ws_gu = DevBuf::zeroed(ws_gu_sz).unwrap();
        let mut ws_d = DevBuf::zeroed(ws_d_sz).unwrap();
        let mut d_row_x = DevBuf::zeroed(HIDDEN * 2).unwrap();
        let mut d_g = DevBuf::zeroed(INTER * 2).unwrap();
        let mut d_u = DevBuf::zeroed(INTER * 2).unwrap();
        let mut d_act = DevBuf::zeroed(INTER * 2).unwrap();
        let mut d_down = DevBuf::zeroed(TOPK * HIDDEN * 2).unwrap();
        let mut d_down_one = DevBuf::zeroed(HIDDEN * 2).unwrap();
        let mut d_acc = DevBuf::zeroed(HIDDEN * 4).unwrap();
        let mut d_out_row = DevBuf::zeroed(HIDDEN * 2).unwrap();
        let slot_pos: Vec<i32> = (0..TOPK as i32).collect();
        let d_slot_pos = DevBuf::from_slice(&slot_pos).unwrap();
        let mut d_rw = DevBuf::zeroed(TOPK * 4).unwrap();
        let mut out = vec![0u16; rows * HIDDEN];

        let zeros = vec![0f32; HIDDEN];
        for r in 0..rows {
            d_row_x.upload(&x_host[r * HIDDEN..(r + 1) * HIDDEN]).unwrap();
            for k in 0..TOPK {
                let e = sel_host[r * TOPK + k] as usize;
                self.gate[e].forward_any(&d_row_x, &mut d_g, 1, Dtype::BF16, Dtype::BF16, &mut ws_gu, st).unwrap();
                self.up[e].forward_any(&d_row_x, &mut d_u, 1, Dtype::BF16, Dtype::BF16, &mut ws_gu, st).unwrap();
                softcapped_swiglu(&d_g, &d_u, &mut d_act, INTER, st).unwrap();
                self.down[e].forward_any(&d_act, &mut d_down_one, 1, Dtype::BF16, Dtype::BF16, &mut ws_d, st).unwrap();
                d_down.copy_from_at(k * HIDDEN * 2, &d_down_one, 0, HIDDEN * 2, st).unwrap();
            }
            d_acc.upload(&zeros).unwrap();
            d_rw.upload(&rw_host[r * TOPK..(r + 1) * TOPK]).unwrap();
            moe_combine(&mut d_acc, &d_down, TOPK, &d_slot_pos, &d_rw, 1, HIDDEN, st).unwrap();
            cast_f32_to_bf16(&d_acc, &mut d_out_row, HIDDEN, st).unwrap();
            st.sync().unwrap();
            let mut row_out = vec![0u16; HIDDEN];
            d_out_row.download(&mut row_out).unwrap();
            out[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(&row_out);
        }
        out
    }
}

/// Serialises the GPU tests of this binary. The harness runs them on parallel threads, and the multi-replay test captures a CUDA Graph
/// while the others allocate device memory: a concurrent `cudaMalloc` during a capture fails (`CudaError(906)` / `CudaError(901)`).
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn has_gpu() -> bool {
    Stream::new().is_ok()
}

fn assert_moe_matches_reference_bitwise_rows_1_to_8(mode: GuMode) {
    if !has_gpu() {
        eprintln!("skipped: no CUDA device available");
        return;
    }
    let st = Stream::new().unwrap();
    let experts = SyntheticExperts::new(mode);
    let (act_bytes, down_bytes) = inkling2_moe::scratch_bytes(8);
    let mut act_ws = DevBuf::zeroed(act_bytes).unwrap();
    let mut down_ws = DevBuf::zeroed(down_bytes).unwrap();

    for rows in [1usize, 2, 4, 8] {
        let x_host = rand_bf16(rows * HIDDEN, 0x5555 + rows as u64, 0.25);
        let mut s = 0x9999u64 + rows as u64;
        let sel_host: Vec<i32> = (0..rows * TOPK).map(|_| (next_u64(&mut s) as usize % NUM_EXPERTS) as i32).collect();
        let rw_host: Vec<f32> = (0..rows * TOPK).map(|i| 0.05 + 0.03 * ((i % TOPK) as f32)).collect();

        let d_x = DevBuf::from_slice(&x_host).unwrap();
        let d_sel = DevBuf::from_slice(&sel_host).unwrap();
        let d_rw = DevBuf::from_slice(&rw_host).unwrap();
        let mut d_out = DevBuf::zeroed(rows * HIDDEN * 2).unwrap();

        inkling2_moe::decode(&d_x, &d_sel, &d_rw, &experts.tables, &mut act_ws, &mut down_ws, &mut d_out, rows, &st)
            .expect("inkling2_moe::decode");
        st.sync().unwrap();
        let mut got = vec![0u16; rows * HIDDEN];
        d_out.download(&mut got).unwrap();

        let want = experts.run_reference(&x_host, &sel_host, &rw_host, rows, &st);
        let mismatches: Vec<(usize, u16, u16)> =
            got.iter().zip(want.iter()).enumerate().filter_map(|(i, (&a, &b))| (a != b).then_some((i, a, b))).take(8).collect();
        assert!(
            mismatches.is_empty(),
            "{mode:?} rows={rows}: inkling2_moe::decode diverged from reference (first mismatches: {mismatches:?})"
        );
    }
}

#[test]
fn inkling2_moe_matches_reference_bitwise_rows_1_to_8() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_moe_matches_reference_bitwise_rows_1_to_8(GuMode::Same);
}

/// Gate and up K2 differ on the odd experts: the same-K fast path and the general mixed-K path in one launch.
#[test]
fn inkling2_moe_matches_reference_bitwise_alternating_gate_up_k_rows_1_to_8() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_moe_matches_reference_bitwise_rows_1_to_8(GuMode::Alternating);
}

/// Gate and up K2 differ on every expert: only the general mixed-K path runs.
#[test]
fn inkling2_moe_matches_reference_bitwise_mixed_gate_up_k_rows_1_to_8() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_moe_matches_reference_bitwise_rows_1_to_8(GuMode::Mixed);
}

#[test]
fn inkling2_moe_and_message_gate_graph_multi_replay() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !has_gpu() {
        eprintln!("skipped: no CUDA device available");
        return;
    }
    let st = Stream::new().unwrap();
    let experts = SyntheticExperts::new(GuMode::Same);
    let (act_bytes, down_bytes) = inkling2_moe::scratch_bytes(1);
    let mut act_ws = DevBuf::zeroed(act_bytes).unwrap();
    let mut down_ws = DevBuf::zeroed(down_bytes).unwrap();

    // Fixed device buffers whose contents change between replays while pointers stay stable.
    // message_gate reads/writes FP32 [rows, HIDDEN] residual states; cast_f32_to_bf16 feeds inkling2_moe::decode.
    let mut d_h = DevBuf::zeroed(HIDDEN * 4).unwrap();
    let mut d_msg = DevBuf::zeroed(HIDDEN * 4).unwrap();
    let mut d_mg_out = DevBuf::zeroed(HIDDEN * 4).unwrap();
    let mut d_mg_bf16 = DevBuf::zeroed(HIDDEN * 2).unwrap();
    let mut d_sel = DevBuf::zeroed(TOPK * 4).unwrap();
    let mut d_rw = DevBuf::zeroed(TOPK * 4).unwrap();
    let mut d_out = DevBuf::zeroed(HIDDEN * 2).unwrap();

    let rank = 64usize;
    let d_in_proj = DevBuf::from_slice(&rand_bf16(rank * 2 * HIDDEN, 0xaa01, 0.05)).unwrap();
    let d_forget = DevBuf::from_slice(&rand_bf16(HIDDEN * rank, 0xaa02, 0.05)).unwrap();
    let d_gain = DevBuf::from_slice(&rand_bf16(HIDDEN * rank, 0xaa03, 0.05)).unwrap();
    let eps = 1e-6f32;

    // Capture message_gate (verifying __device__ g_mg allocates nothing inside capture) + inkling2_moe::decode together.
    let graph = Graph::capture(&st, || -> Result<(), gb_cuda::rt::CudaError> {
        message_gate(&d_h, &d_msg, &d_in_proj, &d_forget, &d_gain, &mut d_mg_out, 1, HIDDEN, rank, eps, &st)?;
        cast_f32_to_bf16(&d_mg_out, &mut d_mg_bf16, HIDDEN, &st)?;
        inkling2_moe::decode(&d_mg_bf16, &d_sel, &d_rw, &experts.tables, &mut act_ws, &mut down_ws, &mut d_out, 1, &st)?;
        Ok(())
    })
    .expect("Graph::capture of message_gate + inkling2_moe::decode must succeed without allocation error");

    let mut d_eager_mg = DevBuf::zeroed(HIDDEN * 4).unwrap();
    let mut d_eager_bf16 = DevBuf::zeroed(HIDDEN * 2).unwrap();
    let mut d_eager_out = DevBuf::zeroed(HIDDEN * 2).unwrap();

    // Two distinct replays through the same captured graph must each match eager execution bitwise.
    for round in 0u64..2 {
        let h_host: Vec<f32> =
            rand_bf16(HIDDEN, 0x7001 + round * 100, 0.25).into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect();
        let msg_host: Vec<f32> =
            rand_bf16(HIDDEN, 0x7002 + round * 100, 0.25).into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect();
        let sel_host: Vec<i32> = (0..TOPK).map(|k| ((k + round as usize * 3) % NUM_EXPERTS) as i32).collect();
        let rw_host: Vec<f32> = (0..TOPK).map(|k| 0.1 + 0.02 * (k as f32) + 0.01 * (round as f32)).collect();

        d_h.upload(&h_host).unwrap();
        d_msg.upload(&msg_host).unwrap();
        d_sel.upload(&sel_host).unwrap();
        d_rw.upload(&rw_host).unwrap();

        graph.launch(&st).expect("graph replay");
        st.sync().unwrap();
        let mut got = vec![0u16; HIDDEN];
        d_out.download(&mut got).unwrap();

        message_gate(&d_h, &d_msg, &d_in_proj, &d_forget, &d_gain, &mut d_eager_mg, 1, HIDDEN, rank, eps, &st).unwrap();
        cast_f32_to_bf16(&d_eager_mg, &mut d_eager_bf16, HIDDEN, &st).unwrap();
        inkling2_moe::decode(&d_eager_bf16, &d_sel, &d_rw, &experts.tables, &mut act_ws, &mut down_ws, &mut d_eager_out, 1, &st)
            .unwrap();
        st.sync().unwrap();
        let mut want = vec![0u16; HIDDEN];
        d_eager_out.download(&mut want).unwrap();

        assert_eq!(got, want, "round {round}: graphed replay diverged from eager execution");
    }
}
