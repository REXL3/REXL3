//! Flash-Next TP topology determinism and row-invariant prefill on a compact synthetic two-layer model.
//!
//! Run with `-- --test-threads=1 --nocapture`. With fewer visible GPUs than ranks, worker threads
//! run every real GPU model on device 0 through the host-synchronised device-memory loopback group
//! at every offered rank count TP=2..=8 (NCCL rejects duplicate device ordinals). With enough GPUs
//! they use NCCL. Set `REXL3_FLASH_NEXT_TP_LOOPBACK=1` to force the loopback communicator. No model
//! pack is required. Sixteen experts exercise uneven ownership at TP=3, 5, 6 and 7.

use gb_cuda::exl3_linear::{Exl3Dims, Exl3Weights};
use gb_cuda::moe::ExpertOwnership;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::{device_available, device_count, DevBuf};
use gb_engine::RowRequest;
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::f16::f64_to_f16;
use gb_exl3::{Bits, Codebook};
use gb_model::families::nemotron_h_omni::tp::TpComm;
use gb_model::families::nemotron_h_omni::tp_comm::{LoopbackGroup, NcclTp};
use gb_model::families::qwen_flash_next::config::{FlashNextConfig, Member};
use gb_model::families::qwen_flash_next::device::{
    ExpertWeights, FlashNextLayer, FlashNextWeights, FullAttnWeights, HcWeights, HeadHcWeights, MixerWeights, MoeWeights,
};
use gb_model::families::qwen_flash_next::model::{FlashNextModel, ModelOptions};
use gb_model::forward::PrefillPath;
use gb_model::rows::RowBatch;
use std::sync::Arc;
use std::time::Duration;

const H: usize = 2560;
const HC: usize = 4;
const RANK: usize = 128;
const EXPERTS: usize = 16;
const INTER: usize = 640;
const VOCAB: usize = 8192;
const ROWS: usize = 512;

#[derive(Debug, PartialEq, Eq)]
struct Output {
    hidden: Vec<u16>,
    logits: Vec<u16>,
    decode: Vec<u32>,
}

fn f16s(n: usize, value: f64) -> DevBuf {
    DevBuf::from_slice(&vec![f64_to_f16(value); n]).unwrap()
}

fn f32s(n: usize, value: f32) -> DevBuf {
    DevBuf::from_slice(&vec![value; n]).unwrap()
}

fn linear(k: usize, n: usize, seed: u64) -> Exl3Weights {
    // Four-bit Mul1 weights: deterministic, non-zero and small enough that several layers remain finite.
    let bits = 4;
    let trellis: Vec<i16> = (0..(k / 16) * (n / 16) * 16 * bits)
        .map(|i| ((i as u64).wrapping_mul(31).wrapping_add(seed) % 255) as i16 - 127)
        .collect();
    let group = gb_exl3::checkpoint::Group {
        prefix: format!("synthetic-{seed}"),
        bits: Bits::from_twice(2 * bits as u8).unwrap(),
        codebook: Codebook::Mul1,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias: false,
        files: vec![],
        bytes: 0,
    };
    let loaded = LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: vec![0.03125; k], svh: vec![0.03125; n], bias: None };
    Exl3Weights::from_loaded(&loaded).unwrap()
}

fn expert(k: usize, n: usize, seed: u64) -> ExpertWeights {
    ExpertWeights { gate: linear(k, n, seed), up: linear(k, n, seed + 1), down: linear(n, k, seed + 2) }
}

fn hc(inject: bool) -> HcWeights {
    HcWeights {
        norm: f16s(HC * H, 1.0),
        down: f16s(RANK * HC * H, 0.0625),
        up: f16s(HC * H * RANK, 0.0625),
        inject: f16s(if inject { HC * HC * H } else { 1 }, 0.0),
    }
}

fn layer(index: usize) -> FlashNextLayer {
    let seed = 1000 + index as u64 * 100;
    let mixer = MixerWeights::Full(Box::new(FullAttnWeights {
        // Qwen's fused query projection emits [query | gate] for every head; attn_prep reads both halves.
        q_proj: linear(H, 2 * 24 * 256, seed),
        k_proj: linear(H, 2 * 256, seed + 1),
        v_proj: linear(H, 2 * 256, seed + 2),
        o_proj: linear(24 * 256, H, seed + 3),
        q_norm: f32s(256, 1.0),
        k_norm: f32s(256, 1.0),
        indexer: None,
    }));
    let experts = (0..EXPERTS).map(|e| Some(expert(H, INTER, seed + 10 + e as u64 * 3))).collect();
    let mut moe = MoeWeights {
        router: {
            let mut values = Vec::with_capacity(EXPERTS * H);
            for e in 0..EXPERTS {
                for j in 0..H {
                    values.push(f64_to_f16((((e * H + j) % 17) as f64 - 8.0) / 256.0));
                }
            }
            DevBuf::from_slice(&values).unwrap()
        },
        shared_gate: {
            let values: Vec<u16> = (0..H).map(|j| f64_to_f16((j % 13) as f64 / 256.0)).collect();
            DevBuf::from_slice(&values).unwrap()
        },
        shared_expert: Box::new(expert(H, INTER, seed + 30)),
        experts,
        g_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        g_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        g_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        u_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_trellis_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_suh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        d_svh_ptrs: DevBuf::zeroed((EXPERTS + 1) * 8).unwrap(),
        k_tab: DevBuf::zeroed((EXPERTS + 1) * 3 * 4).unwrap(),
    };
    // Keep the binding obvious: these tables are filled by `weights()` immediately below.
    let _ = &mut moe;
    FlashNextLayer { attn_hc: hc(true), mixer, mlp_hc: hc(true), moe }
}

fn config() -> FlashNextConfig {
    FlashNextConfig {
        member: Member::FlashNext,
        hidden: H,
        layers: 2,
        layer_types: vec!["full_attention".into(), "full_attention".into()],
        vocab: VOCAB,
        rms_norm_eps: 1e-6,
        heads: 24,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e7,
        max_position_embeddings: 1024,
        lin_key_heads: 16,
        lin_value_heads: 48,
        lin_key_dim: 128,
        lin_value_dim: 128,
        lin_conv_kernel: 4,
        experts: EXPERTS,
        experts_per_tok: 10,
        moe_intermediate: INTER,
        shared_intermediate: INTER,
        hc_streams: HC,
        hc_lowrank: RANK,
        indexer_heads: 4,
        indexer_head_dim: 128,
        indexer_kv_heads: 1,
        indexer_budget: 2048,
        indexer_compress_ratio: 4,
        ple_layer_ids: vec![],
        ngram_size: 3,
        heads_per_ngram: 8,
        ple_embed_dim: H,
        ple_conv_kernel: 4,
        eos_token_id: VOCAB as u32 - 1,
        mtp_layers: 0,
        quant_method: "exl3".into(),
    }
}

fn weights() -> FlashNextWeights {
    let mut w = FlashNextWeights {
        embed: {
            let values: Vec<u16> = (0..VOCAB * H)
                .map(|i| {
                    let x = ((i % 29) as f32 - 14.0) / 128.0;
                    let b = x.to_bits();
                    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
                })
                .collect();
            DevBuf::from_slice(&values).unwrap()
        },
        layers: vec![layer(0), layer(1)],
        head_hc: HeadHcWeights { norm: f16s(HC * H, 1.0), down: f16s(RANK * HC * H, 0.0625), up: f16s(HC * H * RANK, 0.0625) },
        lm_head: linear(H, VOCAB, 9000),
        mtp: None,
        ple: None,
        own: None,
        bytes: 0,
    };
    w.init_ptr_tables().unwrap();
    w
}

fn read_output(model: &mut FlashNextModel, rows: usize) -> Result<Output, String> {
    let mut hidden = vec![0u16; rows * H];
    model.last_rows_hidden(0, rows, &mut hidden).map_err(|e| e.to_string())?;
    let mut logits = vec![0u16; rows * VOCAB];
    for first in (0..rows).step_by(64) {
        let n = 64.min(rows - first);
        model.last_rows_logits(first, n, &mut logits[first * VOCAB..(first + n) * VOCAB]).map_err(|e| e.to_string())?;
    }
    Ok(Output { hidden, logits, decode: Vec::new() })
}

fn prefill(model: &mut FlashNextModel, prompt: &[u32], chunks: &[usize]) -> Result<Output, String> {
    model.begin_slot(0).map_err(|e| e.to_string())?;
    let mut hidden = Vec::with_capacity(prompt.len() * H);
    let mut logits = Vec::with_capacity(prompt.len() * VOCAB);
    let mut first = 0;
    let mut next = None;
    for &n in chunks {
        let b = RowBatch::from_requests(&[RowRequest {
            slot: 0,
            first_position: first as u64,
            tokens: prompt[first..first + n].to_vec(),
        }]);
        let candidates = (first + n == prompt.len()).then_some(1);
        if let Some(c) = model
            .prefill_chunk(&b, PrefillPath::for_prompt(prompt.len()), candidates)
            .map_err(|e| format!("prefill chunk at {first}: {e}"))?
        {
            next = Some(c.ids[0] as u32);
        }
        let out = read_output(model, n)?;
        hidden.extend(out.hidden);
        logits.extend(out.logits);
        first += n;
    }
    assert_eq!(first, prompt.len());

    // Exercise the canonical decode-window path after every prefill shape. Three committed
    // steps catch both cross-rank reduction differences and state-dependent multi-step drift.
    // Only the argmax token IDs (`Candidates::ids[0]`) are compared; decode logits are not.
    let mut token = next.expect("the final prefill chunk returns one candidate");
    let mut decode = Vec::new();
    for step in 0..3 {
        let b =
            RowBatch::from_requests(&[RowRequest { slot: 0, first_position: (prompt.len() + step) as u64, tokens: vec![token] }]);
        let c = model.window_candidates(&b, 1).map_err(|e| format!("decode window step {step}: {e}"))?;
        token = c.ids[0] as u32;
        decode.push(token);
        model.commit(0, 1);
    }
    Ok(Output { hidden, logits, decode })
}

fn run_rank(rank: usize, comm: Arc<dyn TpComm>) -> Result<Vec<Output>, String> {
    let cfg = config();
    let opts = ModelOptions {
        slots: 1,
        kv_pages: 4,
        max_context: 1024,
        prefill_rows: ROWS,
        warm: false,
        kv_fmt: gb_cuda::qfn_kv::QfnKvFmt::Bf16,
    };
    let mut model = FlashNextModel::new(cfg, weights(), opts).map_err(|e| format!("rank {rank} model: {e}"))?;
    model.enable_tp(comm).map_err(|e| format!("rank {rank} enable_tp: {e}"))?;
    let prompt512: Vec<u32> = (0..512).map(|i| ((i * 37 + 11) % (VOCAB - 1)) as u32).collect();
    let prompt273 = prompt512[..273].to_vec();
    let cases = [
        (prompt512.clone(), vec![512]),
        (prompt512.clone(), vec![512]),
        (prompt512.clone(), vec![256, 256]),
        (prompt512, vec![300, 212]),
        (prompt273.clone(), vec![273]),
        (prompt273, vec![256, 17]),
    ];
    cases
        .into_iter()
        .enumerate()
        .map(|(case, (prompt, chunks))| {
            prefill(&mut model, &prompt, &chunks).map_err(|e| format!("rank {rank} case {case}: {e}"))
        })
        .collect()
}

fn communicators(ranks: usize) -> Result<Vec<Arc<dyn TpComm>>, String> {
    let devices = device_count();
    if std::env::var_os("REXL3_FLASH_NEXT_TP_LOOPBACK").is_some() || devices < ranks {
        eprintln!("flash_next_tp TP={ranks}: {devices} visible GPU(s); using real device-memory loopback collectives on cuda:0");
        return Ok(LoopbackGroup::with_timeout(ranks, Duration::from_secs(600))
            .into_iter()
            .map(|c| Arc::new(c) as Arc<dyn TpComm>)
            .collect());
    }
    let id: NcclUniqueId = NcclComm::new_unique_id().map_err(|e| e.to_string())?;
    (0..ranks)
        .map(|rank| {
            let comm = NcclComm::init(rank, ranks, &id).map_err(|e| format!("NCCL rank {rank}: {e}"))?;
            Ok(Arc::new(NcclTp::new(comm)) as Arc<dyn TpComm>)
        })
        .collect()
}

fn first_diff(what: &str, a: &[u16], b: &[u16]) -> Option<String> {
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| format!("{what} element {i}: {:#06x} != {:#06x}", a[i], b[i]))
}

fn check_topology(ranks: usize) {
    let comms = communicators(ranks).unwrap();
    let threads: Vec<_> =
        comms.into_iter().enumerate().map(|(rank, comm)| std::thread::spawn(move || run_rank(rank, comm))).collect();
    let outputs: Vec<Vec<Output>> = threads
        .into_iter()
        .enumerate()
        .map(|(rank, t)| t.join().unwrap_or_else(|_| panic!("TP={ranks} rank {rank} panicked")).unwrap())
        .collect();

    for rank in 1..ranks {
        for case in 0..6 {
            assert_eq!(outputs[rank][case], outputs[0][case], "TP={ranks} rank {rank} case {case} differs from rank 0");
        }
    }
    for case in [1usize, 2, 3] {
        if let Some(d) = first_diff("hidden", &outputs[0][0].hidden, &outputs[0][case].hidden) {
            panic!("TP={ranks} case {case}: {d}");
        }
        if let Some(d) = first_diff("logits", &outputs[0][0].logits, &outputs[0][case].logits) {
            panic!("TP={ranks} case {case}: {d}");
        }
        assert_eq!(outputs[0][0].decode, outputs[0][case].decode, "TP={ranks} case {case}: decode window differs");
    }
    assert_eq!(outputs[0][4].decode, outputs[0][5].decode, "TP={ranks} 273 = 256 + 17: decode window differs");
    for what in ["hidden", "logits"] {
        let (a, b) = if what == "hidden" {
            (&outputs[0][4].hidden, &outputs[0][5].hidden)
        } else {
            (&outputs[0][4].logits, &outputs[0][5].logits)
        };
        if let Some(d) = first_diff(what, a, b) {
            panic!("TP={ranks} 273 = 256 + 17: {d}");
        }
    }
    eprintln!(
        "flash_next_tp TP={ranks}: repeated whole, 256+256, 300+212, and 256+17 prefill hidden and logits are bit-identical; three post-prefill decode steps have identical argmax token IDs"
    );
}

#[test]
#[cfg_attr(rexl3_no_cuda, ignore = "requires CUDA GPU")]
fn synthetic_two_layer_model_is_deterministic_and_chunked_equals_whole_at_tp2_through_tp8() {
    assert!(device_available(), "requires CUDA GPU");
    // A collective deadlock must fail the test process rather than block the GPU gate forever.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(1800));
        eprintln!("flash_next_tp: watchdog expired");
        std::process::exit(3);
    });
    for ranks in 2..=8 {
        check_topology(ranks);
    }
}

#[test]
fn synthetic_config_really_has_two_layers_and_uneven_expert_ownership() {
    let cfg = config();
    assert_eq!(cfg.layers, 2);
    assert_eq!(cfg.experts, 16);
    for ranks in 2..=8 {
        let owned: usize = (0..ranks).map(|rank| ExpertOwnership::range(cfg.experts, rank, ranks).unwrap().owned().len()).sum();
        assert_eq!(owned, cfg.experts, "TP={ranks} must cover every expert exactly once");
    }
    // Compile-time construction coverage for the public synthetic-weight seam, without allocating CUDA in a stub test.
    let _ = Exl3Dims { k: H, n: INTER, bits: 4, codebook: Codebook::Mul1 };
}
