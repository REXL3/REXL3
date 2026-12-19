//! Checkpoint loader for Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-EXL3`).
//!
//! Large 2D trunk linears (`n % 32 == 0 && k % 32 == 0`) are packed online from BF16 into
//! REXL3's MXFP8 (`Fp8Weights`, 1.03125 bytes/param) to cut trunk memory in half and double
//! decode bandwidth on GB10. Small projections (`w_beta`, `w_decay`, `indexer.weights_proj`),
//! router `gate`, embeddings, norms, residual logits, and the FP32-logit LM head stay in exact
//! BF16/F32.
//!
//! Routed EXL3 experts (`layers.{l}.experts.{e}.{w1,w2}.{trellis,suh,svh,mul1}`) are sharded
//! across TP ranks `[owned_lo, owned_hi)`. Unowned experts are marked `Proj::Absent` and never
//! read from disk, so both full checkpoints and per-rank split directories load cleanly.

use super::config::{BlockKind, Mistral5Config};
use crate::error::ModelError;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::fp8_linear::{pack_bf16, Fp8Weights};
use gb_cuda::mistral5::{M5ExpertTable, M5_EXPERTS, M5_EXPERT_HIDDEN, M5_LATENT_DIM};
use gb_cuda::nemotron_moe::Proj;
use gb_cuda::rt::DevBuf;
use gb_exl3::checkpoint::Checkpoint;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct WideConnWeights {
    pub read_logit: DevBuf,      // [3] BF16
    pub write_logit: DevBuf,     // [3] BF16
    pub retention_logit: DevBuf, // [3] BF16
}

pub struct GdpWeights {
    pub conn: WideConnWeights,
    pub norm: DevBuf,       // [5632] BF16
    pub w_qkvg: Fp8Weights, // [(5120+15360+7680+2560)/R, 5632] fused Q+K+V+OGate
    pub wo: Fp8Weights,     // [5632, 2560/R]
    pub w_bd: DevBuf,       // [(120+40)/R, 5632] BF16 fused beta+decay
    pub q_conv1d: DevBuf,   // [5120/R, 4] BF16
    pub k_conv1d: DevBuf,   // [15360/R, 4] BF16
    pub v_conv1d: DevBuf,   // [7680/R, 4] BF16
    pub o_norm: DevBuf,     // [2560/R] BF16
    pub a_log: DevBuf,      // [40/R] BF16
    pub dt_bias: DevBuf,    // [40/R] BF16
}

pub struct MqaIndexerWeights {
    pub q_input_norm_w: DevBuf, // [5632] BF16
    pub q_input_norm_b: DevBuf, // [5632] BF16
    pub wq_b: Fp8Weights,       // [1024, 5632]
    pub k_norm_w: DevBuf,       // [128] BF16
    pub k_norm_b: DevBuf,       // [128] BF16
    pub weights_proj: DevBuf,   // [8, 5632] BF16
}

pub struct MqaWeights {
    pub conn: WideConnWeights,
    pub norm: DevBuf,       // [5632] BF16
    pub w_qkvk: Fp8Weights, // [(8192/R + 256 + 256 + 128), 5632] fused Q+K+V+IdxK
    pub wo: Fp8Weights,     // [5632, 8192/R]
    pub indexer: MqaIndexerWeights,
}

pub struct DenseFfnWeights {
    pub conn: WideConnWeights,
    pub norm: DevBuf,   // [5632] BF16
    pub w1: Fp8Weights, // [22528, 5632]
    pub w2: Fp8Weights, // [5632, 22528]
}

pub struct ShortcutMoeWeights {
    pub sc_read_logit: DevBuf, // [3] BF16
    pub sc_pre_norm: DevBuf,   // [5632] BF16
    pub ffn_conn: WideConnWeights,
    pub ffn_norm: DevBuf,      // [5632] BF16
    pub gate: DevBuf,          // [512, 5632] BF16
    pub router_bias: DevBuf,   // [512] F32
    pub down_proj: Fp8Weights, // [1536, 5632]
    pub latent_norm: DevBuf,   // [1536] BF16
    pub up_proj: Fp8Weights,   // [5632, 1536]
    pub shared_w1: Fp8Weights, // [7168, 5632]
    pub shared_w2: Fp8Weights, // [5632, 7168]
    pub w1_table: M5ExpertTable,
    pub w2_table: M5ExpertTable,
}

pub enum BlockWeights {
    Gdp(GdpWeights),
    DenseFfn(DenseFfnWeights),
    MqaShortcutMoe { attn: MqaWeights, moe: ShortcutMoeWeights },
    GdpShortcutMoe { gdp: GdpWeights, moe: ShortcutMoeWeights },
}

pub struct MtpWeights {
    pub norm_e: DevBuf,           // [H] BF16
    pub norm_h: DevBuf,           // [H] BF16
    pub eagle_linear: Fp8Weights, // [H, 2*H] EXL3 K=4
    pub norm: DevBuf,             // [H] BF16
    pub attn_norm: DevBuf,        // [H] BF16
    pub w_qkvk: Fp8Weights,       // [q_loc + 2*kv_out + dsa_head_dim, H]
    pub wo: Fp8Weights,           // [H, q_loc]
    pub indexer: MqaIndexerWeights,
    pub ffn_norm: DevBuf,      // [H] BF16
    pub gate: DevBuf,          // [E, H] BF16
    pub router_bias: DevBuf,   // [E] F32
    pub down_proj: Fp8Weights, // [lat, H]
    pub latent_norm: DevBuf,   // [lat] BF16
    pub up_proj: Fp8Weights,   // [H, lat_loc]
    pub shared_w1: Fp8Weights, // [inter_loc, H]
    pub shared_w2: Fp8Weights, // [H, inter_loc]
    pub w1_table: M5ExpertTable,
    pub w2_table: M5ExpertTable,
}

pub struct Mistral5Weights {
    pub tok_embeddings: DevBuf,    // [vocab, H] BF16
    pub readout_logit: DevBuf,     // [S] BF16
    pub final_norm: DevBuf,        // [H] BF16
    pub output_weight: Fp8Weights, // [vocab_local, H] MXFP8/EXL3
    pub vocab_lo: usize,
    pub vocab_local: usize,
    pub blocks: Vec<BlockWeights>,
    pub mtp: Option<MtpWeights>,
    pub device_bytes: u64,
}

fn try_load_exl3_trunk(
    ck: &Checkpoint,
    prefix: &str,
    expect_n: usize,
    expect_k: usize,
    shared_ws: &Arc<Mutex<DevBuf>>,
    bytes_acc: &mut u64,
    exl3_cnt: &mut usize,
) -> Result<Option<Fp8Weights>, ModelError> {
    let Some(gmeta) = ck.groups.get(prefix) else {
        return Ok(None);
    };
    if gmeta.k != expect_k || gmeta.n != expect_n {
        return Err(err(format!(
            "mistral5: EXL3 trunk `{prefix}` shape mismatch: got [k={}, n={}], expected [k={expect_k}, n={expect_n}]",
            gmeta.k, gmeta.n
        )));
    }
    let loaded = ck.load_group(prefix).map_err(|io| err(format!("loading EXL3 trunk `{prefix}`: {io}")))?;
    let exl = Exl3Weights::from_loaded(&loaded).map_err(|ce| err(format!("uploading EXL3 trunk `{prefix}`: {ce}")))?;
    *bytes_acc += exl.weight_bytes() as u64;
    *exl3_cnt += 1;
    let w = Fp8Weights::from_exl3_shared(exl, shared_ws.clone())
        .map_err(|fe| err(format!("wrapping EXL3 trunk `{prefix}`: {fe}")))?;
    Ok(Some(w))
}

fn err(msg: impl Into<String>) -> ModelError {
    ModelError::Config(msg.into())
}

fn load_raw_bf16(ck: &Checkpoint, name: &str, expected_elems: usize, bytes_acc: &mut u64) -> Result<DevBuf, ModelError> {
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
    let expect_bytes = expected_elems * 2;
    if raw.len() != expect_bytes {
        return Err(err(format!(
            "mistral5: `{name}` size mismatch: got {} B, expected {} B (dtype={})",
            raw.len(),
            expect_bytes,
            e.dtype
        )));
    }
    *bytes_acc += raw.len() as u64;
    DevBuf::from_slice(&raw).map_err(|ce| err(format!("uploading `{name}`: {ce}")))
}

fn load_raw_bf16_rows(
    ck: &Checkpoint,
    name: &str,
    n_full: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    bytes_acc: &mut u64,
) -> Result<DevBuf, ModelError> {
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
    let expect_bytes = n_full * cols * 2;
    if raw.len() != expect_bytes {
        return Err(err(format!("mistral5: `{name}` size mismatch: got {} B, expected {} B", raw.len(), expect_bytes)));
    }
    let slice = &raw[r0 * cols * 2..r1 * cols * 2];
    *bytes_acc += slice.len() as u64;
    DevBuf::from_slice(slice).map_err(|ce| err(format!("uploading `{name}`[{r0}..{r1}]: {ce}")))
}

fn load_raw_f32(ck: &Checkpoint, name: &str, expected_elems: usize, bytes_acc: &mut u64) -> Result<DevBuf, ModelError> {
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let vals: Vec<f32> =
        ck.read_floats(e).map_err(|io| err(format!("reading `{name}`: {io}")))?.into_iter().map(|v| v as f32).collect();
    if vals.len() != expected_elems {
        return Err(err(format!("mistral5: `{name}` elems mismatch: got {}, expected {}", vals.len(), expected_elems)));
    }
    *bytes_acc += (vals.len() * 4) as u64;
    DevBuf::from_slice(&vals).map_err(|ce| err(format!("uploading `{name}`: {ce}")))
}

fn load_fp8_from_bf16(ck: &Checkpoint, name: &str, n: usize, k: usize, bytes_acc: &mut u64) -> Result<Fp8Weights, ModelError> {
    if let (Some(ew), Some(es)) = (ck.plain.get(&format!("{name}.fp8")), ck.plain.get(&format!("{name}.fp8_scale"))) {
        let w = ck.read_tensor(ew).map_err(|io| err(format!("reading `{name}.fp8`: {io}")))?;
        let s = ck.read_tensor(es).map_err(|io| err(format!("reading `{name}.fp8_scale`: {io}")))?;
        *bytes_acc += (w.len() + s.len()) as u64;
        return Fp8Weights::new(n, k, &w, &s).map_err(|fe| err(format!("uploading prepacked MXFP8 `{name}`: {fe}")));
    }
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
    let (w, s) = pack_bf16(n, k, &raw).map_err(|fe| err(format!("packing `{name}` [{n}, {k}] to MXFP8: {fe}")))?;
    *bytes_acc += (w.len() + s.len()) as u64;
    Fp8Weights::new(n, k, &w, &s).map_err(|fe| err(format!("uploading MXFP8 `{name}`: {fe}")))
}

/// Row-sharded MXFP8 linear `[n_full, k]` -> rows `[r0..r1)` (`r0`, `r1` multiples of 32).
fn load_fp8_row_split(
    ck: &Checkpoint,
    name: &str,
    n_full: usize,
    k: usize,
    r0: usize,
    r1: usize,
    bytes_acc: &mut u64,
) -> Result<Fp8Weights, ModelError> {
    let n_loc = r1 - r0;
    if r0 == 0 && r1 == n_full {
        return load_fp8_from_bf16(ck, name, n_full, k, bytes_acc);
    }
    if let (Some(ew), Some(es)) = (ck.plain.get(&format!("{name}.fp8")), ck.plain.get(&format!("{name}.fp8_scale"))) {
        let w = ck.read_tensor(ew).map_err(|io| err(format!("reading `{name}.fp8`: {io}")))?;
        let s = ck.read_tensor(es).map_err(|io| err(format!("reading `{name}.fp8_scale`: {io}")))?;
        let kt = k / 32;
        let ws = &w[r0 * k..r1 * k];
        let ss = &s[(r0 / 32) * kt..(r1 / 32) * kt];
        *bytes_acc += (ws.len() + ss.len()) as u64;
        return Fp8Weights::new(n_loc, k, ws, ss).map_err(|fe| err(format!("uploading row-split MXFP8 `{name}`: {fe}")));
    }
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
    let slice = &raw[r0 * k * 2..r1 * k * 2];
    let (w, s) = pack_bf16(n_loc, k, slice).map_err(|fe| err(format!("packing row-split `{name}`: {fe}")))?;
    *bytes_acc += (w.len() + s.len()) as u64;
    Fp8Weights::new(n_loc, k, &w, &s).map_err(|fe| err(format!("uploading row-split MXFP8 `{name}`: {fe}")))
}

/// Column-sharded MXFP8 linear `[n, k_full]` -> cols `[c0..c1)` (`c0`, `c1` multiples of 32).
fn load_fp8_col_split(
    ck: &Checkpoint,
    name: &str,
    n: usize,
    k_full: usize,
    c0: usize,
    c1: usize,
    bytes_acc: &mut u64,
) -> Result<Fp8Weights, ModelError> {
    let k_loc = c1 - c0;
    if c0 == 0 && c1 == k_full {
        return load_fp8_from_bf16(ck, name, n, k_full, bytes_acc);
    }
    if let (Some(ew), Some(es)) = (ck.plain.get(&format!("{name}.fp8")), ck.plain.get(&format!("{name}.fp8_scale"))) {
        let w = ck.read_tensor(ew).map_err(|io| err(format!("reading `{name}.fp8`: {io}")))?;
        let s = ck.read_tensor(es).map_err(|io| err(format!("reading `{name}.fp8_scale`: {io}")))?;
        let mut ws = Vec::with_capacity(n * k_loc);
        for r in 0..n {
            ws.extend_from_slice(&w[r * k_full + c0..r * k_full + c1]);
        }
        let nt = n / 32;
        let kt_full = k_full / 32;
        let tc0 = c0 / 32;
        let tc1 = c1 / 32;
        let mut ss = Vec::with_capacity(nt * (tc1 - tc0));
        for rt in 0..nt {
            ss.extend_from_slice(&s[rt * kt_full + tc0..rt * kt_full + tc1]);
        }
        *bytes_acc += (ws.len() + ss.len()) as u64;
        return Fp8Weights::new(n, k_loc, &ws, &ss).map_err(|fe| err(format!("uploading col-split MXFP8 `{name}`: {fe}")));
    }
    let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
    let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
    let mut slice = Vec::with_capacity(n * k_loc * 2);
    for r in 0..n {
        slice.extend_from_slice(&raw[(r * k_full + c0) * 2..(r * k_full + c1) * 2]);
    }
    let (w, s) = pack_bf16(n, k_loc, &slice).map_err(|fe| err(format!("packing col-split `{name}`: {fe}")))?;
    *bytes_acc += (w.len() + s.len()) as u64;
    Fp8Weights::new(n, k_loc, &w, &s).map_err(|fe| err(format!("uploading col-split MXFP8 `{name}`: {fe}")))
}

fn load_wide_conn(ck: &Checkpoint, prefix: &str, num_streams: usize, bytes_acc: &mut u64) -> Result<WideConnWeights, ModelError> {
    Ok(WideConnWeights {
        read_logit: load_raw_bf16(ck, &format!("{prefix}.reader.read_logit"), num_streams, bytes_acc)?,
        write_logit: load_raw_bf16(ck, &format!("{prefix}.writer.write_logit"), num_streams, bytes_acc)?,
        retention_logit: load_raw_bf16(ck, &format!("{prefix}.writer.discount.retention_logit"), num_streams, bytes_acc)?,
    })
}

/// Row-concatenate multiple row-sliced MXFP8 projections sharing input `x` into one `Fp8Weights`.
fn load_fp8_fused_rows(
    ck: &Checkpoint,
    parts: &[(&str, usize, usize, usize)], // (name, n_full, r0, r1)
    k: usize,
    bytes_acc: &mut u64,
) -> Result<Fp8Weights, ModelError> {
    let n_tot: usize = parts.iter().map(|&(_, _, r0, r1)| r1 - r0).sum();
    let kt = k / 32;
    let mut w_all = Vec::with_capacity(n_tot * k);
    let mut s_all = Vec::with_capacity((n_tot / 32) * kt);
    for &(name, _n_full, r0, r1) in parts {
        let n_loc = r1 - r0;
        if let (Some(ew), Some(es)) = (ck.plain.get(&format!("{name}.fp8")), ck.plain.get(&format!("{name}.fp8_scale"))) {
            let w = ck.read_tensor(ew).map_err(|io| err(format!("reading `{name}.fp8`: {io}")))?;
            let s = ck.read_tensor(es).map_err(|io| err(format!("reading `{name}.fp8_scale`: {io}")))?;
            w_all.extend_from_slice(&w[r0 * k..r1 * k]);
            s_all.extend_from_slice(&s[(r0 / 32) * kt..(r1 / 32) * kt]);
        } else {
            let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
            let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
            let slice = &raw[r0 * k * 2..r1 * k * 2];
            let (w, s) = pack_bf16(n_loc, k, slice).map_err(|fe| err(format!("packing fused `{name}`: {fe}")))?;
            w_all.extend_from_slice(&w);
            s_all.extend_from_slice(&s);
        }
    }
    *bytes_acc += (w_all.len() + s_all.len()) as u64;
    Fp8Weights::new(n_tot, k, &w_all, &s_all).map_err(|fe| err(format!("uploading fused MXFP8 [{n_tot}, {k}]: {fe}")))
}

fn load_raw_bf16_fused_rows(
    ck: &Checkpoint,
    parts: &[(&str, usize, usize, usize)], // (name, n_full, r0, r1)
    cols: usize,
    bytes_acc: &mut u64,
) -> Result<DevBuf, ModelError> {
    let n_tot: usize = parts.iter().map(|&(_, _, r0, r1)| r1 - r0).sum();
    let mut all = Vec::with_capacity(n_tot * cols * 2);
    for &(name, n_full, r0, r1) in parts {
        let e = ck.plain.get(name).ok_or_else(|| err(format!("mistral5: missing tensor `{name}`")))?;
        let raw = ck.read_tensor(e).map_err(|io| err(format!("reading `{name}`: {io}")))?;
        if raw.len() != n_full * cols * 2 {
            return Err(err(format!("mistral5: `{name}` size mismatch: got {}, expected {}", raw.len(), n_full * cols * 2)));
        }
        all.extend_from_slice(&raw[r0 * cols * 2..r1 * cols * 2]);
    }
    *bytes_acc += all.len() as u64;
    DevBuf::from_slice(&all).map_err(|ce| err(format!("uploading fused BF16 [{n_tot}, {cols}]: {ce}")))
}

fn load_gdp(
    ck: &Checkpoint,
    l: usize,
    cfg: &Mistral5Config,
    rank: usize,
    ranks: usize,
    shared_ws: &Arc<Mutex<DevBuf>>,
    bytes_acc: &mut u64,
    exl3_cnt: &mut usize,
) -> Result<GdpWeights, ModelError> {
    let h = cfg.dim;
    let h_full = cfg.gdp_n_heads;
    let h_loc = h_full / ranks;
    let h0 = rank * h_loc;
    let h1 = h0 + h_loc;

    let q_per = cfg.gdp_qk_dim;
    let k_per = cfg.gdp_householder * cfg.gdp_qk_dim;
    let v_per = cfg.gdp_householder * cfg.gdp_v_dim;
    let o_per = cfg.gdp_v_dim;
    let nq = format!("layers.{l}.attention.wq.weight");
    let nk = format!("layers.{l}.attention.wk.weight");
    let nv = format!("layers.{l}.attention.wv.weight");
    let nog = format!("layers.{l}.attention.wo_gate.weight");
    let nb = format!("layers.{l}.attention.w_beta.weight");
    let nd = format!("layers.{l}.attention.w_decay.weight");
    Ok(GdpWeights {
        conn: load_wide_conn(ck, &format!("layers.{l}.attention_connection"), cfg.num_residuals, bytes_acc)?,
        norm: load_raw_bf16(ck, &format!("layers.{l}.attention_norm.weight"), h, bytes_acc)?,
        w_qkvg: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.attention.w_qkvg"),
            h_loc * (q_per + k_per + v_per + o_per),
            h,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_fused_rows(
                ck,
                &[
                    (&nq, h_full * q_per, h0 * q_per, h1 * q_per),
                    (&nk, h_full * k_per, h0 * k_per, h1 * k_per),
                    (&nv, h_full * v_per, h0 * v_per, h1 * v_per),
                    (&nog, h_full * o_per, h0 * o_per, h1 * o_per),
                ],
                h,
                bytes_acc,
            )?,
        },
        wo: match try_load_exl3_trunk(ck, &format!("layers.{l}.attention.wo"), h, h_loc * o_per, shared_ws, bytes_acc, exl3_cnt)?
        {
            Some(w) => w,
            None => load_fp8_col_split(
                ck,
                &format!("layers.{l}.attention.wo.weight"),
                h,
                h_full * o_per,
                h0 * o_per,
                h1 * o_per,
                bytes_acc,
            )?,
        },
        w_bd: load_raw_bf16_fused_rows(
            ck,
            &[(&nb, h_full * cfg.gdp_householder, h0 * cfg.gdp_householder, h1 * cfg.gdp_householder), (&nd, h_full, h0, h1)],
            h,
            bytes_acc,
        )?,
        q_conv1d: load_raw_bf16_rows(
            ck,
            &format!("layers.{l}.attention.q_conv1d.weight"),
            h_full * q_per,
            cfg.gdp_conv_k,
            h0 * q_per,
            h1 * q_per,
            bytes_acc,
        )?,
        k_conv1d: load_raw_bf16_rows(
            ck,
            &format!("layers.{l}.attention.k_conv1d.weight"),
            h_full * k_per,
            cfg.gdp_conv_k,
            h0 * k_per,
            h1 * k_per,
            bytes_acc,
        )?,
        v_conv1d: load_raw_bf16_rows(
            ck,
            &format!("layers.{l}.attention.v_conv1d.weight"),
            h_full * v_per,
            cfg.gdp_conv_k,
            h0 * v_per,
            h1 * v_per,
            bytes_acc,
        )?,
        o_norm: load_raw_bf16_rows(
            ck,
            &format!("layers.{l}.attention.o_norm.weight"),
            h_full * o_per,
            1,
            h0 * o_per,
            h1 * o_per,
            bytes_acc,
        )?,
        a_log: load_raw_bf16_rows(ck, &format!("layers.{l}.attention.decay.A_log"), h_full, 1, h0, h1, bytes_acc)?,
        dt_bias: load_raw_bf16_rows(ck, &format!("layers.{l}.attention.decay.dt_bias"), h_full, 1, h0, h1, bytes_acc)?,
    })
}

fn load_mqa(
    ck: &Checkpoint,
    l: usize,
    cfg: &Mistral5Config,
    rank: usize,
    ranks: usize,
    shared_ws: &Arc<Mutex<DevBuf>>,
    bytes_acc: &mut u64,
    exl3_cnt: &mut usize,
) -> Result<MqaWeights, ModelError> {
    let h = cfg.dim;
    let q_full = cfg.n_heads * cfg.head_dim;
    let q_loc = q_full / ranks;
    let q0 = rank * q_loc;
    let q1 = q0 + q_loc;
    let kv_out = cfg.n_kv_heads * cfg.head_dim;
    let iq_out = cfg.dsa_n_heads * cfg.dsa_head_dim;
    let nq = format!("layers.{l}.attention.wq.weight");
    let nk = format!("layers.{l}.attention.wk.weight");
    let nv = format!("layers.{l}.attention.wv.weight");
    let nik = format!("layers.{l}.attention.indexer.wk.weight");
    Ok(MqaWeights {
        conn: load_wide_conn(ck, &format!("layers.{l}.attention_connection"), cfg.num_residuals, bytes_acc)?,
        norm: load_raw_bf16(ck, &format!("layers.{l}.attention_norm.weight"), h, bytes_acc)?,
        w_qkvk: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.attention.w_qkvk"),
            q_loc + 2 * kv_out + cfg.dsa_head_dim,
            h,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_fused_rows(
                ck,
                &[
                    (&nq, q_full, q0, q1),
                    (&nk, kv_out, 0, kv_out),
                    (&nv, kv_out, 0, kv_out),
                    (&nik, cfg.dsa_head_dim, 0, cfg.dsa_head_dim),
                ],
                h,
                bytes_acc,
            )?,
        },
        wo: match try_load_exl3_trunk(ck, &format!("layers.{l}.attention.wo"), h, q_loc, shared_ws, bytes_acc, exl3_cnt)? {
            Some(w) => w,
            None => load_fp8_col_split(ck, &format!("layers.{l}.attention.wo.weight"), h, q_full, q0, q1, bytes_acc)?,
        },
        indexer: MqaIndexerWeights {
            q_input_norm_w: load_raw_bf16(ck, &format!("layers.{l}.attention.indexer.q_input_norm.weight"), h, bytes_acc)?,
            q_input_norm_b: load_raw_bf16(ck, &format!("layers.{l}.attention.indexer.q_input_norm.bias"), h, bytes_acc)?,
            wq_b: match try_load_exl3_trunk(
                ck,
                &format!("layers.{l}.attention.indexer.wq_b"),
                iq_out,
                h,
                shared_ws,
                bytes_acc,
                exl3_cnt,
            )? {
                Some(w) => w,
                None => load_fp8_from_bf16(ck, &format!("layers.{l}.attention.indexer.wq_b.weight"), iq_out, h, bytes_acc)?,
            },
            k_norm_w: load_raw_bf16(ck, &format!("layers.{l}.attention.indexer.k_norm.weight"), cfg.dsa_head_dim, bytes_acc)?,
            k_norm_b: load_raw_bf16(ck, &format!("layers.{l}.attention.indexer.k_norm.bias"), cfg.dsa_head_dim, bytes_acc)?,
            weights_proj: load_raw_bf16(
                ck,
                &format!("layers.{l}.attention.indexer.weights_proj.weight"),
                cfg.dsa_n_heads * h,
                bytes_acc,
            )?,
        },
    })
}

fn load_expert_proj_by_prefix(ck: &Checkpoint, prefix: &str, bytes_acc: &mut u64) -> Result<Proj, ModelError> {
    let g = ck.load_group(prefix).map_err(|io| err(format!("loading EXL3 `{prefix}`: {io}")))?;
    let p = Proj::exl3_from_group(&g).map_err(|ce| err(format!("uploading EXL3 `{prefix}`: {ce}")))?;
    if !p.is_fastk() {
        return Err(err(format!("mistral5: expert `{prefix}` must be integer-width Mul1 EXL3")));
    }
    *bytes_acc += (g.trellis.len() * 2 + (g.suh.len() + g.svh.len()) * 4) as u64;
    Ok(p)
}

fn load_expert_proj(ck: &Checkpoint, l: usize, e: usize, which: &str, bytes_acc: &mut u64) -> Result<Proj, ModelError> {
    let p1 = format!("layers.{l}.experts.{e}.{which}");
    let p2 = format!("layers.{l}.feed_forward.experts.{e}.{which}");
    let prefix = if ck.groups.contains_key(&p1) {
        p1
    } else if ck.groups.contains_key(&p2) {
        p2
    } else {
        return Err(err(format!("mistral5: missing EXL3 expert group `{p1}` (or `{p2}`)")));
    };
    let g = ck.load_group(&prefix).map_err(|io| err(format!("loading EXL3 `{prefix}`: {io}")))?;
    let p = Proj::exl3_from_group(&g).map_err(|ce| err(format!("uploading EXL3 `{prefix}`: {ce}")))?;
    if !p.is_fastk() {
        return Err(err(format!(
            "mistral5: expert `{prefix}` must be integer-width Mul1 EXL3 (got {:?} {:?})",
            g.group.bits, g.group.codebook
        )));
    }
    *bytes_acc += (g.trellis.len() * 2 + (g.suh.len() + g.svh.len()) * 4) as u64;
    Ok(p)
}

fn load_shortcut_moe(
    ck: &Checkpoint,
    l: usize,
    cfg: &Mistral5Config,
    rank: usize,
    ranks: usize,
    owned_lo: usize,
    owned_hi: usize,
    shared_ws: &Arc<Mutex<DevBuf>>,
    bytes_acc: &mut u64,
    exl3_cnt: &mut usize,
) -> Result<ShortcutMoeWeights, ModelError> {
    let h = cfg.dim;
    let lat = cfg.expert_latent_dim;
    let lat_loc = lat / ranks;
    let l0 = rank * lat_loc;
    let l1 = l0 + lat_loc;
    let inter = cfg.expert_hidden_dim;
    let inter_loc = inter / ranks;
    let i0 = rank * inter_loc;
    let i1 = i0 + inter_loc;

    let mut w1_projs = Vec::with_capacity(M5_EXPERTS);
    let mut w2_projs = Vec::with_capacity(M5_EXPERTS);
    for e in 0..M5_EXPERTS {
        if e >= owned_lo && e < owned_hi {
            w1_projs.push(load_expert_proj(ck, l, e, "w1", bytes_acc)?);
            w2_projs.push(load_expert_proj(ck, l, e, "w2", bytes_acc)?);
        } else {
            w1_projs.push(Proj::Absent);
            w2_projs.push(Proj::Absent);
        }
    }
    let w1_table = M5ExpertTable::new(w1_projs, M5_LATENT_DIM, M5_EXPERT_HIDDEN)
        .map_err(|ce| err(format!("M5ExpertTable w1 L{l}: {ce}")))?;
    let w2_table = M5ExpertTable::new(w2_projs, M5_EXPERT_HIDDEN, M5_LATENT_DIM)
        .map_err(|ce| err(format!("M5ExpertTable w2 L{l}: {ce}")))?;

    Ok(ShortcutMoeWeights {
        sc_read_logit: load_raw_bf16(ck, &format!("layers.{l}.shortcut_moe_reader.read_logit"), cfg.num_residuals, bytes_acc)?,
        sc_pre_norm: load_raw_bf16(ck, &format!("layers.{l}.shortcut_moe_pre_norm.weight"), h, bytes_acc)?,
        ffn_conn: load_wide_conn(ck, &format!("layers.{l}.ffn_connection"), cfg.num_residuals, bytes_acc)?,
        ffn_norm: load_raw_bf16(ck, &format!("layers.{l}.ffn_norm.weight"), h, bytes_acc)?,
        gate: load_raw_bf16(ck, &format!("layers.{l}.gate.weight"), cfg.num_experts * h, bytes_acc)?,
        router_bias: load_raw_f32(ck, &format!("layers.{l}.router_biases"), cfg.num_experts, bytes_acc)?,
        down_proj: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.routed_expert_down_proj"),
            lat,
            h,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_from_bf16(ck, &format!("layers.{l}.routed_expert_down_proj.weight"), lat, h, bytes_acc)?,
        },
        latent_norm: load_raw_bf16(ck, &format!("layers.{l}.routed_expert_norm.weight"), lat, bytes_acc)?,
        up_proj: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.routed_expert_up_proj"),
            h,
            lat_loc,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_col_split(ck, &format!("layers.{l}.routed_expert_up_proj.weight"), h, lat, l0, l1, bytes_acc)?,
        },
        shared_w1: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.shared_experts.w1"),
            inter_loc,
            h,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_row_split(ck, &format!("layers.{l}.shared_experts.w1.weight"), inter, h, i0, i1, bytes_acc)?,
        },
        shared_w2: match try_load_exl3_trunk(
            ck,
            &format!("layers.{l}.shared_experts.w2"),
            h,
            inter_loc,
            shared_ws,
            bytes_acc,
            exl3_cnt,
        )? {
            Some(w) => w,
            None => load_fp8_col_split(ck, &format!("layers.{l}.shared_experts.w2.weight"), h, inter, i0, i1, bytes_acc)?,
        },
        w1_table,
        w2_table,
    })
}

impl Mistral5Weights {
    pub fn load(ck: &Checkpoint, cfg: &Mistral5Config, rank: usize, ranks: usize) -> Result<Self, ModelError> {
        if (ranks != 1 && ranks != 2)
            || M5_EXPERTS % ranks != 0
            || cfg.gdp_n_heads % ranks != 0
            || cfg.n_heads % ranks != 0
            || cfg.hidden_dim % (ranks * 32) != 0
            || cfg.expert_hidden_dim % (ranks * 32) != 0
            || cfg.expert_latent_dim % (ranks * 32) != 0
            || cfg.vocab_size % (ranks * 32) != 0
            || rank >= ranks
        {
            return Err(err(format!("mistral5: invalid TP geometry rank={rank} ranks={ranks}")));
        }
        let per_rank = M5_EXPERTS / ranks;
        let owned_lo = rank * per_rank;
        let owned_hi = owned_lo + per_rank;
        let vocab_local = cfg.vocab_size / ranks;
        let vocab_lo = rank * vocab_local;
        let dense_loc = cfg.hidden_dim / ranks;
        let d0 = rank * dense_loc;
        let d1 = d0 + dense_loc;
        let t0 = Instant::now();
        let mut device_bytes = 0u64;
        let mut exl3_cnt = 0usize;
        let shared_ws =
            Arc::new(Mutex::new(DevBuf::alloc(16 << 20).map_err(|ce| err(format!("allocating shared EXL3 ws: {ce}")))?));

        let tok_embeddings = load_raw_bf16(ck, "tok_embeddings.weight", cfg.vocab_size * cfg.dim, &mut device_bytes)?;
        let readout_logit = load_raw_bf16(ck, "wide_residual_readout.read_logit", cfg.num_residuals, &mut device_bytes)?;
        let final_norm = load_raw_bf16(ck, "norm.weight", cfg.dim, &mut device_bytes)?;
        let output_weight =
            match try_load_exl3_trunk(ck, "output", vocab_local, cfg.dim, &shared_ws, &mut device_bytes, &mut exl3_cnt)? {
                Some(w) => w,
                None => load_fp8_row_split(
                    ck,
                    "output.weight",
                    cfg.vocab_size,
                    cfg.dim,
                    vocab_lo,
                    vocab_lo + vocab_local,
                    &mut device_bytes,
                )?,
            };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for (bi, desc) in cfg.blocks.iter().enumerate() {
            let l = desc.layer_idx;
            let bw = match desc.kind {
                BlockKind::Gdp => {
                    BlockWeights::Gdp(load_gdp(ck, l, cfg, rank, ranks, &shared_ws, &mut device_bytes, &mut exl3_cnt)?)
                }
                BlockKind::DenseFfn => BlockWeights::DenseFfn(DenseFfnWeights {
                    conn: load_wide_conn(ck, &format!("layers.{l}.ffn_connection"), cfg.num_residuals, &mut device_bytes)?,
                    norm: load_raw_bf16(ck, &format!("layers.{l}.ffn_norm.weight"), cfg.dim, &mut device_bytes)?,
                    w1: match try_load_exl3_trunk(
                        ck,
                        &format!("layers.{l}.ffn.ffn.w1"),
                        dense_loc,
                        cfg.dim,
                        &shared_ws,
                        &mut device_bytes,
                        &mut exl3_cnt,
                    )? {
                        Some(w) => w,
                        None => load_fp8_row_split(
                            ck,
                            &format!("layers.{l}.ffn.ffn.w1.weight"),
                            cfg.hidden_dim,
                            cfg.dim,
                            d0,
                            d1,
                            &mut device_bytes,
                        )?,
                    },
                    w2: match try_load_exl3_trunk(
                        ck,
                        &format!("layers.{l}.ffn.ffn.w2"),
                        cfg.dim,
                        dense_loc,
                        &shared_ws,
                        &mut device_bytes,
                        &mut exl3_cnt,
                    )? {
                        Some(w) => w,
                        None => load_fp8_col_split(
                            ck,
                            &format!("layers.{l}.ffn.ffn.w2.weight"),
                            cfg.dim,
                            cfg.hidden_dim,
                            d0,
                            d1,
                            &mut device_bytes,
                        )?,
                    },
                }),
                BlockKind::MqaShortcutMoe => BlockWeights::MqaShortcutMoe {
                    attn: load_mqa(ck, l, cfg, rank, ranks, &shared_ws, &mut device_bytes, &mut exl3_cnt)?,
                    moe: load_shortcut_moe(
                        ck,
                        l,
                        cfg,
                        rank,
                        ranks,
                        owned_lo,
                        owned_hi,
                        &shared_ws,
                        &mut device_bytes,
                        &mut exl3_cnt,
                    )?,
                },
                BlockKind::GdpShortcutMoe => BlockWeights::GdpShortcutMoe {
                    gdp: load_gdp(ck, l, cfg, rank, ranks, &shared_ws, &mut device_bytes, &mut exl3_cnt)?,
                    moe: load_shortcut_moe(
                        ck,
                        l,
                        cfg,
                        rank,
                        ranks,
                        owned_lo,
                        owned_hi,
                        &shared_ws,
                        &mut device_bytes,
                        &mut exl3_cnt,
                    )?,
                },
            };
            blocks.push(bw);
            if (bi + 1) % 8 == 0 || bi + 1 == cfg.blocks.len() {
                eprintln!(
                    "rexl3 event=mistral5_load rank={rank}/{ranks} blocks={}/{} experts={owned_lo}..{owned_hi} exl3_trunk={exl3_cnt} gib={:.2} elapsed_s={:.1}",
                    bi + 1,
                    cfg.blocks.len(),
                    device_bytes as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        let mtp_disabled = std::env::var("REXL3_M5_MTP").as_deref() == Ok("0");
        let mtp = if !mtp_disabled && ck.groups.contains_key("mtp_linear") {
            let h = cfg.dim;
            let q_loc = (cfg.n_heads * cfg.head_dim) / ranks;
            let kv_out = cfg.n_kv_heads * cfg.head_dim;
            let iq_out = cfg.dsa_n_heads * cfg.dsa_head_dim;
            let lat = cfg.expert_latent_dim;
            let lat_loc = lat / ranks;
            let mut w1_projs = Vec::with_capacity(M5_EXPERTS);
            let mut w2_projs = Vec::with_capacity(M5_EXPERTS);
            for e in 0..M5_EXPERTS {
                if e >= owned_lo && e < owned_hi {
                    w1_projs.push(load_expert_proj_by_prefix(ck, &format!("mtp_layers.0.experts.{e}.w1"), &mut device_bytes)?);
                    w2_projs.push(load_expert_proj_by_prefix(ck, &format!("mtp_layers.0.experts.{e}.w2"), &mut device_bytes)?);
                } else {
                    w1_projs.push(Proj::Absent);
                    w2_projs.push(Proj::Absent);
                }
            }
            let w1_table = M5ExpertTable::new(w1_projs, M5_LATENT_DIM, M5_EXPERT_HIDDEN)
                .map_err(|ce| err(format!("Mtp M5ExpertTable w1: {ce}")))?;
            let w2_table = M5ExpertTable::new(w2_projs, M5_EXPERT_HIDDEN, M5_LATENT_DIM)
                .map_err(|ce| err(format!("Mtp M5ExpertTable w2: {ce}")))?;
            let eagle_linear = try_load_exl3_trunk(ck, "mtp_linear", h, 2 * h, &shared_ws, &mut device_bytes, &mut exl3_cnt)?
                .ok_or_else(|| err("mtp_linear EXL3 missing"))?;
            let w_qkvk = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.attention.w_qkvk",
                q_loc + 2 * kv_out + cfg.dsa_head_dim,
                h,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp w_qkvk EXL3 missing"))?;
            let wo =
                try_load_exl3_trunk(ck, "mtp_layers.0.attention.wo", h, q_loc, &shared_ws, &mut device_bytes, &mut exl3_cnt)?
                    .ok_or_else(|| err("mtp wo EXL3 missing"))?;
            let wq_b = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.attention.indexer.wq_b",
                iq_out,
                h,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp indexer.wq_b EXL3 missing"))?;
            let down_proj = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.routed_expert_down_proj",
                lat,
                h,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp down_proj EXL3 missing"))?;
            let up_proj = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.routed_expert_up_proj",
                h,
                lat_loc,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp up_proj EXL3 missing"))?;
            let inter_loc = cfg.expert_hidden_dim / ranks;
            let shared_w1 = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.shared_experts.w1",
                inter_loc,
                h,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp shared_w1 EXL3 missing"))?;
            let shared_w2 = try_load_exl3_trunk(
                ck,
                "mtp_layers.0.shared_experts.w2",
                h,
                inter_loc,
                &shared_ws,
                &mut device_bytes,
                &mut exl3_cnt,
            )?
            .ok_or_else(|| err("mtp shared_w2 EXL3 missing"))?;
            let indexer = MqaIndexerWeights {
                q_input_norm_w: load_raw_bf16(ck, "mtp_layers.0.attention.indexer.q_input_norm.weight", h, &mut device_bytes)?,
                q_input_norm_b: load_raw_bf16(ck, "mtp_layers.0.attention.indexer.q_input_norm.bias", h, &mut device_bytes)?,
                k_norm_w: load_raw_bf16(ck, "mtp_layers.0.attention.indexer.k_norm.weight", cfg.dsa_head_dim, &mut device_bytes)?,
                k_norm_b: load_raw_bf16(ck, "mtp_layers.0.attention.indexer.k_norm.bias", cfg.dsa_head_dim, &mut device_bytes)?,
                wq_b,
                weights_proj: load_raw_bf16(
                    ck,
                    "mtp_layers.0.attention.indexer.weights_proj.weight",
                    cfg.dsa_n_heads * h,
                    &mut device_bytes,
                )?,
            };
            eprintln!(
                "rexl3 event=mistral5_mtp_loaded rank={rank}/{ranks} experts={owned_lo}..{owned_hi} total_gib={:.2}",
                device_bytes as f64 / (1u64 << 30) as f64
            );
            Some(MtpWeights {
                norm_e: load_raw_bf16(ck, "mtp_norm_e.weight", h, &mut device_bytes)?,
                norm_h: load_raw_bf16(ck, "mtp_norm_h.weight", h, &mut device_bytes)?,
                eagle_linear,
                norm: load_raw_bf16(ck, "mtp_norm.weight", h, &mut device_bytes)?,
                attn_norm: load_raw_bf16(ck, "mtp_layers.0.attention_norm.weight", h, &mut device_bytes)?,
                w_qkvk,
                wo,
                indexer,
                ffn_norm: load_raw_bf16(ck, "mtp_layers.0.ffn_norm.weight", h, &mut device_bytes)?,
                gate: load_raw_bf16(ck, "mtp_layers.0.gate.weight", cfg.num_experts * h, &mut device_bytes)?,
                router_bias: load_raw_f32(ck, "mtp_layers.0.router_biases", cfg.num_experts, &mut device_bytes)?,
                down_proj,
                latent_norm: load_raw_bf16(ck, "mtp_layers.0.routed_expert_norm.weight", lat, &mut device_bytes)?,
                up_proj,
                shared_w1,
                shared_w2,
                w1_table,
                w2_table,
            })
        } else {
            None
        };

        Ok(Self { tok_embeddings, readout_logit, final_norm, output_weight, vocab_lo, vocab_local, blocks, mtp, device_bytes })
    }
}
