//! Inkling-2-Mini DSpark speculative drafter (`mtp.safetensors`).
//!
//! 3 dense transformer layers (layers 0 & 2 sliding-window `w = 1024`, layer 1 full attention) reading the 4 target hidden taps
//! `[5, 23, 41, 48]` via `gb_inkling2_mix_rmsnorm`, `mask_embed` for block positions `1..block_size`, dense SwiGLU (`inter = 9216`),
//! and the Markov RNN head sharing the target's EXL3 `unembed` + softcap 30 over `unpadded_vocab = 200,058`.
//!
//! The head reads the 4-bit unembed ONCE a round (the drafted rows' base logits in one call); each step adds its Markov correction over the
//! whole vocabulary through the bf16 fold `unembed(hidden_out)` built at load ([`build_fold`]; the reference's fold), half the bytes of
//! the head. (A base top-k would be cheaper but misses the corrected pick too often: the correction is large.) A sampled request's picks are the TARGET's keyed draw over the corrected candidates (`gb_spec::draft_pick`,
//! `REXL3_INKLING2_DRAFT_NOISE=0|1`), a greedy one's the argmax. Proposals only: `drafted == serial` holds for any pick.
//!
//! The context is per position. Every forward absorbs the drafter's K/V of each row it runs ([`absorb_taps`], from that row's taps)
//! into the slot's drafter caches (`DsparkState::k_caches`), so a draft attends over the whole committed prefix. A draft round is
//! device-only ([`propose_slot`]): one host sync, at its end, reads the drafts back.

use super::alloc::{DsparkState, Scratch, SWA_RING_TOKENS};
use super::config::Inkling2Config;
use super::device::{DeviceLinear, DsparkDeviceWeights};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::glue;
use gb_cuda::inkling2_loop::{self, DraftKeyed, KvFmt, DRAFT_CANDIDATES};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_sampling::Sampling;
use gb_spec::DraftPick;

/// Draft block length (`block_size = 8`: 1 anchor + 7 drafted tokens).
pub const DRAFT_BLOCK: usize = 8;
/// Maximum number of speculative tokens proposed per round (`block_size - 1`).
pub const MAX_DRAFTS: usize = DRAFT_BLOCK - 1;

/// Working scratch buffers dedicated to the 3-layer DSpark drafter. The block buffers hold `<= DRAFT_BLOCK` rows; the context buffers
/// hold `max_rows` rows (one absorbed pass).
pub struct DsparkScratch {
    /// Rows the context buffers hold: the most one absorbed pass takes.
    pub max_rows: usize,
    pub x: DevBuf,
    pub normed: DevBuf,
    /// The Markov RNN's `f_rnn`: the mixed tap row of the slot's last committed taps, `[1, H]`.
    pub f_tap: DevBuf,
    pub q: DevBuf,
    pub k: DevBuf,
    pub v: DevBuf,
    pub attn_out: DevBuf,
    pub mlp_g: DevBuf,
    pub mlp_u: DevBuf,
    pub mlp_a: DevBuf,
    pub mlp_o: DevBuf,
    /// The Markov RNN's previous token, i32 `[1]`: set once per round, then advanced on the device by `copy_i32_to_slot`.
    pub rnn_prev_tok: DevBuf,
    pub rnn_state_next: DevBuf,
    pub rnn_latent: DevBuf,
    /// The mixed tap features of the absorbed rows, `[max_rows, H]`, one layer at a time.
    pub ctx_f_tap: DevBuf,
    /// The absorbed rows' context K and V, `[max_rows, kv_dim]`: roped at their absolute positions before they are written.
    pub ctx_k: DevBuf,
    pub ctx_v: DevBuf,
    /// Block attention output, `[block, heads * head_dim]`: the o_proj input.
    pub attn_heads: DevBuf,
    /// The Markov RNN input stack `[state | markov_w1[prev] | hidden | f_rnn]`, `[2 * rank + 2 * hidden]`.
    pub rnn_z: DevBuf,
    /// The quantised `rnn_proj` output `[3 * rank]` (gate | candidate | output).
    pub rnn_proj_out: DevBuf,
    /// An all-zero Markov RNN state, `[rank]` BF16: copied into the slot's state at the start of every round.
    pub rnn_zero: DevBuf,
    /// The round's drafts, i32 `[MAX_DRAFTS]`, written on the device and read back once.
    pub draft_ids: DevBuf,
    /// The Markov head folded into the target head, bf16 `[rank, lm_head_width]`: row `j` is `unembed(hidden_out(e_j))`, so a step's
    /// correction of token `v` is `fold[:, v] . latent` (the reference's fold; built once by [`build_fold`]).
    pub fold: DevBuf,
    /// One step's corrected, softcapped logits over the vocabulary, f32 `[lm_head_width]`.
    pub step_logits: DevBuf,
    /// `unembed(hidden_out.bias)`, f32 `[lm_head_width]`.
    pub fold_b: DevBuf,
    /// Whether [`build_fold`] has filled `fold` / `fold_b` (a round is refused before it).
    pub fold_ready: bool,
}

impl DsparkScratch {
    pub fn alloc(cfg: &Inkling2Config, max_rows: usize) -> Result<Self, CudaError> {
        let m = &cfg.mtp;
        let h = cfg.hidden;
        let b = DRAFT_BLOCK;
        let rows = max_rows.max(1);
        let q_dim = m.heads * m.head_dim;
        let kv_dim = m.kv_heads * m.head_dim;
        let rank = m.markov_rank;
        Ok(Self {
            max_rows: rows,
            x: DevBuf::zeroed_view(b * h * 2)?,
            normed: DevBuf::zeroed_view(b * h * 2)?,
            f_tap: DevBuf::zeroed_view(h * 2)?,
            q: DevBuf::zeroed_view(b * q_dim * 2)?,
            k: DevBuf::zeroed_view(b * kv_dim * 2)?,
            v: DevBuf::zeroed_view(b * kv_dim * 2)?,
            attn_out: DevBuf::zeroed_view(b * h * 2)?,
            mlp_g: DevBuf::zeroed_view(b * m.intermediate * 2)?,
            mlp_u: DevBuf::zeroed_view(b * m.intermediate * 2)?,
            mlp_a: DevBuf::zeroed_view(b * m.intermediate * 2)?,
            mlp_o: DevBuf::zeroed_view(b * h * 2)?,
            rnn_prev_tok: DevBuf::zeroed(4)?,
            rnn_state_next: DevBuf::zeroed(rank * 2)?,
            rnn_latent: DevBuf::zeroed(rank * 2)?,
            ctx_f_tap: DevBuf::zeroed_view(rows * h * 2)?,
            ctx_k: DevBuf::zeroed_view(rows * kv_dim * 2)?,
            ctx_v: DevBuf::zeroed_view(rows * kv_dim * 2)?,
            attn_heads: DevBuf::zeroed_view(b * q_dim * 2)?,
            rnn_z: DevBuf::zeroed_view((2 * rank + 2 * h) * 2)?,
            rnn_proj_out: DevBuf::zeroed_view(3 * rank * 2)?,
            rnn_zero: DevBuf::zeroed(rank * 2)?,
            draft_ids: DevBuf::zeroed(MAX_DRAFTS * 4)?,
            fold: DevBuf::zeroed_view(rank * cfg.lm_head_width() * 2)?,
            step_logits: DevBuf::zeroed_view(cfg.lm_head_width() * 4)?,
            fold_b: DevBuf::zeroed_view(cfg.lm_head_width() * 4)?,
            fold_ready: false,
        })
    }

    /// Device bytes [`DsparkScratch::alloc`] takes (priced by the engine with the scratch; the fold table is most of it).
    pub fn bytes(cfg: &Inkling2Config, max_rows: usize) -> u64 {
        let m = &cfg.mtp;
        let (h, b, rows, rank) = (cfg.hidden, DRAFT_BLOCK, max_rows.max(1), m.markov_rank);
        let (q_dim, kv_dim) = (m.heads * m.head_dim, m.kv_heads * m.head_dim);
        // the bf16 buffers of `alloc`, element for element: x, normed, attn_out, mlp_o; f_tap; q, attn_heads; k, v; mlp_g, mlp_u,
        // mlp_a; rnn_state_next, rnn_latent, rnn_zero; ctx_f_tap; ctx_k, ctx_v; rnn_z; rnn_proj_out
        let bf16 = 2
            * (4 * b * h
                + 2 * h
                + 2 * b * q_dim
                + 2 * b * kv_dim
                + 3 * b * m.intermediate
                + 3 * rank
                + rows * h
                + 2 * rows * kv_dim
                + (2 * rank + 2 * h)
                + 3 * rank);
        let fold = (2 * rank + 4 + 4) * cfg.lm_head_width(); // fold (bf16), fold_b and step_logits (f32)
        (bf16 + 4 + MAX_DRAFTS * 4 + fold) as u64 // + rnn_prev_tok, draft_ids
    }
}

/// Fill the fold tables of `ds_scratch` from the draft's `hidden_out` and the target's `unembed`, with the serving arithmetic itself:
/// `hidden_out` run on the rank's unit vectors gives its columns (bf16, as a step's `hidden_out(latent)` is), and the EXL3 unembed run on
/// them gives `fold` row by row; `fold_b = unembed(hidden_out.bias)`. A step's base plus correction is then the unembed of
/// `hidden + hidden_out(latent) + bias` without the bf16 rounding of that sum, which the reference does not take either (it adds the
/// correction in logit space). Once at load; syncs the stream.
pub fn build_fold(
    cfg: &Inkling2Config,
    ds_w: &DsparkDeviceWeights,
    unembed: &Exl3Weights,
    ds_scratch: &mut DsparkScratch,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let (h, rank, padded_v) = (cfg.hidden, cfg.mtp.markov_rank, cfg.lm_head_width());
    let mut ident = vec![0u16; rank * rank];
    for j in 0..rank {
        ident[j * rank + j] = 0x3F80; // bf16 1.0
    }
    // views into blocks (not allocations of their own): `linear_rows` and the loop below take row windows of them with `subview`
    let mut ident_buf = DevBuf::zeroed_view(rank * rank * 2)?;
    ident_buf.upload(&ident)?;
    let ident = ident_buf;
    let mut cols = DevBuf::zeroed_view(rank * h * 2)?;
    // the unembed's f32 rows, then bf16 (the table is read once a step over the whole vocabulary: half the bytes)
    let fold32 = DevBuf::zeroed_view(rank * padded_v * 4)?;
    // the zeroing and the copy above are on the legacy default stream, which `st` (non-blocking) does not wait for: a late
    // memset could land over a kernel's output
    gb_cuda::rt::device_sync()?;
    linear_rows(&ds_w.hidden_out, &ident, &mut cols, rank, ws, st)?;
    for off in (0..rank).step_by(MAX_DECODE_ROWS) {
        let len = (rank - off).min(MAX_DECODE_ROWS);
        let x = cols.subview(off * h * 2, len * h * 2);
        let mut y = fold32.subview(off * padded_v * 4, len * padded_v * 4);
        unembed.forward_any(&x, &mut y, len, Dtype::BF16, Dtype::F32, ws, st)?;
    }
    inkling2_loop::cast_f32_to_bf16(&fold32, &mut ds_scratch.fold, rank * padded_v, st)?;
    unembed.forward_any(&ds_w.hidden_out_bias, &mut ds_scratch.fold_b, 1, Dtype::BF16, Dtype::F32, ws, st)?;
    st.sync()?;
    ds_scratch.fold_ready = true;
    Ok(())
}

/// The keyed record of a round: `Some((sampling, len))` from a sampled request whose drafter keys its picks (`len` = the sequence's length,
/// so draft `k` is verified at `gb_spec::draft_position(len, k)`); `None` or a greedy request picks the argmax.
pub fn draft_keying(keying: Option<(&Sampling, usize)>, pick: DraftPick) -> DraftKeyed {
    match keying {
        Some((s, len)) if pick.is_keyed() && s.temperature > 0.0 => DraftKeyed {
            seed: s.seed,
            first_position: gb_spec::draft_position(len, 0),
            temperature: s.temperature,
            top_p: s.top_p,
            min_p: s.min_p,
            top_k: i32::try_from(s.top_k).unwrap_or(i32::MAX),
            keyed: 1,
        },
        _ => DraftKeyed::default(),
    }
}

/// A linear over `rows` rows of `x` (bf16) into `y`. An EXL3 linear takes at most [`MAX_DECODE_ROWS`] rows per call on the decode path,
/// so a longer span runs as windows of that many rows (row invariant, as `exl3_forward_batched` in `model.rs`).
fn linear_rows(
    lin: &DeviceLinear,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows <= MAX_DECODE_ROWS || !matches!(lin, DeviceLinear::Exl3(_)) {
        return lin.forward_bf16(x, y, rows, ws, st);
    }
    let (x_row, y_row) = (lin.k() * 2, lin.n() * 2);
    for off in (0..rows).step_by(MAX_DECODE_ROWS) {
        let len = (rows - off).min(MAX_DECODE_ROWS);
        let xs = x.subview(off * x_row, len * x_row);
        let mut ys = y.subview(off * y_row, len * y_row);
        lin.forward_bf16(&xs, &mut ys, len, ws, st)?;
    }
    Ok(())
}

/// Absorb the drafter's context K/V of `rows` rows of one pass, into the slot caches, from the rows' own taps.
///
/// `tap_hiddens` is the pass's `[rows, taps, H]` tap block; `positions` (i32 `[rows]`) are the rows' absolute positions and `slot_ids`
/// (i32 `[rows]`) their slots. Per drafter layer `l`: `ctx = mix_rmsnorm(taps, fuse_alpha[l], dflare_norm[l])`, then `k_proj_ctx` and
/// `v_proj_ctx`, the QK-norm and RoPE of K at the absolute position, and `kv_write` into the layer's cache. The K/V are written at
/// absolute positions through `block_table`: the full layer maps them through `full_block_table`, the sliding layers through
/// `swa_block_table`, whose rows are the slot's `SWA_RING_PAGES`-page ring (page `p` lives at ring page `p % SWA_RING_PAGES`).
///
/// Device-only: no host sync and no allocation, so a one-row pass captures it into its decode graph. `exl3_ws` is the shared EXL3
/// workspace of the scratch.
#[allow(clippy::too_many_arguments)]
pub fn absorb_taps(
    cfg: &Inkling2Config,
    ds_w: &DsparkDeviceWeights,
    ds_state: &mut DsparkState,
    ds_scratch: &mut DsparkScratch,
    tap_hiddens: &DevBuf,
    positions: &DevBuf,
    slot_ids: &DevBuf,
    full_block_table: &DevBuf,
    swa_block_table: &DevBuf,
    max_pages: usize,
    exl3_ws: &mut DevBuf,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if rows > ds_scratch.max_rows {
        return Err(CudaError(1));
    }
    let m = &cfg.mtp;
    let h = cfg.hidden;
    let eps = m.rms_norm_eps as f32;
    let theta = m.rope_theta as f32;
    let taps_n = m.target_layer_ids.len();
    let kv_heads = m.kv_heads;
    for (l, lw) in ds_w.layers.iter().enumerate() {
        inkling2_loop::mix_rmsnorm(
            tap_hiddens,
            &ds_w.fuse_alpha_rows[l],
            &lw.dflare_norm,
            &mut ds_scratch.ctx_f_tap,
            rows,
            taps_n,
            h,
            eps,
            st,
        )?;
        linear_rows(&lw.k_proj_ctx, &ds_scratch.ctx_f_tap, &mut ds_scratch.ctx_k, rows, exl3_ws, st)?;
        linear_rows(&lw.v_proj_ctx, &ds_scratch.ctx_f_tap, &mut ds_scratch.ctx_v, rows, exl3_ws, st)?;
        inkling2_loop::rope_rmsnorm_bf16(
            &mut ds_scratch.ctx_k,
            &lw.k_norm_ctx,
            Some(positions),
            0,
            rows,
            kv_heads,
            eps,
            theta,
            st,
        )?;
        let bt = if m.local_layer_ids.contains(&l) { swa_block_table } else { full_block_table };
        inkling2_loop::kv_write(
            &ds_scratch.ctx_k,
            &ds_scratch.ctx_v,
            slot_ids,
            positions,
            bt,
            &mut ds_state.k_caches[l],
            &mut ds_state.v_caches[l],
            rows,
            kv_heads,
            max_pages,
            KvFmt::Bf16,
            st,
        )?;
    }
    Ok(())
}

/// The drafter's attention kernel (`REXL3_INKLING2_DRAFT_ATTN`): `split` (unset, the default) is
/// [`inkling2_loop::dspark_block_attn_split`] in its key-per-lane form, `split1` the same splits folded key by key, `serial` the
/// one-warp-per-(head, row) scan [`inkling2_loop::dspark_block_attn`]. Read once. Each moves only the proposals (acceptance), never a
/// committed token.
pub fn draft_attn_split() -> bool {
    static FORM: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let form = *FORM.get_or_init(|| {
        let f = draft_attn_from(std::env::var("REXL3_INKLING2_DRAFT_ATTN").ok().as_deref()).unwrap_or_else(|e| panic!("{e}"));
        if f > 0 {
            if let Err(e) = inkling2_loop::set_dspark_split_form(f) {
                panic!("inkling2: drafter attention form {f} not set: {e:?}");
            }
        }
        f
    });
    form > 0
}

/// [`draft_attn_split`]'s parse: `split` (or unset / empty) is 2, `split1` 1, `serial` 0, anything else refused by name.
pub fn draft_attn_from(v: Option<&str>) -> Result<u8, String> {
    match v.map(str::trim) {
        None | Some("") | Some("split") => Ok(2),
        Some("split1") => Ok(1),
        Some("serial") => Ok(0),
        Some(o) => Err(format!("REXL3_INKLING2_DRAFT_ATTN={o:?}: expected `split`, `split1` or `serial`")),
    }
}

/// Propose up to `max_drafts.min(MAX_DRAFTS)` speculative tokens for `slot`, from its committed prefix and its last token.
///
/// Mirrors `dspark.py` `InklingMTP.draft`. The committed prefix is `ctx_len` positions (`[0, ctx_len)`, the slot's `seq_len`), absorbed
/// into the drafter caches by [`absorb_taps`]; the anchor (`last_token`) sits at position `ctx_len`, and block row `j` at `ctx_len + j`.
/// Rejected rows beyond `ctx_len` are never read. Block rows are always the full `block_size` (anchor `embed_norm(embed(anchor))` at
/// row 0, `mask_embed` rows 1..). The Markov RNN state starts from zeros each round, and step `j` reads block row `j + 1`.
///
/// `keyed` is the round's pick record ([`draft_keying`]). Refused before [`build_fold`] has run.
///
/// Device-only: no host round trip until the single read of the drafts at the end. The block K/V are attended from the block's own
/// buffers and are not written to the caches, so a round leaves the caches as the absorbed prefix left them.
#[allow(clippy::too_many_arguments)]
pub fn propose_slot(
    cfg: &Inkling2Config,
    ds_w: &DsparkDeviceWeights,
    ds_state: &mut DsparkState,
    ds_scratch: &mut DsparkScratch,
    embed: &DevBuf,
    embed_norm: &DevBuf,
    unembed: &Exl3Weights,
    scratch: &mut Scratch,
    full_block_table: &DevBuf,
    swa_block_table: &DevBuf,
    max_pages: usize,
    n_slots: usize,
    slot: usize,
    ctx_len: usize,
    last_token: u32,
    max_drafts: usize,
    keyed: &DraftKeyed,
    part: &mut DevBuf,
    st: &Stream,
) -> Result<Vec<u32>, CudaError> {
    let n_draft = max_drafts.min(MAX_DRAFTS);
    if n_draft == 0 {
        return Ok(Vec::new());
    }
    if !ds_scratch.fold_ready {
        return Err(CudaError(1));
    }
    let m = &cfg.mtp;
    let h = cfg.hidden;
    let eps = m.rms_norm_eps as f32;
    let block_rows = DRAFT_BLOCK;
    let taps_n = m.target_layer_ids.len();
    let (heads, kv_heads) = (m.heads, m.kv_heads);
    let theta = m.rope_theta as f32;
    let rank = m.markov_rank;
    let rank_bytes = rank * 2;
    let padded_v = cfg.lm_head_width();

    // The anchor token goes up on the stream (ordered, no host wait). The host copy outlives the round's final sync.
    let anchor = [last_token as i32];
    unsafe {
        st.memcpy_h2d_async(scratch.token_ids.ptr(), anchor.as_ptr() as *const u8, 4)?;
        st.memcpy_h2d_async(ds_scratch.rnn_prev_tok.ptr(), anchor.as_ptr() as *const u8, 4)?;
    }

    // Row 0 = embed_norm(embed(anchor)) (the drafter's `_embed` is the target's embed_norm(embed(ids))); rows 1.. = mask_embed.
    unsafe {
        glue::embed(embed.ptr(), scratch.token_ids.ptr(), ds_scratch.x.ptr(), 1, h, cfg.vocab, st)?;
    }
    let row0 = ds_scratch.x.subview(0, h * 2);
    inkling2_loop::rmsnorm(&row0, embed_norm, &mut ds_scratch.normed, 1, h, eps, st)?;
    ds_scratch.x.copy_from_at(0, &ds_scratch.normed, 0, h * 2, st)?;
    for r in 1..block_rows {
        ds_scratch.x.copy_from_at(r * h * 2, &ds_w.mask_embed, 0, h * 2, st)?;
    }

    // The slot's latest committed taps: the Markov RNN's context (`f_rnn`) reads them.
    let tap_bytes = taps_n * h * 2;
    let tap_view = ds_state.last_taps.subview(slot * tap_bytes, tap_bytes);

    for (l, lw) in ds_w.layers.iter().enumerate() {
        let local = m.local_layer_ids.contains(&l);
        let (window, bt) = if local { (m.sliding_window, swa_block_table) } else { (0, full_block_table) };
        inkling2_loop::rmsnorm(&ds_scratch.x, &lw.input_layernorm, &mut ds_scratch.normed, block_rows, h, eps, st)?;
        linear_rows(&lw.q_proj, &ds_scratch.normed, &mut ds_scratch.q, block_rows, &mut scratch.exl3_ws, st)?;
        linear_rows(&lw.k_proj, &ds_scratch.normed, &mut ds_scratch.k, block_rows, &mut scratch.exl3_ws, st)?;
        linear_rows(&lw.v_proj, &ds_scratch.normed, &mut ds_scratch.v, block_rows, &mut scratch.exl3_ws, st)?;
        // QK-norm + RoPE at the block's absolute positions `ctx_len + j`.
        inkling2_loop::rope_rmsnorm_bf16(&mut ds_scratch.q, &lw.q_norm, None, ctx_len, block_rows, heads, eps, theta, st)?;
        inkling2_loop::rope_rmsnorm_bf16(&mut ds_scratch.k, &lw.k_norm, None, ctx_len, block_rows, kv_heads, eps, theta, st)?;
        // Block attention over [the slot's absorbed context `0..ctx_len` ; the block], on the device: the split kernel (each K/V tile
        // read once for every block row and head of a group) unless `REXL3_INKLING2_DRAFT_ATTN=serial` asks for the one-warp scan.
        if draft_attn_split() {
            inkling2_loop::dspark_block_attn_split(
                &ds_scratch.q,
                &ds_scratch.k,
                &ds_scratch.v,
                &ds_state.k_caches[l],
                &ds_state.v_caches[l],
                bt,
                &mut ds_scratch.attn_heads,
                part,
                slot,
                ctx_len,
                block_rows,
                heads,
                kv_heads,
                window,
                SWA_RING_TOKENS,
                max_pages,
                n_slots,
                st,
            )?;
        } else {
            inkling2_loop::dspark_block_attn(
                &ds_scratch.q,
                &ds_scratch.k,
                &ds_scratch.v,
                &ds_state.k_caches[l],
                &ds_state.v_caches[l],
                bt,
                &mut ds_scratch.attn_heads,
                slot,
                ctx_len,
                block_rows,
                heads,
                kv_heads,
                window,
                SWA_RING_TOKENS,
                max_pages,
                n_slots,
                st,
            )?;
        }
        linear_rows(&lw.o_proj, &ds_scratch.attn_heads, &mut ds_scratch.attn_out, block_rows, &mut scratch.exl3_ws, st)?;
        unsafe {
            glue::add(ds_scratch.x.ptr(), ds_scratch.attn_out.ptr(), ds_scratch.x.ptr(), block_rows * h, st)?;
        }
        // Dense SwiGLU MLP (inter = 9216) + residual.
        inkling2_loop::rmsnorm(&ds_scratch.x, &lw.post_attention_layernorm, &mut ds_scratch.normed, block_rows, h, eps, st)?;
        linear_rows(&lw.gate_proj, &ds_scratch.normed, &mut ds_scratch.mlp_g, block_rows, &mut scratch.exl3_ws, st)?;
        linear_rows(&lw.up_proj, &ds_scratch.normed, &mut ds_scratch.mlp_u, block_rows, &mut scratch.exl3_ws, st)?;
        unsafe {
            glue::swiglu(
                ds_scratch.mlp_g.ptr(),
                ds_scratch.mlp_u.ptr(),
                ds_scratch.mlp_a.ptr(),
                block_rows * m.intermediate,
                st,
            )?;
        }
        linear_rows(&lw.down_proj, &ds_scratch.mlp_a, &mut ds_scratch.mlp_o, block_rows, &mut scratch.exl3_ws, st)?;
        unsafe {
            glue::add(ds_scratch.x.ptr(), ds_scratch.mlp_o.ptr(), ds_scratch.x.ptr(), block_rows * h, st)?;
        }
    }

    // Final norm on the block rows, and the Markov head's tap mix of the slot's last taps.
    inkling2_loop::rmsnorm(&ds_scratch.x, &ds_w.norm, &mut ds_scratch.normed, block_rows, h, eps, st)?;
    inkling2_loop::mix_rmsnorm(
        &tap_view,
        &ds_w.fuse_alpha_rows[m.layers],
        &ds_w.markov_dflare_norm,
        &mut ds_scratch.f_tap,
        1,
        taps_n,
        h,
        eps,
        st,
    )?;

    // The base logits of the drafted rows `1..=n_draft` in ONE unembed (the 4-bit head read once a round, not once a step). The softcap
    // comes after the Markov correction, as the reference adds it (`add_softcap`).
    let rows_in = ds_scratch.normed.subview(h * 2, n_draft * h * 2);
    unembed.forward_any(&rows_in, &mut scratch.logits, n_draft, Dtype::BF16, Dtype::F32, &mut scratch.exl3_ws, st)?;
    // a step's candidates: the argmax alone, or for a keyed pick the candidates the target's sampler reads (top_k + MARGIN, at most 64)
    let cands = if keyed.keyed != 0 {
        let want = if keyed.top_k > 0 { keyed.top_k as usize + gb_sampling::MARGIN } else { DRAFT_CANDIDATES };
        want.clamp(1, DRAFT_CANDIDATES).min(cfg.unpadded_vocab)
    } else {
        1
    };

    // Sequential Markov RNN rollout for `n_draft` tokens, all on the stream. `dspark.py`: `state = hidden.new_zeros(...)` each round.
    let mut rnn_cur = ds_state.rnn_state.subview(slot * rank_bytes, rank_bytes);
    rnn_cur.copy_from(&ds_scratch.rnn_zero, rank_bytes, st)?;
    for step in 0..n_draft {
        let row_hidden = ds_scratch.normed.subview((step + 1) * h * 2, h * 2);
        match &ds_w.rnn_proj {
            DeviceLinear::Bf16 { weight: proj_w, .. } => {
                inkling2_loop::mtp_rnn_step(
                    &rnn_cur,
                    &ds_scratch.rnn_prev_tok,
                    &ds_w.markov_w1,
                    &row_hidden,
                    &ds_scratch.f_tap,
                    proj_w,
                    Some(&ds_w.rnn_proj_bias),
                    &mut ds_scratch.rnn_state_next,
                    &mut ds_scratch.rnn_latent,
                    1,
                    cfg.vocab,
                    rank,
                    h,
                    st,
                )?;
                rnn_cur.copy_from(&ds_scratch.rnn_state_next, rank_bytes, st)?;
            }
            DeviceLinear::Exl3(_) => {
                // The stacked input `[state | markov_w1[prev] | hidden | f_rnn]`, the quantised `rnn_proj`, its bias, then the gates.
                inkling2_loop::mtp_rnn_pack_z(
                    &rnn_cur,
                    &ds_scratch.rnn_prev_tok,
                    &ds_w.markov_w1,
                    &row_hidden,
                    &ds_scratch.f_tap,
                    &mut ds_scratch.rnn_z,
                    cfg.vocab,
                    rank,
                    h,
                    st,
                )?;
                ds_w.rnn_proj.forward_bf16(&ds_scratch.rnn_z, &mut ds_scratch.rnn_proj_out, 1, &mut scratch.exl3_ws, st)?;
                unsafe {
                    glue::add(
                        ds_scratch.rnn_proj_out.ptr(),
                        ds_w.rnn_proj_bias.ptr(),
                        ds_scratch.rnn_proj_out.ptr(),
                        3 * rank,
                        st,
                    )?;
                }
                inkling2_loop::mtp_rnn_gates(
                    &ds_scratch.rnn_proj_out,
                    &rnn_cur,
                    &mut ds_scratch.rnn_state_next,
                    &mut ds_scratch.rnn_latent,
                    rank,
                    st,
                )?;
                rnn_cur.copy_from(&ds_scratch.rnn_state_next, rank_bytes, st)?;
            }
        }
        // This step's Markov correction over the WHOLE vocabulary (it moves the pick far from the base top: a base top-64 misses the
        // corrected pick in 6-47% of steps, measured), the softcap, then the step's candidates and the pick (argmax, or the target's keyed
        // draw for a sampled request): it is the next step's `prev` (on the device) and this step's draft (in `draft_ids`).
        let base_row = scratch.logits.subview(step * padded_v * 4, padded_v * 4);
        inkling2_loop::dspark_markov_logits(
            &base_row,
            &ds_scratch.fold,
            &ds_scratch.fold_b,
            &ds_scratch.rnn_latent,
            rank,
            padded_v,
            cfg.unpadded_vocab,
            cfg.final_logit_softcapping as f32,
            &mut ds_scratch.step_logits,
            st,
        )?;
        inkling2_loop::topk_f32(
            &ds_scratch.step_logits,
            &mut scratch.topk_ids,
            &mut scratch.topk_vals,
            1,
            padded_v,
            cfg.unpadded_vocab,
            cands,
            st,
        )?;
        inkling2_loop::dspark_markov_pick(
            &scratch.topk_ids,
            &scratch.topk_vals,
            cands,
            None,
            cfg.unpadded_vocab,
            keyed,
            step,
            &mut ds_scratch.rnn_prev_tok,
            &mut ds_scratch.draft_ids,
            st,
        )?;
    }

    // The one host sync of the round: the drafts come back here.
    st.sync()?;
    let mut ids = vec![0i32; n_draft];
    ds_scratch.draft_ids.download_range(0, &mut ids)?;
    Ok(ids.into_iter().map(|t| t.max(0) as u32).collect())
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Host reference for the DFlash block pass (`dspark.py` `InklingMTP._block_forward`, `rnn_gates`, `draft`). These are the equations the
// device path must reproduce; the CPU tests pin them. f32 throughout, no device.

/// `dspark.py` `_rope`: neox-style rotary embedding of one head vector `x` (length `head_dim`) at absolute position `pos`.
pub fn rope_host(x: &mut [f32], pos: usize, theta: f32) {
    let hd = x.len();
    let half = hd / 2;
    for i in 0..half {
        let inv = 1.0f64 / (theta as f64).powf((2 * i) as f64 / hd as f64);
        let (s, c) = (pos as f64 * inv).sin_cos();
        let (x1, x2) = (x[i] as f64, x[i + half] as f64);
        x[i] = (x1 * c - x2 * s) as f32;
        x[i + half] = (x2 * c + x1 * s) as f32;
    }
}

/// One DFlash layer's attention over `[context ; block]` (`dspark.py` `_block_forward`). `q` is `[block, heads * head_dim]` (q-normed and
/// roped at positions `ctx..ctx+block`), `k` and `v` are `[ctx + block, kv_heads * head_dim]` (the context rows first, then the block's;
/// `k` roped at its own positions). Attention is non-causal over all `ctx + block` keys; a sliding layer keeps only keys with
/// `q_pos - k_pos < window` (the upper bound alone, as the reference masks). Head `h` reads kv head `h / (heads / kv_heads)`.
/// Returns `[block, heads * head_dim]`, head-major within a row.
#[allow(clippy::too_many_arguments)]
pub fn block_attention_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ctx: usize,
    block: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let keys = ctx + block;
    let (qd, kvd) = (heads * head_dim, kv_heads * head_dim);
    assert!(kv_heads > 0 && heads % kv_heads == 0, "heads must be a multiple of kv_heads");
    assert!(q.len() == block * qd && k.len() == keys * kvd && v.len() == keys * kvd, "attention shapes");
    let rep = heads / kv_heads;
    let scale = (head_dim as f32).powf(-0.5);
    let mut out = vec![0f32; block * qd];
    let mut scores = vec![0f32; keys];
    for j in 0..block {
        let q_pos = ctx + j;
        for h in 0..heads {
            let kvh = h / rep;
            let qv = &q[j * qd + h * head_dim..j * qd + (h + 1) * head_dim];
            let mut m = f32::NEG_INFINITY;
            for (p, s) in scores.iter_mut().enumerate() {
                let allowed = window.is_none_or(|w| (q_pos as i64 - p as i64) < w as i64);
                *s = if allowed {
                    let kv = &k[p * kvd + kvh * head_dim..p * kvd + (kvh + 1) * head_dim];
                    qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale
                } else {
                    f32::NEG_INFINITY
                };
                m = m.max(*s);
            }
            let mut denom = 0f32;
            for s in scores.iter_mut() {
                *s = if s.is_finite() { (*s - m).exp() } else { 0.0 };
                denom += *s;
            }
            let o = &mut out[j * qd + h * head_dim..j * qd + (h + 1) * head_dim];
            for (p, &w) in scores.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let vv = &v[p * kvd + kvh * head_dim..p * kvd + (kvh + 1) * head_dim];
                for (oi, vi) in o.iter_mut().zip(vv) {
                    *oi += w / denom * vi;
                }
            }
        }
    }
    out
}

/// `dspark.py` `rnn_gates` over one row: `proj` is `[gate | candidate | output]`, each `rank` wide. `gate = sigmoid(proj[..R])` is NOT
/// inverted: `state' = gate * state + (1 - gate) * tanh(proj[R..2R])`, `latent = tanh(proj[2R..3R])`. Returns `(state', latent)`.
pub fn rnn_gates_host(proj: &[f32], state: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let r = state.len();
    assert_eq!(proj.len(), 3 * r, "proj is [gate | candidate | output] of the state's width");
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut next = vec![0f32; r];
    let mut latent = vec![0f32; r];
    for i in 0..r {
        let g = sig(proj[i]);
        next[i] = g * state[i] + (1.0 - g) * proj[r + i].tanh();
        latent[i] = proj[2 * r + i].tanh();
    }
    (next, latent)
}

/// The drafter's logit step: `softcap(x) = tanh(x / cap) * cap` (the reference's `final_logit_softcapping`).
pub fn softcap_host(x: f32, cap: f32) -> f32 {
    (x / cap).tanh() * cap
}

/// `dspark.py` `accept_lengths` for one row: the count of leading drafts equal to the target's greedy tokens (a mismatch ends the run).
pub fn accept_len_host(drafts: &[u32], targets: &[u32]) -> usize {
    drafts.iter().zip(targets).take_while(|(d, t)| d == t).count()
}

/// Host mirror of [`gb_cuda::inkling2_loop::dspark_markov_pick`]'s correction and pick (the reference its GPU test compares with): `fold_col(id)` is `fold[:, id]`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_markov_pick_host(
    cand_ids: &[i32],
    cand_vals: &[f32],
    fold_col: &dyn Fn(usize) -> Vec<f32>,
    fold_b: &[f32],
    latent: &[f32],
    valid: usize,
    softcap: f32,
    params: &gb_cuda::inkling2_loop::DraftKeyed,
    step: usize,
) -> i32 {
    let mut vals = Vec::with_capacity(cand_ids.len());
    for (&id, &b) in cand_ids.iter().zip(cand_vals) {
        if id < 0 || id as usize >= valid || b == f32::NEG_INFINITY {
            vals.push(f32::NEG_INFINITY);
            continue;
        }
        let col = fold_col(id as usize);
        let mut acc = 0f32;
        for (f, x) in col.iter().zip(latent) {
            acc = f.mul_add(*x, acc);
        }
        let x = b + fold_b[id as usize] + acc;
        vals.push(if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x });
    }
    let mut ord: Vec<usize> = (0..cand_ids.len()).collect();
    ord.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap_or(core::cmp::Ordering::Equal).then(cand_ids[a].cmp(&cand_ids[b])));
    if params.keyed != 0 && params.temperature > 0.0 {
        let live: Vec<usize> = ord.iter().copied().filter(|&i| vals[i] > f32::NEG_INFINITY).collect();
        if !live.is_empty() {
            let kk = if params.top_k > 0 && (params.top_k as usize) < live.len() { params.top_k as usize } else { live.len() };
            let v: Vec<f32> = live[..kk].iter().map(|&i| vals[i]).collect();
            let ids: Vec<u32> = live[..kk].iter().map(|&i| cand_ids[i] as u32).collect();
            let s = gb_sampling::Sampling {
                seed: params.seed,
                temperature: params.temperature,
                top_k: kk,
                top_p: params.top_p,
                min_p: params.min_p,
            };
            return gb_sampling::choose(&v, &ids, params.first_position + step as u64, &s) as i32;
        }
    }
    cand_ids[ord[0]].max(0)
}
