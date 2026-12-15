//! `gb_engine::Backend` adapter for [`super::model::Inkling2Model`].
//!
//! Three things beyond the plain forward live here, each built from the `pub` fields of [`State`]:
//!
//! * **Speculative rounds.** A step that verifies drafts (`tokens.len() > 1`) records its recurrent state's undo on the device while it
//!   runs: every short-conv window of the round and the round's DSpark tap rows ([`Inkling2Model::enable_round_rewind`]). The engine's
//!   `commit(slot, keep)` then either keeps the rows as they ran (`keep == rows`) or rewinds the slot to the state a serial decode of
//!   the `keep` accepted rows leaves: a device copy, no replay. A round longer than [`REWIND_MAX_ROWS`] (no drafter produces one) saves
//!   the slot's recurrent state before the forward and, on a partial accept, restores it and replays the accepted rows. The full-attention
//!   KV and the sliding-window rings need no restore (see [`rollback_plan`]).
//! * **The prefix cache** (`docs/PREFIX_CACHE.md`): a region cache. Each snapshot slot holds the prefix's full-attention KV pages, the
//!   whole 5-page ring of every SWA pass, the short-conv histories and (with a drafter) the taps, for a prefix of at most `cap_tokens`.
//!   The full KV is per-slot contiguous, not page-shared, so a snapshot copies it: that is why the slot size is fixed by the cap
//!   ([`prefix_snapshot_bytes`]) and a cut past the cap is never taken.
//! * The byte and decision functions here are pure, so the host tests pin them without a device.

use super::alloc::{KvMode, State, MAX_ROWS, SWA_RING_PAGES};
use super::config::Inkling2Config;
use super::memory::{full_passes, swa_passes};
use super::model::{Inkling2Model, PassKind, BATCH_MAX_SLOTS, REWIND_MAX_ROWS};
use gb_cuda::inkling2_loop::{KvFmt, PAGE_TOKENS, SCONV_W};
use gb_cuda::rt::{CudaError, DevBuf, Stream};
use gb_engine::prefix::{CacheBudget, Captured, PrefixCaps, PrefixHandle};
use gb_engine::score::{RowRecords, ScoreStep};
use gb_engine::{Backend, BackendError, CutStep, ImageSpan, PrefillStep, Proposal, ProposeRequest, RowOutput, RowRequest};
use gb_sampling::Sampling;
use gb_spec::DraftPick;

/// The longest prefix a snapshot may hold, in tokens: the model's whole context (`model_max_length` 1,048,576). The engine sizes the
/// snapshots from the serving window (`engine::prefix_shape`), so a prompt as long as the window can snapshot itself. A whole number
/// of pages.
pub const PREFIX_CAP_TOKENS: usize = 1 << 20;

/// What a round of `rows` rows does to its slot when the engine keeps `keep` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollback {
    /// Every row ran and is kept: nothing to undo.
    Keep,
    /// Put the recurrent state back to what the first `n` rows leave (`1 <= n < rows`): a device rewind of the round's records, or
    /// (a round with no records) a restore of the state saved before the round and a replay of those rows.
    Replay(usize),
}

/// The rollback a round of `rows` rows needs when the engine keeps `keep` of them. `keep` must be in `1..=rows`: the engine always keeps
/// the anchor row (`a + 1`), so zero is a bug, and so is keeping more rows than ran.
///
/// The full-attention KV and the SWA rings need no undo. A later forward starts at `seq_len`, which is at most the first rejected row, and
/// it writes every position before it reads it; a rejected row lands in the sliding ring 1,280 positions behind a kept one, outside its
/// 1,024-token window. That holds while a round is shorter than one page (the ring's margin), which a draft block always is.
pub fn rollback_plan(rows: usize, keep: usize) -> Result<Rollback, String> {
    if keep == 0 || keep > rows {
        return Err(format!("commit keeps {keep} of a {rows}-row round (it must keep 1..={rows})"));
    }
    if rows > PAGE_TOKENS {
        return Err(format!("a {rows}-row round is past the one-page margin the sliding ring's rollback relies on"));
    }
    Ok(if keep == rows { Rollback::Keep } else { Rollback::Replay(keep) })
}

/// Bytes of one slot's recurrent state a round saves and restores: the short-conv histories of every pass (`attn`, `mlp`, `k`, `v`),
/// plus the slot's taps when there is a drafter.
pub fn recurrent_bytes(cfg: &Inkling2Config, with_drafter: bool) -> u64 {
    let h_stride = (SCONV_W - 1) * cfg.hidden * 2;
    let kv_stride = (SCONV_W - 1) * cfg.kv_dim() * 2;
    let per_pass = 2 * h_stride + 2 * kv_stride;
    let taps = if with_drafter { cfg.mtp.target_layer_ids.len() * cfg.hidden * 2 } else { 0 };
    cfg.logical_passes() as u64 * per_pass as u64 + taps as u64
}

/// Bytes of the KV part of one snapshot slot for prefixes of up to `cap_tokens`: `ceil(cap / 256)` full-attention pages of K and of V
/// for every full pass, and the whole 5-page ring of K and of V for every SWA pass.
pub fn kv_snapshot_bytes(cfg: &Inkling2Config, kv_mode: KvMode, cap_tokens: usize) -> u64 {
    let cap_pages = cap_tokens.div_ceil(PAGE_TOKENS) as u64;
    let full_page = kv_mode.page_bytes(cfg.kv_heads) as u64;
    let swa_page = KvFmt::Bf16.page_bytes(cfg.swa_kv_heads) as u64;
    full_passes(cfg) * 2 * cap_pages * full_page + swa_passes(cfg) * 2 * SWA_RING_PAGES as u64 * swa_page
}

/// Bytes of the drafter's context KV caches in one prefix-cache snapshot slot for up to `cap_tokens` tokens.
pub fn dspark_kv_snapshot_bytes(cfg: &Inkling2Config, cap_tokens: usize) -> u64 {
    let m = &cfg.mtp;
    let cap_pages = cap_tokens.div_ceil(PAGE_TOKENS) as u64;
    let page = KvFmt::Bf16.page_bytes(m.kv_heads) as u64;
    let mut total = 0u64;
    for l in 0..m.layers {
        let pages = if m.local_layer_ids.contains(&l) { SWA_RING_PAGES as u64 } else { cap_pages };
        total += 2 * pages * page;
    }
    total
}

/// Bytes of one prefix-cache snapshot slot: target KV, optional drafter context KV, plus [`recurrent_bytes`].
pub fn prefix_snapshot_bytes(cfg: &Inkling2Config, kv_mode: KvMode, cap_tokens: usize, with_drafter: bool) -> u64 {
    let dspark_kv = if with_drafter { dspark_kv_snapshot_bytes(cfg, cap_tokens) } else { 0 };
    kv_snapshot_bytes(cfg, kv_mode, cap_tokens) + dspark_kv + recurrent_bytes(cfg, with_drafter)
}

/// The namespace of the prefix cache's snapshots: they are only interchangeable between caches of one layout, dtype and cut size, so
/// each of those is hashed in. The cache lives in this process only, so the pack's identity is not part of it.
pub fn namespace_of(cfg: &Inkling2Config, kv_mode: KvMode, cap_tokens: usize, with_drafter: bool) -> u64 {
    let parts = [
        cfg.hidden as u64,
        cfg.heads as u64,
        cfg.kv_heads as u64,
        cfg.swa_kv_heads as u64,
        cfg.logical_passes() as u64,
        kv_mode.to_kv_fmt().code() as u64,
        cap_tokens as u64,
        with_drafter as u64,
        PAGE_TOKENS as u64,
        SWA_RING_PAGES as u64,
    ];
    // FNV-1a over a tag and every field, little-endian: stable across runs and builds
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"inkling2_loop/prefix/v2" {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for p in parts {
        for b in p.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The speculative round in flight for one slot.
#[derive(Clone, Debug)]
struct Round {
    /// Absolute position of the round's first row.
    first: usize,
    /// The rows the round ran (`[last committed token, drafts..]`).
    tokens: Vec<u32>,
    /// The candidate count the round asked for (a replay asks for the same).
    candidates: usize,
    /// The round's state undo is on the device ([`Inkling2Model::rewind_slot`]); otherwise the slot's recurrent state was saved in `round_buf`.
    rewind: bool,
}

/// The prefix cache's device store: the snapshot arena and its bookkeeping.
struct PrefixStore {
    arena: DevBuf,
    /// Bytes of one snapshot slot ([`prefix_snapshot_bytes`]).
    snap_bytes: usize,
    /// Bytes of the KV part of a snapshot slot; the recurrent part follows it.
    kv_bytes: usize,
    cap_tokens: usize,
    cap_pages: usize,
    /// Free snapshot slots, and for each one the prefix length it holds (`None` when free).
    free: Vec<u32>,
    len_of: Vec<Option<usize>>,
    caps: PrefixCaps,
}

pub struct Inkling2Backend {
    pub model: Inkling2Model,
    /// The slot of each request of the last `step`, in its order: where [`Inkling2Backend::step_row`] finds a step row's kept logits.
    last_slots: Vec<usize>,
    pub prefill_chunk: usize,
    last_error: Option<BackendError>,
    /// Per slot: the speculative round in flight, when its recurrent state was saved (only rounds with drafts have one).
    rounds: Vec<Option<Round>>,
    /// Pre-round copies of every slot's recurrent state (`slots * recurrent_bytes`), allocated by [`Self::with_rounds`]. Only a round longer
    /// than [`REWIND_MAX_ROWS`] uses it.
    round_buf: Option<DevBuf>,
    /// The prefix cache, when the backend was built with one.
    prefix: Option<PrefixStore>,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`): the records of the rows scored so far.
    records: std::collections::BTreeMap<usize, RowRecords>,
    /// How the DSpark head turns its logits into a proposal for a sampled request: the target's keyed draw (default) or its argmax
    /// (`REXL3_INKLING2_DRAFT_NOISE=0`, [`draft_noise_from_env`]). Greedy requests are the argmax either way; proposals only.
    pub draft_pick: DraftPick,
    /// Whether a step of several one-token requests runs as one batched decode pass ([`Inkling2Model::decode_rows`]; default on,
    /// `REXL3_INKLING2_BATCH_DECODE=0` runs every request as its own pass, for A/B runs). Either way each slot gets the same bits.
    pub batch_decode: bool,
    /// Rows a prompt slice runs while another sequence is decoding (`Backend::set_decode_waiting`): each slice the engine runs between
    /// two decode rounds stalls every decoding stream for the slice's time (about 1.8-2.0 s for a 4,096-row slice at 8K-32K), so a
    /// smaller slice bounds the stall at some prefill throughput. Prompt rows are chunk-invariant (chunked == whole), so no bit depends
    /// on it. 0: always `prefill_chunk` (`REXL3_INKLING2_WAIT_CHUNK`; default [`WAIT_CHUNK_DEFAULT`]).
    pub wait_chunk: usize,
    /// Whether a sequence was decoding when the engine started this step's prefill slices.
    decode_waiting: bool,
}

/// `REXL3_INKLING2_WAIT_CHUNK`: rows a prompt slice runs while another sequence decodes; unset is [`WAIT_CHUNK_DEFAULT`].
pub fn wait_chunk_from(v: Option<&str>) -> Result<usize, String> {
    match v.map(str::trim) {
        None | Some("") => Ok(WAIT_CHUNK_DEFAULT),
        Some(x) => x.parse::<usize>().map_err(|_| format!("REXL3_INKLING2_WAIT_CHUNK={x:?}: a row count (0 = off)")),
    }
}

/// The default [`Inkling2Backend::wait_chunk`]: 2,048 rows (lead decision 2026-11-23: halves the stall of a 4,096-row slice, 1.94 -> 1.04 s,
/// for 6-7% of TTFT at 8K-32K; 1,024 gives 0.60 s at +25%).
pub const WAIT_CHUNK_DEFAULT: usize = 2048;

/// `REXL3_INKLING2_BATCH_DECODE`: `0` runs every decode request of a step as its own device pass; unset or `1` batches them.
pub fn batch_decode_from(v: Option<&str>) -> Result<bool, String> {
    match v.map(str::trim) {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("REXL3_INKLING2_BATCH_DECODE={other:?}: 0 or 1")),
    }
}

/// The groups of a step's one-token requests that run as batched passes: the indices (into the step's requests) of each group, at
/// most [`BATCH_MAX_SLOTS`] a group, in request order; a group of one is left to the per-request path (as is every request of more
/// than one token, every request at a position past the slot's `positions`, which its own pass refuses alone, and every request whose
/// slot already sits in an earlier group of the step).
pub fn batch_groups(reqs: &[RowRequest], positions: usize) -> Vec<Vec<usize>> {
    let mut seen = std::collections::BTreeSet::new();
    let singles: Vec<usize> = (0..reqs.len())
        .filter(|&i| reqs[i].tokens.len() == 1 && (reqs[i].first_position as usize) < positions && seen.insert(reqs[i].slot))
        .collect();
    if singles.len() < 2 {
        return Vec::new();
    }
    // balanced groups, so none is a lone row when two or more requests can share a pass
    let n_groups = singles.len().div_ceil(BATCH_MAX_SLOTS);
    let base = singles.len() / n_groups;
    let extra = singles.len() % n_groups;
    let mut out = Vec::with_capacity(n_groups);
    let mut at = 0;
    for g in 0..n_groups {
        let len = base + usize::from(g < extra);
        out.push(singles[at..at + len].to_vec());
        at += len;
    }
    out
}

/// The default draft pick: the target's keyed draw (proposals only, so `drafted == serial` holds either way).
pub const DRAFT_NOISE_DEFAULT: DraftPick = DraftPick::Keyed;

/// `REXL3_INKLING2_DRAFT_NOISE`: `0` (the DSpark head's argmax) or `1` (the target's keyed draw over the head's candidates); unset is
/// [`DRAFT_NOISE_DEFAULT`]; anything else is refused (a measurement must not silently run on the default).
pub fn draft_noise_from(v: Option<&str>) -> Result<DraftPick, String> {
    DraftPick::from_setting(v, "REXL3_INKLING2_DRAFT_NOISE", DRAFT_NOISE_DEFAULT)
}

/// [`draft_noise_from`] on the environment.
pub fn draft_noise_from_env() -> Result<DraftPick, String> {
    draft_noise_from(std::env::var("REXL3_INKLING2_DRAFT_NOISE").ok().as_deref())
}

/// One copy between a device buffer and the snapshot arena, in the direction `to_arena` says. Every save and its restore go through
/// here, so they walk the same bytes in the same order.
fn move_bytes(
    arena: &mut DevBuf,
    arena_off: usize,
    buf: &mut DevBuf,
    buf_off: usize,
    bytes: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    if to_arena {
        arena.copy_from_at(arena_off, buf, buf_off, bytes, st)
    } else {
        buf.copy_from_at(buf_off, arena, arena_off, bytes, st)
    }
}

/// The recurrent part of `slot` at `base` in `arena`: each pass's short-conv histories (attn, mlp, k, v), then the slot's taps.
fn move_recurrent(
    state: &mut State,
    cfg: &Inkling2Config,
    slot: usize,
    arena: &mut DevBuf,
    base: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let h_stride = (SCONV_W - 1) * cfg.hidden * 2;
    let kv_stride = (SCONV_W - 1) * cfg.kv_dim() * 2;
    let mut off = base;
    for p in 0..state.sconv_attn.len() {
        move_bytes(arena, off, &mut state.sconv_attn[p], slot * h_stride, h_stride, to_arena, st)?;
        off += h_stride;
        move_bytes(arena, off, &mut state.sconv_mlp[p], slot * h_stride, h_stride, to_arena, st)?;
        off += h_stride;
        move_bytes(arena, off, &mut state.sconv_k[p], slot * kv_stride, kv_stride, to_arena, st)?;
        off += kv_stride;
        move_bytes(arena, off, &mut state.sconv_v[p], slot * kv_stride, kv_stride, to_arena, st)?;
        off += kv_stride;
    }
    if let Some(ds) = state.dspark.as_mut() {
        let tap_bytes = cfg.mtp.target_layer_ids.len() * cfg.hidden * 2;
        move_bytes(arena, off, &mut ds.last_taps, slot * tap_bytes, tap_bytes, to_arena, st)?;
    }
    Ok(())
}

/// The KV part of `slot` at `base` in `arena`: `pages` full-attention pages of K and of V for every full pass (the layout reserves
/// `cap_pages` per pass, so a snapshot of any length has the same offsets), then the whole SWA ring of K and of V for every SWA pass.
#[allow(clippy::too_many_arguments)]
fn move_kv(
    state: &mut State,
    cfg: &Inkling2Config,
    slot: usize,
    pages: usize,
    cap_pages: usize,
    arena: &mut DevBuf,
    base: usize,
    to_arena: bool,
    st: &Stream,
) -> Result<(), CudaError> {
    let full_page = state.kv_mode.page_bytes(cfg.kv_heads);
    let swa_page = KvFmt::Bf16.page_bytes(cfg.swa_kv_heads);
    let full_slot = state.max_pages * full_page;
    let swa_slot = SWA_RING_PAGES * swa_page;
    let n = pages * full_page;
    let mut off = base;
    for fp in 0..state.full_k.len() {
        move_bytes(arena, off, &mut state.full_k[fp], slot * full_slot, n, to_arena, st)?;
        move_bytes(arena, off + cap_pages * full_page, &mut state.full_v[fp], slot * full_slot, n, to_arena, st)?;
        off += 2 * cap_pages * full_page;
    }
    for sp in 0..state.swa_k.len() {
        move_bytes(arena, off, &mut state.swa_k[sp], slot * swa_slot, swa_slot, to_arena, st)?;
        move_bytes(arena, off + swa_slot, &mut state.swa_v[sp], slot * swa_slot, swa_slot, to_arena, st)?;
        off += 2 * swa_slot;
    }
    if let Some(ds) = state.dspark.as_mut() {
        let m = &cfg.mtp;
        let ds_page = KvFmt::Bf16.page_bytes(m.kv_heads);
        let ds_full_slot = state.max_pages * ds_page;
        let ds_swa_slot = SWA_RING_PAGES * ds_page;
        let ds_n = pages * ds_page;
        for l in 0..ds.k_caches.len() {
            if m.local_layer_ids.contains(&l) {
                move_bytes(arena, off, &mut ds.k_caches[l], slot * ds_swa_slot, ds_swa_slot, to_arena, st)?;
                move_bytes(arena, off + ds_swa_slot, &mut ds.v_caches[l], slot * ds_swa_slot, ds_swa_slot, to_arena, st)?;
                off += 2 * ds_swa_slot;
            } else {
                move_bytes(arena, off, &mut ds.k_caches[l], slot * ds_full_slot, ds_n, to_arena, st)?;
                move_bytes(arena, off + cap_pages * ds_page, &mut ds.v_caches[l], slot * ds_full_slot, ds_n, to_arena, st)?;
                off += 2 * cap_pages * ds_page;
            }
        }
    }
    Ok(())
}

impl Inkling2Backend {
    pub fn new(model: Inkling2Model, prefill_chunk: usize) -> Self {
        let slots = model.state.slots;
        Self {
            model,
            prefill_chunk: prefill_chunk.clamp(1, MAX_ROWS),
            last_error: None,
            rounds: vec![None; slots],
            last_slots: Vec::new(),
            round_buf: None,
            prefix: None,
            records: std::collections::BTreeMap::new(),
            draft_pick: DRAFT_NOISE_DEFAULT,
            batch_decode: true,
            wait_chunk: 0,
            decode_waiting: false,
        }
    }

    /// One slice of a `prompt_logprobs` readout: the prompt rows a plain prefill slice runs (`prefill_chunk` rows from `done`, one device
    /// pass, the prompt arithmetic), every row emitting, then the records of the slice's rows from their logits on the device. No
    /// snapshot is taken or restored; the last slice also returns the last row's logits.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<ScoreStep, String> {
        let n = prompt.len();
        if done >= n {
            return Err("empty or completed score slice".into());
        }
        if done == 0 {
            self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream).map_err(|e| format!("clear slot: {e}"))?;
        }
        self.rounds[slot] = None;
        // one device pass a slice, so the scratch logits hold every row of it
        let end = (done + self.prefill_chunk.min(self.model.piece_cap())).min(n);
        self.model
            .forward_slot(slot, done, &prompt[done..end], &[], 1, true, PassKind::Prompt)
            .map_err(|e| format!("readout pass at {done}: {e}"))?;
        self.model.commit(slot, end - done);
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or("no readout was begun in this slot")?;
        let row = self.model.pass_row_records(&chosen, rec, end == n).map_err(|e| format!("readout records: {e}"))?;
        Ok(ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// Allocate what a round of drafts needs to be rolled back exactly: the device records of its conv windows and taps
    /// ([`Inkling2Model::enable_round_rewind`]), and the pre-round copies of the recurrent state for a round longer than
    /// [`REWIND_MAX_ROWS`]. Needed whenever the engine may draft. A backend without it refuses a multi-row round instead of keeping
    /// a state it cannot undo.
    pub fn with_rounds(mut self, cfg: &Inkling2Config) -> Result<Self, CudaError> {
        self.model.enable_round_rewind()?;
        let bytes = self.model.state.slots * recurrent_bytes(cfg, self.model.has_dspark()) as usize;
        self.round_buf = Some(DevBuf::zeroed(bytes)?);
        // that zeroing is on the legacy default stream, which the model's non-blocking stream does not wait for
        gb_cuda::rt::device_sync()?;
        Ok(self)
    }

    /// Give this backend a prefix cache of `slots` snapshots, each for prefixes of up to `cap_tokens` tokens: a whole number of pages, at
    /// most [`PREFIX_CAP_TOKENS`]. Refused by name otherwise, and for zero slots. `cfg` is the pack's config (the layout follows it).
    pub fn with_prefix_cache(mut self, cfg: &Inkling2Config, slots: usize, cap_tokens: usize) -> Result<Self, String> {
        if slots == 0 {
            return Err("the prefix cache needs at least one snapshot slot".into());
        }
        if cap_tokens == 0 || cap_tokens % PAGE_TOKENS != 0 || cap_tokens > PREFIX_CAP_TOKENS {
            return Err(format!(
                "the prefix cache cap is {cap_tokens} tokens: it must be a whole number of {PAGE_TOKENS}-token pages, at most {PREFIX_CAP_TOKENS}"
            ));
        }
        let with_drafter = self.model.has_dspark();
        let kv_mode = self.model.state.kv_mode;
        // the arena's offsets assume the state's buffers are the passes the byte formulas count: refuse a state that is not
        let st = &self.model.state;
        if st.full_k.len() as u64 != full_passes(cfg)
            || st.swa_k.len() as u64 != swa_passes(cfg)
            || st.sconv_attn.len() != cfg.logical_passes()
        {
            return Err("the prefix cache layout does not match the state's passes".into());
        }
        let dspark_kv = if with_drafter { dspark_kv_snapshot_bytes(cfg, cap_tokens) } else { 0 };
        let kv_bytes = (kv_snapshot_bytes(cfg, kv_mode, cap_tokens) + dspark_kv) as usize;
        // a DFlash2 draft's ring rides at the end of each snapshot (its whole slot ring, position-indexed)
        let ring = self.model.dflash.as_ref().map_or(0, |d| d.draft.slot_ring_bytes());
        let snap_bytes = prefix_snapshot_bytes(cfg, kv_mode, cap_tokens, with_drafter) as usize + ring;
        let arena = DevBuf::zeroed(slots * snap_bytes)
            .map_err(|e| format!("the prefix cache arena ({slots} snapshots of {snap_bytes} bytes): {e}"))?;
        // the arena's zeroing is on the legacy default stream: land it before a snapshot copy on the model's stream can be overwritten
        gb_cuda::rt::device_sync().map_err(|e| format!("the prefix cache arena: {e}"))?;
        let budget = CacheBudget { snapshot_slots: slots, page_blocks: 0, snapshot_bytes: snap_bytes as u64, page_bytes: 0 };
        let ns =
            namespace_of(cfg, kv_mode, cap_tokens, with_drafter) ^ if ring > 0 { 0xd71a_5402_0000_0000 ^ ring as u64 } else { 0 };
        let caps = PrefixCaps { namespace: ns, budget };
        self.prefix = Some(PrefixStore {
            arena,
            snap_bytes,
            kv_bytes,
            cap_tokens,
            cap_pages: cap_tokens / PAGE_TOKENS,
            free: (0..slots as u32).rev().collect(),
            len_of: vec![None; slots],
            caps,
        });
        Ok(self)
    }

    /// One request as its own device pass (the per-request path of [`Backend::step`]).
    fn step_one(&mut self, req: &RowRequest, candidates: usize) -> Vec<RowOutput> {
        let slot = req.slot;
        let first = req.first_position as usize;
        self.rounds[slot] = None;
        if req.tokens.len() > 1 {
            // a verify round: its recurrent state must be undoable before the engine decides what to keep. The model records the
            // round's windows on the device as it runs, unless the round is one the records do not cover (one piece, up to
            // REWIND_MAX_ROWS rows): that round saves the slot's state here instead.
            let rewind = self.model.round_rewind_enabled()
                && req.tokens.len() <= REWIND_MAX_ROWS
                && req.tokens.len() <= self.model.piece_cap();
            if !rewind {
                if self.round_buf.is_none() {
                    self.latch(
                        format!("inkling2 step slot={slot}: a {}-row round without rollback state", req.tokens.len()),
                        true,
                    );
                    return vec![Self::nan_row(candidates); req.tokens.len()];
                }
                if let Err(e) = self.save_round_state(slot) {
                    self.latch(format!("inkling2 round save slot={slot}: {e}"), true);
                    return vec![Self::nan_row(candidates); req.tokens.len()];
                }
            }
            self.rounds[slot] = Some(Round { first, tokens: req.tokens.clone(), candidates, rewind });
        }
        self.model.begin_stash(slot);
        let ran = self.model.forward_slot(slot, first, &req.tokens, &[], candidates, true, PassKind::Decode);
        self.model.end_stash();
        match ran {
            Ok(rows) => rows,
            Err(e) => {
                // a failed pass's rows are never read
                self.model.host_rows.forget_from(slot, 1);
                self.latch(format!("inkling2 step slot={slot}: {e}"), e.is_fatal());
                vec![Self::nan_row(candidates); req.tokens.len()]
            }
        }
    }

    /// Rows of the next prompt slice: `prefill_chunk`, or [`Self::wait_chunk`] (when set and smaller) while a sequence is decoding.
    fn slice_rows(&self) -> usize {
        if self.decode_waiting && self.wait_chunk > 0 {
            self.prefill_chunk.min(self.wait_chunk)
        } else {
            self.prefill_chunk
        }
    }

    fn latch(&mut self, msg: String, fatal: bool) {
        if self.last_error.is_none() {
            self.last_error = Some(if fatal { BackendError::fatal(msg) } else { BackendError::retryable(msg) });
        }
    }

    fn nan_row(candidates: usize) -> RowOutput {
        let k = candidates.max(1);
        RowOutput { ids: vec![0; k], values: vec![f32::NAN; k] }
    }

    /// Save `slot`'s recurrent state into its part of `round_buf`, before a round runs.
    fn save_round_state(&mut self, slot: usize) -> Result<(), CudaError> {
        let bytes = recurrent_bytes(&self.model.cfg, self.model.has_dspark()) as usize;
        let buf = self.round_buf.as_mut().ok_or(CudaError(1))?;
        move_recurrent(&mut self.model.state, &self.model.cfg, slot, buf, slot * bytes, true, &self.model.stream)
    }

    /// Put `slot`'s recurrent state back to what [`Self::save_round_state`] saw.
    fn restore_round_state(&mut self, slot: usize) -> Result<(), CudaError> {
        let bytes = recurrent_bytes(&self.model.cfg, self.model.has_dspark()) as usize;
        let buf = self.round_buf.as_mut().ok_or(CudaError(1))?;
        move_recurrent(&mut self.model.state, &self.model.cfg, slot, buf, slot * bytes, false, &self.model.stream)
    }

    /// Snapshot `slot`, which holds exactly `len` tokens, into a free snapshot slot. `Ok(None)` when none is free.
    fn capture(&mut self, slot: usize, len: usize) -> Result<Option<Captured>, CudaError> {
        let Some(store) = self.prefix.as_mut() else { return Ok(None) };
        let Some(id) = store.free.pop() else { return Ok(None) };
        let base = id as usize * store.snap_bytes;
        let (pages, cap_pages, kv_bytes) = (len.div_ceil(PAGE_TOKENS), store.cap_pages, store.kv_bytes);
        let r = move_kv(
            &mut self.model.state,
            &self.model.cfg,
            slot,
            pages,
            cap_pages,
            &mut store.arena,
            base,
            true,
            &self.model.stream,
        )
        .and_then(|()| {
            move_recurrent(
                &mut self.model.state,
                &self.model.cfg,
                slot,
                &mut store.arena,
                base + kv_bytes,
                true,
                &self.model.stream,
            )
        })
        .and_then(|()| match self.model.dflash.as_mut() {
            Some(d) => {
                let off = base + store.snap_bytes - d.draft.slot_ring_bytes();
                d.draft.move_slot_ring(slot, &mut store.arena, off, true, &self.model.stream).map_err(|_| CudaError(1))
            }
            None => Ok(()),
        });
        if let Err(e) = r {
            store.free.push(id);
            return Err(e);
        }
        store.len_of[id as usize] = Some(len);
        Ok(Some(Captured { len, handle: PrefixHandle { snap: id, pages: Vec::new() } }))
    }

    /// Return a snapshot slot to the free list (an evicted entry, or a capture the engine discarded).
    fn free_snapshot(&mut self, snap: u32) {
        if let Some(store) = self.prefix.as_mut() {
            if let Some(l) = store.len_of.get_mut(snap as usize) {
                if l.take().is_some() {
                    store.free.push(snap);
                }
            }
        }
    }
}

impl Inkling2Backend {
    /// The full logits of row `row` of request `req` of the last `step` (softcapped, as its top-k read them), widened to f32. Each pass
    /// of a step overwrites the head buffer, so they are read from the row stash the passes filled.
    pub fn step_row(&mut self, req: usize, row: usize) -> Result<Vec<f32>, String> {
        let slot = *self.last_slots.get(req).ok_or_else(|| format!("no request {req} in the last step"))?;
        self.model.host_rows.get(slot, 1 + row)
    }

    /// The full logits of the last prompt row of `slot`'s finished prefill, widened to f32 (kept only for a watched slot).
    pub fn prefill_row(&mut self, slot: usize) -> Result<Vec<f32>, String> {
        self.model.host_rows.get(slot, 0)
    }

    /// Host copies of logits rows made since the backend was built (zero while no slot is watched).
    pub fn full_row_copies(&self) -> u64 {
        self.model.host_rows.copies()
    }
}

impl Backend for Inkling2Backend {
    fn full_rows(&self) -> gb_engine::FullRows {
        gb_engine::FullRows::Readable
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.model.host_rows.watch(slot, on);
    }
    fn full_row(&mut self, at: gb_engine::RowAt) -> gb_engine::FullRow {
        let got = match at {
            gb_engine::RowAt::Step { req, row } => self.step_row(req, row),
            gb_engine::RowAt::Prefill { slot } => self.prefill_row(slot),
        };
        match got {
            Ok(v) => gb_engine::FullRow::Row(v),
            Err(why) => {
                eprintln!("rexl3 event=full_row_unavailable family=inkling2_loop at={at:?} reason={why:?}");
                gb_engine::FullRow::Unsupported("inkling2_loop: this row is no longer held")
            }
        }
    }
    /// Not supported (the engine prints the reason at boot): this backend slices prefill by a rule of its own.
    fn set_prefill_row_limit(&mut self, _rows: Option<usize>) -> gb_engine::RowLimit {
        gb_engine::RowLimit::Unsupported("uses set_decode_waiting")
    }
    fn step_budget(&self) -> gb_engine::StepBudgetSource {
        gb_engine::StepBudgetSource::BORROWED_GB10_QWEN
    }
    fn graph_counters(&self) -> gb_engine::GraphTelemetry {
        gb_engine::GraphTelemetry::Counted(self.model.graph_counters())
    }
    fn prefix_free_pages(&self) -> gb_engine::FreePages {
        gb_engine::FreePages::NotReported("no page count yet; PR-B1a turns it on")
    }
    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    /// The teacher-forced readout (`prompt_logprobs`) only: last-row scoring (`score_supported`) is not served by this family.
    fn score_rows_supported(&self) -> bool {
        true
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.model.vocab_size())));
        }
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.remove(&slot)
    }
    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        if !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        self.score_slice_inner(slot, prompt, done).map_err(|e| {
            // a failed readout fails this request alone: its records go, the slot is released by the engine
            self.records.remove(&slot);
            BackendError::retryable(format!("inkling2 prompt readout of slot {slot}: {e}"))
        })
    }

    fn set_decode_waiting(&mut self, waiting: bool) {
        self.decode_waiting = waiting;
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.model.quiesce().map_err(|e| format!("inkling2 quiesce: {e}"))
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.last_error.take()
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_mm(slot, start, tokens, &[], candidates)
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        self.model.forget_rows(slot);
        if start == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        let mut pos = start as usize;
        let mut last = Self::nan_row(candidates);
        for chunk in tokens.chunks(self.prefill_chunk) {
            let is_last = pos + chunk.len() == start as usize + tokens.len();
            match self.model.forward_slot(slot, pos, chunk, images, candidates, false, PassKind::Prompt) {
                Ok(mut rows) => {
                    self.model.commit(slot, chunk.len());
                    if is_last {
                        if let Some(r) = rows.pop() {
                            last = r;
                            if let Err(e) = self.model.keep_prompt_row(slot) {
                                self.latch(format!("inkling2 prompt row stash slot={slot}: {e}"), true);
                            }
                        }
                    }
                }
                Err(e) => {
                    self.latch(format!("inkling2 prefill slot={slot} pos={pos}: {e}"), e.is_fatal());
                    return Self::nan_row(candidates);
                }
            }
            pos += chunk.len();
        }
        last
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.model.forget_rows(slot);
        if done == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        let end = (done + self.slice_rows()).min(prompt.len());
        let chunk = &prompt[done..end];
        match self.model.forward_slot(slot, done, chunk, images, candidates, false, PassKind::Prompt) {
            Ok(mut rows) => {
                self.model.commit(slot, chunk.len());
                let row = if end == prompt.len() { rows.pop() } else { None };
                if row.is_some() {
                    if let Err(e) = self.model.keep_prompt_row(slot) {
                        self.latch(format!("inkling2 prompt row stash slot={slot}: {e}"), true);
                    }
                }
                PrefillStep { done: end, row }
            }
            Err(e) => {
                self.latch(format!("inkling2 prefill_slice slot={slot} done={done}: {e}"), e.is_fatal());
                PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) }
            }
        }
    }

    /// Several one-token requests (decode steps of distinct slots) run as one batched device pass per group of up to
    /// [`BATCH_MAX_SLOTS`] ([`batch_groups`], [`Inkling2Model::decode_rows`]), reading the weights once for the group; every other
    /// request (a verify round, a lone decode step) runs as its own pass, as before. Each slot's rows are the same bits either way.
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.last_slots.clear();
        if self.model.host_rows.any() {
            self.last_slots.extend(reqs.iter().map(|r| r.slot));
        }
        let mut out: Vec<Option<Vec<RowOutput>>> = vec![None; reqs.len()];
        if self.batch_decode {
            // a row past the slot's positions is refused by its own pass (it must not fail the group)
            let positions = self.model.state.max_pages * gb_cuda::inkling2_loop::PAGE_TOKENS;
            for group in batch_groups(reqs, positions) {
                let rows: Vec<(usize, usize, u32)> =
                    group.iter().map(|&i| (reqs[i].slot, reqs[i].first_position as usize, reqs[i].tokens[0])).collect();
                for &(slot, _, _) in &rows {
                    self.rounds[slot] = None;
                }
                match self.model.decode_rows(&rows, candidates) {
                    Ok(got) => {
                        for (&i, r) in group.iter().zip(got) {
                            out[i] = Some(vec![r]);
                        }
                    }
                    Err(e) => {
                        let slots: Vec<usize> = rows.iter().map(|r| r.0).collect();
                        self.latch(format!("inkling2 batched step slots={slots:?}: {e}"), e.is_fatal());
                        for &i in &group {
                            out[i] = Some(vec![Self::nan_row(candidates)]);
                        }
                    }
                }
            }
        }
        reqs.iter().zip(out).map(|(req, o)| o.unwrap_or_else(|| self.step_one(req, candidates))).collect()
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        let Some(round) = self.rounds.get_mut(slot).and_then(Option::take) else {
            self.model.commit(slot, keep);
            return;
        };
        match rollback_plan(round.tokens.len(), keep) {
            Err(msg) => {
                self.latch(format!("inkling2 commit slot={slot}: {msg}"), true);
                self.model.commit(slot, keep);
            }
            Ok(Rollback::Keep) => self.model.commit(slot, keep),
            Ok(Rollback::Replay(n)) => {
                if round.rewind {
                    // the round's device records put the state back to the kept rows': no restore, no replay
                    if let Err(e) = self.model.rewind_slot(slot, round.first, n) {
                        self.latch(format!("inkling2 rewind slot={slot}: {e}"), true);
                    }
                    return;
                }
                if let Err(e) = self.restore_round_state(slot) {
                    self.latch(format!("inkling2 rollback slot={slot}: {e}"), true);
                    return;
                }
                // the accepted rows run again from the saved state: their KV and short-conv state are what a serial decode leaves
                match self.model.forward_slot(
                    slot,
                    round.first,
                    &round.tokens[..n],
                    &[],
                    round.candidates,
                    false,
                    PassKind::Decode,
                ) {
                    Ok(_) => self.model.commit(slot, n),
                    Err(e) => self.latch(format!("inkling2 rollback replay slot={slot}: {e}"), e.is_fatal()),
                }
            }
        }
    }

    fn release(&mut self, slot: usize) {
        self.rounds[slot] = None;
        // the slot's next request says for itself whether it reads full rows
        self.model.host_rows.watch(slot, false);
        self.model.release(slot);
        if self.batch_decode && self.model.state.slots > 1 {
            // the batched passes so far by slot count (index n = n slots in one pass): shows a served run batched at all
            eprintln!(
                "rexl3 event=batch_decode_passes family=inkling2_loop released_slot={slot} by_n={:?}",
                &self.model.batched_passes[1..]
            );
        }
    }

    fn propose(&mut self, slot: usize, tokens: &[u32], sampling: &Sampling, max: usize) -> Option<Vec<u32>> {
        if self.model.has_dflash() && !tokens.is_empty() && max > 0 {
            let last_tok = *tokens.last()?;
            // the walk draws with the target's keyed sampler on a sampled request, unless REXL3_INKLING2_DRAFT_NOISE=0 asks for the argmax
            let greedy = Sampling { temperature: 0.0, ..*sampling };
            let s = if self.draft_pick.is_keyed() { sampling } else { &greedy };
            return match self.model.propose_dflash(slot, last_tok, max, s) {
                Ok(opt) => opt,
                Err(e) => {
                    self.latch(format!("inkling2 DFlash2 propose slot={slot}: {e}"), true);
                    None
                }
            };
        }
        if !self.model.has_dspark() || tokens.is_empty() || max == 0 {
            return None;
        }
        let last_tok = *tokens.last()?;
        let keyed = super::dspark::draft_keying(Some((sampling, tokens.len())), self.draft_pick);
        match self.model.propose(slot, last_tok, max, &keyed) {
            Ok(opt) => opt,
            Err(e) => {
                self.latch(format!("inkling2 propose slot={slot}: {e}"), e.is_fatal());
                None
            }
        }
    }

    /// Drafts only while one sequence asks for them: a batched decode pass carries one row a slot, so while several slots decode they
    /// step as one batched pass without drafts (a verify round of one slot would run as its own pass beside it). One asker keeps the
    /// DSpark rounds. Drafts never change a committed token, so replies are the same either way.
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        if self.batch_decode && reqs.len() > 1 {
            return vec![None; reqs.len()];
        }
        reqs.iter()
            .map(|r| self.propose(r.slot, r.tokens, r.sampling, r.max).map(|tokens| Proposal { tokens, ..Default::default() }))
            .collect()
    }

    // ---- the prefix cache (a region cache; see the module documentation)

    fn prefix_store(&self) -> gb_engine::PrefixStore {
        gb_engine::PrefixStore::from_caps(self.prefix.as_ref().map(|p| p.caps), "no prefix cache at this boot")
    }

    /// One arithmetic for every prompt length (every prompt row takes the prefill arithmetic, [`PassKind::Prompt`], whatever its chunk, and
    /// snapshots are taken at prompt cuts only), so one path id.
    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.as_ref().map(|_| 0)
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |p| p.free.len())
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        let Some(store) = self.prefix.as_mut() else {
            return Err("this backend has no prefix cache".into());
        };
        let id = handle.snap as usize;
        if store.len_of.get(id).copied().flatten() != Some(len) {
            return Err(format!("prefix restore: snapshot {id} does not hold {len} tokens"));
        }
        let (base, pages, cap_pages, kv_bytes) =
            (id * store.snap_bytes, len.div_ceil(PAGE_TOKENS), store.cap_pages, store.kv_bytes);
        self.rounds[slot] = None;
        move_kv(
            &mut self.model.state,
            &self.model.cfg,
            slot,
            pages,
            cap_pages,
            &mut store.arena,
            base,
            false,
            &self.model.stream,
        )
        .and_then(|()| {
            move_recurrent(
                &mut self.model.state,
                &self.model.cfg,
                slot,
                &mut store.arena,
                base + kv_bytes,
                false,
                &self.model.stream,
            )
        })
        .and_then(|()| match self.model.dflash.as_mut() {
            Some(d) => {
                let off = base + store.snap_bytes - d.draft.slot_ring_bytes();
                d.draft.move_slot_ring(slot, &mut store.arena, off, false, &self.model.stream).map_err(|_| CudaError(1))
            }
            None => Ok(()),
        })
        .map_err(|e| format!("prefix restore slot={slot}: {e}"))?;
        self.model.state.dflash_absorbed[slot] = len;
        self.model.state.seq_lens[slot] = len;
        self.model.state.pending_rows[slot] = 0;
        if let Some(ds) = self.model.state.dspark.as_mut() {
            ds.absorbed_len[slot] = len;
        }
        Ok(())
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        self.free_snapshot(handle.snap);
    }

    /// Prefill one slice, taking a snapshot at each cut inside it. A cut is taken exactly: the slice is split there, so the prompt's bits
    /// are the same with or without cuts. A cut past the cap, or with no free snapshot slot, is skipped (not an error).
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        if self.prefix.is_none() {
            return CutStep { step: self.prefill_slice(slot, prompt, images, done, candidates), captured: Vec::new() };
        }
        self.model.forget_rows(slot);
        if done == 0 {
            let _ = self.model.state.clear_slot(slot, &self.model.cfg, &self.model.stream);
        }
        self.rounds[slot] = None;
        let end = (done + self.slice_rows()).min(prompt.len());
        let cap = self.prefix.as_ref().map_or(0, |p| p.cap_tokens);
        let mut stops: Vec<usize> = cuts.iter().copied().filter(|&c| c > done && c <= end).collect();
        stops.sort_unstable();
        stops.dedup();
        if stops.last() != Some(&end) {
            stops.push(end);
        }
        let mut captured: Vec<Captured> = Vec::new();
        let mut pos = done;
        let mut last_row: Option<RowOutput> = None;
        for stop in stops {
            let seg = &prompt[pos..stop];
            match self.model.forward_slot(slot, pos, seg, images, candidates, false, PassKind::Prompt) {
                Ok(mut rows) => {
                    self.model.commit(slot, seg.len());
                    if stop == prompt.len() {
                        last_row = rows.pop();
                        if last_row.is_some() {
                            // kept before a capture at the prompt's end runs
                            if let Err(e) = self.model.keep_prompt_row(slot) {
                                self.latch(format!("inkling2 prompt row stash slot={slot}: {e}"), true);
                            }
                        }
                    }
                }
                Err(e) => {
                    self.latch(format!("inkling2 prefill_slice_cuts slot={slot} pos={pos}: {e}"), e.is_fatal());
                    for c in captured.drain(..) {
                        self.free_snapshot(c.handle.snap);
                    }
                    return CutStep {
                        step: PrefillStep { done: prompt.len(), row: Some(Self::nan_row(candidates)) },
                        captured: Vec::new(),
                    };
                }
            }
            pos = stop;
            if stop <= cap && cuts.contains(&stop) {
                match self.capture(slot, stop) {
                    Ok(Some(c)) => captured.push(c),
                    Ok(None) => {}
                    Err(e) => self.latch(format!("inkling2 prefix capture slot={slot} len={stop}: {e}"), true),
                }
            }
        }
        let row = if end == prompt.len() { Some(last_row.unwrap_or_else(|| Self::nan_row(candidates))) } else { None };
        CutStep { step: PrefillStep { done: end, row }, captured }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(slot: usize, n: usize) -> RowRequest {
        RowRequest { slot, tokens: vec![7; n], first_position: 100 }
    }

    #[test]
    fn one_token_requests_of_distinct_slots_batch_in_balanced_groups_of_at_most_eight() {
        assert!(batch_groups(&[], 1 << 20).is_empty());
        assert!(batch_groups(&[req(3, 1)], 1 << 20).is_empty(), "a lone decode step keeps its own pass");
        assert_eq!(batch_groups(&[req(5, 1), req(2, 1)], 1 << 20), vec![vec![0, 1]], "slots in any order");
        // verify rounds stay on the per-request path; the rest batch
        assert_eq!(batch_groups(&[req(0, 1), req(1, 4), req(2, 1), req(3, 1)], 1 << 20), vec![vec![0, 2, 3]]);
        assert!(batch_groups(&[req(0, 1), req(1, 3)], 1 << 20).is_empty(), "one decode step beside a round: no group of two");
        // a slot twice in one step: only its first request batches
        assert_eq!(batch_groups(&[req(4, 1), req(4, 1), req(6, 1)], 1 << 20), vec![vec![0, 2]]);
        let nine: Vec<RowRequest> = (0..9).map(|s| req(s, 1)).collect();
        assert_eq!(batch_groups(&nine, 1 << 20), vec![vec![0, 1, 2, 3, 4], vec![5, 6, 7, 8]], "never a lone ninth row");
        // a request past the positions is left to its own pass
        assert_eq!(batch_groups(&[req(0, 1), req(1, 1), req(2, 1)], 100), Vec::<Vec<usize>>::new());
        assert_eq!(batch_groups(&[req(0, 1), req(1, 1), req(2, 1)], 101), vec![vec![0, 1, 2]]);
        let sixteen: Vec<RowRequest> = (0..16).map(|s| req(s, 1)).collect();
        let g = batch_groups(&sixteen, 1 << 20);
        assert_eq!(g.len(), 2);
        assert!(g.iter().all(|x| x.len() == BATCH_MAX_SLOTS));
    }

    #[test]
    fn the_decode_waiting_slice_is_a_row_count_and_zero_keeps_the_chunk() {
        assert_eq!(wait_chunk_from(None), Ok(WAIT_CHUNK_DEFAULT));
        assert_eq!(wait_chunk_from(Some("0")), Ok(0));
        assert_eq!(wait_chunk_from(Some(" 1024 ")), Ok(1024));
        assert!(wait_chunk_from(Some("1k")).is_err());
    }

    #[test]
    fn the_batch_switch_is_on_by_default_and_refuses_other_values() {
        assert_eq!(batch_decode_from(None), Ok(true));
        assert_eq!(batch_decode_from(Some("1")), Ok(true));
        assert_eq!(batch_decode_from(Some("0")), Ok(false));
        assert!(batch_decode_from(Some("yes")).is_err());
    }
}
