//! Gated DeltaProduct (GDP) mixer kernels: conv and gating prep, verify window, replay commit, prefill, output gate norm.
//!
//! Shape (NemoChonk-Nano-95B-A7B): 24 heads, key dim 128, value dim 64, three delta-rule updates per token, conv kernel 4
//! over 16896 channels laid out `[q 24x128 | k 24x3x128 | v 24x3x64]` (k and v head-major, then update).
//!
//! Per token and head, on the state `S` `[64 value rows][128 keys]` (fp32):
//!
//! ```text
//! S = S * g                                  g = exp(-exp(A_log) * softplus(decay + dt_bias)), once per token
//! for j in 0..3:  e = (v_j - S k_j) * beta_j;  S = S + e k_j^T          beta_j = sigmoid(beta logit)
//! o = S q                                    read once, after the third update
//! ```
//!
//! `q` and each `k_j` are the conv + SiLU outputs (rounded to bf16 once), l2-normalised in fp32 (`x / sqrt(sum x^2 + 1e-6)`),
//! `q` then scaled by `128^-0.5`; they stay fp32. `v_j` is the bf16 conv + SiLU output. `o` is rounded to bf16.
//!
//! **One arithmetic.** Every kernel computes a value row's dot product over its 128 keys ([`reference::dot`]) and its update
//! with the same operations in the same order, fused in the same places, so the three ways of advancing the state give the
//! same bits:
//! * a serial decode step: [`pre`] of one row, [`window`], [`commit`] with `keep = 1`;
//! * a verify window: [`pre`] of n rows, [`window`] (the committed state is read-only), [`commit`] of the accepted prefix,
//!   or the commit folded into the next window ([`window_owed`]);
//! * [`prefill`] of n rows, cut into calls anywhere.
//!
//! The kernels are built for three head counts, and [`Gdp`] is the handle that carries one with the model's decay bound:
//! [`Gdp::NANO`] (24 heads), [`Gdp::FLASH`] (40 heads, the log decay bounded below by -20) and [`Gdp::slice`] of the latter
//! (20 heads, one of two ranks'). Nothing is reduced across heads, so a slice's heads have the bits they have in the whole
//! call. The free functions of this module are [`Gdp::NANO`]'s; the shapes below are for its 24 heads.
//!
//! [`reference`] is the same arithmetic on the host (no device needed); the device kernels are tested bit for bit against it
//! from a shared record, and numerically against an f64 expression of the formulas.
//!
//! Per-layer state pools, allocated by the caller and indexed by slot:
//! * S pool, f32 `[slots][24][64][128]` ([`S_SLOT_ELEMS`] floats, 786,432 bytes a slot),
//! * conv pool, bf16 `[slots][3][16896]` (the last 3 pre-conv rows, oldest first; [`CONV_SLOT_ELEMS`], 101,376 bytes a slot).
//!
//! Bytes a decoded token moves per layer, for the ceiling scorecard (arithmetic from the layouts above): the window reads one
//! S slot (786,432 B) and the commit reads and writes it (folded into the next window by [`window_owed`]: one read and one
//! write a token); `pre` reads the row (33,792 B), the conv history (101,376 B) and the conv weight (135,168 B) and writes a
//! record ([`RECORD_ROW_BYTES`] = 58,752 B); the conv commit reads and writes the history. About 2.2 MB a layer and token
//! (the table and the measured times are in `docs/NEMOCHONK_GDP_CEILING.md`).
//!
//! Sequences are described by device arrays ([`Batch`], shared with [`crate::gdn`]). Activations are bf16 stored as `u16`.
//! Nothing here synchronizes the host or allocates device memory.
//!
//! Preconditions the host cannot cheaply check (violations are undefined behaviour on the device): slots within one
//! [`commit`], [`window_owed`] or [`prefill`] launch are distinct; `seq_start` is non-decreasing and `seq_start[n_seq]`
//! equals `Batch::rows`; every `slot[i] < Batch::n_slots`; `keep[i]` is clamped on the device to the length of the sequence it counts rows of (this launch's
//! for [`commit_state`] and [`commit_conv`], the previous window's for an [`Owed`] commit).

pub use crate::gdn::{Batch, BatchBuf};
use crate::rt::{CudaError, DevBuf, Stream};

pub const HEADS: usize = 24;
pub const KEY_DIM: usize = 128;
pub const VALUE_DIM: usize = 64;
/// Delta-rule updates per token.
pub const UPDATES: usize = 3;
/// Width of the q block of a row: heads x key dim.
pub const Q_DIM: usize = HEADS * KEY_DIM;
/// Width of the k block: heads x updates x key dim.
pub const K_DIM: usize = HEADS * UPDATES * KEY_DIM;
/// Width of the v block: heads x updates x value dim.
pub const V_DIM: usize = HEADS * UPDATES * VALUE_DIM;
/// Width of the core output and of the gate: heads x value dim.
pub const OUT_DIM: usize = HEADS * VALUE_DIM;
/// Conv channels of a row: `[q | k | v]`.
pub const CONV_DIM: usize = Q_DIM + K_DIM + V_DIM;
pub const CONV_TAPS: usize = 4;
/// Pre-conv rows kept per slot.
pub const CONV_STATE_ROWS: usize = 3;
/// f32 elements of one slot of the S pool.
pub const S_SLOT_ELEMS: usize = HEADS * VALUE_DIM * KEY_DIM;
/// bf16 elements of one slot of the conv pool.
pub const CONV_SLOT_ELEMS: usize = CONV_STATE_ROWS * CONV_DIM;
/// Bytes of one row of a [`Record`].
pub const RECORD_ROW_BYTES: usize = (Q_DIM + K_DIM) * 4 + V_DIM * 2 + (HEADS + HEADS * UPDATES) * 4;

const _: () = {
    assert!(CONV_DIM == 16896);
    assert!(S_SLOT_ELEMS * 4 == 786_432);
    assert!(CONV_SLOT_ELEMS * 2 == 101_376);
    assert!(RECORD_ROW_BYTES == 58_752);
};

/// The weights `pre` needs.
pub struct PreWeights<'a> {
    /// bf16 `[16896, 4]`: tap `j` of channel `ch` multiplies input `t - 3 + j`. The q, k and v filters concatenated, in a
    /// device buffer of its own (the kernel reads 8-byte words from it).
    pub conv_w: &'a DevBuf,
    /// f32 `[24]`.
    pub a_log: &'a DevBuf,
    /// f32 `[24]`.
    pub dt_bias: &'a DevBuf,
}

/// Raw projection outputs of the rows: `qkv` bf16 `[rows, 16896]`, decay logits `a` bf16 `[rows, 24]`, beta logits `b` bf16
/// `[rows, 24, 3]`.
pub struct PreInputs<'a> {
    pub qkv: &'a DevBuf,
    pub a: &'a DevBuf,
    pub b: &'a DevBuf,
}

/// A window's post-conv rows (what the window and the replay need): q f32 `[rows, 24, 128]`, k f32 `[rows, 24, 3, 128]`,
/// v bf16 `[rows, 24, 3, 64]`, decay f32 `[rows, 24]`, beta f32 `[rows, 24, 3]`.
pub struct Record {
    pub rows: usize,
    pub q: DevBuf,
    pub k: DevBuf,
    pub v: DevBuf,
    pub g_decay: DevBuf,
    pub beta: DevBuf,
}

impl Record {
    /// A record of [`Gdp::NANO`]'s 24 heads ([`Gdp::record`] for another head count).
    pub fn alloc(rows: usize) -> Result<Self, CudaError> {
        Gdp::NANO.record(rows)
    }
}

/// Value rows a warp of the window kernel holds. It changes occupancy only, never a bit (tests/gdp.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WindowTile {
    #[default]
    Auto,
    Rows2,
    Rows4,
    Rows8,
}

impl WindowTile {
    fn arg(self) -> i32 {
        match self {
            Self::Auto => 0,
            Self::Rows2 => 2,
            Self::Rows4 => 4,
            Self::Rows8 => 8,
        }
    }
}

/// The block of the prefill chain: value rows a block (16, 32 or 64) and threads a value row (4, or 8 for `T8`; a thread
/// holds 128 / threads keys of its row in registers). It changes occupancy and the serial work a thread does per row only,
/// never a bit (tests/gdp.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ChainTile {
    #[default]
    Auto,
    Rows16,
    Rows64,
    Rows16T8,
    Rows32T8,
}

impl ChainTile {
    /// Every built tile.
    pub const ALL: [ChainTile; 4] = [Self::Rows16, Self::Rows64, Self::Rows16T8, Self::Rows32T8];

    fn arg(self) -> i32 {
        match self {
            Self::Auto => 0,
            Self::Rows16 => 1604,
            Self::Rows64 => 6404,
            Self::Rows16T8 => 1608,
            Self::Rows32T8 => 3208,
        }
    }
}

/// The previous window's commit, still owed: sequence i's first `keep[i]` rows of the previous record, starting at its
/// row `row0[i]`, where the sequence had `len[i]` rows (three i32 `[n_seq]` device arrays, indexed as this launch's
/// sequences: the launch need not hold the previous window's sequences, nor in its order). `keep[i]` is clamped on the
/// device to `len[i]` and to the rows the record holds from `row0[i]`, so a stale or oversized count reads neither a
/// neighbour's rows nor past the record.
pub struct Owed<'a> {
    pub rec: &'a Record,
    pub row0: &'a DevBuf,
    pub len: &'a DevBuf,
    pub keep: &'a DevBuf,
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_gdp_pre(
            heads: i32,
            floor: *const f32,
            qkv: *const c_void,
            a: *const c_void,
            b: *const c_void,
            conv_w: *const c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            conv_pool: *const c_void,
            seq_start: *const i32,
            slot: *const i32,
            n_seq: i32,
            rows: i32,
            q: *mut f32,
            k: *mut f32,
            v: *mut c_void,
            g: *mut f32,
            beta: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_window(
            heads: i32,
            q: *const f32,
            k: *const f32,
            v: *const c_void,
            g: *const f32,
            beta: *const f32,
            s: *const f32,
            seq_start: *const i32,
            slot: *const i32,
            n_seq: i32,
            o: *mut c_void,
            tile: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_window_owed(
            heads: i32,
            q: *const f32,
            k: *const f32,
            v: *const c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            seq_start: *const i32,
            slot: *const i32,
            n_seq: i32,
            o: *mut c_void,
            owed_k: *const f32,
            owed_v: *const c_void,
            owed_g: *const f32,
            owed_beta: *const f32,
            owed_row0: *const i32,
            owed_len: *const i32,
            owed_keep: *const i32,
            owed_rows: i32,
            tile: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_commit_state(
            heads: i32,
            k: *const f32,
            v: *const c_void,
            g: *const f32,
            beta: *const f32,
            s: *mut f32,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            n_seq: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_commit_conv(
            heads: i32,
            qkv: *const c_void,
            conv_pool: *mut c_void,
            seq_start: *const i32,
            slot: *const i32,
            keep: *const i32,
            n_seq: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_prefill_workspace_bytes(heads: i32, rows: i32) -> usize;
        pub fn gb_gdp_prefill(
            heads: i32,
            floor: *const f32,
            qkv: *const c_void,
            a: *const c_void,
            b: *const c_void,
            conv_w: *const c_void,
            a_log: *const f32,
            dt_bias: *const f32,
            s: *mut f32,
            conv_pool: *mut c_void,
            seq_start: *const i32,
            slot: *const i32,
            n_seq: i32,
            rows: i32,
            workspace: *mut c_void,
            o: *mut c_void,
            tile: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_gdp_out_norm(
            heads: i32,
            o: *const c_void,
            gate: *const c_void,
            w: *const f32,
            eps: f32,
            y: *mut c_void,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

fn need(buf: &DevBuf, bytes: usize, what: &str) {
    assert!(buf.bytes() >= bytes, "gdp: {what} holds {} bytes, needs {bytes}", buf.bytes());
}

/// The head count and the decay bound the kernels run with: the handle every entry point hangs off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gdp {
    /// 24, 40 or 20; every call refuses any other.
    pub heads: usize,
    /// The lower bound of the log decay (`-exp(A_log) * softplus(decay + dt_bias)`), if the model has one.
    pub decay_floor: Option<f32>,
}

impl Gdp {
    /// The head counts the kernels are built for.
    pub const BUILT_HEADS: [usize; 3] = [24, 40, 20];
    pub const NANO: Gdp = Gdp { heads: HEADS, decay_floor: None };
    pub const FLASH: Gdp = Gdp { heads: 40, decay_floor: Some(-20.0) };

    /// The same arithmetic over `heads` of the heads (a rank's).
    pub const fn slice(self, heads: usize) -> Gdp {
        Gdp { heads, decay_floor: self.decay_floor }
    }

    pub const fn q_dim(&self) -> usize {
        self.heads * KEY_DIM
    }
    pub const fn k_dim(&self) -> usize {
        self.heads * UPDATES * KEY_DIM
    }
    pub const fn v_dim(&self) -> usize {
        self.heads * UPDATES * VALUE_DIM
    }
    /// Width of the core output and of the gate.
    pub const fn out_dim(&self) -> usize {
        self.heads * VALUE_DIM
    }
    /// Conv channels of a row: `[q | k | v]`.
    pub const fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }
    /// f32 elements of one slot of the S pool.
    pub const fn s_slot_elems(&self) -> usize {
        self.heads * VALUE_DIM * KEY_DIM
    }
    /// bf16 elements of one slot of the conv pool.
    pub const fn conv_slot_elems(&self) -> usize {
        CONV_STATE_ROWS * self.conv_dim()
    }
    /// Bytes of one row of a [`Record`].
    pub const fn record_row_bytes(&self) -> usize {
        (self.q_dim() + self.k_dim()) * 4 + self.v_dim() * 2 + self.heads * (1 + UPDATES) * 4
    }

    /// A record of `rows` rows of these heads.
    pub fn record(&self, rows: usize) -> Result<Record, CudaError> {
        Ok(Record {
            rows,
            q: DevBuf::alloc(rows * self.q_dim() * 4)?,
            k: DevBuf::alloc(rows * self.k_dim() * 4)?,
            v: DevBuf::alloc(rows * self.v_dim() * 2)?,
            g_decay: DevBuf::alloc(rows * self.heads * 4)?,
            beta: DevBuf::alloc(rows * self.heads * UPDATES * 4)?,
        })
    }

    fn floor_ptr(&self) -> *const f32 {
        self.decay_floor.as_ref().map_or(core::ptr::null(), |f| f as *const f32)
    }

    fn check_heads(&self, kernel: &str) -> Result<(), CudaError> {
        crate::nck_geom::check(kernel, "GDP head count", self.heads, &Self::BUILT_HEADS)
    }

    /// The head count is built and `rec` holds its rows at this head count.
    fn check(&self, rec: &Record, kernel: &str) -> Result<(), CudaError> {
        self.check_heads(kernel)?;
        need(&rec.q, rec.rows * self.q_dim() * 4, "record q");
        need(&rec.k, rec.rows * self.k_dim() * 4, "record k");
        need(&rec.v, rec.rows * self.v_dim() * 2, "record v");
        need(&rec.g_decay, rec.rows * self.heads * 4, "record decay");
        need(&rec.beta, rec.rows * self.heads * UPDATES * 4, "record beta");
        Ok(())
    }

    fn check_inputs(&self, x: &PreInputs, rows: usize) {
        need(x.qkv, rows * self.conv_dim() * 2, "qkv");
        need(x.a, rows * self.heads * 2, "a");
        need(x.b, rows * self.heads * UPDATES * 2, "b");
    }

    fn check_pre_weights(&self, w: &PreWeights) {
        need(w.conv_w, self.conv_dim() * CONV_TAPS * 2, "conv_w");
        need(w.a_log, self.heads * 4, "a_log");
        need(w.dt_bias, self.heads * 4, "dt_bias");
    }

    fn check_batch(&self, b: &Batch) {
        need(b.seq_start, (b.n_seq + 1) * 4, "seq_start");
        need(b.slot, b.n_seq * 4, "slot");
    }

    /// Conv + SiLU, l2norm of q and k, and the gates for every row of the batch. Reads (never writes) `conv_pool`; fills `rec`
    /// (`rec.rows >= batch.rows`).
    pub fn pre(
        &self,
        stream: &Stream,
        x: &PreInputs,
        w: &PreWeights,
        conv_pool: &DevBuf,
        batch: &Batch<'_>,
        rec: &mut Record,
    ) -> Result<(), CudaError> {
        assert!(rec.rows >= batch.rows, "gdp::pre: record has {} rows, batch {}", rec.rows, batch.rows);
        self.check(rec, "gdp::pre")?;
        self.check_inputs(x, batch.rows);
        self.check_pre_weights(w);
        self.check_batch(batch);
        need(conv_pool, batch.n_slots * self.conv_slot_elems() * 2, "conv pool");
        let rc = unsafe {
            ffi::gb_gdp_pre(
                self.heads as i32,
                self.floor_ptr(),
                x.qkv.ptr(),
                x.a.ptr(),
                x.b.ptr(),
                w.conv_w.ptr(),
                w.a_log.ptr() as *const f32,
                w.dt_bias.ptr() as *const f32,
                conv_pool.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                batch.n_seq as i32,
                batch.rows as i32,
                rec.q.ptr() as *mut f32,
                rec.k.ptr() as *mut f32,
                rec.v.ptr(),
                rec.g_decay.ptr() as *mut f32,
                rec.beta.ptr() as *mut f32,
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// The recurrence over every sequence's rows from its committed state, which is read and never written. `o` bf16
    /// `[rows, heads, 64]`.
    pub fn window(
        &self,
        stream: &Stream,
        rec: &Record,
        s_pool: &DevBuf,
        batch: &Batch<'_>,
        o: &mut DevBuf,
    ) -> Result<(), CudaError> {
        self.window_tiled(stream, rec, s_pool, batch, o, WindowTile::Auto)
    }

    /// [`Gdp::window`] with the kernel's tile chosen by the caller (benchmarks and the tile-invariance test).
    pub fn window_tiled(
        &self,
        stream: &Stream,
        rec: &Record,
        s_pool: &DevBuf,
        batch: &Batch<'_>,
        o: &mut DevBuf,
        tile: WindowTile,
    ) -> Result<(), CudaError> {
        assert!(rec.rows >= batch.rows, "gdp::window: record has {} rows, batch {}", rec.rows, batch.rows);
        self.check(rec, "gdp::window")?;
        self.check_batch(batch);
        need(s_pool, batch.n_slots * self.s_slot_elems() * 4, "S pool");
        need(o, batch.rows * self.out_dim() * 2, "o");
        let rc = unsafe {
            ffi::gb_gdp_window(
                self.heads as i32,
                rec.q.ptr() as *const f32,
                rec.k.ptr() as *const f32,
                rec.v.ptr(),
                rec.g_decay.ptr() as *const f32,
                rec.beta.ptr() as *const f32,
                s_pool.ptr() as *const f32,
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                batch.n_seq as i32,
                o.ptr(),
                tile.arg(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// [`Gdp::window`] that first replays the commit the previous window still owes into `s_pool` (one read and one write of the
    /// state a round instead of the window's read plus the commit's read and write). Equal, bit for bit, to
    /// [`Gdp::commit_state`] of the owed rows followed by [`Gdp::window`].
    pub fn window_owed(
        &self,
        stream: &Stream,
        rec: &Record,
        owed: &Owed<'_>,
        s_pool: &mut DevBuf,
        batch: &Batch<'_>,
        o: &mut DevBuf,
    ) -> Result<(), CudaError> {
        assert!(rec.rows >= batch.rows, "gdp::window_owed: record has {} rows, batch {}", rec.rows, batch.rows);
        self.check(rec, "gdp::window_owed")?;
        self.check_batch(batch);
        need(s_pool, batch.n_slots * self.s_slot_elems() * 4, "S pool");
        need(o, batch.rows * self.out_dim() * 2, "o");
        self.check(owed.rec, "gdp::window_owed")?;
        need(owed.row0, batch.n_seq * 4, "owed row0");
        need(owed.len, batch.n_seq * 4, "owed len");
        need(owed.keep, batch.n_seq * 4, "owed keep");
        let rc = unsafe {
            ffi::gb_gdp_window_owed(
                self.heads as i32,
                rec.q.ptr() as *const f32,
                rec.k.ptr() as *const f32,
                rec.v.ptr(),
                rec.g_decay.ptr() as *const f32,
                rec.beta.ptr() as *const f32,
                s_pool.ptr() as *mut f32,
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                batch.n_seq as i32,
                o.ptr(),
                owed.rec.k.ptr() as *const f32,
                owed.rec.v.ptr(),
                owed.rec.g_decay.ptr() as *const f32,
                owed.rec.beta.ptr() as *const f32,
                owed.row0.ptr() as *const i32,
                owed.len.ptr() as *const i32,
                owed.keep.ptr() as *const i32,
                owed.rec.rows as i32,
                WindowTile::Auto.arg(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// Replays the first `keep[i]` rows (i32 `[n_seq]`) of each sequence into the S pool.
    pub fn commit_state(
        &self,
        stream: &Stream,
        rec: &Record,
        s_pool: &mut DevBuf,
        batch: &Batch<'_>,
        keep: &DevBuf,
    ) -> Result<(), CudaError> {
        assert!(rec.rows >= batch.rows, "gdp::commit_state: record has {} rows, batch {}", rec.rows, batch.rows);
        self.check(rec, "gdp::commit_state")?;
        self.check_batch(batch);
        need(s_pool, batch.n_slots * self.s_slot_elems() * 4, "S pool");
        need(keep, batch.n_seq * 4, "keep");
        let rc = unsafe {
            ffi::gb_gdp_commit_state(
                self.heads as i32,
                rec.k.ptr() as *const f32,
                rec.v.ptr(),
                rec.g_decay.ptr() as *const f32,
                rec.beta.ptr() as *const f32,
                s_pool.ptr() as *mut f32,
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                keep.ptr() as *const i32,
                batch.n_seq as i32,
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// Advances the conv history by the first `keep[i]` pre-conv rows (`qkv`, as given to [`Gdp::pre`]) of each sequence.
    pub fn commit_conv(
        &self,
        stream: &Stream,
        qkv: &DevBuf,
        conv_pool: &mut DevBuf,
        batch: &Batch<'_>,
        keep: &DevBuf,
    ) -> Result<(), CudaError> {
        self.check_heads("gdp::commit_conv")?;
        self.check_batch(batch);
        need(qkv, batch.rows * self.conv_dim() * 2, "qkv");
        need(conv_pool, batch.n_slots * self.conv_slot_elems() * 2, "conv pool");
        need(keep, batch.n_seq * 4, "keep");
        let rc = unsafe {
            ffi::gb_gdp_commit_conv(
                self.heads as i32,
                qkv.ptr(),
                conv_pool.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                keep.ptr() as *const i32,
                batch.n_seq as i32,
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// [`Gdp::commit_state`] and [`Gdp::commit_conv`]: accept the first `keep[i]` rows of each sequence's window.
    pub fn commit(
        &self,
        stream: &Stream,
        rec: &Record,
        qkv: &DevBuf,
        s_pool: &mut DevBuf,
        conv_pool: &mut DevBuf,
        batch: &Batch<'_>,
        keep: &DevBuf,
    ) -> Result<(), CudaError> {
        self.commit_state(stream, rec, s_pool, batch, keep)?;
        self.commit_conv(stream, qkv, conv_pool, batch, keep)
    }

    /// Bytes of the workspace a [`Gdp::prefill`] of `rows` rows needs: one compact record, 1,440 bytes a head and row (the bf16 conv output of
    /// q and k, a norm a unit, v, the gates), each part rounded up to 256 bytes. The chain normalises q and k while it stages
    /// them, with `pre`'s own operations, so the bits are those of a [`Record`].
    pub fn prefill_workspace_bytes(&self, rows: usize) -> usize {
        unsafe { ffi::gb_gdp_prefill_workspace_bytes(self.heads as i32, rows as i32) }
    }

    /// Runs whole sequences: every row advances the state and the conv history. `o` bf16 `[rows, heads, 64]`. Bit-identical to
    /// the serial decode path over the same rows, however the rows are cut into calls.
    pub fn prefill(
        &self,
        stream: &Stream,
        x: &PreInputs,
        w: &PreWeights,
        s_pool: &mut DevBuf,
        conv_pool: &mut DevBuf,
        batch: &Batch<'_>,
        ws: &mut DevBuf,
        o: &mut DevBuf,
    ) -> Result<(), CudaError> {
        self.prefill_tiled(stream, x, w, s_pool, conv_pool, batch, ws, o, ChainTile::Auto)
    }

    /// [`Gdp::prefill`] with the chain kernel's tile chosen by the caller (benchmarks and the tile-invariance test).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tiled(
        &self,
        stream: &Stream,
        x: &PreInputs,
        w: &PreWeights,
        s_pool: &mut DevBuf,
        conv_pool: &mut DevBuf,
        batch: &Batch<'_>,
        ws: &mut DevBuf,
        o: &mut DevBuf,
        tile: ChainTile,
    ) -> Result<(), CudaError> {
        self.check_heads("gdp::prefill")?;
        self.check_inputs(x, batch.rows);
        self.check_pre_weights(w);
        self.check_batch(batch);
        need(o, batch.rows * self.out_dim() * 2, "o");
        need(ws, self.prefill_workspace_bytes(batch.rows), "workspace");
        need(s_pool, batch.n_slots * self.s_slot_elems() * 4, "S pool");
        need(conv_pool, batch.n_slots * self.conv_slot_elems() * 2, "conv pool");
        let rc = unsafe {
            ffi::gb_gdp_prefill(
                self.heads as i32,
                self.floor_ptr(),
                x.qkv.ptr(),
                x.a.ptr(),
                x.b.ptr(),
                w.conv_w.ptr(),
                w.a_log.ptr() as *const f32,
                w.dt_bias.ptr() as *const f32,
                s_pool.ptr() as *mut f32,
                conv_pool.ptr(),
                batch.seq_start.ptr() as *const i32,
                batch.slot.ptr() as *const i32,
                batch.n_seq as i32,
                batch.rows as i32,
                ws.ptr(),
                o.ptr(),
                tile.arg(),
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }

    /// The output gate and group norm: `y = (t / sqrt(mean(t^2) + eps)) * w` with `t = o * silu(gate)`, per row and head over
    /// the 64 values. `o`, `gate`, `y` bf16 `[rows, heads * 64]` (`y` must not alias the inputs), `w` f32 `[heads * 64]`.
    pub fn out_norm(
        &self,
        stream: &Stream,
        o: &DevBuf,
        gate: &DevBuf,
        w: &DevBuf,
        eps: f32,
        y: &mut DevBuf,
        rows: usize,
    ) -> Result<(), CudaError> {
        self.check_heads("gdp::out_norm")?;
        need(o, rows * self.out_dim() * 2, "o");
        need(gate, rows * self.out_dim() * 2, "gate");
        need(w, self.out_dim() * 4, "norm weight");
        need(y, rows * self.out_dim() * 2, "y");
        let rc = unsafe {
            ffi::gb_gdp_out_norm(
                self.heads as i32,
                o.ptr(),
                gate.ptr(),
                w.ptr() as *const f32,
                eps,
                y.ptr(),
                rows as i32,
                stream.raw(),
            )
        };
        CudaError::check(rc)
    }
}

/// Conv + SiLU, l2norm of q and k, and the gates for every row of the batch. Reads (never writes) `conv_pool`; fills `rec`
/// (`rec.rows >= batch.rows`).
pub fn pre(
    stream: &Stream,
    x: &PreInputs,
    w: &PreWeights,
    conv_pool: &DevBuf,
    batch: &Batch<'_>,
    rec: &mut Record,
) -> Result<(), CudaError> {
    Gdp::NANO.pre(stream, x, w, conv_pool, batch, rec)
}

/// The recurrence over every sequence's rows from its committed state, which is read and never written. `o` bf16
/// `[rows, 24, 64]`.
pub fn window(stream: &Stream, rec: &Record, s_pool: &DevBuf, batch: &Batch<'_>, o: &mut DevBuf) -> Result<(), CudaError> {
    Gdp::NANO.window(stream, rec, s_pool, batch, o)
}

/// [`window`] with the kernel's tile chosen by the caller (benchmarks and the tile-invariance test).
pub fn window_tiled(
    stream: &Stream,
    rec: &Record,
    s_pool: &DevBuf,
    batch: &Batch<'_>,
    o: &mut DevBuf,
    tile: WindowTile,
) -> Result<(), CudaError> {
    Gdp::NANO.window_tiled(stream, rec, s_pool, batch, o, tile)
}

/// [`window`] that first replays the commit the previous window still owes into `s_pool` (one read and one write of the
/// state a round instead of the window's read plus the commit's read and write). Equal, bit for bit, to
/// [`commit_state`] of the owed rows followed by [`window`].
pub fn window_owed(
    stream: &Stream,
    rec: &Record,
    owed: &Owed<'_>,
    s_pool: &mut DevBuf,
    batch: &Batch<'_>,
    o: &mut DevBuf,
) -> Result<(), CudaError> {
    Gdp::NANO.window_owed(stream, rec, owed, s_pool, batch, o)
}

/// Replays the first `keep[i]` rows (i32 `[n_seq]`) of each sequence into the S pool.
pub fn commit_state(
    stream: &Stream,
    rec: &Record,
    s_pool: &mut DevBuf,
    batch: &Batch<'_>,
    keep: &DevBuf,
) -> Result<(), CudaError> {
    Gdp::NANO.commit_state(stream, rec, s_pool, batch, keep)
}

/// Advances the conv history by the first `keep[i]` pre-conv rows (`qkv`, as given to [`pre`]) of each sequence.
pub fn commit_conv(
    stream: &Stream,
    qkv: &DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    keep: &DevBuf,
) -> Result<(), CudaError> {
    Gdp::NANO.commit_conv(stream, qkv, conv_pool, batch, keep)
}

/// [`commit_state`] and [`commit_conv`]: accept the first `keep[i]` rows of each sequence's window.
pub fn commit(
    stream: &Stream,
    rec: &Record,
    qkv: &DevBuf,
    s_pool: &mut DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    keep: &DevBuf,
) -> Result<(), CudaError> {
    Gdp::NANO.commit(stream, rec, qkv, s_pool, conv_pool, batch, keep)
}

/// Bytes of the workspace a [`prefill`] of `rows` rows needs: one compact record, 34,560 bytes a row (the bf16 conv output of
/// q and k, a norm a unit, v, the gates), each part rounded up to 256 bytes. The chain normalises q and k while it stages
/// them, with `pre`'s own operations, so the bits are those of a [`Record`].
pub fn prefill_workspace_bytes(rows: usize) -> usize {
    Gdp::NANO.prefill_workspace_bytes(rows)
}

/// Runs whole sequences: every row advances the state and the conv history. `o` bf16 `[rows, 24, 64]`. Bit-identical to
/// the serial decode path over the same rows, however the rows are cut into calls.
pub fn prefill(
    stream: &Stream,
    x: &PreInputs,
    w: &PreWeights,
    s_pool: &mut DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    ws: &mut DevBuf,
    o: &mut DevBuf,
) -> Result<(), CudaError> {
    Gdp::NANO.prefill(stream, x, w, s_pool, conv_pool, batch, ws, o)
}

/// [`prefill`] with the chain kernel's tile chosen by the caller (benchmarks and the tile-invariance test).
#[allow(clippy::too_many_arguments)]
pub fn prefill_tiled(
    stream: &Stream,
    x: &PreInputs,
    w: &PreWeights,
    s_pool: &mut DevBuf,
    conv_pool: &mut DevBuf,
    batch: &Batch<'_>,
    ws: &mut DevBuf,
    o: &mut DevBuf,
    tile: ChainTile,
) -> Result<(), CudaError> {
    Gdp::NANO.prefill_tiled(stream, x, w, s_pool, conv_pool, batch, ws, o, tile)
}

/// The output gate and group norm: `y = (t / sqrt(mean(t^2) + eps)) * w` with `t = o * silu(gate)`, per row and head over
/// the 64 values. `o`, `gate`, `y` bf16 `[rows, 1536]` (`y` must not alias the inputs), `w` f32 `[1536]`.
pub fn out_norm(
    stream: &Stream,
    o: &DevBuf,
    gate: &DevBuf,
    w: &DevBuf,
    eps: f32,
    y: &mut DevBuf,
    rows: usize,
) -> Result<(), CudaError> {
    Gdp::NANO.out_norm(stream, o, gate, w, eps, y, rows)
}

/// The GDP arithmetic on the host, op for op what the kernels do: f32, the same reduction tree, fused multiply-adds where
/// the kernels fuse (`f32::mul_add`, exact on every target). Given the same record (q, k, v, g, beta) it reproduces the device's state and outputs bit for bit. The prep stage
/// ([`reference::pre`]) uses the host's `exp` and `ln_1p`, which may differ from the device's in the last place, so prep
/// results are compared numerically.
pub mod reference {
    use super::*;
    use crate::num::{bf16_to_f32, f32_to_bf16};

    /// 128^-0.5 as the device holds it (0x3DB504F3). The shortest decimal that names it is not used: `0.088_388_35`
    /// parses to the next float up.
    const Q_SCALE: f32 = f32::from_bits(0x3DB5_04F3);
    const L2_EPS: f32 = 1e-6;

    /// The butterfly over 32 lane sums: for m in 16, 8, 4, 2, 1, every lane becomes `p[l] + p[l ^ m]`.
    fn butterfly(mut p: [f32; 32]) -> f32 {
        let mut m = 16;
        while m > 0 {
            for l in 0..32 {
                if l & m == 0 {
                    let t = p[l] + p[l ^ m];
                    p[l] = t;
                    p[l ^ m] = t;
                }
            }
            m >>= 1;
        }
        p[0]
    }

    /// The reduction of the prep's sum of squares over 128 values: lane sums `((x[4l] + x[4l+1]) + x[4l+2]) + x[4l+3]`,
    /// then the butterfly over the 32 lanes. (The recurrence's dot product is [`dot`]: the same butterfly over fused lanes.)
    pub fn tree_sum(x: &[f32; KEY_DIM]) -> f32 {
        let mut p = [0f32; 32];
        for (l, pl) in p.iter_mut().enumerate() {
            *pl = ((x[4 * l] + x[4 * l + 1]) + x[4 * l + 2]) + x[4 * l + 3];
        }
        butterfly(p)
    }

    /// A value row's dot product with a key: per lane of 4 keys, the first product rounded and the other three fused into
    /// the running sum (`fma`), then the butterfly over the 32 lanes.
    pub fn dot(s: &[f32], k: &[f32]) -> f32 {
        assert!(s.len() == KEY_DIM && k.len() == KEY_DIM);
        let mut p = [0f32; 32];
        for (l, pl) in p.iter_mut().enumerate() {
            let i = 4 * l;
            *pl = s[i + 3].mul_add(k[i + 3], s[i + 2].mul_add(k[i + 2], s[i + 1].mul_add(k[i + 1], s[i] * k[i])));
        }
        butterfly(p)
    }

    /// A host record: the layouts of [`Record`].
    #[derive(Clone, Debug, PartialEq, Default)]
    pub struct HostRecord {
        pub q: Vec<f32>,
        pub k: Vec<f32>,
        pub v: Vec<u16>,
        pub g: Vec<f32>,
        pub beta: Vec<f32>,
    }

    impl HostRecord {
        pub fn rows(&self) -> usize {
            self.g.len() / HEADS
        }

        /// Heads `h0..h0 + heads` of a record of `all` heads.
        pub fn heads_of(&self, all: usize, h0: usize, heads: usize) -> HostRecord {
            fn cut<T: Copy>(v: &[T], all: usize, h0: usize, heads: usize, width: usize) -> Vec<T> {
                v.chunks(all * width).flat_map(|r| r[h0 * width..(h0 + heads) * width].iter().copied()).collect()
            }
            HostRecord {
                q: cut(&self.q, all, h0, heads, KEY_DIM),
                k: cut(&self.k, all, h0, heads, UPDATES * KEY_DIM),
                v: cut(&self.v, all, h0, heads, UPDATES * VALUE_DIM),
                g: cut(&self.g, all, h0, heads, 1),
                beta: cut(&self.beta, all, h0, heads, UPDATES),
            }
        }
    }

    /// Conv + SiLU of one sequence's rows, rounded to bf16 once: `[rows, channels]`, the channels taken from the state's length. fp32 products accumulated oldest tap
    /// first; `conv_state` bf16 `[3, channels]` (oldest first) stands in for the rows before the first.
    pub fn conv_silu(qkv: &[u16], conv_w: &[u16], conv_state: &[u16]) -> Vec<u16> {
        let conv_dim = conv_state.len() / CONV_STATE_ROWS;
        let rows = qkv.len() / conv_dim;
        assert_eq!(qkv.len(), rows * conv_dim);
        assert_eq!(conv_w.len(), conv_dim * CONV_TAPS);
        assert_eq!(conv_state.len(), CONV_STATE_ROWS * conv_dim);
        let x = |t: isize, ch: usize| -> f32 {
            if t >= 0 {
                bf16_to_f32(qkv[t as usize * conv_dim + ch])
            } else {
                bf16_to_f32(conv_state[(3 + t) as usize * conv_dim + ch])
            }
        };
        let mut c = vec![0u16; rows * conv_dim];
        for t in 0..rows {
            for ch in 0..conv_dim {
                let mut acc = 0f32;
                for j in 0..CONV_TAPS {
                    acc += x(t as isize - 3 + j as isize, ch) * bf16_to_f32(conv_w[ch * CONV_TAPS + j]);
                }
                c[t * conv_dim + ch] = f32_to_bf16(acc / (1.0 + (-acc).exp()));
            }
        }
        c
    }

    /// The prep of one sequence's rows: `qkv` bf16 `[rows, 16896]`, `a` `[rows, 24]`, `b` `[rows, 24, 3]`, `conv_w` bf16
    /// `[16896, 4]`, `conv_state` bf16 `[3, 16896]` (oldest first).
    pub fn pre(
        qkv: &[u16],
        a: &[u16],
        b: &[u16],
        conv_w: &[u16],
        a_log: &[f32],
        dt_bias: &[f32],
        conv_state: &[u16],
    ) -> HostRecord {
        pre_for(Gdp::NANO, qkv, a, b, conv_w, a_log, dt_bias, conv_state)
    }

    /// [`pre`] at `gdp`'s head count and decay bound.
    #[allow(clippy::too_many_arguments)]
    pub fn pre_for(
        gdp: Gdp,
        qkv: &[u16],
        a: &[u16],
        b: &[u16],
        conv_w: &[u16],
        a_log: &[f32],
        dt_bias: &[f32],
        conv_state: &[u16],
    ) -> HostRecord {
        let rows = a.len() / gdp.heads;
        assert_eq!(qkv.len(), rows * gdp.conv_dim());
        assert_eq!(b.len(), rows * gdp.heads * UPDATES);
        let conv = conv_silu(qkv, conv_w, conv_state);
        let mut r = HostRecord {
            q: vec![0.0; rows * gdp.q_dim()],
            k: vec![0.0; rows * gdp.k_dim()],
            v: vec![0; rows * gdp.v_dim()],
            g: vec![0.0; rows * gdp.heads],
            beta: vec![0.0; rows * gdp.heads * UPDATES],
        };
        for t in 0..rows {
            let c: Vec<f32> = conv[t * gdp.conv_dim()..(t + 1) * gdp.conv_dim()].iter().map(|&x| bf16_to_f32(x)).collect();
            // q and k: units of 128 channels, l2-normalised
            for unit in 0..(gdp.q_dim() + gdp.k_dim()) / KEY_DIM {
                let seg = &c[unit * KEY_DIM..(unit + 1) * KEY_DIM];
                let mut sq = [0f32; KEY_DIM];
                for i in 0..KEY_DIM {
                    sq[i] = seg[i] * seg[i];
                }
                let nrm = (tree_sum(&sq) + L2_EPS).sqrt();
                if unit < gdp.heads {
                    for i in 0..KEY_DIM {
                        r.q[(t * gdp.heads + unit) * KEY_DIM + i] = (seg[i] / nrm) * Q_SCALE;
                    }
                } else {
                    let ku = unit - gdp.heads;
                    for i in 0..KEY_DIM {
                        r.k[(t * gdp.heads * UPDATES + ku) * KEY_DIM + i] = seg[i] / nrm;
                    }
                }
            }
            for i in 0..gdp.v_dim() {
                r.v[t * gdp.v_dim() + i] = f32_to_bf16(c[gdp.q_dim() + gdp.k_dim() + i]);
            }
            for h in 0..gdp.heads {
                let av = bf16_to_f32(a[t * gdp.heads + h]) + dt_bias[h];
                let sp = if av > 20.0 { av } else { av.exp().ln_1p() };
                let ld = -a_log[h].exp() * sp;
                r.g[t * gdp.heads + h] = gdp.decay_floor.map_or(ld, |f| if ld < f { f } else { ld }).exp();
                for j in 0..UPDATES {
                    let bv = bf16_to_f32(b[(t * gdp.heads + h) * UPDATES + j]);
                    r.beta[(t * gdp.heads + h) * UPDATES + j] = 1.0 / (1.0 + (-bv).exp());
                }
            }
        }
        r
    }

    /// One token (record row `row`) on one slot's state `s` (`[24][64][128]`): the decay, the three updates, and the
    /// output `[24][64]` in bf16.
    pub fn token(s: &mut [f32], rec: &HostRecord, row: usize) -> Vec<u16> {
        token_for(Gdp::NANO, s, rec, row)
    }

    /// [`token`] at `gdp`'s head count.
    pub fn token_for(gdp: Gdp, s: &mut [f32], rec: &HostRecord, row: usize) -> Vec<u16> {
        assert_eq!(s.len(), gdp.s_slot_elems());
        let mut o = vec![0u16; gdp.out_dim()];
        for h in 0..gdp.heads {
            let rh = row * gdp.heads + h;
            let g = rec.g[rh];
            let q = &rec.q[rh * KEY_DIM..(rh + 1) * KEY_DIM];
            for r in 0..VALUE_DIM {
                let srow = &mut s[(h * VALUE_DIM + r) * KEY_DIM..(h * VALUE_DIM + r + 1) * KEY_DIM];
                for j in 0..UPDATES {
                    let k = &rec.k[(rh * UPDATES + j) * KEY_DIM..(rh * UPDATES + j + 1) * KEY_DIM];
                    if j == 0 {
                        for x in srow.iter_mut() {
                            *x *= g;
                        }
                    }
                    let mem = dot(srow, k);
                    let delta = (bf16_to_f32(rec.v[(rh * UPDATES + j) * VALUE_DIM + r]) - mem) * rec.beta[rh * UPDATES + j];
                    for i in 0..KEY_DIM {
                        srow[i] = k[i].mul_add(delta, srow[i]);
                    }
                }
                o[h * VALUE_DIM + r] = f32_to_bf16(dot(srow, q));
            }
        }
        o
    }

    /// The conv history after `n` more pre-conv rows: the last 3 rows of `concat(old, qkv[..n])`.
    pub fn conv_commit(old: &[u16], qkv: &[u16], n: usize) -> Vec<u16> {
        let mut all = old.to_vec();
        all.extend_from_slice(&qkv[..n * (old.len() / CONV_STATE_ROWS)]);
        all[all.len() - old.len()..].to_vec()
    }

    /// The output gate and group norm of [`super::out_norm`] (host `exp` in the SiLU, so compared numerically).
    pub fn out_norm(o: &[u16], gate: &[u16], w: &[f32], eps: f32) -> Vec<u16> {
        assert_eq!(o.len(), gate.len());
        assert_eq!(o.len() % w.len(), 0);
        assert_eq!(w.len() % VALUE_DIM, 0);
        let mut y = vec![0u16; o.len()];
        for g0 in (0..o.len()).step_by(VALUE_DIM) {
            let mut t = [0f32; VALUE_DIM];
            for i in 0..VALUE_DIM {
                let z = bf16_to_f32(gate[g0 + i]);
                t[i] = bf16_to_f32(o[g0 + i]) * (z * (1.0 / (1.0 + (-z).exp())));
            }
            let mut p = [0f32; 32];
            for (l, pl) in p.iter_mut().enumerate() {
                *pl = t[2 * l] * t[2 * l] + t[2 * l + 1] * t[2 * l + 1];
            }
            let nrm = (butterfly(p) * (1.0 / VALUE_DIM as f32) + eps).sqrt();
            for i in 0..VALUE_DIM {
                y[g0 + i] = f32_to_bf16((t[i] / nrm) * w[g0 % w.len() + i]);
            }
        }
        y
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> f32 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 40) as f32 / 16_777_216.0
            }
            fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
                (0..n).map(|_| lo + (hi - lo) * self.next()).collect()
            }
            fn bf(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u16> {
                self.vec(n, lo, hi).iter().map(|&x| f32_to_bf16(x)).collect()
            }
        }

        #[test]
        fn tree_sum_is_the_documented_tree() {
            // exact small integers: any order gives the same sum, and the count is right
            let mut x = [0f32; KEY_DIM];
            for (i, v) in x.iter_mut().enumerate() {
                *v = i as f32;
            }
            assert_eq!(tree_sum(&x), (127 * 128 / 2) as f32);
            // order sensitivity: 2^24 in key 0 swallows a 1 added to it directly, so the placement shows the pairing
            let big = 16_777_216.0f32;
            let mut x = [0f32; KEY_DIM];
            x[0] = big;
            x[1] = 1.0; // same lane, added to x[0] first: lost
            x[4] = 1.0; // lane 1, meets lane 0 only at the last level, after pairing with lanes 17, 9, 5, 3
            assert_eq!(tree_sum(&x), big);
            x[4 * 3] = 1.0; // lane 3 pairs with lane 1 at level m = 2: 1 + 1 = 2 survives the final add to 2^24
            assert_eq!(tree_sum(&x), big + 2.0);
        }

        /// The three updates of a token are a product of generalised Householder maps: with decay 1 and v = 0,
        /// `S' = S (I - b0 k0 k0^T)(I - b1 k1 k1^T)(I - b2 k2 k2^T)`, checked against that expression in f64.
        #[test]
        fn token_is_a_product_of_three_householder_updates() {
            let mut rng = Rng(0x6764_7031);
            let qkv = rng.bf(CONV_DIM, -3.0, 3.0);
            let conv_w = rng.bf(CONV_DIM * CONV_TAPS, -0.6, 0.6);
            let conv_state = rng.bf(CONV_SLOT_ELEMS, -3.0, 3.0);
            let (a, b) = (rng.bf(HEADS, -3.0, 3.0), rng.bf(HEADS * UPDATES, -3.0, 3.0));
            let (a_log, dt_bias) = (rng.vec(HEADS, -1.5, 1.5), rng.vec(HEADS, -1.0, 1.0));
            let mut rec = pre(&qkv, &a, &b, &conv_w, &a_log, &dt_bias, &conv_state);
            rec.g.iter_mut().for_each(|g| *g = 1.0);
            rec.v.iter_mut().for_each(|v| *v = 0);
            let s0 = rng.vec(S_SLOT_ELEMS, -0.4, 0.4);
            let mut s = s0.clone();
            let o = token(&mut s, &rec, 0);
            let mut worst = 0f64;
            for h in 0..HEADS {
                for r in 0..VALUE_DIM {
                    let mut row: Vec<f64> = s0[(h * VALUE_DIM + r) * KEY_DIM..][..KEY_DIM].iter().map(|&x| x as f64).collect();
                    for j in 0..UPDATES {
                        let k: Vec<f64> = rec.k[(h * UPDATES + j) * KEY_DIM..][..KEY_DIM].iter().map(|&x| x as f64).collect();
                        let d: f64 = row.iter().zip(&k).map(|(x, y)| x * y).sum::<f64>() * rec.beta[h * UPDATES + j] as f64;
                        for i in 0..KEY_DIM {
                            row[i] -= d * k[i];
                        }
                    }
                    for i in 0..KEY_DIM {
                        worst = worst.max((row[i] - s[(h * VALUE_DIM + r) * KEY_DIM + i] as f64).abs());
                    }
                    let want: f64 = row.iter().zip(&rec.q[h * KEY_DIM..][..KEY_DIM]).map(|(x, &y)| x * y as f64).sum();
                    // the output carries one bf16 rounding
                    let got = bf16_to_f32(o[h * VALUE_DIM + r]) as f64;
                    assert!((want - got).abs() <= want.abs() / 256.0 + 1e-6, "head {h} row {r}: {got} vs {want}");
                }
            }
            assert!(worst < 2e-6, "worst abs state error {worst}");
        }

        /// A normalised key with beta = 1 is stored exactly: after the token, `S k_2 = v_2` up to rounding.
        #[test]
        fn last_update_with_unit_beta_stores_its_value() {
            let mut rng = Rng(0x6764_7032);
            let qkv = rng.bf(CONV_DIM, -3.0, 3.0);
            let conv_w = rng.bf(CONV_DIM * CONV_TAPS, -0.6, 0.6);
            let conv_state = rng.bf(CONV_SLOT_ELEMS, -3.0, 3.0);
            let (a, b) = (rng.bf(HEADS, -3.0, 3.0), rng.bf(HEADS * UPDATES, -3.0, 3.0));
            let (a_log, dt_bias) = (rng.vec(HEADS, -1.5, 1.5), rng.vec(HEADS, -1.0, 1.0));
            let mut rec = pre(&qkv, &a, &b, &conv_w, &a_log, &dt_bias, &conv_state);
            rec.beta.iter_mut().for_each(|x| *x = 1.0);
            let mut s = rng.vec(S_SLOT_ELEMS, -0.4, 0.4);
            token(&mut s, &rec, 0);
            for h in 0..HEADS {
                let k = &rec.k[(h * UPDATES + 2) * KEY_DIM..][..KEY_DIM];
                for r in 0..VALUE_DIM {
                    let got = dot(&s[(h * VALUE_DIM + r) * KEY_DIM..][..KEY_DIM], k);
                    let want = bf16_to_f32(rec.v[(h * UPDATES + 2) * VALUE_DIM + r]);
                    assert!((got - want).abs() < 1e-3, "head {h} row {r}: {got} vs {want}");
                }
            }
        }

        #[test]
        fn pre_normalises_and_reads_history() {
            let mut rng = Rng(0x6764_7033);
            let rows = 5;
            let qkv = rng.bf(rows * CONV_DIM, -3.0, 3.0);
            let conv_w = rng.bf(CONV_DIM * CONV_TAPS, -0.6, 0.6);
            let conv_state = rng.bf(CONV_SLOT_ELEMS, -3.0, 3.0);
            let (a, b) = (rng.bf(rows * HEADS, -3.0, 3.0), rng.bf(rows * HEADS * UPDATES, -3.0, 3.0));
            let (a_log, dt_bias) = (rng.vec(HEADS, -1.5, 1.5), rng.vec(HEADS, -1.0, 1.0));
            let whole = pre(&qkv, &a, &b, &conv_w, &a_log, &dt_bias, &conv_state);
            for unit in 0..rows * HEADS * UPDATES {
                let n: f64 = whole.k[unit * KEY_DIM..][..KEY_DIM].iter().map(|&x| (x as f64) * (x as f64)).sum();
                assert!((n - 1.0).abs() < 1e-4, "k unit {unit} has squared norm {n}");
            }
            for unit in 0..rows * HEADS {
                let n: f64 = whole.q[unit * KEY_DIM..][..KEY_DIM].iter().map(|&x| (x as f64) * (x as f64)).sum();
                assert!((n * KEY_DIM as f64 - 1.0).abs() < 1e-4, "q unit {unit} has squared norm {n}");
            }
            assert!(whole.g.iter().all(|&g| g > 0.0 && g <= 1.0) && whole.beta.iter().all(|&b| b > 0.0 && b < 1.0));
            // cut after 2 rows: the second part reads its history from the committed conv state, and nothing changes
            let cut = 2;
            let first = pre(
                &qkv[..cut * CONV_DIM],
                &a[..cut * HEADS],
                &b[..cut * HEADS * UPDATES],
                &conv_w,
                &a_log,
                &dt_bias,
                &conv_state,
            );
            let mid = conv_commit(&conv_state, &qkv, cut);
            let second =
                pre(&qkv[cut * CONV_DIM..], &a[cut * HEADS..], &b[cut * HEADS * UPDATES..], &conv_w, &a_log, &dt_bias, &mid);
            let mut joined = first;
            joined.q.extend(second.q);
            joined.k.extend(second.k);
            joined.v.extend(second.v);
            joined.g.extend(second.g);
            joined.beta.extend(second.beta);
            assert!(joined == whole);
            assert_eq!(conv_commit(&mid, &qkv[cut * CONV_DIM..], rows - cut), conv_commit(&conv_state, &qkv, rows));
        }

        #[test]
        fn out_norm_gives_unit_group_rms_times_weight() {
            let mut rng = Rng(0x6764_7034);
            let (o, gate) = (rng.bf(2 * OUT_DIM, -2.0, 2.0), rng.bf(2 * OUT_DIM, -3.0, 3.0));
            let y = out_norm(&o, &gate, &vec![1.0; OUT_DIM], 1e-5);
            for g0 in (0..y.len()).step_by(VALUE_DIM) {
                let ms: f64 =
                    y[g0..g0 + VALUE_DIM].iter().map(|&x| (bf16_to_f32(x) as f64).powi(2)).sum::<f64>() / VALUE_DIM as f64;
                assert!((ms - 1.0).abs() < 2e-2, "group at {g0}: mean square {ms}");
            }
        }
    }
}
