//! The lockstep of a two-rank NemoChonk group: [`crate::lockstep`] at this family's calls.
//!
//! **What is replayed is the engine's own call stream.** Rank 0's engine drives a [`Group`], which implements
//! [`gb_engine::Backend`]; every call that changes state or reaches an exchange is numbered, sent to the follower ([`Call`]) and
//! applied by both ranks to the same backend over their halves of the model. Everything the backend decides for itself (where a
//! slice ends, whether a window is fused with the next round, which graph it captures, which snapshot slot it takes) is a function
//! of the calls before it, so both ranks decide alike and issue the same exchanges in the same order. The gathers leave the whole
//! logits on both ranks, so each computes the same candidates; the follower's acknowledgement carries their digest and a
//! difference in one bit loses the group with the call's name.
//!
//! **What stays on rank 0:** the reads of a row it already holds (`full_row`, `watch_full_rows`), counters and capabilities.
//!
//! **Long prompts cross the wire once.** The engine hands a slice the whole prompt and a drafting round the whole sequence. Both
//! ranks keep each slot's text ([`Texts`]) and a call carries the difference ([`Edit`]).
//!
//! **Images.** Rank 0 alone has the vision tower. A slice that takes rows of an image carries them ([`SliceImage`]: the image's place
//! and grid, and the slice's rows), so a follower needs no tower and no memory for one. Rank 0 checks the request's images before it
//! sends anything: a refusal reaches no other rank.
//!
//! **Errors.** A recoverable error (a refused request) is raised by both ranks alike and is part of the digest; a fatal one on
//! either rank ends the group.

use super::forward::ForwardError;
use super::vision_serve::{images_hash, prefill_by_slices, SliceImage};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::{self, CallReply, Dec, Enc, FamilyCall, LockstepRuntime, WireError};
use crate::rows::RowBatch;
use gb_engine::score::{RowRecords, ScoreStep};
use gb_engine::{
    Backend, BackendError, CutStep, FreePages, FullRow, FullRows, GraphTelemetry, ImageSpan, PrefillStep, PrefixStore, Proposal,
    ProposeRequest, RowAt, RowLimit, RowOutput, RowRequest, StepBudgetSource,
};
use gb_sampling::Sampling;
use gb_sched::prefix::{Captured, PrefixHandle};
use std::path::Path;

pub type BootGate = lockstep::BootGate<Call>;
pub type Link = lockstep::Link<Call>;
pub type Rendezvous<'a> = lockstep::Rendezvous<'a, Call>;

/// A backend a rank of a group can run. Its slots and its prefix cache are sized alike on every rank before the first call
/// ([`super::tp_boot`]).
pub trait RankBackend: Backend {
    /// Whether the model's own drafter is loaded (compared across the ranks at the end of the boot).
    fn drafts(&self) -> bool;
    /// The image rows the slice of `prompt` at `done` takes, for the ranks without the tower; an error for images a slice would refuse.
    fn slice_images(
        &self,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        cuts: &[usize],
    ) -> Result<Vec<SliceImage>, ForwardError>;
    /// The width of the model's rows.
    fn dim(&self) -> usize;
}

impl RankBackend for super::backend::NemoChonkBackend<'_> {
    fn drafts(&self) -> bool {
        self.has_drafter()
    }
    fn slice_images(
        &self,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        cuts: &[usize],
    ) -> Result<Vec<SliceImage>, ForwardError> {
        self.slice_images(prompt, images, done, cuts)
    }
    fn dim(&self) -> usize {
        self.dim()
    }
}

// ------------------------------------------------------------------------------------------------------------------- texts

/// How a slot's text differs from the one both ranks hold: its first `keep` tokens, then `tail`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edit {
    pub keep: u32,
    pub tail: Vec<u32>,
}

/// The text of every slot, the same on every rank after the same calls.
#[derive(Default)]
pub struct Texts(Vec<Vec<u32>>);

impl Texts {
    /// The edit that makes `slot`'s text `now` (rank 0), applied here too.
    fn edit(&mut self, slot: usize, now: &[u32]) -> Edit {
        let old = self.at(slot);
        let most = old.len().min(now.len());
        // the usual case is an append: one comparison of the whole prefix, not a search
        let keep = if old[..most] == now[..most] { most } else { (0..most).take_while(|&i| old[i] == now[i]).count() };
        let e = Edit { keep: keep as u32, tail: now[keep..].to_vec() };
        old.truncate(keep);
        old.extend_from_slice(&e.tail);
        e
    }

    /// Applies rank 0's edit (a follower).
    fn apply(&mut self, slot: usize, e: &Edit) -> Result<&[u32], ModelError> {
        let old = self.at(slot);
        if e.keep as usize > old.len() {
            return Err(ModelError::StateLost(format!(
                "slot {slot} holds {} tokens and rank 0 keeps {} of them: the ranks hold different texts",
                old.len(),
                e.keep
            )));
        }
        old.truncate(e.keep as usize);
        old.extend_from_slice(&e.tail);
        Ok(old)
    }

    fn at(&mut self, slot: usize) -> &mut Vec<u32> {
        if self.0.len() <= slot {
            self.0.resize_with(slot + 1, Vec::new);
        }
        &mut self.0[slot]
    }
}

// ------------------------------------------------------------------------------------------------------------------- the calls

/// The [`Backend`] calls a group replays.
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    RowLimit(Option<u32>),
    Quiesce,
    Prefill {
        slot: u32,
        start: u64,
        tokens: Vec<u32>,
        candidates: u32,
    },
    /// `prefill_slice`, or `prefill_slice_cuts` with `cuts`; `images`: the image rows the slice takes.
    Slice {
        slot: u32,
        text: Edit,
        done: u64,
        candidates: u32,
        cuts: Option<Vec<u32>>,
        images: Vec<SliceImage>,
    },
    Step {
        rows: Vec<StepRows>,
        candidates: u32,
    },
    Commit {
        slot: u32,
        keep: u32,
    },
    CommitMany(Vec<(u32, u32)>),
    Release(u32),
    Draft(Vec<DraftAsk>),
    ScoreBegin {
        slot: u32,
        all_rows: bool,
    },
    ScoreSlice {
        slot: u32,
        text: Edit,
        done: u64,
    },
    ScoreTake(u32),
    PrefixRestore {
        slot: u32,
        len: u64,
        snap: u32,
        pages: Vec<u32>,
    },
    PrefixRelease {
        snap: u32,
        pages: Vec<u32>,
    },
}

/// One sequence's rows of a step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRows {
    pub slot: u32,
    pub first: u64,
    pub tokens: Vec<u32>,
}

/// One sequence's ask in a drafting round. Its sampling does not travel: this family's drafter does not read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftAsk {
    pub slot: u32,
    pub text: Edit,
    pub max: u32,
}

const K: u8 = 32;

fn put_images(e: &mut Enc, v: &[SliceImage]) {
    e.u64(v.len() as u64);
    for im in v {
        for x in [im.start, im.grid.0, im.grid.1, im.first] {
            e.u32(x);
        }
        e.bytes(&im.rows);
    }
}

fn get_images(d: &mut Dec<'_>) -> Result<Vec<SliceImage>, WireError> {
    // an image takes at least its place, its grid, its first row and the length of its rows
    let n = d.len(24, "images of a slice")?;
    (0..n)
        .map(|_| {
            Ok(SliceImage {
                start: d.u32("an image's start")?,
                grid: (d.u32("an image's rows")?, d.u32("an image's columns")?),
                first: d.u32("the first image row")?,
                rows: d.bytes("image rows")?,
            })
        })
        .collect()
}

fn put_edit(e: &mut Enc, x: &Edit) {
    e.u32(x.keep);
    e.u32s(&x.tail);
}

fn get_edit(d: &mut Dec<'_>) -> Result<Edit, WireError> {
    Ok(Edit { keep: d.u32("kept tokens")?, tail: d.u32s("new tokens")? })
}

fn put_opt(e: &mut Enc, v: Option<&[u32]>) {
    e.bool(v.is_some());
    if let Some(v) = v {
        e.u32s(v);
    }
}

impl FamilyCall for Call {
    type Facts = Facts;

    fn kind(&self) -> u8 {
        K + match self {
            Call::RowLimit(_) => 0,
            Call::Quiesce => 1,
            Call::Prefill { .. } => 2,
            Call::Slice { .. } => 3,
            Call::Step { .. } => 4,
            Call::Commit { .. } => 5,
            Call::CommitMany(_) => 6,
            Call::Release(_) => 7,
            Call::Draft(_) => 8,
            Call::ScoreBegin { .. } => 9,
            Call::ScoreSlice { .. } => 10,
            Call::ScoreTake(_) => 11,
            Call::PrefixRestore { .. } => 12,
            Call::PrefixRelease { .. } => 13,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Call::RowLimit(_) => "row_limit",
            Call::Quiesce => "quiesce",
            Call::Prefill { .. } => "prefill",
            Call::Slice { .. } => "prefill_slice",
            Call::Step { .. } => "step",
            Call::Commit { .. } => "commit",
            Call::CommitMany(_) => "commit_many",
            Call::Release(_) => "release",
            Call::Draft(_) => "draft",
            Call::ScoreBegin { .. } => "score_begin",
            Call::ScoreSlice { .. } => "score_slice",
            Call::ScoreTake(_) => "score_take",
            Call::PrefixRestore { .. } => "prefix_restore",
            Call::PrefixRelease { .. } => "prefix_release",
        }
    }

    fn encode(&self, e: &mut Enc) {
        match self {
            Call::RowLimit(n) => e.opt_u32(*n),
            Call::Quiesce => {}
            Call::Prefill { slot, start, tokens, candidates } => {
                e.u32(*slot);
                e.u64(*start);
                e.u32s(tokens);
                e.u32(*candidates);
            }
            Call::Slice { slot, text, done, candidates, cuts, images } => {
                e.u32(*slot);
                put_edit(e, text);
                e.u64(*done);
                e.u32(*candidates);
                put_opt(e, cuts.as_deref());
                put_images(e, images);
            }
            Call::Step { rows, candidates } => {
                e.u32(*candidates);
                e.u64(rows.len() as u64);
                for r in rows {
                    e.u32(r.slot);
                    e.u64(r.first);
                    e.u32s(&r.tokens);
                }
            }
            Call::Commit { slot, keep } => {
                e.u32(*slot);
                e.u32(*keep);
            }
            Call::CommitMany(v) => {
                e.u64(v.len() as u64);
                for (slot, keep) in v {
                    e.u32(*slot);
                    e.u32(*keep);
                }
            }
            Call::Release(slot) | Call::ScoreTake(slot) => e.u32(*slot),
            Call::Draft(v) => {
                e.u64(v.len() as u64);
                for a in v {
                    e.u32(a.slot);
                    put_edit(e, &a.text);
                    e.u32(a.max);
                }
            }
            Call::ScoreBegin { slot, all_rows } => {
                e.u32(*slot);
                e.bool(*all_rows);
            }
            Call::ScoreSlice { slot, text, done } => {
                e.u32(*slot);
                put_edit(e, text);
                e.u64(*done);
            }
            Call::PrefixRestore { slot, len, snap, pages } => {
                e.u32(*slot);
                e.u64(*len);
                e.u32(*snap);
                e.u32s(pages);
            }
            Call::PrefixRelease { snap, pages } => {
                e.u32(*snap);
                e.u32s(pages);
            }
        }
    }

    fn decode(kind: u8, d: &mut Dec<'_>) -> Result<Option<Self>, WireError> {
        let Some(k) = kind.checked_sub(K) else { return Ok(None) };
        Ok(Some(match k {
            0 => Call::RowLimit(d.opt_u32("row limit")?),
            1 => Call::Quiesce,
            2 => Call::Prefill {
                slot: d.u32("slot")?,
                start: d.u64("start")?,
                tokens: d.u32s("tokens")?,
                candidates: d.u32("candidates")?,
            },
            3 => Call::Slice {
                slot: d.u32("slot")?,
                text: get_edit(d)?,
                done: d.u64("done")?,
                candidates: d.u32("candidates")?,
                cuts: if d.bool("has cuts")? { Some(d.u32s("cuts")?) } else { None },
                images: get_images(d)?,
            },
            4 => {
                let candidates = d.u32("candidates")?;
                // a sequence takes at least its slot, position and count
                let n = d.len(16, "sequences of a step")?;
                let rows = (0..n)
                    .map(|_| Ok(StepRows { slot: d.u32("slot")?, first: d.u64("position")?, tokens: d.u32s("tokens")? }))
                    .collect::<Result<_, WireError>>()?;
                Call::Step { rows, candidates }
            }
            5 => Call::Commit { slot: d.u32("slot")?, keep: d.u32("kept rows")? },
            6 => {
                let n = d.len(8, "commits")?;
                Call::CommitMany((0..n).map(|_| Ok((d.u32("slot")?, d.u32("kept rows")?))).collect::<Result<_, WireError>>()?)
            }
            7 => Call::Release(d.u32("slot")?),
            8 => {
                let n = d.len(16, "sequences of a drafting round")?;
                let asks = (0..n)
                    .map(|_| Ok(DraftAsk { slot: d.u32("slot")?, text: get_edit(d)?, max: d.u32("drafts")? }))
                    .collect::<Result<_, WireError>>()?;
                Call::Draft(asks)
            }
            9 => Call::ScoreBegin { slot: d.u32("slot")?, all_rows: d.bool("every row")? },
            10 => Call::ScoreSlice { slot: d.u32("slot")?, text: get_edit(d)?, done: d.u64("done")? },
            11 => Call::ScoreTake(d.u32("slot")?),
            12 => Call::PrefixRestore {
                slot: d.u32("slot")?,
                len: d.u64("length")?,
                snap: d.u32("snapshot")?,
                pages: d.u32s("pages")?,
            },
            13 => Call::PrefixRelease { snap: d.u32("snapshot")?, pages: d.u32s("pages")? },
            _ => return Ok(None),
        }))
    }

    fn counts_as_prefill(&self) -> bool {
        matches!(self, Call::Prefill { .. } | Call::Slice { .. } | Call::ScoreSlice { .. })
    }

    fn encode_facts(f: &Facts, e: &mut Enc) {
        for (_, v) in f.named() {
            e.str(v);
        }
    }

    fn decode_facts(d: &mut Dec<'_>) -> Result<Facts, WireError> {
        Ok(Facts {
            spec: d.str("drafting mode")?,
            graphs: d.str("graphs setting")?,
            transport: d.str("transport setting")?,
            cache: d.str("prefix cache setting")?,
            slots: d.str("slots asked")?,
        })
    }

    fn check_facts(leader: &Facts, follower: &Facts, who: u32) -> Vec<String> {
        leader
            .named()
            .into_iter()
            .zip(follower.named())
            .filter_map(|((name, a), (_, b))| lockstep::fact_differs(name, a, b, who))
            .collect()
    }
}

/// What the ranks must agree on beyond the shared geometry: every setting that shapes the exchanges they issue or the state they keep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    pub spec: String,
    pub graphs: String,
    /// `REXL3_TP_TRANSPORT` and the message sizes RoCE carries.
    pub transport: String,
    pub cache: String,
    pub slots: String,
}

impl Facts {
    fn named(&self) -> [(&'static str, &String); 5] {
        [
            ("the drafting mode (--spec; pass the same to every rank)", &self.spec),
            ("the decode graphs (REXL3_GRAPHS)", &self.graphs),
            ("the transport (REXL3_TP_TRANSPORT, REXL3_ROCE_*)", &self.transport),
            ("the prefix cache (--prefix-cache; pass the same to every rank)", &self.cache),
            ("the slots asked (--slots; pass the same to every rank)", &self.slots),
        ]
    }
}

/// What tells two packs apart: the names, sizes and headers of the shards (every tensor's name, type, shape and place) and the bytes
/// of `params.json` and `config.json`. The tensors' own bytes are not read.
pub fn pack_identity(dir: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let named = |p: &Path, e: std::io::Error| format!("pack identity: {}: {e}", p.display());
    let mut h = Sha256::new();
    h.update(b"rexl3-nemochonk-pack-v1\0");
    let mut add = |name: &str, len: u64, bytes: &[u8]| {
        for part in [
            &(name.len() as u64).to_le_bytes()[..],
            name.as_bytes(),
            &len.to_le_bytes(),
            &(bytes.len() as u64).to_le_bytes(),
            bytes,
        ] {
            h.update(part);
        }
    };
    for name in [super::config::PARAMS_FILE, "config.json"] {
        let p = dir.join(name);
        let b = std::fs::read(&p).map_err(|e| named(&p, e))?;
        add(name, b.len() as u64, &b);
    }
    let mut shards: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| named(dir, e))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!("pack identity: {}: no *.safetensors", dir.display()));
    }
    for p in &shards {
        // checked by the reader (length, bounds), then hashed as stored
        gb_exl3::checkpoint::read_header(p).map_err(|e| named(p, e))?;
        let mut f = std::fs::File::open(p).map_err(|e| named(p, e))?;
        let len = f.metadata().map_err(|e| named(p, e))?.len();
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(|e| named(p, e))?;
        let mut header = Vec::new();
        f.take(u64::from_le_bytes(n)).read_to_end(&mut header).map_err(|e| named(p, e))?;
        add(&p.file_name().unwrap_or_default().to_string_lossy(), len, &header);
    }
    Ok(h.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect())
}

// ------------------------------------------------------------------------------------------------------------------- the digest

/// A fold over 32-bit words: what the ranks compare of a call's results.
struct Fold(u64);

impl Fold {
    fn new() -> Self {
        Fold(0xcbf2_9ce4_8422_2325)
    }
    fn word(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
    }
    fn ids(&mut self, v: &[u32]) {
        self.word(v.len() as u64);
        v.iter().for_each(|&x| self.word(x as u64));
    }
    fn floats(&mut self, v: &[f32]) {
        self.word(v.len() as u64);
        v.iter().for_each(|x| self.word(x.to_bits() as u64));
    }
    fn row(&mut self, r: &RowOutput) {
        self.ids(&r.ids);
        self.floats(&r.values);
    }
    /// The same snapshot slot and pages on both ranks: a restore names them by these numbers.
    fn captured(&mut self, v: &[Captured]) {
        for c in v {
            self.word(c.len as u64);
            self.word(c.handle.snap as u64);
            self.ids(&c.handle.pages);
        }
    }
    /// Of an error, that there is one: its text may name what only one rank knows.
    fn error(&mut self, e: Option<&BackendError>) {
        self.word(e.map_or(0, |e| 1 + e.refused as u64));
    }
}

/// What the ranks compare of a result.
trait Digest {
    fn fold(&self, f: &mut Fold);
}

impl Digest for () {
    fn fold(&self, _: &mut Fold) {}
}
impl Digest for RowOutput {
    fn fold(&self, f: &mut Fold) {
        f.row(self);
    }
}
impl Digest for Vec<Vec<RowOutput>> {
    fn fold(&self, f: &mut Fold) {
        for rows in self {
            f.word(rows.len() as u64);
            rows.iter().for_each(|r| f.row(r));
        }
    }
}
impl Digest for CutStep {
    fn fold(&self, f: &mut Fold) {
        f.word(self.step.done as u64);
        if let Some(r) = &self.step.row {
            f.row(r);
        }
        f.captured(&self.captured);
    }
}
/// A slice's result and the hash of the image rows this rank took for it: rank 0's of the rows it sent, a follower's of those it was sent.
struct Sliced {
    out: CutStep,
    images: Option<u64>,
}

impl Digest for Sliced {
    fn fold(&self, f: &mut Fold) {
        self.out.fold(f);
        if let Some(h) = self.images {
            f.word(h);
        }
    }
}
impl Digest for Vec<Option<BackendError>> {
    fn fold(&self, f: &mut Fold) {
        self.iter().for_each(|e| f.error(e.as_ref()));
    }
}
impl Digest for Vec<Option<Proposal>> {
    fn fold(&self, f: &mut Fold) {
        for p in self {
            f.word(p.is_some() as u64);
            if let Some(p) = p {
                f.ids(&p.tokens);
                for v in [&p.margin, &p.conf, &p.accept] {
                    f.floats(v);
                }
            }
        }
    }
}
impl Digest for Option<RowRecords> {
    fn fold(&self, f: &mut Fold) {
        f.word(self.is_some() as u64);
        if let Some(r) = self {
            f.floats(&r.lse);
            f.floats(&r.chosen);
            f.ids(&r.top_ids);
            f.floats(&r.top_logits);
        }
    }
}
impl Digest for Result<ScoreStep, BackendError> {
    fn fold(&self, f: &mut Fold) {
        match self {
            Ok(s) => {
                f.word(s.done as u64);
                f.floats(s.row.as_deref().unwrap_or(&[]));
                f.captured(&s.captured);
            }
            Err(e) => f.error(Some(e)),
        }
    }
}
impl Digest for Result<(), String> {
    fn fold(&self, f: &mut Fold) {
        f.word(self.is_ok() as u64);
    }
}

/// A call's result and the recoverable error the backend holds after it.
struct Done<T> {
    out: T,
    error: Option<BackendError>,
    digest: u64,
}

// ------------------------------------------------------------------------------------------------------------------- a rank

/// One rank's backend, as the lockstep module drives it.
pub struct Rank<B> {
    b: B,
    /// The follower's copy of the slots' texts (rank 0's is the [`Group`]'s).
    texts: Texts,
    /// The failure the ranks' transport has recorded, if any ([`Rank::watched`]).
    failed: Box<dyn Fn() -> Option<String> + Send>,
}

impl<B: RankBackend> Rank<B> {
    pub fn new(b: B) -> Self {
        Self { b, texts: Texts::default(), failed: Box::new(|| None) }
    }

    /// Asks `failed` after every call what the ranks' transport recorded. An exchange that fails ends without the peer's part,
    /// and the kernels behind it compute on whatever its buffer held; nothing in the call's own result says so. The watchdog asks
    /// the same twice a second ([`lockstep::TpLeader::on_comm_health`]), which is late for a step: its tokens would be sampled
    /// and sent.
    pub fn watched(mut self, failed: impl Fn() -> Option<String> + Send + 'static) -> Self {
        self.failed = Box::new(failed);
        self
    }

    /// Runs one call on the backend and takes the error it left. A fatal one ends the group, and so does an exchange that failed.
    fn run<T: Digest>(&mut self, f: impl FnOnce(&mut B) -> T) -> Result<Done<T>, ModelError> {
        let out = f(&mut self.b);
        if let Some(why) = (self.failed)() {
            return Err(ModelError::StateLost(format!("an exchange between the ranks failed: {why}")));
        }
        let error = self.b.take_error();
        if let Some(e) = error.as_ref().filter(|e| e.fatal) {
            return Err(ModelError::StateLost(e.message.clone()));
        }
        let mut d = Fold::new();
        out.fold(&mut d);
        d.error(error.as_ref());
        Ok(Done { out, error, digest: d.0 })
    }
}

fn not_forwarded<T>(what: &str) -> Result<T, ModelError> {
    Err(ModelError::NotBuilt(format!("a nemochonk group replays the engine's backend calls; {what} is not one of them")))
}

impl<B: RankBackend> LockstepRuntime for Rank<B> {
    type Call = Call;

    fn vocab_size(&self) -> usize {
        self.b.vocab_size()
    }
    fn has_mtp(&self) -> bool {
        self.b.drafts()
    }
    fn snapshots_supported() -> bool {
        true
    }
    fn begin_slot(&mut self, _: usize) -> Result<(), ModelError> {
        not_forwarded("begin_slot")
    }
    fn end_slot(&mut self, _: usize) {}
    fn prefill_chunk(&mut self, _: &RowBatch, _: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        not_forwarded("prefill_chunk")
    }
    fn window_candidates(&mut self, _: &RowBatch, _: usize) -> Result<Candidates, ModelError> {
        not_forwarded("window_candidates")
    }
    fn commit(&mut self, _: usize, _: usize) {}
    fn flush(&mut self) -> Result<(), ModelError> {
        not_forwarded("flush")
    }

    fn apply_call(&mut self, _seq: u64, call: Call) -> Result<CallReply, ModelError> {
        let digest = match call {
            Call::RowLimit(n) => {
                self.run(|b| {
                    b.set_prefill_row_limit(n.map(|n| n as usize));
                })?
                .digest
            }
            Call::Quiesce => self.run(|b| b.quiesce())?.digest,
            Call::Prefill { slot, start, tokens, candidates } => {
                self.run(|b| b.prefill(slot as usize, start, &tokens, candidates as usize))?.digest
            }
            Call::Slice { slot, text, done, candidates, cuts, images } => {
                self.texts.apply(slot as usize, &text)?;
                let hash = images_hash(&images);
                let dim = self.b.dim();
                let images: Vec<ImageSpan> = images
                    .into_iter()
                    .map(|im| im.span(dim))
                    .collect::<Result<_, _>>()
                    .map_err(|e| ModelError::StateLost(format!("the image rows rank 0 sent: {e}")))?;
                let texts = std::mem::take(&mut self.texts);
                let (slot, done) = (slot as usize, done as usize);
                let r = self.run(|b| Sliced {
                    out: slice(b, slot, &texts.0[slot], &images, done, candidates as usize, cuts.as_deref()),
                    images: hash,
                });
                self.texts = texts;
                r?.digest
            }
            Call::Step { rows, candidates } => {
                let reqs: Vec<RowRequest> = rows
                    .into_iter()
                    .map(|r| RowRequest { slot: r.slot as usize, tokens: r.tokens, first_position: r.first })
                    .collect();
                self.run(|b| b.step(&reqs, candidates as usize))?.digest
            }
            Call::Commit { slot, keep } => self.run(|b| b.commit(slot as usize, keep as usize))?.digest,
            Call::CommitMany(v) => {
                let v: Vec<(usize, usize)> = v.into_iter().map(|(s, k)| (s as usize, k as usize)).collect();
                self.run(|b| b.commit_many(&v))?.digest
            }
            Call::Release(slot) => self.run(|b| b.release(slot as usize))?.digest,
            Call::Draft(asks) => {
                for a in &asks {
                    self.texts.apply(a.slot as usize, &a.text)?;
                }
                let texts = std::mem::take(&mut self.texts);
                let sampling = Sampling::default();
                let reqs: Vec<ProposeRequest> = asks
                    .iter()
                    .map(|a| ProposeRequest {
                        slot: a.slot as usize,
                        tokens: &texts.0[a.slot as usize],
                        sampling: &sampling,
                        max: a.max as usize,
                    })
                    .collect();
                let r = self.run(|b| b.draft_batch(&reqs));
                drop(reqs);
                self.texts = texts;
                r?.digest
            }
            Call::ScoreBegin { slot, all_rows } => self.run(|b| b.score_begin(slot as usize, all_rows))?.digest,
            Call::ScoreSlice { slot, text, done } => {
                self.texts.apply(slot as usize, &text)?;
                let texts = std::mem::take(&mut self.texts);
                let r = self.run(|b| b.score_slice(slot as usize, &texts.0[slot as usize], done as usize, &[]));
                self.texts = texts;
                r?.digest
            }
            Call::ScoreTake(slot) => self.run(|b| b.take_score_records(slot as usize))?.digest,
            Call::PrefixRestore { slot, len, snap, pages } => {
                self.run(|b| b.prefix_restore(slot as usize, &PrefixHandle { snap, pages }, len as usize))?.digest
            }
            Call::PrefixRelease { snap, pages } => self.run(|b| b.prefix_release(PrefixHandle { snap, pages }))?.digest,
        };
        Ok(CallReply::digest(digest))
    }
}

/// The slice call both ranks make.
fn slice<B: Backend>(
    b: &mut B,
    slot: usize,
    prompt: &[u32],
    images: &[ImageSpan],
    done: usize,
    candidates: usize,
    cuts: Option<&[u32]>,
) -> CutStep {
    match cuts {
        None => CutStep { step: b.prefill_slice(slot, prompt, images, done, candidates), captured: Vec::new() },
        Some(c) => {
            let cuts: Vec<usize> = c.iter().map(|&x| x as usize).collect();
            b.prefill_slice_cuts(slot, prompt, images, done, candidates, &cuts)
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------- rank 0

/// Rank 0 of a group, as the engine's backend: its own half of the model behind the lockstep leader.
pub struct Group<B: RankBackend> {
    lead: lockstep::TpLeader<Rank<B>>,
    texts: Texts,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: vec![0; n], values: vec![f32::NAN; n] }
}

impl<B: RankBackend> Group<B> {
    pub fn new(lead: lockstep::TpLeader<Rank<B>>) -> Self {
        Self { lead, texts: Texts::default(), error: None, fatal: None }
    }

    pub fn leader(&self) -> &lockstep::TpLeader<Rank<B>> {
        &self.lead
    }

    /// This rank's own backend (reads only: a call that changes state must go through the group).
    pub fn local(&self) -> &B {
        &self.lead.inner().b
    }

    /// Sends `call`, runs `f` here and keeps the error it left; `None` when the group is lost.
    fn call<T: Digest>(&mut self, call: Call, f: impl FnOnce(&mut B) -> T) -> Option<T> {
        if self.fatal.is_some() {
            return None;
        }
        match self.lead.forward_call(call, |r, _| r.run(f), |d| d.digest) {
            Ok(done) => {
                if self.error.is_none() {
                    self.error = done.error;
                }
                Some(done.out)
            }
            Err(e) => {
                // every error that reaches here ends the group: a backend's own recoverable ones are in `done`
                self.fatal = Some(BackendError::fatal(format!("the nemochonk group: {e}")));
                None
            }
        }
    }

    fn sliced(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: Option<&[usize]>,
    ) -> CutStep {
        let failed =
            || CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        let rows = if images.is_empty() {
            Vec::new()
        } else if self.fatal.is_some() {
            return failed();
        } else {
            match self.local().slice_images(prompt, images, done, cuts.unwrap_or(&[])) {
                Ok(v) => v,
                Err(e) => {
                    self.refuse(slot, &e);
                    return failed();
                }
            }
        };
        let hash = images_hash(&rows);
        let text = self.texts.edit(slot, prompt);
        let cuts: Option<Vec<u32>> = cuts.map(|c| c.iter().map(|&x| x as u32).collect());
        let call = Call::Slice {
            slot: slot as u32,
            text,
            done: done as u64,
            candidates: candidates as u32,
            cuts: cuts.clone(),
            images: rows,
        };
        self.call(call, |b| Sliced { out: slice(b, slot, prompt, images, done, candidates, cuts.as_deref()), images: hash })
            .map_or_else(failed, |s| s.out)
    }

    /// Keeps the error of image rows that could not be read for a slice, as a backend keeps its own calls' errors: one of the device ends
    /// the group (nothing on it can be trusted after that), any other refuses the request.
    fn refuse(&mut self, slot: usize, e: &ForwardError) {
        let (message, fatal) = (format!("prefill of slot {slot}: {e}"), matches!(e, ForwardError::Cuda(_)));
        eprintln!("rexl3 level={} event=backend_error family=nemochonk {message}", if fatal { "fatal" } else { "error" });
        if fatal {
            self.fatal = Some(BackendError::fatal(message.clone()));
            self.lead.fail(message);
        } else {
            self.error.get_or_insert(BackendError::retryable(message));
        }
    }

    fn lost(&self) -> BackendError {
        self.fatal.clone().unwrap_or_else(|| BackendError::fatal("the nemochonk group is lost"))
    }
}

impl<B: RankBackend> Backend for Group<B> {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> RowLimit {
        self.call(Call::RowLimit(rows.map(|r| r as u32)), |b| {
            b.set_prefill_row_limit(rows);
        });
        RowLimit::Applied
    }
    fn step_budget(&self) -> StepBudgetSource {
        self.local().step_budget()
    }
    fn cold_step_budget(&self) -> Option<std::time::Duration> {
        self.local().cold_step_budget()
    }
    fn quiesce(&mut self) -> Result<(), String> {
        self.call(Call::Quiesce, |b| b.quiesce()).unwrap_or_else(|| Err(self.lost().message))
    }
    fn score_rows_supported(&self) -> bool {
        self.local().score_rows_supported()
    }
    fn score_rows_refusal(&self) -> Option<String> {
        self.local().score_rows_refusal()
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.call(Call::ScoreBegin { slot: slot as u32, all_rows }, |b| b.score_begin(slot, all_rows));
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.call(Call::ScoreTake(slot as u32), |b| b.take_score_records(slot)).flatten()
    }
    fn score_slice(&mut self, slot: usize, prompt: &[u32], done: usize, _cuts: &[usize]) -> Result<ScoreStep, BackendError> {
        let text = self.texts.edit(slot, prompt);
        self.call(Call::ScoreSlice { slot: slot as u32, text, done: done as u64 }, |b| b.score_slice(slot, prompt, done, &[]))
            .unwrap_or_else(|| Err(self.lost()))
    }
    fn vocab_size(&self) -> usize {
        self.local().vocab_size()
    }
    fn full_rows(&self) -> FullRows {
        self.local().full_rows()
    }
    // rank 0 holds the whole gathered row: nothing to forward
    fn full_row(&mut self, at: RowAt) -> FullRow {
        self.lead.inner_mut().b.full_row(at)
    }
    fn watch_full_rows(&mut self, slot: usize, on: bool) {
        self.lead.inner_mut().b.watch_full_rows(slot, on);
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        let call = Call::Prefill { slot: slot as u32, start, tokens: tokens.to_vec(), candidates: candidates as u32 };
        self.call(call, |b| b.prefill(slot, start, tokens, candidates)).unwrap_or_else(|| nan_row(candidates))
    }
    fn image_span_tokens(&self, merged: (usize, usize)) -> usize {
        self.local().image_span_tokens(merged)
    }
    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if images.is_empty() {
            return self.prefill(slot, start, tokens, candidates);
        }
        if start != 0 {
            let e = format!("prefill of slot {slot}: a prompt with images is prefilled from its start");
            self.error.get_or_insert(BackendError::retryable(e));
            return nan_row(candidates);
        }
        prefill_by_slices(|done| self.prefill_slice(slot, tokens, images, done, candidates))
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.sliced(slot, prompt, images, done, candidates, None).step
    }
    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        self.sliced(slot, prompt, images, done, candidates, Some(cuts))
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let rows =
            reqs.iter().map(|q| StepRows { slot: q.slot as u32, first: q.first_position, tokens: q.tokens.clone() }).collect();
        self.call(Call::Step { rows, candidates: candidates as u32 }, |b| b.step(reqs, candidates))
            .unwrap_or_else(|| reqs.iter().map(|q| q.tokens.iter().map(|_| nan_row(candidates)).collect()).collect())
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.call(Call::Commit { slot: slot as u32, keep: keep as u32 }, |b| b.commit(slot, keep));
    }
    fn commit_many(&mut self, commits: &[(usize, usize)]) -> Vec<Option<BackendError>> {
        let wire = commits.iter().map(|&(s, k)| (s as u32, k as u32)).collect();
        self.call(Call::CommitMany(wire), |b| b.commit_many(commits)).unwrap_or_else(|| vec![Some(self.lost()); commits.len()])
    }
    fn release(&mut self, slot: usize) {
        self.call(Call::Release(slot as u32), |b| b.release(slot));
    }
    fn draft_batch(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        if reqs.is_empty() {
            return Vec::new();
        }
        let asks = reqs
            .iter()
            .map(|r| DraftAsk { slot: r.slot as u32, text: self.texts.edit(r.slot, r.tokens), max: r.max as u32 })
            .collect();
        self.call(Call::Draft(asks), |b| b.draft_batch(reqs)).unwrap_or_else(|| vec![None; reqs.len()])
    }
    fn graph_counters(&self) -> GraphTelemetry {
        self.local().graph_counters()
    }
    fn prefix_store(&self) -> PrefixStore {
        self.local().prefix_store()
    }
    fn prefix_cut_align(&self) -> usize {
        self.local().prefix_cut_align()
    }
    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.local().prefix_path(total)
    }
    fn prefix_free_snapshots(&self) -> usize {
        self.local().prefix_free_snapshots()
    }
    fn prefix_free_pages(&self) -> FreePages {
        self.local().prefix_free_pages()
    }
    /// Every rank's pool takes the same pages in the same order (`super::pool`), so rank 0's stands for the group's.
    fn prefix_pool_room(&self) -> Option<gb_engine::PoolRoom> {
        self.local().prefix_pool_room()
    }
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        let call = Call::PrefixRestore { slot: slot as u32, len: len as u64, snap: handle.snap, pages: handle.pages.clone() };
        self.call(call, |b| b.prefix_restore(slot, handle, len)).unwrap_or_else(|| Err(self.lost().message))
    }
    fn prefix_release(&mut self, handle: PrefixHandle) {
        self.call(Call::PrefixRelease { snap: handle.snap, pages: handle.pages.clone() }, |b| b.prefix_release(handle));
    }
}

#[cfg(test)]
#[path = "tests/tp_runtime.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/tp_ranks.rs"]
mod ranks;

#[cfg(test)]
#[path = "tests/tp_readout.rs"]
mod tp_readout;
