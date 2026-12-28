//! Two ranks of a synthetic Flash trunk on one device, over the in-process loopback communicator and an in-process link, against the
//! same trunk on one node: every candidate, draft, snapshot length, readout record and full row of a served session, bit for bit.
//! The follower's own results are compared by the group's digests as the session runs.

use super::super::backend::{Drafter, NemoChonkBackend};
use super::super::config::tests::flash;
use super::super::config::{Block, FfnKind, MixerKind, NemoChonkConfig, STREAMS};
use super::super::forward::tests::{bf16_buf, f32_buf, Rng};
use super::super::forward::Forward;
use super::super::mtp_device::DeviceMtp;
use super::super::split::{Columns, Gather, Linear, OneRank, Routed, Share};
use super::super::tp_arm::Arms;
use super::super::vision_serve::tests::{Part, Twin};
use super::super::weights::*;
use super::*;
use crate::families::nemotron_h_omni::tp_comm::LoopbackGroup;
use crate::lockstep::{run_follower, FollowerConfig, FollowerExit, TpLeader};
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::DevBuf;
use gb_exl3::checkpoint::Group as ExlGroup;
use gb_exl3::f16::f64_to_f16;
use gb_exl3::{Bits, Codebook};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

const VOCAB: usize = 4096;
const WINDOW: usize = 4096;
const SLOTS: usize = 4;
const CALL_ROWS: usize = 1024;
const COUNT: usize = 28;
/// Distinct expert matrices a layer; the 512 ids repeat them (a real layer's 512 would take over 4 GB here).
const DISTINCT: usize = 17;

/// One EXL3 matrix's buffers, which every rank's weights share or cut.
struct Matrix {
    group: ExlGroup,
    trellis: DevBuf,
    suh: DevBuf,
    svh: DevBuf,
}

/// The whole model's tensors by name, made at first use from a seed of the name.
#[derive(Default)]
struct Source {
    exl3: HashMap<String, Matrix>,
    plain: HashMap<String, DevBuf>,
}

fn rng(name: &str) -> Rng {
    Rng(name.bytes().fold(0x6e6d_7470, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)))
}

fn view(b: &DevBuf) -> DevBuf {
    b.subview(0, b.bytes())
}

impl Source {
    fn exl3(&mut self, name: &str, k: usize, n: usize, bits: usize) -> Exl3Weights {
        let m = self.exl3.entry(name.into()).or_insert_with(|| {
            let mut r = rng(name);
            let words: Vec<u64> = (0..(k / 16) * (n / 16) * 4 * bits).map(|_| r.next()).collect();
            let mut scales = |len: usize, mag: f64| {
                let v: Vec<u16> = (0..len)
                    .map(|_| f64_to_f16(mag * r.uniform(0.5, 1.5) as f64 * if r.next() & 1 == 1 { -1.0 } else { 1.0 }))
                    .collect();
                DevBuf::from_slice(&v).unwrap()
            };
            let (suh, svh) = (scales(k, 1.0), scales(n, 1.0 / (k as f64).sqrt()));
            let group = ExlGroup {
                prefix: name.into(),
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
            Matrix { group, trellis: DevBuf::from_slice(&words).unwrap(), suh, svh }
        });
        Exl3Weights::from_parts(&m.group, view(&m.trellis), view(&m.suh), view(&m.svh), None).unwrap()
    }

    fn whole(&mut self, name: &str, k: usize, n: usize) -> Linear {
        self.exl3(name, k, n, 6).into()
    }

    /// `cols` of the matrix, as the loader makes a rank's cut.
    fn cut(&mut self, s: &Share, name: &str, k: usize, n: usize, cols: Range<usize>) -> Linear {
        let w = self.exl3(name, k, n, 6);
        match s.is_whole() {
            true => w.into(),
            false => w.select_strips_planned(&[(cols.start / 128, cols.end / 128)]).unwrap().into(),
        }
    }

    /// Units `own` of `units` equal ones of a plain tensor.
    fn part(&mut self, name: &str, units: usize, own: Range<usize>, make: impl FnOnce(&mut Rng) -> DevBuf) -> DevBuf {
        let b = self.plain.entry(name.into()).or_insert_with(|| make(&mut rng(name)));
        let u = b.bytes() / units;
        b.subview(own.start * u, own.len() * u)
    }

    fn bf16(&mut self, name: &str, n: usize, mag: f32) -> DevBuf {
        self.part(name, 1, 0..1, |r| bf16_buf(r, n, mag))
    }

    fn f32(&mut self, name: &str, n: usize, lo: f32, hi: f32) -> DevBuf {
        self.part(name, 1, 0..1, |r| f32_buf(r, n, lo, hi))
    }

    fn read(&mut self, at: &str, dim: usize) -> ReadWeights {
        let mut r = rng(&format!("{at}.read"));
        ReadWeights { logit: [(); STREAMS].map(|_| r.uniform(-1.0, 1.0)), norm: self.f32(&format!("{at}.norm"), dim, 0.5, 1.5) }
    }

    fn write(&mut self, at: &str) -> WriteWeights {
        let mut r = rng(&format!("{at}.write"));
        let mut three = || [(); STREAMS].map(|_| r.uniform(-1.0, 1.0));
        WriteWeights { write_logit: three(), retention_logit: three() }
    }

    fn gdp(&mut self, cfg: &NemoChonkConfig, s: &Share, at: &str) -> GdpWeights {
        let (g, dim, own) = (cfg.gdp, cfg.geom.dim, s.gdp_heads());
        let by = |w: usize| own.start * w..own.end * w;
        let (q, k, v) = (g.key_dim, g.updates * g.key_dim, g.updates * g.value_dim);
        let conv: Vec<u16> = [("q", q), ("k", k), ("v", v)]
            .into_iter()
            .flat_map(|(n, w)| {
                self.part(&format!("{at}.conv_{n}"), g.heads, own.clone(), |r| bf16_buf(r, g.heads * w * g.conv_taps, 0.5))
                    .to_vec::<u16>()
                    .unwrap()
            })
            .collect();
        let all = g.heads * g.value_dim;
        GdpWeights {
            read: self.read(at, dim),
            write: self.write(at),
            wq: self.cut(s, &format!("{at}.wq"), dim, g.heads * q, by(q)),
            wk: self.cut(s, &format!("{at}.wk"), dim, g.heads * k, by(k)),
            wv: self.cut(s, &format!("{at}.wv"), dim, g.heads * v, by(v)),
            wo_gate: self.cut(s, &format!("{at}.wo_gate"), dim, all, by(g.value_dim)),
            wo: self.whole(&format!("{at}.wo"), all, dim),
            w_decay: self.part(&format!("{at}.w_decay"), g.heads, by(1), |r| bf16_buf(r, g.heads * dim, 0.02)),
            w_beta: self.part(&format!("{at}.w_beta"), g.heads, by(1), |r| bf16_buf(r, g.heads * g.updates * dim, 0.02)),
            conv_w: DevBuf::from_slice(&conv).unwrap(),
            a_log: self.part(&format!("{at}.a_log"), g.heads, by(1), |r| f32_buf(r, g.heads, -1.0, 0.0)),
            dt_bias: self.part(&format!("{at}.dt_bias"), g.heads, by(1), |r| f32_buf(r, g.heads, -1.0, 1.0)),
            o_norm: self.part(&format!("{at}.o_norm"), g.heads, by(1), |r| f32_buf(r, all, 0.5, 1.5)),
        }
    }

    fn dsa(&mut self, cfg: &NemoChonkConfig, s: &Share, at: &str) -> DsaWeights {
        let (d, dim) = (cfg.dsa, cfg.geom.dim);
        let (q, iq) = (d.heads * d.head_dim, d.index_heads * d.index_dim);
        DsaWeights {
            read: self.read(at, dim),
            write: self.write(at),
            wq: self.cut(s, &format!("{at}.wq"), dim, q, s.columns(Columns::AttnOut)),
            wk: self.whole(&format!("{at}.wk"), dim, d.head_dim),
            wv: self.whole(&format!("{at}.wv"), dim, d.head_dim),
            wo: self.whole(&format!("{at}.wo"), q, dim),
            indexer: IndexerWeights {
                wq_b: self.bf16(&format!("{at}.iwq"), iq * dim, 0.05),
                wq_b_scale: None,
                wk: self.bf16(&format!("{at}.iwk"), d.index_dim * dim, 0.05),
                weights_proj: self.bf16(&format!("{at}.iwp"), d.index_heads * dim, 0.05),
                k_norm_w: self.f32(&format!("{at}.ikw"), d.index_dim, 0.5, 1.5),
                k_norm_b: self.f32(&format!("{at}.ikb"), d.index_dim, -0.1, 0.1),
                q_norm_w: self.f32(&format!("{at}.iqw"), dim, 0.5, 1.5),
                q_norm_b: self.f32(&format!("{at}.iqb"), dim, -0.1, 0.1),
            },
        }
    }

    fn moe(&mut self, cfg: &NemoChonkConfig, s: &Share, at: &str, shortcut: bool) -> MoeWeights {
        let (m, dim) = (cfg.moe, cfg.geom.dim);
        let mut bank = |what: &str, k: usize, n: usize, bits: usize| -> Vec<Exl3Weights> {
            s.experts().map(|e| self.exl3(&format!("{at}.{what}.{}", e % DISTINCT), k, n, bits)).collect()
        };
        let expert_w1 = bank("w1", m.latent, m.hidden, 2);
        let expert_w2 = bank("w2", m.hidden, m.latent, 2);
        MoeWeights {
            read: self.read(at, dim),
            write: self.write(at),
            gate: self.bf16(&format!("{at}.gate"), m.experts * dim, 0.05),
            router_bias: self.f32(&format!("{at}.bias"), m.experts, -0.1, 0.1),
            down: self.whole(&format!("{at}.down"), dim, m.latent),
            up: self.whole(&format!("{at}.up"), m.latent, dim),
            expert_w1,
            expert_w2,
            expert_norm: self.f32(&format!("{at}.enorm"), m.latent, 0.5, 1.5),
            shared_w1: self.whole(&format!("{at}.sw1"), dim, m.hidden),
            shared_w2: self.cut(s, &format!("{at}.sw2"), m.hidden, dim, s.ffn_out()),
            shortcut_read: shortcut.then(|| self.read(&format!("{at}.short"), dim)),
        }
    }

    fn trunk(&mut self, cfg: &NemoChonkConfig, s: &Share) -> NemoChonkWeights {
        let (dim, hidden) = (cfg.geom.dim, cfg.geom.dense_hidden);
        let blocks = cfg
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| BlockWeights {
                mixer: match b.mixer {
                    MixerKind::Gdp => MixerWeights::Gdp(Box::new(self.gdp(cfg, s, &format!("{i}.gdp")))),
                    MixerKind::Dsa => MixerWeights::Dsa(Box::new(self.dsa(cfg, s, &format!("{i}.dsa")))),
                },
                ffn: b.ffn.map(|(kind, _)| match kind {
                    FfnKind::Dense => FfnWeights::Dense(Box::new(DenseWeights {
                        read: self.read(&format!("{i}.dense"), dim),
                        write: self.write(&format!("{i}.dense")),
                        w1: self.cut(s, &format!("{i}.w1"), dim, hidden, s.dense_hidden()),
                        w2: self.cut(s, &format!("{i}.w2"), hidden, dim, s.ffn_out()),
                    })),
                    FfnKind::LatentMoe => FfnWeights::Moe(Box::new(self.moe(cfg, s, &format!("{i}.moe"), true))),
                }),
            })
            .collect();
        NemoChonkWeights {
            embed: self.bf16("embed", VOCAB * dim, 0.05),
            blocks,
            final_read: self.read("final", dim),
            head: self.cut(s, "head", dim, VOCAB, s.head(VOCAB)),
        }
    }

    fn mtp(&mut self, cfg: &NemoChonkConfig, s: &Share) -> MtpWeights {
        let dim = cfg.geom.dim;
        MtpWeights {
            linear: self.whole("mtp.linear", 2 * dim, dim),
            norm_e: self.f32("mtp.e", dim, 0.5, 1.5),
            norm_h: self.f32("mtp.h", dim, 0.5, 1.5),
            norm_out: self.f32("mtp.o", dim, 0.5, 1.5),
            attention: self.dsa(cfg, s, "mtp.dsa"),
            moe: self.moe(cfg, s, "mtp.moe", cfg.mtp.as_ref().unwrap().shortcut),
        }
    }
}

/// Every kind of block of the model, with its drafter.
fn small() -> NemoChonkConfig {
    let mut cfg = flash();
    cfg.blocks = vec![
        Block { mixer: MixerKind::Gdp, mixer_sublayer: 0, ffn: Some((FfnKind::Dense, 1)) },
        Block { mixer: MixerKind::Gdp, mixer_sublayer: 2, ffn: None },
        Block { mixer: MixerKind::Dsa, mixer_sublayer: 3, ffn: Some((FfnKind::LatentMoe, 4)) },
        Block { mixer: MixerKind::Gdp, mixer_sublayer: 5, ffn: Some((FfnKind::LatentMoe, 6)) },
    ];
    cfg
}

/// A model or a rank's share of one: the trunk, and the drafter's block when it has one.
type Held = (NemoChonkWeights, Option<MtpWeights>);

fn backend<'w>(cfg: &NemoChonkConfig, held: &'w Held, g: Arc<dyn Gather>) -> NemoChonkBackend<'w> {
    backend_over(cfg, held, g, false)
}

/// The pages of a test pool: every slot's window and a rounding page each.
const POOL_PAGES: usize = SLOTS * (WINDOW / 256 + 1);

/// [`backend`] with the prefix cache in the page pool (`--prefix-cache pool`) or with pages of its own.
fn backend_over<'w>(cfg: &NemoChonkConfig, (w, m): &'w Held, g: Arc<dyn Gather>, pool: bool) -> NemoChonkBackend<'w> {
    let f = Forward::with_pages(cfg, w, SLOTS, WINDOW, CALL_ROWS, g.clone(), pool.then_some(POOL_PAGES)).unwrap();
    let d = m.as_ref().map(|m| {
        let mtp = DeviceMtp::with_table(cfg, m, &w.embed, &w.head, SLOTS, WINDOW, g, f.pool_table()).unwrap();
        Drafter::new(mtp, SLOTS, 3)
    });
    let b = NemoChonkBackend::new(f, d, 64).unwrap();
    if !pool {
        return b.with_prefix_cache(9, 8, 64).unwrap();
    }
    let budget = gb_sched::prefix::CacheBudget { snapshot_slots: 8, page_blocks: 0, snapshot_bytes: 1, page_bytes: 1 };
    b.with_pool_prefix_cache(9, budget).unwrap()
}

/// What a session gave, by the call that gave it.
type Seen = Vec<(String, Vec<u32>)>;

struct Session<'a> {
    b: &'a mut dyn Backend,
    seen: Seen,
    /// Each slot's text, the last token not yet in the model.
    text: HashMap<usize, Vec<u32>>,
    /// The images of every prompt the session serves.
    images: Vec<ImageSpan>,
}

impl Session<'_> {
    fn see(&mut self, what: String, v: Vec<u32>) {
        let e = self.b.take_error();
        assert!(e.is_none(), "{what}: {e:?}");
        self.seen.push((what, v));
    }

    fn row(r: &RowOutput) -> Vec<u32> {
        r.ids.iter().copied().chain(r.values.iter().map(|v| v.to_bits())).collect()
    }

    /// The prompt from position `done`, in the slices the backend makes, taking snapshots at `cuts`.
    fn prompt(&mut self, slot: usize, p: &[u32], mut done: usize, cuts: &[usize]) -> Vec<Captured> {
        let mut captured = Vec::new();
        loop {
            let s = self.b.prefill_slice_cuts(slot, p, &self.images, done, COUNT, cuts);
            assert!(s.step.done > done, "slot {slot}: a slice at {done} moved nothing");
            done = s.step.done;
            let at = s.captured.iter().map(|c| c.len as u32).collect();
            self.see(format!("slot {slot}: slice to {done}"), at);
            captured.extend(s.captured);
            if let Some(r) = s.step.row {
                assert_eq!(done, p.len());
                self.see(format!("slot {slot}: the prompt's row"), Self::row(&r));
                self.text.insert(slot, p.iter().copied().chain([r.ids[0]]).collect());
                return captured;
            }
        }
    }

    /// One round of `slots`: drafts, a verify window (`wrong`: its second draft is replaced), greedy acceptance and the commit.
    fn round(&mut self, slots: &[usize], drafts: usize, wrong: bool) {
        let s = Sampling { temperature: 0.0, ..Default::default() };
        let text = self.text.clone();
        let asks: Vec<ProposeRequest> =
            slots.iter().map(|&slot| ProposeRequest { slot, tokens: &text[&slot], sampling: &s, max: drafts }).collect();
        let p = if drafts == 0 { vec![None; slots.len()] } else { self.b.draft_batch(&asks) };
        for (slot, p) in slots.iter().zip(&p) {
            let v = p.iter().flat_map(|p| p.tokens.iter().copied().chain(p.margin.iter().map(|m| m.to_bits()))).collect();
            self.see(format!("slot {slot}: drafts at {}", text[slot].len()), v);
        }
        let reqs: Vec<RowRequest> = slots
            .iter()
            .zip(&p)
            .map(|(&slot, p)| {
                let t = &text[&slot];
                let mut tokens: Vec<u32> = t.last().copied().into_iter().chain(p.iter().flat_map(|p| p.tokens.clone())).collect();
                if let (true, Some(x)) = (wrong, tokens.get_mut(2)) {
                    *x = (*x + 1) % VOCAB as u32;
                }
                RowRequest { slot, tokens, first_position: t.len() as u64 - 1 }
            })
            .collect();
        let out = self.b.step(&reqs, COUNT);
        let mut keeps = Vec::new();
        for (q, rows) in reqs.iter().zip(&out) {
            let t = self.text.get_mut(&q.slot).unwrap();
            let mut keep = 0;
            loop {
                let next = rows[keep].ids[0];
                keep += 1;
                t.push(next);
                if q.tokens.get(keep) != Some(&next) {
                    break;
                }
            }
            keeps.push((q.slot, keep));
        }
        for (q, rows) in reqs.iter().zip(&out) {
            self.see(format!("slot {}: window at {}", q.slot, q.first_position), rows.iter().flat_map(Self::row).collect());
        }
        let FullRow::Row(full) = self.b.full_row(RowAt::Step { req: reqs.len() - 1, row: 0 }) else { panic!("no full row") };
        self.see("a full row".into(), full.iter().map(|v| v.to_bits()).collect());
        assert!(self.b.commit_many(&keeps).iter().all(Option::is_none));
        self.see("commits".into(), keeps.iter().map(|k| k.1 as u32).collect());
    }
}

/// Prompts over and under a decode call's rows, drafted and plain rounds of one to three streams, snapshots, a restored stream, a
/// released slot used again, and a prompt readout.
fn session(b: &mut dyn Backend) -> Seen {
    let mut r = rng("the session");
    let mut ids = |n: usize| -> Vec<u32> { (0..n).map(|_| (r.next() % VOCAB as u64) as u32).collect() };
    let (long, mid, short, tail) = (ids(2600), ids(90), ids(5), ids(200));
    let mut s = Session { b, seen: Vec::new(), text: HashMap::new(), images: Vec::new() };
    let captured = s.prompt(0, &long, 0, &[256, 1536]);
    assert_eq!(captured.iter().map(|c| c.len).collect::<Vec<_>>(), [256, 1536]);
    s.prompt(1, &mid, 0, &[]);
    s.prompt(2, &short, 0, &[]);
    for i in 0..6 {
        s.round(&[0, 1, 2], if i % 3 == 2 { 0 } else { 3 }, i % 2 == 1);
    }
    s.round(&[1], 3, false);
    s.round(&[2, 0], 2, false);
    // another text over the longer snapshot, in a slot that held a stream
    s.b.release(1);
    let c = &captured[1];
    s.b.prefix_restore(1, &c.handle, c.len).unwrap();
    s.see("the restore".into(), vec![]);
    let branch = [&long[..c.len], &tail].concat();
    s.prompt(1, &branch, c.len, &[]);
    for c in captured {
        s.b.prefix_release(c.handle);
    }
    for _ in 0..3 {
        s.round(&[1, 0], 3, false);
    }
    // the same text without the snapshot
    s.prompt(3, &branch, 0, &[]);
    s.b.release(3);
    s.b.score_begin(3, true);
    let mut done = 0;
    while done < mid.len() {
        done = s.b.score_slice(3, &mid, done, &[]).unwrap().done;
    }
    let rec = s.b.take_score_records(3).unwrap();
    s.see("the readout".into(), rec.lse.iter().chain(&rec.chosen).chain(&rec.top_logits).map(|v| v.to_bits()).collect());
    s.b.quiesce().unwrap();
    s.see("quiet".into(), vec![]);
    s.seen
}

/// An image prompt past the indexer's 2,048 positions in calls that end inside its images, its snapshots and a stream restored from
/// one, the same prompt in calls of 57 rows, and drafted rounds of the three streams. `as_text`: the text prompt whose tokens the
/// image rows stand for ([`Twin`]).
fn image_session(b: &mut dyn Backend, w: &NemoChonkWeights, as_text: bool) -> Seen {
    let mut r = rng("the image session");
    let ids = |n: usize| -> Vec<u32> { (0..n).map(|_| (r.next() % VOCAB as u64) as u32).collect() };
    let parts = [Part::Text(300), Part::Image(30, 40), Part::Text(620), Part::Image(1, 1), Part::Image(9, 14), Part::Text(100)];
    let t = Twin::new(&parts, ids, &w.embed, flash().geom.dim);
    let (prompt, images) = if as_text { (t.text, Vec::new()) } else { (t.ids, t.images) };
    let mut s = Session { b, seen: Vec::new(), text: HashMap::new(), images };
    let captured = s.prompt(0, &prompt, 0, &[300, 1540]);
    assert_eq!(captured.iter().map(|c| c.len).collect::<Vec<_>>(), [300, 1540]);
    for (slot, c) in [1, 2].into_iter().zip(captured) {
        s.b.prefix_restore(slot, &c.handle, c.len).unwrap();
        s.see("the restore".into(), vec![]);
        s.prompt(slot, &prompt, c.len, &[]);
        s.b.prefix_release(c.handle);
    }
    for i in 0..4 {
        s.round(&[0, 1, 2], 3, i % 2 == 1);
    }
    s.b.set_prefill_row_limit(Some(57));
    s.prompt(3, &prompt, 0, &[]);
    s.round(&[3, 0], 3, false);
    s.b.quiesce().unwrap();
    s.see("quiet".into(), vec![]);
    s.seen
}

/// The splice over two ranks: rank 0 alone holds the images' rows, the follower gets each slice's with the slice. The group serves
/// what one node serves, and one node what it serves for the text prompt the rows stand for.
#[test]
fn two_ranks_serve_an_image_prompt_as_one_node_and_as_its_text_twin() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let cfg = small();
    let mut src = Source::default();
    let one =
        ranks_against_node(&cfg, |s| (src.trunk(&cfg, s), Some(src.mtp(&cfg, s))), true, &|b, w| image_session(b, w, false));
    let rows: Vec<_> = one.iter().filter(|(n, _)| n.contains("the prompt's row")).map(|(_, v)| v).collect();
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| *r == rows[0]), "cold, restored and in short calls: one row");
    assert!(one.iter().filter(|(n, _)| n.contains("drafts")).all(|(_, d)| !d.is_empty()), "the block drafts in every round");
    let held = (src.trunk(&cfg, &Share::whole(&cfg)), Some(src.mtp(&cfg, &Share::whole(&cfg))));
    let text = image_session(&mut backend(&cfg, &held, Arc::new(OneRank::new(&cfg))), &held.0, true);
    same(&one, &text);
}

/// The session on one node and on two ranks, each over the weights `hold` gives for its share; the ranks' are made after the node's
/// are dropped.
fn compare(cfg: &NemoChonkConfig, hold: impl FnMut(&Share) -> Held) {
    compare_over(cfg, hold, false)
}

/// [`compare`] with the ranks' prefix cache in their page pools when `pool` (the node's keeps pages of its own).
fn compare_over(cfg: &NemoChonkConfig, hold: impl FnMut(&Share) -> Held, pool: bool) {
    let one = ranks_against_node(cfg, hold, pool, &|b, _| session(b));
    let find = |what: &str| one.iter().filter(|(n, _)| n.contains(what)).map(|(_, v)| v.clone()).collect::<Vec<_>>();
    let rows = find("the prompt's row");
    assert!(rows.iter().all(|r| r[COUNT..].iter().all(|&v| f32::from_bits(v).is_finite())), "the logits are not finite");
    assert!(rows[0] != rows[1] && rows[1] != rows[2], "two prompts have the same last row");
    assert_eq!(rows[3], rows[4], "a restored stream is the cold one");
    assert_eq!(find("drafts").iter().any(|d| !d.is_empty()), cfg.mtp.is_some(), "the block drafts when there is one");
}

/// What `run` sees on one node, after two ranks have seen the same, bit for bit. It gets the weights of the rank it runs on.
fn ranks_against_node(
    cfg: &NemoChonkConfig,
    mut hold: impl FnMut(&Share) -> Held,
    pool: bool,
    run: &dyn Fn(&mut dyn Backend, &NemoChonkWeights) -> Seen,
) -> Seen {
    let one = {
        let held = hold(&Share::whole(cfg));
        run(&mut backend(cfg, &held, Arc::new(OneRank::new(cfg))), &held.0)
    };
    let (h0, h1) = (hold(&Share::of(cfg, 0, 2).unwrap()), hold(&Share::of(cfg, 1, 2).unwrap()));
    let vocab = h0.0.head.n * 2;
    let (c0, c1) = LoopbackGroup::pair_with_timeout(Duration::from_secs(60));
    let (a, b) = Link::pair(Duration::from_secs(60)).unwrap();
    let t = super::tests::timeouts;
    let two = std::thread::scope(|s| {
        let follower = s.spawn(move || {
            let held = h1;
            let arms = Arc::new(Arms::new(Arc::new(c1), cfg, CALL_ROWS, vocab).unwrap());
            arms.share_scans_from(0);
            let end = run_follower(Rank::new(backend_over(cfg, &held, arms.clone(), pool)), b, FollowerConfig::new(t())).unwrap();
            (end, arms.scans())
        });
        let held = h0;
        let arms = Arc::new(Arms::new(Arc::new(c0), cfg, CALL_ROWS, vocab).unwrap());
        arms.share_scans_from(0);
        let mut g = Group::new(TpLeader::lead_group(Rank::new(backend_over(cfg, &held, arms.clone(), pool)), vec![a], t()));
        let seen = run(&mut g, &held.0);
        assert_eq!(g.prefix_pool_room().map(|r| r.pool_pages), pool.then_some(POOL_PAGES), "the group's room is its pool's");
        drop(g);
        let (end, scans) = follower.join().unwrap();
        assert!(matches!(end, FollowerExit::Shutdown(_)));
        assert!(scans > 0 && scans == arms.scans(), "the ranks shared {} and {scans} indexer scans", arms.scans());
        seen
    });
    same(&two, &one);
    one
}

fn same(two: &Seen, one: &Seen) {
    assert_eq!(two.len(), one.len());
    for ((what, got), (name, want)) in two.iter().zip(one) {
        assert_eq!(what, name);
        let first = got.iter().zip(want).position(|(a, b)| a != b);
        assert!(got.len() == want.len() && first.is_none(), "{what}: value {first:?} of {} differs", want.len());
    }
    let values: usize = one.iter().map(|s| s.1.len()).sum();
    eprintln!("two ranks == one node: {} results, {values} values", one.len());
}

/// Two ranks over page pools serve what one node with a cache of its own pages serves: the session's captures, its restore and its
/// releases go through the group, whose digest carries every captured page id.
#[test]
fn two_ranks_over_the_page_pool_serve_what_one_node_serves() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let cfg = small();
    let mut src = Source::default();
    compare_over(&cfg, |s| (src.trunk(&cfg, s), Some(src.mtp(&cfg, s))), true);
}

/// Who holds which page: each slot's row of the table, the free pages, and each page's holders and times handed out.
type Books = (Vec<i32>, usize, Vec<(u32, u32)>);

fn books(b: &NemoChonkBackend) -> Books {
    let kv = b.pool_tables().expect("a pool");
    (kv.flat(), kv.free_blocks(), (0..kv.total_blocks() as u32).map(|p| (kv.refcount(p), kv.generation(p))).collect())
}

/// The ranks take, share, release and evict pages in one order: after a session, and after each step of a script that ends with entries
/// and streams still holding pages, both ranks' tables are equal in every slot's pages, the free count, and every page's holders and
/// generation, and equal to one node's.
#[test]
fn the_ranks_page_tables_are_equal_after_every_step() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let cfg = small();
    let mut src = Source::default();
    let script = |b: &mut NemoChonkBackend| -> Vec<Books> {
        session(b);
        let mut seen = vec![books(b)];
        (0..SLOTS).for_each(|s| b.release(s));
        seen.push(books(b));
        let mut r = rng("the page script");
        let mut ids = |n: usize| -> Vec<u32> { (0..n).map(|_| (r.next() % VOCAB as u64) as u32).collect() };
        let (doc, other, tail) = (ids(1500), ids(3000), ids(40));
        let mut s = Session { b, seen: Vec::new(), text: HashMap::new(), images: Vec::new() };
        let mut caps = s.prompt(0, &doc, 0, &[512, 1300]);
        for (slot, i) in [(1usize, 0usize), (2, 1), (3, 0)] {
            s.b.prefix_restore(slot, &caps[i].handle, caps[i].len).unwrap();
            let text = [&doc[..caps[i].len], &tail[slot..]].concat();
            s.prompt(slot, &text, caps[i].len, &[]);
        }
        s.round(&[1, 2, 3, 0], 3, true);
        s.b.prefix_release(caps.remove(0).handle);
        s.b.release(0);
        s.b.release(3);
        caps.extend(s.prompt(3, &other, 0, &[2048]));
        s.round(&[3, 1, 2], 3, false);
        s.b.release(1);
        s.b.quiesce().unwrap();
        assert!(s.b.take_error().is_none());
        seen.push(books(b));
        seen
    };
    let one = {
        let held = (src.trunk(&cfg, &Share::whole(&cfg)), Some(src.mtp(&cfg, &Share::whole(&cfg))));
        script(&mut backend_over(&cfg, &held, Arc::new(OneRank::new(&cfg)), true))
    };
    let (_, free, pages) = one.last().unwrap();
    assert!(*free < POOL_PAGES && pages.iter().any(|p| p.0 > 1), "pages are held, and shared: {pages:?}");
    let held: Vec<Held> = (0..2)
        .map(|r| {
            let s = Share::of(&cfg, r, 2).unwrap();
            (src.trunk(&cfg, &s), Some(src.mtp(&cfg, &s)))
        })
        .collect();
    let vocab = held[0].0.head.n * 2;
    let (c0, c1) = LoopbackGroup::pair_with_timeout(Duration::from_secs(60));
    let (cfg, script) = (&cfg, &script);
    let ranks: Vec<Vec<Books>> = std::thread::scope(|t| {
        let h: Vec<_> = [c0, c1]
            .into_iter()
            .zip(held)
            .map(|(c, held)| {
                t.spawn(move || {
                    let arms = Arc::new(Arms::new(Arc::new(c), cfg, CALL_ROWS, vocab).unwrap());
                    script(&mut backend_over(cfg, &held, arms, true))
                })
            })
            .collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(ranks[0] == ranks[1], "the ranks' tables differ");
    assert!(ranks[0] == one, "the ranks' tables are not the node's");
}

/// An engine that drafts with the backend's MTP block, over the boot's own plan of the slots, the window and the cache the backend holds:
/// every slot is admitted its whole window.
fn engine<B: Backend>(cfg: &NemoChonkConfig, b: B) -> gb_engine::Engine<B> {
    use super::super::engine::{memory_plan, pool_plan};
    use gb_engine::{EngineConfig, NoDrafts, PrefixStore};
    let profile = super::super::memory::memory_profile(cfg, &crate::memory::MemoryOptions::serving_defaults()).unwrap();
    let cache = match b.prefix_store() {
        PrefixStore::On(caps) => caps.budget,
        PrefixStore::Off(_) => gb_sched::prefix::CacheBudget::NONE,
    };
    let plan = if let Some(room) = b.prefix_pool_room() {
        let mut p = pool_plan(&profile, 0, 64 << 30, SLOTS, WINDOW, cache.snapshot_bytes).unwrap();
        assert_eq!(p.kv_blocks, room.pool_pages, "the pool the boot plans");
        p.cache = cache;
        p
    } else {
        memory_plan(&profile, SLOTS, WINDOW, cache, 0)
    };
    let pools = plan.pools(gb_sched::ModelMemory::from_profile(&profile, 0, 0), SLOTS, WINDOW).unwrap();
    let cost = gb_sched::CostModel::from_table(vec![(1, 1.0), (128, 1.0)]);
    let config = EngineConfig { max_rows: 64, max_drafts: 3, cost, drafting: true };
    let make = Box::new(|| Box::new(NoDrafts) as Box<dyn gb_engine::Drafter>);
    gb_engine::EngineBuilder::new(b, pools, config, make).build()
}

/// Hundreds of random admissions, forks, repeats, evictions and cancels through the engine over a group: rank 0's pages are accounted for
/// after every one, the other rank's books went through the same states in the same order, and the replies are those of one node with no
/// cache.
#[test]
fn a_long_random_run_keeps_the_ranks_pools_equal() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    use super::super::churn::{same_as_uncached, Churn};
    let cfg = small();
    let mut src = Source::default();
    let mut hold = |s: &Share| (src.trunk(&cfg, s), Some(src.mtp(&cfg, s)));
    let (h0, h1) = (hold(&Share::of(&cfg, 0, 2).unwrap()), hold(&Share::of(&cfg, 1, 2).unwrap()));
    let one = hold(&Share::whole(&cfg));
    let vocab = h0.0.head.n * 2;
    let (c0, c1) = LoopbackGroup::pair_with_timeout(Duration::from_secs(60));
    let (a, b) = Link::pair(Duration::from_secs(60)).unwrap();
    let t = super::tests::timeouts;
    let cfg = &cfg;
    let served = std::thread::scope(|s| {
        let follower = s.spawn(move || {
            let held = h1;
            let arms = Arc::new(Arms::new(Arc::new(c1), cfg, CALL_ROWS, vocab).unwrap());
            arms.share_scans_from(0);
            let mut b1 = backend_over(cfg, &held, arms, true);
            let trace = b1.trace_pool();
            b1.fill_guard(0x5a);
            b1.watch_frozen_rows();
            let end = run_follower(Rank::new(b1), b, FollowerConfig::new(t())).unwrap();
            assert!(matches!(end, FollowerExit::Shutdown(_)));
            let books = trace.lock().unwrap().clone();
            books
        });
        let held = h0;
        let arms = Arc::new(Arms::new(Arc::new(c0), cfg, CALL_ROWS, vocab).unwrap());
        arms.share_scans_from(0);
        let mut b0 = backend_over(cfg, &held, arms, true);
        let trace = b0.trace_pool();
        b0.fill_guard(0xff);
        b0.watch_frozen_rows();
        let g = Group::new(TpLeader::lead_group(Rank::new(b0), vec![a], t()));
        let mut e = engine(cfg, g).with_prefix_cache(gb_engine::PrefixConfig::default());
        let churn = Churn { seed: 0x6e6d_7472, requests: 200, vocab: VOCAB, window: WINDOW };
        let served = churn.run(&mut e, |e| e.backend.local().audit_pool());
        assert!(e.backend.local().guard_holds(0xff), "a kernel wrote through an entry nobody mapped");
        assert!(e.backend.local().frozen_rows_held().0 > 0);
        let st = e.prefix_stats();
        assert!(st.evicted_for_pages > 0, "live requests took entries' pages: {st:?}");
        assert_eq!((st.no_room, st.restore_failures), (0, 0));
        drop(e);
        let (mine, theirs) = (trace.lock().unwrap().clone(), follower.join().unwrap());
        let apart = mine.iter().zip(&theirs).position(|(a, b)| a != b);
        assert_eq!((apart, mine.len()), (None, theirs.len()), "the ranks' pools went apart");
        eprintln!("two ranks: {} changes of the pool, {st:?}", mine.len());
        served
    });
    let cold = NemoChonkBackend::new(
        Forward::with_call_rows(cfg, &one.0, SLOTS, WINDOW, CALL_ROWS).unwrap(),
        one.1.as_ref().map(|m| Drafter::new(DeviceMtp::new(cfg, m, &one.0.embed, &one.0.head, SLOTS, WINDOW).unwrap(), SLOTS, 3)),
        64,
    )
    .unwrap();
    let (hits, cancelled) = same_as_uncached(&served, &mut engine(cfg, cold));
    assert!(hits > 40 && cancelled > 0, "{hits} hits, {cancelled} cancelled");
}

#[test]
fn two_ranks_serve_what_one_node_serves() {
    if !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let cfg = small();
    let mut src = Source::default();
    compare(&cfg, |s| (src.trunk(&cfg, s), Some(src.mtp(&cfg, s))));
}

/// The same over the Flash pack `REXL3_NCK_TP_PACK` names, each rank through the loader's own share. The ranks' shares are held
/// together, so it needs the pack's bytes and the embedding twice.
#[test]
fn two_ranks_of_a_real_pack_serve_what_one_node_serves() {
    let Some(dir) = std::env::var_os("REXL3_NCK_TP_PACK").map(std::path::PathBuf::from) else {
        eprintln!("REXL3_NCK_TP_PACK is not set: not run");
        return;
    };
    let cfg = NemoChonkConfig::from_dir(&dir).unwrap();
    let pack = crate::pack::Pack::open(&dir).unwrap();
    compare(&cfg, |s| {
        let t = std::time::Instant::now();
        let mut ctx = crate::loadctx::LoadCtx::from_env();
        let w = NemoChonkWeights::load_share(&mut ctx, &pack, &cfg, s).unwrap();
        let m = MtpWeights::load_share(&mut ctx, &pack, &cfg, s).unwrap();
        let bytes = ctx.arena_stats().1;
        ctx.finish().unwrap();
        eprintln!(
            "rank {} of {}: {:.3} GiB of weights in {:.1} s",
            s.rank,
            s.ranks,
            bytes as f64 / (1u64 << 30) as f64,
            t.elapsed().as_secs_f64()
        );
        (w, m)
    });
}

// ------------------------------------------------------------------------------------------------------- a group of two processes

fn save(path: &std::path::Path, seen: &Seen) {
    let line =
        |(n, v): &(String, Vec<u32>)| format!("{n}\t{}\n", v.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
    std::fs::write(path, seen.iter().map(line).collect::<String>()).unwrap();
}

fn load(path: &std::path::Path) -> Seen {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .map(|l| {
            let (n, v) = l.split_once('\t').unwrap();
            (n.into(), v.split_whitespace().map(|x| u32::from_str_radix(x, 16).unwrap()).collect())
        })
        .collect()
}

/// The session through a backend that runs its steps from graphs, and that it did.
fn graphed_session(b: &mut dyn Backend, drafts: bool) -> Seen {
    let seen = session(b);
    let GraphTelemetry::Counted(c) = b.graph_counters() else { panic!("no graphs") };
    eprintln!(
        "graphs: {} captured, {} replayed; fused steps: {} captured, {} replayed",
        c.captures, c.replays, c.draft_captures, c.draft_replays
    );
    assert!(c.replays > 0 && (!drafts || c.draft_replays > 0), "the session replayed no graph");
    seen
}

/// One process of the session, by `REXL3_NCK_TP_ROLE`: `one` (one node, its results written to `REXL3_NCK_TP_SEEN`), or `0` and `1`,
/// the ranks of a group whose rank 0 listens at `REXL3_NCK_TP_PEER` and compares with that file. Decode runs from CUDA graphs with the
/// exchanges inside them, over the transport `REXL3_TP_TRANSPORT` selects; rank 0 also writes what it saw to `REXL3_NCK_TP_OUT`. The model is the synthetic trunk, or the pack
/// `REXL3_NCK_TP_PACK` names.
#[test]
fn a_group_of_two_processes_serves_what_one_node_serves() {
    use super::super::tp_boot;
    use crate::lockstep;
    let Ok(role) = std::env::var("REXL3_NCK_TP_ROLE") else {
        eprintln!("REXL3_NCK_TP_ROLE is not set: not run");
        return;
    };
    let pack = std::env::var_os("REXL3_NCK_TP_PACK").map(|d| crate::pack::Pack::open(std::path::Path::new(&d)).unwrap());
    let cfg = pack.as_ref().map_or_else(small, |p| NemoChonkConfig::from_dir(&p.ck.root).unwrap());
    let hold = |s: &Share| -> &'static Held {
        let held = match &pack {
            Some(p) => {
                let mut ctx = crate::loadctx::LoadCtx::from_env();
                let w = NemoChonkWeights::load_share(&mut ctx, p, &cfg, s).unwrap();
                let m = MtpWeights::load_share(&mut ctx, p, &cfg, s).unwrap();
                ctx.finish().unwrap();
                (w, m)
            }
            None => {
                let mut src = Source::default();
                (src.trunk(&cfg, s), Some(src.mtp(&cfg, s)))
            }
        };
        Box::leak(Box::new(held))
    };
    let seen_at = std::path::PathBuf::from(std::env::var_os("REXL3_NCK_TP_SEEN").unwrap_or_default());
    if role == "one" {
        let held = hold(&Share::whole(&cfg));
        let mut b = backend(&cfg, held, Arc::new(OneRank::new(&cfg))).with_graphs().unwrap();
        return save(&seen_at, &graphed_session(&mut b, cfg.mtp.is_some()));
    }
    let rank: usize = role.parse().unwrap();
    let peer = std::env::var("REXL3_NCK_TP_PEER").unwrap();
    let s = Duration::from_secs(60);
    let t = crate::lockstep::TpTimeouts { connect: s, ready: s, peer: s, write: s, barrier: s, ..Default::default() };
    crate::families::nemotron_h_omni::tp_boot::default_nccl_channels();
    let transport = std::env::var("REXL3_TP_TRANSPORT").unwrap_or_default();
    let facts = Facts { spec: "mtp".into(), graphs: "on".into(), transport, cache: "on".into(), slots: SLOTS.to_string() };
    let identity = pack.as_ref().map_or("synthetic".into(), |p| pack_identity(&p.ck.root).unwrap());
    let gate: BootGate = BootGate::new(identity, 0, SLOTS as u32, 64, WINDOW as u64, CALL_ROWS as u32, facts).at(rank, 2);
    let topo = crate::families::nemotron_h_omni::tp::TpTopology { rank, ranks: 2 };
    let make = |comm: Arc<dyn crate::families::nemotron_h_omni::tp::TpComm>| {
        assert!(comm.capturable());
        let held = hold(&Share::of(&cfg, rank, 2).unwrap());
        let arms = Arc::new(Arms::new(comm, &cfg, CALL_ROWS, held.0.head.n * 2)?);
        arms.share_scans_from(0);
        ARMS.set(arms.clone()).ok();
        Ok(Rank::new(backend(&cfg, held, arms).with_graphs().unwrap()))
    };
    if rank == 0 {
        let links = lockstep::accept_group(&lockstep::listen(&peer).unwrap(), &gate, &t).unwrap();
        let lead = lockstep::boot_leader_group(links, &gate, &t, |rv| tp_boot::make_comm(topo, rv), make).unwrap();
        lead.on_group_lost(Box::new(tp_boot::abort_group_comm));
        let mut g = Group::new(lead);
        let seen = graphed_session(&mut g, cfg.mtp.is_some());
        if let Some(out) = std::env::var_os("REXL3_NCK_TP_OUT") {
            save(std::path::Path::new(&out), &seen);
        }
        if !seen_at.as_os_str().is_empty() {
            same(&seen, &load(&seen_at));
        }
    } else {
        let link = lockstep::connect_leader_as(rank, &peer, t.connect, t.write).unwrap();
        let (r, link) = lockstep::boot_follower(link, &gate, &t, |rv| tp_boot::make_comm(topo, rv), |_, c| make(c)).unwrap();
        let mut fc = FollowerConfig::new(t);
        fc.abort_hook = Some(Box::new(tp_boot::abort_group_comm));
        assert!(matches!(run_follower(r, link, fc).unwrap(), FollowerExit::Shutdown(_)));
    }
    let scans = ARMS.get().unwrap().scans();
    eprintln!("rank {rank} shared {scans} indexer scans");
    assert!(scans > 0);
}

/// The process's exchanges, for the count of shared scans.
static ARMS: std::sync::OnceLock<Arc<Arms>> = std::sync::OnceLock::new();

/// One prompt of `REXL3_NCK_TP_SCAN` tokens over the pack `REXL3_NCK_TP_PACK`, three times on the same forward: scans not shared,
/// shared, and not shared again; every hidden row and the last logits are the same bits. A fourth pass is the control: the ranks share
/// the scans and do not exchange them, and the first call that shares one differs. Role, peer and transport as above. Prints each
/// pass's time (a figure only on idle nodes). The trunk alone.
#[test]
fn a_shared_scan_moves_no_bit_of_a_long_prompt() {
    use super::super::forward::Head;
    use super::super::tp_boot;
    use crate::lockstep;
    let Ok(tokens) = std::env::var("REXL3_NCK_TP_SCAN") else {
        eprintln!("REXL3_NCK_TP_SCAN is not set: not run");
        return;
    };
    let tokens: usize = tokens.parse().unwrap();
    let pack = crate::pack::Pack::open(std::path::Path::new(&std::env::var_os("REXL3_NCK_TP_PACK").unwrap())).unwrap();
    let cfg = NemoChonkConfig::from_dir(&pack.ck.root).unwrap();
    let rank: usize = std::env::var("REXL3_NCK_TP_ROLE").unwrap().parse().unwrap();
    let peer = std::env::var("REXL3_NCK_TP_PEER").unwrap();
    let s = Duration::from_secs(150);
    let t = lockstep::TpTimeouts { connect: s, ready: s, peer: s, write: s, barrier: s, ..Default::default() };
    crate::families::nemotron_h_omni::tp_boot::default_nccl_channels();
    let transport = std::env::var("REXL3_TP_TRANSPORT").unwrap_or_default();
    let facts = Facts { spec: "none".into(), graphs: "off".into(), transport, cache: "off".into(), slots: "1".into() };
    let gate: BootGate = BootGate::new(pack_identity(&pack.ck.root).unwrap(), 0, 1, 0, tokens as u64, 2048, facts).at(rank, 2);
    let topo = crate::families::nemotron_h_omni::tp::TpTopology { rank, ranks: 2 };
    let run = |comm: Arc<dyn crate::families::nemotron_h_omni::tp::TpComm>| {
        let mut ctx = crate::loadctx::LoadCtx::from_env();
        let w = NemoChonkWeights::load_share(&mut ctx, &pack, &cfg, &Share::of(&cfg, rank, 2).unwrap()).unwrap();
        ctx.finish().unwrap();
        let arms = Arc::new(Arms::new(comm, &cfg, 2048, w.head.n * 2)?);
        let mut f = Forward::with_gather(&cfg, &w, 1, tokens.next_multiple_of(256), 2048, arms.clone()).unwrap();
        let st = gb_cuda::Stream::new()?;
        let vocab = f.vocab() as u64;
        let mut r = rng("a long prompt");
        let prompt: Vec<u32> = (0..tokens).map(|_| (r.next() % vocab) as u32).collect();
        let mut first: Option<Vec<Vec<u16>>> = None;
        for (pass, from) in [usize::MAX, 16_384, usize::MAX, 16_384].into_iter().enumerate() {
            let control = pass == 3;
            arms.share_scans_from(from);
            arms.drop_scans(control);
            let before = arms.scans();
            f.reset_slot(&st, 0).unwrap();
            let (mut seen, mut spent) = (vec![], Duration::ZERO);
            for call in prompt.chunks(2048) {
                let t = std::time::Instant::now();
                f.advance_with(&st, call, &[call.len()], &[0], Head::Last).unwrap();
                st.sync().unwrap();
                spent += t.elapsed();
                seen.push(f.hidden().slice(0, call.len() * cfg.geom.dim * 2).to_vec::<u16>().unwrap());
            }
            seen.push(f.logits().slice(0, vocab as usize * 4).to_vec::<u16>().unwrap());
            let scans = arms.scans() - before;
            eprintln!("rank {rank} pass {pass}: {scans} scans shared, {tokens} tokens in {:.3} s", spent.as_secs_f64());
            assert_eq!(scans > 0, from == 16_384);
            let want = first.get_or_insert_with(|| seen.clone());
            if control {
                // the first shared piece ends at 16,384 keys, in call 7
                let differ: Vec<usize> = (0..seen.len()).filter(|&i| seen[i] != want[i]).collect();
                eprintln!("rank {rank} control: calls {differ:?} of {} differ", seen.len());
                assert!(differ.first() == Some(&7), "the first difference of the control is in call {:?}", differ.first());
                continue;
            }
            for (i, (a, b)) in seen.iter().zip(want.iter()).enumerate() {
                assert!(
                    a == b,
                    "rank {rank} pass {pass}: call {i} differs at value {:?}",
                    a.iter().zip(b).position(|(a, b)| a != b)
                );
            }
        }
        // the comparison is of live rows
        let want = first.unwrap();
        assert!(want.last().unwrap().iter().any(|&v| v != 0) && want[0] != want[1]);
        Ok(Rank::new(super::tests::Mock::new(&Default::default())))
    };
    if rank == 0 {
        let links = lockstep::accept_group(&lockstep::listen(&peer).unwrap(), &gate, &t).unwrap();
        drop(lockstep::boot_leader_group(links, &gate, &t, |rv| tp_boot::make_comm(topo, rv), run).unwrap());
    } else {
        let link = lockstep::connect_leader_as(rank, &peer, t.connect, t.write).unwrap();
        lockstep::boot_follower(link, &gate, &t, |rv| tp_boot::make_comm(topo, rv), |_, c| run(c)).unwrap();
    }
}

/// Times each exchange of a rank against the bare fp32 sum it replaces (the sum's packing and widening left out, in its favour), on the
/// link of two processes: `REXL3_NCK_TP_TIME` = the calls a figure, with the rank, peer and transport as above. The median of calls that
/// each wait for the device. A timing: only on idle nodes.
#[test]
fn the_exchanges_are_timed_against_the_sum() {
    use super::super::tp_boot;
    let Ok(calls) = std::env::var("REXL3_NCK_TP_TIME") else {
        eprintln!("REXL3_NCK_TP_TIME is not set: not run");
        return;
    };
    let calls: usize = calls.parse().unwrap();
    let rank: usize = std::env::var("REXL3_NCK_TP_ROLE").unwrap().parse().unwrap();
    let peer = std::env::var("REXL3_NCK_TP_PEER").unwrap();
    let cfg = flash();
    let s = Duration::from_secs(60);
    let t = crate::lockstep::TpTimeouts { connect: s, ready: s, peer: s, write: s, barrier: s, ..Default::default() };
    let facts =
        Facts { spec: "none".into(), graphs: "off".into(), transport: String::new(), cache: "off".into(), slots: "1".into() };
    let gate: BootGate = BootGate::new("timing".into(), 0, 1, 0, 0, 2048, facts).at(rank, 2);
    let topo = crate::families::nemotron_h_omni::tp::TpTopology { rank, ranks: 2 };
    let run = |comm: Arc<dyn crate::families::nemotron_h_omni::tp::TpComm>| {
        let arms = Arms::new(comm.clone(), &cfg, 2048, 262_144)?;
        let st = gb_cuda::Stream::new()?;
        let mut buf = DevBuf::zeroed(2048 * 22_528 * 4)?;
        let mut shared = DevBuf::zeroed(2048 * 5632 * 2)?;
        let mut median = |f: &mut dyn FnMut(&mut DevBuf, &mut DevBuf)| {
            let mut us: Vec<f64> = (0..calls + 5)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f(&mut buf, &mut shared);
                    st.sync().unwrap();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .skip(5)
                .collect();
            us.sort_by(f64::total_cmp);
            us[us.len() / 2]
        };
        for rows in [1usize, 4, 16, 128, 2048] {
            for at in [Columns::GdpOut, Columns::AttnOut, Columns::DenseHidden, Columns::DenseOut] {
                let n = rows * Share::whole(&cfg).whole_width(at);
                let swap = median(&mut |b, _| arms.columns(&st, at, b, rows).unwrap());
                let sum = median(&mut |b, _| comm.allreduce_sum_f32(b, 0, n, &st).unwrap());
                eprintln!("time rank {rank} {at:?} rows {rows}: swap {swap:.1} us, sum {sum:.1} us");
            }
            let n = rows * cfg.moe.top;
            let pick: Vec<i32> = (0..n).map(|p| ((p as u32).wrapping_mul(2_654_435_761) >> 23) as i32).collect();
            let pick = DevBuf::from_slice(&pick)?;
            let (weights, norm) = (DevBuf::zeroed(n * 4)?, DevBuf::zeroed(cfg.moe.latent * 4)?);
            let mut zn = DevBuf::zeroed(rows * cfg.moe.latent * 2)?;
            let pairs = median(&mut |b, sh| {
                let r = Routed { pick: &pick, weights: &weights, pairs: b, norm: &norm, eps: 1e-5 };
                arms.routed(&st, r, &mut zn, Some(sh), rows).unwrap()
            });
            // the exchange it replaced, without its combine
            let sum = median(&mut |b, sh| {
                comm.allreduce_sum_f32(b, 0, n * cfg.moe.latent, &st).unwrap();
                arms.columns(&st, Columns::DenseOut, sh, rows).unwrap();
            });
            eprintln!("time rank {rank} experts rows {rows}: fp32 sum and shared swap {sum:.1} us");
            eprintln!("time rank {rank} experts rows {rows}: {pairs:.1} us");
        }
        for rows in [1usize, 4, 16, 128] {
            let swap = median(&mut |b, _| arms.logits(&st, b, rows, 262_144).unwrap());
            let sum = median(&mut |b, _| comm.allreduce_sum_f32(b, 0, rows * 262_144, &st).unwrap());
            eprintln!("time rank {rank} logits rows {rows}: swap {swap:.1} us, sum {sum:.1} us");
        }
        Ok(Rank::new(super::tests::Mock::new(&Default::default())))
    };
    // the boot's own rendezvous; the group ends with the measurement
    if rank == 0 {
        let links = crate::lockstep::accept_group(&crate::lockstep::listen(&peer).unwrap(), &gate, &t).unwrap();
        drop(crate::lockstep::boot_leader_group(links, &gate, &t, |rv| tp_boot::make_comm(topo, rv), run).unwrap());
    } else {
        let link = crate::lockstep::connect_leader_as(rank, &peer, t.connect, t.write).unwrap();
        crate::lockstep::boot_follower(link, &gate, &t, |rv| tp_boot::make_comm(topo, rv), |_, c| run(c)).unwrap();
    }
}
