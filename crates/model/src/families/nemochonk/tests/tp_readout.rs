//! A pack against saved teacher logits, whole rows of the vocabulary, on one node or on a group of two processes: a measurement, run by
//! hand. Every process opens the same rows and runs the same calls; the exchanges give each rank whole logits, so no lockstep session is
//! in the way and nothing is sampled or cut to a top-k.

use super::super::backend::NemoChonkBackend;
use super::super::config::NemoChonkConfig;
use super::super::forward::{Forward, Head, MAX_ROWS};
use super::super::split::{Gather, OneRank, Share};
use super::super::tp_arm::Arms;
use super::super::tp_boot;
use super::super::weights::NemoChonkWeights;
use super::*;
use crate::families::nemotron_h_omni::tp::{TpComm, TpTopology};
use crate::lockstep::{self, run_follower, FollowerConfig, FollowerExit};
use gb_cuda::Stream;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// The rows and where the results go.
struct Job {
    rows: Vec<Vec<u32>>,
    /// The teacher's `logits.f32`, `[every token of rows][vocab]` little-endian f32.
    teacher: PathBuf,
    out: PathBuf,
}

/// `(KL(teacher || engine) in nats, the teacher's top token, the engine's)` of one row, in f64 over the whole vocabulary. Ties go to the
/// lowest id.
fn against(teacher: &[f32], engine: &[f32]) -> (f64, usize, usize) {
    let lse = |r: &[f32]| {
        let m = r.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
        m + r.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lt, le) = (lse(teacher), lse(engine));
    let kl = teacher
        .iter()
        .zip(engine)
        .map(|(&t, &e)| {
            let p = t as f64 - lt;
            p.exp() * (p - (e as f64 - le))
        })
        .sum();
    let top = |r: &[f32]| r.iter().enumerate().fold(0, |a, (i, v)| if *v > r[a] { i } else { a });
    (kl, top(teacher), top(engine))
}

/// Runs every row from an empty slot in calls of at most [`MAX_ROWS`]; `score` also compares with the teacher and writes the table.
fn readout(f: &mut Forward, job: &Job, score: bool) {
    let st = Stream::new().unwrap();
    let vocab = f.vocab();
    let tokens: usize = job.rows.iter().map(Vec::len).sum();
    let mut file = score.then(|| {
        let file = std::fs::File::open(&job.teacher).unwrap();
        assert_eq!(file.metadata().unwrap().len(), (tokens * vocab * 4) as u64, "the teacher's logits are not of these rows");
        file
    });
    let (mut first, mut per_row, mut table) = (0usize, vec![], vec![]);
    for (r, row) in job.rows.iter().enumerate() {
        f.reset_slot(&st, 0).unwrap();
        let mut got: Vec<(f64, usize, usize)> = vec![];
        for chunk in row.chunks(MAX_ROWS) {
            f.advance_with(&st, chunk, &[chunk.len()], &[0], Head::All).unwrap();
            st.sync().unwrap();
            let Some(file) = file.as_mut() else { continue };
            let engine = f.logits().to_vec::<f32>().unwrap();
            let mut raw = vec![0u8; chunk.len() * vocab * 4];
            file.seek(SeekFrom::Start(((first + got.len()) * vocab * 4) as u64)).unwrap();
            file.read_exact(&mut raw).unwrap();
            let teacher: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut part = vec![(0.0, 0, 0); chunk.len()];
            std::thread::scope(|s| {
                for (i, p) in part.chunks_mut(16).enumerate() {
                    let (t, e) = (&teacher[i * 16 * vocab..], &engine[i * 16 * vocab..]);
                    s.spawn(move || {
                        for (j, p) in p.iter_mut().enumerate() {
                            *p = against(&t[j * vocab..(j + 1) * vocab], &e[j * vocab..(j + 1) * vocab]);
                        }
                    });
                }
            });
            got.extend(part);
        }
        first += row.len();
        if score {
            let n = got.len() as f64;
            let kl = got.iter().map(|g| g.0).sum::<f64>() / n;
            let same = got.iter().filter(|g| g.1 == g.2).count();
            eprintln!("row {r}: {} positions, KL {kl:.6e}, top-1 same {same}", got.len());
            per_row.push(serde_json::json!({ "row": r, "positions": got.len(), "kl": kl, "top1_same": same }));
            table.extend(got);
        }
    }
    if score {
        let n = table.len();
        assert!(table.iter().all(|t| t.0.is_finite()), "a KL is not finite");
        let kl = table.iter().map(|t| t.0).sum::<f64>() / n as f64;
        let same = table.iter().filter(|t| t.1 == t.2).count();
        let mut sorted: Vec<f64> = table.iter().map(|t| t.0).collect();
        sorted.sort_by(f64::total_cmp);
        let doc = serde_json::json!({
            "schema": "rexl3.nemochonk.readout.v1", "positions": n, "kl": kl, "kl_median": sorted[n / 2], "kl_max": sorted[n - 1],
            "top1_same": same, "top1_agree": same as f64 / n as f64, "rows": per_row,
            "kl_per_position": table.iter().map(|t| t.0).collect::<Vec<_>>(),
        });
        std::fs::write(&job.out, serde_json::to_string(&doc).unwrap() + "\n").unwrap();
        eprintln!("readout: {n} positions, KL(teacher || engine) {kl:.6e} (max {:.3e}), top-1 same {same}/{n}", sorted[n - 1]);
    }
}

#[test]
fn a_rows_divergence_is_the_formulas() {
    let (t, e) = ([0.0f32, (3.0f32).ln()], [0.0f32, 0.0]);
    let (kl, a, b) = against(&t, &e);
    assert!((kl - (0.25 * (0.5f64).ln() + 0.75 * (1.5f64).ln())).abs() < 1e-7, "{kl}");
    assert_eq!((a, b), (1, 0), "a tie goes to the lowest id");
    assert_eq!(against(&t, &t).0, 0.0);
}

/// `REXL3_NCK_TP_PACK` against `REXL3_NCK_READOUT_TEACHER` over `REXL3_NCK_READOUT_ROWS` (a JSON object with `rows`, lists of token ids),
/// the table to `REXL3_NCK_TP_OUT`. `REXL3_NCK_TP_ROLE` is `one`, or `0` and `1` for a group whose rank 0 listens at
/// `REXL3_NCK_TP_PEER`. Trunk only: the drafter does not load.
#[test]
fn a_pack_against_the_teachers_logits_when_asked() {
    let var = std::env::var_os;
    let (Some(teacher), Some(rows)) = (var("REXL3_NCK_READOUT_TEACHER"), var("REXL3_NCK_READOUT_ROWS")) else {
        eprintln!("REXL3_NCK_READOUT_TEACHER and REXL3_NCK_READOUT_ROWS are not set: not run");
        return;
    };
    let role = std::env::var("REXL3_NCK_TP_ROLE").unwrap();
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(rows).unwrap()).unwrap();
    let rows: Vec<Vec<u32>> = serde_json::from_value(doc["rows"].clone()).unwrap();
    let job = Job { rows, teacher: teacher.into(), out: var("REXL3_NCK_TP_OUT").unwrap_or_default().into() };
    let window = job.rows.iter().map(Vec::len).max().unwrap().next_multiple_of(256);
    let pack = crate::pack::Pack::open(Path::new(&var("REXL3_NCK_TP_PACK").unwrap())).unwrap();
    let cfg = NemoChonkConfig::from_dir(&pack.ck.root).unwrap();
    let hold = |s: &Share| -> &'static NemoChonkWeights {
        let mut ctx = crate::loadctx::LoadCtx::from_env();
        let w = NemoChonkWeights::load_share(&mut ctx, &pack, &cfg, s).unwrap();
        ctx.finish().unwrap();
        Box::leak(Box::new(w))
    };
    let run = |w: &'static NemoChonkWeights, g: Arc<dyn Gather>, score: bool| {
        let mut f = Forward::with_gather(&cfg, w, 1, window, MAX_ROWS, g).unwrap();
        readout(&mut f, &job, score);
        f
    };
    if role == "one" {
        run(hold(&Share::whole(&cfg)), Arc::new(OneRank::new(&cfg)), true);
        return;
    }
    let rank: usize = role.parse().unwrap();
    let peer = std::env::var("REXL3_NCK_TP_PEER").unwrap();
    // the whole readout runs inside the boot's load step, so its deadline covers it
    let (s, long) = (Duration::from_secs(120), Duration::from_secs(7200));
    let t = lockstep::TpTimeouts { connect: long, ready: long, peer: long, write: s, barrier: long, ..Default::default() };
    crate::families::nemotron_h_omni::tp_boot::default_nccl_channels();
    let transport = std::env::var("REXL3_TP_TRANSPORT").unwrap_or_default();
    let facts = Facts { spec: "none".into(), graphs: "off".into(), transport, cache: "off".into(), slots: "1".into() };
    let gate: BootGate =
        BootGate::new(pack_identity(&pack.ck.root).unwrap(), 0, 1, 1, window as u64, MAX_ROWS as u32, facts).at(rank, 2);
    let topo = TpTopology { rank, ranks: 2 };
    let make = |comm: Arc<dyn TpComm>| {
        let w = hold(&Share::of(&cfg, rank, 2).unwrap());
        let arms = Arc::new(Arms::new(comm, &cfg, MAX_ROWS, w.head.n * 2)?);
        Ok(Rank::new(NemoChonkBackend::new(run(w, arms, rank == 0), None, 1).unwrap()))
    };
    if rank == 0 {
        let links = lockstep::accept_group(&lockstep::listen(&peer).unwrap(), &gate, &t).unwrap();
        let lead = lockstep::boot_leader_group(links, &gate, &t, |rv| tp_boot::make_comm(topo, rv), make).unwrap();
        drop(Group::new(lead));
    } else {
        let link = lockstep::connect_leader_as(rank, &peer, t.connect, t.write).unwrap();
        let (r, link) = lockstep::boot_follower(link, &gate, &t, |rv| tp_boot::make_comm(topo, rv), |_, c| make(c)).unwrap();
        assert!(matches!(run_follower(r, link, FollowerConfig::new(t)).unwrap(), FollowerExit::Shutdown(_)));
    }
}
