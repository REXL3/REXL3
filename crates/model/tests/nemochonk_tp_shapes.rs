//! Two-rank column slices of NemoChonk-Flash's split linears against the whole matrix, byte for byte, on one device.
//!
//! `shard::slice_keeps_plan` asks whether a slice run as a layer of its own keeps the whole matrix's K reduction. Four of the
//! family's nine split shapes do not, so the family runs EVERY slice with the parent's plan (`gb_cuda::exl3_split::PlannedExl3`).
//! These tests hold both facts on the kernels the family's forward calls: the decode path (1 to 128 rows) and the large-row
//! path (`forward_big`), BF16 in, with f32 out (the strict check) and BF16 out (what the forward reads). The slice run with
//! its own plan is the negative control: exact exactly where the host proof says so.
//!
//!     cargo test --release -p gb-model --test nemochonk_tp_shapes -- --test-threads=1 --nocapture
//!
//! `NEMOCHONK_FLASH_PACK_GPU` names a pack (a truncated one will do) for the real-weight cells.
#![cfg(not(gb_no_cuda))]

use gb_cuda::exl3_linear::{Dtype, Exl3Weights};
use gb_cuda::exl3_split::PlannedExl3;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_model::shard::{self, synthetic::HostLayer, MatrixSpec, TILE};

const RANKS: usize = 2;
const DECODE_ROWS: [usize; 4] = [1, 5, 33, 128];
const BIG_ROWS: [usize; 3] = [129, 1000, 4096];

/// (role, K, N, the slice keeps the plan on its own)
const SPLIT: [(&str, usize, usize, bool); 9] = [
    ("gdp wq", 5632, 5120, true),
    ("gdp wk", 5632, 15360, false),
    ("gdp wv", 5632, 7680, false),
    ("gdp wo_gate", 5632, 2560, true),
    ("dsa wq", 5632, 8192, false),
    ("dense w1", 5632, 22528, true),
    ("dense w2", 22528, 5632, false),
    ("shared w2", 7168, 5632, true),
    ("head", 5632, 262144, true),
];

/// Deterministic BF16 rows with magnitudes over several binades.
fn rows_bf16(n: usize, seed: u64) -> Vec<u16> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let sign = ((s >> 63) as u16) << 15;
            let exp = 121 + ((s >> 40) % 8) as u16; // 2^-6 .. 2^1
            sign | exp << 7 | ((s >> 20) as u16 & 0x7f)
        })
        .collect()
}

enum Path {
    Decode,
    Big,
}

type Bytes = Vec<u8>;

fn whole_run(w: &Exl3Weights, x: &DevBuf, m: usize, p: &Path, out: Dtype, st: &Stream) -> Bytes {
    let mut y = DevBuf::zeroed(m * w.n * out.size()).unwrap();
    match p {
        Path::Decode => {
            let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(256)).unwrap();
            w.forward(x, &mut y, m, Dtype::BF16, out, &mut ws, st).unwrap();
        }
        Path::Big => {
            let mut ws = DevBuf::zeroed(w.big_workspace_bytes(m).max(256)).unwrap();
            w.forward_big(x, &mut y, m, Dtype::BF16, out, &mut ws, st).unwrap();
        }
    }
    st.sync().unwrap();
    y.to_vec().unwrap()
}

fn part_run(w: &PlannedExl3, x: &DevBuf, m: usize, p: &Path, out: Dtype, st: &Stream) -> Bytes {
    let mut y = DevBuf::zeroed(m * w.w.n * out.size()).unwrap();
    match p {
        Path::Decode => {
            let mut ws = DevBuf::zeroed(w.workspace_bytes(m).max(256)).unwrap();
            w.forward(x, &mut y, m, Dtype::BF16, out, &mut ws, st).unwrap();
        }
        Path::Big => {
            let mut ws = DevBuf::zeroed(w.big_workspace_bytes(m).max(256)).unwrap();
            w.forward_big(x, &mut y, m, Dtype::BF16, out, &mut ws, st).unwrap();
        }
    }
    st.sync().unwrap();
    y.to_vec().unwrap()
}

/// Values of `part` that differ from columns `[lo, hi)` of `whole`.
fn differing(whole: &[u8], part: &[u8], m: usize, n: usize, lo: usize, hi: usize, size: usize) -> usize {
    let width = (hi - lo) * size;
    assert_eq!((whole.len(), part.len()), (m * n * size, m * width));
    (0..m)
        .map(|r| {
            let a = &whole[(r * n + lo) * size..(r * n + hi) * size];
            let b = &part[r * width..(r + 1) * width];
            a.chunks_exact(size).zip(b.chunks_exact(size)).filter(|(a, b)| a != b).count()
        })
        .sum()
}

/// Every cell of one matrix. Returns the table row; panics where a cell is not what the proof says.
fn check(role: &str, w: &Exl3Weights, big: bool, st: &Stream) -> String {
    let (k, n) = (w.k, w.n);
    let keeps = shard::slice_keeps_plan(k, n, RANKS);
    let parts: Vec<(usize, usize, PlannedExl3)> = (0..RANKS)
        .map(|r| {
            let (lo, hi) = shard::column_range(n, r, RANKS);
            (lo, hi, w.select_strips_planned(&[(lo / TILE, hi / TILE)]).unwrap())
        })
        .collect();
    let (mut total, mut own_bad, mut own_total) = (0usize, 0usize, 0usize);
    let mut cells: Vec<(Path, usize)> = DECODE_ROWS.iter().map(|&m| (Path::Decode, m)).collect();
    if big {
        cells.extend(BIG_ROWS.iter().map(|&m| (Path::Big, m)));
    }
    for (path, m) in &cells {
        let m = *m;
        let x = DevBuf::from_slice(&rows_bf16(m * k, 0x5eed ^ (m * k) as u64)).unwrap();
        for out in [Dtype::F32, Dtype::BF16] {
            let want = whole_run(w, &x, m, path, out, st);
            assert!(want.iter().any(|&b| b != 0), "{role}: the whole matrix gave zeros");
            for (r, (lo, hi, p)) in parts.iter().enumerate() {
                let got = part_run(p, &x, m, path, out, st);
                let bad = differing(&want, &got, m, n, *lo, *hi, out.size());
                assert_eq!(bad, 0, "{role} {k} x {n} at {} bits, rank {r}, {m} rows, {out:?}: parent's plan", w.bits);
                total += m * (hi - lo);
                if matches!(out, Dtype::F32) {
                    let own = whole_run(&p.w, &x, m, path, out, st);
                    own_bad += differing(&want, &own, m, n, *lo, *hi, 4);
                    own_total += m * (hi - lo);
                }
            }
        }
    }
    assert_eq!(own_bad == 0, keeps, "{role} {k} x {n}: {own_bad} of {own_total} differ with the slice's own plan");
    let plan = |n: usize| shard::decode_plan(k, n);
    let (a, b) = shard::column_range(n, 0, RANKS);
    format!(
        "| {role} | {k} x {n} | {} | {:?} | {:?} | {} | {own_bad} of {own_total} | 0 of {total} |",
        w.bits,
        plan(n),
        plan(b - a),
        if keeps { "keeps" } else { "MOVES" }
    )
}

const HEAD: &str = "| linear | K x N | bits | whole plan | slice plan | host proof | own plan: values differing (f32) | parent's plan: values differing (f32 + BF16) |\n|---|---|---|---|---|---|---|---|";

#[test]
fn the_host_proof_of_the_split_shapes() {
    let specs: Vec<MatrixSpec> = SPLIT.iter().map(|&(r, k, n, _)| MatrixSpec::new(r, r, k, n, 0)).collect();
    for (p, &(role, _, _, keeps)) in shard::proof_table(&specs, &[RANKS]).iter().zip(&SPLIT) {
        assert_eq!(p.is_exact(), keeps, "{role}: {p:?}");
        // the slices are whole tiles and equal halves: a rank's heads are one contiguous range
        assert_eq!(p.slices.iter().map(|s| s.0).collect::<Vec<_>>(), vec![p.matrix.n / 2; 2], "{role}");
    }
}

fn synthetic(filter: impl Fn(&str) -> bool, big: bool) {
    if !device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let st = Stream::new().unwrap();
    println!("{HEAD}");
    for (role, k, n, _) in SPLIT.into_iter().filter(|s| filter(s.0)) {
        for bits in [5usize, 6, 8] {
            let w = HostLayer::random(k, n, bits, (k * 31 + n + bits) as u64).upload().unwrap();
            println!("{}", check(role, &w, big, &st));
        }
    }
}

#[test]
fn slices_with_the_parents_plan_are_the_whole_matrixs_columns() {
    synthetic(|r| r != "head", true);
}

#[test]
fn head_slices_with_the_parents_plan_are_the_whole_heads_columns() {
    // the forward runs the head on at most 128 rows: the decode path only
    synthetic(|r| r == "head", false);
}

#[test]
fn real_slices_with_the_parents_plan_are_the_whole_matrixs_columns() {
    let Some(dir) = std::env::var_os("NEMOCHONK_FLASH_PACK_GPU") else {
        eprintln!("not run: NEMOCHONK_FLASH_PACK_GPU is not set");
        return;
    };
    let ck = gb_exl3::checkpoint::scan(std::path::Path::new(&dir), true).unwrap();
    let st = Stream::new().unwrap();
    println!("{HEAD}");
    let named = [
        ("gdp wq", "layers.0.attention.wq"),
        ("gdp wk", "layers.0.attention.wk"),
        ("gdp wv", "layers.0.attention.wv"),
        ("gdp wo_gate", "layers.0.attention.wo_gate"),
        ("dsa wq", "layers.5.attention.wq"),
        ("dense w1", "layers.1.ffn.ffn.w1"),
        ("dense w2", "layers.1.ffn.ffn.w2"),
        ("shared w2", "layers.7.shared_experts.w2"),
        ("head", "output"),
    ];
    for (role, name) in named {
        let w = Exl3Weights::from_loaded(&ck.load_group(name).unwrap_or_else(|e| panic!("{name}: {e}"))).unwrap();
        let (_, k, n, _) = SPLIT.into_iter().find(|s| s.0 == role).unwrap();
        assert_eq!((w.k, w.n), (k, n), "{name}");
        println!("{} {name}", check(role, &w, role != "head", &st));
    }
}
