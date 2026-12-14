//! Per-kernel GPU timing and bit-identity digests of the Inkling-2 custom ops (`csrc/inkling2_loop.cu`).
//!
//! Each case runs on seeded synthetic data (the real shapes: hidden 2304, 24 query / 8 KV heads of 128, rel extent 1024, router 128
//! experts of top 8, message rank 64) and prints one line per op:
//!
//!     PERF <op> rows=<r> ctx=<c> median_us=<t> digest=<fnv1a-64 of the output bytes>
//!
//! The digest is the contract: a change to the kernels must keep every digest (the bits of every output) identical to the digests the
//! pre-change kernels printed. Timing is the median of `ITERS` CUDA-event-timed launches after a warm-up.
//!
//!     cargo test -p gb-cuda --release --test inkling2_attn_perf -- --ignored --test-threads=1 --nocapture
//!
//! Ignored so the normal gate skips it (it needs a device and takes seconds).
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::ffi::c_void;
use gb_cuda::inkling2_loop::{self as k, AttnIo, AttnShape, KvFmt};
use gb_cuda::{device_available, DevBuf, Stream};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: skipping");
            return;
        }
    };
}

const ITERS: usize = 5;
const HIDDEN: usize = 2304;
const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const EXTENT: usize = 1024;

mod ev {
    use core::ffi::c_void;
    extern "C" {
        pub fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> i32;
        pub fn cudaEventSynchronize(e: *mut c_void) -> i32;
        pub fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> i32;
        pub fn cudaEventDestroy(e: *mut c_void) -> i32;
    }
}

struct Ev(*mut c_void);

impl Ev {
    fn new() -> Self {
        let mut e = core::ptr::null_mut();
        assert_eq!(unsafe { ev::cudaEventCreateWithFlags(&mut e, 0) }, 0);
        Ev(e)
    }
    fn record(&self, st: &Stream) {
        assert_eq!(unsafe { ev::cudaEventRecord(self.0, st.raw()) }, 0);
    }
}

impl Drop for Ev {
    fn drop(&mut self) {
        unsafe {
            ev::cudaEventDestroy(self.0);
        }
    }
}

/// Median microseconds of `ITERS` timed runs of `f` (one warm-up run first). `f` enqueues work on `st`.
fn time_us(st: &Stream, mut f: impl FnMut()) -> f64 {
    f();
    st.sync().unwrap();
    let mut samples = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let a = Ev::new();
        let b = Ev::new();
        a.record(st);
        f();
        b.record(st);
        assert_eq!(unsafe { ev::cudaEventSynchronize(b.0) }, 0);
        let mut ms = 0f32;
        assert_eq!(unsafe { ev::cudaEventElapsedTime(&mut ms, a.0, b.0) }, 0);
        samples.push(ms as f64 * 1000.0);
    }
    samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
    samples[ITERS / 2]
}

fn fnv_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn digest_u16(v: &[u16]) -> u64 {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    fnv_bytes(&bytes)
}

fn digest_f32(v: &[f32]) -> u64 {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    fnv_bytes(&bytes)
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| (((self.next() * scale).to_bits()) >> 16) as u16).collect()
    }
    fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn report(op: &str, rows: usize, ctx: usize, us: f64, digest: u64) {
    println!("PERF {op} rows={rows} ctx={ctx} median_us={us:.1} digest={digest:016x}");
}

/// Attention at (rows, ctx): prefill (rows consecutive tokens ending at ctx - 1) or decode (one row at ctx - 1). A prefill runs the scan
/// (`attn_prefill`) or, with `prompt`, the prompt rows' kernel (`attn_prompt`: the tensor-core flash kernel on this bf16 cache); its
/// line also gives the attention TFLOP/s (4 x 128 flops per (row, head, visible key)).
fn attn_case(st: &Stream, prefill: bool, rows: usize, ctx: usize, window: usize, prompt: bool) {
    let mut rng = Lcg(0x5eed ^ (ctx as u64) ^ ((rows as u64) << 20) ^ (window as u64));
    let max_pages = ctx.div_ceil(256);
    let pool = max_pages * 256 * KV_HEADS * 128;
    let k_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let v_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let table: Vec<i32> = (0..max_pages as i32).collect();
    let block_table = DevBuf::from_slice(&table).unwrap();
    let rows_n = if prefill { rows } else { 1 };
    let pos: Vec<i32> = (0..rows_n).map(|r| (ctx - rows_n + r) as i32).collect();
    let pos_b = DevBuf::from_slice(&pos).unwrap();
    let q = DevBuf::from_slice(&rng.bf16s(rows_n * HEADS * 128, 0.5)).unwrap();
    let rel = DevBuf::from_slice(&rng.bf16s(rows_n * HEADS * 16, 0.5)).unwrap();
    let sink = DevBuf::from_slice(&rng.bf16s(rows_n * HEADS, 0.5)).unwrap();
    let gate = DevBuf::from_slice(&rng.bf16s(rows_n * HEADS * 128, 1.0)).unwrap();
    let rel_proj = DevBuf::from_slice(&rng.bf16s(16 * EXTENT, 0.1)).unwrap();
    let mut part = DevBuf::alloc(k::attn_prompt_scratch_bytes(rows_n, HEADS, EXTENT)).unwrap();
    let mut out = DevBuf::alloc(rows_n * HEADS * 128 * 2).unwrap();
    let shape = AttnShape {
        rows: rows_n,
        heads: HEADS,
        kv_heads: KV_HEADS,
        window,
        kv_fmt: KvFmt::Bf16,
        max_pages,
        extent: EXTENT,
        scale: 128f32.powf(-0.5),
    };
    let io = AttnIo {
        q: &q,
        rel: &rel,
        sink: &sink,
        gate: &gate,
        pos: &pos_b,
        block_table: &block_table,
        k_cache: &k_cache,
        v_cache: &v_cache,
        rel_proj: &rel_proj,
    };
    let us = if prefill && prompt {
        time_us(st, || k::attn_prompt(&io, 0, &shape, &mut part, &mut out, st).unwrap())
    } else if prefill {
        time_us(st, || k::attn_prefill(&io, 0, &shape, &mut part, &mut out, st).unwrap())
    } else {
        let slots = DevBuf::from_slice(&[0i32]).unwrap();
        time_us(st, || k::attn_decode(&io, &slots, &shape, &mut part, &mut out, st).unwrap())
    };
    st.sync().unwrap();
    let mut o = vec![0u16; rows_n * HEADS * 128];
    out.download(&mut o).unwrap();
    let name = match (prefill, prompt, window > 0) {
        (false, _, _) => "attn_decode",
        (true, false, false) => "attn_prefill",
        (true, false, true) => "attn_prefill_swa",
        (true, true, false) => "attn_prompt",
        (true, true, true) => "attn_prompt_swa",
    };
    report(name, rows_n, ctx, us, digest_u16(&o));
    if prefill {
        let keys: usize = pos
            .iter()
            .map(|&p| {
                let p = p as usize;
                if window > 0 {
                    (p + 1).min(window)
                } else {
                    p + 1
                }
            })
            .sum();
        let tflops = 4.0 * 128.0 * HEADS as f64 * keys as f64 / (us * 1e-6) / 1e12;
        println!("PERF {name} rows={rows_n} ctx={ctx} attention_tflops={tflops:.2}");
    }
}

#[test]
#[ignore]
fn perf_attention() {
    gpu!();
    let st = Stream::new().unwrap();
    for &ctx in &[512usize, 2048, 8192] {
        attn_case(&st, false, 1, ctx, 0, false);
    }
    for &ctx in &[512usize, 2048, 8192] {
        for &rows in &[128usize, 512] {
            attn_case(&st, true, rows, ctx, 0, false);
            attn_case(&st, true, rows, ctx, 0, true);
        }
    }
    attn_case(&st, true, 512, 8192, 1024, false);
    attn_case(&st, true, 512, 8192, 1024, true);
    // the prompt kernel at long context (the scan takes seconds per call here)
    attn_case(&st, true, 512, 32768, 0, true);
    attn_case(&st, true, 512, 65536, 0, true);
    attn_case(&st, true, 512, 32768, 1024, true);
}

#[test]
#[ignore]
fn perf_dense_and_norms() {
    gpu!();
    let st = Stream::new().unwrap();
    for &rows in &[1usize, 128, 512] {
        let mut rng = Lcg(0xbeef ^ rows as u64);
        let x = DevBuf::from_slice(&rng.bf16s(rows * HIDDEN, 1.0)).unwrap();
        let w = DevBuf::from_slice(&rng.bf16s(3072 * HIDDEN, 0.05)).unwrap();
        let b = DevBuf::from_slice(&rng.bf16s(3072, 0.1)).unwrap();
        let mut y = DevBuf::alloc(rows * 3072 * 2).unwrap();
        let us = time_us(&st, || k::bf16_linear(&x, &w, Some(&b), &mut y, rows, HIDDEN, 3072, &st).unwrap());
        st.sync().unwrap();
        let mut o = vec![0u16; rows * 3072];
        y.download(&mut o).unwrap();
        report("bf16_linear", rows, 0, us, digest_u16(&o));
    }
    for &rows in &[1usize, 128, 512] {
        let mut rng = Lcg(0xcafe ^ rows as u64);
        let h = DevBuf::from_slice(&rng.f32s(rows * HIDDEN, 1.0)).unwrap();
        let msg = DevBuf::from_slice(&rng.f32s(rows * HIDDEN, 1.0)).unwrap();
        let down = DevBuf::from_slice(&rng.bf16s(64 * 2 * HIDDEN, 0.05)).unwrap();
        let fg = DevBuf::from_slice(&rng.bf16s(HIDDEN * 64, 0.05)).unwrap();
        let gn = DevBuf::from_slice(&rng.bf16s(HIDDEN * 64, 0.05)).unwrap();
        let mut out = DevBuf::alloc(rows * HIDDEN * 4).unwrap();
        let us = time_us(&st, || k::message_gate(&h, &msg, &down, &fg, &gn, &mut out, rows, HIDDEN, 64, 1e-6f32, &st).unwrap());
        st.sync().unwrap();
        let mut o = vec![0f32; rows * HIDDEN];
        out.download(&mut o).unwrap();
        report("message_gate", rows, 0, us, digest_f32(&o));
    }
    for &rows in &[1usize, 512] {
        let mut rng = Lcg(0xabba ^ rows as u64);
        let kb = 4usize;
        let slots = 8usize;
        let nq = 4usize;
        let blocks = DevBuf::from_slice(&rng.bf16s(rows * slots * HIDDEN, 1.0)).unwrap();
        let partial = DevBuf::from_slice(&rng.f32s(rows * HIDDEN, 1.0)).unwrap();
        let query = DevBuf::from_slice(&rng.f32s(nq * HIDDEN, 1.0)).unwrap();
        let mut out = DevBuf::alloc(nq * rows * HIDDEN * 4).unwrap();
        let us = time_us(&st, || {
            k::block_attn_res(Some(&blocks), &partial, &query, &mut out, rows, kb, nq, slots, HIDDEN, &st).unwrap()
        });
        st.sync().unwrap();
        let mut o = vec![0f32; nq * rows * HIDDEN];
        out.download(&mut o).unwrap();
        report("block_attn_res", rows, 0, us, digest_f32(&o));
    }
    for &(rows, t) in &[(1usize, 1usize), (512, 1), (1, 512)] {
        let mut rng = Lcg(0x5c0 ^ (rows * 31 + t) as u64);
        let x = DevBuf::from_slice(&rng.bf16s(rows * t * HIDDEN, 1.0)).unwrap();
        let w = DevBuf::from_slice(&rng.bf16s(HIDDEN * 4, 0.3)).unwrap();
        let state0 = rng.bf16s(rows * 3 * HIDDEN, 1.0);
        let mut state = DevBuf::from_slice(&state0).unwrap();
        let mut out = DevBuf::alloc(rows * t * HIDDEN * 2).unwrap();
        let n_seq = rows;
        let us = time_us(&st, || k::sconv_static(&x, &w, &mut state, &mut out, n_seq, t, HIDDEN, &st).unwrap());
        st.sync().unwrap();
        let mut o = vec![0u16; rows * t * HIDDEN];
        out.download(&mut o).unwrap();
        report("sconv_static", rows, t, us, digest_u16(&o));
    }
    for &(rows, t) in &[(1usize, 1usize), (512, 1), (1, 512)] {
        let mut rng = Lcg(0xd1c ^ (rows * 31 + t) as u64);
        let x = DevBuf::from_slice(&rng.bf16s(rows * t * HIDDEN, 1.0)).unwrap();
        let dynw = DevBuf::from_slice(&rng.bf16s(rows * t * HEADS * 4, 0.3)).unwrap();
        let w = DevBuf::from_slice(&rng.bf16s(4 * HIDDEN, 0.3)).unwrap();
        let mut state = DevBuf::from_slice(&rng.bf16s(rows * 3 * HIDDEN, 1.0)).unwrap();
        let mut out = DevBuf::alloc(rows * t * HIDDEN * 2).unwrap();
        let us = time_us(&st, || k::sconv_dynamic(&x, &dynw, &w, &mut state, &mut out, rows, t, HIDDEN, HEADS, &st).unwrap());
        st.sync().unwrap();
        let mut o = vec![0u16; rows * t * HIDDEN];
        out.download(&mut o).unwrap();
        report("sconv_dynamic", rows, t, us, digest_u16(&o));
    }
    for &rows in &[1usize, 512] {
        let mut rng = Lcg(0x7007 ^ rows as u64);
        let x = DevBuf::from_slice(&rng.bf16s(rows * HIDDEN, 1.0)).unwrap();
        let gw = DevBuf::from_slice(&rng.bf16s(128 * HIDDEN, 0.05)).unwrap();
        let bias = DevBuf::from_slice(&rng.f32s(128, 0.1)).unwrap();
        let mut idx = DevBuf::alloc(rows * 8 * 4).unwrap();
        let mut wts = DevBuf::alloc(rows * 8 * 4).unwrap();
        let mut logits = DevBuf::alloc(rows * 128 * 4).unwrap();
        let us = time_us(&st, || {
            k::route_topk8(&x, &gw, &bias, &mut idx, &mut wts, Some(&mut logits), rows, HIDDEN, 128, 8.0, &st).unwrap()
        });
        st.sync().unwrap();
        let mut oi = vec![0i32; rows * 8];
        let mut ow = vec![0f32; rows * 8];
        let mut ol = vec![0f32; rows * 128];
        idx.download(&mut oi).unwrap();
        wts.download(&mut ow).unwrap();
        logits.download(&mut ol).unwrap();
        let dig = digest_f32(&ow)
            ^ digest_f32(&ol).rotate_left(7)
            ^ fnv_bytes(&oi.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        report("route_topk8", rows, 0, us, dig);
    }
}

/// Decode-entry attention at depth (the full-attention applications of a decode step or a verify window): `rows` consecutive rows
/// ending at ctx - 1 of one slot, every key visible. Prints the time and the K/V bytes a call reads over its time (each (row, kv head)
/// reads its keys; rows of one call share keys, so the effective rate counts the keys once).
fn decode_depth_case(st: &Stream, rows: usize, ctx: usize) {
    let mut rng = Lcg(0xdeca ^ (ctx as u64) ^ ((rows as u64) << 24));
    let max_pages = ctx.div_ceil(256);
    let pool = max_pages * 256 * KV_HEADS * 128;
    let k_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let v_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let table: Vec<i32> = (0..max_pages as i32).collect();
    let block_table = DevBuf::from_slice(&table).unwrap();
    let pos: Vec<i32> = (0..rows).map(|r| (ctx - rows + r) as i32).collect();
    let pos_b = DevBuf::from_slice(&pos).unwrap();
    let q = DevBuf::from_slice(&rng.bf16s(rows * HEADS * 128, 0.5)).unwrap();
    let rel = DevBuf::from_slice(&rng.bf16s(rows * HEADS * 16, 0.5)).unwrap();
    let sink = DevBuf::from_slice(&rng.bf16s(rows * HEADS, 0.5)).unwrap();
    let gate = DevBuf::from_slice(&rng.bf16s(rows * HEADS * 128, 1.0)).unwrap();
    let rel_proj = DevBuf::from_slice(&rng.bf16s(16 * EXTENT, 0.1)).unwrap();
    let mut part = DevBuf::alloc(k::attn_prompt_scratch_bytes(rows, HEADS, EXTENT)).unwrap();
    let mut out = DevBuf::alloc(rows * HEADS * 128 * 2).unwrap();
    let shape = AttnShape {
        rows,
        heads: HEADS,
        kv_heads: KV_HEADS,
        window: 0,
        kv_fmt: KvFmt::Bf16,
        max_pages,
        extent: EXTENT,
        scale: 128f32.powf(-0.5),
    };
    let io = AttnIo {
        q: &q,
        rel: &rel,
        sink: &sink,
        gate: &gate,
        pos: &pos_b,
        block_table: &block_table,
        k_cache: &k_cache,
        v_cache: &v_cache,
        rel_proj: &rel_proj,
    };
    let slots = DevBuf::from_slice(&vec![0i32; rows]).unwrap();
    let us = time_us(st, || k::attn_decode(&io, &slots, &shape, &mut part, &mut out, st).unwrap());
    st.sync().unwrap();
    let mut o = vec![0u16; rows * HEADS * 128];
    out.download(&mut o).unwrap();
    report("attn_decode_depth", rows, ctx, us, digest_u16(&o));
    let gbs = (ctx * KV_HEADS * 128 * 2 * 2) as f64 / (us * 1e-6) / 1e9;
    println!("PERF attn_decode_depth rows={rows} ctx={ctx} kv_once_GBps={gbs:.0}");
}

#[test]
#[ignore]
fn perf_decode_attention_at_depth() {
    gpu!();
    let st = Stream::new().unwrap();
    for &ctx in &[8192usize, 32768, 131072, 262144] {
        for &rows in &[1usize, 2, 4, 8] {
            decode_depth_case(&st, rows, ctx);
        }
    }
}

/// The shared-KV decode attention (`attn_decode_ds`) beside the split pair (`attn_decode`), bf16 cache: `rows` consecutive rows ending
/// at ctx - 1 of one slot, full attention (window 0) or sliding (window 1024). Prints both times, the largest |new - old| over the
/// outputs (both are the formula; they sum in other orders), and whether every row of the call equals its one-row call bit for bit.
/// Env REXL3_DS_SPLITS (comma list, default 64,128,256,512) and REXL3_DS_CTAS (0 = three per SM).
fn ds_case(st: &Stream, rows: usize, ctx: usize, window: usize, splits: &[usize], ctas: usize) {
    let mut rng = Lcg(0xd5d5 ^ (ctx as u64) ^ ((rows as u64) << 24) ^ ((window as u64) << 40));
    let max_pages = ctx.div_ceil(256);
    let pool = max_pages * 256 * KV_HEADS * 128;
    let k_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let v_cache = DevBuf::from_slice(&rng.bf16s(pool, 1.0)).unwrap();
    let table: Vec<i32> = (0..max_pages as i32).collect();
    let block_table = DevBuf::from_slice(&table).unwrap();
    let pos: Vec<i32> = (0..rows).map(|r| (ctx - rows + r) as i32).collect();
    let pos_b = DevBuf::from_slice(&pos).unwrap();
    let qv = rng.bf16s(rows * HEADS * 128, 0.5);
    let relv = rng.bf16s(rows * HEADS * 16, 0.5);
    let sinkv = rng.bf16s(rows * HEADS, 0.5);
    let gatev = rng.bf16s(rows * HEADS * 128, 1.0);
    let q = DevBuf::from_slice(&qv).unwrap();
    let rel = DevBuf::from_slice(&relv).unwrap();
    let sink = DevBuf::from_slice(&sinkv).unwrap();
    let gate = DevBuf::from_slice(&gatev).unwrap();
    let rel_proj = DevBuf::from_slice(&rng.bf16s(16 * EXTENT, 0.1)).unwrap();
    let ds_max = splits.iter().map(|&s| k::attn_ds_bytes(rows, HEADS, max_pages, s)).max().unwrap();
    let mut part = DevBuf::alloc(k::attn_prompt_scratch_bytes(rows, HEADS, EXTENT).max(ds_max)).unwrap();
    let mut out = DevBuf::alloc(rows * HEADS * 128 * 2).unwrap();
    let shape = AttnShape {
        rows,
        heads: HEADS,
        kv_heads: KV_HEADS,
        window,
        kv_fmt: KvFmt::Bf16,
        max_pages,
        extent: EXTENT,
        scale: 128f32.powf(-0.5),
    };
    let io = AttnIo {
        q: &q,
        rel: &rel,
        sink: &sink,
        gate: &gate,
        pos: &pos_b,
        block_table: &block_table,
        k_cache: &k_cache,
        v_cache: &v_cache,
        rel_proj: &rel_proj,
    };
    let slots = DevBuf::from_slice(&vec![0i32; rows]).unwrap();
    let us_old = time_us(st, || k::attn_decode(&io, &slots, &shape, &mut part, &mut out, st).unwrap());
    st.sync().unwrap();
    let mut o_old = vec![0u16; rows * HEADS * 128];
    out.download(&mut o_old).unwrap();
    let f = |u: u16| f32::from_bits((u as u32) << 16);
    for &sk in splits {
        let us = time_us(st, || k::attn_decode_ds(&io, &slots, &shape, sk, ctas, &mut part, &mut out, st).unwrap());
        st.sync().unwrap();
        let mut o = vec![0u16; rows * HEADS * 128];
        out.download(&mut o).unwrap();
        let maxd = o.iter().zip(&o_old).map(|(a, b)| (f(*a) - f(*b)).abs()).fold(0f32, f32::max);
        // row invariance: each row alone (its own q/rel/sink/gate, its position) == its row of the call
        let mut inv = true;
        if rows > 1 {
            let one = AttnShape { rows: 1, ..shape };
            for r in 0..rows {
                let q1 = DevBuf::from_slice(&qv[r * HEADS * 128..(r + 1) * HEADS * 128]).unwrap();
                let rel1 = DevBuf::from_slice(&relv[r * HEADS * 16..(r + 1) * HEADS * 16]).unwrap();
                let s1 = DevBuf::from_slice(&sinkv[r * HEADS..(r + 1) * HEADS]).unwrap();
                let g1 = DevBuf::from_slice(&gatev[r * HEADS * 128..(r + 1) * HEADS * 128]).unwrap();
                let p1 = DevBuf::from_slice(&pos[r..r + 1]).unwrap();
                let io1 = AttnIo { q: &q1, rel: &rel1, sink: &s1, gate: &g1, pos: &p1, ..io };
                let sl1 = DevBuf::from_slice(&[0i32]).unwrap();
                let mut o1 = DevBuf::alloc(HEADS * 128 * 2).unwrap();
                k::attn_decode_ds(&io1, &sl1, &one, sk, ctas, &mut part, &mut o1, st).unwrap();
                st.sync().unwrap();
                let mut w = vec![0u16; HEADS * 128];
                o1.download(&mut w).unwrap();
                inv &= w[..] == o[r * HEADS * 128..(r + 1) * HEADS * 128];
            }
        }
        println!(
            "PERF attn_ds rows={rows} ctx={ctx} window={window} split={sk} old_us={us_old:.1} new_us={us:.1} speedup={:.2} max_abs_diff={maxd:.2e} rows_invariant={inv} digest={:016x}",
            us_old / us,
            digest_u16(&o)
        );
    }
}

#[test]
#[ignore]
fn perf_decode_attention_shared_kv() {
    gpu!();
    let st = Stream::new().unwrap();
    let splits: Vec<usize> = std::env::var("REXL3_DS_SPLITS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![64, 128, 256, 512]);
    let ctas: usize = std::env::var("REXL3_DS_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let ctxs: Vec<usize> = std::env::var("REXL3_DS_CTX")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![100, 2425, 32768, 262144]);
    for &ctx in &ctxs {
        for &window in &[0usize, 1024] {
            if window > 0 && ctx < 1024 {
                continue;
            }
            for &rows in &[1usize, 2, 4, 8] {
                ds_case(&st, rows, ctx, window, &splits, ctas);
            }
        }
    }
}
