//! GPU-vs-CPU differential + chunk-invariance tests for the LFM3 FlashAttention-2 prefill kernel
//! (`gqa_attn_prefill_mma_k` / `gb_lfm3_gqa_attn_prefill_mma`). `lfm3_exact.rs` covers the pure-Rust mirror; this
//! file exercises the real CUDA kernel on a device and compares it to the mirror and across chunk splits (paged full
//! attention and the sliding-window ring + chunk mode).
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use gb_cuda::exl3_linear::{
    prefill_ffn_scratch_bytes, prefill_fp8_ffn_scratch_bytes, prefill_fp8_ok, prefill_fp8_qkv_scratch_bytes,
    prefill_fp8_scratch_bytes, prefill_qkv_scratch_bytes, prefill_scratch_bytes, Dtype, Exl3Weights,
};
use gb_cuda::lfm3_ops::{attn_head_gate, cpu::*, gqa_attn_prefill_mma, rmsnorm_add_norm, RMS_EPS};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::{Bits, Codebook};

const HEADS: usize = 16;
const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 128;
const PAGE_TOKENS: usize = 256;
const RING_TOKENS: usize = 512;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.f32())).collect()
    }
    fn next(&mut self) -> u64 {
        self.next_u64()
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
}

fn up16(v: &[u16]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

fn max_abs_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (bf16_to_f32(x) - bf16_to_f32(y)).abs()).fold(0f32, f32::max)
}

#[test]
fn gqa_prefill_mma_gpu_matches_mirror_and_is_chunk_invariant() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let max_pages = 256usize;

    // 1) GPU vs CPU mirror, paged full attention with a permuted block table (all 384 rows).
    {
        let total = 384usize;
        let n_pages = total.div_ceil(PAGE_TOKENS);
        let mut rng = Rng::new(0x1357_9bdf_2468_ace0);
        let q = rng.bf16s(total * HEADS * HEAD_DIM);
        let k_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
        let v_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
        let perm: Vec<i32> = (0..n_pages).map(|p| ((p * 5 + 3) % n_pages) as i32).collect();
        let mut bt = vec![-1i32; max_pages];
        for (p, &ph) in perm.iter().enumerate() {
            bt[p] = ph;
        }
        let mut k_cache = vec![0u16; n_pages * PAGE_TOKENS * KV_HEADS * HEAD_DIM];
        let mut v_cache = vec![0u16; n_pages * PAGE_TOKENS * KV_HEADS * HEAD_DIM];
        for tok in 0..total {
            let p = tok / PAGE_TOKENS;
            let dst = (perm[p] as usize * PAGE_TOKENS + tok % PAGE_TOKENS) * KV_HEADS * HEAD_DIM;
            let src = tok * KV_HEADS * HEAD_DIM;
            k_cache[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&k_all[src..src + KV_HEADS * HEAD_DIM]);
            v_cache[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&v_all[src..src + KV_HEADS * HEAD_DIM]);
        }
        let dq = up16(&q);
        let dk = up16(&k_cache);
        let dv = up16(&v_cache);
        let dbt = DevBuf::from_slice(&bt).unwrap();
        let mut dout = DevBuf::zeroed(total * HEADS * HEAD_DIM * 2).unwrap();
        gqa_attn_prefill_mma(
            &dq,
            &dk,
            &dv,
            None,
            None,
            Some(&dbt),
            &mut dout,
            0,
            0,
            total,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            0,
            max_pages,
            1,
            false,
            scale,
            &st,
        )
        .unwrap();
        st.sync().unwrap();
        let got: Vec<u16> = dout.to_vec().unwrap();
        let got = &got[..total * HEADS * HEAD_DIM];
        let want = gqa_attn_prefill_mma_host(
            &q,
            &k_cache,
            &v_cache,
            None,
            None,
            Some(&bt),
            0,
            0,
            total,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            0,
            max_pages,
            1,
            false,
            scale,
        );
        let max_abs = max_abs_diff(got, &want);
        // exp2f on the GPU SFU vs the host mirror can differ by 1 bf16 ULP on near-ties; the f64 bound is 2e-3.
        assert!(max_abs < 2e-3, "paged prefill GPU kernel differs from CPU mirror: max_abs={max_abs}");
    }

    // 2) Ring (SWA window 256) GPU vs mirror with ring history at start_pos > 0, then full chunk invariance.
    {
        let total = 384usize;
        let start = 128usize;
        let n = total - start;
        let mut rng = Rng::new(0x2468_ace0_1357_9bdf);
        let q = rng.bf16s(total * HEADS * HEAD_DIM);
        let k_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
        let v_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
        let mut ring_k = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
        let mut ring_v = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
        for tok in 0..start {
            let dst = (tok % RING_TOKENS) * KV_HEADS * HEAD_DIM;
            let src = tok * KV_HEADS * HEAD_DIM;
            ring_k[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&k_all[src..src + KV_HEADS * HEAD_DIM]);
            ring_v[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&v_all[src..src + KV_HEADS * HEAD_DIM]);
        }
        let want = gqa_attn_prefill_mma_host(
            &q,
            &k_all,
            &v_all,
            Some(&k_all),
            Some(&v_all),
            None,
            0,
            0,
            total,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            256,
            max_pages,
            1,
            true,
            scale,
        );
        let drk = up16(&ring_k);
        let drv = up16(&ring_v);
        let dqs = up16(&q[start * HEADS * HEAD_DIM..]);
        let dks = up16(&k_all[start * KV_HEADS * HEAD_DIM..]);
        let dvs = up16(&v_all[start * KV_HEADS * HEAD_DIM..]);
        let mut dchunk = DevBuf::zeroed(n * HEADS * HEAD_DIM * 2).unwrap();
        gqa_attn_prefill_mma(
            &dqs,
            &drk,
            &drv,
            Some(&dks),
            Some(&dvs),
            None,
            &mut dchunk,
            0,
            start,
            n,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            256,
            max_pages,
            1,
            true,
            scale,
            &st,
        )
        .unwrap();
        st.sync().unwrap();
        let gotc: Vec<u16> = dchunk.to_vec().unwrap();
        let gotc = &gotc[..n * HEADS * HEAD_DIM];
        let wantc = &want[start * HEADS * HEAD_DIM..];
        let max_abs = max_abs_diff(gotc, wantc);
        assert!(max_abs < 2e-3, "ring prefill GPU kernel differs from CPU mirror at start_pos={start}: max_abs={max_abs}");
    }

    // 3) GPU chunk invariance: one total-row call vs chunked calls (256 .. 2048), paged and SWA ring.
    for &ring in &[false, true] {
        for &total in &[2048usize, 4096] {
            let n_pages = total.div_ceil(PAGE_TOKENS);
            let mut rng = Rng::new(0x2468_ace0_1357_9bdf ^ total as u64 ^ ((ring as u64) << 40));
            let q = rng.bf16s(total * HEADS * HEAD_DIM);
            let k_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
            let v_all = rng.bf16s(total * KV_HEADS * HEAD_DIM);
            let bt: Vec<i32> = (0..max_pages).map(|p| if p < n_pages { p as i32 } else { -1 }).collect();
            let dbt = DevBuf::from_slice(&bt).unwrap();
            let dq = up16(&q);
            let dk = up16(&k_all);
            let dv = up16(&v_all);
            let mut dout_ref = DevBuf::zeroed(total * HEADS * HEAD_DIM * 2).unwrap();
            if !ring {
                gqa_attn_prefill_mma(
                    &dq,
                    &dk,
                    &dv,
                    None,
                    None,
                    Some(&dbt),
                    &mut dout_ref,
                    0,
                    0,
                    total,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    0,
                    max_pages,
                    1,
                    false,
                    scale,
                    &st,
                )
                .unwrap();
            } else {
                // ring history is empty at start_pos = 0; chunk rows come from k_all / v_all
                let mut ring0 = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
                let mk = k_all.len().min(ring0.len());
                ring0[..mk].copy_from_slice(&k_all[..mk]);
                let mut ring0v = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
                let mv = v_all.len().min(ring0v.len());
                ring0v[..mv].copy_from_slice(&v_all[..mv]);
                let drk = up16(&ring0);
                let drv = up16(&ring0v);
                gqa_attn_prefill_mma(
                    &dq,
                    &drk,
                    &drv,
                    Some(&dk),
                    Some(&dv),
                    None,
                    &mut dout_ref,
                    0,
                    0,
                    total,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    256,
                    max_pages,
                    1,
                    true,
                    scale,
                    &st,
                )
                .unwrap();
            }
            st.sync().unwrap();
            let ref_v: Vec<u16> = dout_ref.to_vec().unwrap();
            let ref_v = &ref_v[..total * HEADS * HEAD_DIM];
            for &chunk in &[256usize, 512, 1024, 2048] {
                if total % chunk != 0 {
                    continue;
                }
                let mut got = Vec::with_capacity(total * HEADS * HEAD_DIM);
                let mut start = 0usize;
                while start < total {
                    let n = chunk.min(total - start);
                    let dqs = up16(&q[start * HEADS * HEAD_DIM..(start + n) * HEADS * HEAD_DIM]);
                    let mut do_chunk = DevBuf::zeroed(n * HEADS * HEAD_DIM * 2).unwrap();
                    if !ring {
                        gqa_attn_prefill_mma(
                            &dqs,
                            &dk,
                            &dv,
                            None,
                            None,
                            Some(&dbt),
                            &mut do_chunk,
                            0,
                            start,
                            n,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            0,
                            max_pages,
                            1,
                            false,
                            scale,
                            &st,
                        )
                        .unwrap();
                    } else {
                        let mut ring_k = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
                        let mut ring_v = vec![0u16; RING_TOKENS * KV_HEADS * HEAD_DIM];
                        for tok in start.saturating_sub(RING_TOKENS)..start {
                            let dst = (tok % RING_TOKENS) * KV_HEADS * HEAD_DIM;
                            let src = tok * KV_HEADS * HEAD_DIM;
                            ring_k[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&k_all[src..src + KV_HEADS * HEAD_DIM]);
                            ring_v[dst..dst + KV_HEADS * HEAD_DIM].copy_from_slice(&v_all[src..src + KV_HEADS * HEAD_DIM]);
                        }
                        let drk = up16(&ring_k);
                        let drv = up16(&ring_v);
                        let dks = up16(&k_all[start * KV_HEADS * HEAD_DIM..(start + n) * KV_HEADS * HEAD_DIM]);
                        let dvs = up16(&v_all[start * KV_HEADS * HEAD_DIM..(start + n) * KV_HEADS * HEAD_DIM]);
                        gqa_attn_prefill_mma(
                            &dqs,
                            &drk,
                            &drv,
                            Some(&dks),
                            Some(&dvs),
                            None,
                            &mut do_chunk,
                            0,
                            start,
                            n,
                            HEADS,
                            KV_HEADS,
                            HEAD_DIM,
                            256,
                            max_pages,
                            1,
                            true,
                            scale,
                            &st,
                        )
                        .unwrap();
                    }
                    st.sync().unwrap();
                    let part: Vec<u16> = do_chunk.to_vec().unwrap();
                    got.extend_from_slice(&part[..n * HEADS * HEAD_DIM]);
                    start += n;
                }
                let max_abs = max_abs_diff(&got, ref_v);
                assert_eq!(max_abs, 0.0, "GPU chunk invariance ring={ring} total={total} chunk={chunk}: max_abs={max_abs}");
            }
        }
    }
}

// ---------------------------------------------------------------- EXL3 prefill parity (waves 9 & 11)

extern "C" {
    fn gb_exl3_prefill_pinned(
        x: *const core::ffi::c_void,
        x_dtype: i32,
        trellis: *const core::ffi::c_void,
        suh: *const core::ffi::c_void,
        svh: *const core::ffi::c_void,
        bias: *const core::ffi::c_void,
        y: *mut core::ffi::c_void,
        y_dtype: i32,
        m: i32,
        k: i32,
        n: i32,
        bits: i32,
        codebook: i32,
        scratch: *mut core::ffi::c_void,
        scratch_bytes: usize,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

fn codebook_code(cb: Codebook) -> i32 {
    match cb {
        Codebook::Inst3 => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

/// The unfused FP16 single-linear prefill with an explicit input dtype and BF16 output (`gb_exl3_prefill_pinned`).
fn prefill_pinned_bf16_out(
    w: &Exl3Weights,
    x: &DevBuf,
    xd: Dtype,
    y: &mut DevBuf,
    rows: usize,
    scratch: &mut DevBuf,
    st: &Stream,
) {
    let bufs = w.buffers();
    let ptr = |name: &str| {
        bufs.iter().find(|(n, _)| *n == name).map_or(core::ptr::null(), |(_, b)| b.ptr() as *const core::ffi::c_void)
    };
    let rc = unsafe {
        gb_exl3_prefill_pinned(
            x.ptr() as *const _,
            xd as i32,
            ptr("trellis"),
            ptr("suh"),
            ptr("svh"),
            ptr("bias"),
            y.ptr(),
            Dtype::BF16 as i32,
            rows as i32,
            w.k as i32,
            w.n as i32,
            w.bits as i32,
            codebook_code(w.codebook),
            scratch.ptr(),
            scratch.bytes(),
            st.raw(),
        )
    };
    assert_eq!(rc, 0, "gb_exl3_prefill_pinned failed");
}

fn gpu() -> Option<Stream> {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return None;
    }
    Some(Stream::new().unwrap())
}

/// f32 -> bf16 bits, round to nearest even.
fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
}

fn bf16_to_f64(h: u16) -> f64 {
    f32::from_bits((h as u32) << 16) as f64
}

/// Activation values as the device sees them (rounded to `dtype`), plus their raw bytes.
fn encode(vals: &[f64], dtype: Dtype) -> (Vec<f64>, Vec<u8>) {
    let mut rounded = Vec::with_capacity(vals.len());
    let mut bytes = Vec::new();
    for &v in vals {
        match dtype {
            Dtype::F16 => {
                let h = f64_to_f16(v);
                rounded.push(f16_to_f64(h));
                bytes.extend_from_slice(&h.to_le_bytes());
            }
            Dtype::BF16 => {
                let h = bf16_bits(v as f32);
                rounded.push(bf16_to_f64(h));
                bytes.extend_from_slice(&h.to_le_bytes());
            }
            Dtype::F32 => {
                rounded.push(v as f32 as f64);
                bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
    }
    (rounded, bytes)
}

fn round_f16(x: f64) -> f64 {
    f16_to_f64(f64_to_f16(x))
}

fn scale_vec(r: &mut Rng, len: usize) -> Vec<f64> {
    (0..len).map(|_| round_f16((if r.next() & 1 == 1 { -1.0 } else { 1.0 }) * (0.5 + r.uniform()))).collect()
}

fn make_group(k: usize, n: usize, bits: usize, cb: Codebook, bias: bool, seed: u64) -> LoadedGroup {
    let mut r = Rng::new(seed);
    let words = (k / 16) * (n / 16) * 16 * bits;
    let trellis: Vec<i16> = (0..words).map(|_| r.next() as i16).collect();
    let b = bias.then(|| (0..n).map(|_| round_f16(0.3 * r.normal())).collect());
    let group = Group {
        prefix: "synthetic".into(),
        bits: Bits::from_twice(2 * bits as u8).unwrap(),
        codebook: cb,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias,
        files: vec![],
        bytes: 0,
    };
    LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: scale_vec(&mut r, k), svh: scale_vec(&mut r, n), bias: b }
}

fn xs(rows: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut r = Rng::new(seed);
    (0..rows * k).map(|_| r.normal()).collect()
}

/// `[rows, dim]` bf16 bytes of `scale * N(0, 1)` (an initial residual in the model's range).
fn bf16_noise(rows: usize, dim: usize, seed: u64, scale: f64) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let mut bytes = Vec::with_capacity(rows * dim * 2);
    for _ in 0..rows * dim {
        bytes.extend_from_slice(&bf16_bits((scale * r.normal()) as f32).to_le_bytes());
    }
    bytes
}

/// A bf16 RMSNorm weight vector in `[0.5, 1.5]` (raw gamma, the checkpoint's shape).
fn bf16_gamma(dim: usize, seed: u64) -> DevBuf {
    let mut r = Rng::new(seed);
    let v: Vec<u16> = (0..dim).map(|_| bf16_bits((0.5 + r.uniform()) as f32)).collect();
    DevBuf::from_slice(&v).unwrap()
}

/// A layer at half-bit width `k2`, even or odd (odd is the half-integer Mul1 arm, packed like the other tests).
fn make_k2_layer(k: usize, n: usize, k2: usize, cb: Codebook, bias: bool, seed: u64) -> Exl3Weights {
    let bits = k2.div_ceil(2);
    let mut g = make_group(k, n, bits, cb, bias, seed);
    if k2 % 2 != 0 {
        g.group.bits = Bits::from_twice(k2 as u8).unwrap();
        g.trellis.truncate((k / 16) * (n / 16) * 8 * k2);
    }
    Exl3Weights::from_loaded(&g).unwrap()
}

/// The fused FP16 `rot_out` + `rmsnorm_add_norm` epilogue, single-linear (`o_proj` / `conv.out_proj`) and fused
/// FFN: 0-ULP bit-identical to the unfused chain (`forward_prefill_pinned` / `forward_prefill_pinned_ffn` writing
/// BF16 followed by `rmsnorm_add_norm`) on both the register fast path (dim <= 2048) and the dynamic-smem
/// generic path (dim 2304), including the `gamma2` / `normed` `None` residual-only arm.
#[test]
fn prefill_fp16_rmsnorm_add_norm_matches_unfused() {
    let Some(st) = gpu() else { return };
    let eps = RMS_EPS;
    // single linear: fast path (2048, 768) and generic path (n = 2304 > 2048)
    for (k, n, bits, cb, bias) in [
        (2048usize, 2048usize, 4usize, Codebook::Mul1, true),
        (512, 768, 6, Codebook::Inst3, false),
        (512, 2304, 4, Codebook::Mul1, true),
    ] {
        let w = Exl3Weights::from_loaded(&make_group(k, n, bits, cb, bias, 2101 + (k + n) as u64)).unwrap();
        let gamma1 = bf16_gamma(n, 2111 + n as u64);
        let gamma2 = bf16_gamma(n, 2121 + n as u64);
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, k, 2131 + rows as u64), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let resid_bytes = bf16_noise(rows, n, 2141 + rows as u64, 1.0);
                let what = format!("fp16 single k={k} n={n} bits={bits} {} rows={rows} xd={xd:?}", cb.name());
                // unfused: BF16 y via the pinned path, then rmsnorm_add_norm
                let mut y = DevBuf::zeroed(rows * n * 2).unwrap();
                let mut sc = DevBuf::zeroed(prefill_scratch_bytes(rows, k, n)).unwrap();
                prefill_pinned_bf16_out(&w, &x, xd, &mut y, rows, &mut sc, &st);
                let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_ref = DevBuf::zeroed(rows * n * 2).unwrap();
                rmsnorm_add_norm(&y, &gamma1, &mut res_ref, &gamma2, &mut norm_ref, rows, n, eps, &st).unwrap();
                // fused
                let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_got = DevBuf::zeroed(rows * n * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_scratch_bytes(rows, k, n)).unwrap();
                w.forward_prefill_pinned_rmsnorm_add_norm(
                    &x,
                    &mut res_got,
                    Some(&mut norm_got),
                    &gamma1,
                    Some(&gamma2),
                    eps,
                    rows,
                    xd,
                    &mut scf,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_got.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused resid differs from unfused rmsnorm_add_norm"
                );
                assert_eq!(
                    norm_got.to_vec::<u8>().unwrap(),
                    norm_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused normed differs from unfused rmsnorm_add_norm"
                );
                // residual only (gamma2 / normed None, the last layer's unused embedding_norm)
                let mut res_none = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut scn = DevBuf::zeroed(prefill_scratch_bytes(rows, k, n)).unwrap();
                w.forward_prefill_pinned_rmsnorm_add_norm(&x, &mut res_none, None, &gamma1, None, eps, rows, xd, &mut scn, &st)
                    .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_none.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: resid-only fused differs from unfused resid"
                );
            }
        }
    }
    // fused SwiGLU FFN: fast path (hidden 2048 / 512 / 768) and generic path (hidden 2304 > 2048)
    for (hidden, inter, bits, cb, bias) in [
        (2048usize, 768usize, 4usize, Codebook::Mul1, true),
        (512, 768, 6, Codebook::Inst3, false),
        (768, 512, 4, Codebook::Mul1, true),
        (2304, 512, 4, Codebook::Mul1, true),
    ] {
        let seed = 2201 + (hidden + inter) as u64;
        let w1 = Exl3Weights::from_loaded(&make_group(hidden, inter, bits, cb, bias, seed)).unwrap();
        let w3 = Exl3Weights::from_loaded(&make_group(hidden, inter, bits, cb, bias, seed + 1)).unwrap();
        let w2 = Exl3Weights::from_loaded(&make_group(inter, hidden, bits, cb, bias, seed + 2)).unwrap();
        let gamma1 = bf16_gamma(hidden, seed + 3);
        let gamma2 = bf16_gamma(hidden, seed + 4);
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, hidden, seed + 5), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let resid_bytes = bf16_noise(rows, hidden, seed + 6 + rows as u64, 1.0);
                let what = format!("fp16 ffn hidden={hidden} inter={inter} bits={bits} {} rows={rows} xd={xd:?}", cb.name());
                let mut y = DevBuf::zeroed(rows * hidden * 2).unwrap();
                let mut sc = DevBuf::zeroed(prefill_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_ffn(&w3, &w2, &x, &mut y, rows, xd, Dtype::BF16, &mut sc, &st).unwrap();
                let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_ref = DevBuf::zeroed(rows * hidden * 2).unwrap();
                rmsnorm_add_norm(&y, &gamma1, &mut res_ref, &gamma2, &mut norm_ref, rows, hidden, eps, &st).unwrap();
                let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_got = DevBuf::zeroed(rows * hidden * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_ffn_rmsnorm_add_norm(
                    &w3,
                    &w2,
                    &x,
                    &mut res_got,
                    Some(&mut norm_got),
                    &gamma1,
                    Some(&gamma2),
                    eps,
                    rows,
                    xd,
                    &mut scf,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_got.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused resid differs from unfused FFN + rmsnorm_add_norm"
                );
                assert_eq!(
                    norm_got.to_vec::<u8>().unwrap(),
                    norm_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused normed differs from unfused FFN + rmsnorm_add_norm"
                );
                let mut res_none = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut scn = DevBuf::zeroed(prefill_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_ffn_rmsnorm_add_norm(
                    &w3,
                    &w2,
                    &x,
                    &mut res_none,
                    None,
                    &gamma1,
                    None,
                    eps,
                    rows,
                    xd,
                    &mut scn,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_none.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: resid-only fused FFN differs from unfused resid"
                );
            }
        }
    }
}

/// The fused FP8 variant (`forward_prefill_pinned_fp8_rmsnorm_add_norm` and the FFN arm): 0-ULP bit-identical
/// to `forward_prefill_pinned_fp8_io` / `forward_prefill_pinned_fp8_ffn` writing BF16 followed by
/// `rmsnorm_add_norm`, fast and generic dim paths, even and half-integer (k2 = 3) widths.
#[test]
fn prefill_fp8_rmsnorm_add_norm_matches_unfused() {
    let Some(st) = gpu() else { return };
    if !prefill_fp8_ok() {
        eprintln!("FP8 prefill not supported on this device: skipping");
        return;
    }
    let eps = RMS_EPS;
    for (k, n, k2, cb, bias) in [
        (2048usize, 2048usize, 8usize, Codebook::Mul1, true),
        (512, 768, 12, Codebook::Mcg, false),
        (512, 768, 3, Codebook::Mul1, true),
        (512, 2304, 8, Codebook::Mul1, true),
    ] {
        let w = make_k2_layer(k, n, k2, cb, bias, 2301 + (k + n + k2) as u64);
        let gamma1 = bf16_gamma(n, 2311 + n as u64);
        let gamma2 = bf16_gamma(n, 2321 + n as u64);
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, k, 2331 + rows as u64), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let resid_bytes = bf16_noise(rows, n, 2341 + rows as u64, 1.0);
                let what = format!("fp8 single k={k} n={n} k2={k2} {} rows={rows} xd={xd:?}", cb.name());
                let mut y = DevBuf::zeroed(rows * n * 2).unwrap();
                let mut sc = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, n)).unwrap();
                w.forward_prefill_pinned_fp8_io(&x, &mut y, rows, xd, Dtype::BF16, &mut sc, &st).unwrap();
                let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_ref = DevBuf::zeroed(rows * n * 2).unwrap();
                rmsnorm_add_norm(&y, &gamma1, &mut res_ref, &gamma2, &mut norm_ref, rows, n, eps, &st).unwrap();
                let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_got = DevBuf::zeroed(rows * n * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, n)).unwrap();
                w.forward_prefill_pinned_fp8_rmsnorm_add_norm(
                    &x,
                    &mut res_got,
                    Some(&mut norm_got),
                    &gamma1,
                    Some(&gamma2),
                    eps,
                    rows,
                    xd,
                    &mut scf,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_got.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused resid differs from unfused rmsnorm_add_norm"
                );
                assert_eq!(
                    norm_got.to_vec::<u8>().unwrap(),
                    norm_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused normed differs from unfused rmsnorm_add_norm"
                );
                let mut res_none = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut scn = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, n)).unwrap();
                w.forward_prefill_pinned_fp8_rmsnorm_add_norm(
                    &x,
                    &mut res_none,
                    None,
                    &gamma1,
                    None,
                    eps,
                    rows,
                    xd,
                    &mut scn,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_none.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: resid-only fused differs from unfused resid"
                );
            }
        }
    }
    for (hidden, inter, k2, cb, bias) in [
        (2048usize, 768usize, 8usize, Codebook::Mul1, true),
        (512, 768, 8, Codebook::Mul1, true),
        (768, 512, 12, Codebook::Mcg, false),
        (512, 768, 3, Codebook::Mul1, true),
        (2304, 512, 8, Codebook::Mul1, true),
    ] {
        let seed = 2401 + (hidden + inter + k2) as u64;
        let w1 = make_k2_layer(hidden, inter, k2, cb, bias, seed);
        let w3 = make_k2_layer(hidden, inter, k2, cb, bias, seed + 1);
        let w2 = make_k2_layer(inter, hidden, k2, cb, bias, seed + 2);
        let gamma1 = bf16_gamma(hidden, seed + 3);
        let gamma2 = bf16_gamma(hidden, seed + 4);
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, hidden, seed + 5), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let resid_bytes = bf16_noise(rows, hidden, seed + 6 + rows as u64, 1.0);
                let what = format!("fp8 ffn hidden={hidden} inter={inter} k2={k2} {} rows={rows} xd={xd:?}", cb.name());
                let mut y = DevBuf::zeroed(rows * hidden * 2).unwrap();
                let mut sc = DevBuf::zeroed(prefill_fp8_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_fp8_ffn(&w3, &w2, &x, &mut y, rows, xd, Dtype::BF16, &mut sc, &st).unwrap();
                let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_ref = DevBuf::zeroed(rows * hidden * 2).unwrap();
                rmsnorm_add_norm(&y, &gamma1, &mut res_ref, &gamma2, &mut norm_ref, rows, hidden, eps, &st).unwrap();
                let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut norm_got = DevBuf::zeroed(rows * hidden * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_fp8_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_fp8_ffn_rmsnorm_add_norm(
                    &w3,
                    &w2,
                    &x,
                    &mut res_got,
                    Some(&mut norm_got),
                    &gamma1,
                    Some(&gamma2),
                    eps,
                    rows,
                    xd,
                    &mut scf,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_got.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused resid differs from unfused FFN + rmsnorm_add_norm"
                );
                assert_eq!(
                    norm_got.to_vec::<u8>().unwrap(),
                    norm_ref.to_vec::<u8>().unwrap(),
                    "{what}: fused normed differs from unfused FFN + rmsnorm_add_norm"
                );
                let mut res_none = DevBuf::from_slice(&resid_bytes).unwrap();
                let mut scn = DevBuf::zeroed(prefill_fp8_ffn_scratch_bytes(rows, hidden, inter)).unwrap();
                w1.forward_prefill_pinned_fp8_ffn_rmsnorm_add_norm(
                    &w3,
                    &w2,
                    &x,
                    &mut res_none,
                    None,
                    &gamma1,
                    None,
                    eps,
                    rows,
                    xd,
                    &mut scn,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                assert_eq!(
                    res_none.to_vec::<u8>().unwrap(),
                    res_ref.to_vec::<u8>().unwrap(),
                    "{what}: resid-only fused FFN differs from unfused resid"
                );
            }
        }
    }
}

/// The fused Q/K/V prefill (FP16 and E4M3): one read of `x` rotated against all three `suh` scales must give the
/// same bits as three separate single-projection prefill calls, with distinct output widths `nq` / `nk` / `nv`.
#[test]
fn prefill_qkv_triple_is_bit_identical_to_single() {
    let Some(st) = gpu() else { return };
    let (k, nq, nk, nv) = (512usize, 768usize, 512usize, 640usize);
    // FP16 single-arm triple
    for (bits, cb, bias) in [(4usize, Codebook::Mul1, true), (6, Codebook::Inst3, false)] {
        let seed = 3101 + bits as u64;
        let wq = Exl3Weights::from_loaded(&make_group(k, nq, bits, cb, bias, seed)).unwrap();
        let wk = Exl3Weights::from_loaded(&make_group(k, nk, bits, cb, bias, seed + 1)).unwrap();
        let wv = Exl3Weights::from_loaded(&make_group(k, nv, bits, cb, bias, seed + 2)).unwrap();
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, k, seed + 3 + rows as u64), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let what = format!("fp16 qkv k={k} n=({nq},{nk},{nv}) bits={bits} {} rows={rows} xd={xd:?}", cb.name());
                let mut yq_ref = DevBuf::zeroed(rows * nq * 2).unwrap();
                let mut yk_ref = DevBuf::zeroed(rows * nk * 2).unwrap();
                let mut yv_ref = DevBuf::zeroed(rows * nv * 2).unwrap();
                let mut s = DevBuf::zeroed(prefill_scratch_bytes(rows, k, nq)).unwrap();
                prefill_pinned_bf16_out(&wq, &x, xd, &mut yq_ref, rows, &mut s, &st);
                let mut s = DevBuf::zeroed(prefill_scratch_bytes(rows, k, nk)).unwrap();
                prefill_pinned_bf16_out(&wk, &x, xd, &mut yk_ref, rows, &mut s, &st);
                let mut s = DevBuf::zeroed(prefill_scratch_bytes(rows, k, nv)).unwrap();
                prefill_pinned_bf16_out(&wv, &x, xd, &mut yv_ref, rows, &mut s, &st);
                let mut yq = DevBuf::zeroed(rows * nq * 2).unwrap();
                let mut yk = DevBuf::zeroed(rows * nk * 2).unwrap();
                let mut yv = DevBuf::zeroed(rows * nv * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_qkv_scratch_bytes(rows, k, nq, nk, nv)).unwrap();
                wq.forward_prefill_pinned_qkv(&wk, &wv, &x, &mut yq, &mut yk, &mut yv, rows, xd, Dtype::BF16, &mut scf, &st)
                    .unwrap();
                st.sync().unwrap();
                assert_eq!(yq.to_vec::<u8>().unwrap(), yq_ref.to_vec::<u8>().unwrap(), "{what}: q differs");
                assert_eq!(yk.to_vec::<u8>().unwrap(), yk_ref.to_vec::<u8>().unwrap(), "{what}: k differs");
                assert_eq!(yv.to_vec::<u8>().unwrap(), yv_ref.to_vec::<u8>().unwrap(), "{what}: v differs");
            }
        }
    }
    if !prefill_fp8_ok() {
        return;
    }
    // E4M3 triple: even and half-integer widths, distinct codebooks per projection
    for (k2_q, cb_q, k2_k, cb_k, k2_v, cb_v, bias) in [
        (8usize, Codebook::Mul1, 12usize, Codebook::Mcg, 8usize, Codebook::Mul1, true),
        (3, Codebook::Mul1, 8, Codebook::Mul1, 3, Codebook::Mul1, false),
    ] {
        let seed = 3301 + k2_q as u64;
        let wq = make_k2_layer(k, nq, k2_q, cb_q, bias, seed);
        let wk = make_k2_layer(k, nk, k2_k, cb_k, bias, seed + 1);
        let wv = make_k2_layer(k, nv, k2_v, cb_v, bias, seed + 2);
        for rows in [9usize, 40] {
            for xd in [Dtype::BF16, Dtype::F16] {
                let (_, xb) = encode(&xs(rows, k, seed + 3 + rows as u64), xd);
                let x = DevBuf::from_slice(&xb).unwrap();
                let what = format!("fp8 qkv k={k} n=({nq},{nk},{nv}) k2=({k2_q},{k2_k},{k2_v}) rows={rows} xd={xd:?}");
                let mut yq_ref = DevBuf::zeroed(rows * nq * 2).unwrap();
                let mut yk_ref = DevBuf::zeroed(rows * nk * 2).unwrap();
                let mut yv_ref = DevBuf::zeroed(rows * nv * 2).unwrap();
                let mut s = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, nq)).unwrap();
                wq.forward_prefill_pinned_fp8_io(&x, &mut yq_ref, rows, xd, Dtype::BF16, &mut s, &st).unwrap();
                let mut s = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, nk)).unwrap();
                wk.forward_prefill_pinned_fp8_io(&x, &mut yk_ref, rows, xd, Dtype::BF16, &mut s, &st).unwrap();
                let mut s = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, nv)).unwrap();
                wv.forward_prefill_pinned_fp8_io(&x, &mut yv_ref, rows, xd, Dtype::BF16, &mut s, &st).unwrap();
                let mut yq = DevBuf::zeroed(rows * nq * 2).unwrap();
                let mut yk = DevBuf::zeroed(rows * nk * 2).unwrap();
                let mut yv = DevBuf::zeroed(rows * nv * 2).unwrap();
                let mut scf = DevBuf::zeroed(prefill_fp8_qkv_scratch_bytes(rows, k, nq, nk, nv)).unwrap();
                wq.forward_prefill_pinned_fp8_qkv(&wk, &wv, &x, &mut yq, &mut yk, &mut yv, rows, xd, Dtype::BF16, &mut scf, &st)
                    .unwrap();
                st.sync().unwrap();
                assert_eq!(yq.to_vec::<u8>().unwrap(), yq_ref.to_vec::<u8>().unwrap(), "{what}: q differs");
                assert_eq!(yk.to_vec::<u8>().unwrap(), yk_ref.to_vec::<u8>().unwrap(), "{what}: k differs");
                assert_eq!(yv.to_vec::<u8>().unwrap(), yv_ref.to_vec::<u8>().unwrap(), "{what}: v differs");
            }
        }
    }
}

/// The fused `attn_head_gate` + `o_proj` prefill + residual/norm sandwich (FP16 and E4M3): 0-ULP bit-identical to
/// `attn_head_gate` on `attn_out` followed by `o_proj`'s `forward_prefill_pinned[_fp8]_rmsnorm_add_norm`, on the
/// register fast path (`n = 2048`) and the dynamic-smem generic path (`n = 2304`).
#[test]
fn prefill_gated_o_proj_rmsnorm_matches_unfused() {
    let Some(st) = gpu() else { return };
    let eps = RMS_EPS;
    for (heads, head_dim, n, bits, cb, bias) in
        [(16usize, 128usize, 2048usize, 4usize, Codebook::Mul1, true), (4, 128, 2304, 4, Codebook::Mul1, true)]
    {
        let k = heads * head_dim;
        let seed = 3401 + (k + n) as u64;
        let w = Exl3Weights::from_loaded(&make_group(k, n, bits, cb, bias, seed)).unwrap();
        let gamma1 = bf16_gamma(n, seed + 1);
        let gamma2 = bf16_gamma(n, seed + 2);
        for rows in [9usize, 40] {
            let mut rng = Rng::new(seed + 3 + rows as u64);
            let ao_v = rng.bf16s(rows * k);
            let gate_x_v = rng.bf16s(rows * n);
            let gate_w_v = rng.bf16s(heads * n);
            let ao = up16(&ao_v);
            let gate_x = up16(&gate_x_v);
            let gate_w = up16(&gate_w_v);
            let resid_bytes = bf16_noise(rows, n, seed + 4 + rows as u64, 1.0);
            let what = format!("fp16 gated o_proj heads={heads} head_dim={head_dim} n={n} rows={rows}");
            // unfused: attn_head_gate on ao, then o_proj's prefill + fused norm epilogue
            let mut gated = up16(&ao_v);
            attn_head_gate(&gate_x, &gate_w, &mut gated, rows, heads, n, head_dim, &st).unwrap();
            let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
            let mut norm_ref = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut sc = DevBuf::zeroed(prefill_scratch_bytes(rows, k, n)).unwrap();
            w.forward_prefill_pinned_rmsnorm_add_norm(
                &gated,
                &mut res_ref,
                Some(&mut norm_ref),
                &gamma1,
                Some(&gamma2),
                eps,
                rows,
                Dtype::BF16,
                &mut sc,
                &st,
            )
            .unwrap();
            // fused
            let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
            let mut norm_got = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut scf = DevBuf::zeroed(prefill_scratch_bytes(rows, k, n)).unwrap();
            w.forward_prefill_pinned_gated_rmsnorm_add_norm(
                &ao,
                &gate_x,
                &gate_w,
                heads,
                head_dim,
                &mut res_got,
                Some(&mut norm_got),
                &gamma1,
                Some(&gamma2),
                eps,
                rows,
                &mut scf,
                &st,
            )
            .unwrap();
            st.sync().unwrap();
            assert_eq!(res_got.to_vec::<u8>().unwrap(), res_ref.to_vec::<u8>().unwrap(), "{what}: fused resid differs");
            assert_eq!(norm_got.to_vec::<u8>().unwrap(), norm_ref.to_vec::<u8>().unwrap(), "{what}: fused normed differs");
        }
    }
    if !prefill_fp8_ok() {
        return;
    }
    for (heads, head_dim, n, k2, cb, bias) in
        [(16usize, 128usize, 2048usize, 8usize, Codebook::Mul1, true), (4, 128, 2304, 8, Codebook::Mcg, true)]
    {
        let k = heads * head_dim;
        let seed = 3501 + (k + n) as u64;
        let w = make_k2_layer(k, n, k2, cb, bias, seed);
        let gamma1 = bf16_gamma(n, seed + 1);
        let gamma2 = bf16_gamma(n, seed + 2);
        for rows in [9usize, 40] {
            let mut rng = Rng::new(seed + 3 + rows as u64);
            let ao_v = rng.bf16s(rows * k);
            let gate_x_v = rng.bf16s(rows * n);
            let gate_w_v = rng.bf16s(heads * n);
            let ao = up16(&ao_v);
            let gate_x = up16(&gate_x_v);
            let gate_w = up16(&gate_w_v);
            let resid_bytes = bf16_noise(rows, n, seed + 4 + rows as u64, 1.0);
            let what = format!("fp8 gated o_proj heads={heads} head_dim={head_dim} n={n} k2={k2} rows={rows}");
            let mut gated = up16(&ao_v);
            attn_head_gate(&gate_x, &gate_w, &mut gated, rows, heads, n, head_dim, &st).unwrap();
            let mut res_ref = DevBuf::from_slice(&resid_bytes).unwrap();
            let mut norm_ref = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut sc = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, n)).unwrap();
            w.forward_prefill_pinned_fp8_rmsnorm_add_norm(
                &gated,
                &mut res_ref,
                Some(&mut norm_ref),
                &gamma1,
                Some(&gamma2),
                eps,
                rows,
                Dtype::BF16,
                &mut sc,
                &st,
            )
            .unwrap();
            let mut res_got = DevBuf::from_slice(&resid_bytes).unwrap();
            let mut norm_got = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut scf = DevBuf::zeroed(prefill_fp8_scratch_bytes(rows, k, n)).unwrap();
            w.forward_prefill_pinned_fp8_gated_rmsnorm_add_norm(
                &ao,
                &gate_x,
                &gate_w,
                heads,
                head_dim,
                &mut res_got,
                Some(&mut norm_got),
                &gamma1,
                Some(&gamma2),
                eps,
                rows,
                &mut scf,
                &st,
            )
            .unwrap();
            st.sync().unwrap();
            assert_eq!(res_got.to_vec::<u8>().unwrap(), res_ref.to_vec::<u8>().unwrap(), "{what}: fused resid differs");
            assert_eq!(norm_got.to_vec::<u8>().unwrap(), norm_ref.to_vec::<u8>().unwrap(), "{what}: fused normed differs");
        }
    }
}
