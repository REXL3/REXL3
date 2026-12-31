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
use gb_cuda::exl3_split::{batch_workspace_bytes_plan, forward_batch_plan, forward_batch_plan_prerotated};
use gb_cuda::lfm3_ops::{
    attn_head_gate, conv7_forward, conv7_forward_rot_in, conv7_tree, conv7_tree_rot_in, cpu::*, gate_mul_rot_in,
    gqa_attn_prefill_mma, gqa_attn_tree_mma, gqa_attn_tree_mma_workspace_bytes, rmsnorm, rmsnorm_add_norm,
    rmsnorm_add_norm_rot_in, rmsnorm_rot_in, swiglu_rot_in_frag, CONV_K, CONV_STATE, PATH_STRIDE, RMS_EPS,
};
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

// ------------------------------------------------------------------ 33..=64 row fused / grouped / shared-chain GPU tests

#[test]
fn rot_in_wrappers_33_to_64_gpu_bit_identical_to_unfused() {
    let Some(st) = gpu() else { return };
    let rows_list = [33usize, 48, 49, 64];

    // 1. swiglu_rot_in_frag + forward_plan_prerotated vs glue::swiglu + forward_plan
    {
        let k = 512usize;
        let n = 256usize;
        let w = make_k2_layer(k, n, 16, Codebook::Mul1, false, 9101);
        let (sk, wk) = (1usize, 4usize);
        let mut rng = Rng::new(0x9101_aabb);
        for &rows in &rows_list {
            let m_rows = rows.div_ceil(16) * 16;
            let gate_v = rng.bf16s(rows * k);
            let up_v = rng.bf16s(rows * k);
            let gate = up16(&gate_v);
            let up = up16(&up_v);
            // Reference: host swiglu + rot_in_frag AND GPU glue::swiglu + forward_plan
            let act_host = swiglu_host(&gate_v, &up_v, rows * k);
            let act_gpu = DevBuf::zeroed(rows * k * 2).unwrap();
            unsafe { gb_cuda::glue::swiglu(gate.ptr(), up.ptr(), act_gpu.ptr(), rows * k, &st).unwrap() };
            let mut xh = DevBuf::zeroed(m_rows * k * 2).unwrap();
            swiglu_rot_in_frag(&gate, &up, w.suh_buf(), &mut xh, rows, k, true, &st).unwrap();
            let mut ws_ref = DevBuf::zeroed(w.workspace_bytes_plan(rows, sk).max(64)).unwrap();
            let mut ws_got = DevBuf::zeroed(w.workspace_bytes_plan(rows, sk).max(64)).unwrap();
            let mut y_ref = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut y_got = DevBuf::zeroed(rows * n * 2).unwrap();
            w.forward_plan(&act_gpu, &mut y_ref, rows, sk, wk, &mut ws_ref, &st).unwrap();
            w.forward_plan_prerotated(&xh, &mut y_got, rows, sk, wk, &mut ws_got, &st).unwrap();
            st.sync().unwrap();
            let suh_v = w.suh_buf().to_vec::<u16>().unwrap();
            let xh_want = rot_in_frag_host(&act_host, &suh_v, rows, k);
            assert_eq!(xh.to_vec::<u16>().unwrap(), xh_want, "swiglu_rot_in_frag xh bits rows={rows}");
            assert_eq!(y_got.to_vec::<u16>().unwrap(), y_ref.to_vec::<u16>().unwrap(), "swiglu_rot_in_frag y bits rows={rows}");
        }
    }

    // 2. rmsnorm_rot_in vs rmsnorm + forward_plan
    {
        let dim = 512usize;
        let n = 256usize;
        let w = make_k2_layer(dim, n, 16, Codebook::Mul1, false, 9201);
        let gamma = bf16_gamma(dim, 9202);
        let mut rng = Rng::new(0x9201_ccdd);
        for &rows in &rows_list {
            let m_rows = rows.div_ceil(16) * 16;
            let x = up16(&rng.bf16s(rows * dim));
            let mut normed = DevBuf::zeroed(rows * dim * 2).unwrap();
            rmsnorm(&x, &gamma, &mut normed, rows, dim, RMS_EPS, &st).unwrap();
            let mut xh = DevBuf::zeroed(m_rows * dim * 2).unwrap();
            rmsnorm_rot_in(&x, &gamma, w.suh_buf(), &mut xh, rows, dim, RMS_EPS, true, &st).unwrap();
            let mut ws_ref = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut ws_got = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut y_ref = DevBuf::zeroed(rows * n * 2).unwrap();
            let mut y_got = DevBuf::zeroed(rows * n * 2).unwrap();
            w.forward_plan(&normed, &mut y_ref, rows, 1, 4, &mut ws_ref, &st).unwrap();
            w.forward_plan_prerotated(&xh, &mut y_got, rows, 1, 4, &mut ws_got, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(y_got.to_vec::<u16>().unwrap(), y_ref.to_vec::<u16>().unwrap(), "rmsnorm_rot_in rows={rows}");
        }
    }

    // 3. rmsnorm_add_norm_rot_in (n_out = 3) vs rmsnorm_add_norm + forward_plan (also checks resid[rows-1] race guard!)
    {
        let dim = 512usize;
        let n = 256usize;
        let w0 = make_k2_layer(dim, n, 16, Codebook::Mul1, false, 9301);
        let w1 = make_k2_layer(dim, n, 16, Codebook::Mul1, false, 9302);
        let w2 = make_k2_layer(dim, n, 16, Codebook::Mul1, false, 9303);
        let g1 = bf16_gamma(dim, 9304);
        let g2 = bf16_gamma(dim, 9305);
        let mut rng = Rng::new(0x9301_eeff);
        for &rows in &rows_list {
            let m_rows = rows.div_ceil(16) * 16;
            let x = up16(&rng.bf16s(rows * dim));
            let res_v = rng.bf16s(rows * dim);
            let mut res_ref = up16(&res_v);
            let mut res_got = up16(&res_v);
            let mut norm_ref = DevBuf::zeroed(rows * dim * 2).unwrap();
            let mut norm_got = DevBuf::zeroed(rows * dim * 2).unwrap();
            rmsnorm_add_norm(&x, &g1, &mut res_ref, &g2, &mut norm_ref, rows, dim, RMS_EPS, &st).unwrap();
            let mut xh0 = DevBuf::zeroed(m_rows * dim * 2).unwrap();
            let mut xh1 = DevBuf::zeroed(m_rows * dim * 2).unwrap();
            let mut xh2 = DevBuf::zeroed(m_rows * dim * 2).unwrap();
            rmsnorm_add_norm_rot_in(
                &x,
                &g1,
                &mut res_got,
                &g2,
                Some(&mut norm_got),
                &[w0.suh_buf(), w1.suh_buf(), w2.suh_buf()],
                &mut [&mut xh0, &mut xh1, &mut xh2],
                rows,
                dim,
                RMS_EPS,
                true,
                &st,
            )
            .unwrap();
            let layers = [&w0, &w1, &w2];
            let xhs = [&xh0, &xh1, &xh2];
            for (idx, (&w, &xh)) in layers.iter().zip(xhs.iter()).enumerate() {
                let mut ws_ref = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
                let mut ws_got = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
                let mut y_ref = DevBuf::zeroed(rows * n * 2).unwrap();
                let mut y_got = DevBuf::zeroed(rows * n * 2).unwrap();
                w.forward_plan(&norm_ref, &mut y_ref, rows, 1, 4, &mut ws_ref, &st).unwrap();
                w.forward_plan_prerotated(xh, &mut y_got, rows, 1, 4, &mut ws_got, &st).unwrap();
                st.sync().unwrap();
                assert_eq!(
                    y_got.to_vec::<u16>().unwrap(),
                    y_ref.to_vec::<u16>().unwrap(),
                    "rmsnorm_add_norm_rot_in out={idx} rows={rows}"
                );
            }
            st.sync().unwrap();
            assert_eq!(
                res_got.to_vec::<u16>().unwrap(),
                res_ref.to_vec::<u16>().unwrap(),
                "rmsnorm_add_norm_rot_in resid rows={rows}"
            );
            assert_eq!(
                norm_got.to_vec::<u16>().unwrap(),
                norm_ref.to_vec::<u16>().unwrap(),
                "rmsnorm_add_norm_rot_in norm rows={rows}"
            );
        }
    }

    // 4. gate_mul_rot_in vs attn_head_gate + forward_plan
    {
        let heads = 4usize;
        let head_dim = 128usize;
        let hidden = 512usize;
        let q_dim = heads * head_dim;
        let w = make_k2_layer(q_dim, hidden, 16, Codebook::Mul1, false, 9401);
        let mut rng = Rng::new(0x9401_1122);
        let gate_proj = up16(&rng.bf16s(heads * hidden));
        for &rows in &rows_list {
            let m_rows = rows.div_ceil(16) * 16;
            let h_in = up16(&rng.bf16s(rows * hidden));
            let ao_v = rng.bf16s(rows * q_dim);
            let ao = up16(&ao_v);
            let mut ao_gated = up16(&ao_v);
            attn_head_gate(&h_in, &gate_proj, &mut ao_gated, rows, heads, hidden, head_dim, &st).unwrap();
            let mut xh = DevBuf::zeroed(m_rows * q_dim * 2).unwrap();
            gate_mul_rot_in(&h_in, &gate_proj, &ao, w.suh_buf(), &mut xh, rows, heads, hidden, head_dim, true, &st).unwrap();
            let mut ws_ref = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut ws_got = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut y_ref = DevBuf::zeroed(rows * hidden * 2).unwrap();
            let mut y_got = DevBuf::zeroed(rows * hidden * 2).unwrap();
            w.forward_plan(&ao_gated, &mut y_ref, rows, 1, 4, &mut ws_ref, &st).unwrap();
            w.forward_plan_prerotated(&xh, &mut y_got, rows, 1, 4, &mut ws_got, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(y_got.to_vec::<u16>().unwrap(), y_ref.to_vec::<u16>().unwrap(), "gate_mul_rot_in rows={rows}");
        }
    }

    // 5 & 6. conv7_tree_rot_in and conv7_forward_rot_in vs unfused conv7_tree / conv7_forward + forward_plan
    {
        let ch = 512usize;
        let w = make_k2_layer(ch, 256, 16, Codebook::Mul1, false, 9501);
        let mut rng = Rng::new(0x9501_3344);
        let conv_w = up16(&rng.bf16s(ch * CONV_K));
        let state0_v = rng.bf16s(CONV_STATE * ch);
        let slots_d = DevBuf::from_slice(&[0i32]).unwrap();
        let off_d = DevBuf::from_slice(&[0i32]).unwrap();
        for &rows in &rows_list {
            let m_rows = rows.div_ceil(16) * 16;
            let bcx = up16(&rng.bf16s(rows * 3 * ch));
            let parents_v: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
            let parents_d = DevBuf::from_slice(&parents_v).unwrap();
            let cstate = up16(&state0_v);

            // conv7_tree_rot_in
            let mut y_tree = DevBuf::zeroed(rows * ch * 2).unwrap();
            conv7_tree(&bcx, &conv_w, &cstate, &parents_d, &mut y_tree, rows, ch, 0, 1, &st).unwrap();
            let mut xh_tree = DevBuf::zeroed(m_rows * ch * 2).unwrap();
            conv7_tree_rot_in(&bcx, &conv_w, &cstate, &parents_d, w.suh_buf(), &mut xh_tree, rows, ch, 0, 1, true, &st).unwrap();

            // conv7_forward_rot_in
            let len_d = DevBuf::from_slice(&[rows as i32]).unwrap();
            let mut st_ref = up16(&state0_v);
            let mut st_got = up16(&state0_v);
            let mut y_fwd = DevBuf::zeroed(rows * ch * 2).unwrap();
            let mut y_unused = DevBuf::zeroed(rows * ch * 2).unwrap();
            let mut xh_fwd = DevBuf::zeroed(m_rows * ch * 2).unwrap();
            conv7_forward(&bcx, &conv_w, &mut st_ref, &mut y_fwd, None, &slots_d, &off_d, &len_d, 1, ch, 1, &st).unwrap();
            conv7_forward_rot_in(
                &bcx,
                &conv_w,
                &mut st_got,
                &mut y_unused,
                None,
                &slots_d,
                &off_d,
                &len_d,
                w.suh_buf(),
                &mut xh_fwd,
                1,
                rows,
                ch,
                1,
                true,
                &st,
            )
            .unwrap();

            let mut ws_ref = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut ws_got = DevBuf::zeroed(w.workspace_bytes_plan(rows, 1).max(64)).unwrap();
            let mut out_ref = DevBuf::zeroed(rows * 256 * 2).unwrap();
            let mut out_tree = DevBuf::zeroed(rows * 256 * 2).unwrap();
            let mut out_fwd = DevBuf::zeroed(rows * 256 * 2).unwrap();
            w.forward_plan(&y_tree, &mut out_ref, rows, 1, 4, &mut ws_ref, &st).unwrap();
            w.forward_plan_prerotated(&xh_tree, &mut out_tree, rows, 1, 4, &mut ws_got, &st).unwrap();
            w.forward_plan_prerotated(&xh_fwd, &mut out_fwd, rows, 1, 4, &mut ws_got, &st).unwrap();
            st.sync().unwrap();
            assert_eq!(out_tree.to_vec::<u16>().unwrap(), out_ref.to_vec::<u16>().unwrap(), "conv7_tree_rot_in rows={rows}");
            assert_eq!(out_fwd.to_vec::<u16>().unwrap(), out_ref.to_vec::<u16>().unwrap(), "conv7_forward_rot_in rows={rows}");
            assert_eq!(
                st_got.to_vec::<u16>().unwrap(),
                st_ref.to_vec::<u16>().unwrap(),
                "conv7_forward_rot_in state rows={rows}"
            );
        }
    }
}

#[test]
fn grouped_linear_33_to_64_gpu_bit_identical_to_serial() {
    let Some(st) = gpu() else { return };
    let rows_list = [33usize, 48, 49, 64];
    for (k2, cb, sk, wk, ns) in [
        (16usize, Codebook::Mul1, 4usize, 4usize, vec![512usize, 256, 256]), // QKV-like triple (sk > 1)
        (16usize, Codebook::Mul1, 1usize, 4usize, vec![512usize, 512]),      // FFN w1+w3 pair (sk == 1)
        (8usize, Codebook::Mcg, 4usize, 8usize, vec![256usize, 256]),        // 4-bit WK=8
    ] {
        let k = 512usize;
        let layers: Vec<Exl3Weights> =
            ns.iter().enumerate().map(|(i, &n)| make_k2_layer(k, n, k2, cb, false, 9600 + (k2 * 10 + i) as u64)).collect();
        let lrefs: Vec<&Exl3Weights> = layers.iter().collect();
        let mut rng = Rng::new(0x9600_5566 + k2 as u64);
        for &m in &rows_list {
            let x = up16(&rng.bf16s(m * k));
            let xs: Vec<&DevBuf> = vec![&x; layers.len()];
            let mut ys_grp: Vec<DevBuf> = ns.iter().map(|&n| DevBuf::zeroed(m * n * 2).unwrap()).collect();
            let mut ws_grp = DevBuf::zeroed(batch_workspace_bytes_plan(&lrefs, m, sk).max(64)).unwrap();
            {
                let mut yrefs: Vec<&mut DevBuf> = ys_grp.iter_mut().collect();
                forward_batch_plan(&lrefs, &xs, &mut yrefs, m, sk, wk, &mut ws_grp, &st).unwrap();
            }
            // Also test forward_batch_plan_prerotated using rmsnorm_rot_in-produced fragment inputs
            let gamma = bf16_gamma(k, 9650);
            let m_rows = m.div_ceil(16) * 16;
            let mut normed = DevBuf::zeroed(m * k * 2).unwrap();
            rmsnorm(&x, &gamma, &mut normed, m, k, RMS_EPS, &st).unwrap();
            let mut xhs: Vec<DevBuf> = Vec::with_capacity(layers.len());
            for w in &layers {
                let mut xh = DevBuf::zeroed(m_rows * k * 2).unwrap();
                rmsnorm_rot_in(&x, &gamma, w.suh_buf(), &mut xh, m, k, RMS_EPS, true, &st).unwrap();
                xhs.push(xh);
            }
            let xhrefs: Vec<&DevBuf> = xhs.iter().collect();
            let mut ys_pre: Vec<DevBuf> = ns.iter().map(|&n| DevBuf::zeroed(m * n * 2).unwrap()).collect();
            {
                let mut yrefs: Vec<&mut DevBuf> = ys_pre.iter_mut().collect();
                forward_batch_plan_prerotated(&lrefs, &xhrefs, &mut yrefs, m, sk, wk, &mut ws_grp, &st).unwrap();
            }

            for (i, w) in layers.iter().enumerate() {
                let mut ws_s = DevBuf::zeroed(w.workspace_bytes_plan(m, sk).max(64)).unwrap();
                let mut y_ref = DevBuf::zeroed(m * w.n * 2).unwrap();
                let mut y_pre_ref = DevBuf::zeroed(m * w.n * 2).unwrap();
                w.forward_plan(&x, &mut y_ref, m, sk, wk, &mut ws_s, &st).unwrap();
                w.forward_plan(&normed, &mut y_pre_ref, m, sk, wk, &mut ws_s, &st).unwrap();
                st.sync().unwrap();
                assert_eq!(
                    ys_grp[i].to_vec::<u16>().unwrap(),
                    y_ref.to_vec::<u16>().unwrap(),
                    "forward_batch_plan k2={k2} sk={sk} wk={wk} m={m} layer={i}"
                );
                assert_eq!(
                    ys_pre[i].to_vec::<u16>().unwrap(),
                    y_pre_ref.to_vec::<u16>().unwrap(),
                    "forward_batch_plan_prerotated k2={k2} sk={sk} wk={wk} m={m} layer={i}"
                );
            }
        }
    }
}

#[test]
fn gqa_tree_mma_shared_chain_gpu_is_0_ulp_bit_identical_to_per_row() {
    let Some(st) = gpu() else { return };
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let kv_stride = KV_HEADS * HEAD_DIM;
    let q_stride = HEADS * HEAD_DIM;

    let build_path_table = |parents: &[i32]| -> (Vec<usize>, Vec<i32>) {
        let n = parents.len();
        let mut depths = vec![0usize; n];
        let mut pt = vec![-1i32; n * PATH_STRIDE];
        for i in 0..n {
            if i > 0 {
                depths[i] = depths[parents[i] as usize] + 1;
            }
            let mut chain = Vec::new();
            let mut cur = i as i32;
            while cur >= 0 {
                chain.push(cur);
                cur = parents[cur as usize];
            }
            chain.reverse();
            for (d, &node) in chain.iter().enumerate() {
                pt[i * PATH_STRIDE + d] = node;
            }
        }
        (depths, pt)
    };

    // Four required regimes: (label, ring, window, ctx_len, branching)
    let cases = [
        ("full_chain", false, 0usize, 64usize, false),
        ("full_branching_tree", false, 0usize, 64usize, true),
        ("swa_ring_chain", true, 256usize, 300usize, false),
        ("swa_ring_branching", true, 256usize, 300usize, true),
        ("full_straddle_ctx24_chain", false, 0usize, 24usize, false),
        ("full_straddle_ctx24_tree", false, 0usize, 24usize, true),
        ("swa_straddle_ctx24_chain", true, 256usize, 24usize, false),
    ];

    for (ci, &(label, ring, window, ctx_len, branching)) in cases.iter().enumerate() {
        let mut rng = Rng::new(0x9700_0001 + ci as u64 * 997);
        for &rows in &[33usize, 48, 49, 64] {
            let parents: Vec<i32> = if !branching {
                (0..rows as i32).map(|i| i - 1).collect()
            } else {
                let mut p = vec![-1i32; rows];
                for i in 1..rows {
                    // Mix long shared prefixes (hitting same_tree_blk) and branches (falling back per-row)
                    p[i] = if i % 7 == 0 { (rng.next_u64() as usize % i) as i32 } else { (i - 1) as i32 };
                }
                p
            };
            let (depths, path_table) = build_path_table(&parents);
            let max_depth = *depths.iter().max().unwrap_or(&0);
            let q_v = rng.bf16s(rows * q_stride);
            let tree_k_v = rng.bf16s(rows * kv_stride);
            let tree_v_v = rng.bf16s(rows * kv_stride);
            let committed_k_v = rng.bf16s(ctx_len * kv_stride);
            let committed_v_v = rng.bf16s(ctx_len * kv_stride);

            // Pack committed KV into paged (full) or ring (SWA) layout for slot 0
            let max_pages = (ctx_len + max_depth + 1).div_ceil(PAGE_TOKENS).max(2);
            let (k_cache_v, v_cache_v, bt_v) = if ring {
                let mut kc = vec![0u16; RING_TOKENS * kv_stride];
                let mut vc = vec![0u16; RING_TOKENS * kv_stride];
                for p in 0..ctx_len {
                    let s = p % RING_TOKENS;
                    kc[s * kv_stride..(s + 1) * kv_stride].copy_from_slice(&committed_k_v[p * kv_stride..(p + 1) * kv_stride]);
                    vc[s * kv_stride..(s + 1) * kv_stride].copy_from_slice(&committed_v_v[p * kv_stride..(p + 1) * kv_stride]);
                }
                (kc, vc, Vec::new())
            } else {
                let mut kc = vec![0u16; max_pages * PAGE_TOKENS * kv_stride];
                let mut vc = vec![0u16; max_pages * PAGE_TOKENS * kv_stride];
                for p in 0..ctx_len {
                    kc[p * kv_stride..(p + 1) * kv_stride].copy_from_slice(&committed_k_v[p * kv_stride..(p + 1) * kv_stride]);
                    vc[p * kv_stride..(p + 1) * kv_stride].copy_from_slice(&committed_v_v[p * kv_stride..(p + 1) * kv_stride]);
                }
                let bt: Vec<i32> = (0..max_pages as i32).collect();
                (kc, vc, bt)
            };

            let q_d = up16(&q_v);
            let tk_d = up16(&tree_k_v);
            let tv_d = up16(&tree_v_v);
            let kc_d = up16(&k_cache_v);
            let vc_d = up16(&v_cache_v);
            let bt_d = if ring { None } else { Some(DevBuf::from_slice(&bt_v).unwrap()) };
            let slots_d = DevBuf::from_slice(&vec![0i32; rows]).unwrap();
            let pos_v: Vec<i32> = depths.iter().map(|&d| (ctx_len + d) as i32).collect();
            let pos_d = DevBuf::from_slice(&pos_v).unwrap();
            let pt_d = DevBuf::from_slice(&path_table).unwrap();
            let mut out_tree = DevBuf::zeroed(rows * q_stride * 2).unwrap();
            let mut ws = DevBuf::zeroed(gqa_attn_tree_mma_workspace_bytes(rows, HEADS, HEAD_DIM)).unwrap();

            gqa_attn_tree_mma(
                &q_d,
                &kc_d,
                &vc_d,
                bt_d.as_ref(),
                Some(&slots_d),
                &pos_d,
                Some(&tk_d),
                Some(&tv_d),
                Some(&pt_d),
                &mut out_tree,
                rows,
                HEADS,
                KV_HEADS,
                HEAD_DIM,
                window,
                max_pages,
                1,
                ctx_len,
                ring,
                scale,
                &mut ws,
                &st,
            )
            .unwrap();
            st.sync().unwrap();
            let got_all = out_tree.to_vec::<u16>().unwrap();

            // Compare representative rows (including row 0, tile boundaries 15/16/31/32/47/48, and rows-1)
            // against single-row serial gqa_attn_tree_mma (which never takes the multi-row shared-chain path)
            // with that exact row's ancestor chain committed in KV cache: MUST be 0-ULP bit-identical!
            let mut check_rows: Vec<usize> = vec![0, 1, 15, 16, 17, 31, 32, rows - 1];
            if rows > 48 {
                check_rows.push(47);
                check_rows.push(48);
            }
            check_rows.sort_unstable();
            check_rows.dedup();
            let mut ws1 = DevBuf::zeroed(gqa_attn_tree_mma_workspace_bytes(1, HEADS, HEAD_DIM)).unwrap();
            let slot1_d = DevBuf::from_slice(&[0i32]).unwrap();
            for r in check_rows {
                let mut kc1 = k_cache_v.clone();
                let mut vc1 = v_cache_v.clone();
                for d in 0..=depths[r] {
                    let node = path_table[r * PATH_STRIDE + d] as usize;
                    let p = ctx_len + d;
                    let dst = if ring { p % RING_TOKENS } else { p };
                    kc1[dst * kv_stride..(dst + 1) * kv_stride]
                        .copy_from_slice(&tree_k_v[node * kv_stride..(node + 1) * kv_stride]);
                    vc1[dst * kv_stride..(dst + 1) * kv_stride]
                        .copy_from_slice(&tree_v_v[node * kv_stride..(node + 1) * kv_stride]);
                }
                let kc1_d = up16(&kc1);
                let vc1_d = up16(&vc1);
                let q1_d = up16(&q_v[r * q_stride..(r + 1) * q_stride]);
                let pos1_d = DevBuf::from_slice(&[(ctx_len + depths[r]) as i32]).unwrap();
                let mut out1 = DevBuf::zeroed(q_stride * 2).unwrap();
                gqa_attn_tree_mma(
                    &q1_d,
                    &kc1_d,
                    &vc1_d,
                    bt_d.as_ref(),
                    Some(&slot1_d),
                    &pos1_d,
                    None,
                    None,
                    None,
                    &mut out1,
                    1,
                    HEADS,
                    KV_HEADS,
                    HEAD_DIM,
                    window,
                    max_pages,
                    1,
                    ctx_len + depths[r] + 1,
                    ring,
                    scale,
                    &mut ws1,
                    &st,
                )
                .unwrap();
                st.sync().unwrap();
                let want = out1.to_vec::<u16>().unwrap();
                let got = &got_all[r * q_stride..(r + 1) * q_stride];
                assert_eq!(
                    got,
                    want.as_slice(),
                    "gqa_attn_tree_mma shared-chain != per-row serial ({label}, rows={rows}, row={r})"
                );
            }
        }
    }
}
