//! The C ABI (`src/ffi.rs`, `include/rexl3_quant.h`): the header declares what the library exports, and a round trip
//! through device pointers gives what the Rust API gives, including the decoded weight and the uncalibrated reason.

mod common;

use common::{dense_h_sum, device, uniform};
use gb_cuda::rt::DevBuf;
use gb_quant::core::{self, Options, Tensor};
use gb_quant::ffi;
use std::ffi::c_char;

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn the_header_declares_every_exported_function_and_nothing_else() {
    let src = std::fs::read_to_string(root().join("src/ffi.rs")).unwrap();
    let header = std::fs::read_to_string(root().join("include/rexl3_quant.h")).unwrap();
    let names = |text: &str, before: &str| -> std::collections::BTreeSet<String> {
        text.match_indices("rexl3_quant_")
            .filter(|(i, _)| text[..*i].ends_with(before))
            .map(|(i, _)| text[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect())
            .collect()
    };
    let exported = names(&src, "fn ");
    let declared: std::collections::BTreeSet<String> =
        names(&header, " ").into_iter().chain(names(&header, "*")).filter(|n| header.contains(&format!("{n}("))).collect();
    assert!(exported.len() >= 9, "{exported:?}");
    assert_eq!(exported, declared);
    assert!(header.contains(&format!("#define REXL3_QUANT_ABI_VERSION {}u", ffi::ABI_VERSION)));
    for (code, name) in [(0, "CALIBRATED"), (1, "NO_ROWS"), (2, "DEGENERATE_DIAGONAL"), (3, "NOT_POSITIVE_DEFINITE")] {
        assert!(header.contains(&format!("#define REXL3_QUANT_{name} {code}")), "{name}");
    }
}

fn last_error(ctx: *const ffi::QuantCtx) -> String {
    let mut buf: Vec<c_char> = vec![0; 512];
    let n = unsafe { ffi::rexl3_quant_last_error(ctx, buf.as_mut_ptr(), buf.len()) };
    let bytes: Vec<u8> = buf.iter().take(n.min(511)).map(|c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn a_device_round_trip_gives_what_the_rust_api_gives() {
    let Some(_) = device() else { return };
    // the ABI's context runs cuBLAS default math, so the reference does too
    let g = core::dev::Gpu::new(gb_quant::gpu::cublas::MathMode::Default).unwrap();
    let (k, n) = (256usize, 256usize);
    let mut err: Vec<c_char> = vec![0; 256];
    let ctx = unsafe { ffi::rexl3_quant_ctx_create(0, err.as_mut_ptr(), err.len()) };
    assert!(!ctx.is_null());

    let h = dense_h_sum(3, k, 2 * k);
    let su = core::signs(7, 0, k);
    let h_dev = DevBuf::from_slice(&h).unwrap();
    let warm =
        unsafe { ffi::rexl3_quant_prepare_dev(ctx, h_dev.ptr() as *const f32, k, (2 * k) as u64, su.as_ptr(), 0.025, 1, 1) };
    let cold = unsafe { ffi::rexl3_quant_prepare_dev(ctx, std::ptr::null(), k, 0, su.as_ptr(), 0.025, 1, 1) };
    assert!(!warm.is_null() && !cold.is_null(), "{}", last_error(ctx));
    assert_eq!(unsafe { ffi::rexl3_quant_prepared_uncalibrated(warm) }, 0);
    assert_eq!(unsafe { ffi::rexl3_quant_prepared_uncalibrated(cold) }, 1);

    let ws: Vec<Vec<f32>> = (0..3).map(|s| uniform(40 + s, k * n).iter().map(|v| v * 0.02).collect()).collect();
    let svs: Vec<Vec<f32>> = (0..3).map(|s| core::signs(7, 10 + s, n)).collect();
    let w_dev: Vec<DevBuf> = ws.iter().map(|w| DevBuf::from_slice(w).unwrap()).collect();
    let preps = [warm as *const core::Prepared, cold as *const core::Prepared, warm as *const core::Prepared];
    let w_ptrs: Vec<*const f32> = w_dev.iter().map(|b| b.ptr() as *const f32).collect();
    let sv_ptrs: Vec<*const f32> = svs.iter().map(|v| v.as_ptr()).collect();
    let words = k / 16 * (n / 16) * 16 * 4;
    let trellis_dev: Vec<DevBuf> = (0..3).map(|_| DevBuf::zeroed(words * 2).unwrap()).collect();
    let trellis_ptrs: Vec<*mut i16> = trellis_dev.iter().map(|b| b.ptr() as *mut i16).collect();
    let mut suh = vec![vec![0u16; k]; 3];
    let mut svh = vec![vec![0u16; n]; 3];
    let suh_ptrs: Vec<*mut u16> = suh.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let svh_ptrs: Vec<*mut u16> = svh.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let mut proxy = [f64::NAN; 3];
    let mut uncal = [-1i32; 3];

    // the Rust API on the same inputs: Hessians prepared from the host copy, weights from the device
    let opts = Options::new(4.0);
    let warm_rs = core::prepare(&g, Some(&h), k, (2 * k) as u64, &su, &opts).unwrap();
    let cold_rs = core::prepare(&g, None, k, 0, &su, &opts).unwrap();
    let mut g = g;
    let mats: Vec<core::dev::Mat> = ws.iter().map(|w| core::dev::Mat::from_host(w, k, n).unwrap()).collect();
    let items: Vec<core::DeviceItem> = vec![
        (&warm_rs, &mats[0], svs[0].as_slice()),
        (&cold_rs, &mats[1], svs[1].as_slice()),
        (&warm_rs, &mats[2], svs[2].as_slice()),
    ];
    let want = core::quantize_batch_device(&mut g, &items, &opts, true).unwrap();
    // and quantize_batch_device agrees with quantize on host tensors
    for (b, (out, _)) in want.iter().enumerate() {
        let one = core::quantize(&mut g, items[b].0, &Tensor::host(&ws[b], k, n), &svs[b], &opts).unwrap();
        assert_eq!((&one.trellis, &one.suh, &one.svh), (&out.trellis, &out.suh, &out.svh), "tensor {b}");
    }

    for transpose in [0i32, 1] {
        let dec_dev: Vec<DevBuf> = (0..3).map(|_| DevBuf::zeroed(k * n * 2).unwrap()).collect();
        let dec_ptrs: Vec<*mut u16> = dec_dev.iter().map(|b| b.ptr() as *mut u16).collect();
        let rc = unsafe {
            ffi::rexl3_quant_encode_batch_dev(
                ctx,
                3,
                preps.as_ptr(),
                w_ptrs.as_ptr(),
                sv_ptrs.as_ptr(),
                k,
                n,
                4.0,
                128,
                1,
                2,
                0,
                1,
                1,
                0,
                trellis_ptrs.as_ptr(),
                suh_ptrs.as_ptr(),
                svh_ptrs.as_ptr(),
                dec_ptrs.as_ptr(),
                proxy.as_mut_ptr(),
                1,
                transpose,
                uncal.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "{}", last_error(ctx));
        assert_eq!(uncal, [0, 1, 0]);
        for (b, (out, dec)) in want.iter().enumerate() {
            let tr: Vec<i16> = trellis_dev[b].to_vec().unwrap();
            assert_eq!(&tr[..words], &out.trellis[..], "tensor {b}: trellis");
            assert_eq!(suh[b], out.suh, "tensor {b}: suh");
            assert_eq!(svh[b], out.svh, "tensor {b}: svh");
            assert_eq!(proxy[b].to_bits(), out.proxy_err.to_bits(), "tensor {b}: proxy");
            let dec = dec.as_ref().unwrap().to_host(&g).unwrap();
            let got: Vec<u16> = dec_dev[b].to_vec().unwrap();
            for i in 0..k {
                for j in 0..n {
                    let at = if transpose == 1 { j * k + i } else { i * n + j };
                    assert_eq!(got[at], core::dev::f32_to_bf16(dec[i * n + j]), "tensor {b} ({i}, {j}) transpose {transpose}");
                }
            }
            // the decoded weight is the weight, to 4-bit accuracy
            let (num, den) = dec
                .iter()
                .zip(&ws[b])
                .fold((0f64, 0f64), |(a, d), (q, w)| (a + ((q - w) as f64).powi(2), d + (*w as f64).powi(2)));
            assert!(num / den < 0.05, "tensor {b}: decoded relative error {}", num / den);
        }
    }

    // host weights and host trellis (ptrs_are_device 0) give the same tensors
    let w_host: Vec<*const f32> = ws.iter().map(|w| w.as_ptr()).collect();
    let mut tr_host = vec![vec![0i16; words]; 3];
    let tr_host_ptrs: Vec<*mut i16> = tr_host.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let rc = unsafe {
        ffi::rexl3_quant_encode_batch_dev(
            ctx,
            3,
            preps.as_ptr(),
            w_host.as_ptr(),
            sv_ptrs.as_ptr(),
            k,
            n,
            4.0,
            128,
            1,
            2,
            0,
            1,
            1,
            0,
            tr_host_ptrs.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0, "{}", last_error(ctx));
    for (b, (out, _)) in want.iter().enumerate() {
        assert_eq!(tr_host[b], out.trellis, "tensor {b}: trellis from host weights");
    }

    // a bad call fails with a reason and leaves the context usable
    let rc = unsafe {
        ffi::rexl3_quant_encode_batch_dev(
            ctx,
            3,
            preps.as_ptr(),
            w_ptrs.as_ptr(),
            sv_ptrs.as_ptr(),
            k,
            n,
            4.0,
            8,
            1,
            2,
            0,
            1,
            1,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            1,
            0,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, -1);
    assert!(last_error(ctx).contains("buf_rows 8"), "{}", last_error(ctx));
    let bad = unsafe { ffi::rexl3_quant_prepare_dev(ctx, std::ptr::null(), 100, 0, su.as_ptr(), 0.025, 1, 1) };
    assert!(bad.is_null() && last_error(ctx).contains("k 100"));

    // FP8 through the ABI: the host table times the block scale
    let codes: Vec<u8> = (0..=255u8).collect();
    let scale = [2.0f32, 0.5];
    let (fp8_dev, scale_dev, out_dev) =
        (DevBuf::from_slice(&codes).unwrap(), DevBuf::from_slice(&scale).unwrap(), DevBuf::zeroed(256 * 4).unwrap());
    let rc = unsafe {
        ffi::rexl3_quant_dequant_fp8_dev(
            ctx,
            fp8_dev.ptr() as *const u8,
            scale_dev.ptr() as *const f32,
            out_dev.ptr() as *mut f32,
            2,
            128,
            1,
            128,
        )
    };
    assert_eq!(rc, 0, "{}", last_error(ctx));
    let got: Vec<f32> = out_dev.to_vec().unwrap();
    let table = gb_quant::fp8::e4m3fn_table();
    for (i, v) in got.iter().enumerate() {
        let want = table[i] * scale[i / 128];
        assert!(if want.is_nan() { v.is_nan() } else { v.to_bits() == want.to_bits() }, "code {i:#04x}");
    }

    unsafe {
        ffi::rexl3_quant_prepared_destroy(warm);
        ffi::rexl3_quant_prepared_destroy(cold);
        ffi::rexl3_quant_ctx_destroy(ctx);
    }
}
