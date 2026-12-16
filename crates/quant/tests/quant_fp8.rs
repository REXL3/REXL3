//! Block-scaled FP8 (E4M3FN) source weights (`gb_quant::fp8`): the host decode of all 256 codes against the codes'
//! fields (CPU, so `ci` runs it), and the device decode against the host table times the block scale (GPU; `not run`
//! without a device).

use gb_quant::core::dev::{upload, Gpu};
use gb_quant::fp8::{dequant_e4m3_blocks, e4m3fn_table, scale_count};

/// The f32 bit pattern of an E4M3FN code, assembled from its fields (independent of the arithmetic above).
fn bits_from_fields(b: u8) -> Option<u32> {
    let s = ((b >> 7) as u32) << 31;
    let (e, m) = (((b >> 3) & 0x0f) as u32, (b & 0x07) as u32);
    match (e, m) {
        (0x0f, 0x07) => None,
        (0, 0) => Some(s),
        (0, m) => {
            // m * 2^-9 = 1.f * 2^(p - 9), p the top bit of m
            let p = 31 - m.leading_zeros();
            Some(s | ((127 + p - 9) << 23) | ((m - (1 << p)) << (23 - p)))
        }
        (e, m) => Some(s | ((e + 127 - 7) << 23) | (m << 20)),
    }
}

#[test]
fn every_e4m3fn_code_decodes_to_its_value() {
    let t = e4m3fn_table();
    for b in 0..=255u8 {
        match bits_from_fields(b) {
            Some(want) => assert_eq!(t[b as usize].to_bits(), want, "code {b:#04x}"),
            None => assert!(t[b as usize].is_nan(), "code {b:#04x}"),
        }
    }
    assert_eq!(t.iter().filter(|v| v.is_nan()).count(), 2);
    assert_eq!((t[0x38], t[0x7e], t[0xfe], t[0x01], t[0x08]), (1.0, 448.0, -448.0, 2f32.powi(-9), 2f32.powi(-6)));
    assert_eq!((t[0x00].to_bits(), t[0x80].to_bits()), (0, 0x8000_0000));
    assert_eq!(t.iter().filter(|v| v.is_finite()).map(|v| v.abs()).fold(0f32, f32::max), 448.0);
}

#[test]
fn scales_cover_partial_blocks() {
    assert_eq!(scale_count(256, 256, 128, 128), 4);
    assert_eq!(scale_count(300, 260, 128, 128), 9);
    assert_eq!(scale_count(1, 1, 128, 128), 1);
}

#[test]
fn the_device_decode_is_the_table_times_the_block_scale() {
    if cfg!(gb_quant_no_cuda) || !gb_cuda::rt::device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let g = Gpu::new(gb_quant::gpu::cublas::MathMode::Pedantic).unwrap();
    let t = e4m3fn_table();
    for (rows, cols, br, bc) in [(300usize, 260usize, 128usize, 128usize), (64, 48, 16, 32), (16, 16, 1, 1)] {
        // every code, many times, in a pattern that is not aligned to the blocks
        let codes: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + i / 256) % 256) as u8).collect();
        let ns = scale_count(rows, cols, br, bc);
        let scales: Vec<f32> = (0..ns).map(|i| 0.5 + 0.37 * i as f32).collect();
        let out = dequant_e4m3_blocks(&g, &upload(&codes).unwrap(), &upload(&scales).unwrap(), rows, cols, br, bc).unwrap();
        let got = out.to_host(&g).unwrap();
        let sc = cols.div_ceil(bc);
        for (i, v) in got.iter().enumerate() {
            let (r, c) = (i / cols, i % cols);
            let want = t[codes[i] as usize] * scales[(r / br) * sc + c / bc];
            if want.is_nan() {
                assert!(v.is_nan(), "({r}, {c})");
            } else {
                assert_eq!(v.to_bits(), want.to_bits(), "({r}, {c}) code {:#04x}", codes[i]);
            }
        }
        let seen: std::collections::BTreeSet<u8> = codes.iter().copied().collect();
        assert_eq!(seen.len(), 256, "{rows} x {cols} covers every code");
    }
    // too few scale bytes or codes are refused before the kernel runs
    let codes = upload(&vec![0u8; 256 * 256]).unwrap();
    assert!(dequant_e4m3_blocks(&g, &codes, &upload(&[1f32; 3]).unwrap(), 256, 256, 128, 128).is_err());
    assert!(dequant_e4m3_blocks(&g, &codes, &upload(&[1f32; 4]).unwrap(), 257, 256, 128, 128).is_err());
    assert!(dequant_e4m3_blocks(&g, &codes, &upload(&[1f32; 4]).unwrap(), 256, 256, 0, 128).is_err());
}
