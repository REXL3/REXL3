//! Attention-private DSV4.1 selection compaction and its row-invariance regression.
use gb_cuda::dsv4_attn::compact_idxs_dev;
use gb_cuda::{device_available, DevBuf, Stream};

/// The shipped selection is 128 window slots plus 512 compressed slots. Exercise the whole stride,
/// including holes on both sides of slot 256 and a second row, rather than only the old 65-slot case.
#[test]
fn gpu_compaction_preserves_order_across_the_shipped_stride() {
    if !device_available() {
        eprintln!("not run: no device");
        return;
    }
    let st = Stream::new().unwrap();
    let (rows, stride) = (2usize, 512 + 128);
    let mut published = vec![-1i32; rows * stride];
    for r in 0..rows {
        for &slot in &[0usize, 1, 17, 127, 128, 255, 256, 511, 512, 639] {
            published[r * stride + slot] = (r * 1000 + slot) as i32;
        }
        // Internal holes are not just a short-row phenomenon.
        published[r * stride + 18] = r as i32 + 10;
    }
    let src = DevBuf::from_slice(&published).unwrap();
    let mut dst = DevBuf::zeroed(rows * stride * 4).unwrap();
    compact_idxs_dev(&src, &mut dst, rows, stride, stride, stride, &st).unwrap();
    st.sync().unwrap();
    let got: Vec<i32> = dst.to_vec().unwrap();
    for r in 0..rows {
        let want: Vec<i32> = published[r * stride..(r + 1) * stride].iter().copied().filter(|&v| v >= 0).collect();
        assert_eq!(&got[r * stride..r * stride + want.len()], want, "row {r} order");
        assert!(got[r * stride + want.len()..(r + 1) * stride].iter().all(|&v| v == -1), "row {r} tail");
    }
    assert_eq!(src.to_vec::<i32>().unwrap(), published, "published selection mutated");

    // The safe launcher checks buffer geometry before converting launch dimensions to i32.
    let mut short = DevBuf::zeroed(4).unwrap();
    assert!(compact_idxs_dev(&src, &mut short, rows, stride, stride, stride, &st).is_err());
    assert!(compact_idxs_dev(&src, &mut dst, rows, stride + 1, stride, stride, &st).is_err());
    assert!(compact_idxs_dev(&src, &mut dst, usize::MAX, 0, stride, stride, &st).is_err());
}

/// A 64-row prefill used to put the compressed key at slot 64 while a one-row call put it at slot 1.
/// After compaction both rows attend `[window 0, compressed 0]` in one 16-key reduction tile, so the
/// tensor-core attention output must be bit-identical even though the combined-plane offsets differ.
#[test]
fn gpu_compacted_attention_is_invariant_to_chunk_end_padding() {
    if !device_available() {
        eprintln!("not run: no device");
        return;
    }
    let st = Stream::new().unwrap();
    let (rows, heads, dim, stride) = (64usize, 64usize, 512usize, 65usize);
    let f16 = |x: f32| gb_exl3::f16::f64_to_f16(x as f64);
    let mut q = vec![0u16; rows * heads * dim];
    for (i, v) in q.iter_mut().enumerate() {
        *v = f16((((i * 17 + 3) % 127) as f32 - 63.0) / 127.0);
    }
    let q = DevBuf::from_slice(&q).unwrap();
    let kv_win =
        DevBuf::from_slice(&(0..rows * dim).map(|i| f16((((i * 13 + 7) % 131) as f32 - 65.0) / 131.0)).collect::<Vec<_>>())
            .unwrap();
    let kv_cmp =
        DevBuf::from_slice(&(0..dim).map(|i| f16((((i * 19 + 11) % 137) as f32 - 68.0) / 137.0)).collect::<Vec<_>>()).unwrap();
    let sink = DevBuf::from_slice(&vec![0f32; heads]).unwrap();
    let out_long = DevBuf::zeroed(rows * heads * dim * 2).unwrap();
    let out_short = DevBuf::zeroed(heads * dim * 2).unwrap();

    let mut long = vec![-1i32; rows * stride];
    long[0] = 0;
    long[64] = 64;
    let published = long.clone();
    let long = DevBuf::from_slice(&long).unwrap();
    let mut compacted_idxs = DevBuf::zeroed(rows * stride * 4).unwrap();
    compact_idxs_dev(&long, &mut compacted_idxs, rows, stride, stride, stride, &st).unwrap();
    let short = DevBuf::from_slice(&[0i32, 1]).unwrap();
    let scale = 1.0 / (dim as f32).sqrt();
    gb_cuda::dsv4_kvq4::attn_raw_dev(
        &q,
        &kv_win,
        &kv_cmp,
        rows,
        &sink,
        compacted_idxs.ptr() as *const i32,
        stride,
        stride,
        &out_long,
        rows,
        heads,
        dim,
        gb_cuda::dsv4_kvq4::KvFmt::F16,
        gb_cuda::dsv4_kvq4::KvFmt::F16,
        scale,
        &st,
    )
    .unwrap();
    gb_cuda::dsv4_kvq4::attn_raw_dev(
        &q,
        &kv_win,
        &kv_cmp,
        1,
        &sink,
        short.ptr() as *const i32,
        2,
        2,
        &out_short,
        1,
        heads,
        dim,
        gb_cuda::dsv4_kvq4::KvFmt::F16,
        gb_cuda::dsv4_kvq4::KvFmt::F16,
        scale,
        &st,
    )
    .unwrap();
    st.sync().unwrap();
    let got: Vec<u16> = out_long.to_vec().unwrap();
    let want: Vec<u16> = out_short.to_vec().unwrap();
    assert_eq!(&got[..heads * dim], &want[..], "row zero moved to another reduction tile");

    let compacted: Vec<i32> = compacted_idxs.to_vec().unwrap();
    assert_eq!(&compacted[..4], &[0, 64, -1, -1]);
    assert_eq!(long.to_vec::<i32>().unwrap(), published, "compaction mutated the published selection");
}
