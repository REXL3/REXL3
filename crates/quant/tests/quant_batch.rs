//! Batched quantization (`core::quantize_batch`): each tensor of a batch comes out bit for bit as `core::quantize` gives
//! it alone, over shared and distinct factors, both block orders, remainder spans and mixed shapes. GPU tests print
//! `not run` without a device, except the CPU check of the round size.

mod common;

use common::{dense_prepared, device, off_block_max, same_output, weights};
use gb_quant::core::dev::Gpu;
use gb_quant::core::{
    batch_bytes_per_tensor, batch_round_size, quantize, quantize_batch, signs, BatchItem, Options, Prepared, Tensor,
};

#[test]
fn a_batch_round_takes_half_the_free_memory_and_at_least_one_tensor() {
    let per = batch_bytes_per_tensor(512, 256, false);
    assert_eq!(per, 512 * 256 * 22 + 512 * 512 * 4);
    assert_eq!(batch_bytes_per_tensor(512, 256, true), 512 * 256 * 22);
    assert_eq!(batch_round_size(0, 512, 256, false), 1);
    assert_eq!(batch_round_size(per, 512, 256, false), 1);
    assert_eq!(batch_round_size(20 * per + 1, 512, 256, false), 10);
    assert!(batch_round_size(1 << 34, 512, 256, true) > batch_round_size(1 << 34, 512, 256, false));
}

/// Quantizes `items` one at a time and as a batch and compares every output field.
fn batch_equals_sequence(g: &mut Gpu, items: &[BatchItem<'_>], opts: &Options, label: &str) {
    let batch = quantize_batch(g, items, opts).unwrap();
    assert_eq!(batch.len(), items.len());
    for (i, ((prep, t, sv), out)) in items.iter().zip(&batch).enumerate() {
        let one = quantize(g, prep, t, sv, opts).unwrap();
        same_output(&one, out, &format!("{label}, tensor {i}"));
    }
}

#[test]
fn a_batch_quantizes_each_tensor_as_quantize_does() {
    let Some(mut g) = device() else { return };
    let (k, n) = (512, 256);
    let opts = Options::new(2.0);
    let preps: Vec<Prepared> = (0..3).map(|s| dense_prepared(&g, 3 + s, k, &opts)).collect();
    for p in &preps {
        let Some((Some(order), Some(l))) = &p.energy else { panic!("no energy order") };
        assert!(!order.is_identity(), "the test Hessians must give a non-identity block order");
        assert!(off_block_max(&l.to_host(&g).unwrap(), k) > 1e-2, "the factor must carry feedback");
    }
    let w: Vec<Vec<f32>> = (0..5).map(|s| weights(40 + s, k, n)).collect();
    let sv: Vec<Vec<f32>> = (0..5).map(|s| signs(9, 100 + s, n)).collect();
    // distinct factors (each tensor its own, two tensors sharing the first): one factor per tensor
    let items: Vec<BatchItem> = (0..5).map(|i| (&preps[i % 3], Tensor::host(&w[i], k, n), sv[i].as_slice())).collect();
    batch_equals_sequence(&mut g, &items, &opts, "energy order, distinct factors");
    // one Hessian for the whole batch: the shared factor
    let items: Vec<BatchItem> = (0..4).map(|i| (&preps[1], Tensor::host(&w[i], k, n), sv[i].as_slice())).collect();
    batch_equals_sequence(&mut g, &items, &opts, "energy order, shared factor");
}

#[test]
fn a_batch_rounds_remainder_spans_mixed_shapes_and_single_tensors_as_quantize_does() {
    let Some(mut g) = device() else { return };
    let mut opts = Options::parity(4.0);
    opts.buf_rows = 256;
    let (k1, k2, n) = (384, 512, 256);
    assert_ne!(k1 % opts.buf_rows, 0, "the 384-row tensors must end in a remainder span");
    let p1 = dense_prepared(&g, 7, k1, &opts);
    let p2 = dense_prepared(&g, 8, k2, &opts);
    let p3 = dense_prepared(&g, 9, k1, &opts);
    let w1: Vec<Vec<f32>> = (0..3).map(|s| weights(60 + s, k1, n)).collect();
    let w2: Vec<Vec<f32>> = (0..2).map(|s| weights(70 + s, k2, n)).collect();
    let sv: Vec<Vec<f32>> = (0..5).map(|s| signs(9, 200 + s, n)).collect();
    // shapes interleaved, the 384-row group with two Hessians, the 512-row group with one
    let items: Vec<BatchItem> = vec![
        (&p1, Tensor::host(&w1[0], k1, n), sv[0].as_slice()),
        (&p2, Tensor::host(&w2[0], k2, n), sv[1].as_slice()),
        (&p3, Tensor::host(&w1[1], k1, n), sv[2].as_slice()),
        (&p1, Tensor::host(&w1[2], k1, n), sv[3].as_slice()),
        (&p2, Tensor::host(&w2[1], k2, n), sv[4].as_slice()),
    ];
    batch_equals_sequence(&mut g, &items, &opts, "reference order, 256-row buffers");
    batch_equals_sequence(&mut g, &items[..1], &opts, "a batch of one");
    assert!(quantize_batch(&mut g, &[], &opts).unwrap().is_empty());
}

#[test]
fn a_batch_checks_every_tensor_before_it_starts() {
    let Some(mut g) = device() else { return };
    let (k, n) = (256, 128);
    let no_refit = Options { refit: false, ..Options::new(2.0) };
    let prep = dense_prepared(&g, 3, k, &no_refit);
    let w = weights(1, k, n);
    let sv = signs(9, 1, n);
    let short = signs(9, 2, n - 1);
    let ok = |i| (&prep, Tensor::host(&w, k, n), if i == 1 { short.as_slice() } else { sv.as_slice() });
    // a wrong sign count on the second tensor
    assert!(quantize_batch(&mut g, &[ok(0), ok(1)], &no_refit).is_err());
    // a Hessian prepared without the refit the options ask for
    let items: Vec<BatchItem> = vec![ok(0), ok(0)];
    assert!(quantize_batch(&mut g, &items, &Options::new(2.0)).is_err());
    // a Hessian of another width
    let other = dense_prepared(&g, 4, 384, &no_refit);
    let items: Vec<BatchItem> = vec![ok(0), (&other, Tensor::host(&w, k, n), sv.as_slice())];
    assert!(quantize_batch(&mut g, &items, &no_refit).is_err());
    assert_eq!(quantize_batch(&mut g, &items[..1], &no_refit).unwrap().len(), 1);
}
