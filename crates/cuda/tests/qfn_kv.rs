//! GPU differential and row-invariance tests for `gb_cuda::qfn_kv` (`Int8` and `Q4` KV caches).
//!
//! Uses deliberately asymmetric K (`~[-0.5, 0.5]`) vs V (`~[-50, 50]`) ranges so any K/V scale aliasing
//! fails loudly, and verifies both NQ = 16 (Qwen4-35B-A3B) and NQ = 24 (Flash-Next) across kv_write,
//! attn_decode, attn_prefill, and qsa_attend.

use gb_cuda::attention::{decode_workspace_bytes_for, AttnShape, BlockTable, RowIndex, HEAD_DIM};
use gb_cuda::qfn_kv::{self, quant_dequant_row_i8_cpu, quant_dequant_row_q4_cpu, QfnKvFmt, QfnPagedKv};
use gb_cuda::qsa::{self, CR, TOPK};
use gb_cuda::{DevBuf, Stream};

fn gpu() -> Option<Stream> {
    if !gb_cuda::device_available() {
        eprintln!("not run: no CUDA device");
        return None;
    }
    Some(Stream::new().expect("cuda stream"))
}

fn f32_to_bf16_u16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn bf16_u16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn det_val(seed: usize, scale: f32) -> f32 {
    let x = ((seed as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 33) as f32;
    ((x / (1u64 << 31) as f32) * 2.0 - 1.0) * scale
}

fn cpu_attend_row(
    q: &[f32], // [D]
    k_dq: &[[f32; HEAD_DIM]],
    v_dq: &[[f32; HEAD_DIM]],
    positions: &[usize],
) -> [f32; HEAD_DIM] {
    let scale = 1.0f32 / 16.0;
    let mut scores = Vec::with_capacity(positions.len());
    let mut mx = f32::NEG_INFINITY;
    for &p in positions {
        let mut dot = 0.0f32;
        for d in 0..HEAD_DIM {
            dot += q[d] * k_dq[p][d];
        }
        let s = dot * scale;
        mx = mx.max(s);
        scores.push(s);
    }
    let mut l = 0.0f32;
    let mut o = [0.0f32; HEAD_DIM];
    for (&p, &s) in positions.iter().zip(&scores) {
        let w = (s - mx).exp();
        l += w;
        for d in 0..HEAD_DIM {
            o[d] += w * v_dq[p][d];
        }
    }
    for v in &mut o {
        *v /= l;
    }
    o
}

fn run_dense_and_qsa_check(shape: AttnShape, fmt: QfnKvFmt) {
    let Some(st) = gpu() else { return };
    let nq = shape.q_heads();
    let nkv = 2usize;
    let grp = nq / nkv;
    let seq_len = 20usize;
    let max_blocks = 4usize;

    // Deliberately asymmetric ranges: K in [-0.4, 0.4], V in [-48, 48]
    let mut k_bf16 = vec![0u16; seq_len * nkv * HEAD_DIM];
    let mut v_bf16 = vec![0u16; seq_len * nkv * HEAD_DIM];
    let mut q_bf16 = vec![0u16; seq_len * nq * HEAD_DIM];
    let mut k_dq = vec![vec![[0.0f32; HEAD_DIM]; seq_len]; nkv];
    let mut v_dq = vec![vec![[0.0f32; HEAD_DIM]; seq_len]; nkv];

    for t in 0..seq_len {
        for h in 0..nkv {
            let mut kr = [0.0f32; HEAD_DIM];
            let mut vr = [0.0f32; HEAD_DIM];
            for d in 0..HEAD_DIM {
                let ku = f32_to_bf16_u16(det_val(t * 997 + h * 313 + d * 7 + 1, 0.4));
                let vu = f32_to_bf16_u16(det_val(t * 1009 + h * 521 + d * 13 + 3, 48.0));
                k_bf16[(t * nkv + h) * HEAD_DIM + d] = ku;
                v_bf16[(t * nkv + h) * HEAD_DIM + d] = vu;
                kr[d] = bf16_u16_to_f32(ku);
                vr[d] = bf16_u16_to_f32(vu);
            }
            match fmt {
                QfnKvFmt::Int8 => {
                    k_dq[h][t] = quant_dequant_row_i8_cpu(&kr).2;
                    v_dq[h][t] = quant_dequant_row_i8_cpu(&vr).2;
                }
                QfnKvFmt::Q4 => {
                    k_dq[h][t] = quant_dequant_row_q4_cpu(&kr).2;
                    v_dq[h][t] = quant_dequant_row_q4_cpu(&vr).2;
                }
                QfnKvFmt::Bf16 => {
                    k_dq[h][t] = kr;
                    v_dq[h][t] = vr;
                }
            }
        }
        for h in 0..nq {
            for d in 0..HEAD_DIM {
                q_bf16[(t * nq + h) * HEAD_DIM + d] = f32_to_bf16_u16(det_val(t * 733 + h * 97 + d * 5 + 11, 1.2));
            }
        }
    }

    let mut kv = QfnPagedKv::with_shape_and_fmt(max_blocks, shape, fmt).unwrap();
    let table = BlockTable::from_host(&[vec![0u32, 1, 2, 3]], max_blocks).unwrap();
    let slots = vec![0i32; seq_len];
    let pos: Vec<i32> = (0..seq_len as i32).collect();
    let idx = RowIndex::from_host(&slots, &pos).unwrap();

    let mut d_k = DevBuf::alloc(k_bf16.len() * 2).unwrap();
    let mut d_v = DevBuf::alloc(v_bf16.len() * 2).unwrap();
    let mut d_q = DevBuf::alloc(q_bf16.len() * 2).unwrap();
    d_k.upload(&k_bf16).unwrap();
    d_v.upload(&v_bf16).unwrap();
    d_q.upload(&q_bf16).unwrap();

    qfn_kv::kv_write(&d_k, &d_v, &idx, &table, &mut kv, seq_len, &st).unwrap();

    // 1. Decode vs CPU mirror
    let mut ws = DevBuf::zeroed(decode_workspace_bytes_for(shape, seq_len, 512)).unwrap();
    let mut d_out_dec = DevBuf::zeroed(q_bf16.len() * 2).unwrap();
    qfn_kv::attn_decode(&d_q, &kv, &table, &idx, seq_len, 512, &mut ws, &mut d_out_dec, &st).unwrap();

    // 2. Prefill vs CPU mirror
    let mut d_out_pf = DevBuf::zeroed(q_bf16.len() * 2).unwrap();
    qfn_kv::attn_prefill(&d_q, &kv, &table, 0, 0, seq_len, &mut d_out_pf, &st).unwrap();

    // 3. QSA sparse attend over selected blocks [0, 2] + tail block for row seq_len - 1
    let last_r = seq_len - 1;
    let mut sel_h = vec![0i32; TOPK];
    sel_h[0] = 0;
    sel_h[1] = 2;
    let mut d_sel = DevBuf::alloc(TOPK * 4).unwrap();
    let mut d_sel_n = DevBuf::alloc(4).unwrap();
    let mut d_rs = DevBuf::alloc(4).unwrap();
    let mut d_rp = DevBuf::alloc(4).unwrap();
    let mut d_q1 = DevBuf::alloc(nq * HEAD_DIM * 2).unwrap();
    let mut d_out_qsa = DevBuf::zeroed(nq * HEAD_DIM * 2).unwrap();
    let mut qsa_ws = DevBuf::zeroed(qsa::attend_workspace_bytes_of(nq, 1, 4)).unwrap();
    d_sel.upload(&sel_h).unwrap();
    d_sel_n.upload(&[2i32]).unwrap();
    d_rs.upload(&[0i32]).unwrap();
    d_rp.upload(&[last_r as i32]).unwrap();
    d_q1.upload(&q_bf16[last_r * nq * HEAD_DIM..(last_r + 1) * nq * HEAD_DIM]).unwrap();
    qfn_kv::qsa_attend(&d_q1, &kv, &table, &d_rs, &d_rp, &d_sel, &d_sel_n, &mut qsa_ws, &mut d_out_qsa, 1, 4, &st).unwrap();

    // 4. Row invariance: decode single row last_r alone vs inside seq_len batch must be bit-identical
    let idx1 = RowIndex::from_host(&[0i32], &[last_r as i32]).unwrap();
    let mut d_out_one = DevBuf::zeroed(nq * HEAD_DIM * 2).unwrap();
    qfn_kv::attn_decode(&d_q1, &kv, &table, &idx1, 1, 512, &mut ws, &mut d_out_one, &st).unwrap();
    st.sync().unwrap();

    let mut h_dec = vec![0u16; q_bf16.len()];
    let mut h_pf = vec![0u16; q_bf16.len()];
    let mut h_one = vec![0u16; nq * HEAD_DIM];
    let mut h_qsa = vec![0u16; nq * HEAD_DIM];
    d_out_dec.download(&mut h_dec).unwrap();
    d_out_pf.download(&mut h_pf).unwrap();
    d_out_one.download(&mut h_one).unwrap();
    d_out_qsa.download(&mut h_qsa).unwrap();

    // Bit-exact row invariance
    let batch_slice = &h_dec[last_r * nq * HEAD_DIM..(last_r + 1) * nq * HEAD_DIM];
    assert_eq!(batch_slice, h_one.as_slice(), "decode row invariance failed ({shape:?}, {fmt:?})");

    // Check decode and prefill against CPU dequantized mirror (asymmetric V ~ [-48, 48] => tol 0.35 BF16 rounding)
    let mut max_dec_err = 0.0f32;
    let mut max_pf_err = 0.0f32;
    for r in 0..seq_len {
        let causal: Vec<usize> = (0..=r).collect();
        for h in 0..nq {
            let kvh = h / grp;
            let qf: Vec<f32> =
                q_bf16[(r * nq + h) * HEAD_DIM..(r * nq + h + 1) * HEAD_DIM].iter().map(|&u| bf16_u16_to_f32(u)).collect();
            let ref_o = cpu_attend_row(&qf, &k_dq[kvh], &v_dq[kvh], &causal);
            for d in 0..HEAD_DIM {
                let idx_o = (r * nq + h) * HEAD_DIM + d;
                max_dec_err = max_dec_err.max((bf16_u16_to_f32(h_dec[idx_o]) - ref_o[d]).abs());
                max_pf_err = max_pf_err.max((bf16_u16_to_f32(h_pf[idx_o]) - ref_o[d]).abs());
            }
        }
    }
    assert!(max_dec_err < 0.35, "decode max err {max_dec_err} ({shape:?}, {fmt:?})");
    assert!(max_pf_err < 0.35, "prefill max err {max_pf_err} ({shape:?}, {fmt:?})");

    // Check QSA sparse attend vs CPU mirror on blocks [0, 2] + tail [16..=19]
    let mut qsa_pos = Vec::new();
    for blk in [0usize, 2usize] {
        for j in 0..CR {
            qsa_pos.push(blk * CR + j);
        }
    }
    let nbq = (last_r + 1) / CR;
    for t in (CR * nbq)..=last_r {
        qsa_pos.push(t);
    }
    let mut max_qsa_err = 0.0f32;
    for h in 0..nq {
        let kvh = h / grp;
        let qf: Vec<f32> =
            q_bf16[(last_r * nq + h) * HEAD_DIM..(last_r * nq + h + 1) * HEAD_DIM].iter().map(|&u| bf16_u16_to_f32(u)).collect();
        let ref_o = cpu_attend_row(&qf, &k_dq[kvh], &v_dq[kvh], &qsa_pos);
        for d in 0..HEAD_DIM {
            let got = bf16_u16_to_f32(h_qsa[h * HEAD_DIM + d]);
            max_qsa_err = max_qsa_err.max((got - ref_o[d]).abs());
        }
    }
    assert!(max_qsa_err < 0.35, "qsa max err {max_qsa_err} ({shape:?}, {fmt:?})");
}

#[test]
fn qfn_kv_int8_q16kv2_and_q24kv2_match_cpu_and_are_row_invariant() {
    run_dense_and_qsa_check(AttnShape::Q16Kv2, QfnKvFmt::Int8);
    run_dense_and_qsa_check(AttnShape::Q24Kv2, QfnKvFmt::Int8);
}

#[test]
fn qfn_kv_q4_q16kv2_and_q24kv2_match_cpu_and_are_row_invariant() {
    run_dense_and_qsa_check(AttnShape::Q16Kv2, QfnKvFmt::Q4);
    run_dense_and_qsa_check(AttnShape::Q24Kv2, QfnKvFmt::Q4);
}

// ---------------------------------------------------------------------------
// Finding 4 of am423's review of #691: the stored bytes and the multi-page, split prefill cases.
//
// 600 tokens span three 256-token pages and two 512-key chunks, the block table is not the identity (block 2 first, then 0 and 3), and
// the prefill runs whole and split. The stored int8 and q4 codes and scales are read back from the page buffers and compared bit for
// bit with `quant_dequant_row_i8_cpu` / `quant_dequant_row_q4_cpu`, which is the only way the exponent rule, the rounding and the
// saturation are checked on the device (the attention comparisons carry a bf16 tolerance).

const PAGE_TOKENS: usize = 256;
const NKV: usize = 2;

/// One page of one K or V plane in `fmt` (the module's `block_bytes` at two KV heads).
fn plane_page(fmt: QfnKvFmt) -> usize {
    fmt.block_bytes(gb_cuda::attention::KvHeads::Two)
}

fn i8_exp_off(fmt: QfnKvFmt) -> usize {
    debug_assert_eq!(fmt, QfnKvFmt::Int8);
    plane_page(fmt) - PAGE_TOKENS * NKV
}

fn q4_scale_off(fmt: QfnKvFmt) -> usize {
    debug_assert_eq!(fmt, QfnKvFmt::Q4);
    plane_page(fmt) - PAGE_TOKENS * NKV * qfn_kv::Q4_GROUPS_PER_HEAD * 4
}

/// The block a token lives in for a slot's list, and its offset inside that block: what the kernels compute from the table.
fn locate(tables: &[Vec<u32>], slot: usize, pos: usize) -> (usize, usize) {
    (tables[slot][pos / PAGE_TOKENS] as usize, pos % PAGE_TOKENS)
}

fn run_page_exactness(fmt: QfnKvFmt) {
    let Some(st) = gpu() else { return };
    let shape = AttnShape::Q24Kv2;
    let nq = shape.q_heads();
    let seq_len = 600usize;
    let max_blocks = 4usize;
    // not the identity: token 0 lives in block 2, tokens 256.. in block 0, 512.. in block 3
    let tables = vec![vec![2u32, 0, 3, 1]];

    let (mut k_host, mut v_host) = (Vec::new(), Vec::new());
    let mut k_bf16 = vec![0u16; seq_len * NKV * HEAD_DIM];
    let mut v_bf16 = vec![0u16; seq_len * NKV * HEAD_DIM];
    let mut q_bf16 = vec![0u16; seq_len * nq * HEAD_DIM];
    for t in 0..seq_len {
        for h in 0..NKV {
            let mut kr = [0.0f32; HEAD_DIM];
            let mut vr = [0.0f32; HEAD_DIM];
            for d in 0..HEAD_DIM {
                let ku = f32_to_bf16_u16(det_val(t * 997 + h * 313 + d * 7 + 1, 0.4));
                let vu = f32_to_bf16_u16(det_val(t * 1009 + h * 521 + d * 13 + 3, 48.0));
                k_bf16[(t * NKV + h) * HEAD_DIM + d] = ku;
                v_bf16[(t * NKV + h) * HEAD_DIM + d] = vu;
                kr[d] = bf16_u16_to_f32(ku);
                vr[d] = bf16_u16_to_f32(vu);
            }
            k_host.push(kr);
            v_host.push(vr);
        }
        for h in 0..nq {
            for d in 0..HEAD_DIM {
                q_bf16[(t * nq + h) * HEAD_DIM + d] = f32_to_bf16_u16(det_val(t * 733 + h * 97 + d * 5 + 11, 1.2));
            }
        }
    }

    let mut kv = QfnPagedKv::with_shape_and_fmt(max_blocks, shape, fmt).unwrap();
    let table = BlockTable::from_host(&tables, max_blocks).unwrap();
    let slots = vec![0i32; seq_len];
    let pos: Vec<i32> = (0..seq_len as i32).collect();
    let idx = RowIndex::from_host(&slots, &pos).unwrap();
    let mut d_k = DevBuf::alloc(k_bf16.len() * 2).unwrap();
    let mut d_v = DevBuf::alloc(v_bf16.len() * 2).unwrap();
    d_k.upload(&k_bf16).unwrap();
    d_v.upload(&v_bf16).unwrap();
    qfn_kv::kv_write(&d_k, &d_v, &idx, &table, &mut kv, seq_len, &st).unwrap();
    st.sync().unwrap();

    // 1. The stored codes and scales, read back and compared bit for bit with the CPU mirror.
    let plane = plane_page(fmt);
    let mut k_bytes = vec![0u8; max_blocks * plane];
    let mut v_bytes = vec![0u8; max_blocks * plane];
    kv.k.download(&mut k_bytes).unwrap();
    kv.v.download(&mut v_bytes).unwrap();
    for t in 0..seq_len {
        let (blk, tok) = locate(&tables, 0, t);
        let base = blk * plane;
        for h in 0..NKV {
            let row = t * NKV + h;
            match fmt {
                QfnKvFmt::Int8 => {
                    let (kq, ke, _) = quant_dequant_row_i8_cpu(&k_host[row]);
                    let (vq, ve, _) = quant_dequant_row_i8_cpu(&v_host[row]);
                    let kd = &k_bytes[base..base + plane];
                    let vd = &v_bytes[base..base + plane];
                    let kexp = i8_exp_off(fmt) + tok * NKV + h;
                    let row_at = (tok * NKV + h) * HEAD_DIM;
                    assert_eq!(kd[kexp] as i8, ke, "K exponent at token {t} head {h}");
                    assert_eq!(vd[kexp] as i8, ve, "V exponent (separate from K) at token {t} head {h}");
                    for d in 0..HEAD_DIM {
                        assert_eq!(kd[row_at + d] as i8, kq[d], "K code at token {t} head {h} dim {d}");
                        assert_eq!(vd[row_at + d] as i8, vq[d], "V code at token {t} head {h} dim {d}");
                    }
                }
                QfnKvFmt::Q4 => {
                    let (kp, ks, _) = quant_dequant_row_q4_cpu(&k_host[row]);
                    let (vp, vs, _) = quant_dequant_row_q4_cpu(&v_host[row]);
                    let kd = &k_bytes[base..base + plane];
                    let vd = &v_bytes[base..base + plane];
                    let soff = q4_scale_off(fmt) + (tok * NKV + h) * qfn_kv::Q4_GROUPS_PER_HEAD * 4;
                    let row_at = (tok * NKV + h) * (HEAD_DIM / 2);
                    for g in 0..qfn_kv::Q4_GROUPS_PER_HEAD {
                        let ksb = u32::from_le_bytes(kd[soff + g * 4..soff + g * 4 + 4].try_into().unwrap());
                        let vsb = u32::from_le_bytes(vd[soff + g * 4..soff + g * 4 + 4].try_into().unwrap());
                        assert_eq!(
                            f32::from_bits(ksb).to_bits(),
                            ks[g].to_bits(),
                            "K scale bits at token {t} head {h} group {g}"
                        );
                        assert_eq!(
                            f32::from_bits(vsb).to_bits(),
                            vs[g].to_bits(),
                            "V scale bits at token {t} head {h} group {g}"
                        );
                    }
                    for b in 0..HEAD_DIM / 2 {
                        assert_eq!(kd[row_at + b], kp[b], "K codes at token {t} head {h} byte {b}");
                        assert_eq!(vd[row_at + b], vp[b], "V codes at token {t} head {h} byte {b}");
                    }
                }
                QfnKvFmt::Bf16 => {}
            }
        }
    }
    // 2. Whole prefill against two chunks: 0..256 (page 0), then 256..600 (pages 1 and 2, a split with pos0 > 0). The chunks are
    // the same rows of the same buffers, so their output must be the whole prefill's output bit for bit.
    let mut d_q = DevBuf::alloc(q_bf16.len() * 2).unwrap();
    d_q.upload(&q_bf16).unwrap();
    let mut d_whole = DevBuf::zeroed(q_bf16.len() * 2).unwrap();
    qfn_kv::attn_prefill(&d_q, &kv, &table, 0, 0, seq_len, &mut d_whole, &st).unwrap();
    let split = 256usize;
    let q_row = nq * HEAD_DIM * 2;
    let q_first = DevBuf::slice(&d_q, 0, split * q_row);
    let q_second = DevBuf::slice(&d_q, split * q_row, (seq_len - split) * q_row);
    let mut d_first = DevBuf::zeroed(split * q_row).unwrap();
    let mut d_second = DevBuf::zeroed((seq_len - split) * q_row).unwrap();
    qfn_kv::attn_prefill(&q_first, &kv, &table, 0, 0, split, &mut d_first, &st).unwrap();
    qfn_kv::attn_prefill(&q_second, &kv, &table, 0, split, seq_len - split, &mut d_second, &st).unwrap();
    st.sync().unwrap();
    let mut h_whole = vec![0u16; q_bf16.len()];
    let mut h_first = vec![0u16; split * nq * HEAD_DIM];
    let mut h_second = vec![0u16; (seq_len - split) * nq * HEAD_DIM];
    d_whole.download(&mut h_whole).unwrap();
    d_first.download(&mut h_first).unwrap();
    d_second.download(&mut h_second).unwrap();
    assert_eq!(&h_whole[..split * nq * HEAD_DIM], h_first.as_slice(), "chunk 0..256 of {fmt:?}");
    assert_eq!(&h_whole[split * nq * HEAD_DIM..], h_second.as_slice(), "chunk 256..600 of {fmt:?} (pos0 > 0)");

    // 3. The three pages are all in play: 600 rows reach block 3 through the table's third column, so the readback above covered
    // every page the sequence uses (blocks 2, 0 and 3, in that order).
    assert_eq!((seq_len - 1) / PAGE_TOKENS, 2);
    assert_eq!(tables[0][0], 2);
    assert_eq!(tables[0][2], 3);
}

#[test]
fn qfn_kv_int8_stored_codes_and_scales_match_the_cpu_mirror_across_three_pages() {
    run_page_exactness(QfnKvFmt::Int8);
}

#[test]
fn qfn_kv_q4_stored_codes_and_scales_match_the_cpu_mirror_across_three_pages() {
    run_page_exactness(QfnKvFmt::Q4);
}
