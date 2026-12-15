//! Row invariance of the Inkling-2 short convolutions: a prompt pass of T rows (the row-parallel kernels above 8 rows) gives every
//! output and the final state the same bits as T one-row passes (the serial kernels decode and verify run), for the static and the
//! dynamic convolution, from a non-zero state. The batched decode variants (`sconv_*_slots`, state rows by slot id) give each slot the
//! bits of its own one-row call.
//!
//!     cargo test -p gb-cuda --release --test inkling2_sconv_rows
#![cfg(not(gb_no_cuda))]

use gb_cuda::inkling2_loop::{sconv_dynamic, sconv_dynamic_slots, sconv_static, sconv_static_slots, SCONV_W};
use gb_cuda::{device_available, DevBuf, Stream};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| (((self.next() * scale).to_bits()) >> 16) as u16).collect()
    }
}

fn bits_eq(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// One pass of `t` rows from `state0`, against `t` one-row passes: (outputs, final state) of each, `[n_seq, t, c]` / `[n_seq, 3, c]`.
fn run(dynamic: bool, n_seq: usize, t: usize, c: usize, heads: usize, seed: u64) {
    let st = Stream::new().unwrap();
    let mut rng = Lcg(seed);
    let x = rng.bf16s(n_seq * t * c, 1.0);
    let w = rng.bf16s(c * SCONV_W, 0.5);
    let dynw = rng.bf16s(n_seq * t * heads * SCONV_W, 0.3);
    let state0 = rng.bf16s(n_seq * (SCONV_W - 1) * c, 1.0);
    let wd = DevBuf::from_slice(&w).unwrap();
    let pass = |xs: &[u16], dys: &[u16], state: &mut DevBuf, rows: usize| -> Vec<u16> {
        let xd = DevBuf::from_slice(xs).unwrap();
        let mut od = DevBuf::alloc(xs.len() * 2).unwrap();
        if dynamic {
            let dd = DevBuf::from_slice(dys).unwrap();
            sconv_dynamic(&xd, &dd, &wd, state, &mut od, n_seq, rows, c, heads, &st).unwrap();
        } else {
            sconv_static(&xd, &wd, state, &mut od, n_seq, rows, c, &st).unwrap();
        }
        st.sync().unwrap();
        let mut o = vec![0u16; xs.len()];
        od.download(&mut o).unwrap();
        o
    };
    // whole pass
    let mut sa = DevBuf::from_slice(&state0).unwrap();
    let out_a = pass(&x, &dynw, &mut sa, t);
    let mut state_a = vec![0u16; state0.len()];
    sa.download(&mut state_a).unwrap();
    // one row at a time (every sequence advances together)
    let mut sb = DevBuf::from_slice(&state0).unwrap();
    let mut out_b = vec![0u16; x.len()];
    for r in 0..t {
        let xs: Vec<u16> = (0..n_seq).flat_map(|s| x[(s * t + r) * c..(s * t + r + 1) * c].to_vec()).collect();
        let hw = heads * SCONV_W;
        let dys: Vec<u16> = (0..n_seq).flat_map(|s| dynw[(s * t + r) * hw..(s * t + r + 1) * hw].to_vec()).collect();
        let o = pass(&xs, &dys, &mut sb, 1);
        for s in 0..n_seq {
            out_b[(s * t + r) * c..(s * t + r + 1) * c].copy_from_slice(&o[s * c..(s + 1) * c]);
        }
    }
    let mut state_b = vec![0u16; state0.len()];
    sb.download(&mut state_b).unwrap();
    let kind = if dynamic { "dynamic" } else { "static" };
    assert_eq!(bits_eq(&out_a, &out_b), 0, "{kind} n_seq={n_seq} t={t}: outputs differ from one-row passes");
    assert_eq!(bits_eq(&state_a, &state_b), 0, "{kind} n_seq={n_seq} t={t}: final state differs from one-row passes");
}

#[test]
fn short_convolutions_of_a_pass_match_one_row_passes_bit_for_bit() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    // row counts on both sides of the 8-row switch and a full 512-row prompt pass; the real channel counts (k/v 1,024 with 8
    // heads, the residual 2,304)
    for &t in &[1usize, 3, 8, 9, 13, 100, 512] {
        run(false, 1, t, 2304, 1, 0x5c0 ^ t as u64);
        run(false, 2, t, 1024, 1, 0x5c1 ^ t as u64);
        run(true, 1, t, 1024, 8, 0x5c2 ^ t as u64);
        run(true, 2, t, 1024, 8, 0x5c3 ^ t as u64);
    }
}

/// A batched decode pass's short convolution (`sconv_*_slots`: one row a slot, the state rows picked by slot id, slots in any order)
/// against each slot's own one-row call on its state row: outputs and every slot's state bit for bit, and the slots the pass does not
/// name untouched. Several steps in a row, so a state written by one batched step feeds the next.
fn run_slots(dynamic: bool, state_slots: usize, slots: &[i32], c: usize, heads: usize, steps: usize, seed: u64) {
    let st = Stream::new().unwrap();
    let mut rng = Lcg(seed);
    let n = slots.len();
    let w = rng.bf16s(c * SCONV_W, 0.5);
    let wd = DevBuf::from_slice(&w).unwrap();
    let state0 = rng.bf16s(state_slots * (SCONV_W - 1) * c, 1.0);
    let srow = (SCONV_W - 1) * c;
    let ids = DevBuf::from_slice(slots).unwrap();
    let mut sa = DevBuf::from_slice(&state0).unwrap();
    let mut sb: Vec<DevBuf> = (0..state_slots).map(|s| DevBuf::from_slice(&state0[s * srow..(s + 1) * srow]).unwrap()).collect();
    for step in 0..steps {
        let x = rng.bf16s(n * c, 1.0);
        let dynw = rng.bf16s(n * heads * SCONV_W, 0.3);
        let xd = DevBuf::from_slice(&x).unwrap();
        let dd = DevBuf::from_slice(&dynw).unwrap();
        let mut od = DevBuf::alloc(n * c * 2).unwrap();
        if dynamic {
            sconv_dynamic_slots(&xd, &dd, &wd, &mut sa, &ids, state_slots, &mut od, n, 1, c, heads, &st).unwrap();
        } else {
            sconv_static_slots(&xd, &wd, &mut sa, &ids, state_slots, &mut od, n, 1, c, &st).unwrap();
        }
        st.sync().unwrap();
        let mut out_a = vec![0u16; n * c];
        od.download(&mut out_a).unwrap();
        for (r, &sl) in slots.iter().enumerate() {
            let xs = DevBuf::from_slice(&x[r * c..(r + 1) * c]).unwrap();
            let ds = DevBuf::from_slice(&dynw[r * heads * SCONV_W..(r + 1) * heads * SCONV_W]).unwrap();
            let mut o1 = DevBuf::alloc(c * 2).unwrap();
            let s1 = &mut sb[sl as usize];
            if dynamic {
                sconv_dynamic(&xs, &ds, &wd, s1, &mut o1, 1, 1, c, heads, &st).unwrap();
            } else {
                sconv_static(&xs, &wd, s1, &mut o1, 1, 1, c, &st).unwrap();
            }
            st.sync().unwrap();
            let mut ob = vec![0u16; c];
            o1.download(&mut ob).unwrap();
            assert_eq!(
                bits_eq(&out_a[r * c..(r + 1) * c], &ob),
                0,
                "dynamic={dynamic} step {step} row {r} (slot {sl}): output differs"
            );
        }
        let mut state_a = vec![0u16; state0.len()];
        sa.download(&mut state_a).unwrap();
        for s in 0..state_slots {
            let mut sbh = vec![0u16; srow];
            sb[s].download(&mut sbh).unwrap();
            assert_eq!(
                bits_eq(&state_a[s * srow..(s + 1) * srow], &sbh),
                0,
                "dynamic={dynamic} step {step} slot {s}: state differs"
            );
        }
    }
}

#[test]
fn a_batched_decode_short_convolution_matches_each_slots_own_call_bit_for_bit() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    // slots out of order, a gap (slot 2 idle, must stay as it was), all eight, a pair
    for slots in [&[3i32, 0, 5, 1][..], &[7, 6, 5, 4, 3, 2, 1, 0], &[4, 1]] {
        let tag = slots.len() as u64;
        run_slots(false, 8, slots, 2304, 1, 6, 0x6a0 ^ tag);
        run_slots(false, 8, slots, 1024, 1, 6, 0x6a1 ^ tag);
        run_slots(true, 8, slots, 1024, 8, 6, 0x6a2 ^ tag);
    }
}

#[test]
fn a_slot_id_outside_the_state_is_skipped_and_the_shape_limits_are_refused() {
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    let c = 64;
    let x = DevBuf::from_slice(&vec![0x3f80u16; 2 * c]).unwrap();
    let w = DevBuf::from_slice(&vec![0x3f80u16; c * SCONV_W]).unwrap();
    let mut state = DevBuf::from_slice(&vec![0u16; 2 * (SCONV_W - 1) * c]).unwrap();
    let ids = DevBuf::from_slice(&[1i32, 9]).unwrap();
    let mut out = DevBuf::from_slice(&vec![0xffffu16; 2 * c]).unwrap();
    sconv_static_slots(&x, &w, &mut state, &ids, 2, &mut out, 2, 1, c, &st).unwrap();
    st.sync().unwrap();
    let mut o = vec![0u16; 2 * c];
    out.download(&mut o).unwrap();
    assert!(o[..c].iter().all(|&v| v != 0xffff), "slot 1 is written");
    assert!(o[c..].iter().all(|&v| v == 0xffff), "slot 9 of a 2-slot state is skipped");
    assert!(sconv_static_slots(&x, &w, &mut state, &ids, 2, &mut out, 2, 9, c, &st).is_err(), "t above 8 is refused");
}
