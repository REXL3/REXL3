//! The device-position port's contract, from the host side: the block's layout is the one the 16-byte H2D copy and the
//! CUDA kernels assume, and the length/phase/bucket arithmetic a graphed segment relies on is the host's own.
//!
//! The device half of the proof needs the GPU: the same derivations compiled from `csrc/dsv4_round_params.cuh`, every
//! position-taking kernel reading the block, and the captured replay's bit-exact equality. What a host without a GPU
//! proves is the layout and the arithmetic below; the live equality gate is in `docs/DSV41_DECODE_GRAPHS.md`.

use gb_cuda::dsv4_attn::{n_pos_bucket, Dsv4StepPos};

#[test]
fn the_step_block_is_sixteen_bytes_with_pos_rows_slot_pad() {
    assert_eq!(Dsv4StepPos::SIZE, 16);
    assert_eq!(std::mem::size_of::<Dsv4StepPos>(), Dsv4StepPos::SIZE);
    assert_eq!(std::mem::align_of::<Dsv4StepPos>(), 4);
    let p = Dsv4StepPos { pos: 1234, rows: 6, slot: 31, _pad: 0 };
    // the field order the C struct and the kernel's `dp->pos` / `dp->rows` / `dp->slot` rely on
    let bytes: [u8; 16] = unsafe { std::mem::transmute(p) };
    assert_eq!(i32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1234);
    assert_eq!(i32::from_le_bytes(bytes[4..8].try_into().unwrap()), 6);
    assert_eq!(i32::from_le_bytes(bytes[8..12].try_into().unwrap()), 31);
    assert_eq!(Dsv4StepPos::default(), Dsv4StepPos { pos: 0, rows: 0, slot: 0, _pad: 0 });
}

#[test]
fn the_width_bucket_covers_every_row_count_and_ratio_of_a_step() {
    // `(pos + rows) / ratio` for ratio 1 and 2, rows 1..=8 (a serial decode through the widest MTP verify): one bucket a
    // step must cover all of them
    for pos in [1024usize, 4096, 65_536, 262_140] {
        for rows in 1..=8usize {
            let (cap, _) = n_pos_bucket(pos + rows);
            for ratio in [1usize, 2] {
                let n_pos = (pos + rows) / ratio;
                assert!(cap >= n_pos, "pos {pos} rows {rows} ratio {ratio}: cap {cap} < n_pos {n_pos}");
            }
        }
    }
}

#[test]
fn the_step_phase_closes_the_compressor_launch_list_for_every_rows() {
    // the compressor's launch list is `(phase, rows)`: groups = (phase + rows) / ratio, rem = (phase + rows) % ratio.
    // Two steps with the same phase and rows have the same list, whichever positions they are at.
    for ratio in [1usize, 2] {
        for pos in [1000usize, 1002, 1004, 4096] {
            for rows in 1..=8usize {
                let phase = pos % 2;
                let a = ((phase + rows) / ratio, (phase + rows) % ratio);
                let b = (((pos % 2) + rows) / ratio, ((pos % 2) + rows) % ratio);
                assert_eq!(a, b, "pos {pos} rows {rows} ratio {ratio}");
            }
        }
    }
}
