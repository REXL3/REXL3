//! A recurrent slot state that is read out and put back, as Ling-3.1's prefix cache does from host memory and from disk, is the
//! same state, and the memory it was passed in may be reused as soon as the call returns, however busy the stream is.
//!
//! The memory is page-locked here: a copy from it runs when the stream gets to it. The driver takes ordinary memory before the call returns,
//! which hides a missing wait.
#![cfg(not(gb_no_cuda))]

use gb_cuda::kda::{Dims, Pool};
use gb_cuda::rt::{Block, Stream};

/// `v` in page-locked host memory of `block`.
fn page_locked<'a, T: Copy>(block: &'a Block, v: &[T]) -> &'a mut [T] {
    let host = block.host_ptr_at(0) as *mut T;
    // SAFETY: the block holds `v.len()` values, is page-aligned, and this is the only slice of it
    unsafe {
        core::ptr::copy_nonoverlapping(v.as_ptr(), host, v.len());
        core::slice::from_raw_parts_mut(host, v.len())
    }
}

#[test]
#[ignore = "needs a CUDA device"]
fn a_restored_slot_state_is_exact_and_no_longer_reads_the_callers_memory() {
    gb_cuda::rt::init_context().unwrap();
    let st = Stream::new().unwrap();
    let dims = Dims::glm();
    let mut pool = Pool::new(dims, 3).unwrap();
    let state: Vec<f32> = (0..dims.s_buf_elems()).map(|i| i as f32 * 0.5 - 1000.0).collect();
    let conv: Vec<u16> = (0..dims.conv_slot_elems()).map(|i| i as u16).collect();
    pool.write_slot(0, &state, &conv).unwrap();
    let saved = pool.slot_snapshot(0).unwrap();
    assert_eq!((saved.0.len(), saved.2.len()), pool.slot_state_lens());
    for round in 0..8 {
        let (s_block, c_block) =
            (Block::alloc_mapped_host(saved.0.len() * 4).unwrap(), Block::alloc_mapped_host(saved.2.len() * 2).unwrap());
        let (s, c) = (page_locked(&s_block, &saved.0), page_locked(&c_block, &saved.2));
        pool.reset_slot(1, &st).unwrap();
        // still queued when the restore is asked for
        for _ in 0..500 {
            pool.reset_slot(2, &st).unwrap();
        }
        pool.restore_slot_state(1, s, saved.1, c, &st).unwrap();
        s.fill(-1.0);
        c.fill(0xffff);
        st.sync().unwrap();
        assert!(pool.slot_snapshot(1).unwrap() == saved, "round {round}: the restored state is not the saved one");
    }
}
