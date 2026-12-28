//! The process's first GPU call asks again when the driver refuses memory (`rt::until_memory`), and only then. No device needed.

use gb_cuda::rt::{until_memory, CONTEXT_RETRIES};
use gb_cuda::CudaError;
use std::time::Duration;

/// Runs `until_memory` over these answers (the last one repeats): the result, how often it asked again, and the waits.
fn run(answers: &[i32]) -> (Result<(), CudaError>, u32, Vec<u64>) {
    let (mut asked, mut waits) = (0usize, Vec::new());
    let (r, again) = until_memory(
        || {
            let rc = answers[asked.min(answers.len() - 1)];
            asked += 1;
            CudaError::check(rc)
        },
        |d: Duration| waits.push(d.as_millis() as u64),
    );
    assert_eq!(asked as u32, again + 1, "one question more than waits");
    (r, again, waits)
}

#[test]
fn a_first_call_that_works_does_not_wait() {
    assert_eq!(run(&[0]), (Ok(()), 0, vec![]));
}

#[test]
fn a_refused_first_call_is_asked_again_after_a_growing_wait() {
    assert_eq!(run(&[2, 2, 2, 0]), (Ok(()), 3, vec![10, 20, 40]));
}

#[test]
fn a_real_shortage_is_reported_after_two_and_a_half_seconds() {
    let (r, again, waits) = run(&[2]);
    assert_eq!((r, again), (Err(CudaError(2)), CONTEXT_RETRIES));
    assert_eq!(waits.iter().sum::<u64>(), 2_550);
}

#[test]
fn any_other_error_is_reported_at_once() {
    assert_eq!(run(&[100]), (Err(CudaError(100)), 0, vec![]));
    assert_eq!(run(&[2, 46]), (Err(CudaError(46)), 1, vec![10]), "also when it follows a refusal");
}

#[test]
fn the_first_call_goes_through_it() {
    // what a server start relies on; without a device the call itself cannot show it
    let code = include_str!("../src/rt.rs");
    let body = &code[code.find("pub fn init_context()").unwrap()..];
    let body = &body[..body.find("\n}\n").unwrap()];
    assert!(body.contains("until_memory(|| CudaError::check(unsafe { ffi::cudaFree(core::ptr::null_mut()) })"), "{body}");
}
