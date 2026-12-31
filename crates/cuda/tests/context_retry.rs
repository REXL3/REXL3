//! The process's first GPU call and every later one that takes memory ask again when the driver refuses memory the host has (`rt::until_memory`),
//! and only then. No device needed, except for the last test.

use gb_cuda::rt::{until_memory, Block, DevBuf, Stream, MEMORY_RETRIES};
use gb_cuda::CudaError;
use std::time::{Duration, Instant};

/// Runs `until_memory` over these answers (the last one repeats) on a host that has the memory: the result, how often it asked again, and the waits.
fn run(answers: &[i32]) -> (Result<(), CudaError>, u32, Vec<u64>) {
    run_with(answers, || true)
}

/// [`run`] on a host whose memory `spare` reports.
fn run_with(answers: &[i32], spare: impl FnMut() -> bool) -> (Result<(), CudaError>, u32, Vec<u64>) {
    let (mut asked, mut waits) = (0usize, Vec::new());
    let (r, again) = until_memory(
        || {
            let rc = answers[asked.min(answers.len() - 1)];
            asked += 1;
            CudaError::check(rc)
        },
        spare,
        |d: Duration| waits.push(d.as_millis() as u64),
    );
    assert_eq!(asked as u32, again + 1, "one question more than waits");
    (r, again, waits)
}

#[test]
fn a_call_that_works_does_not_wait_and_does_not_look_at_the_host() {
    assert_eq!(run_with(&[0], || unreachable!("read on the way of every allocation")), (Ok(()), 0, vec![]));
}

#[test]
fn a_refused_call_is_asked_again_after_a_growing_wait() {
    assert_eq!(run(&[2, 2, 2, 0]), (Ok(()), 3, vec![10, 20, 40]));
}

#[test]
fn a_real_shortage_is_reported_at_once() {
    assert_eq!(run_with(&[2], || false), (Err(CudaError(2)), 0, vec![]));
    // also when the host runs short between two tries: somebody else took it
    let mut left = 2;
    let spare = || {
        left -= 1;
        left >= 0
    };
    assert_eq!(run_with(&[2], spare), (Err(CudaError(2)), 2, vec![10, 20]));
}

#[test]
fn a_driver_that_keeps_refusing_is_reported_after_two_and_a_half_seconds() {
    let (r, again, waits) = run(&[2]);
    assert_eq!((r, again), (Err(CudaError(2)), MEMORY_RETRIES));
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
    assert!(
        body.contains("until_memory(|| CudaError::check(unsafe { ffi::cudaFree(core::ptr::null_mut()) }), || true,"),
        "{body}"
    );
}

#[test]
fn every_later_call_that_takes_memory_goes_through_it() {
    let code = include_str!("../src/rt.rs");
    let mut seen = 0;
    for call in ["ffi::cudaMalloc(", "ffi::cudaHostAlloc(", "ffi::cudaStreamCreate(", "ffi::cudaStreamCreateWithFlags("] {
        for (at, _) in code.match_indices(call) {
            let line = &code[code[..at].rfind('\n').unwrap() + 1..at];
            assert!(line.contains("take_memory(\""), "asked once only: {line}{call}");
            seen += 1;
        }
    }
    assert_eq!(seen, 5, "a new way to take memory: list it above");
}

/// `key` of /proc/meminfo in GiB.
fn meminfo_gib(key: &str) -> f64 {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap();
    let line = text.lines().find(|l| l.starts_with(key)).unwrap();
    line.split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1048576.0
}

/// What a start does to a GB10: it takes tens of GiB, in large blocks and in thousands of small buffers, while files are read into the page cache
/// as fast as the disk allows. Nothing may be refused while the host has the memory. Each `event=cuda_memory_retried` in the output is a refusal
/// that ended a start before the retry (docs/EVAL_RESULTS.md, "A refusal after the first call").
///
/// ```text
/// REXL3_FILL_DIR=DIR [ROUNDS=10] cargo test --release -p gb-cuda --test context_retry -- --ignored --nocapture
/// ```
#[test]
#[ignore = "takes a GB10's memory down to 30 GiB: needs the node for itself and REXL3_FILL_DIR, a folder with more files than memory holds"]
fn nothing_is_refused_while_files_fill_the_page_cache() {
    use std::io::Read;
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = std::env::var("REXL3_FILL_DIR").expect("REXL3_FILL_DIR");
    let rounds: usize = std::env::var("ROUNDS").map_or(10, |v| v.parse().unwrap());
    let files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_file()).collect();
    gb_cuda::rt::init_context().unwrap();
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..4 {
            let (files, stop) = (&files, &stop);
            s.spawn(move || {
                let mut buf = vec![0u8; 8 << 20];
                for i in (t..).step_by(4) {
                    let mut f = std::fs::File::open(&files[i % files.len()]).unwrap();
                    while f.read(&mut buf).unwrap() > 0 {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                    }
                }
            });
        }
        let mut refused = Vec::new();
        for round in 0..rounds {
            // the page cache is as full as the kernel lets it get once the free memory has stopped falling
            let (mut lowest, mut since) = (f64::MAX, Instant::now());
            while since.elapsed() < Duration::from_secs(3) {
                let free = meminfo_gib("MemFree:");
                if free < lowest - 0.25 {
                    (lowest, since) = (free, Instant::now());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let (free, cached, t0) = (meminfo_gib("MemFree:"), meminfo_gib("Cached:"), Instant::now());
            let (mut large, mut small, mut pinned, mut streams) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for step in 0..45 {
                if meminfo_gib("MemAvailable:") < 30.0 {
                    break;
                }
                let mut keep = |what: &str, r: Result<(), CudaError>| {
                    if let Err(e) = r {
                        refused.push(format!("round {round} step {step}: {what}: {e}"));
                    }
                };
                keep("1 GiB", Block::alloc(1 << 30).map(|b| large.push(b)));
                for i in 0..40 {
                    keep("a small buffer", DevBuf::alloc((64 << 10) << (i % 8)).map(|b| small.push(b)));
                }
                keep("pinned memory", Block::alloc_mapped_host(4 << 20).map(|b| pinned.push(b)));
                keep("a stream", Stream::new_nonblocking().map(|b| streams.push(b)));
            }
            println!(
                "round {round}: {} GiB in blocks, {} buffers, {} pinned, {} streams in {:.1} s, from {free:.1} GiB free and {cached:.1} GiB of page cache; \
                 {} refused so far",
                large.len(),
                small.len(),
                pinned.len(),
                streams.len(),
                t0.elapsed().as_secs_f64(),
                refused.len()
            );
        }
        stop.store(true, Ordering::Relaxed);
        assert!(refused.is_empty(), "{refused:#?}");
    });
}
