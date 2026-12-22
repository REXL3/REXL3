//! The vision encoder's runtime, on the host: the pinned worker (one thread, drained on every path, per-image errors, non-finite refusal
//! after the drain, teardown), the drain-on-drop guard that covers the panic path, and the host finiteness checks.
//!
//! No device is needed: the worker is generic over its stream (`Drain`), so a fake stream counts the drains and the work queued on it.
//! The device-buffer checks (`check_device_f32` / `check_device_bf16`) run in the GPU gate.

use gb_model::error::ModelError;
use gb_model::vision_worker::{
    check_finite_bf16, check_finite_f16, check_finite_f32, settle, Drain, DrainOnDrop, PinnedVisionWorker,
};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

/// A stream without a device: it counts its drains, tracks the operations queued on it, and can be told to fail its drain. Clones share state.
#[derive(Clone, Default)]
struct FakeStream(Arc<Counters>);

#[derive(Default)]
struct Counters {
    drains: AtomicU64,
    pending: AtomicU64,
    fail_drain: AtomicBool,
}

impl FakeStream {
    fn queue(&self, n: u64) {
        self.0.pending.fetch_add(n, SeqCst);
    }
    fn pending(&self) -> u64 {
        self.0.pending.load(SeqCst)
    }
    fn drains(&self) -> u64 {
        self.0.drains.load(SeqCst)
    }
    fn fail_drains(&self) {
        self.0.fail_drain.store(true, SeqCst);
    }
}

impl Drain for FakeStream {
    fn drain(&self) -> Result<(), ModelError> {
        self.0.drains.fetch_add(1, SeqCst);
        self.0.pending.store(0, SeqCst);
        if self.0.fail_drain.load(SeqCst) {
            return Err(ModelError::Config("the stream would not drain".into()));
        }
        Ok(())
    }
}

/// A worker whose tower is nothing and whose outputs are host `f32` vectors, refused when non-finite.
fn worker_of(stream: FakeStream) -> PinnedVisionWorker<(), FakeStream, Vec<f32>> {
    PinnedVisionWorker::spawn("test-vision", move || Ok(((), stream)), |v: &Vec<f32>| check_finite_f32(v))
        .expect("the worker starts")
}

fn request_text(e: &ModelError) -> &str {
    match e {
        ModelError::Request(m) => m,
        other => panic!("expected a request error, got {other}"),
    }
}

// ---- the worker ----

#[test]
fn the_tower_and_stream_are_made_on_the_worker_and_every_job_runs_there_not_on_the_caller() {
    let stream = FakeStream::default();
    let made_on = Arc::new(Mutex::new(None));
    let made = made_on.clone();
    let worker = PinnedVisionWorker::spawn(
        "test-vision",
        move || {
            *made.lock().unwrap() = Some(std::thread::current().id());
            Ok(((), stream))
        },
        |_: &ThreadId| Ok(()),
    )
    .expect("the worker starts");
    let ran_on = Arc::new(Mutex::new(Vec::new()));
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..8 {
                    let ran_on = ran_on.clone();
                    let id = worker.submit(|_, _| Ok(std::thread::current().id())).expect("job");
                    ran_on.lock().unwrap().push(id);
                }
            });
        }
    });
    assert_eq!(*made_on.lock().unwrap(), Some(worker.thread_id()), "the tower and stream were made on the worker's thread");
    let ids = ran_on.lock().unwrap();
    assert_eq!(ids.len(), 32);
    assert!(ids.iter().all(|&id| id == worker.thread_id()), "every job ran on the worker's own thread");
    assert_ne!(worker.thread_id(), std::thread::current().id(), "that thread is not the caller's");
}

#[test]
fn jobs_run_one_at_a_time_under_concurrent_callers_and_in_submission_order_for_one_caller() {
    let worker = worker_of(FakeStream::default());
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_seen = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..25 {
                    let (inside, max) = (in_flight.clone(), max_seen.clone());
                    worker
                        .submit(move |_, _| {
                            let now = inside.fetch_add(1, SeqCst) + 1;
                            max.fetch_max(now, SeqCst);
                            std::thread::yield_now();
                            inside.fetch_sub(1, SeqCst);
                            Ok(vec![])
                        })
                        .expect("job");
                }
            });
        }
    });
    assert_eq!(max_seen.load(SeqCst), 1, "the worker never ran two jobs at once");
    let log = Arc::new(Mutex::new(Vec::new()));
    for i in 0..16u32 {
        let log = log.clone();
        worker
            .submit(move |_, _| {
                log.lock().unwrap().push(i);
                Ok(vec![])
            })
            .expect("job");
    }
    assert_eq!(*log.lock().unwrap(), (0..16).collect::<Vec<u32>>());
}

#[test]
fn a_successful_job_is_drained_before_its_output_returns() {
    let stream = FakeStream::default();
    let worker = worker_of(stream.clone());
    let out = worker
        .submit(|_, st| {
            st.queue(3);
            settle(st, Ok(vec![1.0]))
        })
        .expect("job");
    assert_eq!(out, vec![1.0]);
    assert_eq!(stream.pending(), 0, "the work it queued had completed when the output came back");
    assert!(stream.drains() >= 1);
}

#[test]
fn a_failed_job_is_drained_and_its_error_reaches_the_caller() {
    let stream = FakeStream::default();
    let worker = worker_of(stream.clone());
    let e = worker
        .submit(|_, st| {
            st.queue(2);
            Err(ModelError::Request("the encoder refused this image".into()))
        })
        .unwrap_err();
    assert_eq!(request_text(&e), "the encoder refused this image");
    assert_eq!((stream.pending(), stream.drains()), (0, 1), "the worker drained the failed job's work");
}

/// Its drop records how much work was still queued on its stream at that moment.
struct Buffer {
    stream: FakeStream,
    pending_at_drop: Arc<AtomicU64>,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.pending_at_drop.store(self.stream.pending(), SeqCst);
    }
}

#[test]
fn a_failed_encode_settles_its_work_before_the_buffer_it_wrote_into_is_dropped() {
    let stream = FakeStream::default();
    let worker = worker_of(stream.clone());
    let at_drop = Arc::new(AtomicU64::new(u64::MAX));
    let seen = at_drop.clone();
    let e = worker
        .submit(move |_, st| {
            let _buf = Buffer { stream: st.clone(), pending_at_drop: seen };
            st.queue(4);
            settle(st, Err(ModelError::Request("the tower failed mid-encode".into())))?;
            Ok(vec![])
        })
        .unwrap_err();
    assert_eq!(request_text(&e), "the tower failed mid-encode");
    assert_eq!(at_drop.load(SeqCst), 0, "the buffer dropped after its queued work had completed");
}

#[test]
fn without_settle_a_buffer_can_be_dropped_while_its_work_is_queued_which_is_why_jobs_settle() {
    let stream = FakeStream::default();
    let worker = worker_of(stream.clone());
    let at_drop = Arc::new(AtomicU64::new(u64::MAX));
    let seen = at_drop.clone();
    let _ = worker.submit(move |_, st| {
        let _buf = Buffer { stream: st.clone(), pending_at_drop: seen };
        st.queue(4);
        Err(ModelError::Request("no settle".into()))
    });
    assert_eq!(at_drop.load(SeqCst), 4, "the job's locals drop before the worker's own drain");
    assert_eq!(stream.pending(), 0, "the worker still drained afterwards");
}

/// A stream that records each drain in order, so the panic path's event order can be asserted.
struct RecordingStream {
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl Drain for RecordingStream {
    fn drain(&self) -> Result<(), ModelError> {
        self.events.lock().unwrap().push("drain");
        Ok(())
    }
}

/// Stands in for a device output buffer: records the moment it frees (`cudaFree` in the real job).
struct DroppingBuf {
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl Drop for DroppingBuf {
    fn drop(&mut self) {
        self.events.lock().unwrap().push("drop_buf");
    }
}

#[test]
fn a_panic_in_the_encoder_drains_the_stream_before_the_output_buffer_is_dropped() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let stream = RecordingStream { events: events.clone() };
    let worker = PinnedVisionWorker::spawn("test-vision", move || Ok(((), stream)), |_: &()| Ok(())).expect("the worker starts");
    let panic_events = events.clone();
    let e = worker
        .submit(move |_, st| -> Result<(), ModelError> {
            // the real jobs declare the output buffer first and the guard second (locals drop in reverse declaration order)
            let _out = DroppingBuf { events: panic_events.clone() };
            let _drain = DrainOnDrop::new(st);
            panic!("the tower panicked mid-kernel");
        })
        .unwrap_err();
    assert!(request_text(&e).contains("the tower panicked mid-kernel"), "{e}");
    let seen = events.lock().unwrap().clone();
    assert_eq!(&seen[..2], ["drain", "drop_buf"], "the panic path drained before the buffer freed: {seen:?}");
    assert_eq!(seen.last(), Some(&"drain"), "the worker's own post-job drain still ran: {seen:?}");
}

#[test]
fn a_defused_guard_does_not_drain_again() {
    let stream = FakeStream::default();
    let worker = worker_of(stream.clone());
    worker
        .submit(|_, st| {
            let drain = DrainOnDrop::new(st);
            settle(st, Ok(Vec::<f32>::new()))?;
            drain.defuse();
            Ok(Vec::new())
        })
        .expect("job");
    // `settle` drained, the worker drained after the job, and the defused guard added nothing
    assert_eq!(stream.drains(), 2, "the guard was stood down after settle drained the stream");
}

#[test]
fn a_failed_drain_is_reported_and_a_queued_error_wins_over_it() {
    let failing = FakeStream::default();
    failing.fail_drains();
    let e = settle(&failing, Ok(1u32)).unwrap_err();
    assert!(matches!(e, ModelError::Config(_)), "a failed drain is reported when the work itself succeeded: {e}");
    let e = settle(&failing, Err::<u32, _>(ModelError::Request("first".into()))).unwrap_err();
    assert_eq!(request_text(&e), "first", "the queued error is the one the caller sees");

    let worker =
        PinnedVisionWorker::spawn("test-vision", move || Ok(((), failing)), |_: &u32| Ok(())).expect("the worker starts");
    let e = worker.submit(|_, _| Ok(7u32)).unwrap_err();
    assert!(matches!(e, ModelError::Config(_)), "the worker reports a drain that failed after a good job: {e}");
}

#[test]
fn a_panicking_job_fails_its_image_and_the_worker_serves_the_next_one() {
    let worker = worker_of(FakeStream::default());
    let e = worker.submit(|_, _| -> Result<Vec<f32>, ModelError> { panic!("tower exploded") }).unwrap_err();
    assert!(request_text(&e).contains("tower exploded"), "{e}");
    let ok = worker.submit(|_, _| Ok(vec![1.0])).expect("the worker is still serving");
    assert_eq!(ok, vec![1.0]);
}

#[test]
fn a_non_finite_output_is_refused_after_the_drain_and_never_returned() {
    let stream = FakeStream::default();
    let observed = Arc::new(AtomicU64::new(u64::MAX));
    let (watch, seen) = (stream.clone(), observed.clone());
    let worker = PinnedVisionWorker::spawn(
        "test-vision",
        move || Ok(((), stream)),
        move |v: &Vec<f32>| {
            seen.store(watch.pending(), SeqCst);
            check_finite_f32(v)
        },
    )
    .expect("the worker starts");
    let refused = [vec![1.0, f32::NAN], vec![f32::INFINITY], vec![0.0, f32::NEG_INFINITY]];
    for bad in refused {
        let e = worker
            .submit(move |_, st| {
                st.queue(1);
                settle(st, Ok(bad))
            })
            .unwrap_err();
        assert!(request_text(&e).contains("non-finite f32 value(s)"), "{e}");
        assert_eq!(observed.load(SeqCst), 0, "the output was checked after the drain");
    }
    let good = worker.submit(|_, _| Ok(vec![0.5, -3.0])).expect("finite output passes");
    assert_eq!(good, vec![0.5, -3.0]);
}

#[test]
fn a_setup_that_fails_on_the_worker_is_reported_by_spawn_and_no_worker_is_left_behind() {
    let r = PinnedVisionWorker::<(), FakeStream, Vec<f32>>::spawn(
        "test-vision",
        || Err(ModelError::Config("no device".into())),
        |_: &Vec<f32>| Ok(()),
    );
    match r {
        Err(ModelError::Config(m)) => assert_eq!(m, "no device"),
        Err(e) => panic!("the setup error must come back as it was made: {e}"),
        Ok(_) => panic!("a failed setup must not start a worker"),
    }
}

/// A tower that records the thread it was dropped on.
struct Tower {
    dropped_on: Arc<Mutex<Option<ThreadId>>>,
}

impl Drop for Tower {
    fn drop(&mut self) {
        *self.dropped_on.lock().unwrap() = Some(std::thread::current().id());
    }
}

#[test]
fn dropping_the_worker_frees_its_tower_on_its_own_thread_and_joins_that_thread() {
    let dropped_on = Arc::new(Mutex::new(None));
    let d = dropped_on.clone();
    let worker =
        PinnedVisionWorker::spawn("test-vision", move || Ok((Tower { dropped_on: d }, FakeStream::default())), |_: &()| Ok(()))
            .expect("the worker starts");
    let id = worker.thread_id();
    worker.submit(|_, _| Ok(())).expect("job");
    drop(worker);
    assert_eq!(*dropped_on.lock().unwrap(), Some(id), "the tower was freed on the worker's thread before the thread was joined");
}

// ---- the host finiteness checks ----

#[test]
fn the_finiteness_checks_refuse_nan_and_infinity_in_each_format_and_accept_normal_values() {
    assert!(check_finite_f32(&[1.0, -0.0, f32::MIN_POSITIVE, f32::MAX]).is_ok());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(check_finite_f32(&[0.25, bad]).is_err(), "{bad} refused");
    }
    // bf16: 1.0, the smallest subnormal and the largest finite value pass; +inf, -inf and two NaN patterns do not
    assert!(check_finite_bf16(&[0x3F80, 0x0001, 0x7F7F, 0x8000]).is_ok());
    for bad in [0x7F80u16, 0xFF80, 0x7FC0, 0xFFC1] {
        assert!(check_finite_bf16(&[0x3F80, bad]).is_err(), "bf16 {bad:#06x} refused");
    }
    // fp16: 1.0, the smallest subnormal and 65504 pass; +inf, -inf and two NaN patterns do not
    assert!(check_finite_f16(&[0x3C00, 0x0001, 0x7BFF, 0x8000]).is_ok());
    for bad in [0x7C00u16, 0xFC00, 0x7E00, 0x7C01] {
        assert!(check_finite_f16(&[0x3C00, bad]).is_err(), "f16 {bad:#06x} refused");
    }
}

#[test]
fn the_refusal_counts_the_bad_values_and_names_the_first_one() {
    let e = check_finite_f32(&[1.0, f32::NAN, 2.0, f32::INFINITY]).unwrap_err();
    let m = request_text(&e);
    assert!(m.contains("2 non-finite f32 value(s)"), "{m}");
    assert!(m.contains("the first at element 1"), "{m}");
}
