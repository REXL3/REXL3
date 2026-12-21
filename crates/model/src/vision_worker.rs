//! The vision encoder's runtime, shared by the families whose towers need one host thread: a pinned worker thread per tower, drained on every
//! path, and a non-finite check on what it returns.
//!
//! [`PinnedVisionWorker`] owns a tower and the stream its work is queued on, on a thread of its own, and runs every encode there, one at a
//! time. The device work of a tower is therefore always issued from one host thread. That matters because a cuBLAS handle belongs to the
//! host thread that created it and is never destroyed: encoding on whichever thread of a blocking pool is free would create one for each
//! new pool thread, a slow leak of device memory in a server that runs for days.
//!
//! Three guarantees hold on every path, the error paths included:
//!
//! * **Drain.** A job settles the work it queued ([`settle`]) before the buffers that work writes can be dropped, **and** holds a
//!   [`DrainOnDrop`] guard declared after its output buffer, so even a panic inside the encoder drains the stream before the buffer frees.
//!   The worker drains after every job too, so no result leaves the worker with work still queued.
//! * **Errors are per image.** A job that fails, or panics, fails that image only; the worker serves the next one.
//! * **Finite output.** The output is checked for NaN and infinity after the drain and before it is returned, so non-finite features never
//!   reach the language model. The host checks are [`check_finite_f32`], [`check_finite_bf16`] and [`check_finite_f16`]; the device forms
//!   [`check_device_f32`] and [`check_device_bf16`] read the buffer back in chunks, so the host never holds a whole tensor.
//!
//! Device binding: a worker runs on the device its process uses. Main's CUDA runtime has no device selection, so a worker cannot pin a device of
//! its own; on a single-GPU host that is the only device, and a multi-rank deployment runs one process per device.

use crate::error::ModelError;
use gb_cuda::DevBuf;
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Sender};
use std::thread::{JoinHandle, ThreadId};

/// What the worker needs from a stream: a drain that returns once every operation queued on it has completed.
pub trait Drain {
    fn drain(&self) -> Result<(), ModelError>;
}

impl Drain for gb_cuda::Stream {
    fn drain(&self) -> Result<(), ModelError> {
        self.sync().map_err(ModelError::from)
    }
}

/// Drains `stream`, then gives back what the queued work produced: the queued error first, then a failed drain, else the value. A job
/// calls this right after it queues work, so the buffers the work writes are still alive when the drain has completed, whichever way the
/// work went.
pub fn settle<D: Drain + ?Sized, R>(stream: &D, queued: Result<R, ModelError>) -> Result<R, ModelError> {
    let drained = stream.drain();
    let value = queued?;
    drained?;
    Ok(value)
}

/// Drains the stream when dropped, unless it is defused first. A job declares the guard **after** the output buffer it writes: locals drop
/// in reverse declaration order, so on a panic the guard drains the stream and only then does the buffer free (`cudaFree`), never while
/// writes are still queued. On the normal path [`settle`] drains and [`defuse`](DrainOnDrop::defuse) stands the guard down, so the stream
/// is drained once.
pub struct DrainOnDrop<'a, D: Drain + ?Sized> {
    stream: &'a D,
    armed: bool,
}

impl<'a, D: Drain + ?Sized> DrainOnDrop<'a, D> {
    pub fn new(stream: &'a D) -> Self {
        Self { stream, armed: true }
    }

    /// Stands the guard down without draining; the caller has already drained the stream (for example through [`settle`]).
    pub fn defuse(mut self) {
        self.armed = false;
    }
}

impl<D: Drain + ?Sized> Drop for DrainOnDrop<'_, D> {
    fn drop(&mut self) {
        // an unwind is already in flight when this runs on the panic path, so the drain's error has nowhere to go
        if self.armed {
            let _ = self.stream.drain();
        }
    }
}

/// One unit of work for the worker: it runs with the worker's tower and stream and returns the output.
type Job<T, S, O> = Box<dyn FnOnce(&mut T, &S) -> Result<O, ModelError> + Send>;

struct Envelope<T, S, O> {
    job: Job<T, S, O>,
    reply: Sender<Result<O, ModelError>>,
}

/// A tower and its stream on a thread of their own, serving encodes one at a time. See the module documentation.
pub struct PinnedVisionWorker<T, S, O> {
    jobs: Option<Sender<Envelope<T, S, O>>>,
    thread: Option<JoinHandle<()>>,
    thread_id: ThreadId,
}

impl<T, S, O> PinnedVisionWorker<T, S, O>
where
    T: Send + 'static,
    S: Drain + 'static,
    O: Send + 'static,
{
    /// Starts the worker thread. The thread calls `make` for the tower and the stream it will own and use: a tower built on the boot thread
    /// and moved into `make` is fine (the stream and the cuBLAS handle are created lazily on the worker), and so is one constructed inside
    /// `make`. The worker then serves jobs until it is dropped. `check` vets every output after the drain; an output it refuses is an error
    /// and is dropped.
    pub fn spawn<Make, Check>(name: &str, make: Make, check: Check) -> Result<Self, ModelError>
    where
        Make: FnOnce() -> Result<(T, S), ModelError> + Send + 'static,
        Check: Fn(&O) -> Result<(), ModelError> + Send + 'static,
    {
        let (jobs, inbox) = channel::<Envelope<T, S, O>>();
        let (ready, started) = channel::<Result<ThreadId, ModelError>>();
        let thread = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let (mut tower, stream) = match make() {
                    Ok(made) => made,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let _ = ready.send(Ok(std::thread::current().id()));
                for Envelope { job, reply } in inbox {
                    let _ = reply.send(run(job, &mut tower, &stream, &check));
                }
                // the inbox is closed: the tower and the stream are freed here, on the thread that made them
            })
            .map_err(|e| ModelError::Config(format!("cannot start the vision worker thread {name}: {e}")))?;
        match started.recv() {
            Ok(Ok(thread_id)) => Ok(Self { jobs: Some(jobs), thread: Some(thread), thread_id }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(_) => {
                let _ = thread.join();
                Err(ModelError::Config(format!("the vision worker thread {name} stopped before it was ready")))
            }
        }
    }

    /// Runs `job` on the worker and waits for its output, which has been drained and checked. Jobs run one at a time, in submission order.
    pub fn submit<F>(&self, job: F) -> Result<O, ModelError>
    where
        F: FnOnce(&mut T, &S) -> Result<O, ModelError> + Send + 'static,
    {
        let gone = || ModelError::Request("the vision worker thread has stopped".into());
        let (reply, answer) = channel();
        let jobs = self.jobs.as_ref().ok_or_else(gone)?;
        jobs.send(Envelope { job: Box::new(job), reply }).map_err(|_| gone())?;
        answer.recv().map_err(|_| gone())?
    }

    /// The worker thread's id. Every job runs on it.
    pub fn thread_id(&self) -> ThreadId {
        self.thread_id
    }
}

impl<T, S, O> Drop for PinnedVisionWorker<T, S, O> {
    fn drop(&mut self) {
        // closing the inbox ends the worker's loop; the thread then frees its tower and stream and exits
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One job on the worker: run it, drain the stream whatever it did, then check its output.
fn run<T, S: Drain, O, C: Fn(&O) -> Result<(), ModelError> + ?Sized>(
    job: Job<T, S, O>,
    tower: &mut T,
    stream: &S,
    check: &C,
) -> Result<O, ModelError> {
    let queued = catch_unwind(AssertUnwindSafe(|| job(tower, stream)));
    let drained = stream.drain();
    let value = match queued {
        Ok(result) => result?,
        Err(panic) => {
            return Err(ModelError::Request(format!("the vision encoder panicked on this image: {}", panic_text(panic.as_ref()))))
        }
    };
    drained?;
    check(&value)?;
    Ok(value)
}

fn panic_text(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("(no message)")
}

/// The first non-finite element (its index, offset by `base`) and how many there are, if any.
fn first_bad<T: Copy>(values: &[T], base: usize, bad: impl Fn(T) -> bool) -> Option<(usize, usize)> {
    let (mut first, mut count) = (None, 0usize);
    for (i, &v) in values.iter().enumerate() {
        if bad(v) {
            count += 1;
            first.get_or_insert(base + i);
        }
    }
    first.map(|f| (f, count))
}

fn verdict(kind: &str, bad: Option<(usize, usize)>) -> Result<(), ModelError> {
    match bad {
        None => Ok(()),
        Some((first, count)) => Err(ModelError::Request(format!(
            "the vision encoder produced {count} non-finite {kind} value(s) (NaN or infinity; the first at element {first}): the image is \
             refused before the language model reads it"
        ))),
    }
}

/// Host `f32` values: every value finite.
pub fn check_finite_f32(values: &[f32]) -> Result<(), ModelError> {
    verdict("f32", first_bad(values, 0, |v: f32| !v.is_finite()))
}

/// Host bf16 bit patterns: non-finite exactly when the eight exponent bits are all ones.
pub fn check_finite_bf16(bits: &[u16]) -> Result<(), ModelError> {
    verdict("bf16", first_bad(bits, 0, |b: u16| (b & 0x7F80) == 0x7F80))
}

/// Host fp16 bit patterns: non-finite exactly when the five exponent bits are all ones.
pub fn check_finite_f16(bits: &[u16]) -> Result<(), ModelError> {
    verdict("f16", first_bad(bits, 0, |b: u16| (b & 0x7C00) == 0x7C00))
}

/// Elements read back per chunk when a device buffer is checked: the host holds one chunk (256 KiB of `f32`), never the tensor.
const CHECK_CHUNK_ELEMS: usize = 1 << 16;

/// Reads a device buffer of `T` back in chunks and reports its first non-finite element, as [`first_bad`] does, over the whole buffer.
/// The buffer must be drained: the worker checks only after the drain.
fn scan_device<T: Copy + Default>(buf: &DevBuf, bad: impl Fn(T) -> bool) -> Result<Option<(usize, usize)>, ModelError> {
    let size = std::mem::size_of::<T>();
    let n = buf.bytes() / size;
    let mut host = vec![T::default(); CHECK_CHUNK_ELEMS.min(n)];
    let (mut at, mut first, mut count) = (0usize, None, 0usize);
    while at < n {
        let m = CHECK_CHUNK_ELEMS.min(n - at);
        buf.download_range(at * size, &mut host[..m])?;
        if let Some((f, c)) = first_bad(&host[..m], at, &bad) {
            count += c;
            first.get_or_insert(f);
        }
        at += m;
    }
    Ok(first.map(|f| (f, count)))
}

/// A device `f32` buffer (drained): every value finite.
pub fn check_device_f32(buf: &DevBuf) -> Result<(), ModelError> {
    verdict("f32", scan_device::<f32>(buf, |v| !v.is_finite())?)
}

/// A device bf16 buffer (drained): every value finite.
pub fn check_device_bf16(buf: &DevBuf) -> Result<(), ModelError> {
    verdict("bf16", scan_device::<u16>(buf, |b| (b & 0x7F80) == 0x7F80)?)
}
