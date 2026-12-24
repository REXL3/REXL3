//! Boot phases and identity facts, recorded once per process.
//!
//! Each phase is logged as one `key=value` line (`rexl3 event=boot phase=target_loaded t=14.376 gib=14.65`) and kept here, so
//! `/metrics` can export `rexl3_boot_phase_seconds{phase}` and tools never have to parse the wording of a log line. Facts such
//! as the pack fingerprints are kept as name/value pairs for the same reason.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
thread_local! { static CANCEL: std::cell::RefCell<Option<Arc<AtomicBool>>> = const { std::cell::RefCell::new(None) }; }
/// Typed cooperative stop, NOT an engine panic. Only raised at quiescent safe boundaries.
#[derive(Debug)]
pub struct Cancelled;
/// A boot the engine refused by name (a memory plan that does not fit, an unvalidated pack, a pack the loader refuses), NOT an engine
/// panic. Raised by [`refuse`] from the engine builder after the caller has printed its `error: cannot start the engine: ...` line; the
/// runtime reports it as a refused boot (`event=engine_failed panicked=false boot_refused=true`) and the process exits 101 as before.
#[derive(Debug)]
pub struct Refused(pub String);
/// End the engine build with [`Refused`]. `resume_unwind` does not run the panic hook, so a refusal prints no `thread ... panicked at`
/// text and no backtrace note: the reason is printed once by the caller and once on the fatal lines.
pub fn refuse(reason: impl Into<String>) -> ! {
    std::panic::resume_unwind(Box::new(Refused(reason.into())))
}
pub fn install_cancel(flag: Arc<AtomicBool>) {
    CANCEL.with(|c| *c.borrow_mut() = Some(flag));
}
pub fn cancel_requested() -> bool {
    CANCEL.with(|c| c.borrow().as_ref().is_some_and(|f| f.load(Ordering::Acquire)))
}
pub fn checkpoint() {
    if cancel_requested() {
        std::panic::resume_unwind(Box::new(Cancelled));
    }
}
use std::time::Instant;

#[derive(Clone, Debug, PartialEq)]
pub struct Phase {
    pub name: &'static str,
    /// Seconds since [`start`].
    pub secs: f64,
    /// Memory the phase made resident, when it has a size.
    pub gib: Option<f64>,
}

static START: OnceLock<Instant> = OnceLock::new();
static PHASES: Mutex<Vec<Phase>> = Mutex::new(Vec::new());
static FACTS: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());

/// Fix time zero. Call first thing in `main`; later calls do nothing.
pub fn start() {
    START.get_or_init(Instant::now);
}

/// Seconds since [`start`] (which runs now if nobody called it).
pub fn elapsed() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Record and log a phase. A phase recorded twice keeps its first time.
pub fn mark(name: &'static str, gib: Option<f64>) {
    let secs = elapsed();
    let mut p = PHASES.lock().unwrap_or_else(|e| e.into_inner());
    if p.iter().any(|x| x.name == name) {
        return;
    }
    match gib {
        Some(g) => eprintln!("rexl3 event=boot phase={name} t={secs:.3} gib={g:.2}"),
        None => eprintln!("rexl3 event=boot phase={name} t={secs:.3}"),
    }
    p.push(Phase { name, secs, gib });
}

/// Every phase recorded so far, in order.
pub fn phases() -> Vec<Phase> {
    PHASES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Record an identity fact (replacing an earlier value under the same name).
pub fn fact(name: &'static str, value: impl Into<String>) {
    let value = value.into();
    let mut f = FACTS.lock().unwrap_or_else(|e| e.into_inner());
    match f.iter_mut().find(|(n, _)| *n == name) {
        Some(slot) => slot.1 = value,
        None => f.push((name, value)),
    }
}

/// Every fact recorded so far, in order.
pub fn facts() -> Vec<(&'static str, String)> {
    FACTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Progress of a background task that runs after ready (a page-cache warm, for example): bytes done of a total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub task: &'static str,
    pub done: u64,
    pub total: u64,
}

static PROGRESS: Mutex<Vec<Progress>> = Mutex::new(Vec::new());

/// Record a background task's progress (replacing its earlier figure). `/metrics` exports it once any task reported.
pub fn progress(task: &'static str, done: u64, total: u64) {
    let mut p = PROGRESS.lock().unwrap_or_else(|e| e.into_inner());
    match p.iter_mut().find(|x| x.task == task) {
        Some(slot) => *slot = Progress { task, done, total },
        None => p.push(Progress { task, done, total }),
    }
}

/// Every background task's latest progress, in the order the tasks first reported.
pub fn progress_all() -> Vec<Progress> {
    PROGRESS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_keep_their_first_time_and_facts_their_last_value() {
        start();
        mark("test_phase", Some(1.5));
        let first = phases().into_iter().find(|p| p.name == "test_phase").unwrap();
        mark("test_phase", None);
        let again = phases().into_iter().find(|p| p.name == "test_phase").unwrap();
        assert_eq!(first, again);
        assert_eq!(first.gib, Some(1.5));
        fact("test_fact", "a");
        fact("test_fact", "b");
        assert_eq!(facts().iter().filter(|(n, _)| *n == "test_fact").map(|(_, v)| v.as_str()).collect::<Vec<_>>(), ["b"]);
    }

    #[test]
    fn progress_keeps_one_latest_figure_per_task() {
        progress("test_task", 0, 10);
        progress("test_task", 7, 10);
        let mine: Vec<_> = progress_all().into_iter().filter(|p| p.task == "test_task").collect();
        assert_eq!(mine, [Progress { task: "test_task", done: 7, total: 10 }]);
    }
}
