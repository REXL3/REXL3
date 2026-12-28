//! A reply channel (`gb_server::flow`) whose producer ends the reply in the same moment as its reader starts to wait. The reader looks for a
//! failure, then waits for a message or the end of the channel, and both can come between those two steps. It must still learn why the reply
//! ended: an expired request is a `request_timeout`, never "the response producer ended before a terminal stream event".
//!
//! No thread and no luck: a reader copies its task's waker each time it starts to wait for something, so a waker that lets the producer act
//! when it is copied puts the producer's last steps between two steps of the reader, at every such place in turn.

use gb_server::flow::{channel, Message, Receiver, Sender};
use gb_server::runtime::{FailKind, SeqError};
use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

#[derive(Clone, Debug, PartialEq)]
enum Item {
    Token(u32),
    End(FailKind),
}

impl Message for Item {
    fn retained_bytes(&self) -> usize {
        4
    }
    fn failure(e: SeqError) -> Self {
        Self::End(e.kind)
    }
}

type Act = Box<dyn FnOnce()>;

/// The task of a reader: the producer acts when its waker is copied for the `at`-th time.
struct Task {
    at: usize,
    copies: Cell<usize>,
    act: RefCell<Option<Act>>,
    woken: Cell<bool>,
}

static TASK: RawWakerVTable = RawWakerVTable::new(copy, wake, wake, |_| {});

// SAFETY of these three: the pointer is the leaked `Task` of `Task::waker`, and its wakers stay on the test's own thread.
unsafe fn task(p: *const ()) -> &'static Task {
    unsafe { &*p.cast() }
}
unsafe fn copy(p: *const ()) -> RawWaker {
    let t = unsafe { task(p) };
    t.copies.set(t.copies.get() + 1);
    if t.copies.get() == t.at {
        let act = t.act.borrow_mut().take().unwrap();
        act();
    }
    RawWaker::new(p, &TASK)
}
unsafe fn wake(p: *const ()) {
    unsafe { task(p) }.woken.set(true);
}

impl Task {
    fn waker(&'static self) -> Waker {
        unsafe { Waker::from_raw(RawWaker::new((self as *const Task).cast(), &TASK)) }
    }
    /// What `rx` gives next. Like a task, it looks again only when it was woken.
    fn next(&'static self, rx: &mut Receiver<Item>) -> Poll<Option<Item>> {
        let waker = self.waker();
        let mut item = pin!(rx.recv());
        loop {
            self.woken.set(false);
            if let Poll::Ready(x) = item.as_mut().poll(&mut Context::from_waker(&waker)) {
                return Poll::Ready(x);
            }
            if !self.woken.get() {
                return Poll::Pending;
            }
        }
    }
}

/// Everything the reader gets, to the end of the channel, when `producer` acts as the reader copies its waker for the `at`-th time and then
/// leaves; `None` when the reader waits without so many copies.
fn reply(at: usize, producer: impl FnOnce(&Sender<Item>) + 'static) -> Option<Vec<Item>> {
    let (tx, mut rx) = channel::<Item>();
    let act: Act = Box::new(move || {
        producer(&tx);
        drop(tx);
    });
    let task: &'static Task =
        Box::leak(Box::new(Task { at, copies: Cell::new(0), act: RefCell::new(Some(act)), woken: Cell::new(false) }));
    let mut got = Vec::new();
    loop {
        match task.next(&mut rx) {
            Poll::Ready(Some(item)) => got.push(item),
            Poll::Ready(None) => {
                assert_eq!(task.next(&mut rx), Poll::Ready(None), "after {got:?} and the end, one more");
                return Some(got);
            }
            Poll::Pending => {
                assert!(task.act.borrow().is_some(), "after {got:?} the reader waits and nobody will wake it");
                return None;
            }
        }
    }
}

fn expire(tx: &Sender<Item>) {
    tx.fail(SeqError { kind: FailKind::RequestTimeout, message: "the request deadline expired".into() });
}

#[test]
fn a_reply_that_ends_while_its_reader_starts_to_wait_ends_with_its_reason() {
    use Item::{End, Token};
    let mut places = 0;
    while let Some(expired) = reply(places + 1, expire) {
        places += 1;
        assert_eq!(expired, [End(FailKind::RequestTimeout)], "expired at place {places}");
        assert_eq!(reply(places, |_| {}).unwrap(), [], "left without a word at place {places}");
        assert_eq!(reply(places, |tx| tx.send(Token(7)).unwrap()).unwrap(), [Token(7)], "finished at place {places}");
        // the token may be read before the failure is seen; the reason is never missing
        let cut = reply(places, |tx| {
            tx.send(Token(7)).unwrap();
            expire(tx);
        });
        let reason = End(FailKind::RequestTimeout);
        assert!([vec![reason.clone()], vec![Token(7), reason]].contains(cut.as_ref().unwrap()), "cut at place {places}: {cut:?}");
    }
    assert!(places >= 2, "a reader waits for a failure and for a message, yet copied its waker only {places} times");
}
