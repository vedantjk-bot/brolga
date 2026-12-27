//! How a task of a program with threads waits for I/O: it parks in the scheduler, which waits in
//! the poller when no task is ready.
//!
//! The runtime reaches these functions only through [`JRT_IO_PATHS`], which compiled code alone
//! names, so a program that cannot wait for I/O beside other threads links none of them.

use std::{
    cell::RefCell,
    os::fd::OwnedFd,
    ptr,
    sync::atomic::{AtomicPtr, Ordering},
};

use super::{
    Direction, Errno, IoHooks, Job, Output, Poller, Request, Source,
    calls::{Calls, Failure, Turn},
};
use crate::{
    gc::{self, JrtObjectHeader},
    net,
    sched::{Clock as _, IoWait, Nanos, TaskRef, Timeout},
    tasks::{self, Monotonic},
};

thread_local! {
    static CALLS: RefCell<Option<Calls<Poller>>> = const { RefCell::new(None) };
}

/// Runs `f` on the calls under way, making the poller when there is none. `f` switches no task.
fn with_calls<R>(f: impl FnOnce(&mut Calls<Poller>) -> R) -> Result<R, Errno> {
    CALLS.with_borrow_mut(|calls| {
        if calls.is_none() {
            *calls = Some(Calls::new(Poller::new()?));
        }
        Ok(f(calls.as_mut().expect("just made")))
    })
}

/// Makes a call on a socket, which gives up after the time in milliseconds when that is not 0.
/// The other tasks run while it waits, and the Java objects the call uses are kept alive.
type CallPath = fn(
    Source,
    Direction,
    Request,
    IoWait,
    u64,
    [*mut JrtObjectHeader; 2],
) -> Result<Output<OwnedFd>, Failure>;

/// What the runtime's sockets call in a program that can wait beside other threads.
pub struct IoPaths {
    hooks: IoHooks,
    pub(crate) call: CallPath,
    /// Ends every call on a socket. The caller closes its descriptor after this.
    pub(crate) close: fn(Source),
    /// Makes a job's call on a helper while the other tasks run. Gives the job back when no
    /// thread can be had for it. With no descriptor left for a poller the job is dropped.
    pub(crate) helper: fn(Job<OwnedFd>) -> Result<(), Job<OwnedFd>>,
}

fn call(
    on: Source,
    direction: Direction,
    request: Request,
    wait: IoWait,
    timeout: u64,
    roots: [*mut JrtObjectHeader; 2],
) -> Result<Output<OwnedFd>, Failure> {
    let deadline = match timeout {
        0 => Timeout::Never,
        millis => Timeout::At(
            Monotonic
                .now()
                .saturating_add(millis.saturating_mul(1_000_000)),
        ),
    };
    tasks::rooted(roots[0], || {
        gc::with_gc_roots([roots[1]], |_| {
            run_call(on, direction, request, wait, deadline)
        })
    })
}

fn run_call(
    on: Source,
    direction: Direction,
    request: Request,
    wait: IoWait,
    deadline: Timeout,
) -> Result<Output<OwnedFd>, Failure> {
    let park = |queued, wait| {
        if gc::in_callback() {
            tasks::hold_for_io(on.fd, direction, queued, wait, deadline)
        } else {
            tasks::park_io(if queued { IoWait::Queued } else { wait }, deadline)
        }
    };
    let mut retrying = false;
    'accept: loop {
        // A call that never has to wait would otherwise keep the only thread.
        if !gc::in_callback() {
            tasks::give_way_if_due();
        }
        // Another task may have closed the socket meanwhile, and its descriptor's number may name
        // something else by now.
        if !net::is_open(on.handle) {
            return Err(Failure::Closed);
        }
        if retrying && accept_deadline_passed(deadline, Monotonic.now()) {
            return Err(Failure::TimedOut);
        }
        let task = tasks::current_task();
        let mut turn =
            with_calls(|calls| calls.begin(task, on, direction, request)).map_err(Failure::Os)?;
        loop {
            let why = match turn {
                Turn::Done(result) => {
                    if retry_accept(request, &result) {
                        retrying = true;
                        continue 'accept;
                    }
                    return result;
                }
                Turn::Queue => park(true, wait),
                Turn::Park => park(false, wait),
                Turn::Drain => tasks::park_io(IoWait::Platform, Timeout::Never),
            };
            turn = with_calls(|calls| {
                calls.resume(task, on.handle, direction, why, &mut tasks::io_ready)
            })
            .expect("the poller of a parked call");
        }
    }
}

/// A discarded peer retries as a new queued attempt, so deadlines and other tasks get a turn.
fn retry_accept(request: Request, result: &Result<Output<OwnedFd>, Failure>) -> bool {
    matches!(
        (request, result),
        (
            Request::Accept,
            Err(Failure::Os(libc::EINTR | libc::ECONNABORTED))
        )
    )
}

fn accept_deadline_passed(deadline: Timeout, now: Nanos) -> bool {
    matches!(deadline, Timeout::At(until) if now >= until)
}

fn close(on: Source) {
    // With no poller there is no call to end.
    CALLS.with_borrow_mut(|calls| {
        if let Some(calls) = calls {
            calls.close(on, &mut tasks::io_ready);
        }
    });
}

fn helper(job: Job<OwnedFd>) -> Result<(), Job<OwnedFd>> {
    // A callback from C keeps the thread, so a helper would let nothing else run.
    if gc::in_callback() {
        super::helper::run(job);
        return Ok(());
    }
    let task = tasks::current_task();
    let op = match with_calls(|calls| calls.submit(task, job)) {
        Ok(Ok(op)) => op,
        Ok(Err(job)) => return Err(job),
        Err(_) => return Ok(()),
    };
    // Nothing but the job's end resumes the task: there is nothing to close, and an interrupt
    // does not end the wait.
    tasks::rooted(ptr::null_mut(), || {
        loop {
            tasks::park_io(IoWait::Platform, Timeout::Never);
            if with_calls(|calls| calls.job_over(op)).expect("the job's poller") {
                return Ok(());
            }
        }
    })
}

fn wait(until: Option<Nanos>, ready: &mut dyn FnMut(TaskRef)) -> Option<i32> {
    with_calls(|calls| calls.wait(until, ready))
        .expect("a task waits for I/O, so there is a poller")
}

fn reset() {
    CALLS.with_borrow_mut(|calls| *calls = None);
    CURRENT.store(ptr::null_mut(), Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub static JRT_IO_PATHS: IoPaths = IoPaths {
    hooks: IoHooks { wait, reset },
    call,
    close,
    helper,
};

static CURRENT: AtomicPtr<IoPaths> = AtomicPtr::new(ptr::null_mut());

/// The paths, in a program that registered them.
pub(crate) fn registered() -> Option<&'static IoPaths> {
    // SAFETY: Only `jrt_set_io_paths` stores a pointer, and only one to a static.
    unsafe { CURRENT.load(Ordering::Relaxed).as_ref() }
}

pub(crate) fn register(paths: &'static IoPaths) {
    CURRENT.store(ptr::from_ref(paths).cast_mut(), Ordering::Relaxed);
    super::register(&paths.hooks);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poller::Buffer;
    use std::ptr::NonNull;

    #[test]
    fn only_discarded_accepts_retry_and_their_deadlines_do_not_restart() {
        let mut bytes = [0u8];
        // SAFETY: This byte remains alive for every request; none of them performs I/O here.
        let buffer = unsafe { Buffer::new(NonNull::from(&mut bytes[..]).cast(), 1) };
        for request in [
            Request::Accept,
            Request::Connect("127.0.0.1:1".parse().unwrap()),
            Request::Read(buffer),
            Request::Write(buffer),
            Request::Urgent(buffer),
        ] {
            assert!(!retry_accept(request, &Ok(Output::Done)));
            for failure in [
                Failure::Closed,
                Failure::TimedOut,
                Failure::Interrupted,
                Failure::Os(libc::EINTR),
                Failure::Os(libc::ECONNABORTED),
                Failure::Os(libc::EAGAIN),
                Failure::Os(libc::EINVAL),
                Failure::Os(libc::ECONNRESET),
            ] {
                let expected = matches!(request, Request::Accept)
                    && matches!(failure, Failure::Os(libc::EINTR | libc::ECONNABORTED));
                assert_eq!(retry_accept(request, &Err(failure)), expected);
            }
        }
        for until in [0, 1, 100, u64::MAX] {
            for now in [0, 1, 99, 100, 101, u64::MAX] {
                assert!(!accept_deadline_passed(Timeout::Never, now));
                assert_eq!(
                    accept_deadline_passed(Timeout::At(until), now),
                    now >= until
                );
            }
        }
    }
}
