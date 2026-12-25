//! Threads that make the calls with nothing to watch. A helper runs no Java: it takes a [`Job`],
//! which owns all it touches, reports the operation and writes the descriptor the poller watches.
//! It has every signal blocked, so no handler runs on it, and it ends with the process.

use std::{
    collections::VecDeque,
    mem::MaybeUninit,
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
    ptr,
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

use super::{Errno, Job, OpId};
use crate::net::sys;

/// Enough for a system call and the C library's name lookup.
const STACK: usize = 256 * 1024;

#[derive(Default)]
struct State {
    jobs: VecDeque<(OpId, Job<OwnedFd>)>,
    done: Vec<OpId>,
    /// How many threads wait for a job.
    idle: usize,
    /// Set when the backend is dropped, which ends the threads.
    ending: bool,
}

/// What a thread rings to end the poller's wait. The threads share it, so it stays open for as
/// long as one of them can ring.
struct Bell {
    /// The descriptor the poller watches: an `eventfd`, or the read end of a pipe.
    ready: OwnedFd,
    #[cfg(target_os = "macos")]
    ring: OwnedFd,
}

/// A new descriptor, above the standard three, of a number a call just returned.
fn own(fd: RawFd) -> Result<OwnedFd, Errno> {
    // SAFETY: The descriptor is new and nothing else owns it.
    sys::above_standard(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
impl Bell {
    fn new() -> Result<Self, Errno> {
        // SAFETY: `eventfd` has no preconditions.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(sys::errno());
        }
        Ok(Self { ready: own(fd)? })
    }

    fn ring(&self) {
        let one = 1_u64;
        // SAFETY: An `eventfd` takes eight bytes. The write fails only when the count would
        // overflow, and then the descriptor is readable already.
        let _ = unsafe { libc::write(self.ready.as_raw_fd(), (&raw const one).cast(), 8) };
    }

    /// Makes the descriptor unreadable until the next ring.
    fn clear(&self) {
        let mut count = 0_u64;
        // SAFETY: An `eventfd` gives eight bytes.
        let _ = unsafe { libc::read(self.ready.as_raw_fd(), ptr::from_mut(&mut count).cast(), 8) };
    }
}

#[cfg(target_os = "macos")]
impl Bell {
    fn new() -> Result<Self, Errno> {
        let mut ends = [0; 2];
        // SAFETY: `pipe` writes two descriptors into `ends`.
        if unsafe { libc::pipe(ends.as_mut_ptr()) } != 0 {
            return Err(sys::errno());
        }
        // Both are owned before either can fail, so none is left open.
        let [ready, ring] = ends.map(own);
        let (ready, ring) = (ready?, ring?);
        for end in [&ready, &ring] {
            sys::close_on_exec(end.as_raw_fd())?;
            sys::set_nonblocking(end.as_raw_fd(), true)?;
        }
        Ok(Self { ready, ring })
    }

    fn ring(&self) {
        // The write fails only when the pipe is full, and then it is readable already.
        // SAFETY: One byte from a live buffer.
        let _ = unsafe { libc::write(self.ring.as_raw_fd(), b"r".as_ptr().cast(), 1) };
    }

    /// Takes what was rung. More than the buffer holds leaves the pipe readable, so the next
    /// collection takes the rest.
    fn clear(&self) {
        let mut bytes = [0_u8; 64];
        // SAFETY: The read writes only into `bytes`.
        let _ = unsafe { libc::read(self.ready.as_raw_fd(), bytes.as_mut_ptr().cast(), 64) };
    }
}

struct Shared {
    state: Mutex<State>,
    more: Condvar,
    /// Rung after each job.
    bell: Bell,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("a helper does not panic")
    }
}

pub(crate) struct Helpers(Arc<Shared>);

impl Helpers {
    pub(crate) fn new() -> Result<Self, Errno> {
        let bell = Bell::new()?;
        // Here no helper has started, and `setlocale` may not run beside one.
        crate::stdio::locale_codeset();
        Ok(Self(Arc::new(Shared {
            state: Mutex::default(),
            more: Condvar::new(),
            bell,
        })))
    }

    /// The descriptor that is readable once a job has ended.
    pub(crate) fn ready_fd(&self) -> RawFd {
        self.0.bell.ready.as_raw_fd()
    }

    /// Gives `job` to an idle thread, or to a new one. A job never waits for another to end,
    /// which could be waiting for it.
    pub(crate) fn submit(&self, op: OpId, job: Job<OwnedFd>) -> Result<(), Job<OwnedFd>> {
        let mut state = self.0.state();
        if state.idle <= state.jobs.len() && !start_thread(&self.0) {
            return Err(job);
        }
        state.jobs.push_back((op, job));
        self.0.more.notify_one();
        Ok(())
    }

    /// The operations whose jobs have ended since the last call.
    pub(crate) fn take_done(&self) -> Vec<OpId> {
        // Cleared before the list is taken, so a job that ends after that rings again.
        self.0.bell.clear();
        std::mem::take(&mut self.0.state().done)
    }
}

impl Drop for Helpers {
    fn drop(&mut self) {
        self.0.state().ending = true;
        self.0.more.notify_all();
    }
}

/// Starts a detached thread that works for `shared`, or returns false when the system refuses it.
fn start_thread(shared: &Arc<Shared>) -> bool {
    let argument = Arc::into_raw(Arc::clone(shared));
    let mut all = MaybeUninit::<libc::sigset_t>::uninit();
    let mut before = MaybeUninit::<libc::sigset_t>::uninit();
    let mut attributes = MaybeUninit::<libc::pthread_attr_t>::uninit();
    let mut thread: libc::pthread_t = 0;
    // SAFETY: Every pointer is to a live local. `sigfillset` initializes `all`,
    // `pthread_sigmask` initializes `before`, and `pthread_attr_init` initializes `attributes`.
    // The thread owns the reference `argument` counts.
    let made = unsafe {
        assert_eq!(libc::sigfillset(all.as_mut_ptr()), 0);
        // The thread takes its maker's mask.
        assert_eq!(
            libc::pthread_sigmask(libc::SIG_SETMASK, all.as_ptr(), before.as_mut_ptr()),
            0
        );
        assert_eq!(libc::pthread_attr_init(attributes.as_mut_ptr()), 0);
        assert_eq!(
            libc::pthread_attr_setstacksize(attributes.as_mut_ptr(), STACK),
            0
        );
        assert_eq!(
            libc::pthread_attr_setdetachstate(
                attributes.as_mut_ptr(),
                libc::PTHREAD_CREATE_DETACHED
            ),
            0
        );
        let made = libc::pthread_create(
            &mut thread,
            attributes.as_ptr(),
            work,
            argument.cast_mut().cast(),
        );
        assert_eq!(libc::pthread_attr_destroy(attributes.as_mut_ptr()), 0);
        assert_eq!(
            libc::pthread_sigmask(libc::SIG_SETMASK, before.as_ptr(), ptr::null_mut()),
            0
        );
        made
    };
    if made != 0 {
        // SAFETY: No thread took the reference.
        drop(unsafe { Arc::from_raw(argument) });
    }
    made == 0
}

extern "C" fn work(shared: *mut libc::c_void) -> *mut libc::c_void {
    // SAFETY: `start_thread` gives each thread one counted reference.
    let shared = unsafe { Arc::from_raw(shared.cast_const().cast::<Shared>()) };
    let mut state = shared.state();
    loop {
        let Some((op, job)) = state.jobs.pop_front() else {
            if state.ending {
                return ptr::null_mut();
            }
            state.idle += 1;
            state = shared.more.wait(state).expect("a helper does not panic");
            state.idle -= 1;
            continue;
        };
        drop(state);
        run(job);
        state = shared.state();
        state.done.push(op);
        shared.bell.ring();
    }
}

pub(super) fn run(job: Job<OwnedFd>) {
    match job {
        // With a linger time set, `close` returns once the peer has the data or the time is up.
        Job::Close(socket) => {
            sys::shut_down_output(socket.as_raw_fd());
            // macOS does not wait in the close of a socket that is not blocking.
            #[cfg(target_os = "macos")]
            sys::set_nonblocking(socket.as_raw_fd(), false).expect("an open socket");
            drop(socket);
        }
        Job::Run(work) => (work.0)(),
    }
}
