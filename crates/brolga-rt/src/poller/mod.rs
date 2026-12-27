//! Waiting for I/O: the interface of a backend that waits for operations, and the names they go
//! by. Nothing here makes a system call.
//!
//! An operation is tried first, by [`Backend::start`]. One that cannot finish then has an owner
//! in the backend until it is over: the owner keeps the memory the operation may still use, so
//! neither a cancel nor a close can leave it writing into memory that has another use by then.
//! The layer above ([`calls`]) queues the calls on one handle and tells which task to wake.

pub(crate) mod calls;
#[cfg(target_os = "linux")]
mod epoll;
#[cfg(test)]
pub(crate) mod fake;
mod helper;
#[cfg(target_os = "macos")]
mod kqueue;
pub(crate) mod paths;
pub(crate) mod ready;

/// The system's backend.
#[cfg(target_os = "linux")]
pub(crate) type Poller = ready::Ready<epoll::Epoll>;
#[cfg(target_os = "macos")]
pub(crate) type Poller = ready::Ready<kqueue::Kqueue>;

use std::{
    net::SocketAddr,
    os::fd::RawFd,
    ptr::{self, NonNull},
    sync::atomic::{AtomicPtr, Ordering},
};

use crate::sched::Nanos;

/// The number of a system error.
pub(crate) type Errno = i32;

/// A slot of a [`Table`] and how often it has been filled, so a key kept past its entry's end
/// finds nothing, also once the slot is in use again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Key {
    slot: u32,
    /// Below 2^31, so [`Key::to_bits`] is not negative.
    generation: u32,
}

impl Key {
    /// The key as one number that is never negative.
    pub(crate) fn to_bits(self) -> i64 {
        i64::from(self.generation) << 32 | i64::from(self.slot)
    }

    /// The key of a number [`Key::to_bits`] gave. Any other number names no entry, or one that a
    /// key could name.
    pub(crate) fn from_bits(bits: i64) -> Self {
        let bits = bits.cast_unsigned();
        Self {
            slot: u32::try_from(bits & u64::from(u32::MAX)).expect("the mask keeps 32 bits"),
            generation: u32::try_from(bits >> 32).expect("the shift keeps 32 bits"),
        }
    }
}

/// Entries named by [`Key`]s.
pub(crate) struct Table<T> {
    slots: Vec<(u32, Option<T>)>,
    free: Vec<u32>,
}

impl<T> Table<T> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }

    pub(crate) fn insert(&mut self, value: T) -> Key {
        let slot = self.free.pop().unwrap_or_else(|| {
            let slot = u32::try_from(self.slots.len()).expect("fewer than 2^32 entries");
            self.slots.push((0, None));
            slot
        });
        let entry = &mut self.slots[slot as usize];
        entry.1 = Some(value);
        Key {
            slot,
            generation: entry.0,
        }
    }

    pub(crate) fn get_mut(&mut self, key: Key) -> Option<&mut T> {
        self.slots
            .get_mut(key.slot as usize)
            .filter(|entry| entry.0 == key.generation)
            .and_then(|entry| entry.1.as_mut())
    }

    pub(crate) fn remove(&mut self, key: Key) -> Option<T> {
        let entry = self
            .slots
            .get_mut(key.slot as usize)
            .filter(|entry| entry.0 == key.generation)?;
        let value = entry.1.take()?;
        entry.0 = (entry.0 + 1) & (u32::MAX >> 1);
        self.free.push(key.slot);
        Some(value)
    }

    /// Puts back the entry [`Table::remove`] just took, under the same key.
    #[cfg(test)]
    fn restore(&mut self, key: Key, value: T) {
        assert_eq!(self.free.pop(), Some(key.slot));
        self.slots[key.slot as usize] = (key.generation, Some(value));
    }

    #[cfg(test)]
    fn keys(&self) -> impl Iterator<Item = (Key, &T)> {
        self.slots.iter().enumerate().filter_map(|(slot, entry)| {
            let key = Key {
                slot: u32::try_from(slot).expect("fewer than 2^32 entries"),
                generation: entry.0,
            };
            entry.1.as_ref().map(|value| (key, value))
        })
    }

    /// The entries, in the order of their slots.
    pub(crate) fn drain(&mut self) -> Vec<T> {
        let mut values = Vec::new();
        for (slot, entry) in self.slots.iter_mut().enumerate() {
            if let Some(value) = entry.1.take() {
                entry.0 = (entry.0 + 1) & (u32::MAX >> 1);
                self.free
                    .push(u32::try_from(slot).expect("fewer than 2^32 entries"));
                values.push(value);
            }
        }
        values
    }
}

/// What the runtime and Java name an open socket by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Handle(pub(crate) Key);

/// An operation that has not finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct OpId(pub(crate) Key);

/// An open handle and its descriptor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Source {
    pub(crate) handle: Handle,
    pub(crate) fd: RawFd,
}

/// Which of a handle's two queues a call waits in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Direction {
    In,
    Out,
}

/// Memory an operation may use until it is finished: a Java array that the parked task keeps
/// alive, which never moves. It holds a raw pointer, so it cannot be sent to a helper.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buffer {
    at: NonNull<u8>,
    len: usize,
}

impl Buffer {
    /// # Safety
    ///
    /// `at` must be valid for reads and writes of `len` bytes for as long as an operation given
    /// this buffer can use it.
    pub(crate) unsafe fn new(at: NonNull<u8>, len: usize) -> Self {
        Self { at, len }
    }

    pub(crate) fn len(self) -> usize {
        self.len
    }

    pub(crate) fn as_ptr(self) -> *mut u8 {
        self.at.as_ptr()
    }

    /// The bytes from `from` on.
    ///
    /// # Safety
    ///
    /// Nothing may write the memory while the slice lives.
    pub(crate) unsafe fn bytes<'a>(self, from: usize) -> &'a [u8] {
        let len = self.len - from;
        // SAFETY: `new`'s caller keeps the memory valid, and `from` is within it.
        unsafe { std::slice::from_raw_parts(self.at.as_ptr().add(from), len) }
    }
}

/// What a call asks for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Request {
    Accept,
    Connect(SocketAddr),
    /// Ends with the first bytes that arrive.
    Read(Buffer),
    /// Ends when every byte is written. What cannot be written at once is copied, so later
    /// stores into the array are not written.
    Write(Buffer),
    /// As [`Request::Write`], with the last byte sent as TCP urgent data.
    Urgent(Buffer),
}

/// What a finished operation gives. `S` owns a new socket, which is closed when it is dropped.
#[derive(Debug)]
pub(crate) enum Output<S> {
    Count(usize),
    Accepted(S, SocketAddr),
    Done,
}

/// A call that can block with nothing to watch, so a helper thread makes it. It owns everything
/// it touches.
#[derive(Debug)]
pub(crate) enum Job<S> {
    /// Ends a connection whose close waits for its data to be sent (`SO_LINGER`).
    Close(S),
    /// Any other such call, such as a name lookup, which keeps its answer in memory it shares
    /// with whoever asked.
    Run(Work),
}

/// A call for a helper to make.
pub(crate) struct Work(pub(crate) Box<dyn FnOnce() + Send>);

impl std::fmt::Debug for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Work")
    }
}

/// How [`Backend::start`] left a request.
#[derive(Debug)]
pub(crate) enum Step<S> {
    Done(Result<Output<S>, Errno>),
    Pending(OpId),
}

/// How [`Backend::cancel`] left an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cancel {
    /// The operation is over and its memory free.
    Now,
    /// The operation can still use its memory, until [`Backend::finish`] gives its result.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the answer of a backend whose kernel holds an operation's memory"
        )
    )]
    Later,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// The operation may have finished.
    Progress(OpId),
    /// A stop signal is pending.
    Signal(i32),
}

pub(crate) trait Backend {
    /// A socket the backend made, which closes when dropped.
    type Socket;

    /// Tries `request`, and keeps it as an operation when it cannot finish now.
    fn start(&mut self, on: Source, request: Request) -> Step<Self::Socket>;

    /// The result of `op`, which ends it, or `None` while it is still under way.
    fn finish(&mut self, op: OpId) -> Option<Result<Output<Self::Socket>, Errno>>;

    fn cancel(&mut self, op: OpId) -> Cancel;

    /// Hands `job` to a helper, or gives it back when no thread can be had for it.
    fn submit(&mut self, job: Job<Self::Socket>) -> Result<OpId, Job<Self::Socket>>;

    /// Stops watching a handle whose descriptor is about to be closed.
    fn forget(&mut self, on: Source);

    /// Appends what has happened. Waits for the first event when there is none, until `until`,
    /// which a time already past makes no wait at all.
    fn wait(&mut self, until: Option<Nanos>, events: &mut Vec<Event>);
}

/// Waits for progress as [`Backend::wait`] does, names each task that has something to do, and
/// returns a pending stop signal.
type WaitHook = fn(Option<Nanos>, &mut dyn FnMut(crate::sched::TaskRef)) -> Option<i32>;

/// What the scheduler calls when it waits or the runtime is reset, through a table that only a
/// program that can wait for I/O beside other threads registers.
pub(crate) struct IoHooks {
    pub(crate) wait: WaitHook,
    /// Drops every operation of a finished program.
    pub(crate) reset: fn(),
}

static HOOKS: AtomicPtr<IoHooks> = AtomicPtr::new(ptr::null_mut());

pub(crate) fn register(hooks: &'static IoHooks) {
    HOOKS.store(ptr::from_ref(hooks).cast_mut(), Ordering::Relaxed);
}

/// The hooks, in a program that registered them.
pub(crate) fn hooks() -> Option<&'static IoHooks> {
    // SAFETY: Only `register` stores a pointer, and only one to a static.
    unsafe { HOOKS.load(Ordering::Relaxed).as_ref() }
}

/// Forgets a finished program's operations and its hooks.
pub(crate) fn reset() {
    if let Some(hooks) = hooks() {
        (hooks.reset)();
    }
    HOOKS.store(ptr::null_mut(), Ordering::Relaxed);
}
