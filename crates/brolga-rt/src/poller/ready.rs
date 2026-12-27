//! The backend of a system that reports readiness: sockets that do not block, watched by one
//! descriptor of the system's ([`Watcher`]), and helper threads for the calls that have nothing
//! to watch.
//!
//! A socket is watched from the first operation on it that cannot finish, and every operation is
//! tried before anything waits. A new watch reports what is ready already, and a change that
//! comes between a try and the wait is kept by the system, so none is lost. A report that finds
//! no operation is dropped: the next call tries first. The kernel holds no operation's memory, so
//! a cancel is over at once.

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    os::fd::{OwnedFd, RawFd},
    time::Duration,
};

use super::{
    Backend, Buffer, Cancel, Direction, Errno, Event, Handle, Job, OpId, Output, Request, Source,
    Step, Table, helper::Helpers,
};
use crate::{
    net::sys,
    sched::{Clock as _, Nanos},
    shutdown,
    tasks::Monotonic,
};

/// The token of the helpers' descriptor. A handle's is never negative as an `i64`.
pub(super) const HELPERS: u64 = u64::MAX;

/// Which of a descriptor's directions are watched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Directions {
    pub(super) input: bool,
    pub(super) output: bool,
}

impl Directions {
    fn has(self, direction: Direction) -> bool {
        match direction {
            Direction::In => self.input,
            Direction::Out => self.output,
        }
    }
}

/// The system's readiness notification. A socket's watch is edge-triggered: it reports a change
/// once.
pub(crate) trait Watcher: Sized {
    fn new() -> Result<Self, Errno>;

    /// A descriptor that is readable while there is something to [`Watcher::take`].
    fn fd(&self) -> RawFd;

    /// Watches a socket for `direction`, under `token`. Returns every direction that this call
    /// started to watch, and `direction` is one of them.
    fn watch(&mut self, fd: RawFd, direction: Direction, token: u64) -> Result<Directions, Errno>;

    /// Watches the helpers' descriptor, level-triggered, under [`HELPERS`].
    fn watch_helpers(&mut self, fd: RawFd) -> Result<(), Errno>;

    /// Ends the watch of an open descriptor, for the `directions` that were watched.
    fn unwatch(&mut self, fd: RawFd, directions: Directions);

    /// Gives, without waiting, each token there is news of and the directions it is for.
    fn take(&mut self, news: &mut dyn FnMut(u64, Directions));
}

enum Work {
    Accept,
    Connect,
    Read(Buffer),
    Write {
        /// What is left to write, copied.
        rest: Vec<u8>,
        flags: i32,
        sent: usize,
        total: usize,
    },
}

enum Op {
    Socket {
        on: Source,
        direction: Direction,
        work: Work,
    },
    Job {
        over: bool,
    },
}

/// The operations of a socket that is watched.
#[derive(Default)]
struct Watch {
    input: Option<OpId>,
    output: Option<OpId>,
    watched: Directions,
}

impl Watch {
    fn slot(&mut self, direction: Direction) -> &mut Option<OpId> {
        match direction {
            Direction::In => &mut self.input,
            Direction::Out => &mut self.output,
        }
    }
}

pub(crate) struct Ready<W: Watcher> {
    watcher: W,
    watched: BTreeMap<Handle, Watch>,
    ops: Table<Op>,
    helpers: Option<Helpers>,
}

/// The system's error, unless it says that the call would block.
fn pending<T>(result: Result<T, Errno>) -> Option<Result<T, Errno>> {
    match result {
        Err(libc::EAGAIN | libc::EINPROGRESS) => None,
        result => Some(result),
    }
}

fn accept(fd: RawFd) -> Option<Result<Output<OwnedFd>, Errno>> {
    let accepted: Result<(OwnedFd, SocketAddr), Errno> = sys::accept(fd, true);
    pending(accepted).map(|result| result.map(|(new, peer)| Output::Accepted(new, peer)))
}

fn read(fd: RawFd, into: Buffer) -> Option<Result<Output<OwnedFd>, Errno>> {
    // SAFETY: The buffer is valid for its length while an operation can use it.
    let read = unsafe { sys::receive(fd, into.as_ptr(), into.len()) };
    pending(read).map(|result| result.map(Output::Count))
}

/// Sends `bytes` from `sent` on, moving `sent`, until all are sent or the socket takes no more.
fn write_on(fd: RawFd, bytes: &[u8], flags: i32, sent: &mut usize) -> Option<Result<(), Errno>> {
    while *sent < bytes.len() {
        match pending(sys::send(fd, &bytes[*sent..], flags))? {
            Ok(count) => *sent += count,
            Err(error) => return Some(Err(error)),
        }
    }
    Some(Ok(()))
}

impl<W: Watcher> Ready<W> {
    pub(crate) fn new() -> Result<Self, Errno> {
        Ok(Self::with(W::new()?))
    }

    fn with(watcher: W) -> Self {
        Self {
            watcher,
            watched: BTreeMap::new(),
            ops: Table::new(),
            helpers: None,
        }
    }

    /// Keeps `work` as an operation of `on`, which is watched for `direction` from here on.
    fn keep(&mut self, on: Source, direction: Direction, work: Work) -> Step<OwnedFd> {
        let watched = self
            .watched
            .get(&on.handle)
            .is_some_and(|watch| watch.watched.has(direction));
        let added = if watched {
            Directions::default()
        } else {
            let token = on.handle.0.to_bits().cast_unsigned();
            match self.watcher.watch(on.fd, direction, token) {
                Ok(added) => added,
                Err(error) => return Step::Done(Err(error)),
            }
        };
        let op = OpId(self.ops.insert(Op::Socket {
            on,
            direction,
            work,
        }));
        let watch = self.watched.entry(on.handle).or_default();
        watch.watched.input |= added.input;
        watch.watched.output |= added.output;
        let slot = watch.slot(direction);
        assert!(slot.is_none(), "only the head of a queue has an operation");
        *slot = Some(op);
        Step::Pending(op)
    }

    /// Frees the operation's place in its socket's entry.
    fn end(&mut self, op: OpId) {
        if let Some(Op::Socket { on, direction, .. }) = self.ops.remove(op.0)
            && let Some(watch) = self.watched.get_mut(&on.handle)
        {
            *watch.slot(direction) = None;
        }
    }

    /// The helpers, made with the descriptor they report on.
    fn helpers(&mut self) -> Result<&Helpers, Errno> {
        if self.helpers.is_none() {
            let helpers = Helpers::new()?;
            self.watcher.watch_helpers(helpers.ready_fd())?;
            self.helpers = Some(helpers);
        }
        Ok(self.helpers.as_ref().expect("just made"))
    }

    /// Takes the events that are there.
    fn collect(&mut self, events: &mut Vec<Event>) {
        let mut helped = false;
        self.watcher.take(&mut |token, ready| {
            if token == HELPERS {
                helped = true;
                return;
            }
            let handle = Handle(super::Key::from_bits(token.cast_signed()));
            let Some(watch) = self.watched.get(&handle) else {
                return;
            };
            if ready.input {
                events.extend(watch.input.map(Event::Progress));
            }
            if ready.output {
                events.extend(watch.output.map(Event::Progress));
            }
        });
        if helped {
            self.helpers_done(events);
        }
    }

    fn helpers_done(&mut self, events: &mut Vec<Event>) {
        let helpers = self.helpers.as_ref().expect("their descriptor was added");
        for op in helpers.take_done() {
            if let Some(Op::Job { over }) = self.ops.get_mut(op.0) {
                *over = true;
                events.push(Event::Progress(op));
            }
        }
    }
}

/// How many events a collection that does not wait took, from what `epoll_wait` returned. An
/// interrupted one took none, and is not tried again: the scheduler has a signal to see to, and
/// the events stay for the next collection.
pub(super) fn taken(returned: i32, error: impl FnOnce() -> Option<i32>) -> usize {
    usize::try_from(returned).unwrap_or_else(|_| {
        assert_eq!(
            error(),
            Some(libc::EINTR),
            "a collection from a live descriptor succeeds"
        );
        0
    })
}

impl<W: Watcher> Backend for Ready<W> {
    type Socket = OwnedFd;

    fn start(&mut self, on: Source, request: Request) -> Step<OwnedFd> {
        let (direction, work) = match request {
            Request::Accept => {
                if let Some(result) = accept(on.fd) {
                    return Step::Done(result);
                }
                (Direction::In, Work::Accept)
            }
            Request::Connect(address) => {
                if let Some(result) = pending(sys::connect(on.fd, address)) {
                    return Step::Done(result.map(|()| Output::Done));
                }
                (Direction::Out, Work::Connect)
            }
            Request::Read(into) => {
                if let Some(result) = read(on.fd, into) {
                    return Step::Done(result);
                }
                (Direction::In, Work::Read(into))
            }
            Request::Write(from) | Request::Urgent(from) => {
                let flags = if matches!(request, Request::Urgent(_)) {
                    libc::MSG_OOB
                } else {
                    0
                };
                let mut sent = 0;
                // SAFETY: The buffer is valid for its length, and the task that owns the array
                // is here, so nothing writes it.
                let bytes = unsafe { from.bytes(0) };
                if let Some(result) = write_on(on.fd, bytes, flags, &mut sent) {
                    return Step::Done(result.map(|()| Output::Count(bytes.len())));
                }
                let mut rest = Vec::new();
                if rest.try_reserve_exact(bytes.len() - sent).is_err() {
                    return Step::Done(Err(libc::ENOMEM));
                }
                rest.extend_from_slice(&bytes[sent..]);
                let work = Work::Write {
                    rest,
                    flags,
                    sent: 0,
                    total: bytes.len(),
                };
                (Direction::Out, work)
            }
        };
        self.keep(on, direction, work)
    }

    fn finish(&mut self, op: OpId) -> Option<Result<Output<OwnedFd>, Errno>> {
        let result = match self.ops.get_mut(op.0).expect("an operation under way") {
            Op::Job { over } => over.then_some(Ok(Output::Done)),
            Op::Socket { on, work, .. } => match work {
                Work::Accept => accept(on.fd),
                Work::Connect => {
                    sys::connect_result(on.fd).map(|result| result.map(|()| Output::Done))
                }
                Work::Read(into) => read(on.fd, *into),
                Work::Write {
                    rest,
                    flags,
                    sent,
                    total,
                } => write_on(on.fd, rest, *flags, sent)
                    .map(|result| result.map(|()| Output::Count(*total))),
            },
        };
        if result.is_some() {
            self.end(op);
        }
        result
    }

    fn cancel(&mut self, op: OpId) -> Cancel {
        self.end(op);
        Cancel::Now
    }

    fn submit(&mut self, job: Job<OwnedFd>) -> Result<OpId, Job<OwnedFd>> {
        if self.helpers().is_err() {
            return Err(job);
        }
        let op = OpId(self.ops.insert(Op::Job { over: false }));
        let helpers = self.helpers.as_ref().expect("just made");
        match helpers.submit(op, job) {
            Ok(()) => Ok(op),
            Err(job) => {
                self.ops.remove(op.0);
                Err(job)
            }
        }
    }

    fn forget(&mut self, on: Source) {
        if let Some(watch) = self.watched.remove(&on.handle) {
            self.watcher.unwatch(on.fd, watch.watched);
        }
    }

    fn wait(&mut self, until: Option<Nanos>, events: &mut Vec<Event>) {
        if until.is_none_or(|until| until > Monotonic.now()) {
            // The watcher's descriptor is readable while it has events, so the wait that every
            // other wait of the runtime makes, which takes the signals atomically, serves.
            let mut source = [crate::waits::Source {
                fd: self.watcher.fd(),
                events: libc::POLLIN,
                revents: 0,
            }];
            let signal = shutdown::wait_unless_signalled(&mut source, || {
                until.map(|until| {
                    let left = Duration::from_nanos(until.saturating_sub(Monotonic.now()));
                    shutdown::sleep_left(left, Duration::ZERO)
                })
            });
            events.extend(signal.map(|signal| Event::Signal(i32::from(signal))));
        }
        self.collect(events);
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::{
        io::{Read as _, Write as _},
        net::{Ipv4Addr, TcpListener, TcpStream},
        os::fd::{AsRawFd, FromRawFd as _, IntoRawFd as _},
        ptr::NonNull,
        sync::MutexGuard,
        thread,
    };

    use super::*;
    use crate::{
        gc::TEST_LOCK,
        poller::{Key, Poller, Work as Call},
    };

    /// A backend, and the lock that keeps other tests from leaving a signal pending.
    fn backend() -> (Poller, MutexGuard<'static, ()>) {
        let lock = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (Poller::new().expect("a poller"), lock)
    }

    fn source(slot: i64, fd: &impl AsRawFd) -> Source {
        Source {
            handle: Handle(Key::from_bits(slot)),
            fd: fd.as_raw_fd(),
        }
    }

    /// A connected pair: the end under test, which does not block, and its peer.
    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a port");
        let peer = TcpStream::connect(listener.local_addr().expect("bound")).expect("connects");
        let (near, _) = listener.accept().expect("accepts");
        near.set_nonblocking(true).expect("a socket");
        (near, peer)
    }

    fn buffer(bytes: &mut [u8]) -> Buffer {
        let len = bytes.len();
        // SAFETY: Each test keeps the memory until its operation is over.
        unsafe { Buffer::new(NonNull::from(bytes).cast(), len) }
    }

    fn pending(step: Step<OwnedFd>) -> OpId {
        match step {
            Step::Pending(op) => op,
            Step::Done(result) => panic!("done at once: {result:?}"),
        }
    }

    /// Waits until `op` has a result. `events` keeps what was reported for other operations,
    /// since the system reports an edge once.
    fn complete(
        poller: &mut Poller,
        events: &mut Vec<Event>,
        op: OpId,
    ) -> Result<Output<OwnedFd>, Errno> {
        loop {
            if let Some(at) = events
                .iter()
                .position(|&event| event == Event::Progress(op))
            {
                events.remove(at);
                if let Some(result) = poller.finish(op) {
                    return result;
                }
            } else {
                poller.wait(None, events);
            }
        }
    }

    #[cfg(target_os = "linux")]
    type SystemWatcher = super::super::epoll::Epoll;
    #[cfg(target_os = "macos")]
    type SystemWatcher = super::super::kqueue::Kqueue;

    /// Makes a peer ready after the unsuccessful try, immediately before the real registration.
    struct BeforeWatch {
        inner: SystemWatcher,
        before: Option<Box<dyn FnOnce(RawFd)>>,
    }

    impl Watcher for BeforeWatch {
        fn new() -> Result<Self, Errno> {
            Ok(Self {
                inner: SystemWatcher::new()?,
                before: None,
            })
        }
        fn fd(&self) -> RawFd {
            self.inner.fd()
        }
        fn watch(
            &mut self,
            fd: RawFd,
            direction: Direction,
            token: u64,
        ) -> Result<Directions, Errno> {
            self.before.take().expect("the first registration")(fd);
            self.inner.watch(fd, direction, token)
        }
        fn watch_helpers(&mut self, fd: RawFd) -> Result<(), Errno> {
            self.inner.watch_helpers(fd)
        }
        fn unwatch(&mut self, fd: RawFd, directions: Directions) {
            self.inner.unwatch(fd, directions);
        }
        fn take(&mut self, news: &mut dyn FnMut(u64, Directions)) {
            self.inner.take(news);
        }
    }

    fn before_watch(before: impl FnOnce(RawFd) + 'static) -> Ready<BeforeWatch> {
        let mut watcher = BeforeWatch::new().expect("a watcher");
        watcher.before = Some(Box::new(before));
        Ready::with(watcher)
    }

    fn readable_or_writable(fd: RawFd, events: i16) {
        let mut descriptor = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: The descriptor array has one live element, and the wait is bounded.
        assert_eq!(unsafe { libc::poll(&mut descriptor, 1, 5000) }, 1);
        assert_ne!(descriptor.revents & events, 0);
    }

    fn notified<B: Backend<Socket = OwnedFd>>(poller: &mut B, op: OpId) -> Output<OwnedFd> {
        let mut events = Vec::new();
        let deadline = Monotonic.now() + 5_000_000_000;
        loop {
            poller.wait(Some(deadline), &mut events);
            if events.contains(&Event::Progress(op)) {
                if let Some(result) = poller.finish(op) {
                    return result.expect("the operation succeeds");
                }
                events.clear();
            }
            assert!(Monotonic.now() < deadline, "the readiness was lost");
        }
    }

    #[test]
    fn data_between_the_try_and_registration_is_reported() {
        let (_poller, _lock) = backend();
        let (near, mut peer) = pair();
        let _peer_open = peer.try_clone().expect("keeps the peer open");
        let mut poller = before_watch(move |fd| {
            peer.write_all(b"x").expect("sends");
            readable_or_writable(fd, libc::POLLIN);
        });
        let on = source(1, &near);
        let mut bytes = [0];
        let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
        assert!(matches!(notified(&mut poller, op), Output::Count(1)));
        assert_eq!(bytes, *b"x");
        poller.forget(on);
    }

    #[test]
    fn a_connection_between_the_try_and_registration_is_reported() {
        let (_poller, _lock) = backend();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a port");
        listener.set_nonblocking(true).expect("a socket");
        let address = listener.local_addr().expect("bound");
        let mut poller = before_watch(move |fd| {
            let _peer = TcpStream::connect(address).expect("connects");
            readable_or_writable(fd, libc::POLLIN);
        });
        let on = source(1, &listener);
        let op = pending(poller.start(on, Request::Accept));
        assert!(matches!(notified(&mut poller, op), Output::Accepted(..)));
        poller.forget(on);
    }

    #[test]
    fn space_between_the_try_and_registration_is_reported() {
        let (_poller, _lock) = backend();
        let (near, mut peer) = pair();
        sys::set_option(near.as_raw_fd(), libc::SOL_SOCKET, libc::SO_SNDBUF, 4096)
            .expect("a small send buffer");
        let filler = [0; 65536];
        // A non-reading peer fills this small buffer within 16 MiB.
        let mut full = false;
        let mut filled = 0;
        for _ in 0..256 {
            match sys::send(near.as_raw_fd(), &filler, 0) {
                Ok(count) => filled += count,
                Err(libc::EAGAIN) => {
                    full = true;
                    break;
                }
                Err(error) => panic!("send: {error}"),
            }
        }
        assert!(full, "the send buffer filled");
        let reader = std::sync::Arc::new(std::sync::Mutex::new(None));
        let reader_slot = reader.clone();
        let mut poller = before_watch(move |fd| {
            *reader_slot.lock().expect("reader slot") = Some(thread::spawn(move || {
                let mut received = Vec::new();
                peer.read_to_end(&mut received).expect("drains the write");
                received
            }));
            readable_or_writable(fd, libc::POLLOUT);
        });
        let on = source(1, &near);
        let mut bytes = vec![1; 1 << 20];
        let op = pending(poller.start(on, Request::Write(buffer(&mut bytes))));
        assert!(matches!(notified(&mut poller, op), Output::Count(count) if count == bytes.len()));
        poller.forget(on);
        near.shutdown(std::net::Shutdown::Write)
            .expect("ends output");
        let received = reader
            .lock()
            .expect("reader slot")
            .take()
            .expect("started")
            .join()
            .expect("reader");
        assert_eq!(received.len(), filled + bytes.len());
        assert!(received[..filled].iter().all(|&byte| byte == 0));
        assert_eq!(&received[filled..], bytes);
    }

    #[test]
    fn an_idle_event_then_a_drain_still_allows_a_fresh_wait() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let on = source(1, &near);
        let mut bytes = [0];
        let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
        assert_eq!(poller.cancel(op), Cancel::Now);
        peer.write_all(b"a").expect("sends while idle");
        readable_or_writable(near.as_raw_fd(), libc::POLLIN);
        readable_or_writable(poller.watcher.fd(), libc::POLLIN);
        let mut events = Vec::new();
        poller.wait(Some(0), &mut events);
        assert!(events.is_empty(), "an idle event wakes no task");
        assert!(matches!(
            poller.start(on, Request::Read(buffer(&mut bytes))),
            Step::Done(Ok(Output::Count(1)))
        ));
        assert_eq!(bytes, *b"a");
        let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
        assert!(poller.finish(op).is_none(), "the next read really blocks");
        peer.write_all(b"b").expect("sends fresh data");
        assert!(matches!(notified(&mut poller, op), Output::Count(1)));
        assert_eq!(bytes, *b"b");
        poller.forget(on);
    }

    #[test]
    fn an_idle_accept_event_then_a_drain_allows_a_fresh_wait() {
        let (mut poller, _lock) = backend();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a port");
        listener.set_nonblocking(true).expect("a socket");
        let address = listener.local_addr().expect("bound");
        let on = source(1, &listener);
        let op = pending(poller.start(on, Request::Accept));
        assert_eq!(poller.cancel(op), Cancel::Now);
        let _first = TcpStream::connect(address).expect("first connection");
        readable_or_writable(poller.watcher.fd(), libc::POLLIN);
        let mut events = Vec::new();
        poller.wait(Some(0), &mut events);
        assert!(events.is_empty());
        assert!(matches!(
            poller.start(on, Request::Accept),
            Step::Done(Ok(Output::Accepted(..)))
        ));
        let op = pending(poller.start(on, Request::Accept));
        assert!(poller.finish(op).is_none());
        let _second = TcpStream::connect(address).expect("fresh connection");
        assert!(matches!(notified(&mut poller, op), Output::Accepted(..)));
        poller.forget(on);
    }

    #[test]
    fn an_idle_write_event_then_a_fill_allows_a_fresh_wait() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let on = source(1, &near);
        let mut bytes = vec![7; 16 << 20];
        let op = pending(poller.start(on, Request::Write(buffer(&mut bytes))));
        let sent = match poller.ops.get_mut(op.0).expect("the pending write") {
            Op::Socket {
                work: Work::Write { rest, total, .. },
                ..
            } => *total - rest.len(),
            _ => panic!("a pending write"),
        };
        assert_eq!(poller.cancel(op), Cancel::Now);
        let mut received = vec![0; sent];
        peer.read_exact(&mut received)
            .expect("drains the partial write");
        assert!(received.iter().all(|&byte| byte == 7));
        readable_or_writable(near.as_raw_fd(), libc::POLLOUT);
        readable_or_writable(poller.watcher.fd(), libc::POLLIN);
        let mut events = Vec::new();
        poller.wait(Some(0), &mut events);
        assert!(events.is_empty());
        // This try consumes the idle capacity and blocks again on the existing watch.
        let op = pending(poller.start(on, Request::Write(buffer(&mut bytes))));
        assert!(poller.finish(op).is_none());
        let reader = thread::spawn(move || {
            let mut received = Vec::new();
            peer.read_to_end(&mut received)
                .expect("drains fresh output");
            received
        });
        assert!(matches!(notified(&mut poller, op), Output::Count(count) if count == bytes.len()));
        poller.forget(on);
        near.shutdown(std::net::Shutdown::Write)
            .expect("ends output");
        assert_eq!(reader.join().expect("reader"), bytes);
    }

    #[test]
    fn an_interrupted_collection_takes_no_events_and_is_not_repeated() {
        assert_eq!(taken(-1, || Some(libc::EINTR)), 0);
        assert_eq!(taken(3, || panic!("a success has no error")), 3);
    }

    #[test]
    fn a_read_that_found_nothing_is_told_of_the_data() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let mut bytes = [0; 4];
        let on = source(1, &near);
        for round in 0..3 {
            let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
            // The data comes before the wait, so the edge is one the system has kept.
            peer.write_all(&[round]).expect("sends");
            let got = complete(&mut poller, &mut Vec::new(), op);
            assert!(matches!(got, Ok(Output::Count(1))), "{got:?}");
            assert_eq!(bytes[0], round);
        }
        poller.forget(on);
    }

    #[test]
    fn an_accept_and_a_connect_finish() {
        let (mut poller, _lock) = backend();
        let mut events = Vec::new();
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a port");
        listener.set_nonblocking(true).expect("a socket");
        let address = listener.local_addr().expect("bound");
        let listening = source(1, &listener);
        let accept = pending(poller.start(listening, Request::Accept));
        let client = sys::socket(libc::AF_INET, true).expect("a socket");
        let connecting = source(2, &client);
        match poller.start(connecting, Request::Connect(address)) {
            Step::Done(result) => assert!(matches!(result, Ok(Output::Done)), "{result:?}"),
            Step::Pending(op) => assert!(matches!(
                complete(&mut poller, &mut events, op),
                Ok(Output::Done)
            )),
        }
        let accepted = complete(&mut poller, &mut events, accept);
        assert!(matches!(accepted, Ok(Output::Accepted(..))), "{accepted:?}");
        poller.forget(listening);
        poller.forget(connecting);
    }

    #[test]
    fn a_write_sends_every_byte_from_a_copy() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let mut bytes: Vec<u8> = (0..16 << 20).map(|at: u32| at.to_le_bytes()[0]).collect();
        let expected = bytes.clone();
        let on = source(1, &near);
        let op = pending(poller.start(on, Request::Write(buffer(&mut bytes))));
        bytes.fill(0);
        let reader = thread::spawn(move || {
            let mut got = vec![0; 16 << 20];
            peer.read_exact(&mut got).expect("receives");
            got
        });
        let sent = complete(&mut poller, &mut Vec::new(), op);
        assert!(matches!(sent, Ok(Output::Count(count)) if count == expected.len()));
        assert!(reader.join().expect("the reader") == expected);
        poller.forget(on);
    }

    #[test]
    fn a_cancelled_read_hears_no_more() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let mut bytes = [0; 4];
        let on = source(1, &near);
        let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
        assert_eq!(poller.cancel(op), Cancel::Now);
        peer.write_all(b"x").expect("sends");
        let mut events = Vec::new();
        poller.wait(Some(0), &mut events);
        assert_eq!(events, []);
        assert_eq!(bytes, [0; 4]);
        poller.forget(on);
    }

    #[test]
    fn a_wait_ends_at_its_deadline() {
        let (mut poller, _lock) = backend();
        let deadline = Monotonic.now() + 2_000_000;
        let mut events = Vec::new();
        poller.wait(Some(deadline), &mut events);
        assert!(Monotonic.now() >= deadline);
        assert_eq!(events, []);
    }

    #[test]
    fn a_helper_closes_and_reports_it() {
        let (mut poller, _lock) = backend();
        for _ in 0..3 {
            let (near, mut peer) = pair();
            // SAFETY: The descriptor comes from a socket that gives it up.
            let near = unsafe { OwnedFd::from_raw_fd(near.into_raw_fd()) };
            sys::set_linger(near.as_raw_fd(), Some(5)).expect("a socket");
            let op = poller.submit(Job::Close(near)).expect("a thread");
            let got = complete(&mut poller, &mut Vec::new(), op);
            assert!(matches!(got, Ok(Output::Done)), "{got:?}");
            let mut rest = Vec::new();
            peer.read_to_end(&mut rest).expect("the end of the stream");
            assert_eq!(rest, []);
        }
    }

    #[test]
    fn a_lingering_close_waits_for_a_peer_that_reads_nothing() {
        let (mut poller, _lock) = backend();
        let (near, _peer) = pair();
        // SAFETY: The descriptor comes from a socket that gives it up.
        let near = unsafe { OwnedFd::from_raw_fd(near.into_raw_fd()) };
        sys::set_nonblocking(near.as_raw_fd(), true).expect("a socket");
        // The peer's room can grow after the first refusal, on macOS often enough to take all of it.
        // A close then has nothing to wait for.
        let mut refused = 0;
        while refused < 5 {
            if sys::send(near.as_raw_fd(), &[0; 1 << 16], 0).is_ok() {
                refused = 0;
            } else {
                refused += 1;
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        sys::set_linger(near.as_raw_fd(), Some(1)).expect("a socket");
        let started = Monotonic.now();
        let op = poller.submit(Job::Close(near)).expect("a thread");
        let got = complete(&mut poller, &mut Vec::new(), op);
        assert!(matches!(got, Ok(Output::Done)), "{got:?}");
        assert!(Monotonic.now() - started > 900_000_000);
    }

    /// Watches one direction at a time, as `kqueue` does, and keeps what was asked.
    #[derive(Default)]
    struct OneWay(Vec<(&'static str, Directions)>);

    impl Watcher for OneWay {
        fn new() -> Result<Self, Errno> {
            Ok(Self::default())
        }

        fn fd(&self) -> RawFd {
            -1
        }

        fn watch(&mut self, _: RawFd, direction: Direction, _: u64) -> Result<Directions, Errno> {
            let added = Directions {
                input: direction == Direction::In,
                output: direction == Direction::Out,
            };
            self.0.push(("watch", added));
            Ok(added)
        }

        fn watch_helpers(&mut self, _: RawFd) -> Result<(), Errno> {
            Ok(())
        }

        fn unwatch(&mut self, _: RawFd, directions: Directions) {
            self.0.push(("unwatch", directions));
        }

        fn take(&mut self, _: &mut dyn FnMut(u64, Directions)) {}
    }

    #[test]
    fn each_direction_is_watched_once_and_both_are_forgotten() {
        let (near, _peer) = pair();
        let mut ready = Ready::with(OneWay::default());
        let on = source(1, &near);
        let mut bytes = [0; 4];
        for _ in 0..2 {
            let op = pending(ready.start(on, Request::Read(buffer(&mut bytes))));
            assert_eq!(ready.cancel(op), Cancel::Now);
        }
        let mut large = vec![0; 16 << 20];
        pending(ready.start(on, Request::Write(buffer(&mut large))));
        ready.forget(on);
        ready.forget(on);
        let [input, output, both] = [(true, false), (false, true), (true, true)]
            .map(|(input, output)| Directions { input, output });
        assert_eq!(
            ready.watcher.0,
            [("watch", input), ("watch", output), ("unwatch", both)]
        );
    }

    /// The wait sleeps on the watcher's own descriptor, which has to turn readable.
    #[test]
    fn data_that_arrives_during_a_wait_ends_it() {
        let (mut poller, _lock) = backend();
        let (near, mut peer) = pair();
        let mut bytes = [0; 1];
        let on = source(1, &near);
        let op = pending(poller.start(on, Request::Read(buffer(&mut bytes))));
        let writer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            peer.write_all(b"x").expect("sends");
            peer
        });
        let got = complete(&mut poller, &mut Vec::new(), op);
        assert!(matches!(got, Ok(Output::Count(1))), "{got:?}");
        writer.join().expect("the writer");
        poller.forget(on);
    }

    #[test]
    fn a_helper_that_ends_during_a_wait_ends_it() {
        let (mut poller, _lock) = backend();
        for _ in 0..3 {
            let work = Call(Box::new(|| thread::sleep(Duration::from_millis(50))));
            let op = poller.submit(Job::Run(work)).expect("a thread");
            let got = complete(&mut poller, &mut Vec::new(), op);
            assert!(matches!(got, Ok(Output::Done)), "{got:?}");
        }
    }
}
