//! The socket calls, as both the blocking paths and the poller's backend make them.

use std::{
    mem::{self, size_of},
    net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6},
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
    ptr,
};

use crate::{platform, poller::Errno};

/// The number of the last system error.
pub(crate) fn errno() -> Errno {
    // SAFETY: The location is the calling thread's `errno`.
    unsafe { *platform::errno_location() }
}

/// A call's count, or the system's error.
fn count(result: isize) -> Result<usize, Errno> {
    usize::try_from(result).map_err(|_| errno())
}

fn done(result: i32) -> Result<i32, Errno> {
    if result < 0 { Err(errno()) } else { Ok(result) }
}

/// An address as the system takes it.
pub(crate) struct RawAddress {
    storage: libc::sockaddr_storage,
    len: libc::socklen_t,
}

impl RawAddress {
    pub(crate) fn new(address: SocketAddr) -> Self {
        // SAFETY: All zeroes is a `sockaddr_storage` of no family.
        let mut storage: libc::sockaddr_storage = unsafe { mem::zeroed() };
        let len = match address {
            SocketAddr::V4(address) => {
                let raw = libc::sockaddr_in {
                    #[cfg(target_os = "macos")]
                    sin_len: size_of::<libc::sockaddr_in>() as u8,
                    sin_family: libc::AF_INET as libc::sa_family_t,
                    sin_port: address.port().to_be(),
                    sin_addr: libc::in_addr {
                        s_addr: u32::from_ne_bytes(address.ip().octets()),
                    },
                    sin_zero: [0; 8],
                };
                // SAFETY: `sockaddr_storage` holds and aligns every address type.
                unsafe { ptr::write((&raw mut storage).cast(), raw) };
                size_of::<libc::sockaddr_in>()
            }
            SocketAddr::V6(address) => {
                let raw = libc::sockaddr_in6 {
                    #[cfg(target_os = "macos")]
                    sin6_len: size_of::<libc::sockaddr_in6>() as u8,
                    sin6_family: libc::AF_INET6 as libc::sa_family_t,
                    sin6_port: address.port().to_be(),
                    sin6_flowinfo: 0,
                    sin6_addr: libc::in6_addr {
                        s6_addr: address.ip().octets(),
                    },
                    sin6_scope_id: address.scope_id(),
                };
                // SAFETY: As above.
                unsafe { ptr::write((&raw mut storage).cast(), raw) };
                size_of::<libc::sockaddr_in6>()
            }
        };
        Self {
            storage,
            len: libc::socklen_t::try_from(len).expect("an address is short"),
        }
    }

    pub(crate) fn len(&self) -> libc::socklen_t {
        self.len
    }

    pub(crate) fn as_ptr(&self) -> *const libc::sockaddr {
        (&raw const self.storage).cast()
    }
}

/// Calls `ask` with room for an address, and reads the one it writes there.
fn read_address<T>(
    ask: impl FnOnce(*mut libc::sockaddr, *mut libc::socklen_t) -> Result<T, Errno>,
) -> Result<(T, SocketAddr), Errno> {
    // SAFETY: All zeroes is a `sockaddr_storage` of no family.
    let mut storage: libc::sockaddr_storage = unsafe { mem::zeroed() };
    let mut len = libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>())
        .expect("an address is short");
    let result = ask((&raw mut storage).cast(), &mut len)?;
    address_length(i32::from(storage.ss_family), len)?;
    let address = match i32::from(storage.ss_family) {
        libc::AF_INET => {
            // SAFETY: The system wrote an address of this family.
            let raw = unsafe { ptr::read((&raw const storage).cast::<libc::sockaddr_in>()) };
            SocketAddr::V4(SocketAddrV4::new(
                Ipv4Addr::from(raw.sin_addr.s_addr.to_ne_bytes()),
                u16::from_be(raw.sin_port),
            ))
        }
        libc::AF_INET6 => {
            // SAFETY: As above.
            let raw = unsafe { ptr::read((&raw const storage).cast::<libc::sockaddr_in6>()) };
            SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(raw.sin6_addr.s6_addr),
                u16::from_be(raw.sin6_port),
                0,
                raw.sin6_scope_id,
            ))
        }
        family => panic!("an internet socket has no address of family {family}"),
    };
    Ok((result, address))
}

/// A new stream socket of `family`, which no `exec` passes on.
pub(crate) fn socket(family: i32, nonblocking: bool) -> Result<OwnedFd, Errno> {
    #[cfg(target_os = "linux")]
    let kind =
        libc::SOCK_STREAM | libc::SOCK_CLOEXEC | if nonblocking { libc::SOCK_NONBLOCK } else { 0 };
    #[cfg(target_os = "macos")]
    let kind = libc::SOCK_STREAM;
    // SAFETY: `socket` has no preconditions.
    let fd = done(unsafe { libc::socket(family, kind, 0) })?;
    // SAFETY: The descriptor is new and nothing else owns it.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    #[cfg(target_os = "macos")]
    set_flags(fd.as_raw_fd(), nonblocking)?;
    Ok(fd)
}

/// What Linux sets as it makes a socket.
#[cfg(target_os = "macos")]
fn set_flags(fd: RawFd, nonblocking: bool) -> Result<(), Errno> {
    close_on_exec(fd)?;
    // SAFETY: Setting a socket's `SIGPIPE` flag has no preconditions.
    done(unsafe { libc::fcntl(fd, libc::F_SETNOSIGPIPE, 1) })?;
    set_nonblocking(fd, nonblocking)
}

#[cfg(target_os = "macos")]
pub(crate) fn close_on_exec(fd: RawFd) -> Result<(), Errno> {
    // SAFETY: Setting a descriptor's flags has no preconditions.
    done(unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) })?;
    Ok(())
}

/// Sets the status flags of a socket or a pipe, which has no other that a program sets.
pub(crate) fn set_nonblocking(fd: RawFd, nonblocking: bool) -> Result<(), Errno> {
    let flags = if nonblocking { libc::O_NONBLOCK } else { 0 };
    // SAFETY: Setting a descriptor's status flags has no preconditions.
    done(unsafe { libc::fcntl(fd, libc::F_SETFL, flags) })?;
    Ok(())
}

/// Moves a new descriptor above the three standard ones. A program started with one of those
/// closed would otherwise get a socket under its number, and print into it.
pub(crate) fn above_standard(fd: OwnedFd) -> Result<OwnedFd, Errno> {
    if fd.as_raw_fd() > libc::STDERR_FILENO {
        return Ok(fd);
    }
    // SAFETY: Duplicating a descriptor has no preconditions.
    let moved = done(unsafe {
        libc::fcntl(
            fd.as_raw_fd(),
            libc::F_DUPFD_CLOEXEC,
            libc::STDERR_FILENO + 1,
        )
    })?;
    // SAFETY: The descriptor is new and nothing else owns it.
    Ok(unsafe { OwnedFd::from_raw_fd(moved) })
}

pub(crate) fn set_option(fd: RawFd, level: i32, name: i32, value: i32) -> Result<(), Errno> {
    // SAFETY: The value is a live `i32` of the length given.
    done(unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            (&raw const value).cast(),
            libc::socklen_t::try_from(size_of::<i32>()).expect("an int is short"),
        )
    })?;
    Ok(())
}

pub(crate) fn option(fd: RawFd, level: i32, name: i32) -> Result<i32, Errno> {
    let mut value = 0_i32;
    let mut len = libc::socklen_t::try_from(size_of::<i32>()).expect("an int is short");
    // SAFETY: The value is a live `i32` of the length given.
    done(unsafe { libc::getsockopt(fd, level, name, (&raw mut value).cast(), &mut len) })?;
    Ok(value)
}

/// The option whose linger time is in seconds. `SO_LINGER` counts hundredths of one on macOS.
#[cfg(target_os = "linux")]
const LINGER: i32 = libc::SO_LINGER;
#[cfg(target_os = "macos")]
const LINGER: i32 = libc::SO_LINGER_SEC;

/// The most seconds a socket can linger. The library asks for no more than 65,535. macOS 27.2 refuses more, which is 32,767 hundredths of a
/// second (`tests/probes/SocketLimitsProbe.java`).
#[cfg(target_os = "linux")]
const LONGEST_LINGER: i32 = 65_535;
#[cfg(target_os = "macos")]
const LONGEST_LINGER: i32 = 327;

/// How long a close of this socket waits for its data to be sent, in seconds, when it waits.
pub(crate) fn linger(fd: RawFd) -> Result<Option<i32>, Errno> {
    let mut value = libc::linger {
        l_onoff: 0,
        l_linger: 0,
    };
    let mut len = libc::socklen_t::try_from(size_of::<libc::linger>()).expect("a linger is short");
    // SAFETY: The value is a live `linger` of the length given.
    done(unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            LINGER,
            (&raw mut value).cast(),
            &mut len,
        )
    })?;
    Ok((value.l_onoff != 0).then_some(value.l_linger))
}

/// Sets the time that [`linger`] gives. A time over the system's longest sets that one, as
/// `StandardSocketOptions.SO_LINGER` is documented.
pub(crate) fn set_linger(fd: RawFd, seconds: Option<i32>) -> Result<(), Errno> {
    let value = libc::linger {
        l_onoff: i32::from(seconds.is_some()),
        l_linger: seconds.unwrap_or(0).min(LONGEST_LINGER),
    };
    // SAFETY: The value is a live `linger` of the length given.
    done(unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            LINGER,
            (&raw const value).cast(),
            libc::socklen_t::try_from(size_of::<libc::linger>()).expect("a linger is short"),
        )
    })?;
    Ok(())
}

pub(crate) fn bind(fd: RawFd, address: SocketAddr) -> Result<(), Errno> {
    let raw = RawAddress::new(address);
    // SAFETY: The address is live and of the length given.
    done(unsafe { libc::bind(fd, raw.as_ptr(), raw.len) })?;
    Ok(())
}

pub(crate) fn listen(fd: RawFd, backlog: i32) -> Result<(), Errno> {
    // SAFETY: `listen` has no preconditions.
    done(unsafe { libc::listen(fd, backlog) })?;
    Ok(())
}

/// The address this end of the socket has.
pub(crate) fn local_address(fd: RawFd) -> Result<SocketAddr, Errno> {
    // SAFETY: `read_address` gives room for any address and its length.
    read_address(|address, len| done(unsafe { libc::getsockname(fd, address, len) }))
        .map(|(_, a)| a)
}

/// The address of the other end.
pub(crate) fn peer_address(fd: RawFd) -> Result<SocketAddr, Errno> {
    // SAFETY: As in `local_address`.
    read_address(|address, len| done(unsafe { libc::getpeername(fd, address, len) }))
        .map(|(_, a)| a)
}

/// One connection, not passed on by `exec`, and as `nonblocking` says.
///
/// # Safety
///
/// `address` and `len` must be as `accept(2)` takes them.
#[cfg(target_os = "linux")]
unsafe fn accept_one(
    fd: RawFd,
    address: *mut libc::sockaddr,
    len: *mut libc::socklen_t,
    nonblocking: bool,
) -> i32 {
    let flags = libc::SOCK_CLOEXEC | if nonblocking { libc::SOCK_NONBLOCK } else { 0 };
    // SAFETY: The caller's.
    unsafe { libc::accept4(fd, address, len, flags) }
}

/// # Safety
///
/// `address` and `len` must be as `accept(2)` takes them.
#[cfg(target_os = "macos")]
unsafe fn accept_one(
    fd: RawFd,
    address: *mut libc::sockaddr,
    len: *mut libc::socklen_t,
    _: bool,
) -> i32 {
    // SAFETY: The caller's.
    unsafe { libc::accept(fd, address, len) }
}

/// Rejects incomplete addresses before any family-specific fields are read.
fn address_length(family: i32, len: libc::socklen_t) -> Result<(), Errno> {
    let len = usize::try_from(len).expect("a socket address length fits usize");
    if len < mem::offset_of!(libc::sockaddr_storage, ss_family) + size_of::<libc::sa_family_t>() {
        return Err(libc::EINVAL);
    }
    let required = match family {
        libc::AF_INET => size_of::<libc::sockaddr_in>(),
        libc::AF_INET6 => size_of::<libc::sockaddr_in6>(),
        _ => return Err(libc::EAFNOSUPPORT),
    };
    if len < required {
        Err(libc::EINVAL)
    } else {
        Ok(())
    }
}

/// An accepted value is owned before its address is checked, including a discarded connection.
fn accepted<T>(result: Result<T, Errno>, len: libc::socklen_t) -> Result<T, Errno> {
    let value = result?;
    if len == 0 {
        Err(libc::ECONNABORTED)
    } else {
        Ok(value)
    }
}

#[cfg(any(test, target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcceptedFlag {
    CloseOnExec,
    NoSigpipe,
    Nonblocking,
}

/// Only socket-level setup can fail because this accepted connection has gone away.
#[cfg(any(test, target_os = "macos"))]
fn accepted_flag_error(flag: AcceptedFlag, error: Errno) -> Errno {
    match (flag, error) {
        (
            AcceptedFlag::NoSigpipe,
            libc::EINVAL | libc::ENOTCONN | libc::ECONNRESET | libc::ECONNABORTED,
        )
        | (AcceptedFlag::Nonblocking, libc::ENOTCONN | libc::ECONNRESET | libc::ECONNABORTED) => {
            libc::ECONNABORTED
        }
        _ => error,
    }
}

#[cfg(target_os = "macos")]
fn accepted_flags(fd: RawFd, nonblocking: bool) -> Result<(), Errno> {
    close_on_exec(fd).map_err(|e| accepted_flag_error(AcceptedFlag::CloseOnExec, e))?;
    // SAFETY: The accepted descriptor is open; the command takes an integer argument.
    done(unsafe { libc::fcntl(fd, libc::F_SETNOSIGPIPE, 1) })
        .map_err(|e| accepted_flag_error(AcceptedFlag::NoSigpipe, e))?;
    set_nonblocking(fd, nonblocking).map_err(|e| accepted_flag_error(AcceptedFlag::Nonblocking, e))
}

/// Keeps ownership until all accepted-socket setup succeeds.
#[cfg(any(test, target_os = "macos"))]
fn configure_accepted<T>(new: T, setup: impl FnOnce(&T) -> Result<(), Errno>) -> Result<T, Errno> {
    setup(&new)?;
    Ok(new)
}

/// Retries discarded connections through `wait`, preserving the caller's original deadline.
pub(super) fn accept_loop<T, E>(
    mut wait: impl FnMut() -> Result<(), E>,
    mut attempt: impl FnMut() -> Result<T, Errno>,
    would_block: bool,
    error: impl Fn(Errno) -> E,
) -> Result<T, E> {
    loop {
        wait()?;
        match attempt() {
            Err(libc::EINTR | libc::ECONNABORTED) => {}
            Err(libc::EAGAIN) if would_block => {}
            result => return result.map_err(&error),
        }
    }
}

/// One accept attempt, with ownership kept across address validation and setup.
pub(crate) fn accept(fd: RawFd, nonblocking: bool) -> Result<(OwnedFd, SocketAddr), Errno> {
    let (new, address) = read_address(|address, len| {
        // SAFETY: read_address supplies space for the address and its length.
        let result = unsafe { accept_one(fd, address, len, nonblocking) };
        let owned = done(result).map(|fd| {
            // SAFETY: A successful accept returns a new descriptor owned by this call.
            unsafe { OwnedFd::from_raw_fd(fd) }
        });
        // SAFETY: read_address supplies a live length, updated by accept_one.
        accepted(owned, unsafe { *len })
    })?;
    #[cfg(target_os = "macos")]
    let new = configure_accepted(new, |new| accepted_flags(new.as_raw_fd(), nonblocking))?;
    Ok((above_standard(new)?, address))
}

/// Starts to connect. `EINPROGRESS` says that the connection goes on being made.
pub(crate) fn connect(fd: RawFd, address: SocketAddr) -> Result<(), Errno> {
    let raw = RawAddress::new(address);
    // SAFETY: The address is live and of the length given.
    match done(unsafe { libc::connect(fd, raw.as_ptr(), raw.len) }) {
        Ok(_) => Ok(()),
        // An interrupted connect goes on too (POSIX).
        Err(libc::EINTR) => Err(libc::EINPROGRESS),
        Err(error) => Err(error),
    }
}

/// How a connection that [`connect`] left under way ended, or `None` while it is under way.
pub(crate) fn connect_result(fd: RawFd) -> Option<Result<(), Errno>> {
    let mut poll = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    // SAFETY: `poll` is one live entry.
    let polled = unsafe { libc::poll(&mut poll, 1, 0) };
    connect_polled(polled, errno, || {
        option(fd, libc::SOL_SOCKET, libc::SO_ERROR)
    })
}

/// A failed readiness query completes with an error; only zero can await another event.
fn connect_polled(
    polled: i32,
    error: impl FnOnce() -> Errno,
    option: impl FnOnce() -> Result<i32, Errno>,
) -> Option<Result<(), Errno>> {
    match polled {
        0 => return None,
        ..0 => return Some(Err(error())),
        _ => {}
    }
    Some(match option() {
        Ok(0) => Ok(()),
        Ok(error) | Err(error) => Err(error),
    })
}

/// Reads at most `len` bytes into `into`; 0 is the end of the stream.
///
/// # Safety
///
/// `into` must be valid for writes of `len` bytes.
pub(crate) unsafe fn receive(fd: RawFd, into: *mut u8, len: usize) -> Result<usize, Errno> {
    loop {
        // SAFETY: The caller's.
        match count(unsafe { libc::recv(fd, into.cast(), len, 0) }) {
            Err(libc::EINTR) => {}
            result => return result,
        }
    }
}

/// Keeps a send from raising `SIGPIPE`.
#[cfg(target_os = "linux")]
const NO_SIGPIPE: i32 = libc::MSG_NOSIGNAL;
/// [`set_flags`] turns the signal off for the whole descriptor (fcntl(2), `F_SETNOSIGPIPE`).
#[cfg(target_os = "macos")]
const NO_SIGPIPE: i32 = 0;

/// Sends some of `bytes`, with `flags`. A peer that has gone gives `EPIPE`.
pub(crate) fn send(fd: RawFd, bytes: &[u8], flags: i32) -> Result<usize, Errno> {
    loop {
        let flags = NO_SIGPIPE | flags;
        // SAFETY: The slice is valid for its length.
        let sent = unsafe { libc::send(fd, bytes.as_ptr().cast(), bytes.len(), flags) };
        match count(sent) {
            Err(libc::EINTR) => {}
            result => return result,
        }
    }
}

/// How many bytes can be read without waiting.
pub(crate) fn available(fd: RawFd) -> Result<i32, Errno> {
    let mut count = 0_i32;
    // SAFETY: `FIONREAD` writes one `int`.
    done(unsafe { libc::ioctl(fd, libc::FIONREAD, &raw mut count) })?;
    Ok(count)
}

/// Ends the receiving side, or the sending side when `output`. A connection that is gone has
/// nothing to end.
pub(crate) fn shut_down(fd: RawFd, output: bool) -> Result<(), Errno> {
    let how = if output { libc::SHUT_WR } else { libc::SHUT_RD };
    // SAFETY: `shutdown` has no preconditions.
    match done(unsafe { libc::shutdown(fd, how) }) {
        Ok(_) | Err(libc::ENOTCONN) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Ends the sending side, so the peer sees the end of the stream after what was sent.
pub(crate) fn shut_down_output(fd: RawFd) {
    // A socket that never connected, or whose peer has gone, has nothing to shut down.
    // SAFETY: `shutdown` has no preconditions.
    let _ = unsafe { libc::shutdown(fd, libc::SHUT_WR) };
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::{cell::Cell, os::unix::net::UnixStream, rc::Rc};

    #[test]
    fn each_address_family_requires_its_whole_address() {
        for (family, size) in [
            (libc::AF_INET, size_of::<libc::sockaddr_in>()),
            (libc::AF_INET6, size_of::<libc::sockaddr_in6>()),
        ] {
            for len in 0..=size + 2 {
                assert_eq!(
                    address_length(family, len.try_into().unwrap()),
                    if len < size {
                        Err(libc::EINVAL)
                    } else {
                        Ok(())
                    },
                    "family {family}, length {len}"
                );
            }
        }
        assert_eq!(address_length(libc::AF_UNIX, 128), Err(libc::EAFNOSUPPORT));
    }

    #[test]
    fn empty_accepted_addresses_discard_only_successful_values() {
        for len in 0..=129 {
            assert_eq!(
                accepted(Ok(7), len),
                if len == 0 {
                    Err(libc::ECONNABORTED)
                } else {
                    Ok(7)
                }
            );
            for error in 1..=255 {
                assert_eq!(accepted::<i32>(Err(error), len), Err(error));
            }
        }
    }

    #[test]
    fn accepted_setup_distinguishes_peer_errors_from_descriptor_and_resource_errors() {
        for flag in [
            AcceptedFlag::CloseOnExec,
            AcceptedFlag::NoSigpipe,
            AcceptedFlag::Nonblocking,
        ] {
            for error in 1..=255 {
                let peer = flag != AcceptedFlag::CloseOnExec
                    && matches!(
                        error,
                        libc::ENOTCONN | libc::ECONNRESET | libc::ECONNABORTED
                    )
                    || flag == AcceptedFlag::NoSigpipe && error == libc::EINVAL;
                assert_eq!(
                    accepted_flag_error(flag, error),
                    if peer { libc::ECONNABORTED } else { error },
                    "{flag:?}, {error}"
                );
            }
        }
    }

    #[test]
    fn connect_poll_failures_always_finish_with_an_error() {
        for polled in [-2, -1, 0, 1, 2] {
            for error in 1..=255 {
                for socket in [Ok(0), Ok(libc::ECONNREFUSED), Err(libc::EINVAL)] {
                    let got = connect_polled(
                        polled,
                        || {
                            assert!(polled < 0);
                            error
                        },
                        || {
                            assert!(polled > 0);
                            socket
                        },
                    );
                    let expected = match polled {
                        ..0 => Some(Err(error)),
                        0 => None,
                        _ => Some(match socket {
                            Ok(0) => Ok(()),
                            Ok(e) | Err(e) => Err(e),
                        }),
                    };
                    assert_eq!(got, expected);
                }
            }
        }
    }

    struct Descriptor {
        fd: Option<OwnedFd>,
        closed: Rc<Cell<usize>>,
    }
    impl Drop for Descriptor {
        fn drop(&mut self) {
            drop(self.fd.take());
            self.closed.set(self.closed.get() + 1);
        }
    }
    fn descriptor(closed: &Rc<Cell<usize>>) -> Descriptor {
        let (fd, _peer) = UnixStream::pair().expect("a socket pair");
        Descriptor {
            fd: Some(fd.into()),
            closed: closed.clone(),
        }
    }

    #[test]
    fn discarded_accepts_close_their_descriptors_and_keep_the_original_deadline() {
        for deadline in [3, 4, 5] {
            let closed = Rc::new(Cell::new(0));
            let mut descriptors = (0..3)
                .map(|_| descriptor(&closed))
                .collect::<Vec<_>>()
                .into_iter();
            let now = Cell::new(0);
            let mut attempt = 0;
            let result = accept_loop(
                || {
                    now.set(now.get() + 1);
                    if now.get() >= deadline {
                        Err(libc::ETIMEDOUT)
                    } else {
                        Ok(())
                    }
                },
                || {
                    attempt += 1;
                    match attempt {
                        1 => Err(libc::ECONNABORTED),
                        2 => accepted(Ok(descriptors.next().expect("zero-length connection")), 0),
                        3 => configure_accepted(descriptors.next().expect("failed setup"), |_| {
                            Err(accepted_flag_error(AcceptedFlag::NoSigpipe, libc::EINVAL))
                        }),
                        4 => accepted(Ok(descriptors.next().expect("good connection")), 16),
                        _ => panic!("no further accepts"),
                    }
                },
                false,
                |e| e,
            );
            if deadline < 5 {
                assert!(matches!(result, Err(libc::ETIMEDOUT)));
                assert_eq!(attempt, deadline - 1);
            } else {
                assert!(result.is_ok());
                assert_eq!(attempt, 4);
                assert_eq!(closed.get(), 2);
            }
            drop(result);
            drop(descriptors);
            assert_eq!(closed.get(), 3);
            assert!(now.get() < 6, "retries do not restart the deadline");
        }
    }

    #[test]
    fn malformed_address_results_drop_the_owned_descriptor() {
        for family in [libc::AF_INET, libc::AF_INET6] {
            let size = if family == libc::AF_INET {
                size_of::<libc::sockaddr_in>()
            } else {
                size_of::<libc::sockaddr_in6>()
            };
            for len in 0..size {
                let closed = Rc::new(Cell::new(0));
                let result = read_address(|address, length| {
                    // SAFETY: read_address supplies a sockaddr_storage and a live length.
                    unsafe {
                        (*address.cast::<libc::sockaddr_storage>()).ss_family =
                            family.try_into().unwrap();
                        *length = len.try_into().unwrap();
                    }
                    Ok(descriptor(&closed))
                });
                assert!(matches!(result, Err(libc::EINVAL)));
                assert_eq!(closed.get(), 1);
            }
        }
    }

    #[test]
    fn only_timed_accepts_retry_would_block_and_other_errors_propagate() {
        for would_block in [false, true] {
            for error in [
                libc::EINTR,
                libc::ECONNABORTED,
                libc::EAGAIN,
                libc::EINVAL,
                libc::EMFILE,
                libc::EBADF,
            ] {
                let mut attempts = 0;
                let result = accept_loop(
                    || Ok(()),
                    || {
                        attempts += 1;
                        if attempts == 1 { Err(error) } else { Ok(9) }
                    },
                    would_block,
                    |e| e,
                );
                let retries = matches!(error, libc::EINTR | libc::ECONNABORTED)
                    || would_block && error == libc::EAGAIN;
                assert_eq!(result, if retries { Ok(9) } else { Err(error) });
                assert_eq!(attempts, if retries { 2 } else { 1 });
            }
        }
    }
}
