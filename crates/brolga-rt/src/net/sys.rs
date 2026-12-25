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
fn read_address(
    ask: impl FnOnce(*mut libc::sockaddr, *mut libc::socklen_t) -> i32,
) -> Result<(i32, SocketAddr), Errno> {
    // SAFETY: All zeroes is a `sockaddr_storage` of no family.
    let mut storage: libc::sockaddr_storage = unsafe { mem::zeroed() };
    let mut len = libc::socklen_t::try_from(size_of::<libc::sockaddr_storage>())
        .expect("an address is short");
    let result = done(ask((&raw mut storage).cast(), &mut len))?;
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
    read_address(|address, len| unsafe { libc::getsockname(fd, address, len) }).map(|(_, a)| a)
}

/// The address of the other end.
pub(crate) fn peer_address(fd: RawFd) -> Result<SocketAddr, Errno> {
    // SAFETY: As in `local_address`.
    read_address(|address, len| unsafe { libc::getpeername(fd, address, len) }).map(|(_, a)| a)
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

/// The next connection of a listening socket, blocking or not. A connection that
/// the peer gave up before it was taken is passed over.
pub(crate) fn accept(fd: RawFd, nonblocking: bool) -> Result<(OwnedFd, SocketAddr), Errno> {
    loop {
        let accepted = read_address(|address, len| {
            // SAFETY: `read_address` gives room for any address and its length.
            unsafe { accept_one(fd, address, len, nonblocking) }
        });
        match accepted {
            Ok((new, address)) => {
                // SAFETY: The descriptor is new and nothing else owns it.
                let new = unsafe { OwnedFd::from_raw_fd(new) };
                // The new socket has the listener's status flags, so both are set here.
                #[cfg(target_os = "macos")]
                set_flags(new.as_raw_fd(), nonblocking)?;
                return Ok((above_standard(new)?, address));
            }
            Err(libc::EINTR | libc::ECONNABORTED) => {}
            Err(error) => return Err(error),
        }
    }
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
    if unsafe { libc::poll(&mut poll, 1, 0) } <= 0 {
        return None;
    }
    Some(match option(fd, libc::SOL_SOCKET, libc::SO_ERROR) {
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
