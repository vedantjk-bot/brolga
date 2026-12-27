//! The socket entries.

use std::{
    cell::RefCell,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6},
    os::fd::{AsRawFd, OwnedFd, RawFd},
    ptr::{self, NonNull},
};

use super::{
    CLOSED, INTERRUPTED, OPTION_FAILED, OPTION_KEEP_ALIVE, OPTION_LINGER, OPTION_NO_DELAY,
    OPTION_OOB_INLINE, OPTION_RECEIVE_BUFFER, OPTION_REUSE_ADDRESS, OPTION_REUSE_PORT,
    OPTION_SEND_BUFFER, OPTION_TRAFFIC_CLASS, TIMED_OUT, blocking, sys,
};
use crate::{
    gc::{ARRAY_PAYLOAD_OFFSET, JrtArrayHeader, JrtObjectHeader},
    platform,
    poller::{
        Buffer, Direction, Errno, Handle, Job, Key, Output, Request, Source, Table, calls::Failure,
        paths,
    },
    sched::IoWait,
};

struct Socket {
    fd: OwnedFd,
    /// Whether it is an `AF_INET6` socket, which takes IPv4 addresses in their mapped form.
    dual: bool,
}

thread_local! {
    static SOCKETS: RefCell<Table<Socket>> = const { RefCell::new(Table::new()) };
}

/// Closes the sockets a finished program left open.
pub(crate) fn reset() {
    SOCKETS.with_borrow_mut(|sockets| drop(sockets.drain()));
}

fn insert(socket: Socket) -> i64 {
    SOCKETS.with_borrow_mut(|sockets| sockets.insert(socket).to_bits())
}

pub(crate) fn is_open(handle: Handle) -> bool {
    SOCKETS.with_borrow_mut(|sockets| sockets.get_mut(handle.0).is_some())
}

/// The descriptor of an open handle, and whether it is dual-stack.
fn find(handle: i64) -> Result<(Source, bool), i32> {
    let key = Key::from_bits(handle);
    SOCKETS
        .with_borrow_mut(|sockets| {
            let socket = sockets.get_mut(key)?;
            let source = Source {
                handle: Handle(key),
                fd: socket.fd.as_raw_fd(),
            };
            Some((source, socket.dual))
        })
        .ok_or(CLOSED)
}

/// The negated number that Java code knows a system error by.
fn failed(error: Errno) -> i32 {
    -platform::translate_errno(error)
}

fn code(failure: Failure) -> i32 {
    match failure {
        Failure::Closed => CLOSED,
        Failure::TimedOut => TIMED_OUT,
        Failure::Interrupted => INTERRUPTED,
        Failure::Os(error) => failed(error),
    }
}

fn status(result: Result<(), Errno>) -> i32 {
    result.map_or_else(failed, |()| 0)
}

/// The payload of a Java `byte[]` or `int[]`, and its length.
///
/// # Safety
///
/// `array` must be a live array.
pub(super) unsafe fn payload(array: *mut JrtObjectHeader) -> (NonNull<u8>, usize) {
    // SAFETY: Every array begins with this header, and the payload follows at the offset.
    unsafe {
        let length = (*array.cast::<JrtArrayHeader>()).length;
        let at = array.cast::<u8>().add(ARRAY_PAYLOAD_OFFSET);
        (
            NonNull::new(at).expect("an array is not at address zero"),
            usize::try_from(length).expect("an array's length is not negative"),
        )
    }
}

/// The range `off .. off + len` of a Java `byte[]`.
///
/// # Safety
///
/// `array` must be a live `byte[]` that stays one while the buffer is used.
unsafe fn range(array: *mut JrtObjectHeader, off: i32, len: i32) -> Buffer {
    let off = usize::try_from(off).expect("the library checks the bounds");
    let len = usize::try_from(len).expect("the library checks the bounds");
    // SAFETY: The caller's, for the array.
    let (at, length) = unsafe { payload(array) };
    assert!(off + len <= length, "the library checks the bounds");
    // SAFETY: The range lies in the payload, which the collector does not move.
    unsafe { Buffer::new(at.add(off), len) }
}

/// The address of the 4 or 16 bytes of a Java array.
///
/// # Safety
///
/// `bytes` must be a live `byte[]`.
unsafe fn address(bytes: *mut JrtObjectHeader, port: i32, scope: i32, dual: bool) -> SocketAddr {
    // SAFETY: The caller's.
    let (at, length) = unsafe { payload(bytes) };
    // SAFETY: The payload has the array's length.
    let bytes = unsafe { std::slice::from_raw_parts(at.as_ptr(), length) };
    let port = u16::try_from(port).expect("the library checks the port");
    let ip = match *bytes {
        [a, b, c, d] => IpAddr::V4(Ipv4Addr::new(a, b, c, d)),
        _ => IpAddr::V6(Ipv6Addr::from(
            <[u8; 16]>::try_from(bytes).expect("an address has 4 or 16 bytes"),
        )),
    };
    match ip {
        IpAddr::V4(ip) if !dual => SocketAddr::from((ip, port)),
        IpAddr::V4(ip) => SocketAddr::from((ip.to_ipv6_mapped(), port)),
        IpAddr::V6(ip) => SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope.cast_unsigned())),
    }
}

/// Writes an address into the Java arrays `bytes`, of 16 bytes, and `out`, of 3 ints: how many
/// of the bytes it uses, the port and the scope id. A mapped IPv4 address is an IPv4 address.
///
/// # Safety
///
/// Both must be live arrays of those lengths.
unsafe fn store(address: SocketAddr, bytes: *mut JrtObjectHeader, out: *mut JrtObjectHeader) {
    let (ip, scope) = match address {
        SocketAddr::V4(address) => (IpAddr::V4(*address.ip()), 0),
        SocketAddr::V6(address) => (
            address
                .ip()
                .to_ipv4_mapped()
                .map_or_else(|| IpAddr::V6(*address.ip()), IpAddr::V4),
            address.scope_id(),
        ),
    };
    let mut octets = [0; 16];
    let used = match ip {
        IpAddr::V4(ip) => {
            octets[..4].copy_from_slice(&ip.octets());
            4
        }
        IpAddr::V6(ip) => {
            octets = ip.octets();
            16
        }
    };
    let ints = [used, i32::from(address.port()), scope.cast_signed()];
    // SAFETY: The caller's; an `int[]`'s payload is aligned for `i32`.
    unsafe {
        let (at, length) = payload(bytes);
        assert_eq!(length, octets.len());
        ptr::copy_nonoverlapping(octets.as_ptr(), at.as_ptr(), octets.len());
        let (at, length) = payload(out);
        assert_eq!(length, ints.len());
        ptr::copy_nonoverlapping(ints.as_ptr(), at.cast::<i32>().as_ptr(), ints.len());
    }
}

/// What a call that may wait does with its thread.
fn waiting(virtual_thread: i32) -> IoWait {
    if virtual_thread == 0 {
        IoWait::Platform
    } else {
        IoWait::Virtual
    }
}

/// Makes a call that may wait, for at most `timeout` milliseconds when that is not 0. `roots`
/// are the Java arrays it uses.
fn call(
    on: Source,
    direction: Direction,
    request: Request,
    timeout: i32,
    virtual_thread: i32,
    roots: [*mut JrtObjectHeader; 2],
) -> Result<Output<OwnedFd>, Failure> {
    let timeout = u64::try_from(timeout).expect("the library rejects a negative timeout");
    match paths::registered() {
        Some(paths) => (paths.call)(
            on,
            direction,
            request,
            waiting(virtual_thread),
            timeout,
            roots,
        ),
        None => blocking::call(on.fd, request, timeout),
    }
}

/// Registers the parking paths, at the start of a program that has threads and calls that can
/// wait for I/O. `table` is [`paths::JRT_IO_PATHS`].
///
/// # Safety
///
/// `table` must be that static.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_set_io_paths(table: *const u8) {
    // SAFETY: The caller's; the static lives as long as the program.
    paths::register(unsafe { &*table.cast::<paths::IoPaths>() });
}

/// A new unconnected socket's handle. It takes IPv6 as well, unless `ipv4_only`.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_open(ipv4_only: i32) -> i64 {
    let nonblocking = paths::registered().is_some();
    let six = if ipv4_only == 0 {
        sys::socket(libc::AF_INET6, nonblocking)
    } else {
        Err(libc::EAFNOSUPPORT)
    };
    let opened = match six {
        Ok(fd) => sys::set_option(fd.as_raw_fd(), libc::IPPROTO_IPV6, libc::IPV6_V6ONLY, 0)
            .map(|()| (fd, true)),
        // A system without IPv6, or a program that wants none.
        Err(libc::EAFNOSUPPORT) => sys::socket(libc::AF_INET, nonblocking).map(|fd| (fd, false)),
        Err(error) => Err(error),
    };
    match opened.and_then(|(fd, dual)| Ok((sys::above_standard(fd)?, dual))) {
        Ok((fd, dual)) => insert(Socket { fd, dual }),
        Err(error) => i64::from(failed(error)),
    }
}

/// Binds to an address. A wildcard address of either family binds a dual-stack socket to both.
///
/// # Safety
///
/// `bytes` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_bind(
    handle: i64,
    bytes: *mut JrtObjectHeader,
    port: i32,
    scope: i32,
) -> i32 {
    let (on, dual) = match find(handle) {
        Ok(found) => found,
        Err(code) => return code,
    };
    // SAFETY: The caller's.
    let mut address = unsafe { address(bytes, port, scope, dual) };
    if dual && address.ip().to_canonical() == IpAddr::V4(Ipv4Addr::UNSPECIFIED) {
        address.set_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED));
    }
    status(sys::bind(on.fd, address))
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_listen(handle: i64, backlog: i32) -> i32 {
    match find(handle) {
        Ok((on, _)) => status(sys::listen(on.fd, backlog)),
        Err(code) => code,
    }
}

/// The handle of the next connection, whose peer's address is stored into `bytes` and `out`.
///
/// # Safety
///
/// `bytes` must be a live `byte[16]` and `out` a live `int[3]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_accept(
    handle: i64,
    timeout: i32,
    virtual_thread: i32,
    bytes: *mut JrtObjectHeader,
    out: *mut JrtObjectHeader,
) -> i64 {
    let (on, dual) = match find(handle) {
        Ok(found) => found,
        Err(code) => return i64::from(code),
    };
    match call(
        on,
        Direction::In,
        Request::Accept,
        timeout,
        virtual_thread,
        [bytes, out],
    ) {
        Ok(Output::Accepted(fd, peer)) => {
            // SAFETY: The caller's, and the call kept both arrays alive.
            unsafe { store(peer, bytes, out) };
            insert(Socket { fd, dual })
        }
        Ok(other) => panic!("an accept gave {other:?}"),
        Err(failure) => i64::from(code(failure)),
    }
}

/// # Safety
///
/// `bytes` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_connect(
    handle: i64,
    bytes: *mut JrtObjectHeader,
    port: i32,
    scope: i32,
    timeout: i32,
    virtual_thread: i32,
) -> i32 {
    let (on, dual) = match find(handle) {
        Ok(found) => found,
        Err(code) => return code,
    };
    // SAFETY: The caller's.
    let address = unsafe { address(bytes, port, scope, dual) };
    let request = Request::Connect(address);
    let roots = [ptr::null_mut(); 2];
    match call(on, Direction::Out, request, timeout, virtual_thread, roots) {
        Ok(Output::Done) => 0,
        Ok(other) => panic!("a connect gave {other:?}"),
        Err(failure) => code(failure),
    }
}

/// How many bytes were read into `buf`, 0 at the end of the stream. `len` is not 0.
///
/// # Safety
///
/// `buf` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_read(
    handle: i64,
    buf: *mut JrtObjectHeader,
    off: i32,
    len: i32,
    timeout: i32,
    virtual_thread: i32,
) -> i32 {
    let on = match find(handle) {
        Ok((on, _)) => on,
        Err(code) => return code,
    };
    // SAFETY: The caller's, and the call keeps the array alive.
    let request = Request::Read(unsafe { range(buf, off, len) });
    let roots = [buf, ptr::null_mut()];
    match call(on, Direction::In, request, timeout, virtual_thread, roots) {
        Ok(Output::Count(count)) => i32::try_from(count).expect("at most len"),
        Ok(other) => panic!("a read gave {other:?}"),
        Err(failure) => code(failure),
    }
}

/// Writes all `len` bytes and returns 0.
///
/// # Safety
///
/// `buf` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_write(
    handle: i64,
    buf: *mut JrtObjectHeader,
    off: i32,
    len: i32,
    virtual_thread: i32,
) -> i32 {
    let on = match find(handle) {
        Ok((on, _)) => on,
        Err(code) => return code,
    };
    // SAFETY: The caller's, and the call keeps the array alive.
    let request = Request::Write(unsafe { range(buf, off, len) });
    let roots = [buf, ptr::null_mut()];
    match call(on, Direction::Out, request, 0, virtual_thread, roots) {
        Ok(Output::Count(_)) => 0,
        Ok(other) => panic!("a write gave {other:?}"),
        Err(failure) => code(failure),
    }
}

/// Sends one byte as TCP urgent data, after what was written before, and returns 0.
///
/// # Safety
///
/// `buf` must be a live `byte[]` of one byte.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_urgent(
    handle: i64,
    buf: *mut JrtObjectHeader,
    virtual_thread: i32,
) -> i32 {
    let on = match find(handle) {
        Ok((on, _)) => on,
        Err(code) => return code,
    };
    // SAFETY: The caller's, and the call keeps the array alive.
    let request = Request::Urgent(unsafe { range(buf, 0, 1) });
    let roots = [buf, ptr::null_mut()];
    match call(on, Direction::Out, request, 0, virtual_thread, roots) {
        Ok(Output::Count(_)) => 0,
        Ok(other) => panic!("a write gave {other:?}"),
        Err(failure) => code(failure),
    }
}

/// Ends the receiving side of a connection, or its sending side when `output` is not 0. A call
/// that waits on that side then returns.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_shutdown(handle: i64, output: i32) -> i32 {
    match find(handle) {
        Ok((on, _)) => status(sys::shut_down(on.fd, output != 0)),
        Err(code) => code,
    }
}

/// How many bytes a read would get without waiting.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_available(handle: i64) -> i32 {
    match find(handle) {
        Ok((on, _)) => sys::available(on.fd).unwrap_or_else(failed),
        Err(code) => code,
    }
}

/// Closes a socket and ends every call on it. With a linger time set and data unsent it returns
/// once the peer has the data or the time is up, while the other threads run. Returns
/// `-ENOMEM` when no thread could be had for that wait; the socket is closed then, without it.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_close(handle: i64) -> i32 {
    let Some(socket) = SOCKETS.with_borrow_mut(|sockets| sockets.remove(Key::from_bits(handle)))
    else {
        return 0;
    };
    let fd = socket.fd.as_raw_fd();
    let paths = paths::registered();
    if let Some(paths) = paths {
        (paths.close)(Source {
            handle: Handle(Key::from_bits(handle)),
            fd,
        });
    }
    match sys::linger(fd) {
        // The connection is reset, and what was not sent is dropped.
        Ok(Some(0)) => {}
        Ok(Some(_)) if paths.is_some() => {
            let closing = Job::Close(socket.fd);
            if let Err(Job::Close(socket)) = (paths.expect("just tested").helper)(closing) {
                // Setting a shorter linger cannot fail on an open socket.
                let _ = sys::set_linger(socket.as_raw_fd(), None);
                sys::shut_down_output(socket.as_raw_fd());
                return failed(libc::ENOMEM);
            }
            return 0;
        }
        _ => sys::shut_down_output(fd),
    }
    0
}

/// Stores the address of this end of the socket, or of the other when `peer` is not 0.
///
/// # Safety
///
/// `bytes` must be a live `byte[16]` and `out` a live `int[3]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_net_name(
    handle: i64,
    peer: i32,
    bytes: *mut JrtObjectHeader,
    out: *mut JrtObjectHeader,
) -> i32 {
    let on = match find(handle) {
        Ok((on, _)) => on,
        Err(code) => return code,
    };
    let name = if peer == 0 {
        sys::local_address(on.fd)
    } else {
        sys::peer_address(on.fd)
    };
    match name {
        Ok(address) => {
            // SAFETY: The caller's.
            unsafe { store(address, bytes, out) };
            0
        }
        Err(error) => failed(error),
    }
}

/// The level and name of an option whose value is one `int`.
fn option(option: i32) -> (i32, i32) {
    match option {
        OPTION_REUSE_ADDRESS => (libc::SOL_SOCKET, libc::SO_REUSEADDR),
        OPTION_NO_DELAY => (libc::IPPROTO_TCP, libc::TCP_NODELAY),
        OPTION_KEEP_ALIVE => (libc::SOL_SOCKET, libc::SO_KEEPALIVE),
        OPTION_REUSE_PORT => (libc::SOL_SOCKET, libc::SO_REUSEPORT),
        OPTION_OOB_INLINE => (libc::SOL_SOCKET, libc::SO_OOBINLINE),
        OPTION_SEND_BUFFER => (libc::SOL_SOCKET, libc::SO_SNDBUF),
        OPTION_RECEIVE_BUFFER => (libc::SOL_SOCKET, libc::SO_RCVBUF),
        OPTION_TRAFFIC_CLASS => (libc::IPPROTO_IP, libc::IP_TOS),
        _ => panic!("no socket option {option}"),
    }
}

/// Sets the class of a socket's packets, on a dual-stack socket for both families.
fn set_traffic_class(fd: RawFd, dual: bool, value: i32) -> Result<(), Errno> {
    if dual {
        sys::set_option(fd, libc::IPPROTO_IPV6, libc::IPV6_TCLASS, value)?;
    }
    let four = sys::set_option(fd, libc::IPPROTO_IP, libc::IP_TOS, value);
    // macOS may refuse an IPv4 option on an IPv6 socket, whose class is set by then.
    if cfg!(target_os = "macos") && dual {
        return Ok(());
    }
    four
}

/// Sets a buffer hint: macOS refusals are retried at successive halves; Linux clamps to its limit.
/// A positive i32 reaches 1 in at most 30 halvings, so the loop makes at most 31 calls.
fn set_buffer_size(value: i32, mut set: impl FnMut(i32) -> Result<(), Errno>) -> Result<(), Errno> {
    let mut size = value;
    loop {
        match set(size) {
            Err(libc::ENOBUFS) if size > 1 => size /= 2,
            result => return result,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_set_option(handle: i64, which: i32, value: i32) -> i32 {
    let (on, dual) = match find(handle) {
        Ok(found) => found,
        Err(code) => return code,
    };
    status(match which {
        OPTION_LINGER => sys::set_linger(on.fd, (value >= 0).then_some(value)),
        OPTION_TRAFFIC_CLASS => set_traffic_class(on.fd, dual, value),
        OPTION_SEND_BUFFER | OPTION_RECEIVE_BUFFER if cfg!(target_os = "macos") => {
            let (level, name) = option(which);
            set_buffer_size(value, |size| sys::set_option(on.fd, level, name, size))
        }
        _ => {
            let (level, name) = option(which);
            sys::set_option(on.fd, level, name, value)
        }
    })
}

/// The option's value: a boolean one is 0 or 1.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_net_get_option(handle: i64, which: i32) -> i64 {
    let (on, dual) = match find(handle) {
        Ok(found) => found,
        Err(code) => return OPTION_FAILED + i64::from(code),
    };
    let read = |(level, name)| sys::option(on.fd, level, name);
    let value = match which {
        OPTION_LINGER => sys::linger(on.fd).map(|linger| linger.unwrap_or(-1)),
        OPTION_TRAFFIC_CLASS if dual => read((libc::IPPROTO_IPV6, libc::IPV6_TCLASS)),
        OPTION_TRAFFIC_CLASS => read(option(which)),
        // Linux reports twice the size.
        OPTION_SEND_BUFFER | OPTION_RECEIVE_BUFFER => {
            let counted = if cfg!(target_os = "linux") { 2 } else { 1 };
            read(option(which)).map(|size| size / counted)
        }
        _ => read(option(which)).map(|value| i32::from(value != 0)),
    };
    value.map_or_else(|error| OPTION_FAILED + i64::from(failed(error)), i64::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The library compares Linux's numbers, so macOS's are given as those.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failure_is_given_by_the_number_java_knows() {
        use crate::platform::{MACOS_ERRNOS, test_errnos};

        test_errnos::PAIRS.set(&MACOS_ERRNOS);
        // ECONNRESET, ETIMEDOUT, ECONNREFUSED and EHOSTUNREACH of macOS.
        for (host, java) in [(54, 104), (60, 110), (61, 111), (65, 113)] {
            assert_eq!(failed(host), -java);
            assert_eq!(code(Failure::Os(host)), -java);
        }
        test_errnos::PAIRS.set(&[]);
    }

    #[test]
    fn a_buffer_size_over_the_limit_is_halved_until_it_is_taken() {
        let mut asked = Vec::new();
        let set = set_buffer_size(1000, |size| {
            asked.push(size);
            if size > 300 {
                Err(libc::ENOBUFS)
            } else {
                Ok(())
            }
        });
        assert_eq!((set, asked), (Ok(()), vec![1000, 500, 250]));
        assert_eq!(
            set_buffer_size(4, |_| Err(libc::ENOBUFS)),
            Err(libc::ENOBUFS)
        );
        assert_eq!(set_buffer_size(4, |_| Err(libc::EPERM)), Err(libc::EPERM));
        let mut calls = 0;
        assert_eq!(
            set_buffer_size(i32::MAX, |_| {
                calls += 1;
                Err(libc::ENOBUFS)
            }),
            Err(libc::ENOBUFS)
        );
        assert_eq!(calls, 31);
    }
}
