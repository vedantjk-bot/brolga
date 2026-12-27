//! The calls of a program that cannot wait for I/O beside other threads. Nothing else is there to
//! run while one waits, nor to close its socket or interrupt it, so each blocks in the system.
//!
//! Such a program defers no stop signal: its handler ends the process inside the call.

use std::{
    os::fd::{OwnedFd, RawFd},
    time::{Duration, Instant},
};

use super::sys;
use crate::poller::{Errno, Output, Request, calls::Failure};

/// Waits until `fd` is ready for `events`, for at most what is left until `deadline`.
fn wait_until(fd: RawFd, events: i16, deadline: Instant) -> Result<(), Failure> {
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        // Rounded up, so the wait does not end early.
        let millis = i32::try_from(left.as_nanos().div_ceil(1_000_000)).unwrap_or(i32::MAX);
        let mut poll = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        // SAFETY: `poll` is one live entry.
        match unsafe { libc::poll(&mut poll, 1, millis) } {
            0 => return Err(Failure::TimedOut),
            1.. => return Ok(()),
            _ => match sys::errno() {
                libc::EINTR => {}
                error => return Err(Failure::Os(error)),
            },
        }
    }
}

/// Connects a blocking socket, which does not block for the connect when there is a `deadline`, and
/// blocks again after it.
fn connect(
    fd: RawFd,
    address: std::net::SocketAddr,
    deadline: Option<Instant>,
) -> Result<(), Failure> {
    if deadline.is_none() {
        return finish_connect(fd, address, deadline);
    }
    sys::set_nonblocking(fd, true).map_err(Failure::Os)?;
    let result = finish_connect(fd, address, deadline);
    sys::set_nonblocking(fd, false).map_err(Failure::Os)?;
    result
}

fn finish_connect(
    fd: RawFd,
    address: std::net::SocketAddr,
    deadline: Option<Instant>,
) -> Result<(), Failure> {
    match sys::connect(fd, address) {
        Err(libc::EINPROGRESS) => loop {
            match deadline {
                Some(deadline) => wait_until(fd, libc::POLLOUT, deadline)?,
                // A connect that a signal interrupted goes on.
                None => wait_until(fd, libc::POLLOUT, Instant::now() + Duration::from_secs(1))
                    .or_else(|failure| match failure {
                        Failure::TimedOut => Ok(()),
                        other => Err(other),
                    })?,
            }
            if let Some(result) = sys::connect_result(fd) {
                return result.map_err(Failure::Os);
            }
        },
        other => other.map_err(Failure::Os),
    }
}

pub(super) fn call(fd: RawFd, request: Request, timeout: u64) -> Result<Output<OwnedFd>, Failure> {
    let deadline = (timeout > 0).then(|| Instant::now() + Duration::from_millis(timeout));
    let wait = |events| match deadline {
        Some(deadline) => wait_until(fd, events, deadline),
        None => Ok(()),
    };
    let os = |error: Errno| Failure::Os(error);
    match request {
        Request::Accept => {
            let accept = || {
                sys::accept_loop(
                    || {
                        if deadline.is_some_and(|until| Instant::now() >= until) {
                            Err(Failure::TimedOut)
                        } else {
                            wait(libc::POLLIN)
                        }
                    },
                    || sys::accept(fd, false),
                    deadline.is_some(),
                    os,
                )
            };
            let result = if deadline.is_some() {
                sys::set_nonblocking(fd, true).map_err(os)?;
                let result = accept();
                sys::set_nonblocking(fd, false).map_err(os)?;
                result
            } else {
                accept()
            };
            let (new, peer) = result?;
            Ok(Output::Accepted(new, peer))
        }
        Request::Connect(address) => {
            connect(fd, address, deadline)?;
            Ok(Output::Done)
        }
        Request::Read(into) => {
            wait(libc::POLLIN)?;
            // SAFETY: The buffer is valid for its length.
            let count = unsafe { sys::receive(fd, into.as_ptr(), into.len()) }.map_err(os)?;
            Ok(Output::Count(count))
        }
        Request::Write(from) | Request::Urgent(from) => {
            let flags = if matches!(request, Request::Urgent(_)) {
                libc::MSG_OOB
            } else {
                0
            };
            // SAFETY: The buffer is valid for its length, and nothing else runs.
            let bytes = unsafe { from.bytes(0) };
            let mut sent = 0;
            while sent < bytes.len() {
                sent += sys::send(fd, &bytes[sent..], flags).map_err(os)?;
            }
            Ok(Output::Count(sent))
        }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use std::{
        net::{Ipv4Addr, TcpListener, TcpStream},
        os::fd::AsRawFd,
    };

    fn blocking(fd: RawFd) -> bool {
        // SAFETY: F_GETFL only reads the flags of this open descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert!(flags >= 0);
        flags & libc::O_NONBLOCK == 0
    }

    #[test]
    fn timed_accept_restores_the_listener_and_returns_a_blocking_connection() {
        let _lock = crate::gc::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let fd = listener.as_raw_fd();
        assert!(matches!(
            call(fd, Request::Accept, 2),
            Err(Failure::TimedOut)
        ));
        assert!(blocking(fd));
        let _peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let result = call(fd, Request::Accept, 1000).unwrap();
        let Output::Accepted(accepted, _) = result else {
            panic!("an accepted connection");
        };
        assert!(blocking(fd));
        assert!(blocking(accepted.as_raw_fd()));
    }
}
