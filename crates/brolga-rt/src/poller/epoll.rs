//! `epoll`, for Linux. One registration covers both directions of a socket, edge-triggered.

use std::{
    mem,
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
    ptr,
};

use super::{
    Direction, Errno,
    ready::{Directions, HELPERS, Watcher, taken},
};
use crate::net::sys;

pub(crate) struct Epoll {
    epoll: OwnedFd,
}

impl Epoll {
    fn add(&self, fd: RawFd, events: i32, token: u64) -> Result<(), Errno> {
        let mut event = libc::epoll_event {
            events: events.cast_unsigned(),
            u64: token,
        };
        // SAFETY: The event is live for the call.
        let added =
            unsafe { libc::epoll_ctl(self.epoll.as_raw_fd(), libc::EPOLL_CTL_ADD, fd, &mut event) };
        if added < 0 {
            return Err(sys::errno());
        }
        Ok(())
    }
}

impl Watcher for Epoll {
    fn new() -> Result<Self, Errno> {
        // SAFETY: `epoll_create1` has no preconditions.
        let fd = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if fd < 0 {
            return Err(sys::errno());
        }
        // SAFETY: The descriptor is new and nothing else owns it.
        let epoll = sys::above_standard(unsafe { OwnedFd::from_raw_fd(fd) })?;
        Ok(Self { epoll })
    }

    fn fd(&self) -> RawFd {
        self.epoll.as_raw_fd()
    }

    fn watch(&mut self, fd: RawFd, _: Direction, token: u64) -> Result<Directions, Errno> {
        let events = libc::EPOLLIN | libc::EPOLLOUT | libc::EPOLLRDHUP | libc::EPOLLET;
        self.add(fd, events, token)?;
        Ok(Directions {
            input: true,
            output: true,
        })
    }

    fn watch_helpers(&mut self, fd: RawFd) -> Result<(), Errno> {
        self.add(fd, libc::EPOLLIN, HELPERS)
    }

    fn unwatch(&mut self, fd: RawFd, _: Directions) {
        // SAFETY: A deletion reads no event.
        let deleted = unsafe {
            libc::epoll_ctl(
                self.epoll.as_raw_fd(),
                libc::EPOLL_CTL_DEL,
                fd,
                ptr::null_mut(),
            )
        };
        assert_eq!(deleted, 0, "a watched descriptor is open");
    }

    fn take(&mut self, news: &mut dyn FnMut(u64, Directions)) {
        // SAFETY: All zeroes is an `epoll_event`.
        let mut ready: [libc::epoll_event; 64] = unsafe { mem::zeroed() };
        // SAFETY: The array holds as many entries as it is said to.
        let count = unsafe {
            libc::epoll_wait(
                self.epoll.as_raw_fd(),
                ready.as_mut_ptr(),
                i32::try_from(ready.len()).expect("a short array"),
                0,
            )
        };
        let count = taken(count, || std::io::Error::last_os_error().raw_os_error());
        for event in &ready[..count] {
            let got = event.events.cast_signed();
            let both = libc::EPOLLHUP | libc::EPOLLERR;
            news(
                event.u64,
                Directions {
                    input: got & (libc::EPOLLIN | libc::EPOLLRDHUP | both) != 0,
                    output: got & (libc::EPOLLOUT | both) != 0,
                },
            );
        }
    }
}
