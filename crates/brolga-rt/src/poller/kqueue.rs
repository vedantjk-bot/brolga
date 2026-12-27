//! `kqueue`, for macOS. A socket has a read filter and a write filter, each added when an
//! operation first waits in its direction, with `EV_CLEAR`, so that it reports a change once.
//!
//! The end of a stream and a failed connection come as an event of the filter, with `EV_EOF`, and
//! the retried call says which it was. Closing a descriptor removes its filters.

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

pub(crate) struct Kqueue {
    queue: OwnedFd,
}

impl Kqueue {
    fn change(&self, fd: RawFd, filter: i16, flags: u16, token: u64) -> Result<(), Errno> {
        // SAFETY: All zeroes is a `kevent`.
        let mut change: libc::kevent = unsafe { mem::zeroed() };
        change.ident = usize::try_from(fd).expect("an open descriptor is not negative");
        change.filter = filter;
        change.flags = flags;
        // The token is carried as the number of a pointer that nothing follows.
        change.udata =
            ptr::without_provenance_mut(usize::try_from(token).expect("macOS has 64-bit pointers"));
        // SAFETY: One live change, and no room for events.
        let changed = unsafe {
            libc::kevent(
                self.queue.as_raw_fd(),
                &change,
                1,
                ptr::null_mut(),
                0,
                ptr::null(),
            )
        };
        if changed < 0 {
            return Err(sys::errno());
        }
        Ok(())
    }
}

impl Watcher for Kqueue {
    fn new() -> Result<Self, Errno> {
        // SAFETY: `kqueue` has no preconditions.
        let fd = unsafe { libc::kqueue() };
        if fd < 0 {
            return Err(sys::errno());
        }
        // SAFETY: The descriptor is new and nothing else owns it.
        let queue = unsafe { OwnedFd::from_raw_fd(fd) };
        sys::close_on_exec(queue.as_raw_fd())?;
        Ok(Self {
            queue: sys::above_standard(queue)?,
        })
    }

    fn fd(&self) -> RawFd {
        self.queue.as_raw_fd()
    }

    fn watch(&mut self, fd: RawFd, direction: Direction, token: u64) -> Result<Directions, Errno> {
        let filter = match direction {
            Direction::In => libc::EVFILT_READ,
            Direction::Out => libc::EVFILT_WRITE,
        };
        self.change(fd, filter, libc::EV_ADD | libc::EV_CLEAR, token)?;
        Ok(Directions {
            input: direction == Direction::In,
            output: direction == Direction::Out,
        })
    }

    fn watch_helpers(&mut self, fd: RawFd) -> Result<(), Errno> {
        self.change(fd, libc::EVFILT_READ, libc::EV_ADD, HELPERS)
    }

    fn unwatch(&mut self, fd: RawFd, directions: Directions) {
        for (watched, filter) in [
            (directions.input, libc::EVFILT_READ),
            (directions.output, libc::EVFILT_WRITE),
        ] {
            if watched {
                self.change(fd, filter, libc::EV_DELETE, 0)
                    .expect("a watched descriptor is open");
            }
        }
    }

    fn take(&mut self, news: &mut dyn FnMut(u64, Directions)) {
        // SAFETY: All zeroes is a `kevent`.
        let mut ready: [libc::kevent; 64] = unsafe { mem::zeroed() };
        let now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: No changes, and the array holds as many entries as it is said to.
        let count = unsafe {
            libc::kevent(
                self.queue.as_raw_fd(),
                ptr::null(),
                0,
                ready.as_mut_ptr(),
                i32::try_from(ready.len()).expect("a short array"),
                &now,
            )
        };
        let count = taken(count, || std::io::Error::last_os_error().raw_os_error());
        for event in &ready[..count] {
            news(
                u64::try_from(event.udata.addr()).expect("a pointer has at most 64 bits"),
                Directions {
                    input: event.filter == libc::EVFILT_READ,
                    output: event.filter == libc::EVFILT_WRITE,
                },
            );
        }
    }
}
