//! TCP sockets, as `java.net` calls them.
//!
//! A socket is named by a handle that goes stale at its close, so a call that comes late finds
//! nothing, also once the system has given the descriptor's number to something else.
//!
//! In a program that can wait for I/O beside other threads ([`crate::poller::paths`]) sockets do
//! not block, and a call that has to wait parks its task in the poller. Elsewhere a call blocks,
//! as every other call of such a program does.
//!
//! A call returns a negated error number, or one of [`CLOSED`], [`TIMED_OUT`] and
//! [`INTERRUPTED`], when it fails. An address crosses as the 4 or 16 bytes of the Java array, a
//! port and a scope id.

mod blocking;
mod entries;
mod interfaces;
mod names;
pub(crate) mod sys;

pub use entries::*;
pub use interfaces::jrt_interface_scope;
pub use names::*;

/// The handle was closed, before the call or while it waited.
pub const CLOSED: i32 = -10_001;
/// The call's time passed.
pub const TIMED_OUT: i32 = -10_002;
/// The virtual thread was interrupted before the call could finish.
pub const INTERRUPTED: i32 = -10_003;

/// The socket options of [`jrt_net_set_option`] and [`jrt_net_get_option`].
pub const OPTION_REUSE_ADDRESS: i32 = 1;
pub const OPTION_NO_DELAY: i32 = 2;
pub const OPTION_KEEP_ALIVE: i32 = 3;
/// Seconds, or -1 for a close that does not wait.
pub const OPTION_LINGER: i32 = 4;
pub const OPTION_REUSE_PORT: i32 = 5;
pub const OPTION_OOB_INLINE: i32 = 6;
/// Linux reports twice the buffer size that was set, counting its own bookkeeping.
pub const OPTION_SEND_BUFFER: i32 = 7;
pub const OPTION_RECEIVE_BUFFER: i32 = 8;
pub const OPTION_TRAFFIC_CLASS: i32 = 9;
/// What [`jrt_net_get_option`] takes a failure's code from, which no option's value reaches.
pub const OPTION_FAILED: i64 = -1_000_000;
