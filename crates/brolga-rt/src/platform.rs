//! Operating-system calls whose contracts differ between Linux and macOS.

use std::ffi::{CStr, c_char, c_void};

#[cfg(target_os = "linux")]
pub(crate) unsafe fn errno_location() -> *mut libc::c_int {
    // SAFETY: libc supplies this thread's errno slot.
    unsafe { libc::__errno_location() }
}

#[cfg(target_os = "macos")]
pub(crate) unsafe fn errno_location() -> *mut libc::c_int {
    // SAFETY: libc supplies this thread's errno slot.
    unsafe { libc::__error() }
}

#[cfg(target_os = "linux")]
pub(crate) unsafe fn random_bytes(buf: *mut c_void, len: usize) -> isize {
    // SAFETY: The caller supplies `len` writable bytes.
    unsafe { libc::getrandom(buf, len, 0) }
}

#[cfg(target_os = "macos")]
pub(crate) unsafe fn random_bytes(buf: *mut c_void, len: usize) -> isize {
    // `getentropy` accepts no more than 256 bytes per call.
    let part = len.min(256);
    // SAFETY: The caller supplies `len` writable bytes, including `part`.
    if unsafe { libc::getentropy(buf, part) } == 0 {
        part as isize
    } else {
        -1
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn is_main_thread() -> bool {
    // SAFETY: Neither call has preconditions.
    unsafe { libc::gettid() == libc::getpid() }
}

#[cfg(target_os = "macos")]
pub(crate) fn is_main_thread() -> bool {
    // SAFETY: This call has no preconditions.
    unsafe { libc::pthread_main_np() != 0 }
}

#[cfg(target_os = "macos")]
pub(crate) fn thread_stack_low(_main_thread: bool) -> usize {
    // SAFETY: The two calls query the current thread's stack mapping.
    unsafe {
        let thread = libc::pthread_self();
        let high = libc::pthread_get_stackaddr_np(thread).addr();
        let size = libc::pthread_get_stacksize_np(thread);
        assert!(high >= size, "the thread stack has a valid address range");
        high - size
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn is_privileged() -> bool {
    // SAFETY: getauxval reads the kernel-provided auxiliary vector.
    unsafe { libc::getauxval(libc::AT_SECURE) != 0 }
}

#[cfg(target_os = "macos")]
pub(crate) fn is_privileged() -> bool {
    // execve clears the issetugid flag even when the new program keeps a raised effective id.
    // SAFETY: These calls inspect the current process and have no preconditions.
    let (flag, real_user, effective_user, real_group, effective_group) = unsafe {
        (
            libc::issetugid() != 0,
            libc::getuid(),
            libc::geteuid(),
            libc::getgid(),
            libc::getegid(),
        )
    };
    privileged_credentials(flag, real_user, effective_user, real_group, effective_group)
}

#[cfg(any(target_os = "macos", test))]
fn privileged_credentials(
    flag: bool,
    real_user: libc::uid_t,
    effective_user: libc::uid_t,
    real_group: libc::gid_t,
    effective_group: libc::gid_t,
) -> bool {
    flag || real_user != effective_user || real_group != effective_group
}

#[cfg(target_os = "linux")]
pub(crate) fn available_processors() -> u64 {
    // SAFETY: A zeroed cpu_set_t is valid; sched_getaffinity fills it on success.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: set is writable for its entire size.
    let read = unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) };
    let count = if read == 0 {
        // SAFETY: The call above filled set.
        i64::from(unsafe { libc::CPU_COUNT(&set) })
    } else {
        // The mask does not fit in a cpu_set_t on a machine with more than 1024 processors.
        // SAFETY: sysconf has no pointer argument.
        unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }
    };
    u64::try_from(count).unwrap_or(1)
}

#[cfg(target_os = "macos")]
pub(crate) fn available_processors() -> u64 {
    // SAFETY: sysconf has no pointer argument.
    let count = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    u64::try_from(count).expect("macOS reports a positive online processor count")
}

#[cfg(target_os = "linux")]
pub(crate) const TASK_MAP_FLAGS: libc::c_int = libc::MAP_NORESERVE | libc::MAP_STACK;
#[cfg(target_os = "macos")]
pub(crate) const TASK_MAP_FLAGS: libc::c_int = libc::MAP_NORESERVE;

#[cfg(target_os = "linux")]
pub(crate) const EMPTY_PATH: libc::c_int = libc::AT_EMPTY_PATH;
/// macOS has no such flag. [`crate::fs`] reads this one itself, and no call gets it.
#[cfg(target_os = "macos")]
pub(crate) const EMPTY_PATH: libc::c_int = 1 << 30;

#[cfg(target_os = "linux")]
pub(crate) const OPEN_PATH_FLAGS: libc::c_int = libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC;
#[cfg(target_os = "macos")]
pub(crate) const OPEN_PATH_FLAGS: libc::c_int =
    libc::O_SYMLINK | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY;

#[cfg(target_os = "linux")]
pub(crate) const OPEN_FOLDER_FLAGS: libc::c_int =
    libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC;
#[cfg(target_os = "macos")]
pub(crate) const OPEN_FOLDER_FLAGS: libc::c_int = libc::O_SEARCH | libc::O_CLOEXEC;

/// The version of macOS, such as `27.2`. `uname` has the kernel's.
#[cfg(target_os = "macos")]
pub(crate) fn product_version() -> Option<Vec<u8>> {
    let mut version = vec![0_u8; 64];
    let mut len = version.len();
    // SAFETY: The name is a C string, and `version` has room for the `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.osproductversion".as_ptr(),
            version.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    let end = version.iter().position(|&b| b == 0)?;
    version.truncate(end);
    (rc == 0 && end > 0).then_some(version)
}

/// The largest buffer a socket may have.
#[cfg(target_os = "macos")]
pub(crate) fn largest_socket_buffer() -> Option<i32> {
    let mut largest = 0_i32;
    let mut len = size_of::<i32>();
    // SAFETY: The name is a C string, and `largest` has room for the `len` bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.ipc.maxsockbuf".as_ptr(),
            (&raw mut largest).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == size_of::<i32>()).then_some(largest)
}

/// The user's own folder for temporary files, with a slash at its end. `TMPDIR` does not count.
#[cfg(target_os = "macos")]
pub(crate) fn temporary_folder() -> Option<Vec<u8>> {
    let mut folder = vec![0_u8; libc::PATH_MAX as usize];
    // SAFETY: `folder` has room for that many bytes.
    let len = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            folder.as_mut_ptr().cast(),
            folder.len(),
        )
    };
    // The length counts the NUL.
    if len < 2 || len > folder.len() {
        return None;
    }
    folder.truncate(len - 1);
    Some(folder)
}

/// The free blocks a user may fill on the file system of `path`, and a block's size. None when the
/// call fails, with `errno` set.
#[cfg(target_os = "linux")]
#[inline(always)]
pub(crate) fn available_blocks(path: &CStr) -> Option<(u64, u64)> {
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is a C string and `stat` points to writable storage.
    if unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) } < 0 {
        return None;
    }
    // SAFETY: `statvfs` succeeded and initialized the structure.
    let stat = unsafe { stat.assume_init() };
    Some((stat.f_bavail, stat.f_frsize))
}

/// The macOS form. `statvfs` counts blocks in 32 bits there, too few for a large volume.
#[cfg(target_os = "macos")]
pub(crate) fn available_blocks(path: &CStr) -> Option<(u64, u64)> {
    let mut stat = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `path` is a C string and `stat` points to writable storage.
    if unsafe { libc::statfs(path.as_ptr(), stat.as_mut_ptr()) } < 0 {
        return None;
    }
    // SAFETY: `statfs` succeeded and initialized the structure.
    let stat = unsafe { stat.assume_init() };
    Some((stat.f_bavail, u64::from(stat.f_bsize)))
}

/// Reads the text of the symbolic link that `fd` holds open with [`OPEN_PATH_FLAGS`].
///
/// # Safety
/// `buf` must have room for `len` bytes.
#[cfg(target_os = "linux")]
#[inline(always)]
pub(crate) unsafe fn read_open_link(fd: libc::c_int, buf: *mut c_char, len: usize) -> isize {
    // SAFETY: The empty path names the descriptor's own link. The caller supplies `len` bytes.
    unsafe { libc::readlinkat(fd, c"".as_ptr(), buf, len) }
}

/// The macOS form, where an empty path names nothing.
///
/// # Safety
/// `buf` must have room for `len` bytes.
#[cfg(target_os = "macos")]
pub(crate) unsafe fn read_open_link(fd: libc::c_int, buf: *mut c_char, len: usize) -> isize {
    // SAFETY: The caller supplies `len` writable bytes.
    unsafe { libc::freadlink(fd, buf, len) as isize }
}

/// The error numbers that `brolga.internal.NativeFiles` declares. They are Linux's.
mod java {
    pub(super) const ENOENT: i32 = 2;
    pub(super) const EACCES: i32 = 13;
    pub(super) const EEXIST: i32 = 17;
    pub(super) const EXDEV: i32 = 18;
    pub(super) const ENOTDIR: i32 = 20;
    pub(super) const EISDIR: i32 = 21;
    pub(super) const EINVAL: i32 = 22;
    pub(super) const ENOTEMPTY: i32 = 39;
    pub(super) const ELOOP: i32 = 40;
    pub(super) const EILSEQ: i32 = 84;
    #[cfg(any(target_os = "macos", test))]
    pub(super) const EADDRNOTAVAIL: i32 = 99;
    #[cfg(any(target_os = "macos", test))]
    pub(super) const ECONNRESET: i32 = 104;
    #[cfg(any(target_os = "macos", test))]
    pub(super) const ETIMEDOUT: i32 = 110;
    #[cfg(any(target_os = "macos", test))]
    pub(super) const ECONNREFUSED: i32 = 111;
    #[cfg(any(target_os = "macos", test))]
    pub(super) const EHOSTUNREACH: i32 = 113;
}

// These numbers are the same on every system, so they need no translation.
const _: () = assert!(
    libc::ENOENT == java::ENOENT
        && libc::EACCES == java::EACCES
        && libc::EEXIST == java::EEXIST
        && libc::EXDEV == java::EXDEV
        && libc::ENOTDIR == java::ENOTDIR
        && libc::EISDIR == java::EISDIR
        && libc::EINVAL == java::EINVAL
);
#[cfg(target_os = "linux")]
const _: () = assert!(
    libc::ENOTEMPTY == java::ENOTEMPTY
        && libc::ELOOP == java::ELOOP
        && libc::EILSEQ == java::EILSEQ
);

/// macOS's numbers for the three errors that differ, each with Java's (`errno.h`).
#[cfg(any(target_os = "macos", test))]
pub(crate) const MACOS_ERRNOS: [(i32, i32); 8] = [
    (66, java::ENOTEMPTY),
    (62, java::ELOOP),
    (92, java::EILSEQ),
    (54, java::ECONNRESET),
    (60, java::ETIMEDOUT),
    (61, java::ECONNREFUSED),
    (65, java::EHOSTUNREACH),
    (49, java::EADDRNOTAVAIL),
];
#[cfg(target_os = "macos")]
const _: () = assert!(
    libc::ENOTEMPTY == MACOS_ERRNOS[0].0
        && libc::ELOOP == MACOS_ERRNOS[1].0
        && libc::EILSEQ == MACOS_ERRNOS[2].0
        && libc::ECONNRESET == MACOS_ERRNOS[3].0
        && libc::ETIMEDOUT == MACOS_ERRNOS[4].0
        && libc::ECONNREFUSED == MACOS_ERRNOS[5].0
        && libc::EHOSTUNREACH == MACOS_ERRNOS[6].0
        && libc::EADDRNOTAVAIL == MACOS_ERRNOS[7].0
);

/// Turns the system's error number into the one Java code knows, and back again.
#[cfg(all(target_os = "linux", not(test)))]
#[inline]
pub(crate) fn translate_errno(errno: i32) -> i32 {
    errno
}

/// The pairs that a test thread gives Linux, so that it has numbers to translate as macOS does.
#[cfg(all(target_os = "linux", test))]
pub(crate) mod test_errnos {
    thread_local! {
        pub(crate) static PAIRS: std::cell::Cell<&'static [(i32, i32)]> =
            const { std::cell::Cell::new(&[]) };
    }
}

#[cfg(all(target_os = "linux", test))]
pub(crate) fn translate_errno(errno: i32) -> i32 {
    swap_errno(errno, test_errnos::PAIRS.get())
}

#[cfg(target_os = "macos")]
pub(crate) fn translate_errno(errno: i32) -> i32 {
    swap_errno(errno, &MACOS_ERRNOS)
}

/// Exchanges the two numbers of a pair. A number in no pair stays. Exchanging keeps every number
/// distinct, so a system error that uses one of Java's numbers still has its own message.
#[cfg(any(target_os = "macos", test))]
fn swap_errno(errno: i32, pairs: &[(i32, i32)]) -> i32 {
    for &(host, java) in pairs {
        if errno == host {
            return java;
        }
        if errno == java {
            return host;
        }
    }
    errno
}

/// `unlink(2)`, which never removes a folder.
///
/// # Safety
/// `path` must be a C string.
#[cfg(target_os = "linux")]
#[inline]
pub(crate) unsafe fn unlink(path: *const c_char) -> libc::c_int {
    // SAFETY: The caller supplies a C string.
    unsafe { libc::unlink(path) }
}

/// `unlinkat(2)`, which removes a folder only with `AT_REMOVEDIR`.
///
/// # Safety
/// `name` must be a C string.
#[cfg(target_os = "linux")]
#[inline]
pub(crate) unsafe fn unlinkat(
    dirfd: libc::c_int,
    name: *const c_char,
    flags: libc::c_int,
) -> libc::c_int {
    // SAFETY: The caller supplies a C string.
    unsafe { libc::unlinkat(dirfd, name, flags) }
}

/// `unlink(2)`, which never removes a folder.
///
/// # Safety
/// `path` must be a C string.
#[cfg(target_os = "macos")]
pub(crate) unsafe fn unlink(path: *const c_char) -> libc::c_int {
    // SAFETY: The caller supplies a C string.
    unsafe { unlink_unless_folder(libc::AT_FDCWD, path) }
}

/// `unlinkat(2)`, which removes a folder only with `AT_REMOVEDIR`.
///
/// # Safety
/// `name` must be a C string.
#[cfg(target_os = "macos")]
pub(crate) unsafe fn unlinkat(
    dirfd: libc::c_int,
    name: *const c_char,
    flags: libc::c_int,
) -> libc::c_int {
    // SAFETY: The caller supplies a C string.
    unsafe {
        if flags & libc::AT_REMOVEDIR != 0 {
            libc::unlinkat(dirfd, name, flags)
        } else {
            unlink_unless_folder(dirfd, name)
        }
    }
}

/// Unlinks `name` when it is not a folder, and otherwise fails with `EISDIR` as Linux does, so
/// that `File.delete` goes on to `rmdir`.
///
/// unlink(2) permits a super-user to unlink a folder. XNU refuses that with `EPERM` for every
/// user (`vn_authorize_unlink`), and this does not rely on the refusal.
///
/// # Safety
/// `name` must be a C string.
#[cfg(any(target_os = "macos", test))]
unsafe fn unlink_unless_folder(dirfd: libc::c_int, name: *const c_char) -> libc::c_int {
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    let flags = libc::AT_SYMLINK_NOFOLLOW;
    // SAFETY: The caller supplies a C string, and `st` is writable.
    if unsafe { libc::fstatat(dirfd, name, st.as_mut_ptr(), flags) } != 0 {
        return -1;
    }
    // SAFETY: `fstatat` filled `st`.
    if unsafe { st.assume_init() }.st_mode & libc::S_IFMT == libc::S_IFDIR {
        // SAFETY: The slot belongs to this thread.
        unsafe { *errno_location() = libc::EISDIR };
        return -1;
    }
    // SAFETY: The caller supplies a C string.
    unsafe { libc::unlinkat(dirfd, name, 0) }
}

/// A directory stream on the folder that `fd` holds open, whatever its path names now. Returns
/// null with `errno` set. `proc_path` is `/proc/self/fd/<fd>`, by which Linux reaches it.
#[cfg(target_os = "linux")]
#[inline]
pub(crate) fn open_held_directory(proc_path: &CStr, _fd: libc::c_int) -> *mut libc::DIR {
    // SAFETY: `proc_path` is a C string.
    unsafe { libc::opendir(proc_path.as_ptr()) }
}

#[cfg(target_os = "macos")]
pub(crate) fn open_held_directory(_proc_path: &CStr, fd: libc::c_int) -> *mut libc::DIR {
    duplicate_directory_stream(fd)
}

/// A directory stream over a duplicate of `fd`, which must be open for reading. Returns null with
/// `errno` set. The duplicate shares the position of `fd`, so it is rewound first.
///
/// macOS has no path to a descriptor. `openat(fd, ".")` looks the folder up again, which needs
/// search permission as well as read permission. A descriptor opened with `O_SEARCH` cannot be
/// listed, because `getdirentries` answers `EBADF` for one not open for reading (XNU
/// `vfs_syscalls.c`).
#[cfg(any(target_os = "macos", test))]
pub(crate) fn duplicate_directory_stream(fd: libc::c_int) -> *mut libc::DIR {
    // SAFETY: `fcntl` reads no memory.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, libc::STDERR_FILENO + 1) };
    if copy < 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: `lseek` reads no memory.
    if unsafe { libc::lseek(copy, 0, libc::SEEK_SET) } == 0 {
        // SAFETY: `copy` is open and owned here. `fdopendir` takes it only when it succeeds.
        let dir = unsafe { libc::fdopendir(copy) };
        if !dir.is_null() {
            return dir;
        }
    }
    // SAFETY: The slot belongs to this thread, and nothing uses `copy` after it is closed.
    unsafe {
        let failure = *errno_location();
        libc::close(copy);
        *errno_location() = failure;
    }
    std::ptr::null_mut()
}

/// Reads the text of the link that `fd` holds into `target`. Returns its length, or -1 with
/// `errno` set.
#[cfg(target_os = "linux")]
#[inline]
pub(crate) fn read_held_link(fd: libc::c_int, target: &mut Vec<u8>) -> isize {
    // SAFETY: `target` holds `target.len()` writable bytes.
    unsafe { read_open_link(fd, target.as_mut_ptr().cast(), target.len()) }
}

#[cfg(target_os = "macos")]
pub(crate) fn read_held_link(fd: libc::c_int, target: &mut Vec<u8>) -> isize {
    let length = read_whole_link(target, |room| {
        // SAFETY: `room` holds `room.len()` writable bytes.
        unsafe { read_open_link(fd, room.as_mut_ptr().cast(), room.len()) }
    });
    // SAFETY: A zeroed `stat` is a valid value for `fstat` to overwrite.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: `stat` is writable.
    if length >= 0 && unsafe { libc::fstat(fd, &mut stat) } < 0 {
        return -1;
    }
    uncut_link(length, stat.st_size)
}

/// `length`, unless it is shorter than the `size` that the file system gives for the link's text.
/// Apple's NFS client cuts a text to 1023 bytes without an error, and a move would then remove the
/// only link that has all of it.
#[cfg(any(target_os = "macos", test))]
fn uncut_link(length: isize, size: i64) -> isize {
    if length >= 0 && (length as i64) < size {
        // SAFETY: The slot belongs to this thread.
        unsafe { *errno_location() = libc::ENAMETOOLONG };
        return -1;
    }
    length
}

/// The most room that [`read_whole_link`] makes.
#[cfg(any(target_os = "macos", test))]
const LINK_TEXT_LIMIT: usize = 1 << 20;

/// Calls `read` until the link's whole text is at the start of `target`, and returns what it
/// returned. `freadlink` cuts a text that does not fit without saying so, so a read that fills
/// `target` is repeated with twice the room.
#[cfg(any(target_os = "macos", test))]
fn read_whole_link(target: &mut Vec<u8>, mut read: impl FnMut(&mut [u8]) -> isize) -> isize {
    loop {
        let result = read(target);
        let Ok(length) = usize::try_from(result) else {
            return result;
        };
        if length < target.len() {
            return result;
        }
        if target.len() >= LINK_TEXT_LIMIT {
            // SAFETY: The slot belongs to this thread.
            unsafe { *errno_location() = libc::ENAMETOOLONG };
            return -1;
        }
        target.resize(target.len() * 2, 0);
    }
}

/// Runs `exclusive`, a rename that fails rather than replaces. When it fails with `unsupported`,
/// the answer of a file system that cannot refuse to replace, runs `plain`.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn rename_or_replace(
    exclusive: impl FnOnce() -> libc::c_int,
    plain: impl FnOnce() -> libc::c_int,
    unsupported: libc::c_int,
) -> libc::c_int {
    let result = exclusive();
    // SAFETY: The slot belongs to this thread.
    if result != 0 && unsafe { *errno_location() } == unsupported {
        return plain();
    }
    result
}

/// The soft limit for open files that a JVM would set when it starts with the limits `soft` and
/// `hard`, or `None` when it would leave `soft`.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) fn new_open_file_limit(soft: libc::rlim_t, hard: libc::rlim_t) -> Option<libc::rlim_t> {
    (hard > soft).then_some(hard)
}

/// As above. On macOS the JVM stops at 1048576, and lowers a soft limit that was higher. Apple's
/// setrlimit(2) asks for at most `OPEN_MAX`, 10240, but the system accepts more.
#[cfg(all(target_os = "macos", not(miri)))]
pub(crate) fn new_open_file_limit(soft: libc::rlim_t, hard: libc::rlim_t) -> Option<libc::rlim_t> {
    const MOST: libc::rlim_t = 1 << 20;
    let limit = hard.min(MOST);
    (limit != soft).then_some(limit)
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use super::{
        MACOS_ERRNOS, errno_location, java, privileged_credentials, read_whole_link,
        rename_or_replace, swap_errno, uncut_link, unlink_unless_folder,
    };

    #[test]
    fn a_macos_error_number_becomes_javas_and_back() {
        assert_eq!(
            MACOS_ERRNOS.map(|(_, java)| java),
            [
                java::ENOTEMPTY,
                java::ELOOP,
                java::EILSEQ,
                java::ECONNRESET,
                java::ETIMEDOUT,
                java::ECONNREFUSED,
                java::EHOSTUNREACH,
                java::EADDRNOTAVAIL
            ]
        );
        for (host, java) in MACOS_ERRNOS {
            assert_eq!(swap_errno(host, &MACOS_ERRNOS), java);
            assert_eq!(swap_errno(java, &MACOS_ERRNOS), host);
        }
        assert_eq!(swap_errno(java::ENOENT, &MACOS_ERRNOS), java::ENOENT);
        assert_eq!(swap_errno(0, &MACOS_ERRNOS), 0);
    }

    #[test]
    fn translating_keeps_every_error_number_distinct() {
        let mut translated: Vec<i32> = (0..200).map(|n| swap_errno(n, &MACOS_ERRNOS)).collect();
        translated.sort_unstable();
        assert_eq!(translated, (0..200).collect::<Vec<_>>());
    }

    #[test]
    fn native_sockets_declares_the_numbers_the_runtime_translates_to() {
        let source = include_str!("../../../jstdlib/brolga/internal/NativeSockets.java");
        for (name, number) in [
            ("EINVAL", java::EINVAL),
            ("EADDRNOTAVAIL", java::EADDRNOTAVAIL),
            ("ECONNRESET", java::ECONNRESET),
            ("ETIMEDOUT", java::ETIMEDOUT),
            ("ECONNREFUSED", java::ECONNREFUSED),
            ("EHOSTUNREACH", java::EHOSTUNREACH),
        ] {
            let declaration = format!("static final int {name} = {number};");
            assert!(source.contains(&declaration), "{declaration}");
        }
    }

    #[test]
    fn native_files_declares_the_numbers_the_runtime_translates_to() {
        let source = include_str!("../../../jstdlib/brolga/internal/NativeFiles.java");
        for (name, number) in [
            ("ENOENT", java::ENOENT),
            ("EACCES", java::EACCES),
            ("EEXIST", java::EEXIST),
            ("EXDEV", java::EXDEV),
            ("ENOTDIR", java::ENOTDIR),
            ("EISDIR", java::EISDIR),
            ("EINVAL", java::EINVAL),
            ("ENOTEMPTY", java::ENOTEMPTY),
            ("ELOOP", java::ELOOP),
            ("EILSEQ", java::EILSEQ),
        ] {
            let declaration = format!("static final int {name} = {number};");
            assert!(source.contains(&declaration), "{declaration}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri has no fstatat")]
    fn a_folder_is_never_unlinked() {
        // What `unlink_unless_folder` does with `path`, with the error number it leaves.
        let unlinked = |path: &Path| {
            let path = CString::new(path.as_os_str().as_bytes()).expect("a test path has no NUL");
            // SAFETY: `path` is a C string.
            if unsafe { unlink_unless_folder(libc::AT_FDCWD, path.as_ptr()) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error()
                    .raw_os_error()
                    .expect("a failed call sets errno"))
            }
        };
        let root = std::env::temp_dir().join(format!("brolga-unlink-{}", std::process::id()));
        std::fs::create_dir(&root).expect("a new folder");
        let folder = root.join("folder");
        std::fs::create_dir(&folder).expect("a new folder");
        std::fs::write(folder.join("inside"), "data").expect("a new file");
        let link = root.join("link");
        std::os::unix::fs::symlink(&folder, &link).expect("a new link");

        assert_eq!(unlinked(&folder), Err(libc::EISDIR));
        // A trailing slash names what the link points to.
        assert_eq!(unlinked(&link.join("")), Err(libc::EISDIR));
        assert_eq!(unlinked(&root.join("missing")), Err(libc::ENOENT));
        assert_eq!(unlinked(&link), Ok(()));
        assert!(folder.join("inside").exists());
        assert_eq!(unlinked(&folder.join("inside")), Ok(()));
        std::fs::remove_dir(&folder).expect("the folder is empty");
        std::fs::remove_dir(&root).expect("the folder is empty");
    }

    #[test]
    fn flag_or_unequal_effective_ids_marks_a_process_privileged() {
        assert!(privileged_credentials(true, 501, 501, 20, 20));
        assert!(privileged_credentials(false, 501, 0, 20, 20));
        assert!(privileged_credentials(false, 501, 501, 20, 0));
        assert!(!privileged_credentials(false, 501, 501, 20, 20));
    }

    /// Reads `text` as `freadlink` does, and records the room of each call.
    fn cutting_read(text: &[u8], rooms: &mut Vec<usize>, target: &mut Vec<u8>) -> isize {
        read_whole_link(target, |room| {
            rooms.push(room.len());
            let length = text.len().min(room.len());
            room[..length].copy_from_slice(&text[..length]);
            length as isize
        })
    }

    #[test]
    fn a_link_text_that_fills_the_room_is_read_again() {
        for (text, expected_rooms) in [
            (&b"short"[..], vec![8]),
            (b"exactly8", vec![8, 16]),
            (b"a text that needs two more", vec![8, 16, 32]),
        ] {
            let mut rooms = Vec::new();
            let mut target = vec![0; 8];
            let length = cutting_read(text, &mut rooms, &mut target);
            assert_eq!(&target[..length as usize], text);
            assert_eq!(rooms, expected_rooms);
        }
    }

    #[test]
    fn a_link_text_with_no_end_is_refused() {
        let mut target = vec![0; 8];
        assert_eq!(read_whole_link(&mut target, |room| room.len() as isize), -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ENAMETOOLONG)
        );
    }

    #[test]
    fn a_link_text_shorter_than_its_size_is_refused() {
        assert_eq!(uncut_link(1023, 1023), 1023);
        // Some file systems give a link no size.
        assert_eq!(uncut_link(5, 0), 5);
        assert_eq!(uncut_link(1023, 1500), -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ENAMETOOLONG)
        );
    }

    #[test]
    fn a_plain_rename_runs_only_where_the_exclusive_one_is_unsupported() {
        for (failure, plain_runs) in [
            (None, false),
            (Some(libc::EEXIST), false),
            (Some(libc::ENOTSUP), true),
        ] {
            let mut ran = false;
            let result = rename_or_replace(
                || match failure {
                    None => 0,
                    Some(number) => {
                        // SAFETY: The slot belongs to this thread.
                        unsafe { *errno_location() = number };
                        -1
                    }
                },
                || {
                    ran = true;
                    0
                },
                libc::ENOTSUP,
            );
            assert_eq!(ran, plain_runs, "{failure:?}");
            assert_eq!(result == 0, failure.is_none() || plain_runs, "{failure:?}");
        }
    }
}
