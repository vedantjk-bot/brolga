//! Name lookups. None has a form that can be waited for, so a program that has other threads
//! gives each to a helper. The answer belongs to the helper until the task that asked, parked
//! meanwhile, takes it: nothing of the program's is written from another thread.

use std::{
    cell::RefCell,
    ffi::{CStr, CString},
    mem,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6},
    ptr,
    sync::{Arc, Mutex},
};

use super::{entries::payload, sys};
use crate::{
    gc::JrtObjectHeader,
    poller::{Job, Work, paths},
};

thread_local! {
    /// What the last call here found, until Java copies it. No task switches in between.
    static ANSWER: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A lookup's answer, or the `EAI` code it failed with.
type Found = Result<Vec<u8>, i32>;

/// The sign of the system's `EAI` codes: negative on Linux, positive on macOS.
const EAI_SIGN: i32 = libc::EAI_NONAME.signum();

/// An `EAI` code as Java code gets it, negative, so that it is no length.
fn negative(code: i32) -> i32 {
    -code.abs()
}

/// The system's code of [`negative`]'s, for a system whose codes have the sign `sign`.
fn system_code(code: i32, sign: i32) -> i32 {
    code.abs() * sign
}

/// Runs `lookup`, on a helper when other threads can run meanwhile, and keeps what it found for
/// [`jrt_names_answer`]. Returns its length, or the code.
fn ask(lookup: impl FnOnce() -> Found + Send + 'static) -> i32 {
    let found = match paths::registered() {
        None => Some(lookup()),
        Some(paths) => {
            let slot = Arc::new(Mutex::new(None));
            let theirs = Arc::clone(&slot);
            let work = Work(Box::new(move || {
                let found = lookup();
                *theirs.lock().expect("a helper does not panic") = Some(found);
            }));
            // A job that could not run leaves the slot empty.
            let _ = (paths.helper)(Job::Run(work));
            slot.lock().expect("a helper does not panic").take()
        }
    };
    match found.unwrap_or(Err(libc::EAI_SYSTEM)) {
        Ok(answer) => {
            let length = i32::try_from(answer.len()).expect("a short answer");
            ANSWER.set(answer);
            length
        }
        Err(code) => negative(code),
    }
}

/// The bytes of a Java `byte[]`, copied.
///
/// # Safety
///
/// `array` must be a live `byte[]`.
unsafe fn copy(array: *mut JrtObjectHeader) -> Vec<u8> {
    // SAFETY: The caller's.
    let (at, length) = unsafe { payload(array) };
    // SAFETY: The payload has the array's length.
    unsafe { std::slice::from_raw_parts(at.as_ptr(), length) }.to_vec()
}

/// Copies `bytes` to the front of a Java `byte[]` that holds at least as many.
///
/// # Safety
///
/// `array` must be a live `byte[]`.
unsafe fn fill(array: *mut JrtObjectHeader, bytes: &[u8]) {
    // SAFETY: The caller's.
    let (at, length) = unsafe { payload(array) };
    assert!(
        bytes.len() <= length,
        "the library gives room for the answer"
    );
    // SAFETY: The range lies in the payload.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), at.as_ptr(), bytes.len()) };
}

/// Every address of `name`, each as its length, its 4 or 16 bytes and its scope id in 4 bytes,
/// the highest first.
fn addresses(name: &CStr, ipv4_only: bool) -> Found {
    // SAFETY: All zeroes is an `addrinfo` that asks for nothing.
    let mut hints: libc::addrinfo = unsafe { mem::zeroed() };
    hints.ai_family = if ipv4_only {
        libc::AF_INET
    } else {
        libc::AF_UNSPEC
    };
    // One entry for each address, not one for each kind of socket.
    hints.ai_socktype = libc::SOCK_STREAM;
    let mut list = ptr::null_mut();
    // SAFETY: The name ends in a zero, and the other pointers are to live locals.
    let code = unsafe { libc::getaddrinfo(name.as_ptr(), ptr::null(), &hints, &mut list) };
    if code != 0 {
        return Err(code);
    }
    let mut found = Vec::new();
    let mut next = list;
    // SAFETY: The list is `getaddrinfo`'s until it is freed, and each entry's address has the
    // type of its family.
    unsafe {
        while let Some(entry) = next.as_ref() {
            match entry.ai_family {
                libc::AF_INET => {
                    let address = &*entry.ai_addr.cast::<libc::sockaddr_in>();
                    found.push(4);
                    found.extend_from_slice(&address.sin_addr.s_addr.to_ne_bytes());
                    found.extend_from_slice(&[0; 4]);
                }
                libc::AF_INET6 => {
                    let address = &*entry.ai_addr.cast::<libc::sockaddr_in6>();
                    found.push(16);
                    found.extend_from_slice(&address.sin6_addr.s6_addr);
                    found.extend_from_slice(&address.sin6_scope_id.to_be_bytes());
                }
                _ => {}
            }
            next = entry.ai_next;
        }
        libc::freeaddrinfo(list);
    }
    Ok(found)
}

/// The name of an address, when the resolver has one.
fn name(address: SocketAddr) -> Found {
    let raw = sys::RawAddress::new(address);
    let mut host = [0 as libc::c_char; libc::NI_MAXHOST as usize];
    // SAFETY: The address and the buffer are live and of the lengths given.
    let code = unsafe {
        libc::getnameinfo(
            raw.as_ptr(),
            raw.len(),
            host.as_mut_ptr(),
            libc::socklen_t::try_from(host.len()).expect("a short buffer"),
            ptr::null_mut(),
            0,
            libc::NI_NAMEREQD,
        )
    };
    if code != 0 {
        return Err(code);
    }
    // SAFETY: A successful call ends the name with a zero.
    Ok(unsafe { CStr::from_ptr(host.as_ptr()) }.to_bytes().to_vec())
}

/// Looks up the addresses of a name in UTF-8, which has no zero byte. Returns the length of the
/// answer, or a negative `EAI` code.
///
/// # Safety
///
/// `bytes` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_names_lookup(bytes: *mut JrtObjectHeader, ipv4_only: i32) -> i32 {
    // SAFETY: The caller's.
    let asked = CString::new(unsafe { copy(bytes) }).expect("the library refuses a zero");
    ask(move || addresses(&asked, ipv4_only != 0))
}

/// Looks up the name of an address of 4 or 16 bytes. Returns the length of the name, or a
/// negative `EAI` code.
///
/// # Safety
///
/// `bytes` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_names_reverse(bytes: *mut JrtObjectHeader, scope: i32) -> i32 {
    // SAFETY: The caller's.
    let octets = unsafe { copy(bytes) };
    let ip = match <[u8; 4]>::try_from(octets.as_slice()) {
        Ok(four) => IpAddr::V4(Ipv4Addr::from(four)),
        Err(_) => IpAddr::V6(Ipv6Addr::from(
            <[u8; 16]>::try_from(octets.as_slice()).expect("an address has 4 or 16 bytes"),
        )),
    };
    let address = match ip {
        IpAddr::V4(ip) => SocketAddr::from((ip, 0)),
        IpAddr::V6(ip) => SocketAddr::V6(SocketAddrV6::new(ip, 0, 0, scope.cast_unsigned())),
    };
    ask(move || name(address))
}

/// Copies what the last lookup found into an array of its length.
///
/// # Safety
///
/// `into` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_names_answer(into: *mut JrtObjectHeader) {
    let answer = ANSWER.take();
    // SAFETY: The caller's.
    unsafe { fill(into, &answer) };
}

/// Stores the machine's name into an array of at least 256 bytes and returns its length.
///
/// # Safety
///
/// `into` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_names_host(into: *mut JrtObjectHeader) -> i32 {
    let mut name = [0_u8; 256];
    // SAFETY: The buffer is live and of the length given.
    let failed = unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len()) };
    assert_eq!(failed, 0, "a host name fits in 256 bytes");
    let length = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len());
    // SAFETY: The caller's.
    unsafe { fill(into, &name[..length]) };
    i32::try_from(length).expect("at most 256")
}

/// Stores what an `EAI` code means into an array, as much as fits, and returns its length.
///
/// # Safety
///
/// `into` must be a live `byte[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_names_error(code: i32, into: *mut JrtObjectHeader) -> i32 {
    // SAFETY: `gai_strerror` returns a constant string for any code.
    let text =
        unsafe { CStr::from_ptr(libc::gai_strerror(system_code(code, EAI_SIGN))) }.to_bytes();
    // SAFETY: The caller's.
    let (_, room) = unsafe { payload(into) };
    let length = text.len().min(room);
    // SAFETY: The caller's.
    unsafe { fill(into, &text[..length]) };
    i32::try_from(length).expect("a short message")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_of_either_sign_crosses_as_negative_and_comes_back() {
        for (code, sign) in [(-2, -1), (8, 1)] {
            assert!(negative(code) < 0);
            assert_eq!(system_code(negative(code), sign), code);
        }
    }
}
