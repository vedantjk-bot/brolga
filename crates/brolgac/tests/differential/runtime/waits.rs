//! A signal that lands between two steps of a wait, a write or the end of the program, and reads
//! and writes of descriptors that do not block. `wait_window.c` and `open_window.c` put a signal
//! where a test wants one, so no test depends on when a signal arrives.

use std::{
    fs,
    io::{BufRead, BufReader, PipeWriter, Read, Seek, Write},
    os::{
        fd::{AsFd, AsRawFd, OwnedFd},
        unix::net::UnixStream,
    },
    path::PathBuf,
    process::{Command, Output, Stdio},
    time::{Duration, Instant},
};

use tempfile::TempDir;

use super::{
    Log, ModalFixture, OpenWindow, Seen, Step, Waits, assert_same_lines, await_end_of_writers,
    build_library, follow_steps, make_fifo, signalled_process, signalled_process_over,
    sorted_lines,
};
use crate::{
    common::{Compiled, assert_same_output, dies_with_test, join_rethrowing, spawn_in_test},
    oracle,
    platform::{self, on_linux},
    terminal::{Screen, open_terminal},
    test_program::{self, TestProgram},
};

// The same, and the writes, with the waits of macOS.
#[path = "macos_waits.rs"]
mod macos;

const STOP_SIGNALS: [libc::c_int; 3] = [libc::SIGHUP, libc::SIGINT, libc::SIGTERM];

/// The wait-window fixture and `wait_window.c`.
struct WaitWindow {
    fixture: ModalFixture,
    _work: TempDir,
    shim: PathBuf,
}

impl WaitWindow {
    fn new() -> Self {
        Self::of("WaitWindow")
    }

    /// The shim with the fixture `class`.
    fn of(class: &'static str) -> Self {
        Self::with(class, Waits::Host)
    }

    fn on(waits: Waits) -> Self {
        Self::with("WaitWindow", waits)
    }

    fn with(class: &'static str, waits: Waits) -> Self {
        let work = TempDir::new().expect("scratch dir");
        let shim = build_library(work.path(), "wait_window", include_str!("../wait_window.c"));
        Self {
            fixture: ModalFixture::on(class, waits),
            _work: work,
            shim,
        }
    }

    /// The program compiled `how`, with the shim and `env`.
    fn command(
        &self,
        how: Compiled<'_>,
        mode: &str,
        setup: &[&str],
        env: &[(&str, &str)],
    ) -> Command {
        let mut cmd = self
            .fixture
            .command_with(&self.shim, Some(how), mode, setup);
        cmd.env("WAIT_WINDOW_LOG", "1").envs(env.iter().copied());
        cmd
    }

    /// Runs it with its input held open, and nothing sent to it, until it ends. Returns what the
    /// shim recorded, and the run with those lines taken out of its standard error.
    fn run(&self, how: Compiled<'_>, mode: &str, setup: &[&str], env: &[(&str, &str)]) -> WaitRun {
        let what = format!("{} {env:?}", self.fixture.what(how, mode));
        let cmd = self.command(how, mode, setup, env);
        let steps = [Step::Await("ready"), Step::AwaitEnd];
        let (stdout, mut output) =
            test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                follow_steps(output, input, signal, stop, &steps)
            });
        output.stdout = stdout;
        take_events(output)
    }

    /// What the JVM does when `signal` finds the program in the wait of `mode`.
    fn jvm(&self, mode: &str, signal: libc::c_int) -> Output {
        let mut cmd = self.fixture.command(None, mode, &[]);
        // Longer than the test waits, so only the signal can end it.
        cmd.env("SLEEP", "600000");
        let mut steps = vec![Step::Await("ready")];
        // Time to fill the pipe. A signal that comes sooner gives the same result.
        steps.extend((mode == "flood").then_some(Step::Settle));
        steps.extend([Step::Signal(signal), Step::AwaitEnd]);
        let mut output = signalled_process(cmd, &steps, &format!("WaitWindow {mode} on the JVM"));
        assert_eq!(
            output.status.code(),
            Some(128 + signal),
            "{mode}: {output:?}"
        );
        // How much of a flood a pipe holds depends on when the signal came.
        if mode == "flood" {
            assert!(output.stdout.starts_with(b"ready\n"), "{output:?}");
            output.stdout.clear();
        }
        output
    }
}

/// A run with the shim: what the shim recorded, and the run with the shim's lines taken out of
/// its standard error.
struct WaitRun {
    events: Vec<String>,
    /// Where the signals were blocked for the first wait, in a run that raised before it.
    site: Option<String>,
    output: Output,
}

fn take_events(mut output: Output) -> WaitRun {
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    let mut events = Vec::new();
    let mut site = None;
    let mut rest = String::new();
    for line in text.split_inclusive('\n') {
        if let Some(event) = line.strip_prefix("shim: ") {
            events.push(event.trim_end().to_owned());
        } else if let Some(at) = line.strip_prefix("shim-site: ") {
            site = Some(at.trim_end().to_owned());
        } else {
            rest.push_str(line);
        }
    }
    output.stderr = rest.into_bytes();
    WaitRun {
        events,
        site,
        output,
    }
}

/// The builds a signal is tried on: the JIT for `SIGTERM` alone, since it takes far longer.
fn builds(fixture: &ModalFixture, signal: libc::c_int) -> Vec<Compiled<'_>> {
    fixture.compiled(signal == libc::SIGTERM)
}

/// The report a compiled program prints when every thread waits, up to its line number.
const IDLE_REPORT: &str = "Deadlock: no runnable threads\n  \"main\" #1 waiting to join \"main\" \
                           #1\n      at WaitWindow.main(WaitWindow.java:";

/// Asserts that a run a signal ended during a wait matches the JVM's.
fn assert_wait_parity(mode: &str, what: &str, mut native: Output, jvm: &Output) {
    match mode {
        "flood" => {
            assert!(native.stdout.starts_with(b"ready\n"), "{what}: {native:?}");
            native.stdout.clear();
        }
        // Only the compiled program reports that every thread waits.
        "idle" => {
            let stderr = String::from_utf8_lossy(&native.stderr);
            let Some((_, rest)) = stderr
                .strip_prefix(IDLE_REPORT)
                .and_then(|line| line.split_once(")\n"))
            else {
                panic!("{what}: {stderr}");
            };
            native.stderr = rest.as_bytes().to_vec();
        }
        _ => {}
    }
    assert_same_lines(what, &native, jvm);
}

/// A signal that lands after the runtime's last look for one and before it waits ends the wait:
/// in a read, in a sleep, with every thread waiting for good, and in a write's wait for room.
/// The signals are blocked from the look until the wait itself unblocks them. A wait that sleeps
/// through the signal is one the shim has to end. A signal that lands just before they are
/// blocked is seen by the look, and the program does not wait at all.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_signal_just_before_a_wait_runs_the_hook() {
    signal_just_before_waits(
        &WaitWindow::new(),
        &[
            ("read", "wait fd 0 in"),
            ("sleep", "wait none timed"),
            ("idle", "wait none unlimited"),
            ("flood", "wait fd 1 out"),
        ],
    );
}

/// Each of `waits` is a mode of the program and the wait it blocks in.
fn signal_just_before_waits(program: &WaitWindow, waits: &[(&str, &str)]) {
    std::thread::scope(|scope| {
        let runs: Vec<_> = waits
            .iter()
            .map(|&(mode, wait)| {
                spawn_in_test(scope, move || {
                    for signal in STOP_SIGNALS {
                        let jvm = program.jvm(mode, signal);
                        let number = signal.to_string();
                        let raise = format!("raise {signal}");
                        for how in builds(&program.fixture, signal) {
                            let what =
                                format!("{} signal {signal}", program.fixture.what(how, mode));
                            let mut env = vec![
                                ("SLEEP", "600000"),
                                ("WAIT_WINDOW_SIGNAL", number.as_str()),
                                ("WAIT_WINDOW_RAISE", "before"),
                            ];
                            let run = program.run(how, mode, &[], &env);
                            assert_eq!(
                                run.events,
                                [wait, &raise, "interrupted"],
                                "{what}: {:?}",
                                run.output
                            );
                            assert_wait_parity(mode, &what, run.output, &jvm);

                            let site = run.site.expect("the shim says where the wait blocked");
                            env.pop();
                            env.extend([
                                ("WAIT_WINDOW_RAISE", "block"),
                                ("WAIT_WINDOW_SITE", &site),
                            ]);
                            let what = format!("{what} before the block");
                            let run = program.run(how, mode, &[], &env);
                            assert_eq!(
                                run.events,
                                [&raise, "unblocked"],
                                "{what}: {:?}",
                                run.output
                            );
                            assert_wait_parity(mode, &what, run.output, &jvm);
                        }
                    }
                })
            })
            .collect();
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// What a peer does between the try of a socket call and its wait is not lost, and neither is a
/// stop signal that lands there. The shim is the peer in the compiled runs; on the JVM the
/// program is its own.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: the peer is an `LD_PRELOAD` shim around `recv`, `accept4` and `send`"
)]
fn what_reaches_a_socket_between_a_try_and_a_wait_is_not_lost() {
    let program = WaitWindow::of("SocketWindow");
    for (mode, call, times) in [
        ("read", "recv", 3),
        ("accept", "accept4", 2),
        ("write", "send", 1),
    ] {
        let mut jvm = program.fixture.command(None, mode, &[]);
        jvm.env("PEER", "1");
        let jvm = jvm.output().expect("the JVM runs");
        assert!(jvm.status.success(), "{mode}: {jvm:?}");
        for how in program.fixture.compiled(true) {
            let what = program.fixture.what(how, mode);
            let run = program.run(how, mode, &[], &[("WAIT_WINDOW_FEED", call)]);
            assert_eq!(
                run.events,
                vec![format!("fed {call}"); times],
                "{what}: {:?}",
                run.output
            );
            assert_same_output(&what, &run.output, &jvm);
        }
    }
    for signal in STOP_SIGNALS {
        let jvm = program.jvm("signal", signal);
        let number = signal.to_string();
        let raise = format!("raise {signal}");
        for how in builds(&program.fixture, signal) {
            let what = format!("{} signal {signal}", program.fixture.what(how, "signal"));
            let mut env = vec![
                ("WAIT_WINDOW_SIGNAL", number.as_str()),
                ("WAIT_WINDOW_RAISE", "before"),
            ];
            let run = program.run(how, "signal", &[], &env);
            // The descriptor waited for is the poller's.
            let [wait, rest @ ..] = run.events.as_slice() else {
                panic!("{what}: no wait: {:?}", run.output);
            };
            assert!(
                wait.starts_with("wait fd ") && wait.ends_with(" in"),
                "{what}: {wait}"
            );
            assert_eq!(
                rest,
                [raise.as_str(), "interrupted"],
                "{what}: {:?}",
                run.output
            );
            assert_same_output(&what, &run.output, &jvm);

            let site = run.site.expect("the shim says where the wait blocked");
            env.pop();
            env.extend([("WAIT_WINDOW_RAISE", "block"), ("WAIT_WINDOW_SITE", &site)]);
            let what = format!("{what} before the block");
            let run = program.run(how, "signal", &[], &env);
            assert_eq!(
                run.events,
                [&raise, "unblocked"],
                "{what}: {:?}",
                run.output
            );
            assert_same_output(&what, &run.output, &jvm);
        }
    }
}

/// A signal that lands as a wait ends by itself still begins the shutdown, in the wait. A sleep
/// that ran out has no later look for it, so the wait has to look once more, also when the
/// sleep's time was up before the wait began. A read that became ready is looked at again by the
/// task that waits. The fixture halts, with no hook, when the shutdown has not begun by then.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_signal_as_a_wait_ends_is_not_lost() {
    signal_as_waits_end(&WaitWindow::new());
}

fn signal_as_waits_end(program: &WaitWindow) {
    std::thread::scope(|scope| {
        let runs = [
            ("sleep", None, ["wait none timed", "expired"]),
            (
                "sleep",
                Some(("WAIT_WINDOW_LATE", "1200")),
                ["wait none zero", "expired"],
            ),
            (
                "read",
                Some(("WAIT_WINDOW_INPUT", "1")),
                ["wait fd 0 in", "ready in"],
            ),
        ]
        .map(|(mode, extra, [wait, ended])| {
            spawn_in_test(scope, move || {
                for signal in STOP_SIGNALS {
                    let jvm = program.jvm(mode, signal);
                    let number = signal.to_string();
                    let raise = format!("raise {signal}");
                    let mut env = vec![
                        ("SLEEP", "1000"),
                        ("WAIT_WINDOW_SIGNAL", number.as_str()),
                        ("WAIT_WINDOW_RAISE", "after"),
                    ];
                    env.extend(extra);
                    for how in builds(&program.fixture, signal) {
                        let what = format!("{} signal {signal}", program.fixture.what(how, mode));
                        let run = program.run(how, mode, &[], &env);
                        assert_eq!(
                            run.events,
                            [wait, ended, &raise],
                            "{what}: {:?}",
                            run.output
                        );
                        assert_wait_parity(mode, &what, run.output, &jvm);
                    }
                }
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A read of a descriptor that is closed returns from its wait and reports the error. The JVM
/// does not leave a closed standard stream closed, so it gives no result to compare with. The
/// JIT's process gets `/dev/null` in the stream's place, so only executables are run.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_read_of_a_closed_descriptor_reports_its_error() {
    read_of_a_closed_descriptor(&WaitWindow::new());
}

fn read_of_a_closed_descriptor(program: &WaitWindow) {
    let closed = ["sh", "-c", "exec \"$0\" \"$@\" <&-"];
    for how in program.fixture.compiled(false) {
        let what = program.fixture.what(how, "closed");
        let run = program.run(how, "closed", &closed, &[]);
        assert_eq!(run.events, ["invalid fd 0"], "{what}: {:?}", run.output);
        assert_eq!(
            (
                String::from_utf8_lossy(&run.output.stdout).as_ref(),
                String::from_utf8_lossy(&run.output.stderr).as_ref(),
                run.output.status.code()
            ),
            ("ready\nfailed: Bad file descriptor\nhook\n", "", Some(0)),
            "{what}"
        );
    }
}

/// The handler puts `errno` back. A signal lands as an `open` has failed for a name that does not
/// exist, and the system refuses a timer the handler asks for, which sets `errno`. Once the
/// signal is the one that arrives, and once the tick of its timer. The program's exception still
/// names the open's own error.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_signal_handler_keeps_errno() {
    let program = OpenWindow::new();
    let missing = program.work.path().join("missing");
    let steps = [Step::Await("ready")];
    let jvm = program.run(None, &missing, &[], &steps);
    assert!(jvm.status.success() && jvm.stderr.is_empty(), "{jvm:?}");
    let term = libc::SIGTERM;
    let number = term.to_string();
    // A tick goes to any thread, and the JIT's process is not known to have only one.
    for (mode, refused, armed, jit) in [("failed", "arm", 0, true), ("ticked", "rearm", 1, false)] {
        let env = [
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", mode),
            ("OPEN_WINDOW_REFUSE", refused),
            ("OPEN_WINDOW_LOG", "1"),
        ];
        for how in program.fixture.compiled(jit) {
            let what = program.fixture.what(how, mode);
            let run = Log::read(program.run(Some(how), &missing, &env, &steps));
            assert_eq!(sorted_lines(&run.output), sorted_lines(&jvm), "{what}");
            assert_eq!(String::from_utf8_lossy(&run.output.stderr), "", "{what}");
            assert_eq!(run.output.status.code(), Some(128 + term), "{what}");
            assert_eq!(run.count(Seen::Signal), 1, "{what}");
            assert_eq!(run.count(Seen::ArmOk), armed, "{what}");
            assert_eq!(run.count(Seen::ArmRefused), 1, "{what}");
        }
    }
}

/// Returns once no process holds the program's side of the terminal, leaving its output unread.
fn await_hang_up(controller: &impl AsFd) {
    let ended = await_end_of_writers(controller, Some(Duration::from_secs(60)));
    assert!(ended, "the program did not end");
}

/// Reads the terminal up to the line `ready`, sends `signal` if one is given once the program has
/// had time to fill the terminal, and reads no more. A signal that comes sooner gives the same
/// result. With no signal to send, it reads the whole first block, since the terminal of macOS has
/// no room for one and the program would not reach its marked write.
fn drive_unread(
    controller: impl Read + AsFd,
    signal: Option<libc::c_int>,
    send: &dyn Fn(libc::c_int),
) {
    let mut screen = Screen::new(controller);
    screen.wait_for("ready\r\n");
    if let Some(signal) = signal {
        std::thread::sleep(Duration::from_millis(300));
        send(signal);
    } else {
        screen.wait_for(&".".repeat(4096 - "ready\n".len()));
    }
    await_hang_up(screen.output());
}

/// The status and standard error of the JVM, signalled while its standard output is a terminal
/// that nothing reads.
fn jvm_on_unread_terminal(program: &WaitWindow, signal: libc::c_int) -> (Option<i32>, String) {
    let (controller, terminal) = open_terminal();
    let mut errors = tempfile::tempfile().expect("a file for standard error");
    let mut command = program.fixture.command(None, "flood", &[]);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::from(terminal))
        .stderr(Stdio::from(errors.try_clone().expect("share the file")));
    dies_with_test(&mut command);
    let mut command = oracle::Java::wrap(command);
    let child = command.spawn().expect("failed to run java");
    // The terminal hangs up only once nobody holds the program's side.
    drop(command);
    let pid = i32::try_from(child.id()).expect("a process id");
    // SAFETY: `kill` reads no memory, and the child is not yet waited for.
    let send = |signal| assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
    drive_unread(fs::File::from(controller), Some(signal), &send);
    let status = match child.wait_or_hang().expect("java") {
        Ok(status) => status,
        Err(hang) => panic!("{hang}"),
    };
    errors.rewind().expect("read standard error again");
    let mut text = String::new();
    errors.read_to_string(&mut text).expect("standard error");
    (status.code(), text)
}

/// A signal stops a program that writes to a terminal nothing reads, and its hook runs. Once with
/// a terminal that fills and a signal from the test, and once with the signal just before a
/// `write` that waits, on a terminal whose output the shim has stopped. Such a write moves nothing
/// and only the timer can end it. Neither case bounds how long the hook takes to run, and neither
/// sends a signal from outside into a `write` that is already waiting.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_signal_stops_a_program_writing_to_a_full_terminal_as_on_openjdk() {
    signals_stop_a_writer_to_a_full_terminal(&WaitWindow::new());
}

fn signals_stop_a_writer_to_a_full_terminal(program: &WaitWindow) {
    for signal in STOP_SIGNALS {
        let jvm = jvm_on_unread_terminal(program, signal);
        assert_eq!(jvm, (Some(128 + signal), "hook\n".to_owned()));
        let number = signal.to_string();
        let stopped = [
            ("WAIT_WINDOW_SIGNAL", number.as_str()),
            ("WAIT_WINDOW_STOP", "1"),
        ];
        let raised = [
            "stopped".to_owned(),
            format!("raise {signal}"),
            "write-interrupted".to_owned(),
        ];
        for how in builds(&program.fixture, signal) {
            for (env, sent, expected) in [
                (&[][..], Some(signal), &[][..]),
                (&stopped[..], None, &raised[..]),
            ] {
                let what = format!("{} {env:?}", program.fixture.what(how, "flood"));
                let cmd = program.command(how, "flood", &[], env);
                let (controller, terminal) = open_terminal();
                let ((), output) = test_program::terminal_output(
                    &cmd,
                    &what,
                    controller,
                    terminal,
                    |screen, send| drive_unread(screen, sent, send),
                );
                let WaitRun { events, output, .. } = take_events(output);
                assert_eq!(events, expected, "{what}: {output:?}");
                let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
                assert_eq!((output.status.code(), stderr), jvm, "{what}");
            }
        }
    }
}

/// What a test gives a program as standard output, which the test reads only once the program has
/// ended, unless its steps say otherwise.
#[derive(Clone, Copy, Debug)]
enum Sink {
    Pipe,
    /// A pipe with room for this many bytes, the rest of it filled.
    PipeWithRoom(usize),
    /// A stream socket with a small send buffer.
    Socket,
}

impl Sink {
    /// The end the test reads and the end the program writes, which does not block when
    /// `blocks` is not set.
    fn open(self, blocks: bool) -> (OwnedFd, OwnedFd) {
        let (read, write): (OwnedFd, OwnedFd) = match self {
            Sink::Pipe | Sink::PipeWithRoom(_) => {
                let (read, write) = std::io::pipe().expect("a pipe");
                (read.into(), write.into())
            }
            Sink::Socket => {
                let (read, write) = UnixStream::pair().expect("a socket pair");
                let size: libc::c_int = 4096;
                // SAFETY: The option's value is one live `int` of the length given.
                let set = unsafe {
                    libc::setsockopt(
                        write.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_SNDBUF,
                        std::ptr::from_ref(&size).cast(),
                        libc::socklen_t::try_from(size_of::<libc::c_int>()).expect("an int's size"),
                    )
                };
                assert_eq!(set, 0, "{}", std::io::Error::last_os_error());
                (read.into(), write.into())
            }
        };
        if let Sink::PipeWithRoom(room) = self {
            platform::fill_pipe(read.as_fd(), write.as_fd(), room);
        }
        if !blocks {
            stop_blocking(&write);
        }
        (read, write)
    }
}

/// Makes `fd`, and every descriptor that shares its open file, non-blocking.
fn stop_blocking(fd: &impl AsRawFd) {
    let fd = fd.as_raw_fd();
    // SAFETY: These calls read and set the flags of a descriptor the caller holds open.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        assert!(flags >= 0, "{}", std::io::Error::last_os_error());
        assert_eq!(libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK), 0);
    }
}

/// Runs `cmd` with `sink` as its standard output, under the test supervisor's limits when
/// `supervised`, and follows `steps`.
fn run_into(
    cmd: Command,
    what: &str,
    sink: Sink,
    blocks: bool,
    supervised: bool,
    steps: &[Step],
) -> Output {
    let (read, write) = sink.open(blocks);
    if !supervised {
        return signalled_process_over(cmd, fs::File::from(read), write, steps, what);
    }
    let (stdout, mut output) = test_program::signalled_output_over(
        &cmd,
        what,
        (read, write),
        |output, input, stop, signal| follow_steps(output, input, signal, stop, steps),
    );
    output.stdout = stdout;
    output
}

/// With a hook registered, a write that finds no room on a descriptor that does not block fails
/// as on the JVM, with the same bytes out: from the program, from a hook in either shutdown, and
/// with no hook registered at run time.
#[test]
fn a_write_that_cannot_block_fails_as_on_openjdk() {
    let fixture = ModalFixture::new("WriteWithoutRoom");
    let unread = vec![Step::AwaitEnd];
    let signalled = vec![
        Step::Await("ready"),
        Step::Signal(libc::SIGTERM),
        Step::AwaitEnd,
    ];
    let cases = [
        ("file", "set", Sink::Pipe, &unread),
        ("file", "none", Sink::Pipe, &unread),
        ("stream", "set", Sink::Pipe, &unread),
        ("file", "set", Sink::PipeWithRoom(100), &unread),
        ("file", "set", Sink::PipeWithRoom(10_000), &unread),
        ("file", "set", Sink::Socket, &unread),
        ("inHook", "set", Sink::Pipe, &unread),
        ("signalled", "set", Sink::Pipe, &signalled),
    ];
    let mut cases = cases.to_vec();
    cases.retain(|&(_, _, sink, _)| {
        !matches!(sink, Sink::PipeWithRoom(_))
            || on_linux("needs a macOS port: a full pipe is measured with `F_GETPIPE_SZ`")
    });
    std::thread::scope(|scope| {
        let fixture = &fixture;
        let runs = cases.into_iter().map(|(mode, hook, sink, steps)| {
            spawn_in_test(scope, move || {
                let case = format!("{mode} hook {hook} {sink:?}");
                let command = |how| {
                    let mut cmd = fixture.command(how, mode, &[]);
                    cmd.env("HOOK", hook);
                    cmd
                };
                let jvm = run_into(command(None), &case, sink, false, false, steps);
                let stderr = String::from_utf8_lossy(&jvm.stderr);
                assert!(
                    stderr.contains("Resource temporarily unavailable")
                        || stderr.contains("error true"),
                    "{case} on the JVM: {stderr}"
                );
                for how in fixture.compiled(mode == "file") {
                    let what = format!("{} {case}", fixture.what(how, mode));
                    let native = run_into(command(Some(how)), &what, sink, false, true, steps);
                    assert_same_output(&what, &native, &jvm);
                }
            })
        });
        for run in runs.collect::<Vec<_>>() {
            join_rethrowing(run);
        }
    });
}

/// The same on a terminal, which cannot be asked to write without blocking. How much a terminal
/// takes varies from run to run, so the bytes are not compared.
#[test]
fn a_write_to_a_full_terminal_that_cannot_block_fails_as_on_openjdk() {
    let fixture = ModalFixture::new("WriteWithoutRoom");
    let jvm = {
        let (controller, terminal) = open_terminal();
        stop_blocking(&terminal);
        let mut errors = tempfile::tempfile().expect("a file for standard error");
        let mut command = fixture.command(None, "file", &[]);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::from(terminal))
            .stderr(Stdio::from(errors.try_clone().expect("share the file")));
        dies_with_test(&mut command);
        let mut command = oracle::Java::wrap(command);
        let child = command.spawn().expect("failed to run java");
        drop(command);
        await_hang_up(&controller);
        let status = match child.wait_or_hang().expect("java") {
            Ok(status) => status,
            Err(hang) => panic!("{hang}"),
        };
        errors.rewind().expect("read standard error again");
        let mut text = String::new();
        errors.read_to_string(&mut text).expect("standard error");
        (status.code(), text)
    };
    assert_eq!(
        jvm,
        (
            Some(0),
            "failed: Resource temporarily unavailable\nhook\n".to_owned()
        )
    );
    for how in fixture.compiled(true) {
        let what = fixture.what(how, "terminal");
        let cmd = fixture.command(Some(how), "file", &[]);
        let (controller, terminal) = open_terminal();
        stop_blocking(&terminal);
        let ((), output) =
            test_program::terminal_output(&cmd, &what, controller, terminal, |controller, _| {
                await_hang_up(&controller);
            });
        let native = (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        );
        assert_eq!(native, jvm, "{what}");
    }
}

/// Waits until the pipe that `read` reads is full.
fn await_full(read: &(impl AsRawFd + AsFd)) {
    let fd = read.as_raw_fd();
    let mut held: libc::c_int = 0;
    let size = platform::pipe_capacity(read.as_fd());
    let size = libc::c_int::try_from(size).expect("a pipe's size fits in int");
    let deadline = Instant::now() + Duration::from_secs(60);
    while held < size {
        assert!(Instant::now() < deadline, "the pipe did not fill");
        std::thread::sleep(Duration::from_millis(5));
        // SAFETY: `FIONREAD` writes one `int`.
        assert_eq!(unsafe { libc::ioctl(fd, libc::FIONREAD, &mut held) }, 0);
    }
}

/// Another process can make a descriptor non-blocking while a write waits for room. The write goes
/// on as far as the next room takes it, and fails when it finds none again, as on the JVM.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: macOS has other waits, which `macos_waits.rs` tests there"
)]
fn a_descriptor_switched_while_a_write_waits_fails_at_the_next_wait() {
    let program = WaitWindow::of("WriteWithoutRoom");
    for (what, events) in switch_while_a_write_waits(&program, "file", 0) {
        assert_eq!(events, ["wait fd 1 out", "ready out"], "{what}");
    }
}

/// Runs `WriteWithoutRoom` in `mode`, on the JVM and compiled, with its standard output switched
/// to non-blocking while its write waits for room, and one page read after that. Every run fails
/// the write and ends with `status`. Returns what the shim recorded of each compiled run.
fn switch_while_a_write_waits(
    program: &WaitWindow,
    mode: &str,
    status: i32,
) -> Vec<(String, Vec<String>)> {
    let what = "the flag switched while a write waits";
    let take_one_page = |output: &mut dyn Read| {
        let mut page = [0; 4096];
        output.read_exact(&mut page).expect("read one page");
        page
    };
    let finish = |output: &mut dyn Read, first: [u8; 4096]| {
        let mut all = first.to_vec();
        output.read_to_end(&mut all).expect("read the rest");
        all
    };

    let jvm = {
        let (read, write) = Sink::Pipe.open(true);
        let shared = write.try_clone().expect("share the pipe");
        let (errors, child_errors) = std::io::pipe().expect("a pipe for standard error");
        let mut command = program.fixture.command(None, mode, &[]);
        command
            .stdin(Stdio::null())
            .stdout(Stdio::from(write))
            .stderr(Stdio::from(child_errors));
        dies_with_test(&mut command);
        let mut command = oracle::Java::wrap(command);
        let child = command.spawn().expect("failed to run java");
        drop(command);
        let mut read = fs::File::from(read);
        await_full(&read);
        // The writer has filled the pipe inside its `write`, and needs a moment to sleep there.
        std::thread::sleep(Duration::from_millis(300));
        stop_blocking(&shared);
        drop(shared);
        let first = take_one_page(&mut read);
        await_hang_up(&read);
        let stdout = finish(&mut read, first);
        let status = match child.wait_or_hang().expect("java") {
            Ok(status) => status,
            Err(hang) => panic!("{hang}"),
        };
        let mut stderr = Vec::new();
        { errors }.read_to_end(&mut stderr).expect("standard error");
        Output {
            status,
            stdout,
            stderr,
        }
    };
    assert_eq!(
        String::from_utf8_lossy(&jvm.stderr),
        "failed: Resource temporarily unavailable\nhook\n"
    );
    assert_eq!(jvm.status.code(), Some(status), "{jvm:?}");
    let mut recorded = Vec::new();

    for how in program.fixture.compiled(false) {
        let what = format!("{}: {what}", program.fixture.what(how, mode));
        let cmd = program.command(how, mode, &[], &[("WAIT_WINDOW_NONBLOCK", "1")]);
        let (read, write) = Sink::Pipe.open(true);
        let shared = write.try_clone().expect("share the pipe");
        let (stdout, output) = test_program::signalled_output_over(
            &cmd,
            &what,
            (read, write),
            move |mut output, _, _, _| {
                // The shim switches the flag as the write begins to wait.
                await_non_blocking(&shared);
                // The output ends only once nothing holds the program's side.
                drop(shared);
                let first = take_one_page(&mut output);
                // Reading on would make room, so the rest waits until the program is done.
                await_hang_up(&output);
                finish(&mut output, first)
            },
        );
        let mut run = take_events(output);
        run.output.stdout = stdout;
        assert_same_output(&what, &run.output, &jvm);
        recorded.push((what, run.events));
    }
    recorded
}

/// Waits until the descriptor `fd`, or one that shares its open file, has been made non-blocking.
fn await_non_blocking(fd: &impl AsRawFd) {
    let deadline = Instant::now() + Duration::from_secs(60);
    // SAFETY: `F_GETFL` only reads.
    while unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) } & libc::O_NONBLOCK == 0 {
        assert!(Instant::now() < deadline, "the program did not wait");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Standard input that does not block and holds `text`, and the end that keeps it open, which
/// `closed` drops. A process that another test is starting can hold a copy of that end until it
/// runs its own program, so a closed input is returned once no copy is left.
fn non_blocking_input(text: &str, closed: bool) -> (OwnedFd, Option<PipeWriter>) {
    let (read, mut write) = std::io::pipe().expect("a pipe");
    write.write_all(text.as_bytes()).expect("fill the input");
    let read = OwnedFd::from(read);
    stop_blocking(&read);
    if closed {
        drop(write);
        let ended = await_end_of_writers(&read, Some(Duration::from_secs(60)));
        assert!(ended, "another process kept the input open");
        return (read, None);
    }
    (read, Some(write))
}

/// With a hook registered, a read that finds nothing on a descriptor that does not block fails as
/// on the JVM, after the bytes that were there: from the program, from a hook, and with no hook
/// registered at run time. The end of the input is still its end.
#[test]
fn a_read_that_cannot_block_fails_as_on_openjdk() {
    let fixture = ModalFixture::new("NonBlockingRead");
    let cases = [
        ("file", "set", "", false),
        ("file", "set", "ab\n", false),
        ("file", "set", "ab", true),
        ("file", "none", "", false),
        ("stream", "set", "ab", false),
        ("reader", "set", "ab\n", false),
        ("reader", "set", "ab", false),
        ("scanner", "set", "ab", false),
        ("inHook", "set", "", false),
    ];
    std::thread::scope(|scope| {
        let fixture = &fixture;
        let runs = cases.map(|(mode, hook, text, closed)| {
            spawn_in_test(scope, move || {
                let case = format!("{mode} hook {hook} {text:?} closed {closed}");
                let command = |how| {
                    let mut cmd = fixture.command(how, mode, &[]);
                    cmd.env("HOOK", hook);
                    cmd
                };
                let (input, _writer) = non_blocking_input(text, closed);
                let mut java = command(None);
                dies_with_test(&mut java);
                let mut java = oracle::Java::wrap(java);
                java.stdin(input);
                let jvm = java.output().expect("failed to run java");
                let stderr = String::from_utf8_lossy(&jvm.stderr).into_owned();
                assert_eq!(
                    stderr.contains("Resource temporarily unavailable"),
                    !closed,
                    "{case} on the JVM: {stderr}"
                );
                for how in fixture.compiled(mode == "file") {
                    let what = format!("{} {case}", fixture.what(how, mode));
                    let (input, _writer) = non_blocking_input(text, closed);
                    let native = command(Some(how)).test_output_with_input(&what, input.into());
                    assert_same_output(&what, &native, &jvm);
                }
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// Makes a standard input, and the end that keeps it open.
type Input<'a> = dyn Fn() -> (OwnedFd, Option<PipeWriter>) + 'a;

/// A read of `System.in` that fails gives the system's message, in every way a program reads it,
/// with and without a shutdown hook: of a folder, and of an empty pipe that does not block. The
/// JVM does not leave a closed standard input closed, so a closed one is compared with what the
/// JVM says of a folder, with the system's message for a closed descriptor in its place.
#[test]
fn a_failed_read_of_system_in_gives_the_systems_message_as_on_openjdk() {
    let fixture = ModalFixture::new("SystemInFailures");
    let folder = TempDir::new().expect("a folder");
    let as_input = || {
        (
            OwnedFd::from(fs::File::open(folder.path()).expect("open")),
            None,
        )
    };
    let empty_pipe = || non_blocking_input("", false);
    let inputs: [(&str, &str, &Input); 2] = [
        ("folder", "Is a directory", &as_input),
        (
            "empty pipe",
            "Resource temporarily unavailable",
            &empty_pipe,
        ),
    ];
    for hook in ["set", "none"] {
        let command = |how| {
            let mut cmd = fixture.command(how, "", &[]);
            cmd.env("HOOK", hook);
            cmd
        };
        for (name, message, input) in inputs {
            let (stdin, _writer) = input();
            let mut java = command(None);
            dies_with_test(&mut java);
            let mut java = oracle::Java::wrap(java);
            java.stdin(stdin);
            let jvm = java.output().expect("failed to run java");
            let said = String::from_utf8_lossy(&jvm.stdout).into_owned();
            assert!(said.contains(message), "{name} on the JVM: {said}");
            for how in fixture.compiled(true) {
                let what = format!("{} {name}, hook {hook}", fixture.what(how, ""));
                let (stdin, _writer) = input();
                let native = command(Some(how)).test_output_with_input(&what, stdin.into());
                assert_same_output(&what, &native, &jvm);
            }
            if name != "folder" {
                continue;
            }
            // The JIT's process gets `/dev/null` in a closed stream's place.
            for (label, exe) in &fixture.exes {
                let what = format!("{label} closed, hook {hook}");
                let mut closed = Command::new("sh");
                closed
                    .args(["-c", "exec \"$0\" \"$@\" <&-"])
                    .arg(exe)
                    .env("HOOK", hook);
                let run = closed.test_output(&what);
                assert_eq!(
                    String::from_utf8_lossy(&run.stdout),
                    said.replace(message, "Bad file descriptor"),
                    "{what}"
                );
                assert_eq!(run.status.code(), jvm.status.code(), "{what}");
            }
        }
    }
}

/// Makes the terminal pass on bytes as they are typed.
fn set_raw(terminal: &impl AsRawFd) {
    let fd = terminal.as_raw_fd();
    // SAFETY: A zeroed `termios` is a valid value for `tcgetattr` to overwrite, and the calls
    // read and set the settings of a descriptor the caller holds open.
    unsafe {
        let mut settings: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(fd, &mut settings), 0);
        libc::cfmakeraw(&mut settings);
        assert_eq!(libc::tcsetattr(fd, libc::TCSANOW, &settings), 0);
    }
}

/// Waits until `terminal` has `count` bytes to read.
fn await_typed(terminal: &impl AsRawFd, count: usize) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let mut ready: libc::c_int = 0;
        // SAFETY: `FIONREAD` writes one `int` through the pointer.
        let rc = unsafe { libc::ioctl(terminal.as_raw_fd(), libc::FIONREAD, &mut ready) };
        assert_eq!(rc, 0, "{}", std::io::Error::last_os_error());
        if usize::try_from(ready).expect("a count") >= count {
            return;
        }
        assert!(Instant::now() < deadline, "the input did not arrive");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Runs `ConsoleFailedReads` on a terminal that does not block. `typed[i]` arrives before call
/// `i`, and the calls after the last find nothing new. Returns what the program reports.
fn console_reads(
    mut command: Command,
    jvm: bool,
    raw: bool,
    calls: &str,
    typed: &[&[u8]],
) -> (Option<i32>, String) {
    let (controller, terminal) = open_terminal();
    let mut controller = fs::File::from(controller);
    if raw {
        set_raw(&terminal);
    }
    stop_blocking(&terminal);
    let go = TempDir::new().expect("a folder");
    let errors = tempfile::NamedTempFile::new().expect("a file for standard error");
    let shared = |file: &OwnedFd| Stdio::from(file.try_clone().expect("share the terminal"));
    command
        .args(calls.split(' '))
        .env("GO", go.path())
        .env("LC_ALL", "C.UTF-8")
        .stdin(shared(&terminal))
        .stdout(shared(&terminal))
        .stderr(Stdio::from(errors.reopen().expect("write the file")));
    dies_with_test(&mut command);
    let report = || fs::read_to_string(errors.path()).expect("standard error");
    let mut feed = || {
        for step in 0..calls.split(' ').count() {
            if let Some(bytes) = typed.get(step).filter(|bytes| !bytes.is_empty()) {
                controller.write_all(bytes).expect("type");
                // A cooked terminal gives nothing before a newline or an end-of-file mark, and
                // does not give the mark.
                let ready = if raw {
                    bytes.len()
                } else {
                    bytes
                        .iter()
                        .rposition(|&b| b == b'\n' || b == 4)
                        .map_or(0, |at| at + 1)
                };
                let marks = bytes[..ready].iter().filter(|&&b| !raw && b == 4).count();
                await_typed(&terminal, ready - marks);
            }
            fs::write(go.path().join(format!("go{step}")), "").expect("go on");
            let deadline = Instant::now() + Duration::from_secs(60);
            while report().lines().count() <= step {
                assert!(Instant::now() < deadline, "call {step}: {}", report());
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    };
    let status = if jvm {
        let mut command = oracle::Java::wrap(command);
        let child = command.spawn().expect("failed to run java");
        feed();
        match child.wait_or_hang().expect("java") {
            Ok(status) => status,
            Err(hang) => panic!("{hang}"),
        }
    } else {
        let mut child = command.spawn().expect("failed to run the program");
        feed();
        child.wait().expect("the program ends")
    };
    (status.code(), report())
}

/// Console calls on a terminal that does not block give what they give on the JVM: line ends and
/// failed reads in lines and bulk reads, closing, marks, and input after an end of input. The
/// rows of `kept` are the exception: chars that an earlier read left stay after a failure, where
/// the JVM drops them.
#[test]
fn a_console_line_cut_by_a_failed_read_is_returned_as_on_openjdk() {
    let fixture = ModalFixture::new("ConsoleFailedReads");
    // Calls, what is typed, and a line that the JVM and a compiled program report differently.
    let kept: &[(&str, &[&[u8]], &str, &str)] = &[
        (
            "line line line",
            &[b"ab\ncd", b"", b"ef\n"],
            r#"line "ef""#,
            r#"line "cdef""#,
        ),
        (
            "line line line",
            &[b"ab\ncd", b"\xc3", b"\xa9\n"],
            r#"line "<233>""#,
            r#"line "cd<233>""#,
        ),
        (
            "password line line",
            &[b"ab\ncd", b"", b"ef\n"],
            r#"line "ef""#,
            r#"line "cdef""#,
        ),
        (
            "read line line",
            &[b"abc", b"", b"de\n"],
            r#"line "de""#,
            r#"line "bcde""#,
        ),
        (
            "chars chars chars",
            &[b"ab\ncd", b"", b"\n"],
            r#"chars failed Resource temporarily unavailable"#,
            r#"chars "cd""#,
        ),
        (
            "two two two two",
            &[b"abc\nd"],
            r#"two failed Resource temporarily unavailable"#,
            r#"two "d""#,
        ),
    ];
    for &(calls, typed, on_the_jvm, here) in kept {
        let case = format!("{calls}, {typed:?}");
        let jvm = console_reads(fixture.command(None, "", &[]), true, true, calls, typed);
        assert!(jvm.1.contains(on_the_jvm), "{case} on the JVM: {}", jvm.1);
        let expected = jvm.1.replacen(on_the_jvm, here, 1);
        for how in fixture.compiled(false) {
            let what = format!("{} {case}", fixture.what(how, ""));
            let command = fixture.command(Some(how), "", &[]);
            let native = console_reads(command, false, true, calls, typed);
            assert_eq!(native, (jvm.0, expected.clone()), "{what}");
        }
    }
    let cases: &[(bool, &str, &[&[u8]])] = &[
        (true, "line line line", &[b"ab"]),
        (true, "line line line line", &[b"ab", b"", b"cd\n"]),
        (true, "line line line line", &[b"ab", b"cd", b"ef\n"]),
        (true, "line line line line", &[b"ab\r", b"", b"\ncd\n"]),
        (true, "line line line line", &[b"ab\xc3", b"", b"\xa9\n"]),
        (true, "line line line line", &[b"ab\xc3", b"\xa9cd"]),
        (true, "line line line line", &[b"\xc3", b"", b"\xa9"]),
        (true, "line line line line", &[b"ab\xe2\x82", b"\xac", b"x"]),
        (true, "line line line", &[b"ab\xc3", b"\n"]),
        (true, "password line line", &[b"ab", b"", b"cd\n"]),
        (true, "line password line", &[b"ab", b"", b"cd\n"]),
        (true, "chars chars", &[b"ab"]),
        (true, "read read read read", &[b"ab"]),
        (true, "line line line line", &[b"ab\ncd", b"ef"]),
        (true, "line line line line", &[b"ab\ncd", b"\n"]),
        (true, "read line line", &[b"abc", b"de\n"]),
        (true, "line close line password", &[b"ab\ncd\n"]),
        (true, "close line password line", &[]),
        (true, "close read chars", &[]),
        (true, "read close line line", &[b"ab\n"]),
        (true, "mark read reset read line line", &[b"abc"]),
        (true, "mark line reset line", &[b"", b"", b"", b"ab\n"]),
        (true, "read mark line reset read", &[b"a"]),
        (true, "chars chars chars", &[b"a\xc3", b"", b"\xa9\n"]),
        (true, "chars chars chars chars", &[b"a\rb\r\nc\n"]),
        (true, "two two two two", &[b"a\r\nb\n"]),
        (true, "chars line line line", &[b"ab\ncd\nef\n"]),
        (true, "line chars chars", &[b"x\r", b"", b"\ncd\n"]),
        (true, "line read read line line", &[b"x\r", b"\ncd"]),
        (true, "line line line line", &[b"x\r", b"\ncd\n"]),
        (true, "wclose print line", &[]),
        // Input after an end of input is read.
        (false, "line line line", &[b"\x04cd\n"]),
        (false, "read read read read read", &[b"\x04c\n"]),
        (false, "chars chars chars", &[b"\x04cd\n"]),
        (false, "line line line", &[b"ab"]),
        (false, "line line line line", &[b"ab\x04", b"", b"cd\n"]),
    ];
    for &(raw, calls, typed) in cases {
        let case = format!("raw {raw}, {calls}, {typed:?}");
        for hook in ["none", "set"] {
            let command = |how| {
                let mut cmd = fixture.command(how, "", &[]);
                cmd.env("HOOK", hook);
                cmd
            };
            let jvm = console_reads(command(None), true, raw, calls, typed);
            assert!(
                jvm.1.contains("Resource temporarily unavailable"),
                "{case} on the JVM: {}",
                jvm.1
            );
            for how in fixture.compiled(false) {
                let what = format!("{} {case}, hook {hook}", fixture.what(how, ""));
                let native = console_reads(command(Some(how)), false, raw, calls, typed);
                assert_eq!(native, jvm, "{what}");
            }
        }
    }
}

/// Waits for a `NonBlockingRead` to be done with its terminal, after sending it `signal` once it
/// says `ready`, if one is given.
fn follow_reader(controller: impl Read + AsFd, signal: Option<&dyn Fn()>) {
    let mut screen = Screen::new(controller);
    if let Some(signal) = signal {
        screen.wait_for("ready\r\n");
        signal();
    }
    await_hang_up(screen.output());
}

/// The same on a terminal: from the program, through the console, and from a hook in a signal's
/// shutdown.
#[test]
fn a_read_of_a_terminal_that_cannot_block_fails_as_on_openjdk() {
    let fixture = ModalFixture::new("NonBlockingRead");
    for mode in ["file", "console", "signalled"] {
        let signalled = mode == "signalled";
        let jvm = {
            let (controller, terminal) = open_terminal();
            stop_blocking(&terminal);
            let mut errors = tempfile::tempfile().expect("a file for standard error");
            let mut command = fixture.command(None, mode, &[]);
            command
                .stdin(Stdio::from(
                    terminal.try_clone().expect("share the terminal"),
                ))
                .stdout(Stdio::from(terminal))
                .stderr(Stdio::from(errors.try_clone().expect("share the file")));
            dies_with_test(&mut command);
            let mut command = oracle::Java::wrap(command);
            let child = command.spawn().expect("failed to run java");
            drop(command);
            let pid = libc::pid_t::try_from(child.id()).expect("a pid fits in pid_t");
            // SAFETY: The child is not reaped until after the call, so the pid is its own.
            let send = || assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
            follow_reader(
                fs::File::from(controller),
                signalled.then_some(&send as &dyn Fn()),
            );
            let status = match child.wait_or_hang().expect("java") {
                Ok(status) => status,
                Err(hang) => panic!("{hang}"),
            };
            errors.rewind().expect("read standard error again");
            let mut text = String::new();
            errors.read_to_string(&mut text).expect("standard error");
            (status.code(), text)
        };
        assert!(
            jvm.1.contains("Resource temporarily unavailable"),
            "{mode} on the JVM: {}",
            jvm.1
        );
        for how in fixture.compiled(mode == "file") {
            let what = format!("{} on a terminal", fixture.what(how, mode));
            let cmd = fixture.command(Some(how), mode, &[]);
            let (controller, terminal) = open_terminal();
            stop_blocking(&terminal);
            let ((), output) = test_program::terminal_output(
                &cmd,
                &what,
                controller,
                terminal,
                |controller, signal| {
                    let send = || signal(libc::SIGTERM);
                    follow_reader(controller, signalled.then_some(&send as &dyn Fn()));
                },
            );
            let native = (
                output.status.code(),
                String::from_utf8_lossy(&output.stderr).into_owned(),
            );
            assert_eq!(native, jvm, "{what}");
        }
    }
}

/// Another process can make a descriptor non-blocking while a read waits. The read returns what
/// comes next, and the read after it fails, as on the JVM.
#[test]
fn a_descriptor_switched_while_a_read_waits_fails_at_the_next_read() {
    let program = WaitWindow::of("NonBlockingRead");
    let what = "the flag switched while a read waits";
    let jvm = {
        let (read, mut write) = std::io::pipe().expect("a pipe");
        let shared = read.try_clone().expect("share the pipe");
        let (errors, child_errors) = std::io::pipe().expect("a pipe for standard error");
        let mut command = program.fixture.command(None, "file", &[]);
        command
            .stdin(Stdio::from(read))
            .stdout(Stdio::null())
            .stderr(Stdio::from(child_errors));
        dies_with_test(&mut command);
        let mut command = oracle::Java::wrap(command);
        let child = command.spawn().expect("failed to run java");
        drop(command);
        let mut errors = BufReader::new(errors);
        let mut stderr = String::new();
        errors.read_line(&mut stderr).expect("standard error");
        // The program needs a moment to sleep in its read.
        std::thread::sleep(Duration::from_millis(300));
        stop_blocking(&shared);
        write.write_all(b"ab\n").expect("write the input");
        errors.read_to_string(&mut stderr).expect("standard error");
        let status = match child.wait_or_hang().expect("java") {
            Ok(status) => status,
            Err(hang) => panic!("{hang}"),
        };
        (status.code(), stderr)
    };
    assert_eq!(
        jvm,
        (
            Some(0),
            "reading\nread ab\\n\nfailed: Resource temporarily unavailable\nhook\n".to_owned()
        )
    );

    for how in program.fixture.compiled(false) {
        let what = format!("{}: {what}", program.fixture.what(how, "file"));
        let mut cmd = program.command(how, "file", &[], &[("WAIT_WINDOW_NONBLOCK", "1")]);
        let (read, mut write) = std::io::pipe().expect("a pipe");
        let shared = read.try_clone().expect("share the pipe");
        let output = std::thread::scope(|scope| {
            scope.spawn(|| {
                // The shim switches the flag as the read begins to wait.
                await_non_blocking(&shared);
                write.write_all(b"ab\n").expect("write the input");
            });
            cmd.test_output_with_input(&what, Stdio::from(read))
        });
        let run = take_events(output);
        assert_eq!(run.events, ["wait fd 0 in", "ready in"], "{what}");
        let native = (
            run.output.status.code(),
            String::from_utf8_lossy(&run.output.stderr).into_owned(),
        );
        assert_eq!(native, jvm, "{what}");
    }
}

/// A signal that no poll or wait has seen when the program calls `System.exit` or `Runtime.halt`
/// begins the shutdown there, with the outcome the JVM has: the signal's status once the hooks
/// have ended, and the halt's own while one of them cannot end.
#[test]
fn a_pending_signal_at_exit_or_halt_ends_the_program_as_on_openjdk() {
    let program = WaitWindow::of("EndWithSignal");
    let term = libc::SIGTERM;
    let interrupted = libc::SIGINT;
    let cases = [
        ("exit,quick", term, 128 + term),
        ("exit,quick", interrupted, 128 + interrupted),
        ("exit,compute", term, 128 + term),
        ("exit,thread", term, 128 + term),
        ("exit,delete", term, 128 + term),
        ("exit,halts", term, 9),
        ("halt,quick", term, 128 + term),
        ("halt,compute", term, 128 + term),
        ("halt,thread", term, 128 + term),
        ("halt,delete", term, 128 + term),
        ("halt,sleep", term, 7),
        ("halt,forever", term, 7),
        ("halt,exits", term, 7),
        ("halt,halts", term, 9),
        ("halt,blocks", term, 7),
    ];
    std::thread::scope(|scope| {
        let program = &program;
        let runs = cases.map(|(mode, signal, status)| {
            spawn_in_test(scope, move || {
                let scratch = TempDir::new().expect("scratch dir");
                let doomed = scratch.path().join("doomed");
                // The setting that names a new FIFO, of which the path is used here.
                let fifo = make_fifo(&scratch, "fifo").trim_start_matches("FIFO=");
                let kept = || mode.ends_with(",delete") && doomed.exists();
                let plant = || fs::write(&doomed, b"x").expect("a file to delete");

                plant();
                let mut jvm = program.fixture.command(None, mode, &[]);
                jvm.env("PAUSE", "3000")
                    .env("DOOMED", &doomed)
                    .env("FIFO", fifo);
                let steps = [Step::Await("MARK"), Step::Signal(signal), Step::AwaitEnd];
                let jvm = signalled_process(jvm, &steps, &format!("EndWithSignal {mode}"));
                assert_eq!(jvm.status.code(), Some(status), "{mode}: {jvm:?}");
                assert!(!kept(), "{mode} on the JVM");

                let number = signal.to_string();
                let env = [
                    ("WAIT_WINDOW_SIGNAL", number.as_str()),
                    ("WAIT_WINDOW_MARK", "1"),
                ];
                for how in program.fixture.compiled(signal == term) {
                    plant();
                    let what = format!("{} signal {signal}", program.fixture.what(how, mode));
                    let mut cmd = program.command(how, mode, &[], &env);
                    cmd.env("DOOMED", &doomed).env("FIFO", fifo);
                    let run = take_events(cmd.test_output(&what));
                    // The shim prints its events as the process exits, so a run that the
                    // deadline of a `halt` ends has none. A hook held in a call always leaves
                    // the halt to it, and one that never returns can on a slow machine.
                    let raised = [format!("raise {signal}")];
                    match mode {
                        "halt,blocks" => assert!(run.events.is_empty(), "{what}: {:?}", run.events),
                        "halt,forever" if run.events.is_empty() => {}
                        _ => assert_eq!(run.events, raised, "{what}: {:?}", run.output),
                    }
                    assert_same_output(&what, &run.output, &jvm);
                    assert!(!kept(), "{what}");
                }
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// Every `Console` method that takes a format prints dates on a terminal as on the JVM.
#[test]
fn console_format_methods_format_dates_as_on_openjdk() {
    let fixture = ModalFixture::new("FormatDateConsole");
    let expected = converse_typed_ahead(fixture.command(None, "", &[]), true);
    assert!(expected.contains("2001-09-09"), "{expected:?}");
    for build in fixture.compiled(false) {
        let command = fixture.command(Some(build), "", &[]);
        assert_eq!(converse_typed_ahead(command, false), expected);
    }
}

/// All that appears on a terminal on which twelve lines were typed before the program started.
fn converse_typed_ahead(mut command: Command, jvm: bool) -> String {
    let (controller, terminal) = open_terminal();
    let mut controller = fs::File::from(controller);
    controller
        .write_all("typed\n".repeat(12).as_bytes())
        .expect("type");
    let shared = |file: &OwnedFd| Stdio::from(file.try_clone().expect("share the terminal"));
    command
        .env("LC_ALL", "C.UTF-8")
        .env("TZ", "UTC")
        .stdin(shared(&terminal))
        .stdout(shared(&terminal))
        .stderr(shared(&terminal));
    drop(terminal);
    dies_with_test(&mut command);
    // Each arm drops its command once the program runs: the terminal hangs up only once nobody
    // holds the program's side.
    if jvm {
        let mut command = oracle::Java::wrap(command);
        let child = command.spawn().expect("failed to run java");
        drop(command);
        let screen = Screen::new(controller).rest();
        assert!(
            child
                .wait_or_hang()
                .expect("java")
                .is_ok_and(|status| status.success()),
            "{screen}"
        );
        screen
    } else {
        let mut child = command.spawn().expect("failed to run the program");
        drop(command);
        let screen = Screen::new(controller).rest();
        assert!(
            child.wait().expect("the program ends").success(),
            "{screen}"
        );
        screen
    }
}
