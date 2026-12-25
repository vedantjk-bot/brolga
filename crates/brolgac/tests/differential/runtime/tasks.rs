//! Tasks: the stacks the one thread switches between, what the collector sees on them, and how
//! a program with tasks ends.
//!
//! Each fixture in `tests/fixtures/tasks` starts and counts its threads through `lib/Tasks`, which
//! uses only the public `Thread` API, so both sides compile the same classes. The JVM runs with
//! one carrier, so virtual threads run in FIFO order, and `jvm/TasksLaunch` runs the fixture's
//! `main` on a virtual thread too, as brolgac runs `main` as a task. `TaskRoots` alone calls the
//! library's `TestHooks`, which runs on the JVM as `jvm/brolga/internal/TestHooks`.

use std::{
    fs,
    os::unix::process::ExitStatusExt as _,
    path::PathBuf,
    process::{Command, Output},
};

use brolga_rt::limits::RUNTIME_STACK;
use brolgac::{
    OptConfig, Symbols,
    stack_check::{MAX_UNCHECKED_DEPTH, MAX_UNCHECKED_FRAME},
};
use tempfile::TempDir;

use super::super::common::{
    assert_fixture_parity_all_modes, assert_same_output, collect_files_with_ext,
    compile_program_to_executable_with_opts, dies_with_test, fixtures_dir, javac_class_dir,
    runtime_staticlib, stdlib_classes, test_build, under_asan,
};
use super::has_exited;
use crate::{
    oracle,
    platform::{self, on_linux},
    test_program::TestProgram,
};

const LAUNCHER: &str = "TasksLaunch";

fn tasks_dir() -> PathBuf {
    fixtures_dir().join("tasks")
}

/// A task fixture compiled for both sides.
pub(super) struct TaskProgram {
    name: &'static str,
    classes: TempDir,
    exe: PathBuf,
}

/// The fixture's classes and `Tasks`, without the JVM's `TestHooks` and the launcher, after the
/// library's.
pub(super) fn task_binaries(name: &str) -> (TempDir, Vec<Vec<u8>>) {
    let jvm = tasks_dir().join("jvm");
    let classes = javac_class_dir(&[
        tasks_dir().join(format!("{name}.java")),
        tasks_dir().join("lib/Tasks.java"),
        jvm.join(format!("{LAUNCHER}.java")),
        jvm.join("brolga/internal/TestHooks.java"),
    ]);
    let mut paths = Vec::new();
    collect_files_with_ext(classes.path(), "class", &mut paths);
    paths.retain(|p| {
        !p.starts_with(classes.path().join("brolga/internal"))
            && p.file_stem().is_some_and(|stem| stem != LAUNCHER)
    });
    paths.sort();
    let mut binaries = stdlib_classes().to_vec();
    binaries.extend(
        paths
            .iter()
            .map(|p| fs::read(p).expect("read a fixture class")),
    );
    (classes, binaries)
}

impl TaskProgram {
    fn build(name: &'static str) -> TaskProgram {
        Self::build_with(name, test_build(OptConfig::all_enabled()))
    }

    pub(super) fn build_with(name: &'static str, opt: OptConfig) -> TaskProgram {
        let (classes, binaries) = task_binaries(name);
        let exe = classes.path().join(name);
        compile_program_to_executable_with_opts(&binaries, name, runtime_staticlib(), &exe, opt)
            .unwrap_or_else(|e| panic!("compilation of {name} failed: {e}"));
        TaskProgram { name, classes, exe }
    }

    /// The names of the symbols the executable defines. It must keep its symbols.
    fn defined_symbols(&self) -> Vec<String> {
        use object::{Object, ObjectSymbol};
        let bytes = fs::read(&self.exe).expect("read the executable");
        let file = object::File::parse(&*bytes).expect("the executable is an object file");
        file.symbols()
            .filter(|s| s.is_definition())
            .map(|s| s.name().expect("a symbol name is UTF-8").to_owned())
            .collect()
    }

    fn jvm(&self, args: &[&str]) -> Output {
        self.java(args).output().expect("failed to invoke java")
    }

    fn jvm_command(&self, args: &[&str]) -> Command {
        self.java(args).into_command()
    }

    fn java(&self, args: &[&str]) -> oracle::Java {
        let mut java = oracle::java();
        java.arg("-cp")
            .arg(self.classes.path())
            .arg(LAUNCHER)
            .arg(self.name)
            .args(args);
        java
    }

    fn native(&self, args: &[&str], env: &[(&str, &str)]) -> Output {
        Command::new(&self.exe)
            .args(args)
            .envs(env.iter().copied())
            .test_output(&format!("{} {}", self.name, args.join(" ")))
    }

    /// Runs the program on both sides with `args` and compares status and both streams.
    pub(super) fn assert_parity(&self, args: &[&str]) {
        let what = format!("{} {}", self.name, args.join(" "));
        assert_same_output(&what, &self.native(args, &[]), &self.jvm(args));
    }

    /// As `assert_parity`, for a program that is meant to end with status 0: one that fails the
    /// same way on both sides would compare equal and show nothing.
    pub(super) fn assert_parity_and_success(&self, args: &[&str]) {
        let what = format!("{} {}", self.name, args.join(" "));
        let jvm = self.jvm(args);
        assert_eq!(
            jvm.status.code(),
            Some(0),
            "{what} fails on the JVM\n--- jvm stderr ---\n{}",
            String::from_utf8_lossy(&jvm.stderr),
        );
        assert_same_output(&what, &self.native(args, &[]), &jvm);
    }

    /// As `assert_parity`, with the native side run under `env`, once plain and once collecting
    /// on every allocation.
    fn assert_parity_plain_and_stress(&self, args: &[&str], env: &[(&str, &str)]) {
        let jvm = self.jvm(args);
        for stress in ["0", "1"] {
            let mut env = env.to_vec();
            env.push(("JRT_GC_STRESS", stress));
            let what = format!("{} {} {env:?}", self.name, args.join(" "));
            assert_same_output(&what, &self.native(args, &env), &jvm);
        }
    }
}

/// Tasks run in FIFO order, a start does not yield, a task catches its own stack overflow, and
/// an exception that escapes a task is printed while the others keep running.
#[test]
fn tasks_run_in_fifo_order_and_contain_their_failures() {
    TaskProgram::build("TaskOrder").assert_parity(&[]);
}

/// An array in the locals of a task in the ready queue, and an array whose last use is the
/// argument of a runtime call that switches, both survive another task's collections.
#[test]
fn suspended_tasks_keep_their_only_references_through_collections() {
    TaskProgram::build("TaskRoots").assert_parity(&[]);
}

/// What printing a task's exception throws is dropped without a word.
#[test]
fn a_task_failure_that_cannot_be_printed_is_dropped() {
    TaskProgram::build("TaskErrNull").assert_parity(&[]);
}

/// `exit` and `halt` from a task, shallow and deep, with and without a hook; and the end of
/// `main` by exit, halt, return and exception while tasks are ready.
#[test]
fn a_program_with_tasks_ends_as_the_jvm_does() {
    let program = TaskProgram::build("TaskEnd");
    for mode in [
        "exit",
        "exit-hook",
        "exit-deep",
        "exit-deep-hook",
        "halt",
        "halt-hook",
        "halt-deep-hook",
        "main-exit-hook",
        "main-halt-hook",
        "main-returns",
        "main-returns-hook",
        "main-throws-hook",
    ] {
        program.assert_parity(&[mode]);
    }
}

/// A task calls `exit` or `halt` while `main` is suspended 1,000 frames deep on the OS thread's
/// stack, each frame holding an array. The task and the hook collect while `main` is suspended,
/// so the collector walks `main`'s frames from the switch up; the process then ends on that
/// stack, below `main`'s abandoned frames.
#[test]
fn exit_or_halt_from_a_task_while_main_is_suspended_deep() {
    let program = TaskProgram::build("TaskEnd");
    for mode in ["main-deep-exit-hook", "main-deep-halt-hook"] {
        program.assert_parity(&[mode]);
    }
}

/// A task calls a chain of 15 methods that do not check, ending in a frame larger than an
/// unchecked one may be, which checks only after it is allocated. It calls the chain from 40
/// depths just above the one where it overflows, so the chain and that frame lie below the
/// task's limit when the check fails. The task catches `StackOverflowError` instead of stepping
/// over its guard page.
#[test]
fn a_large_frame_below_a_full_unchecked_chain_overflows_cleanly_on_a_task() {
    TaskProgram::build("TaskFrames").assert_parity(&[]);
}

/// A task calls `exit` inside a `synchronized` block, and the hook runs.
#[test]
fn exit_from_a_task_holding_a_lock_runs_the_hooks() {
    TaskProgram::build("TaskEndLocked").assert_parity(&[]);
}

/// A task 4,000 frames deep calls `exit`, and the hook task collects, then overflows its own
/// stack and catches the error before the process ends.
#[test]
fn a_deep_shutdown_with_a_hook_that_overflows_ends_as_the_jvm_does() {
    TaskProgram::build("TaskEnd").assert_parity(&["exit-deep-overflow-hook"]);
}

/// A task 400 frames deep initializes 24 classes that extend each other, so their initializers
/// nest 24 deep with the superclass first, and each initializer overflows and catches it.
#[test]
fn class_initialization_nested_deep_on_a_task_overflows_cleanly() {
    TaskProgram::build("TaskClinit").assert_parity(&[]);
}

/// Under an address space limit, starting tasks ends with `OutOfMemoryError`. The refused task is not published, the tasks that
/// started all run, and a later start succeeds. The JVM gives a virtual thread no stack of its
/// own to refuse, so this checks the native program alone. ASan reserves more address space
/// than the limit allows, so it is skipped there.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a refused allocation is forced with an address-space limit, which macOS rejects"
)]
fn a_refused_task_stack_throws_and_publishes_nothing() {
    if under_asan() {
        return;
    }
    let program = TaskProgram::build("TaskStartFail");
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 400000 && exec \"$0\"")
        .arg(&program.exe)
        .test_output("TaskStartFail");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{stdout}\n{stderr}", out.status);
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.len() == 4 && lines[0].starts_with("refused: ") && lines[0] != "refused: none",
        "no start was refused\n{stdout}\n{stderr}"
    );
    assert_eq!(
        lines[1..],
        [
            "live is started: true",
            "all ran: true",
            "a start after the refusal runs"
        ],
        "{stderr}"
    );
}

/// The JIT runs a task program three times in the test process. Each run registers the task runner
/// again, maps and pools stacks again, and ends with tasks still ready, so a reset that left a
/// registration, a stack or a record behind fails a later run.
#[test]
fn task_programs_run_again_after_each_jit_reset() {
    let (_classes, binaries) = task_binaries("TaskJit");
    for run in 0..3 {
        let (status, _) = brolgac::run_program_jit_with_opts(
            &binaries,
            "TaskJit",
            test_build(OptConfig::all_enabled()),
        )
        .unwrap_or_else(|e| panic!("JIT run {run} of TaskJit failed: {e}"));
        assert_eq!(status, 0, "JIT run {run} of TaskJit");
    }
}

/// What a run of a task program leaves in the high-water report, in bytes.
struct HighWater {
    /// The deepest any task's stack was written below its limit.
    deepest: usize,
    /// How far the limit lies above the guard page.
    limit_margin: usize,
    /// How far the floor lies above the guard page.
    floor_margin: usize,
}

/// Runs `program` with `BROLGA_STACK_SIZE` set to `size`, collecting on every allocation. Test
/// builds of the runtime write the high-water report.
fn run_measuring_stacks(program: &TaskProgram, size: &str) -> (Output, HighWater) {
    // ASan's fake stacks would move frames off the stack being measured.
    let asan = match std::env::var("ASAN_OPTIONS") {
        Ok(options) => format!("{options}:detect_stack_use_after_return=0"),
        Err(_) => "detect_stack_use_after_return=0".to_owned(),
    };
    let report = program.classes.path().join("high-water");
    let out = program.native(
        &[],
        &[
            ("BROLGA_STACK_SIZE", size),
            ("JRT_GC_STRESS", "1"),
            (
                "JRT_TASK_STACK_HIGH_WATER",
                report.to_str().expect("a UTF-8 path"),
            ),
            ("ASAN_OPTIONS", &asan),
        ],
    );
    assert!(
        out.status.success(),
        "{} at {size}: {}\n{}\n{}",
        program.name,
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let written = fs::read_to_string(&report).expect("the runtime writes the report at exit");
    let [deepest, limit_margin, floor_margin]: [usize; 3] = written
        .split(' ')
        .map(|n| n.parse().expect("the report holds three byte counts"))
        .collect::<Vec<_>>()
        .try_into()
        .expect("the report holds the depth and both margins");
    eprintln!(
        "{} at {size}: deepest write {deepest} bytes below the limit; the limit is \
         {limit_margin} and the floor {floor_margin} bytes above the guard",
        program.name
    );
    (
        out,
        HighWater {
            deepest,
            limit_margin,
            floor_margin,
        },
    )
}

/// The JVM's smallest thread stack, and the default size.
const STACK_SIZES: [&str; 2] = ["136k", "0"];

/// Code below a task's stack limit stays above the guard page. The fixtures overflow on tasks:
/// through a full chain of unchecked frames into a large checked one, inside class initializers
/// nested 24 deep, and in plain recursion.
#[test]
fn task_stacks_hold_the_deepest_path_below_a_check() {
    for name in ["TaskFrames", "TaskClinit", "TaskOrder"] {
        let program = TaskProgram::build(name);
        for size in STACK_SIZES {
            let (_, water) = run_measuring_stacks(&program, size);
            assert!(
                water.deepest < water.limit_margin,
                "{name} at {size}: {} bytes below the limit reach the guard page",
                water.deepest
            );
        }
    }
}

/// A checked frame of about 24 KB widens the floor margin past the fixed minimum, so the floor
/// holds that frame, a full unchecked chain and the runtime above the guard page. A task that
/// overflows through the frame catches the error.
#[test]
fn a_large_checked_frame_widens_the_task_floor_and_overflows_cleanly() {
    // The longs `TaskBigFrame` keeps live across its recursive call.
    const FRAME: usize = 3000 * size_of::<i64>();
    let below_floor = MAX_UNCHECKED_DEPTH * MAX_UNCHECKED_FRAME as usize + FRAME + RUNTIME_STACK;

    let program = TaskProgram::build("TaskBigFrame");
    program.assert_parity(&[]);
    for size in STACK_SIZES {
        let (out, water) = run_measuring_stacks(&program, size);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "overflowed\ndone\n",
            "{size}"
        );
        assert!(
            water.floor_margin >= below_floor,
            "{size}: the floor is {} bytes above the guard, under {below_floor}",
            water.floor_margin
        );
        assert!(
            water.deepest < water.limit_margin,
            "{size}: {} bytes below the limit reach the guard page",
            water.deepest
        );
    }
}

/// Tasks that are ready when the shutdown begins run beside the hooks, and by then `Runtime`
/// refuses to add or remove a hook. Neither side promises an order between the two tasks, so the
/// lines are compared sorted.
#[test]
fn a_task_cannot_change_the_hooks_once_the_shutdown_has_begun() {
    let program = TaskProgram::build("TaskHookFreeze");
    let observed = |out: &Output| {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut lines: Vec<String> = stdout.lines().map(str::to_owned).collect();
        lines.sort_unstable();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.code(), lines, stderr)
    };
    for mode in ["exit", "natural"] {
        let jvm = observed(&program.jvm(&[mode]));
        assert_eq!(
            jvm.1.len(),
            3,
            "{mode}: both tasks and the hook print: {jvm:?}"
        );
        assert_eq!(observed(&program.native(&[mode], &[])), jvm, "{mode}");
    }
}

/// A program that asks about tasks but starts none sees none live, and a yield returns at once.
#[test]
fn tasks_without_a_start_report_none_live() {
    TaskProgram::build("TaskNoStart").assert_parity(&[]);
}

/// A stop signal ends a program that waits on a socket, after its hooks: beside a thread in
/// `accept`, inside a `read` on the only thread, and beside a close that a helper thread is still
/// lingering in. `System.exit` ends it beside waiting threads too. No wait for I/O is reported
/// as a deadlock.
#[test]
fn a_program_that_waits_on_a_socket_ends_at_a_signal_as_on_openjdk() {
    let program = TaskProgram::build("SocketSignals");
    let ended = |output: &Output| {
        let by_signal = output.status.signal().map(|signal| 128 + signal);
        (
            String::from_utf8_lossy(&output.stdout).into_owned(),
            output.status.code().or(by_signal),
        )
    };
    for (mode, printed) in [
        ("accept", ""),
        ("accept-hook", "hook ran\n"),
        ("read", ""),
        ("read-hook", "hook ran\n"),
        ("linger-hook", "hook ran\n"),
        ("main-accept-hook", "hook ran\n"),
        ("hook-closes", "main: Socket closed\nhook ran\n"),
        ("hook-connects", "hook got 5\nhook ran\n"),
        ("write-hook", "hook ran\n"),
        ("connect-hook", "hook ran\n"),
    ] {
        if mode == "connect-hook"
            && !on_linux("Linux only: macOS resets a connection that a full queue has no room for")
        {
            continue;
        }
        let expected = (printed.to_owned(), Some(143));
        let jvm = signal_once_ready(program.jvm_command(&[mode]), |_| ());
        assert_eq!(ended(&jvm), expected, "{mode} on the JVM: {jvm:?}");
        let native = run_signalled_after(&program, &[mode], &[], |pid| {
            if mode == "linger-hook"
                && on_linux("needs a macOS port: threads are counted in `/proc/{pid}/task`")
            {
                let threads = fs::read_dir(format!("/proc/{pid}/task"))
                    .expect("the program runs")
                    .count();
                assert!(threads > 1, "a helper thread lingers in the close");
            }
        });
        assert_eq!(ended(&native), expected, "{mode}: {native:?}");
        assert_eq!(String::from_utf8_lossy(&native.stderr), "", "{mode}");
    }
    program.assert_parity(&["exit"]);
    program.assert_parity(&["daemon-write"]);
}

/// Runs `program` with `args`, sends SIGTERM once it prints "ready", and returns the rest of
/// standard output, the status and standard error.
fn run_until_signalled(program: &TaskProgram, args: &[&str], env: &[(&str, &str)]) -> Output {
    run_signalled_after(program, args, env, |_| ())
}

/// Runs `program` with `args`, and once it prints "ready" calls `before_signal` with its pid and
/// sends SIGTERM. Returns the rest of standard output, the status and standard error.
fn run_signalled_after(
    program: &TaskProgram,
    args: &[&str],
    env: &[(&str, &str)],
    before_signal: impl FnOnce(u32),
) -> Output {
    let mut cmd = Command::new(&program.exe);
    cmd.args(args).envs(env.iter().copied());
    signal_once_ready(cmd, before_signal)
}

/// Runs `cmd`, and once it prints "ready" calls `before_signal` with its pid and sends SIGTERM.
/// Returns the rest of standard output, the status and standard error.
fn signal_once_ready(mut cmd: Command, before_signal: impl FnOnce(u32)) -> Output {
    use std::io::{BufRead, Read};

    let mut child = dies_with_test(&mut cmd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start the program");
    let mut stdout = std::io::BufReader::new(child.stdout.take().expect("piped"));
    let rest = within_two_minutes(&child, &format!("{cmd:?}"), || {
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read ready");
        assert_eq!(line, "ready\n", "{cmd:?}");
        before_signal(child.id());
        let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
        // SAFETY: The child has not been reaped.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let mut rest = Vec::new();
        stdout.read_to_end(&mut rest).expect("read the rest");
        rest
    });
    let status = child.wait().expect("wait");
    let mut stderr = Vec::new();
    child
        .stderr
        .take()
        .expect("piped")
        .read_to_end(&mut stderr)
        .expect("read stderr");
    Output {
        status,
        stdout: rest,
        stderr,
    }
}

/// SIGTERM with a hook registered ends the process with 128 + 15 after the hook, when a
/// thread's poll sees it in a loop, with `main` ready shallow or 1,000 frames deep; when it
/// arrives while every thread waits; and when it often lands while the runtime makes a
/// `StackOverflowError`. `main` runs beside the hook, and a deep stack it returns through stays
/// whole. The JVM runs `main` beside the hooks too, or not at all on one carrier, and promises no
/// order, so only the native side runs.
#[test]
fn a_signal_runs_the_hooks_and_ends_with_its_status() {
    use std::os::unix::process::ExitStatusExt;

    let program = TaskProgram::build("ThreadSignals");
    let cases = [
        ("loop", true),
        ("main-deep", true),
        ("idle", false),
        ("overflow", false),
    ];
    for (mode, main_ready) in cases {
        let stress = if mode == "overflow" { "0" } else { "1" };
        let out = run_until_signalled(&program, &[mode], &[("JRT_GC_STRESS", stress)]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        // `main` runs beside the hook, and the process ends when the hook does, so `main` may
        // print first or not at all.
        let printed = stdout
            .strip_prefix("main resumed\n")
            .filter(|_| main_ready)
            .unwrap_or(&stdout);
        assert_eq!(
            (printed, out.status.code(), out.status.signal()),
            ("hook ran 1999000\n", Some(143), None),
            "{mode}: stderr {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// In a program whose threads run as tasks, a signal that arrives while library code runs waits
/// until the library returns to program code, so the hook sees every library object whole: a
/// map caught moving each entry to new bins, an atomic's update, a lock's queue. The JVM runs
/// the hook beside `main`, so only the native side runs.
#[test]
fn a_signal_waits_for_library_code_so_the_hook_sees_it_whole() {
    use std::os::unix::process::ExitStatusExt;

    let program = TaskProgram::build("SignalLibraryTasks");
    let found = format!("hook found {0} of {0}\n", 3 << 18);
    let cases = [
        ("map", found.as_str(), "0"),
        ("atomic", "hook updates match true\n", "1"),
        ("lock", "hook queued 3 of 3\n", "1"),
    ];
    for (mode, expected, stress) in cases {
        let out = run_until_signalled(&program, &[mode], &[("JRT_GC_STRESS", stress)]);
        assert_eq!(
            (
                String::from_utf8_lossy(&out.stdout).as_ref(),
                out.status.code(),
                out.status.signal()
            ),
            (expected, Some(143), None),
            "{mode}: stderr {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// A compute function that never ends spins on after a signal with its key reserved, and a hook
/// that writes the same key waits for good, as on the JVM.
#[test]
fn a_compute_function_spins_on_after_a_signal_with_its_key_reserved_as_on_openjdk() {
    let program = TaskProgram::build("SignalLibraryTasks");
    assert_runs_on_after_the_signal_as_on_openjdk(
        &program,
        &["compute"],
        Ready::Stdout,
        "hook writes",
        "hook writes\n",
    );
}

/// A hook that joins "main" after a signal lets "main" leave its loop and end, and the join
/// returns, with threads and without, as on the JVM.
#[test]
fn a_hook_that_joins_main_after_a_signal_returns_once_main_ends_as_on_openjdk() {
    use std::os::unix::process::ExitStatusExt;

    let cases: [(&str, &[&str], &str); 2] = [
        (
            "HookJoinsMain",
            &["signal"],
            "hook joined main, alive false\n",
        ),
        ("HookJoinsMainThreads", &[], "hook joined main\n"),
    ];
    for (name, args, printed) in cases {
        let program = TaskProgram::build(name);
        let jvm = signal_once_ready(program.jvm_command(args), |_| ());
        let native = run_until_signalled(&program, args, &[]);
        for (what, out) in [("jvm", jvm), ("native", native)] {
            assert_eq!(
                (
                    String::from_utf8_lossy(&out.stdout).as_ref(),
                    out.status.code(),
                    out.status.signal()
                ),
                (printed, Some(143), None),
                "{name} {what}: {out:?}"
            );
        }
    }
}

/// A hook that joins "main" after it returned finds it ended, as on the JVM. One that joins it
/// after `System.exit` waits for good on the JVM, and gets the deadlock report here.
#[test]
fn a_hook_that_joins_main_returns_after_main_returned_and_reports_after_exit() {
    let program = TaskProgram::build("HookJoinsMain");
    let jvm = program.jvm(&["return"]);
    let native = program.native(&["return"], &[]);
    assert_eq!(
        (
            native.status.code(),
            String::from_utf8_lossy(&native.stdout)
        ),
        (jvm.status.code(), String::from_utf8_lossy(&jvm.stdout)),
    );
    assert_eq!(
        String::from_utf8_lossy(&native.stdout),
        "ready\nmain returns\nhook joined main, alive false\n"
    );
    let exited = program.native(&["exit"], &[]);
    assert_eq!(String::from_utf8_lossy(&exited.stdout), "ready\n");
    assert_locations_start(
        &deadlock_lines(&exited),
        &[
            "  \"main\" #1 terminated (exit or signal)",
            "      at HookJoinsMain.main(HookJoinsMain.java:",
            "  \"hook\" #2 waiting to join \"main\" #1",
            "      at HookJoinsMain.lambda$main$0(HookJoinsMain.java:",
        ],
    );
}

/// An untimed `tryLock` takes a free fair lock past a thread still queued for it. The JVM may run
/// the released waiter at once, so it cannot be held in this state, and only the native side runs,
/// plain and collecting on every allocation.
#[test]
fn an_untimed_try_lock_takes_a_free_fair_lock_past_a_queued_thread() {
    let program = TaskProgram::build("LocksBarge");
    for stress in ["0", "1"] {
        let out = program.native(&[], &[("JRT_GC_STRESS", stress)]);
        assert_eq!(
            (
                String::from_utf8_lossy(&out.stdout).as_ref(),
                out.status.code()
            ),
            (
                "b queued true, lock free true, untimed tryLock true, b still queued true\n",
                Some(0)
            ),
            "stress {stress}"
        );
    }
}

/// A hook starts a thread during the shutdown, and yields until that thread has run and ended.
#[test]
fn a_hook_starts_a_thread_and_waits_for_its_end() {
    TaskProgram::build("TaskHookLive").assert_parity(&[]);
}

/// The last thread that is not a daemon ends, and the hooks' task takes its id: the ending thread
/// switches to that new task rather than mistaking it for itself.
#[test]
fn the_hooks_task_may_take_the_id_of_the_thread_whose_end_starts_it() {
    TaskProgram::build("TaskHookIdReuse").assert_parity(&[]);
}

/// A second `exit`, from a hook shallow or at the bottom of its stack, blocks only that hook. The
/// other hook runs on a thread of its own and halts the process.
#[test]
fn a_second_exit_from_a_hook_leaves_the_remaining_hooks_runnable() {
    let program = TaskProgram::build("TaskHookExit");
    for args in [&[][..], &["deep"][..]] {
        program.assert_parity(args);
    }
}

/// Monitors exclude each other across switches: synchronized methods and blocks, class literals,
/// lock-only locals, arrays and large objects as locks, and exceptions that leave each kind of
/// section, a stack overflow and an implicit null exception included.
#[test]
fn monitors_exclude_across_switches_and_exceptions_release_them() {
    TaskProgram::build("TaskMonitors").assert_parity(&[]);
}

/// A lock entered again, below and past the count the header word holds, is released by its
/// outermost exit and no earlier.
#[test]
fn a_reentered_lock_is_released_only_by_its_outermost_exit() {
    TaskProgram::build("TaskReentry").assert_parity_plain_and_stress(&[], &[]);
}

/// `wait`, `notify` and `notifyAll` between tasks, a collection while a notified waiter waits
/// for its grant, timed waits, and the exceptions of calls made without the monitor.
#[test]
fn wait_and_notify_between_tasks_match_the_jvm() {
    TaskProgram::build("TaskWaitNotify").assert_parity(&[]);
}

/// A field that only constructors store to is reloaded after a switch, at a yield and at a
/// contended `monitorenter`, once the constructor has published `this`.
#[test]
fn a_field_a_constructor_publishes_is_reloaded_after_a_switch() {
    TaskProgram::build("TaskStable").assert_parity(&[]);
}

/// A program that starts no task but waits on a monitor runs as a task, so `wait`, `holdsLock`
/// and the unowned `notify` behave as on the JVM, and the checks of a pending interrupt, the
/// owner, the arguments and a null receiver come in the JVM's order.
#[test]
fn a_program_that_waits_without_tasks_matches_the_jvm() {
    TaskProgram::build("WaitWithoutTasks").assert_parity(&[]);
}

/// An interrupt from another task ends a timed wait with `InterruptedException`, which clears
/// the status, after the waiter takes the monitor back.
#[test]
fn an_interrupt_ends_a_wait_in_another_thread() {
    TaskProgram::build("TaskWake").assert_parity(&[]);
}

/// A held object stays live with what it references, plain and under stress, where no exit of
/// its lock is reachable: a thin lock and an inflated one on a large object.
#[test]
fn a_lock_held_with_no_reachable_exit_keeps_its_object() {
    let program = TaskProgram::build("HeldWithoutUse");
    for mode in ["thin", "inflated"] {
        program.assert_parity_plain_and_stress(&[mode], &[]);
    }
}

/// A task suspended while it holds a lock keeps the lock's object through main's collections,
/// plain and under stress: a thin lock counted in the task's saved count, and an inflated one
/// released into a timed wait and taken back, whose array keeps its contents.
#[test]
fn a_lock_held_by_a_suspended_task_keeps_its_object() {
    let program = TaskProgram::build("HeldWhileSuspended");
    for mode in ["parked", "wait"] {
        program.assert_parity_plain_and_stress(&[mode], &[]);
    }
}

/// Released locks are not roots: 2,000 hashed and locked arrays of 100 KB, each dropped after its
/// block, fit an 8 MiB heap, plain and under stress.
#[test]
fn a_released_lock_does_not_keep_its_object() {
    TaskProgram::build("ReleasedNotRoot")
        .assert_parity_plain_and_stress(&[], &[("BROLGA_MAX_HEAP", "8m")]);
}

/// A started thread that has not run yet, referenced only from the scheduler's slot, survives
/// main's collections, plain and under stress.
#[test]
fn a_task_s_thread_is_kept_by_its_slot_alone() {
    TaskProgram::build("ThreadSlotRoot").assert_parity_plain_and_stress(&[], &[]);
}

/// A shutdown hook's collections keep a lock that `main` holds in an endless loop when SIGTERM
/// arrives, plain and under stress. The JVM ends with status 143 after the hook.
#[test]
fn a_lock_held_when_a_signal_runs_the_hooks_keeps_its_object() {
    use std::io::{BufRead, Read};
    use std::os::unix::process::ExitStatusExt;

    let program = TaskProgram::build("HeldAtSignal");
    for stress in ["0", "1"] {
        let mut child = dies_with_test(&mut Command::new(&program.exe))
            .env("JRT_GC_STRESS", stress)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("start the program");
        let mut stdout = std::io::BufReader::new(child.stdout.take().expect("piped"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read the first line");
        assert_eq!(line, "true\n", "stress {stress}");
        let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
        // SAFETY: The child has not been reaped.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let mut rest = String::new();
        stdout.read_to_string(&mut rest).expect("read the rest");
        let status = child.wait().expect("wait");
        let mut err = String::new();
        child
            .stderr
            .take()
            .expect("piped")
            .read_to_string(&mut err)
            .expect("read stderr");
        assert_eq!(
            (rest.as_str(), status.code(), status.signal()),
            ("hook\n", Some(143), None),
            "stress {stress}: stderr {err}"
        );
    }
}

/// Runs `program` with `args`, reads standard error up to its "ready" line, and sends SIGTERM:
/// at once, or, with `on_output`, once its print waits on a full pipe, and then reads the hook's
/// "hook starts" before standard output. Returns standard output, the status, and the rest of
/// standard error.
fn run_signalled_after_ready(
    program: &TaskProgram,
    args: &[&str],
    env: &[(&str, &str)],
    on_output: bool,
) -> Output {
    let mut cmd = Command::new(&program.exe);
    cmd.args(args).envs(env.iter().copied());
    signalled_after_ready(cmd, args, on_output)
}

/// [`run_signalled_after_ready`] for `cmd`, which runs the program with `args`.
fn signalled_after_ready(mut cmd: Command, args: &[&str], on_output: bool) -> Output {
    use std::io::{BufRead, Read};

    let mut child = dies_with_test(&mut cmd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start the program");
    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = std::io::BufReader::new(child.stderr.take().expect("piped"));
    let mut line = String::new();
    stderr.read_line(&mut line).expect("read ready");
    assert_eq!(line, "ready\n", "{args:?}");
    if on_output {
        wait_until_the_print_waits(&stdout, child.id(), args);
    }
    let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
    // SAFETY: The child has not been reaped.
    assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
    if on_output {
        // The hook has started before the test makes room for the print.
        line.clear();
        stderr.read_line(&mut line).expect("read the hook's start");
        assert_eq!(line, "hook starts\n", "{args:?}");
    }
    let mut out = Vec::new();
    stdout.read_to_end(&mut out).expect("read standard output");
    let mut err = Vec::new();
    stderr.read_to_end(&mut err).expect("read standard error");
    let status = child.wait().expect("wait");
    Output {
        status,
        stdout: out,
        stderr: err,
    }
}

/// Returns once the child's standard output pipe is full and the child sleeps, so that the print
/// filling the pipe is waiting for room. A child still running would find room once the test
/// reads, and never wait.
fn wait_until_the_print_waits(stdout: &std::process::ChildStdout, pid: u32, args: &[&str]) {
    use std::{
        os::fd::{AsFd, AsRawFd},
        time::{Duration, Instant},
    };

    let fd = stdout.as_raw_fd();
    let capacity = platform::pipe_capacity(stdout.as_fd());
    let sleeping = || platform::process_state(pid).expect("the program runs") == 'S';
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let mut queued: libc::c_int = 0;
        // SAFETY: `fd` is the open read end of the child's standard output, and `FIONREAD`
        // writes one `int`.
        let asked = unsafe { libc::ioctl(fd, libc::FIONREAD, &raw mut queued) };
        assert_eq!(asked, 0);
        if usize::try_from(queued).expect("a byte count") >= capacity && sleeping() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{args:?} does not wait on a full pipe"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A print to `System.out` that waits for a reader when a signal comes keeps waiting, holding
/// the stream, while the hook runs. The line is longer than a pipe holds and the test signals
/// once the program sleeps on the full pipe, so the print waits, whatever the load. The hook
/// builds its line, then waits for the stream, which the print releases once the test has read
/// past it after the hook started. The hook's line follows the whole of the long one, and the
/// process ends with 128 + 15, as on OpenJDK 25.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a full pipe is measured with `F_GETPIPE_SZ`"
)]
fn a_signal_while_a_print_waits_for_room_finishes_the_print_before_the_hook_prints_as_on_openjdk() {
    let program = TaskProgram::build("SignalInPrint");
    let args = ["write"];
    let jvm = signalled_after_ready(program.jvm_command(&args), &args, true);
    let whole = format!("{}\nhook false\n", "x".repeat(1 << 20));
    assert!(jvm.stdout == whole.as_bytes(), "{:?}", jvm.status);
    for stress in ["0", "1"] {
        let out = run_signalled_after_ready(&program, &args, &[("JRT_GC_STRESS", stress)], true);
        assert_same_output(&format!("SignalInPrint write, stress {stress}"), &out, &jvm);
    }
}

/// A yielding hook cannot consume the waiting writer's slice after the pipe is drained.
/// The polling control exercises the same long sort without a voluntary yield.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a full pipe is measured with `F_GETPIPE_SZ`"
)]
fn a_yielding_hook_leaves_a_waiting_writer_a_slice_as_on_openjdk() {
    yielding_hook_leaves_writer_a_slice(OptConfig::all_enabled());
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a full pipe is measured with `F_GETPIPE_SZ`"
)]
fn a_yielding_hook_leaves_a_waiting_writer_a_slice_without_java_optimization() {
    yielding_hook_leaves_writer_a_slice(OptConfig::disabled());
}

fn yielding_hook_leaves_writer_a_slice(opt: OptConfig) {
    use std::os::unix::process::ExitStatusExt;

    let expected = format!("{}\n", "x".repeat(1 << 18));
    for mode in ["polls", "yields"] {
        let args = [mode];
        let program = TaskProgram::build("SignalInPrint");
        let jvm = signalled_after_ready(program.jvm_command(&args), &args, true);
        assert_eq!(jvm.status.code(), Some(143), "JVM {mode}: {jvm:?}");
        assert_eq!(jvm.status.signal(), None, "JVM {mode}: {jvm:?}");
        assert_eq!(jvm.stdout, expected.as_bytes(), "JVM {mode}");
        assert_eq!(jvm.stderr, b"saw\n", "JVM {mode}");
        let what = format!("SignalInPrint {mode}, {opt:?}");
        let native = TaskProgram::build_with("SignalInPrint", test_build(opt.clone()));
        let out = run_signalled_after_ready(&native, &args, &[], true);
        assert_eq!(
            out.stdout.len(),
            jvm.stdout.len(),
            "{what}: wrote {} bytes; stderr {}",
            out.stdout.len(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_same_output(&what, &out, &jvm);
    }
}

/// A print that waits for a reader who never comes does not keep a signal from the hooks: the
/// thread keeps waiting inside the print, and a hook that prints only to standard error runs,
/// after which the process ends with 128 + 15. The JVM does the same.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a full pipe is measured with `F_GETPIPE_SZ`"
)]
fn a_signal_while_a_print_waits_for_a_reader_who_never_comes_runs_the_hooks() {
    use std::{
        io::{BufRead, Read},
        os::unix::process::ExitStatusExt,
        time::{Duration, Instant},
    };

    let program = TaskProgram::build("SignalInPrint");
    for stress in ["0", "1"] {
        let mut child = dies_with_test(&mut Command::new(&program.exe))
            .arg("stuck")
            .env("JRT_GC_STRESS", stress)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("start the program");
        let stdout = child.stdout.take().expect("piped");
        let mut stderr = std::io::BufReader::new(child.stderr.take().expect("piped"));
        let mut line = String::new();
        stderr.read_line(&mut line).expect("read ready");
        assert_eq!(line, "ready\n");
        wait_until_the_print_waits(&stdout, child.id(), &["stuck"]);
        let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
        // SAFETY: The child has not been reaped.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let deadline = Instant::now() + Duration::from_secs(60);
        let status = loop {
            if let Some(status) = child.try_wait().expect("wait") {
                break status;
            }
            if Instant::now() > deadline {
                child.kill().expect("kill");
                panic!("stress {stress}: SIGTERM did not end a print that waits for good");
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let mut err = String::new();
        stderr
            .read_to_string(&mut err)
            .expect("read standard error");
        drop(stdout);
        assert_eq!(
            (err.as_str(), status.code(), status.signal()),
            ("hook false\n", Some(143), None),
            "stress {stress}"
        );
    }
}

/// A signal while a printed argument's `toString` loops leaves the thread looping there:
/// `println(Object)` and `print(Object)` convert the argument before the print begins, as the
/// JVM does, so the thread holds nothing of the stream's and the hook prints.
#[test]
fn a_signal_in_a_printed_argument_s_to_string_leaves_the_stream_to_the_hook() {
    let program = TaskProgram::build("SignalInPrint");
    for mode in ["tostring", "print"] {
        let out = run_signalled_after_ready(&program, &[mode], &[], false);
        assert_eq!(
            (
                String::from_utf8_lossy(&out.stdout).as_ref(),
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).as_ref()
            ),
            ("hook false\n", Some(143), ""),
            "{mode}"
        );
    }
}

/// Program code that spins under a library lock runs on after a signal, still holding the lock:
/// a `printf` argument's `toString`, which the formatter calls with the stream's lock held as on
/// the JVM, or a `Vector.removeIf` callback. A hook that wants the lock waits for good, as on the
/// JVM.
#[test]
fn program_code_under_a_library_lock_runs_on_after_a_signal_as_on_openjdk() {
    let program = TaskProgram::build("SignalInPrint");
    for mode in ["format", "vector"] {
        assert_runs_on_after_the_signal_as_on_openjdk(
            &program,
            &[mode],
            Ready::Stderr,
            "hook starts",
            "",
        );
    }
}

/// A synchronized method whose body cannot throw gets no exit-and-rethrow handler, since nothing
/// would reach it, and builds with the optimizer on as well as off.
#[test]
fn synchronized_methods_that_cannot_throw_match_the_jvm() {
    TaskProgram::build("SyncNoThrow").assert_parity(&[]);
}

/// The functions the synchronized-method wrapper changes are verified right after it, with the
/// optimizer on and off, so a wrapper that leaves a block nothing reaches fails the build.
#[test]
fn a_broken_synchronized_wrapper_is_caught_with_the_optimizer_on_or_off() {
    let (classes, binaries) = task_binaries("SyncNoThrow");
    let exe = classes.path().join("SyncNoThrow");
    for opt in [OptConfig::disabled(), OptConfig::all_enabled()] {
        let err = brolgac::testing::compile_program_removing(
            &binaries,
            "SyncNoThrow",
            runtime_staticlib(),
            &exe,
            opt.clone(),
            brolgac::testing::WrongAnalysis {
                keep_unreached_sync_handlers: true,
                ..Default::default()
            },
        )
        .err()
        .unwrap_or_else(|| panic!("a kept handler nothing reaches fails the build: {opt:?}"));
        let message = err.to_string();
        assert!(
            message.contains("after synchronized-method wrapping")
                && message.contains("has blocks its entry cannot reach"),
            "{opt:?}: {message}"
        );
    }
}

/// Locks in a program that starts no task are null checks, and it behaves as the JVM does, also
/// when it uses `Thread` or the library's locks and synchronized classes. It links neither the
/// task paths nor the runner, so none of the scheduler's decisions; a program that starts a task,
/// registers a shutdown hook, or only waits, links both. Only one that can register a hook links
/// the paths that wait while the hooks run. The tests' runtime keeps debug
/// assertions, whose throw guard names every runtime entry, so the entries themselves stay linked
/// here.
/// Under AddressSanitizer every instrumented global is registered at startup and stays linked,
/// so only the second half holds there.
#[test]
fn only_a_program_that_reaches_the_runner_links_the_scheduler() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let runner = |symbol: &str| symbol.contains("lang_Thread___5f_5fjrtRun");
    let tables = ["JRT_TASK_PATHS", "JRT_HOOK_TASK_PATHS"];
    // The runner is found by a part of its name. A table is its whole name.
    let tables_named =
        on_linux("needs a macOS port: the task tables are matched by their ELF names");
    let scheduler = |symbol: &str| tables_named && tables.contains(&symbol) || runner(symbol);
    for name in [
        "LocksWithoutTasks",
        "LibraryLocksWithoutTasks",
        "ThreadWithoutTasks",
        "FuturesWithoutTasks",
        "LatchesWithoutTasks",
        "CopyOnWriteWithoutTasks",
        "ConcurrentLinkedWithoutTasks",
        "BlockingQueuesWithoutTasks",
        "PoolWithoutTasks",
        "SkipListWithoutTasks",
        "AddersWithoutTasks",
        "SplittableRandomWithoutTasks",
        "CompletionServiceWithoutTasks",
        "AtomicPairsWithoutTasks",
    ] {
        let one = TaskProgram::build_with(name, kept.clone());
        one.assert_parity_and_success(&[]);
        let linked: Vec<String> = one
            .defined_symbols()
            .into_iter()
            .filter(|s| scheduler(s))
            .collect();
        assert!(
            linked.is_empty() || under_asan(),
            "{name}, a program without tasks, links {linked:?}"
        );
    }
    for (name, table) in [
        ("WaitWithoutTasks", "JRT_TASK_PATHS"),
        ("TaskMonitors", "JRT_TASK_PATHS"),
        ("HookLocksHeldByMain", "JRT_HOOK_TASK_PATHS"),
    ] {
        let symbols = TaskProgram::build_with(name, kept.clone()).defined_symbols();
        let linked: Vec<&str> = tables
            .into_iter()
            .filter(|table| symbols.iter().any(|s| s == table))
            .collect();
        assert!(
            !tables_named || linked == [table] || under_asan() && linked.contains(&table),
            "{name} links the task paths {linked:?}"
        );
        assert!(
            symbols.iter().any(|s| runner(s)),
            "{name} does not link the runner; runners: {:?}",
            symbols
                .iter()
                .filter(|s| s.contains("jrtRun"))
                .collect::<Vec<_>>()
        );
    }
}

/// A frame that stays live while other tasks run, and every place the running thread changes,
/// sees its own thread, lock ownership and thread-local values.
#[test]
fn the_current_thread_is_the_frames_own_across_every_switch() {
    assert_fixture_parity_all_modes("CurrentThreadSwitches", &[]);
}

/// Each task's `Thread.currentThread()` is a virtual thread of its own, the same object across
/// suspensions, with its own interrupt status.
#[test]
fn each_task_has_a_thread_of_its_own() {
    TaskProgram::build("TaskCurrentThread").assert_parity(&[]);
}

/// Two requesters behind a direct, superclass and default-interface initialization that
/// succeeds or fails, an `Error` kept by identity, a cycle on one task, a collection during an
/// initialization, and fresh later errors with one recorded cause.
#[test]
fn a_class_another_task_initializes_is_waited_for() {
    TaskProgram::build("TaskClassInit").assert_parity(&[]);
}

/// A waiter for a class initialization is interrupted, keeps waiting, and keeps its status.
#[test]
fn a_class_initialization_wait_keeps_an_interrupt() {
    TaskProgram::build("TaskClassInitWaits").assert_parity(&[]);
}

/// Tasks that wait for each other's class initializations, and `main` behind them, get the
/// deadlock report, naming each thread and each class. The JVM waits for good, so only the
/// native side runs.
#[test]
fn a_cross_task_initialization_cycle_is_reported_as_a_deadlock() {
    let program = TaskProgram::build("TaskInitCycle");
    let out = program.native(&[], &[]);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "main needs P\n");
    let lines = deadlock_lines(&out);
    assert_eq!(
        lines,
        [
            "  \"main\" #1 waiting for class initialization of TaskInitCycle$P",
            "      at TaskInitCycle.main(TaskInitCycle.java:30)",
            "  #2 waiting for class initialization of TaskInitCycle$Q",
            "      at TaskInitCycle$P.<clinit>(TaskInitCycle.java:12)",
            "  #3 waiting for class initialization of TaskInitCycle$P",
            "      at TaskInitCycle$Q.<clinit>(TaskInitCycle.java:21)",
        ],
    );
}

/// The deadlock report's lines after its first. Threads come in the order of their task ids.
fn deadlock_lines(out: &Output) -> Vec<String> {
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let err = String::from_utf8_lossy(&out.stderr);
    let mut lines: Vec<String> = err.lines().map(str::to_owned).collect();
    assert_eq!(
        lines.first().map(String::as_str),
        Some("Deadlock: no runnable threads"),
        "{err}"
    );
    lines.remove(0);
    lines
}

/// The deadlock report names each thread as a thread dump does, says what it waits for and who
/// holds a lock it wants, and gives the innermost frame of the program's where it waits. A thread
/// waiting for a `ReentrantLock` shows as parked. The JVM waits for good, so only the native side
/// runs, plain and collecting on every allocation.
#[test]
fn the_deadlock_report_names_each_thread_and_what_it_waits_for() {
    let program = TaskProgram::build("DeadlockReport");
    let cases: [(&str, &[&str]); 7] = [
        (
            "monitors",
            &[
                "  \"main\" #1 waiting to join \"a\" #2",
                "      at DeadlockReport.main(DeadlockReport.java:63)",
                "  \"a\" #2 blocked entering monitor of DeadlockReport$Right (held by \"b\" #3)",
                "      at DeadlockReport.lambda$main$0(DeadlockReport.java:42)",
                "  \"b\" #3 blocked entering monitor of DeadlockReport$Left (held by \"a\" #2)",
                "      at DeadlockReport.lambda$main$1(DeadlockReport.java:50)",
                "  \"worker\" #4 parked",
                "      at DeadlockReport.lambda$main$2(DeadlockReport.java:58)",
                "  #5 parked",
                "      at DeadlockReport.lambda$main$3(DeadlockReport.java:61)",
            ],
        ),
        (
            "wait",
            &[
                "  \"main\" #1 waiting in Object.wait on DeadlockReport$Left",
                "      at DeadlockReport.main(DeadlockReport.java:67)",
            ],
        ),
        // The thread's return is what leaves nothing runnable.
        (
            "ended",
            &[
                "  \"main\" #1 waiting in Object.wait on DeadlockReport$Left",
                "      at DeadlockReport.main(DeadlockReport.java:134)",
            ],
        ),
        (
            "method",
            &[
                "  \"main\" #1 waiting to join \"t\" #2",
                "      at DeadlockReport.main(DeadlockReport.java:76)",
                "  \"t\" #2 blocked entering monitor of DeadlockReport$Left (held by \"main\" #1)",
                "      at DeadlockReport$Left.touch(DeadlockReport.java:23)",
            ],
        ),
        (
            "join",
            &[
                "  \"main\" #1 waiting to join \"main\" #1",
                "      at DeadlockReport.main(DeadlockReport.java:85)",
                "  \"x\" #2 waiting to join \"y\" #3",
                "      at DeadlockReport.join(DeadlockReport.java:204)",
                "  \"y\" #3 waiting to join \"x\" #2",
                "      at DeadlockReport.join(DeadlockReport.java:204)",
            ],
        ),
        (
            "exit",
            &[
                "  \"main\" #1 waiting to join \"worker\" #3",
                "      at DeadlockReport.main(DeadlockReport.java:100)",
                "  \"worker\" #3 terminated (exit or signal)",
                "      at DeadlockReport.lambda$main$8(DeadlockReport.java:96)",
                "  \"hook\" #2 blocked entering monitor of DeadlockReport$Left (held by \"worker\" #3)",
                "      at DeadlockReport.lambda$main$7(DeadlockReport.java:90)",
            ],
        ),
        (
            "locks",
            &[
                "  \"main\" #1 waiting to join \"a\" #2",
                "      at DeadlockReport.main(DeadlockReport.java:109)",
                "  \"a\" #2 parked",
                "      at DeadlockReport.lockBoth(DeadlockReport.java:198)",
                "  \"b\" #3 parked",
                "      at DeadlockReport.lockBoth(DeadlockReport.java:198)",
            ],
        ),
    ];
    for stress in ["0", "1"] {
        let env = [("JRT_GC_STRESS", stress)];
        for (mode, expected) in cases {
            let out = program.native(&[mode], &env);
            assert!(out.stdout.is_empty(), "{mode}: {out:?}");
            assert_eq!(deadlock_lines(&out), expected, "{mode}, stress {stress}");
        }

        // A method reference has no frame of the program's, so the line is the library's.
        let out = program.native(&["park"], &env);
        assert_locations_start(
            &deadlock_lines(&out),
            &[
                "  \"main\" #1 waiting to join \"parked\" #2",
                "      at DeadlockReport.main(DeadlockReport.java:87)",
                "  \"parked\" #2 parked",
                "      at java.base/java.util.concurrent.locks.LockSupport.",
            ],
        );
    }
}

/// Each line equals the expected one, or starts with it where it ends before a line number.
fn assert_locations_start(lines: &[String], expected: &[&str]) {
    assert_eq!(lines.len(), expected.len(), "{lines:?}");
    for (line, expected) in lines.iter().zip(expected) {
        if expected.ends_with(['.', ':']) {
            assert!(line.starts_with(expected), "{lines:?}");
        } else {
            assert_eq!(line, expected, "{lines:?}");
        }
    }
}

/// While one thread sleeps, threads blocked in every other way are no deadlock: the report
/// waits for no timer to be live.
#[test]
fn a_sleeping_thread_holds_off_the_deadlock_report() {
    TaskProgram::build("DeadlockReport").assert_parity_plain_and_stress(&["sleeper"], &[]);
}

/// A signal does not stop a thread whose loop polls: the worker spins on under the lock the hook
/// wants, and the hook waits for good, as on the JVM.
#[test]
fn a_hook_waiting_for_the_lock_of_a_thread_that_spins_on_waits_as_on_openjdk() {
    let program = TaskProgram::build("DeadlockReport");
    assert_runs_on_after_the_signal_as_on_openjdk(
        &program,
        &["signal"],
        Ready::Stdout,
        "hook starts",
        "hook starts\n",
    );
}

/// A hook that waits for a lock `main` returned holding gets the deadlock report, since no thread
/// can release it. The JVM waits for good.
#[test]
fn a_hook_waiting_for_a_lock_main_returned_holding_is_a_deadlock() {
    let program = TaskProgram::build("HookLocksHeldByMain");
    for stress in ["0", "1"] {
        let out = program.native(&[], &[("JRT_GC_STRESS", stress)]);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "main returns\n",
            "stress {stress}"
        );
        assert_locations_start(
            &deadlock_lines(&out),
            &[
                "  \"hook\" #2 parked",
                "      at HookLocksHeldByMain.lambda$main$0(HookLocksHeldByMain.java:",
            ],
        );
    }
}

/// Where the program prints "ready".
#[derive(Clone, Copy)]
enum Ready {
    Stdout,
    Stderr,
}

/// Runs `program` with `args` on the JVM and natively, plain and collecting on every allocation,
/// and sends SIGTERM once it prints "ready". Each prints `marker` from its hook, on the stream
/// that printed "ready", which shows the signal was seen; it must still run a second later, and
/// print `printed` on standard output after "ready".
fn assert_runs_on_after_the_signal_as_on_openjdk(
    program: &TaskProgram,
    args: &[&str],
    ready: Ready,
    marker: &str,
    printed: &str,
) {
    let mut runs = vec![("jvm".to_owned(), program.jvm_command(args))];
    for stress in ["0", "1"] {
        let mut cmd = Command::new(&program.exe);
        cmd.args(args).env("JRT_GC_STRESS", stress);
        runs.push((format!("stress {stress}"), cmd));
    }
    for (what, cmd) in runs {
        let (running, out) = running_after_signal(cmd, ready, marker);
        assert!(running, "{what} {args:?} ended: {out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            printed,
            "{what} {args:?}: {out:?}"
        );
    }
}

/// Runs `cmd`, sends SIGTERM once it prints "ready", waits for it to print `marker` on the same
/// stream, and kills it a second later if it still runs. Returns whether it still ran, with its
/// output after "ready".
fn running_after_signal(mut cmd: Command, ready: Ready, marker: &str) -> (bool, Output) {
    use std::io::{BufRead, Read};

    let mut child = dies_with_test(&mut cmd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start the program");
    let mut stdout = std::io::BufReader::new(child.stdout.take().expect("piped"));
    let mut stderr = std::io::BufReader::new(child.stderr.take().expect("piped"));
    let mut seen = String::new();
    let what = format!("{cmd:?}");
    let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
    let (running, mut out, mut err) = within_two_minutes(&child, &what, || {
        let stream: &mut dyn BufRead = match ready {
            Ready::Stdout => &mut stdout,
            Ready::Stderr => &mut stderr,
        };
        let mut line = String::new();
        stream.read_line(&mut line).expect("read ready");
        assert_eq!(line, "ready\n", "{what}");
        // SAFETY: The child has not been reaped.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        loop {
            let mut line = String::new();
            let read = stream.read_line(&mut line).expect("read the hook's marker");
            assert!(
                read > 0,
                "{what} ended before its hook printed {marker:?}: {seen:?}"
            );
            seen.push_str(&line);
            if line.strip_suffix('\n') == Some(marker) {
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
        let running = !has_exited(pid, false);
        if running {
            // SAFETY: The child has not been reaped.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGKILL) }, 0);
        }
        let mut out = Vec::new();
        stdout.read_to_end(&mut out).expect("read standard output");
        let mut err = Vec::new();
        stderr.read_to_end(&mut err).expect("read standard error");
        (running, out, err)
    });
    let mut before = seen.into_bytes();
    match ready {
        Ready::Stdout => {
            before.append(&mut out);
            out = before;
        }
        Ready::Stderr => {
            before.append(&mut err);
            err = before;
        }
    }
    let status = child.wait().expect("wait");
    (
        running,
        Output {
            status,
            stdout: out,
            stderr: err,
        },
    )
}

/// Ctrl-C at a prompt with half a line typed, in a program whose hook reads the same reader. A
/// program with a hook runs as tasks even when it starts no thread, so its library locks are
/// real. `main` waits in `readLine` holding the reader's lock when the signal comes, and keeps
/// waiting while the hook runs. The hook's `readLine` waits for that lock. Once the rest of the
/// line comes, `main` finishes it and the hook reads the next, as on OpenJDK 25: never the half
/// line, and never the empty buffer behind it. Both end with 128 + 15. Plain and collecting on
/// every allocation, which the hook's allocations do while `main` waits with the buffer it reads
/// into.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a pipe's writing end does not count its unread bytes there"
)]
fn a_signal_at_a_prompt_lets_main_finish_its_line_before_the_hook_reads_the_next_as_on_openjdk() {
    use std::io::{BufRead, Read, Write};

    let program = TaskProgram::build("HookSharedReader");
    let mut runs = vec![("jvm".to_owned(), program.jvm_command(&[]))];
    for stress in ["0", "1"] {
        let mut cmd = Command::new(&program.exe);
        cmd.env("JRT_GC_STRESS", stress);
        runs.push((format!("stress {stress}"), cmd));
    }
    let mut outputs = Vec::new();
    for (what, mut cmd) in runs {
        let mut child = dies_with_test(&mut cmd)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("start the program");
        let mut stdout = std::io::BufReader::new(child.stdout.take().expect("piped"));
        let mut stderr = std::io::BufReader::new(child.stderr.take().expect("piped"));
        let mut stdin = child.stdin.take().expect("piped");
        let rest = within_two_minutes(&child, "HookSharedReader", || {
            let mut line = String::new();
            stdout.read_line(&mut line).expect("read ready");
            assert_eq!(line, "ready\n");
            stdin.write_all(b"abc").expect("write half a line");
            stdin.flush().expect("flush the half line");
            // The program has read all three bytes and waits for the rest of the line.
            wait_until_read(&stdin);
            wait_until_sleeping(child.id());
            let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
            // SAFETY: The child has not been reaped.
            assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
            // The rest of the line comes once the hook has started.
            line.clear();
            stderr.read_line(&mut line).expect("read the hook's start");
            assert_eq!(line, "hook starts\n");
            stdin.write_all(b"def\nghi\n").expect("write the rest");
            drop(stdin);
            let mut rest = Vec::new();
            stdout.read_to_end(&mut rest).expect("read the rest");
            rest
        });
        let status = child.wait().expect("wait");
        let mut err = Vec::new();
        stderr.read_to_end(&mut err).expect("read stderr");
        let out = Output {
            status,
            stdout: rest,
            stderr: err,
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout, "main abcdef\nhook ghi\n", "{what}: {out:?}");
        outputs.push((what, out));
    }
    let (_, jvm) = &outputs[0];
    for (what, out) in &outputs[1..] {
        assert_eq!(
            (out.status.code(), &out.stderr),
            (jvm.status.code(), &jvm.stderr),
            "{what}: {out:?}"
        );
    }
}

/// Runs `body`, which reads the output of `child`, then waits until `child` has exited, while a
/// watchdog kills it if it has not exited two minutes from now. Fails when the watchdog had to.
/// Nothing reaps `child` until the watchdog has ended, so the pid the watchdog may signal is still
/// the child's; the caller reaps it afterwards.
fn within_two_minutes<R>(child: &std::process::Child, what: &str, body: impl FnOnce() -> R) -> R {
    use std::{sync::mpsc, time::Duration};

    let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
    let root = child.id();
    let (done, deadline) = mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        let fired =
            deadline.recv_timeout(Duration::from_secs(120)) == Err(mpsc::RecvTimeoutError::Timeout);
        // The child is reaped only after the watchdog is joined.
        fired.then(|| oracle::stop(root, || None))
    });
    let result = body();
    has_exited(pid, true);
    drop(done);
    if let Some(stopped) = watchdog.join().expect("the watchdog panicked") {
        let report = if stopped.jvms > 0 {
            stopped.report
        } else {
            String::new()
        };
        panic!("{what}: did not end within two minutes\n{report}");
    }
    result
}

/// Waits until the program has read everything written to `input`, a pipe.
fn wait_until_read(input: &std::process::ChildStdin) {
    use std::{
        os::fd::AsRawFd,
        time::{Duration, Instant},
    };

    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let mut queued: libc::c_int = 0;
        // SAFETY: `FIONREAD` writes one `int` through the pointer, on a descriptor we own.
        let result = unsafe { libc::ioctl(input.as_raw_fd(), libc::FIONREAD, &mut queued) };
        assert_eq!(result, 0, "count the bytes in the pipe");
        if queued == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the program never reads its input"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Returns once process `pid` sleeps, as it does when it waits to read.
fn wait_until_sleeping(pid: u32) {
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if platform::process_state(pid).expect("the program runs") == 'S' {
            return;
        }
        assert!(Instant::now() < deadline, "the program never waits");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Loads of fields and array elements another thread writes are reloaded after every way a
/// thread can switch: a yield, a wait, `Thread.start`, `join`, `sleep` and `LockSupport.park`.
/// Each runs with load elimination and null-check elimination each on and off.
#[test]
fn loads_are_not_reused_across_a_switch() {
    for name in ["TaskLoads", "WaitLoads", "ThreadLoads"] {
        for load_elim in [true, false] {
            for null_check_elim in [true, false] {
                let opt = OptConfig {
                    load_elim,
                    null_check_elim,
                    ..test_build(OptConfig::all_enabled())
                };
                TaskProgram::build_with(name, opt).assert_parity(&[]);
            }
        }
    }
}

/// Java methods the runtime calls back yield while another task collects, and the runtime's
/// roots for the caller's objects hold.
#[test]
fn a_callback_that_yields_keeps_the_runtime_s_roots() {
    TaskProgram::build("TaskCallbacks").assert_parity(&[]);
}

/// Checks which methods of the fixture the compiler proves cannot switch: those of `holds` and
/// none of `switches`, each a method's name and descriptor. Then runs it under the proof checks,
/// which check every such method, with and without inlining.
fn assert_cannot_switch(fixture: &'static str, holds: &[(&str, &str)], switches: &[(&str, &str)]) {
    let (_classes, binaries) = task_binaries(fixture);
    let facts = brolgac::testing::cannot_switch(&binaries, fixture).expect("the fixture compiles");
    for (methods, expected) in [(holds, true), (switches, false)] {
        for &(name, descriptor) in methods {
            let symbol = brolga_frontend::mangle_method_symbol(fixture, name, descriptor);
            let fact = facts
                .get(&symbol)
                .unwrap_or_else(|| panic!("`{symbol}` is compiled"));
            assert_eq!(*fact, expected, "whether {fixture}.{name} cannot switch");
        }
    }
    for inline in [true, false] {
        let opt = OptConfig {
            inline,
            proof_checks: brolgac::ProofChecks::Trap,
            ..test_build(OptConfig::all_enabled())
        };
        TaskProgram::build_with(fixture, opt).assert_parity(&[]);
    }
}

/// The compiler proves that a method cannot switch when nothing it runs can, through direct
/// calls, dispatch, lambdas, monitors and class initialization.
#[test]
fn a_method_cannot_switch_only_when_nothing_it_runs_can() {
    assert_cannot_switch(
        "TaskNoSwitch",
        &[
            ("sum", "([I)I"),
            ("fib", "(I)I"),
            ("area", "(LTaskNoSwitch$Shape;)I"),
            ("quietInit", "()I"),
        ],
        &[
            ("direct", "()V"),
            ("indirect", "()V"),
            ("dispatched", "(LTaskNoSwitch$Step;I)I"),
            ("perform", "(LTaskNoSwitch$Action;)V"),
            ("locked", "(Ljava/lang/Object;)I"),
            ("lockedMethod", "()I"),
            ("slowInit", "()I"),
            ("childInit", "()I"),
            ("main", "([Ljava/lang/String;)V"),
        ],
    );
}

/// A method whose only switch is in Java code the runtime calls back into can switch. A switching
/// `toString` outside `Throwable` leaves a class guard alone, although a failed initialization
/// sets a cause.
#[test]
fn a_method_can_switch_through_what_the_runtime_calls_back() {
    assert_cannot_switch(
        "TaskNoSwitchCallbacks",
        &[("twice", "(I)I"), ("quietInit", "()I")],
        &[
            ("text", "(Ljava/lang/Object;)Ljava/lang/String;"),
            (
                "lookUp",
                "(Ljava/lang/Class;Ljava/lang/String;)Ljava/lang/Enum;",
            ),
        ],
    );
}

/// A method wrongly marked as unable to switch aborts when the scheduler is asked to switch
/// inside it, naming the method. Trusting the same fact runs as the JVM does, so the switch is
/// what the check catches.
#[test]
fn a_switch_inside_a_method_marked_unable_to_switch_aborts() {
    use std::os::unix::process::ExitStatusExt;

    let (classes, binaries) = task_binaries("TaskNoSwitch");
    let exe = classes.path().join("TaskNoSwitch");
    for (name, descriptor) in [
        ("direct", "()V"),
        ("indirect", "()V"),
        ("dispatched", "(LTaskNoSwitch$Step;I)I"),
        ("slowInit", "()I"),
    ] {
        let planted = brolga_frontend::mangle_method_symbol("TaskNoSwitch", name, descriptor);
        let run = |proof_checks| {
            brolgac::testing::compile_program_removing(
                &binaries,
                "TaskNoSwitch",
                runtime_staticlib(),
                &exe,
                OptConfig {
                    inline: false,
                    proof_checks,
                    ..OptConfig::all_enabled()
                },
                brolgac::testing::WrongAnalysis {
                    cannot_switch: &[planted.as_str()],
                    ..Default::default()
                },
            )
            .expect("compilation with a wrong fact must succeed");
            Command::new(&exe).test_output(name)
        };
        let trusted = run(brolgac::ProofChecks::Trust);
        assert!(trusted.status.success(), "{name}: {trusted:?}");
        let trapped = run(brolgac::ProofChecks::Trap);
        let stderr = String::from_utf8_lossy(&trapped.stderr);
        assert_eq!(
            trapped.status.signal(),
            Some(libc::SIGABRT),
            "{name}: {trapped:?}"
        );
        assert!(
            stderr.contains(&format!(
                "brolgac: a task switch inside {planted}, which the compiler proved cannot switch"
            )),
            "{name}: {stderr}"
        );
    }
}

/// The executor tracks its tasks, not the factory's threads, so one that cannot be hashed or is
/// handed out twice does not mislead it. The JVM does neither, so only the native side runs.
#[test]
fn a_thread_per_task_executor_counts_its_tasks() {
    let out = TaskProgram::build("PerTaskThreads").native(&[], &[]);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "ran\nran\nterminated true\nsecond task refused\nterminated false\nterminated true\n"
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A wait for a future that nothing can complete gets the deadlock report, with threads and
/// without, and so does a pool that is never shut down, whose idle workers the report shows parked
/// in their wait on the pool's queue. The JVM waits for good, so only the native side runs.
#[test]
fn a_future_or_pool_that_waits_for_good_is_reported_as_a_deadlock() {
    const IDLE: &str =
        "      at java.base/java.util.concurrent.locks.LockSupport.parkFor(LockSupport.java:";

    let program = TaskProgram::build("FutureDeadlock");
    assert_locations_start(
        &deadlock_lines(&program.native(&["future"], &[])),
        &[
            "  \"main\" #1 parked",
            "      at FutureDeadlock.main(FutureDeadlock.java:16)",
        ],
    );
    assert_locations_start(
        &deadlock_lines(&program.native(&["forgotten"], &[])),
        &["  \"pool-1-thread-1\" #2 parked", IDLE],
    );
    assert_locations_start(
        &deadlock_lines(&program.native(&["self"], &[])),
        &[
            "  \"main\" #1 parked",
            "      at FutureDeadlock.main(FutureDeadlock.java:28)",
            "  \"pool-1-thread-1\" #2 parked",
            "      at FutureDeadlock.lambda$main$2(FutureDeadlock.java:25)",
        ],
    );

    assert_locations_start(
        &deadlock_lines(&program.native(&["close"], &[])),
        &[
            "  \"main\" #1 parked",
            "      at FutureDeadlock.main(FutureDeadlock.java:32)",
            "  \"pool-1-thread-1\" #2 parked",
            "      at java.base/java.util.concurrent.locks.LockSupport.parkFor(LockSupport.java:",
        ],
    );

    let one = TaskProgram::build("FuturesWithoutTasks");
    let out = one.native(&["wait"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "waiting\n");
    assert_eq!(
        deadlock_lines(&out),
        [
            "  \"main\" #1 parked",
            "      at FuturesWithoutTasks.waitForGood(FuturesWithoutTasks.java:43)",
        ],
    );
}

/// A wait on a latch or a semaphore that nothing can open gets the deadlock report, with threads
/// and without. The JVM waits for good, so only the native side runs.
#[test]
fn a_latch_or_semaphore_that_waits_for_good_is_reported_as_a_deadlock() {
    let program = TaskProgram::build("LatchDeadlock");
    assert_eq!(
        deadlock_lines(&program.native(&["latch"], &[])),
        [
            "  \"main\" #1 parked",
            "      at LatchDeadlock.main(LatchDeadlock.java:19)",
        ],
    );
    assert_locations_start(
        &deadlock_lines(&program.native(&["semaphore"], &[])),
        &[
            "  \"main\" #1 parked",
            "      at LatchDeadlock.main(LatchDeadlock.java:29)",
            "  \"waiter\" #2 parked",
            "      at java.base/java.util.concurrent.locks.LockSupport.parkFor(LockSupport.java:",
        ],
    );

    let one = TaskProgram::build("LatchesWithoutTasks");
    for (what, line) in [("latch", 34), ("semaphore", 37)] {
        let out = one.native(&[what], &[]);
        assert_eq!(String::from_utf8_lossy(&out.stdout), "waiting\n");
        assert_eq!(
            deadlock_lines(&out),
            [
                "  \"main\" #1 parked".to_owned(),
                format!(
                    "      at LatchesWithoutTasks.waitForGood(LatchesWithoutTasks.java:{line})"
                ),
            ],
        );
    }
}

/// A program that uses neither class links none of `CountDownLatch` and `Semaphore`, also when it
/// parks threads in a lock's queue, which the two share.
#[test]
fn only_a_program_that_uses_a_latch_or_semaphore_links_them() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| {
        symbol.contains("concurrent_CountDownLatch") || symbol.contains("concurrent_Semaphore")
    };
    for name in ["LocksWithoutTasks", "LocksBarge", "FuturesWithoutTasks"] {
        let linked: Vec<String> = TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{name} links {linked:?}");
    }
    let symbols = TaskProgram::build_with("LatchDeadlock", kept).defined_symbols();
    for class in ["concurrent_CountDownLatch", "concurrent_Semaphore"] {
        assert!(
            symbols.iter().any(|s| s.contains(class)),
            "LatchDeadlock does not link {class}"
        );
    }
}

/// A program that uses neither class links none of `CopyOnWriteArrayList` and
/// `CopyOnWriteArraySet`, also when it uses other collections and other classes of
/// `java.util.concurrent`.
#[test]
fn only_a_program_that_uses_a_copy_on_write_collection_links_one() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| symbol.contains("concurrent_CopyOnWrite");
    for name in [
        "LibraryLocksWithoutTasks",
        "FuturesWithoutTasks",
        "LatchesWithoutTasks",
        "LibraryNoSwitch",
    ] {
        let linked: Vec<String> = TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{name} links {linked:?}");
    }
    let symbols = TaskProgram::build_with("CopyOnWriteWithoutTasks", kept).defined_symbols();
    for class in [
        "concurrent_CopyOnWriteArrayList",
        "concurrent_CopyOnWriteArraySet",
    ] {
        assert!(
            symbols.iter().any(|s| s.contains(class)),
            "CopyOnWriteWithoutTasks does not link {class}"
        );
    }
}

/// A program that makes neither a `ConcurrentLinkedQueue` nor a `ConcurrentLinkedDeque` links
/// none of them or of the list both keep their elements in, also when it calls other queues and
/// deques through `Queue`, `Deque` and `Collection`, and when it uses other classes of
/// `java.util.concurrent`.
#[test]
fn only_a_program_that_uses_a_concurrent_linked_collection_links_one() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| {
        symbol.contains("concurrent_ConcurrentLinked")
            || symbol.contains("concurrent_LinkedElements")
    };
    let other_queues = TaskProgram::build_with("QueuesWithoutConcurrentLinked", kept.clone());
    other_queues.assert_parity_and_success(&[]);
    let mut without = vec![other_queues];
    for name in [
        "FuturesWithoutTasks",
        "LatchesWithoutTasks",
        "LibraryNoSwitch",
    ] {
        without.push(TaskProgram::build_with(name, kept.clone()));
    }
    for program in without {
        let linked: Vec<String> = program
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{} links {linked:?}", program.name);
    }
    let symbols = TaskProgram::build_with("ConcurrentLinkedWithoutTasks", kept).defined_symbols();
    for class in [
        "concurrent_ConcurrentLinkedQueue",
        "concurrent_ConcurrentLinkedDeque",
        "concurrent_LinkedElements",
    ] {
        assert!(
            symbols.iter().any(|s| s.contains(class)),
            "ConcurrentLinkedWithoutTasks does not link {class}"
        );
    }
}

/// A program that uses neither the double adder and the accumulators nor `SplittableRandom` links
/// none of them, also when it uses `Random` and `LongAdder`. A program that uses one group links
/// that group and not the other. A program with an `EnumSet` and an `EnumMap` and no random
/// numbers links nothing of the generator names either.
#[test]
fn only_a_program_that_uses_an_adder_or_splittable_random_links_it() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let adders = |symbol: &str| {
        symbol.contains("atomic_DoubleAdder")
            || symbol.contains("atomic_LongAccumulator")
            || symbol.contains("atomic_DoubleAccumulator")
    };
    let splittable = |symbol: &str| symbol.contains("util_SplittableRandom");
    let linked = |name: &'static str, named: &dyn Fn(&str) -> bool| -> Vec<String> {
        TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect()
    };
    let without = TaskProgram::build_with("RandomWithoutSplittable", kept.clone());
    without.assert_parity_and_success(&[]);
    for name in [
        "RandomWithoutSplittable",
        "LatchesWithoutTasks",
        "FuturesWithoutTasks",
        "ConcurrentLinkedWithoutTasks",
    ] {
        let a = linked(name, &adders);
        let s = linked(name, &splittable);
        assert!(a.is_empty() && s.is_empty(), "{name} links {a:?} {s:?}");
    }
    let from_adders = linked("AddersWithoutTasks", &adders);
    for class in ["DoubleAdder", "LongAccumulator", "DoubleAccumulator"] {
        assert!(
            from_adders.iter().any(|s| s.contains(class)),
            "AddersWithoutTasks does not link {class}"
        );
    }
    assert!(linked("AddersWithoutTasks", &splittable).is_empty());
    assert!(
        linked("SplittableRandomWithoutTasks", &splittable)
            .iter()
            .any(|s| s.contains("SplittableRandom")),
        "SplittableRandomWithoutTasks does not link SplittableRandom"
    );
    assert!(linked("SplittableRandomWithoutTasks", &adders).is_empty());

    let enums = TaskProgram::build_with("EnumCollectionsWithoutRandom", kept.clone());
    enums.assert_parity_and_success(&[]);
    let names: Vec<String> = enums
        .defined_symbols()
        .into_iter()
        .filter(|s| s.contains("random_RandomAlgorithms"))
        .collect();
    assert!(names.is_empty(), "{} links {names:?}", enums.name);
}

/// A wait on a blocking queue that nothing can end gets the deadlock report, with threads and
/// without: a take with no element to come, an add with no room to come, at either end of a
/// deque, and both sides of a synchronous queue. The JVM waits for good, so only the native side
/// runs.
#[test]
fn a_blocking_queue_that_waits_for_good_is_reported_as_a_deadlock() {
    let program = TaskProgram::build("BlockingQueueDeadlock");
    assert_eq!(
        deadlock_lines(&program.native(&["take"], &[])),
        [
            "  \"main\" #1 parked",
            "      at BlockingQueueDeadlock.main(BlockingQueueDeadlock.java:33)",
        ],
    );
    for (mode, main_line, thread, thread_line) in [
        (
            "put",
            47,
            "adder",
            "lambda$main$1(BlockingQueueDeadlock.java:40)",
        ),
        (
            "deque",
            60,
            "taker",
            "lambda$main$2(BlockingQueueDeadlock.java:53)",
        ),
        (
            "synchronous",
            73,
            "adder",
            "lambda$main$3(BlockingQueueDeadlock.java:66)",
        ),
    ] {
        assert_eq!(
            deadlock_lines(&program.native(&[mode], &[])),
            [
                "  \"main\" #1 parked".to_owned(),
                format!(
                    "      at BlockingQueueDeadlock.main(BlockingQueueDeadlock.java:{main_line})"
                ),
                format!("  \"{thread}\" #2 parked"),
                format!("      at BlockingQueueDeadlock.{thread_line}"),
            ],
            "{mode}"
        );
    }

    let one = TaskProgram::build("BlockingQueuesWithoutTasks");
    for (what, line) in [
        ("put", 45),
        ("take", 47),
        ("takeLast", 48),
        ("synchronous", 49),
    ] {
        let out = one.native(&[what], &[]);
        assert_eq!(String::from_utf8_lossy(&out.stdout), "waiting\n");
        assert_eq!(
            deadlock_lines(&out),
            [
                "  \"main\" #1 parked".to_owned(),
                format!(
                    "      at BlockingQueuesWithoutTasks.waitForGood(BlockingQueuesWithoutTasks.java:{line})"
                ),
            ],
        );
    }
}

/// A wait in `ExecutorCompletionService.take` that nothing can end gets the deadlock report, with
/// no thread and with a pool thread that waits too. The JVM waits for good, so only the native
/// side runs.
#[test]
fn a_completion_service_that_waits_for_good_is_reported_as_a_deadlock() {
    let one = TaskProgram::build("CompletionServiceWithoutTasks");
    let out = one.native(&["take"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "waiting\n");
    assert_eq!(
        deadlock_lines(&out),
        [
            "  \"main\" #1 parked".to_owned(),
            "      at CompletionServiceWithoutTasks.waitForGood(CompletionServiceWithoutTasks.java:71)"
                .to_owned(),
        ],
    );
    let pool = TaskProgram::build("CompletionServiceDeadlock").native(&[], &[]);
    assert_eq!(String::from_utf8_lossy(&pool.stdout), "waiting\n");
    assert_eq!(
        deadlock_lines(&pool),
        [
            "  \"main\" #1 parked",
            "      at CompletionServiceDeadlock.main(CompletionServiceDeadlock.java:21)",
            "  \"pool-1-thread-1\" #2 parked",
            "      at CompletionServiceDeadlock.lambda$main$0(CompletionServiceDeadlock.java:17)",
        ],
    );
}

/// A program that uses no blocking queue links none of their classes, also when it uses other
/// queues and deques, a latch or a semaphore, or an executor. A program that uses one kind links
/// that kind and the elements they share, and not the other kinds.
#[test]
fn only_a_program_that_uses_a_blocking_queue_links_one() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| {
        symbol.contains("concurrent_ArrayBlockingQueue")
            || symbol.contains("concurrent_LinkedBlockingQueue")
            || symbol.contains("concurrent_LinkedBlockingDeque")
            || symbol.contains("concurrent_SynchronousQueue")
            || symbol.contains("concurrent_BlockingElements")
            || symbol.contains("concurrent_BlockingQueue")
            || symbol.contains("concurrent_BlockingDeque")
    };
    for name in [
        "QueuesWithoutBlocking",
        "LatchesWithoutTasks",
        "FuturesWithoutTasks",
        "LatchDeadlock",
    ] {
        let linked: Vec<String> = TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{name} links {linked:?}");
    }
    let symbols =
        TaskProgram::build_with("BlockingQueuesWithoutTasks", kept.clone()).defined_symbols();
    for class in [
        "concurrent_ArrayBlockingQueue",
        "concurrent_LinkedBlockingQueue",
        "concurrent_LinkedBlockingDeque",
        "concurrent_SynchronousQueue",
        "concurrent_BlockingElements",
    ] {
        assert!(
            symbols.iter().any(|s| s.contains(class)),
            "BlockingQueuesWithoutTasks does not link {class}"
        );
    }
    let exchange: Vec<String> = TaskProgram::build_with("BlockingQueueOneKind", kept)
        .defined_symbols()
        .into_iter()
        .filter(|s| named(s))
        .collect();
    assert!(
        exchange
            .iter()
            .any(|s| s.contains("concurrent_ArrayBlockingQueue")),
        "BlockingQueueOneKind does not link the array queue"
    );
    let others: Vec<&String> = exchange
        .iter()
        .filter(|s| s.contains("concurrent_Linked") || s.contains("concurrent_SynchronousQueue"))
        .collect();
    assert!(others.is_empty(), "BlockingQueueOneKind links {others:?}");
}

/// A program that uses none of `ExecutorCompletionService`, `AtomicMarkableReference`,
/// `AtomicStampedReference` and `AbstractOwnableSynchronizer` links none of them, also when it
/// uses other executors, futures, queues and atomics. A program that uses one links that one and
/// not the others, and the completion service is the only one that links a queue.
#[test]
fn only_a_program_that_uses_a_small_concurrent_class_links_it() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let classes = [
        "concurrent_ExecutorCompletionService",
        "concurrent_CompletionService",
        "atomic_AtomicMarkableReference",
        "atomic_AtomicStampedReference",
        "locks_AbstractOwnableSynchronizer",
    ];
    for name in [
        "BlockingQueuesWithoutTasks",
        "FuturesWithoutTasks",
        "LatchesWithoutTasks",
        "PoolWithoutTasks",
        "PerTaskThreads",
        "LibraryLocksWithoutTasks",
    ] {
        let linked: Vec<String> = TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| classes.iter().any(|class| s.contains(class)))
            .collect();
        assert!(linked.is_empty(), "{name} links {linked:?}");
    }
    let service = TaskProgram::build_with("CompletionServiceWithoutTasks", kept.clone());
    let linked_in = |program: &TaskProgram| -> Vec<String> {
        program
            .defined_symbols()
            .into_iter()
            .filter(|s| classes.iter().any(|class| s.contains(class)))
            .collect()
    };
    let service_links = linked_in(&service);
    assert!(
        service_links
            .iter()
            .any(|s| s.contains("concurrent_ExecutorCompletionService")),
        "CompletionServiceWithoutTasks does not link the service"
    );
    let others: Vec<&String> = service_links
        .iter()
        .filter(|s| s.contains("atomic_") || s.contains("locks_"))
        .collect();
    assert!(others.is_empty(), "the service links {others:?}");

    let pairs = TaskProgram::build_with("AtomicPairsWithoutTasks", kept);
    let pair_links = linked_in(&pairs);
    for class in [
        "atomic_AtomicMarkableReference",
        "atomic_AtomicStampedReference",
        "locks_AbstractOwnableSynchronizer",
    ] {
        assert!(
            pair_links.iter().any(|s| s.contains(class)),
            "AtomicPairsWithoutTasks does not link {class}"
        );
    }
    let service_in_pairs: Vec<&String> = pair_links
        .iter()
        .filter(|s| s.contains("concurrent_ExecutorCompletionService"))
        .collect();
    assert!(
        service_in_pairs.is_empty(),
        "AtomicPairsWithoutTasks links {service_in_pairs:?}"
    );
    let pool_links: Vec<String> = pairs
        .defined_symbols()
        .into_iter()
        .filter(|s| s.contains("concurrent_ThreadPoolExecutor"))
        .collect();
    assert!(
        pool_links.is_empty(),
        "AtomicPairsWithoutTasks links {pool_links:?}"
    );
}

/// A program that makes no `ThreadPoolExecutor` links nothing of it, also when it uses blocking
/// queues, futures, a latch, or the thread-per-task executor of `Executors`. A program that makes
/// one and never gives it a task links the pool and no scheduler
/// (`only_a_program_that_reaches_the_runner_links_the_scheduler`), none of the code a pool
/// thread runs, and of the blocking queues only the kind it gave the pool.
#[test]
fn only_a_program_that_uses_a_thread_pool_links_one() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| {
        symbol.contains("concurrent_ThreadPoolExecutor")
            || symbol.contains("concurrent_RejectedExecutionHandler")
    };
    for name in [
        "BlockingQueuesWithoutTasks",
        "QueuesWithoutBlocking",
        "FuturesWithoutTasks",
        "LatchDeadlock",
        "PerTaskThreads",
    ] {
        let linked: Vec<String> = TaskProgram::build_with(name, kept.clone())
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{name} links {linked:?}");
    }
    let pool = TaskProgram::build_with("PoolWithoutTasks", kept);
    pool.assert_parity_and_success(&[]);
    let symbols = pool.defined_symbols();
    assert!(
        symbols
            .iter()
            .any(|s| s.contains("concurrent_ThreadPoolExecutor")),
        "PoolWithoutTasks does not link the pool"
    );
    let others: Vec<&String> = symbols
        .iter()
        .filter(|s| {
            s.contains("concurrent_Linked")
                || s.contains("concurrent_SynchronousQueue")
                || s.contains("concurrent_ThreadPoolExecutor_24Worker__run")
                || s.contains("concurrent_ThreadPoolExecutor__take__")
        })
        .collect();
    assert!(others.is_empty(), "PoolWithoutTasks links {others:?}");
}

/// A program that makes neither a `ConcurrentSkipListMap` nor a `ConcurrentSkipListSet` links
/// none of them or of the classes that hold their mappings and views, also when it calls other
/// sorted maps and sets through `NavigableMap`, `NavigableSet` and `SortedMap`, another
/// concurrent map through `ConcurrentMap`, and other classes of `java.util.concurrent`.
#[test]
fn only_a_program_that_uses_a_skip_list_collection_links_one() {
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..test_build(OptConfig::all_enabled())
    };
    let named = |symbol: &str| {
        symbol.contains("concurrent_ConcurrentSkipList")
            || symbol.contains("concurrent_SortedEntries")
            || symbol.contains("concurrent_SortedRange")
            || symbol.contains("concurrent_SortedKeys")
    };
    let other_sorted = TaskProgram::build_with("SortedWithoutSkipList", kept.clone());
    other_sorted.assert_parity_and_success(&[]);
    let mut without = vec![other_sorted];
    for name in [
        "FuturesWithoutTasks",
        "LatchesWithoutTasks",
        "LibraryNoSwitch",
        "ConcurrentLinkedWithoutTasks",
        "BlockingQueuesWithoutTasks",
    ] {
        without.push(TaskProgram::build_with(name, kept.clone()));
    }
    for program in without {
        let linked: Vec<String> = program
            .defined_symbols()
            .into_iter()
            .filter(|s| named(s))
            .collect();
        assert!(linked.is_empty(), "{} links {linked:?}", program.name);
    }
    let symbols = TaskProgram::build_with("SkipListWithoutTasks", kept).defined_symbols();
    for class in [
        "concurrent_ConcurrentSkipListMap",
        "concurrent_ConcurrentSkipListSet",
        "concurrent_SortedEntries",
        "concurrent_SortedRange",
        "concurrent_SortedKeys",
    ] {
        assert!(
            symbols.iter().any(|s| s.contains(class)),
            "SkipListWithoutTasks does not link {class}"
        );
    }
}

/// Runs `WaitForSignal` in `mode`, waits for the deadlock report's first line, lets the program
/// wait for half a second, then sends SIGTERM. Returns whether it still ran when the signal was
/// sent, with the rest of its output.
fn signal_after_the_deadlock_report(program: &TaskProgram, mode: &str) -> (bool, Output) {
    use std::io::{BufRead, Read};

    let mut cmd = Command::new(&program.exe);
    cmd.arg(mode);
    let mut child = dies_with_test(&mut cmd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("start the program");
    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = std::io::BufReader::new(child.stderr.take().expect("piped"));
    let pid = libc::pid_t::try_from(child.id()).expect("a pid fits");
    let (waiting, out, err) = within_two_minutes(&child, mode, || {
        let mut first = String::new();
        stderr.read_line(&mut first).expect("read the report");
        assert_eq!(first, "Deadlock: no runnable threads\n", "{mode}");
        std::thread::sleep(std::time::Duration::from_millis(500));
        let waiting = !has_exited(pid, false);
        // SAFETY: The child has not been reaped.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let mut out = Vec::new();
        stdout.read_to_end(&mut out).expect("read standard output");
        let mut err = first.into_bytes();
        stderr.read_to_end(&mut err).expect("read standard error");
        (waiting, out, err)
    });
    let status = child.wait().expect("wait");
    (
        waiting,
        Output {
            status,
            stdout: out,
            stderr: err,
        },
    )
}

/// With a hook registered, every thread waiting for good prints the deadlock report once and
/// keeps waiting. A SIGTERM then runs the hook and ends the program with 128 + 15, as on the JVM,
/// which waits for the signal in both cases: a thread that parks for good, and a fixed pool that
/// is never shut down. The JVM prints no report, so only standard output and the status are
/// compared with it.
#[test]
fn a_program_that_waits_for_good_with_a_hook_runs_the_hook_at_a_signal_as_on_openjdk() {
    let program = TaskProgram::build("WaitForSignal");
    for mode in ["park", "pool"] {
        let jvm = signal_once_ready(program.jvm_command(&[mode]), |_| ());
        assert_eq!(
            (
                String::from_utf8_lossy(&jvm.stdout).as_ref(),
                jvm.status.code()
            ),
            ("hook ran\n", Some(143)),
            "{mode} on the JVM: {jvm:?}"
        );
        let (waiting, native) = signal_after_the_deadlock_report(&program, mode);
        assert!(waiting, "{mode} ended before the signal: {native:?}");
        assert_eq!(
            (
                String::from_utf8_lossy(&native.stdout).as_ref(),
                native.status.code()
            ),
            ("ready\nhook ran\n", Some(143)),
            "{mode}: {native:?}"
        );
        let err = String::from_utf8_lossy(&native.stderr);
        assert_eq!(
            err.matches("Deadlock: no runnable threads").count(),
            1,
            "{mode}: {err}"
        );
        assert!(err.contains("parked"), "{mode}: {err}");
    }
}

/// With no hook registered, the same program ends with the deadlock report and status 1.
#[test]
fn a_program_that_waits_for_good_with_no_hook_ends_with_the_deadlock_report() {
    let out = TaskProgram::build("WaitForSignal").native(&["bare"], &[]);
    assert_eq!(String::from_utf8_lossy(&out.stdout), "ready\n");
    assert_locations_start(
        &deadlock_lines(&out),
        &[
            "  \"parked\" #2 parked",
            "      at WaitForSignal.lambda$main$1(WaitForSignal.java:",
        ],
    );
}

/// SIGTERM while `main` waits in `get` runs the hooks and ends with 128 + 15.
#[test]
fn a_signal_during_a_get_runs_the_hooks() {
    let out = run_until_signalled(&TaskProgram::build("FutureSignal"), &[], &[]);
    assert_eq!(
        (
            String::from_utf8_lossy(&out.stdout).as_ref(),
            out.status.code()
        ),
        ("hook ran\n", Some(143)),
        "stderr {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Common-pool workers waiting on a `Condition` or an untimed blocking-queue call let another
/// common-pool task run, timed and other waits do not, the running-worker count stays exact across
/// interruptions, throwables, nested waits, shutdown, and waits outside the pool, and a deadlock
/// still reports the same frames.
#[test]
fn common_pool_waits_match_openjdk_and_keep_the_worker_count() {
    let program = TaskProgram::build("CommonPoolWait");
    for mode in ["signal", "runs", "stays", "balance", "shutdown"] {
        program.assert_parity(&[mode]);
    }
    assert_locations_start(
        &deadlock_lines(&program.native(&["deadlock"], &[])),
        &[
            "  \"main\" #1 parked",
            "      at CommonPoolWait.runDeadlock(CommonPoolWait.java:",
            "  \"ForkJoinPool.commonPool-worker-1\" #2 parked",
            "      at CommonPoolWait.lambda$runDeadlock$0(CommonPoolWait.java:",
        ],
    );
}

/// When starting a replacement common-pool worker throws `OutOfMemoryError` inside `parking()`,
/// the running-worker count is restored so at most `parallelism` workers start tasks afterwards.
/// ASan reserves more address space than the limit allows, so it is skipped there.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a refused allocation is forced with an address-space limit, which macOS rejects"
)]
fn a_refused_common_pool_worker_keeps_the_worker_count() {
    if under_asan() {
        return;
    }
    let program = TaskProgram::build("CommonPoolStartFail");
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 400000 && exec \"$0\"")
        .arg(&program.exe)
        .test_output("CommonPoolStartFail");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{stdout}\n{stderr}", out.status);
    assert_eq!(
        stdout, "refused: true\nparkingOom: true\nall=true extraWhileBusy=false exact=true\n",
        "{stderr}"
    );
}
