//! The HTTP relay under `tests/fixtures/packages/relay/`. A stub upstream and a scripted client run
//! on the JVM, and only the relay between them changes from run to run.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

use brolgac::OptConfig;
use tempfile::TempDir;

use super::super::common::{
    collect_files_with_ext, compile_program_to_executable_with_opts, fixtures_dir,
    javac_with_stdlib, jit_repeats_plain_run, join_rethrowing, runtime_staticlib, spawn_in_test,
    stdlib_classes,
};
use crate::{oracle, test_program::TestProgram};

/// How long a JVM beside the relay may take. The relay itself runs under the suite's supervisor.
const HELPER_LIMIT: Duration = Duration::from_secs(300);

struct Programs {
    classes: TempDir,
    binaries: Vec<Vec<u8>>,
}

fn programs() -> Programs {
    let mut sources = Vec::new();
    collect_files_with_ext(&fixtures_dir().join("packages/relay"), "java", &mut sources);
    sources.sort();
    let (classes, binaries) = javac_with_stdlib(&sources);
    Programs { classes, binaries }
}

#[derive(Clone, Copy)]
enum Build<'a> {
    Jvm,
    Native(&'a Path),
    Jit(&'a [PathBuf]),
}

/// A process that is killed when the test is done with it, also by a panic.
struct Stub(Option<oracle::Running>);

impl Drop for Stub {
    fn drop(&mut self) {
        if let Some(mut running) = self.0.take() {
            // It serves until it is killed; either call fails only if it has ended already.
            let _ = running.kill();
            let _ = running.wait();
        }
    }
}

/// The line a program writes into `file` once it listens.
fn ready_line(file: &Path, ended: impl Fn() -> bool, what: &str) -> String {
    let deadline = Instant::now() + HELPER_LIMIT;
    loop {
        if let Ok(text) = fs::read_to_string(file)
            && let Some(line) = text.strip_suffix('\n')
        {
            return line.to_owned();
        }
        assert!(
            !ended() && Instant::now() < deadline,
            "{what} never listened"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

struct Exchange {
    client: String,
    upstream: String,
    relay: Output,
}

/// One group of the client's scenarios against one build of the relay, with an upstream of its own.
fn exchange(
    programs: &Programs,
    build: Build<'_>,
    name: &str,
    group: &str,
    options: &[&str],
) -> Exchange {
    let dir = TempDir::new().expect("scratch dir");
    let classes = programs.classes.path();
    let ports = dir.path().join("upstream-port");
    let log = dir.path().join("upstream-log");
    let mut upstream = oracle::java();
    upstream
        .arg("-cp")
        .arg(classes)
        .arg("relay.Upstream")
        .arg(&ports)
        .stdin(Stdio::null())
        .stdout(fs::File::create(&log).expect("create the upstream's log"));
    let upstream = Stub(Some(upstream.spawn().expect("start the upstream")));
    let ports = ready_line(&ports, || false, &format!("{name}: the upstream"));
    let (open, refusing) = ports.split_once(' ').expect("two ports");
    let target = if group == "absent" { refusing } else { open };

    let port_file = dir.path().join("relay-port");
    let mut arguments = vec![
        target.to_owned(),
        port_file.to_str().expect("a UTF-8 path").to_owned(),
        "--log".to_owned(),
    ];
    arguments.extend(options.iter().map(|&option| option.to_owned()));

    let (client, relay) = thread::scope(|scope| {
        let relay = scope.spawn(|| match build {
            Build::Jvm => oracle::java()
                .arg("-cp")
                .arg(classes)
                .arg("relay.Relay")
                .args(&arguments)
                .limit(HELPER_LIMIT)
                .output()
                .expect("run the relay on the JVM"),
            Build::Native(exe) => Command::new(exe).args(&arguments).test_output(name),
            Build::Jit(inputs) => Command::new(env!("CARGO_BIN_EXE_brolgac"))
                .args(inputs)
                .args(["--main", "relay/Relay", "--run", "--"])
                .args(&arguments)
                .test_output(name),
        });
        let port = ready_line(&port_file, || relay.is_finished(), name);
        let client = oracle::java()
            .arg("-cp")
            .arg(classes)
            .arg("relay.Client")
            .arg(port)
            .arg(group)
            .limit(HELPER_LIMIT)
            .output()
            .expect("run the client");
        (client, join_rethrowing(relay))
    });
    drop(upstream);
    assert!(
        client.status.success(),
        "{name}: the client failed\n{}{}\n--- relay ---\n{}{}",
        String::from_utf8_lossy(&client.stdout),
        String::from_utf8_lossy(&client.stderr),
        String::from_utf8_lossy(&relay.stdout),
        String::from_utf8_lossy(&relay.stderr),
    );
    Exchange {
        client: String::from_utf8(client.stdout).expect("UTF-8 transcript"),
        upstream: fs::read_to_string(&log).expect("read the upstream's log"),
        relay,
    }
}

fn assert_same_exchange(name: &str, ours: &Exchange, jvm: &Exchange) {
    assert_eq!(ours.client, jvm.client, "{name}: what the client received");
    assert_eq!(
        ours.upstream, jvm.upstream,
        "{name}: what the upstream received"
    );
    assert_eq!(
        String::from_utf8_lossy(&ours.relay.stdout),
        String::from_utf8_lossy(&jvm.relay.stdout),
        "{name}: the relay's output"
    );
    assert_eq!(
        String::from_utf8_lossy(&ours.relay.stderr),
        String::from_utf8_lossy(&jvm.relay.stderr),
        "{name}: the relay's errors"
    );
    assert_eq!(
        ours.relay.status.code(),
        jvm.relay.status.code(),
        "{name}: the relay's status"
    );
}

/// Runs a group of scenarios with the relay on the JVM, unoptimized, optimized and in the JIT.
/// `expected` is in the JVM's transcript, so that a group that stopped early cannot pass.
fn assert_relay_parity(group: &str, options: &[&str], expected: &str) {
    let programs = programs();
    let programs = &programs;
    let jvm = exchange(
        programs,
        Build::Jvm,
        &format!("relay {group} on the JVM"),
        group,
        options,
    );
    assert!(jvm.client.contains(expected), "{}", jvm.client);
    assert!(
        jvm.client.contains("quit rest: HTTP/1.1 200"),
        "{}",
        jvm.client
    );
    assert!(jvm.relay.status.success(), "{:?}", jvm.relay);
    let jvm = &jvm;
    thread::scope(|scope| {
        let native = |label: &'static str, opt: OptConfig| {
            spawn_in_test(scope, move || {
                let dir = TempDir::new().expect("scratch dir");
                let exe = dir.path().join("relay");
                compile_program_to_executable_with_opts(
                    &programs.binaries,
                    "relay/Relay",
                    runtime_staticlib(),
                    &exe,
                    opt,
                )
                .unwrap_or_else(|e| panic!("{label} compilation of the relay failed: {e}"));
                let name = format!("relay {group} {label}");
                let ours = exchange(programs, Build::Native(&exe), &name, group, options);
                assert_same_exchange(&name, &ours, jvm);
            })
        };
        let unopt = native("AOT unoptimized", OptConfig::disabled());
        let opt = native("AOT optimized", OptConfig::all_enabled());
        let jit = (!jit_repeats_plain_run()).then(|| {
            scope.spawn(move || {
                let dir = TempDir::new().expect("scratch dir");
                let mut inputs = Vec::new();
                for (at, bytes) in stdlib_classes().iter().enumerate() {
                    let path = dir.path().join(format!("stdlib_{at}.class"));
                    fs::write(&path, bytes).expect("write a library class");
                    inputs.push(path);
                }
                collect_files_with_ext(programs.classes.path(), "class", &mut inputs);
                let name = format!("relay {group} JIT");
                let ours = exchange(programs, Build::Jit(&inputs), &name, group, options);
                assert_same_exchange(&name, &ours, jvm);
            })
        });
        join_rethrowing(unopt);
        join_rethrowing(opt);
        if let Some(jit) = jit {
            join_rethrowing(jit);
        }
    });
}

/// Keep-alive, pipelining, small pieces, chunked bodies, malformed and oversized requests.
#[test]
fn a_relay_answers_good_and_bad_requests_as_on_openjdk() {
    assert_relay_parity("requests", &[], "a byte at a time: HTTP/1.1 200 OK");
}

#[test]
fn a_relay_answers_for_a_chunked_slow_or_broken_upstream_as_on_openjdk() {
    assert_relay_parity(
        "upstream",
        &["--wait", "3000"],
        "/never: HTTP/1.1 504 Gateway Timeout",
    );
}

#[test]
fn a_relay_answers_for_an_absent_upstream_as_on_openjdk() {
    assert_relay_parity("absent", &[], "still none: HTTP/1.1 502 Bad Gateway");
}

#[test]
fn a_relay_drops_an_idle_client_as_on_openjdk() {
    assert_relay_parity(
        "idle",
        &["--idle", "1000"],
        "half a request rest: HTTP/1.1 408 Request Timeout",
    );
}

#[test]
fn a_relay_serves_on_after_a_client_leaves_mid_answer_as_on_openjdk() {
    assert_relay_parity("leaving", &[], "the whole big answer: HTTP/1.1 200 OK");
}
