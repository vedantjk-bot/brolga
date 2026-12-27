//! Garbage collection, stack traces, limits, signals, hooks and memory.

use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
};

use brolgac::{CompileArtifacts, Limits, OptConfig, ProgramSettings};
use tempfile::TempDir;

use super::common::{
    CachedJavac, Compiled, Invocation, IrText, apply_trace_rule, assert_class_dir_parity_all_modes,
    assert_class_dir_parity_in, assert_class_dir_parity_in_with, assert_differential_parity,
    assert_differential_parity_with_opts, assert_fixture_merged_streams_parity,
    assert_fixture_parity_all_modes, assert_fixture_parity_keeping_ir,
    assert_multi_source_differential_parity_with_env, assert_same_output, build_fixture_natively,
    classes_with_stdlib, collect_files_with_ext, compile_java_stages,
    compile_program_to_executable_with_options, compile_program_to_executable_with_opts, copy_dir,
    dies_with_test, extract_func_ir, fixture, fixtures_dir, java_classpath, javac_class_dir,
    javac_command, javac_sources_dir, javac_with_stdlib, jit_repeats_plain_run, join_rethrowing,
    macos_waits_staticlib, optimizer_runs, run_fixture_natively, run_fixture_natively_with,
    run_tool, runtime_staticlib, spawn_in_test, stdlib_classes, test_build, under_asan,
    under_gc_stress, workspace_root,
};
use crate::{
    oracle,
    platform::{self, on_linux},
    test_program::{self, TestProgram},
};

#[path = "runtime/library_no_switch.rs"]
mod library_no_switch;
#[path = "runtime/may_switch.rs"]
mod may_switch;
#[path = "runtime/references.rs"]
mod references;
#[path = "runtime/tasks.rs"]
mod tasks;
#[path = "runtime/waits.rs"]
mod waits;
#[path = "runtime/weak_hash_map.rs"]
mod weak_hash_map;

#[test]
fn heap_phases_reuse_memory_and_match_the_jvm() {
    let budget = if under_gc_stress() {
        "131072"
    } else {
        "41943040"
    };
    assert_fixture_parity_all_modes("HeapPhases", &[("HEAP_PHASE_BYTES", budget)]);
}

/// The issue's baseline used roughly 600 MiB. Include arrays, their lists, size-class slack,
/// retained spares and process overhead, and require less than half that peak on Linux.
#[test]
fn heap_phases_peak_resident_memory_stays_below_300_mib() {
    if !on_linux("Linux only: GNU time reports peak resident memory on Linux")
        || under_gc_stress()
        || under_asan()
    {
        return;
    }
    let (dir, exe) = build_fixture_natively("HeapPhases");
    let peak = dir.path().join("peak-kib");
    let output = Command::new("/usr/bin/time")
        .args(["-f", "%M", "-o"])
        .arg(&peak)
        .arg(&exe)
        .env("BROLGA_MAX_HEAP", "128m")
        .test_output("HeapPhases peak memory");
    assert!(output.status.success(), "{output:?}");
    let kib: usize = fs::read_to_string(peak)
        .expect("GNU time wrote peak RSS")
        .trim()
        .parse()
        .expect("peak RSS is KiB");
    assert!(kib < 300 * 1024, "peak RSS {kib} KiB exceeds 300 MiB");
}

/// `BROLGA_GC_PAUSE_REPORT` names a file that gets the pause summary, both when `main` returns and
/// on `System.exit`, and the program's output is the same with it.
#[test]
fn pause_times_are_written_at_exit_when_asked_for() {
    let (workdir, binaries) = javac_with_stdlib(&[fixture("PauseReport.java")]);
    let exe = workdir.path().join("PauseReport");
    compile_program_to_executable_with_options(
        &binaries,
        "PauseReport",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
        ProgramSettings::default(),
    )
    .expect("brolgac compilation failed");
    for (name, args) in [("returned", &[][..]), ("exited", &["exit"][..])] {
        let report = workdir.path().join(name);
        let out = Command::new(&exe)
            .args(args)
            .env("BROLGA_GC_PAUSE_REPORT", &report)
            .test_output_with_clean_environment("PauseReport");
        assert!(out.status.success(), "{out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "done\n");
        assert_eq!(String::from_utf8_lossy(&out.stderr), "");
        let written = fs::read_to_string(&report).expect("the runtime writes the report at exit");
        let fields: Vec<(&str, u64)> = written
            .lines()
            .map(|line| {
                let (key, value) = line
                    .split_once(' ')
                    .expect("a line holds a key and a value");
                (key, value.parse().expect("the value is a number"))
            })
            .collect();
        let [
            ("collections", collections),
            ("longest_ns", longest),
            ("p999_ns", p999),
        ] = fields[..]
        else {
            panic!("unexpected report: {written}");
        };
        assert!(collections >= 5, "{written}");
        assert!(longest > 0 && p999 == longest, "{written}");
    }
}

/// Identity hashes are positive, mostly distinct, fixed for an object's life and new for a new
/// object, and their low bits are not an address's.
#[test]
fn identity_hash_codes_behave_as_on_the_jvm() {
    assert_fixture_parity_all_modes("IdentityHash", &[]);
}

#[test]
fn runtime_version_reports_the_build_jdk_in_every_mode() {
    assert_fixture_parity_all_modes("RuntimeVersion", &[]);
}

#[test]
fn runtime_version_members_match_openjdk() {
    assert_fixture_parity_all_modes("RuntimeVersionMembers", &[]);
}

fn program_with_fixed_entropy(class: &str) -> (TempDir, PathBuf) {
    const SOURCE: &str = "\
#define _GNU_SOURCE
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
int clock_gettime(clockid_t id, struct timespec *now) {
    if (id != CLOCK_REALTIME) return syscall(SYS_clock_gettime, id, now);
    now->tv_sec = 1700000000;
    now->tv_nsec = 0;
    return 0;
}
ssize_t getrandom(void *buf, size_t len, unsigned int flags) {
    const char *mode = getenv(\"BROLGAC_TEST_ENTROPY\");
    if (!mode || len != 8 || flags) return syscall(SYS_getrandom, buf, len, flags);
    if (strcmp(mode, \"fail\") == 0) {
        errno = EIO;
        return -1;
    }
    memset(buf, *mode, len);
    return len;
}
";
    program_with_c_functions(class, SOURCE)
}

/// Link the test functions into the executable so the dynamic ASan runtime still loads first.
fn program_with_c_functions(class: &str, source: &str) -> (TempDir, PathBuf) {
    let (workdir, binaries) = javac_with_stdlib(&[fixture(&format!("{class}.java"))]);
    let dir = workdir.path();
    let exe = dir.join(class);
    let runtime = dir.join("runtime.ld");
    fs::write(dir.join("functions.c"), source).expect("write test functions");
    run_tool(
        dir,
        "cc",
        &["-c", "-fPIC", "-o", "functions.o", "functions.c"],
    );
    // Include the object unconditionally, even if libasan also defines one of the functions.
    fs::write(
        &runtime,
        format!(
            "INPUT(\"{}\" \"{}\")",
            dir.join("functions.o").display(),
            runtime_staticlib().display()
        ),
    )
    .expect("write linker script");
    compile_program_to_executable_with_opts(
        &binaries,
        class,
        &runtime,
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("brolgac compilation failed");
    (workdir, exe)
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a GNU `ld` script links a C `clock_gettime` and `getrandom` in"
)]
fn unseeded_random_values_differ_between_runs_at_one_clock_reading() {
    let (workdir, exe) = program_with_fixed_entropy("UnseededRandom");
    let jvm_file = workdir.path().join("jvm.txt");
    let jvm = || {
        let out = oracle::java()
            .arg("-cp")
            .arg(workdir.path())
            .arg("UnseededRandom")
            .arg(&jvm_file)
            .output()
            .expect("run java");
        assert!(out.status.success(), "{out:?}");
        out
    };
    jvm();
    let expected = jvm();
    assert!(!expected.stdout.is_empty());
    let file = workdir.path().join("native.txt");
    let run = |seed: Option<&str>| {
        let mut cmd = Command::new(&exe);
        if let Some(seed) = seed {
            cmd.env("BROLGAC_TEST_ENTROPY", seed);
        } else {
            cmd.env_remove("BROLGAC_TEST_ENTROPY");
        }
        let out = cmd.arg(&file).test_output("UnseededRandom");
        assert!(out.status.success(), "{out:?}");
        let drawn = fs::read_to_string(&file).expect("read the draws");
        assert!(drawn.starts_with("clock 1700000000000\n"), "{drawn}");
        (out, drawn)
    };
    run(None);
    assert_same_output("fresh seeds", &run(None).0, &expected);
    // Vary only the kernel result. An address or another clock in the seed breaks replay.
    let first = run(Some("A")).1;
    assert_eq!(first, run(Some("A")).1);
    assert_same_output("changed seed", &run(Some("B")).0, &expected);
}

#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a GNU `ld` script links a C `clock_gettime` and `getrandom` in"
)]
fn table_witnesses_need_no_random_seed() {
    let (workdir, exe) = program_with_fixed_entropy("UnseededRandom");
    let jvm = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("UnseededRandom")
        .output()
        .expect("run java");
    assert!(jvm.status.success(), "{jvm:?}");
    let out = Command::new(&exe)
        .env("BROLGAC_TEST_ENTROPY", "fail")
        .test_output("UnseededRandom prime check");
    assert_same_output("table witnesses", &out, &jvm);
}

#[test]
fn secure_random_matches_openjdk() {
    assert_fixture_parity_all_modes("SecureRandoms", &[]);
}

/// Each draw is one call of the C library's `getrandom`, and the values returned are made of the bytes it gave. A
/// short or interrupted call is completed, and a failing one ends the program before it prints.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a GNU `ld` script links a C `getrandom` in"
)]
fn secure_random_returns_the_bytes_the_kernel_gives() {
    // The byte at each place of the stream is fixed, however the calls split it.
    const SOURCE: &str = "\
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <unistd.h>
ssize_t getrandom(void *buf, size_t len, unsigned int flags) {
    static unsigned given, calls;
    const char *mode = getenv(\"BROLGAC_TEST_KERNEL\");
    if (!mode || flags) return syscall(SYS_getrandom, buf, len, flags);
    calls++;
    fprintf(stderr, \"getrandom %zu\\n\", len);
    if (strcmp(mode, \"fails\") == 0 || (strcmp(mode, \"breaks\") == 0 && calls > 1)) {
        errno = EIO;
        return -1;
    }
    if (strcmp(mode, \"empty\") == 0) return 0;
    if (strcmp(mode, \"interrupted\") == 0 && calls % 2 == 1) {
        errno = EINTR;
        return -1;
    }
    if ((strcmp(mode, \"short\") == 0 || strcmp(mode, \"breaks\") == 0) && len > 3) len = 3;
    for (size_t i = 0; i < len; i++) ((unsigned char *)buf)[i] = (unsigned char)(0x90 + 7 * given++);
    return len;
}
";
    let (_workdir, exe) = program_with_c_functions("SecureRandomKernel", SOURCE);
    let run = |mode: &str| {
        Command::new(&exe)
            .env("BROLGAC_TEST_KERNEL", mode)
            .test_output("SecureRandomKernel")
    };

    let mut given = 0u32;
    let mut take = |count: usize| -> Vec<u8> {
        (0..count)
            .map(|_| {
                let byte = (0x90 + 7 * given).to_le_bytes()[0];
                given += 1;
                byte
            })
            .collect()
    };
    let int = |bytes: Vec<u8>| i32::from_be_bytes(bytes.try_into().expect("four bytes"));
    let array = |bytes: Vec<u8>| {
        let signed: Vec<String> = bytes
            .iter()
            .map(|&b| i8::from_le_bytes([b]).to_string())
            .collect();
        format!("[{}]", signed.join(", "))
    };
    let double = |high: i32, low: i32| {
        let top = i64::from(high.cast_unsigned() >> 6);
        let bottom = i64::from(low.cast_unsigned() >> 5);
        (((top << 27) + bottom) as f64 * 2f64.powi(-53)).to_bits()
    };

    let mut expected = vec![
        "start".to_string(),
        array(take(17)),
        int(take(4)).to_string(),
    ];
    let high = i64::from(int(take(4)));
    expected.push(((high << 32) + i64::from(int(take(4)))).to_string());
    expected.push((take(1)[0] >= 0x80).to_string());
    let three = take(3);
    let float = u32::from_be_bytes([0, three[0], three[1], three[2]]) as f32 * 2f32.powi(-24);
    expected.push(float.to_bits().to_string());
    expected.push(double(int(take(4)), int(take(4))).to_string());
    expected.push((int(take(4)).cast_unsigned() >> 26).to_string());
    expected.push(array(take(5)));
    expected.push(array(take(3)));
    expected.push(format!("[{}, {}]", int(take(4)), int(take(4))));
    expected.push(double(int(take(4)), int(take(4))).to_string());
    for _ in 0..3 {
        expected.push(int(take(4)).to_string());
    }
    for name in ["SHA1PRNG", "sha1prng"] {
        expected.push(format!("{name} SecureRandom not available"));
        expected.push(format!("no such algorithm: {name} for provider SUN"));
    }
    expected.push("end".to_string());
    let expected = format!("{}\n", expected.join("\n"));

    let calls = |out: &std::process::Output| -> Vec<usize> {
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .map(|line| {
                let length = line.strip_prefix("getrandom ").expect("a logged call");
                length.parse().expect("a length")
            })
            .collect()
    };
    let whole = run("whole");
    assert!(whole.status.success(), "{whole:?}");
    assert_eq!(String::from_utf8_lossy(&whole.stdout), expected);
    let lengths = calls(&whole);
    let fixed = [17, 4, 4, 4, 1, 3, 4, 4, 4, 5, 3, 4, 4, 4, 4, 4, 4, 4];
    assert_eq!(lengths[..fixed.len()], fixed);
    // The polar method draws two doubles for each try.
    let gaussian = &lengths[fixed.len()..];
    assert!(
        !gaussian.is_empty() && gaussian.len() % 4 == 0,
        "{lengths:?}"
    );
    assert!(gaussian.iter().all(|&length| length == 4), "{lengths:?}");

    for mode in ["short", "interrupted"] {
        let out = run(mode);
        assert!(out.status.success(), "{mode}: {out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), expected, "{mode}");
    }
    for (mode, report) in [
        ("fails", "getrandom failed"),
        ("breaks", "getrandom failed"),
        ("empty", "getrandom returned 0"),
    ] {
        let out = run(mode);
        assert!(!out.status.success(), "{mode}: {out:?}");
        assert_eq!(String::from_utf8_lossy(&out.stdout), "start\n", "{mode}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(report), "{mode}: {stderr}");
    }
}

#[test]
fn gc_stress_matches_openjdk() {
    let artifacts = assert_differential_parity("GcStress");
    assert!(
        artifacts.jrt_ir().contains("jrt.register_global_root"),
        "{}",
        artifacts.jrt_ir()
    );
    assert!(
        artifacts.jrt_ir().contains("jrt_gc_collect"),
        "{}",
        artifacts.jrt_ir()
    );
}

#[test]
fn gc_stack_map_stress_matches_openjdk() {
    assert_differential_parity_with_opts("GcStackMapStress", OptConfig::disabled());
    assert_differential_parity_with_opts("GcStackMapStress", OptConfig::all_enabled());
}

#[test]
fn gc_stress_every_allocation_matches_openjdk() {
    let fixtures = workspace_root().join("tests").join("fixtures");
    let stress_env = [("JRT_GC_STRESS", "1")];

    for (file, entry) in [
        ("GcStackMapStress.java", "GcStackMapStress"),
        ("Exceptions.java", "Exceptions"),
        ("RecordsAndSwitches.java", "RecordsAndSwitches"),
        ("InlineCastsAndAlloc.java", "InlineCastsAndAlloc"),
        ("InlineArrayAlloc.java", "InlineArrayAlloc"),
        ("ManualClockWindows.java", "ManualClockWindows"),
    ] {
        assert_multi_source_differential_parity_with_env(
            &[fixtures.join(file)],
            entry,
            OptConfig::all_enabled(),
            &stress_env,
        );
    }
}

#[test]
fn trace_rule_masks_only_traces_that_lost_library_frames() {
    let jvm = "E: a\n\tat P.f(P.java:1)\n\tat java.base/java.util.L.g(L.java:9)\n\tat P.main(P.java:2)\n\
               Caused by: E: b\n\tat P.h(P.java:3)\n\t... 3 more\n\
               after\n\
               E: c\n\tat P.f(P.java:1)\nCaused by: E: d\n\t... 1 more\n";
    let ours = "E: a\n\tat P.f(P.java:1)\n\tat java.base/java.util.L.g(L.java:7)\n\tat P.main(P.java:2)\n\
                Caused by: E: b\n\tat P.h(P.java:3)\n\t... 2 more\n\
                after\n\
                E: c\n\tat P.f(P.java:1)\nCaused by: E: d\n\t... 1 more\n";
    let (a, b) = apply_trace_rule(ours.as_bytes(), jvm.as_bytes());
    assert_eq!(a, b);
    assert!(
        a.contains("\t... <n> more\n") && a.contains("\t... 1 more\n"),
        "{a}"
    );

    let wrong_count = ours.replace("E: d\n\t... 1 more", "E: d\n\t... 2 more");
    let (a, b) = apply_trace_rule(wrong_count.as_bytes(), jvm.as_bytes());
    assert_ne!(
        a, b,
        "a trace that lost no library frame compares its count"
    );

    let wrong_line = ours.replace("P.h(P.java:3)", "P.h(P.java:4)");
    let (a, b) = apply_trace_rule(wrong_line.as_bytes(), jvm.as_bytes());
    assert_ne!(a, b, "program frames compare exactly");

    // Program classes in packages the JDK also uses, and a default-package class named `jdk`,
    // print without a module and are compared like any program frame.
    for frame in [
        "javax.demo.J.f(J.java:2)",
        "sun.demo.S.f(S.java:2)",
        "jdk.demo.K.f(K.java:2)",
        "com.sun.demo.C.f(C.java:2)",
        "jdk.f(Main.java:3)",
        "app//L.f(L.java:2)",
    ] {
        let jvm = format!("E: a\n\tat {frame}\n");
        let (a, b) = apply_trace_rule(jvm.as_bytes(), jvm.as_bytes());
        assert_eq!(a, b);
        assert!(a.contains(frame), "{frame} is kept: {a}");
        let wrong = jvm.replace(":2)", ":5)").replace(":3)", ":6)");
        let (a, b) = apply_trace_rule(wrong.as_bytes(), jvm.as_bytes());
        assert_ne!(a, b, "{frame} with a wrong line must fail");
    }
    for frame in [
        "java.logging/java.util.logging.Logger.log(Logger.java:1)",
        "java.base@25/java.lang.Thread.run(Thread.java:1)",
        "loader/mod@1.0/p.Q.f(Q.java:1)",
    ] {
        let jvm = format!("E: a\n\tat {frame}\n");
        let (a, _) = apply_trace_rule(jvm.as_bytes(), b"E: a\n");
        assert_eq!(a, "E: a\n", "{frame} is a library frame");
    }
}

/// Runs the single-file fixture in all three modes with `settings` on both sides: `-ea`,
/// `-Xmx` and `-Xss` for the JVM, the same settings compiled into the program.
fn assert_fixture_parity_with_settings(
    class_name: &str,
    settings: ProgramSettings,
) -> (CompileArtifacts, CompileArtifacts) {
    assert_fixture_parity_with_jvm_options(class_name, settings, &[])
}

fn assert_fixture_parity_with_jvm_options(
    class_name: &str,
    settings: ProgramSettings,
    jvm_options: &[&str],
) -> (CompileArtifacts, CompileArtifacts) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
    );
    assert_class_dir_parity_in(
        workdir.path(),
        class_name,
        &[Invocation {
            jvm_options,
            ..Default::default()
        }],
        settings,
        None,
        IrText::Drop,
    )
}

#[test]
fn system_properties_and_environment_match_openjdk() {
    let env = [
        ("BROLGA_FIXTURE_PLAIN", "plain"),
        ("BROLGA_FIXTURE_EQUALS", "a=b=c"),
        ("BROLGA_FIXTURE_EMPTY", ""),
    ];
    assert_fixture_parity_all_modes("SystemProperties", &env);
    let c_locale = [env[0], env[1], env[2], ("LC_ALL", "C")];
    assert_fixture_parity_all_modes("SystemProperties", &c_locale);
    // In the C locale the JVM's default locale is US English, as a built program's always is.
    assert_fixture_parity_all_modes("DefaultLocale", &[("LC_ALL", "C")]);
}

/// The system's name and version, the encodings, the temporary folder and the zone, by what the
/// environment sets. An empty locale variable counts as unset.
#[test]
fn host_facts_match_openjdk() {
    let unset = [("LC_ALL", ""), ("LC_CTYPE", ""), ("LANG", "")];
    let mut cases = vec![unset.to_vec()];
    for change in [
        ("LANG", "C"),
        ("LANG", "en_US"),
        ("LC_CTYPE", "UTF-8"),
        ("LC_ALL", "C"),
        ("LC_ALL", "xx_YY.UTF-8"),
        ("LC_ALL", "fr_CA.ISO8859-1"),
        ("LC_ALL", "ja_JP.eucJP"),
        ("LC_ALL", "sr_RS.UTF-8@latin"),
        ("TMPDIR", "/nowhere"),
        ("TZ", ""),
        ("TZ", ":Europe/Paris"),
        ("TZ", "Nowhere/City"),
        ("TZ", "UTC0"),
        ("TZ", "GMT+3"),
        ("TZ", "/usr/share/zoneinfo/Asia/Tokyo"),
    ] {
        let mut env = unset.to_vec();
        env.retain(|(name, _)| *name != change.0);
        env.push(change);
        cases.push(env);
    }
    let invocations: Vec<Invocation<'_>> = cases
        .iter()
        .map(|env| Invocation {
            env,
            ..Default::default()
        })
        .collect();
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join("HostFacts547.java")]],
        workdir.path(),
    );
    assert_class_dir_parity_in(
        workdir.path(),
        "HostFacts547",
        &invocations,
        Default::default(),
        None,
        IrText::Drop,
    );
}

/// The environment and a `-D` option are read in the locale's charset, and as UTF-8 in every
/// locale on macOS.
#[test]
fn text_from_the_host_matches_openjdk() {
    for (variable, locale) in [
        ("LC_ALL", ""),
        ("LC_ALL", "C"),
        ("LC_CTYPE", "C"),
        ("LANG", "en_US"),
        ("LC_ALL", "fr_CA.ISO8859-1"),
        ("LC_ALL", "fr_FR.ISO8859-15"),
        ("LC_ALL", "fr_FR.UTF-8"),
    ] {
        let mut env = vec![
            ("HOST_TEXT", "caf\u{e9} \u{20ac} \u{4e16} \u{1f600}"),
            ("HOST_\u{e9}", "name"),
            (TOOL_OPTIONS, "-Dhost.text=\u{e9}\u{4e16}"),
        ];
        for name in ["LC_ALL", "LC_CTYPE", "LANG"] {
            env.push((name, if name == variable { locale } else { "" }));
        }
        assert_fixture_parity_all_modes("HostText547", &env);
    }
}

/// Program classes in `javax`, `sun`, `jdk` and `com.sun`, and a default-package class named
/// `jdk`: their frames print without a module and are compared exactly.
#[test]
fn stack_traces_of_program_classes_in_jdk_package_names_match_openjdk() {
    let root = fixtures_dir().join("packages").join("StackTracePackages");
    let mut sources = Vec::new();
    collect_files_with_ext(&root, "java", &mut sources);
    sources.sort();
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(&[sources], workdir.path());
    assert_class_dir_parity_all_modes(workdir.path(), "StackTracePackages", &[], None);
}

#[test]
fn stack_walker_frames_and_members_match_openjdk() {
    assert_fixture_parity_all_modes("StackWalking", &[]);
}

/// Without optimization the runtime keeps every function and shim as a frame of its own, which
/// the tests' usual runtime inlines away. A walk must start the same with either.
#[test]
fn stack_walker_starts_with_an_unoptimized_runtime() {
    let root = workspace_root();
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root.join("target"), PathBuf::from)
        .join("unoptimized-runtime");
    let built = Command::new("cargo")
        .args([
            "build",
            "--profile",
            "dev",
            "-p",
            "brolga-rt",
            "--target-dir",
        ])
        .arg(&target_dir)
        .current_dir(&root)
        .status()
        .expect("failed to invoke cargo build -p brolga-rt");
    assert!(built.success(), "building the unoptimized runtime failed");

    let (workdir, classes) = javac_with_stdlib(&[fixture("StackWalking.java")]);
    let jvm = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("StackWalking")
        .output()
        .expect("failed to invoke java");
    let exe = workdir.path().join("StackWalking");
    compile_program_to_executable_with_opts(
        &classes,
        "StackWalking",
        &target_dir.join("debug/libbrolga_rt.a"),
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("brolgac compilation failed");
    let native = Command::new(&exe).test_output("StackWalking");
    assert_same_output("unoptimized runtime", &native, &jvm);
}

/// A frame table the allocator has no memory to decode is not a missing caller. No JVM run can
/// stand for it: the preloaded library refuses the runtime's own allocations.
#[test]
fn stack_walk_refused_the_frame_table_says_memory_ran_out() {
    // AddressSanitizer brings its own `malloc`, which the library cannot stand in front of.
    if under_asan() || !on_linux("needs a macOS port: the library defines `malloc`") {
        return;
    }
    let (workdir, classes) = javac_with_stdlib(&[fixture("WalkRefused.java")]);
    let library = build_library(
        workdir.path(),
        "refuse_allocations",
        include_str!("refuse_allocations.c"),
    );
    let exe = workdir.path().join("WalkRefused");
    compile_program_to_executable_with_opts(
        &classes,
        "WalkRefused",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("brolgac compilation failed");
    let mut command = Command::new(&exe);
    // A stress collection would decode the table before the library refuses anything.
    command.env("JRT_GC_STRESS", "0");
    platform::preload(&mut command, &library);
    let output = command.test_output("WalkRefused");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "OutOfMemoryError: Java heap space\nWalkRefused\n",
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn a_started_threads_traces_hold_no_frame_the_jdk_lacks() {
    assert_fixture_parity_all_modes("ThreadStackTraces", &[]);
}

#[test]
fn exit_keeps_buffered_bytes_exactly_as_the_jvm_does() {
    assert_fixture_parity_all_modes("IoExitStreams", &[]);
    assert_fixture_merged_streams_parity("IoExitStreams", &[]);
}

#[test]
fn uncaught_exceptions_print_through_system_err() {
    assert_fixture_parity_all_modes("IoUncaught", &[]);
    assert_fixture_parity_all_modes("IoUncaughtRedirected", &[]);
    assert_fixture_parity_all_modes("IoUncaughtToString", &[]);
    for fixture in ["IoUncaught", "IoUncaughtRedirected", "IoUncaughtToString"] {
        assert_fixture_merged_streams_parity(fixture, &[]);
    }
}

#[test]
fn thread_dump_stack_matches_openjdk() {
    assert_fixture_parity_all_modes("ThreadDumpStack", &[]);
}

#[test]
fn stack_traces_match_openjdk() {
    assert_fixture_parity_all_modes("StackTraces", &[]);
}

/// Capture allocates in every constructor and in every throw the runtime makes, and building a
/// trace allocates strings and elements while holding the exception.
#[test]
fn stack_traces_survive_gc_stress() {
    assert_fixture_parity_all_modes("StackTraces", &[("JRT_GC_STRESS", "1")]);
}

#[test]
fn stack_traces_through_static_initializers_match_openjdk() {
    assert_fixture_parity_all_modes("StackTraceInitializers", &[]);
}

#[test]
fn stack_trace_overrides_match_openjdk() {
    assert_fixture_parity_all_modes("StackTraceOverrides", &[]);
}

/// A class without a `SourceFile` attribute prints `Unknown Source` whether or not it has line
/// numbers, and one without a `LineNumberTable` prints its file alone.
#[test]
fn stack_traces_without_debug_attributes_match_openjdk() {
    for debug in ["-g:none", "-g:lines", "-g:source"] {
        let workdir = TempDir::new().expect("failed to create temp dir");
        let javac = javac_command()
            .arg(debug)
            .arg("-d")
            .arg(workdir.path())
            .arg(fixtures_dir().join("StackTraceDebugInfo.java"))
            .cached_output()
            .expect("failed to invoke javac");
        assert!(
            javac.status.success(),
            "javac {debug} failed: {}",
            String::from_utf8_lossy(&javac.stderr)
        );
        assert_class_dir_parity_all_modes(workdir.path(), "StackTraceDebugInfo", &[], None);
    }
}

/// Running out of heap under a maximum: caught in a loop, around each kind of allocating
/// operation with the heap full, and in a class initializer.
#[test]
fn out_of_memory_error_matches_openjdk() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(24 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("HeapLimit", settings);
}

/// Ordinary objects cannot consume reclaimed error slots or large trace backing.
#[test]
fn repeated_full_heap_errors_keep_their_reserve_private() {
    for name in [
        "ReserveProgress",
        "ReserveLargeProgress",
        "ReserveKeptErrors",
    ] {
        let mib = if under_gc_stress() && name != "ReserveKeptErrors" {
            3
        } else {
            8
        };
        // G1 can fail outside the caught operation on a full small heap. Use the serial
        // collector as in the address-space-refusal comparison.
        assert_fixture_parity_with_jvm_options(
            name,
            ProgramSettings {
                limits: Limits {
                    max_heap: Some(mib << 20),
                    stack_size: None,
                },
                ..Default::default()
            },
            &["-XX:+UseSerialGC"],
        );
    }
}

/// Error reporting on a full heap depends on whether the filler stays reachable after unwind.
#[test]
fn full_heap_error_traces_match_openjdk_with_and_without_retained_filler() {
    fn compare(
        run: &Invocation<'_>,
        what: &str,
        actual: &std::process::Output,
        jvm: &std::process::Output,
    ) {
        assert_eq!(
            actual.status.code(),
            jvm.status.code(),
            "{what}: exit status"
        );
        assert_eq!(actual.stdout, jvm.stdout, "{what}: stdout");
        if run.args == ["0"] {
            // A mapped cap can leave a free slot for the prefix before the handler runs out of
            // memory. Permit only that prefix before the JVM's exact fatal line, with no frames.
            assert_eq!(
                jvm.stderr
                    .split(|&byte| byte == b'\n')
                    .filter(|line| !line.is_empty())
                    .count(),
                1,
                "{what}: the retained filler prevents a trace"
            );
            let stderr = actual
                .stderr
                .strip_prefix(b"Exception in thread \"main\" ")
                .unwrap_or(&actual.stderr);
            assert_eq!(stderr, jvm.stderr, "{what}: retained-filler diagnostic");
        } else {
            let frames = String::from_utf8_lossy(&jvm.stderr)
                .lines()
                .filter(|line| line.starts_with("\tat FullTrace."))
                .count();
            assert!(
                frames > 0,
                "{what}: the released filler permits the full captured trace"
            );
            assert_eq!(actual.stderr, jvm.stderr, "{what}: full trace");
        }
    }
    let workdir = TempDir::new().expect("a fixture directory can be made");
    compile_java_stages(&[vec![fixture("FullTrace.java")]], workdir.path());
    // Stress visits the whole list at every allocation. Bound the quadratic walk while still
    // filling the heap; the regular runs cover both limits from the reserve study.
    let limits = if under_gc_stress() {
        &[4usize][..]
    } else {
        &[16, 32][..]
    };
    for &mib in limits {
        assert_class_dir_parity_in_with(
            workdir.path(),
            "FullTrace",
            &[
                Invocation {
                    args: &["0"],
                    ..Default::default()
                },
                Invocation {
                    args: &["1"],
                    ..Default::default()
                },
            ],
            ProgramSettings {
                limits: Limits {
                    max_heap: Some(mib << 20),
                    stack_size: None,
                },
                ..Default::default()
            },
            None,
            IrText::Drop,
            compare,
        );
    }
}

/// Capturing the capped trace under allocation failure and printing it after releasing filler.
#[test]
fn a_full_heap_captures_and_prints_a_capped_trace() {
    let workdir = TempDir::new().expect("a fixture directory can be made");
    compile_java_stages(&[vec![fixture("FullHeapTrace.java")]], workdir.path());
    let limits = if under_gc_stress() {
        &[4usize][..]
    } else {
        &[16, 32][..]
    };
    for &mib in limits {
        assert_class_dir_parity_in_with(
            workdir.path(),
            "FullHeapTrace",
            &[Invocation {
                args: &["1024"],
                ..Default::default()
            }],
            ProgramSettings {
                limits: Limits {
                    max_heap: Some(mib << 20),
                    stack_size: None,
                },
                ..Default::default()
            },
            None,
            IrText::Drop,
            |_, what, actual, jvm| {
                // OpenJDK's emergency OOME has 32 frames here. Its depth is unspecified;
                // the native reserve must still support its complete 1,024-frame runtime cap.
                assert_eq!(actual.status.code(), jvm.status.code(), "{what}: status");
                assert_eq!(actual.stdout, jvm.stdout, "{what}: stdout");
                let native_text = String::from_utf8_lossy(&actual.stderr);
                let oracle_text = String::from_utf8_lossy(&jvm.stderr);
                let native: Vec<_> = native_text.lines().collect();
                let oracle: Vec<_> = oracle_text.lines().collect();
                assert!(
                    !oracle.is_empty() && !native.is_empty(),
                    "{what}: diagnostic"
                );
                assert_eq!(native[0], oracle[0], "{what}: error description");
                assert_eq!(brolga_rt::stack_trace::MAX_STACK_TRACE_DEPTH, 1024);
                assert_eq!(
                    native.len() - 1,
                    brolga_rt::stack_trace::MAX_STACK_TRACE_DEPTH,
                    "{what}: native trace depth"
                );
                assert!(
                    native[1..]
                        .iter()
                        .all(|line| line.starts_with("\tat FullHeapTrace.deep(")),
                    "{what}: only the captured application frames"
                );
                assert!(
                    oracle.len() <= native.len(),
                    "{what}: native trace covers the oracle"
                );
                assert_eq!(
                    &native[..oracle.len()],
                    oracle.as_slice(),
                    "{what}: every JVM frame matches"
                );
            },
        );
    }
}

/// An array longer than the JVM allows throws `OutOfMemoryError` naming the size limit, ahead of
/// the heap check, for every element type and through every way to allocate one.
#[test]
fn arrays_past_the_length_limit_throw_as_on_the_jvm() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(64 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("ArraySizeLimit", settings);
}

/// `Runtime`'s memory methods keep `free <= total <= max`, with a maximum heap and without.
#[test]
fn runtime_memory_matches_openjdk() {
    let limited = ProgramSettings {
        limits: Limits {
            max_heap: Some(64 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("RuntimeMemory", limited);
    assert_fixture_parity_with_settings("RuntimeMemory", ProgramSettings::default());
}

/// Finite backing budgets cover scalar/array/string/native owners and a task's first allocation.
#[test]
fn finite_heap_allocation_paths_match_openjdk() {
    for mib in [16, 32] {
        assert_fixture_parity_with_settings(
            "MappedHeapPaths",
            ProgramSettings {
                limits: Limits {
                    max_heap: Some(mib << 20),
                    stack_size: None,
                },
                ..Default::default()
            },
        );
    }
}

/// The tightest `memory.max` of this process's cgroups, which also holds for the programs it runs.
fn container_memory_limit() -> Option<i64> {
    let groups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let own = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
    Path::new(own)
        .ancestors()
        .filter_map(|group| {
            let file = Path::new("/sys/fs/cgroup").join(group).join("memory.max");
            fs::read_to_string(file).ok()?.trim().parse().ok()
        })
        .min()
}

/// `maxMemory` is the limit in force: the environment's, else the program's, else what a
/// container leaves the heap, else the machine's physical memory.
#[test]
fn runtime_max_memory_is_the_limit_in_force() {
    let physical = on_linux("needs a macOS port: physical memory is read from `/proc/meminfo`")
        .then(|| {
            fs::read_to_string("/proc/meminfo")
                .expect("read meminfo")
                .lines()
                .find_map(|line| line.strip_prefix("MemTotal:")?.strip_suffix("kB"))
                .expect("MemTotal")
                .trim()
                .parse::<i64>()
                .expect("a number")
                * 1024
        })
        .map(|physical| match container_memory_limit() {
            Some(limit) if limit < physical => limit - (16 << 20) - limit / 10,
            _ => physical,
        });
    let (workdir, binaries) = javac_with_stdlib(&[fixture("RuntimeMemory.java")]);
    for (compiled, runs) in [
        (None, [(None, physical), (Some("48m"), Some(48 << 20))]),
        (
            Some(64 << 20),
            [(None, Some(64 << 20)), (Some("32m"), Some(32 << 20))],
        ),
    ] {
        let exe = workdir.path().join("RuntimeMemory");
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: compiled,
                stack_size: None,
            },
            ..Default::default()
        };
        compile_program_to_executable_with_options(
            &binaries,
            "RuntimeMemory",
            runtime_staticlib(),
            &exe,
            OptConfig::all_enabled(),
            settings,
        )
        .expect("brolgac compilation failed");
        for (variable, expected) in runs {
            let Some(expected) = expected else { continue };
            let mut command = Command::new(&exe);
            command.arg("exact").env_remove("BROLGA_MAX_HEAP");
            if let Some(value) = variable {
                command.env("BROLGA_MAX_HEAP", value);
            }
            let out = command.test_output("RuntimeMemory");
            assert_eq!(
                String::from_utf8(out.stdout).unwrap(),
                format!("{expected} {expected}\n"),
                "compiled {compiled:?}, BROLGA_MAX_HEAP {variable:?}"
            );
        }
    }
}

#[test]
fn runtime_processors_matches_openjdk() {
    assert_fixture_parity_with_settings("RuntimeProcessors", ProgramSettings::default());
}

/// The processor count is the JVM's under the same affinity mask, and `Runtime.gc` collects.
#[test]
fn available_processors_follows_the_affinity_mask() {
    let (workdir, binaries) = javac_with_stdlib(&[fixture("RuntimeProcessors.java")]);
    let exe = workdir.path().join("RuntimeProcessors");
    compile_program_to_executable_with_opts(
        &binaries,
        "RuntimeProcessors",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("brolgac compilation failed");

    if on_linux("Linux only: Apple Silicon has no processor affinity, and `taskset` sets it") {
        let status = fs::read_to_string("/proc/self/status").expect("read status");
        let allowed: Vec<u32> = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .expect("Cpus_allowed_list")
            .trim()
            .split(',')
            .flat_map(|range| {
                let (first, last) = range.split_once('-').unwrap_or((range, range));
                let number = |text: &str| text.parse::<u32>().expect("a processor number");
                number(first)..=number(last)
            })
            .collect();
        for size in [1, 3, allowed.len()] {
            let mask = allowed
                .iter()
                .take(size)
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let jvm = oracle::Java::wrap(Command::new("taskset"))
                .args(["-c", &mask, "java", oracle::NO_PERF_DATA, "-cp"])
                .arg(workdir.path())
                .args(["RuntimeProcessors", "count"])
                .output()
                .expect("run java under taskset");
            assert!(jvm.status.success(), "{mask}: {jvm:?}");
            let native = Command::new("taskset")
                .args(["-c", &mask])
                .arg(&exe)
                .arg("count")
                .test_output("RuntimeProcessors");
            assert_eq!(
                String::from_utf8_lossy(&native.stdout),
                String::from_utf8_lossy(&jvm.stdout),
                "processors {mask}"
            );
        }
    }

    let collects = Command::new(&exe)
        .arg("collects")
        .test_output("RuntimeProcessors");
    assert_eq!(String::from_utf8_lossy(&collects.stdout), "8388608\ntrue\n");
}

/// Runtime-built exception messages are fresh strings, and a loop of distinct ones finishes
/// under a heap far smaller than the messages together.
#[test]
fn exception_messages_are_fresh_strings() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(4 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("ExceptionMessages", settings);
}

/// A hundred thousand distinct strings interned and dropped finish in a 64 MiB heap, because an
/// interned string no program reference holds can be collected, as on the JVM.
#[test]
fn interned_strings_nothing_references_are_collected() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(64 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("InternRetention", settings);
}

/// Unbounded recursion of several shapes, at the default stack size and a smaller one.
#[test]
fn stack_overflow_error_matches_openjdk() {
    for stack_size in [1 << 20, 256 << 10] {
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: None,
                stack_size: Some(stack_size),
            },
            ..Default::default()
        };
        assert_fixture_parity_with_settings("StackLimit", settings);
    }
}

/// A `fillInStackTrace` override that constructs another exception of its class recurses
/// through the built-in constructor, which the runtime runs, so the runtime checks the stack
/// before each call.
#[test]
fn recursive_fill_in_stack_trace_ends_in_stack_overflow_error() {
    for stack_size in [1 << 20, 256 << 10] {
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: None,
                stack_size: Some(stack_size),
            },
            ..Default::default()
        };
        assert_fixture_parity_with_settings("FillInStackTraceRecursion", settings);
    }
}

/// The default thread stack is the JVM's on this architecture, tested by proxy: the fixture's
/// depth overflows a 1 MiB stack and fits in a 2 MiB one, so parity at the default settings tells
/// the two defaults apart. The JVM runs interpreted, because its compiled frames are about twice
/// its interpreted ones and which it uses depends on when the JIT compiles. `-Xint` does not
/// change its stack size.
///
/// The fixture's `DEPTH` must exceed the deepest level every side reaches at 1 MiB and stay below
/// the deepest each reaches at 2 MiB. `DefaultStack probe` prints that level. When chosen:
///
/// | Side | x86-64 1m / 2m | aarch64 1m / 2040k |
/// | --- | ---: | ---: |
/// | JVM interpreter | 894 / 1,887 | 878 / 1,849 |
/// | native, optimizer on or off | 1,109 / 2,220 | 1,128 / 2,250 |
///
/// To recalibrate, run the probe on the JVM with `-Xint -Xss1m` and `-Xss2m` and natively with
/// `--stack-size 1m` and `2m`, on both architectures, and set `DEPTH` between the largest 1 MiB
/// level and the smallest 2 MiB one. If none lies between, change the parameter count.
#[test]
fn default_stack_size_matches_openjdk() {
    let (workdir, binaries) = javac_with_stdlib(&[fixture("DefaultStack.java")]);
    let stdout = |out: std::process::Output| {
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let jvm = |xss: Option<&str>, args: &[&str]| {
        stdout(
            oracle::java()
                .arg("-Xint")
                .args(xss.map(|x| format!("-Xss{x}")))
                .arg("-cp")
                .arg(workdir.path())
                .arg("DefaultStack")
                .args(args)
                .output()
                .expect("failed to invoke java"),
        )
    };
    let (small, large) = (jvm(Some("1m"), &[]), jvm(Some("2m"), &[]));
    assert!(
        small.contains("overflowed") && large.contains("reached"),
        "the JVM's interpreter must overflow the fixture's depth at 1 MiB and reach it at 2 MiB, \
         but printed {small:?} at -Xss1m (probe: {:?}) and {large:?} at -Xss2m (probe: {:?}); \
         recalibrate DEPTH as this test's comment says",
        jvm(Some("1m"), &["probe"]),
        jvm(Some("2m"), &["probe"]),
    );
    // The explicit sizes run first, so a mismatch at the default means the default is wrong.
    for (xss, stack_size, expected) in [
        (Some("1m"), Some(1 << 20), small),
        (Some("2m"), Some(2 << 20), large),
        (None, None, jvm(None, &[])),
    ] {
        let label = xss.unwrap_or("default");
        let exe = workdir.path().join(format!("DefaultStack-{label}"));
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: None,
                stack_size,
            },
            ..Default::default()
        };
        compile_program_to_executable_with_options(
            &binaries,
            "DefaultStack",
            runtime_staticlib(),
            &exe,
            test_build(OptConfig::all_enabled()),
            settings,
        )
        .expect("brolgac compilation failed");
        let native =
            |args: &[&str]| stdout(Command::new(&exe).args(args).test_output("DefaultStack"));
        let printed = native(&[]);
        if printed != expected {
            let moved = match (xss, printed.contains("overflowed")) {
                (None, _) => {
                    "both explicit sizes matched, so the default stack size is not the JVM's"
                }
                (Some(_), true) => "native frames grew: the depth overflowed where the JVM's fit",
                (Some(_), false) => {
                    "native frames shrank: the depth fit where the JVM's overflowed"
                }
            };
            panic!(
                "DefaultStack at stack size {label}: native printed {printed:?}, the JVM's \
                 interpreter {expected:?}. {moved}. Probe: native {:?}, JVM {:?}. Recalibrate \
                 DEPTH as this test's comment says.",
                native(&["probe"]),
                jvm(xss, &["probe"]),
            );
        }
    }
}

/// The environment overrides the limits compiled into a program, and an unusable value or a
/// limit too small to start ends the process before `main` with a message and status 1.
#[test]
fn limit_settings_follow_the_environment() {
    let (workdir, binaries) = javac_with_stdlib(&[fixture("LimitSettings.java")]);
    let exe = workdir.path().join("LimitSettings");
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(4 << 20),
            stack_size: Some(64 << 10),
        },
        ..Default::default()
    };
    compile_program_to_executable_with_options(
        &binaries,
        "LimitSettings",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
        settings,
    )
    .expect("brolgac compilation failed");
    let run = |env: &[(&str, &str)]| {
        let out = Command::new(&exe)
            .envs(env.iter().copied())
            .test_output("LimitSettings");
        (
            out.status.code(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    let on_stack = |kb: &str, env: &[(&str, &str)]| {
        let out = Command::new("sh")
            .arg("-c")
            .arg(format!("ulimit -s {kb} && exec \"$0\""))
            .arg(&exe)
            .envs(env.iter().copied())
            .test_output("LimitSettings");
        (
            out.status.code(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    };
    let fits = "array 8388608\ndepth 20000\n";
    let fails = "array java.lang.OutOfMemoryError: Java heap space\n\
                 depth java.lang.StackOverflowError\n";
    assert_eq!(run(&[]), (Some(0), fails.to_owned(), String::new()));
    // A small thread stack keeps a smaller reserve, down to `MIN_STACK_RESERVE`, so a program
    // that needs little stack still starts, whatever stack size it asks for.
    for kb in ["256", "128", "112"] {
        for env in [&[][..], &[("BROLGA_STACK_SIZE", "1m")][..]] {
            assert_eq!(
                on_stack(kb, env),
                (Some(0), fails.to_owned(), String::new()),
                "{kb} KB stack, {env:?}"
            );
        }
    }
    let roomy = [("BROLGA_MAX_HEAP", "64m"), ("BROLGA_STACK_SIZE", "8M")];
    // A limit past the address space (the first is 2^48 bytes), ones near half of it, and an
    // unlimited one all start the program with the stack size it asked for.
    if on_linux("needs a macOS expectation: macOS caps a stack limit at 64 MiB") {
        for kb in ["274877906944", "68719476736", "17179869184", "unlimited"] {
            assert_eq!(
                on_stack(kb, &[]),
                (Some(0), fails.to_owned(), String::new()),
                "{kb} KB stack limit"
            );
            assert_eq!(
                on_stack(kb, &roomy),
                (Some(0), fits.to_owned(), String::new()),
                "{kb} KB stack limit, {roomy:?}"
            );
        }
    }
    assert_eq!(run(&roomy), (Some(0), fits.to_owned(), String::new()));
    // Stack size 0 means the default, 1m, which holds the recursion.
    let (_, out, _) = run(&[("BROLGA_STACK_SIZE", "0")]);
    assert!(out.ends_with("depth 20000\n"), "{out}");

    let startup = |what: &str| format!("Error occurred during initialization\n{what}\n");
    let (status, out, diagnostic) = run(&[("BROLGA_MAX_HEAP", "1")]);
    assert_eq!((status, out.as_str()), (Some(1), ""));
    let minimum = diagnostic
        .strip_prefix("Error occurred during initialization\nToo small maximum heap: minimum is ")
        .and_then(|text| text.strip_suffix(" bytes\n"))
        .expect("startup names the minimum heap")
        .parse::<usize>()
        .expect("a byte count");
    assert_eq!(minimum % (1 << 20), 0);
    assert!(minimum >= 3 << 20);
    for size in [minimum - 1, minimum / 2] {
        assert_eq!(
            run(&[("BROLGA_MAX_HEAP", &size.to_string())]),
            (Some(1), String::new(), diagnostic.clone())
        );
    }
    assert_eq!(
        run(&[("BROLGA_MAX_HEAP", &minimum.to_string())]),
        (Some(0), fails.to_owned(), String::new())
    );
    assert_eq!(
        run(&[("BROLGA_STACK_SIZE", "1")]),
        (
            Some(1),
            String::new(),
            startup("Too small thread stack size")
        )
    );
    // A thread stack with less than the smallest reserve below `main` cannot start.
    assert_eq!(
        on_stack("48", &[]),
        (
            Some(1),
            String::new(),
            startup("Too small thread stack size")
        )
    );
    for (var, what) in [
        ("BROLGA_MAX_HEAP", "maximum heap size"),
        ("BROLGA_STACK_SIZE", "thread stack size"),
    ] {
        for bad in ["-1", "+8m", " 8m", "8m ", "", "8x", "99999999999999999999"] {
            assert_eq!(
                run(&[(var, bad)]),
                (
                    Some(1),
                    String::new(),
                    format!("Invalid {what}: {var}={bad}\n")
                ),
                "{var}={bad:?}"
            );
        }
    }
    assert_eq!(
        run(&[("BROLGA_MAX_HEAP", "0")]),
        (
            Some(1),
            String::new(),
            "Invalid maximum heap size: BROLGA_MAX_HEAP=0\n".to_owned()
        )
    );
}

/// A program starts with SIGINT at its default action even when the test run inherited it as
/// ignored, as a run started in the background by a shell does. The test runs itself again with
/// SIGINT ignored, and the inner run starts a shell that signals itself.
#[test]
fn programs_start_with_default_signal_dispositions() {
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    use std::time::Duration;
    use test_program::{RunLimits, run_with_limits};

    const INNER: &str = "BROLGAC_TEST_INNER_SIGNAL_RUN";
    if std::env::var_os(INNER).is_some() {
        // SAFETY: An all-zero `sigaction` is a valid value.
        let mut current: libc::sigaction = unsafe { std::mem::zeroed() };
        // SAFETY: A null new action changes nothing, and `current` is a live local.
        let read = unsafe { libc::sigaction(libc::SIGINT, std::ptr::null(), &mut current) };
        assert_eq!(read, 0, "read the action of SIGINT");
        assert_eq!(
            current.sa_sigaction,
            libc::SIG_IGN,
            "SIGINT is ignored here"
        );
        let ran = run_with_limits(
            Command::new("sh").args(["-c", "kill -INT $$; echo survived"]),
            "self-signalling shell",
            Stdio::null(),
            RunLimits {
                cpu_time: Duration::from_secs(10),
                ..RunLimits::DEFAULT
            },
        )
        .expect("the shell stays inside its limits");
        assert_eq!(ran.status.signal(), Some(libc::SIGINT), "{ran:?}");
        assert!(ran.stdout.is_empty(), "the shell went on after its signal");
        return;
    }
    // Starts the launcher once here, so that the inner run finds it built and closed. Two
    // processes that build it together can start it while the other still has it open.
    run_with_limits(
        &mut Command::new("true"),
        "true",
        Stdio::null(),
        RunLimits::DEFAULT,
    )
    .expect("true stays inside its limits");
    let mut inner = Command::new(std::env::current_exe().expect("the test binary"));
    inner
        .args([
            "--exact",
            "runtime::programs_start_with_default_signal_dispositions",
        ])
        .env(INNER, "1");
    // SAFETY: `signal` is async-signal-safe.
    unsafe {
        inner.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
            Ok(())
        });
    }
    let out = inner.output().expect("run the test binary again");
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A stopped test program reports the fixture and the limit that stopped it.
#[test]
fn runaway_programs_report_the_limit_they_hit() {
    use std::time::Duration;
    use test_program::{RunLimits, run_with_limits};

    let (workdir, binaries) = javac_with_stdlib(&[fixture("Runaway.java")]);
    let exe = workdir.path().join("Runaway");
    compile_program_to_executable_with_opts(
        &binaries,
        "Runaway",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("compile the runaway fixture");

    let limits = RunLimits {
        memory_mib: 64,
        cpu_time: Duration::from_secs(10),
        ..RunLimits::DEFAULT
    };
    let allocates = run_with_limits(
        Command::new(&exe)
            .arg("allocate")
            .env_remove("BROLGA_MAX_HEAP"),
        "Runaway allocation",
        Stdio::null(),
        limits,
    )
    .expect_err("retaining arrays forever must hit the memory limit");
    assert_eq!(
        allocates.to_string(),
        "Runaway allocation exceeded its 64 MiB resident memory limit",
    );

    let spins = run_with_limits(
        &mut Command::new(&exe),
        "Runaway loop",
        Stdio::null(),
        RunLimits {
            cpu_time: Duration::from_millis(250),
            ..limits
        },
    )
    .expect_err("a loop without allocations must hit the CPU-time limit");
    assert_eq!(
        spins.to_string(),
        "Runaway loop exceeded its 250ms CPU-time limit",
    );
}

/// The time limits count the program's CPU time and its stretches without any, not the
/// wall-clock time a busy machine takes to schedule it.
#[test]
fn time_limits_follow_cpu_use_not_the_clock() {
    use std::time::Duration;
    use test_program::{LimitExceeded, RunLimits, TimeLimit, run_with_limits};

    let run = |script: &str, limits: RunLimits| {
        run_with_limits(
            Command::new("sh").args(["-c", script]),
            "shell script",
            Stdio::null(),
            limits,
        )
    };
    let limits = RunLimits {
        cpu_time: Duration::from_millis(200),
        idle_time: Duration::from_secs(30),
        ..RunLimits::DEFAULT
    };

    // A second of waiting is five times the CPU limit and fails nothing, as when a loaded host
    // schedules a correct program late.
    let waited = run("sleep 1", limits).expect("a program that waits uses no CPU");
    assert!(waited.status.success());

    // A program that waits for something that never comes is stopped by the idle limit.
    let hung = run(
        "sleep 1000",
        RunLimits {
            idle_time: Duration::from_millis(300),
            ..limits
        },
    )
    .expect_err("a hung program must hit the idle limit");
    assert_eq!(
        hung,
        LimitExceeded::Time {
            fixture: "shell script".into(),
            limit: TimeLimit::Idle,
            duration: Duration::from_millis(300),
        }
    );

    // One that keeps a little CPU use going and never finishes is stopped by the wall-clock
    // backstop, ten times the CPU limit.
    let trickles = run("while :; do sleep 0.05; done", limits)
        .expect_err("a program that never finishes must hit the wall-clock limit");
    assert_eq!(
        trickles,
        LimitExceeded::Time {
            fixture: "shell script".into(),
            limit: TimeLimit::Wall,
            duration: Duration::from_secs(2),
        }
    );
}

/// A program that prints a line and then waits for good, on a thread with a name to look for in
/// a thread dump.
fn hanging_jvm_program() -> TempDir {
    let sources = TempDir::new().expect("a scratch folder");
    let source = sources.path().join("OracleHang.java");
    fs::write(
        &source,
        r#"public class OracleHang {
    public static void main(String[] args) throws Exception {
        Thread worker = new Thread(() -> {
            try {
                Thread.sleep(Long.MAX_VALUE);
            } catch (InterruptedException e) {
                throw new IllegalStateException(e);
            }
        }, "never-ending-worker");
        worker.start();
        System.out.println("started");
        System.out.flush();
        worker.join();
    }
}
"#,
    )
    .expect("write the hanging program");
    let classes = TempDir::new().expect("a scratch folder");
    compile_java_stages(&[vec![source]], classes.path());
    classes
}

/// The JVM side of a differential test has no way to end a JVM that never does, unless the
/// harness does it. The run ends at its limit and fails with the JVM's thread dump.
#[test]
fn a_jvm_that_never_ends_is_stopped_and_reported_with_its_thread_dump() {
    use std::time::{Duration, Instant};

    let classes = hanging_jvm_program();
    // Long enough for a loaded host to start the JVM and its worker thread.
    let limit = Duration::from_secs(15);
    let started = Instant::now();
    let hang = oracle::java()
        .limit(limit)
        .arg("-cp")
        .arg(classes.path())
        .arg("OracleHang")
        .try_output()
        .expect("start java")
        .expect_err("a JVM that never ends must be stopped");
    assert!(
        started.elapsed() < limit + Duration::from_secs(60),
        "the run took {:?}",
        started.elapsed()
    );
    let message = hang.to_string();
    for needed in [
        "did not end within 15s",
        "never-ending-worker",
        "OracleHang.main",
    ] {
        assert!(
            message.contains(needed),
            "{needed:?} is missing from\n{message}"
        );
    }
    assert_eq!(
        String::from_utf8_lossy(hang.stdout()).lines().next(),
        Some("started")
    );
}

/// The same when the test reads the JVM's streams itself, so the dump comes from `jcmd` and not
/// from the standard output.
#[test]
fn a_jvm_on_streams_the_test_reads_is_stopped_with_its_thread_dump() {
    use std::time::Duration;

    let classes = hanging_jvm_program();
    let hang = oracle::java()
        .limit(Duration::from_secs(15))
        .arg("-cp")
        .arg(classes.path())
        .arg("OracleHang")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start java")
        .wait_or_hang()
        .expect("wait for java")
        .expect_err("a JVM that never ends must be stopped");
    let message = hang.to_string();
    for needed in [
        "did not end within 15s",
        "never-ending-worker",
        "OracleHang.main",
    ] {
        assert!(
            message.contains(needed),
            "{needed:?} is missing from\n{message}"
        );
    }
}

/// The list that `oracle::stop` walks can be out of date by the time it signals. A child may have
/// been reaped, and its pid given to a stranger.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS expectation: no descendant is held or signalled there"
)]
fn a_listed_descendant_that_is_no_longer_one_gets_no_signal() {
    use std::{
        io::{BufRead, BufReader, Write},
        time::Duration,
    };

    // It starts a child, and kills and reaps it when told to.
    let mut shell = Command::new("sh");
    shell
        .args([
            "-c",
            "sleep 60 & echo $!; read go; kill $!; wait $!; echo reaped; read end",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut root = dies_with_test(&mut shell).spawn().expect("start sh");
    let mut lines = BufReader::new(root.stdout.take().expect("piped")).lines();
    let mut line = || lines.next().expect("a line").expect("read from sh");
    let child: u32 = line().parse().expect("the child's pid");
    let mut stranger = dies_with_test(Command::new("sleep").arg("60"))
        .spawn()
        .expect("start sleep");
    let watched = crate::platform::ProcessHandle::open(stranger.id()).expect("watch sleep");

    let mut list = crate::platform::processes();
    assert!(list.contains(&(child, root.id())), "the child is listed");
    // The stranger stands for a listed pid that was given out again.
    list.push((stranger.id(), root.id()));
    let tree = oracle::Tree::hold(root.id(), &list);
    assert!(tree.holds(child), "the child is held");
    assert!(!tree.holds(stranger.id()), "the stranger is held");

    writeln!(root.stdin.as_mut().expect("piped"), "go").expect("write to sh");
    assert_eq!(line(), "reaped");
    assert!(
        !oracle::Tree::hold(root.id(), &list).holds(child),
        "a reaped child is held"
    );
    tree.signal(libc::SIGKILL);
    root.wait().expect("reap sh");
    let signalled = watched.exited_within(Duration::from_millis(500));
    watched.signal(libc::SIGKILL);
    watched.reap(&mut stranger).expect("reap sleep");
    assert!(!signalled, "the stranger was signalled");
}

/// A JVM under a shell must not outlive the run because the shell ended first.
#[test]
fn a_descendant_is_ended_though_the_root_ended_before_the_signals() {
    use std::{
        io::{BufRead, BufReader},
        time::{Duration, Instant},
    };

    let mut shell = Command::new("sh");
    shell
        .args(["-c", "sleep 60 & echo $!; wait"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut root = dies_with_test(&mut shell).spawn().expect("start sh");
    let child: u32 = BufReader::new(root.stdout.take().expect("piped"))
        .lines()
        .next()
        .expect("a line")
        .expect("read from sh")
        .parse()
        .expect("the child's pid");
    let tree = oracle::Tree::hold(root.id(), &crate::platform::processes());
    root.kill().expect("kill sh");
    oracle::wait_until_exited(root.id());
    tree.kill();
    root.wait().expect("reap sh");
    let deadline = Instant::now() + Duration::from_secs(10);
    while crate::platform::process_state(child).is_some_and(|state| state != 'Z') {
        assert!(
            Instant::now() < deadline,
            "process {child} outlived its run"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// With no maximum heap and an address space limit, the system allocator refuses instead. A
/// refused allocation collects before it fails, so the program recovers from its first error as
/// on the JVM. With nothing left, the implicit exceptions are still thrown and caught, because
/// building an exception, its message and its trace takes nothing from the Rust heap. ASan
/// reserves more address space than the limit allows, and a collection at every allocation would
/// take hours to fill the heap, so neither applies here.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a refused allocation is forced with an address-space limit, which macOS rejects"
)]
fn system_allocator_refusal_throws_as_on_the_jvm() {
    assert_parity_under_address_limit("SystemMemoryLimit");
}

/// Private slots stay private with no heap maximum when the system refuses backing.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: refused backing requires an address-space limit"
)]
fn repeated_errors_keep_their_reserve_private_under_system_refusal() {
    assert_parity_under_address_limit("ReserveProgress");
}

/// Every implicit check and failed-initialization reuse remains catchable on a full finite heap.
#[test]
fn implicit_errors_on_a_full_finite_heap_match_openjdk() {
    let mib = if under_gc_stress() { 4 } else { 16 };
    assert_fixture_parity_with_jvm_options(
        "SystemMemoryLimit",
        ProgramSettings {
            limits: Limits {
                max_heap: Some(mib << 20),
                stack_size: None,
            },
            ..Default::default()
        },
        &["-XX:+UseSerialGC"],
    );
}

/// The runtime's own buffers (number and name formatting, string building, case mapping,
/// interning) under the same limit. Whichever allocation the limit refuses first, the heap's or a
/// buffer's, the program sees `OutOfMemoryError` and goes on, where Rust's allocation-failure
/// message used to end the process.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a refused allocation is forced with an address-space limit, which macOS rejects"
)]
fn system_allocator_refusal_in_runtime_buffers_throws_as_on_the_jvm() {
    assert_parity_under_address_limit("SystemMemoryBuffers");
}

/// Runs the fixture `name` on the JVM with a 16 MiB heap and natively with no maximum heap under a 64 MB
/// address space limit, and requires the same output. The serial collector's result does not
/// depend on thread scheduling; G1 at this heap size once failed the fixture's last allocation on
/// a loaded machine. ASan reserves more address space than the limit allows, and a collection at
/// every allocation would take hours to fill the heap, so neither applies.
fn assert_parity_under_address_limit(name: &str) {
    if under_asan() {
        return;
    }
    let (workdir, binaries) = javac_with_stdlib(&[fixture(&format!("{name}.java"))]);

    let jvm = oracle::java()
        .arg("-Xmx16m")
        .arg("-XX:+UseSerialGC")
        .arg("-cp")
        .arg(workdir.path())
        .arg(name)
        .output()
        .expect("failed to invoke java");
    assert!(jvm.status.success(), "{jvm:?}");
    let expected = String::from_utf8(jvm.stdout).expect("java prints UTF-8");

    let exe = workdir.path().join(name);
    compile_program_to_executable_with_options(
        &binaries,
        name,
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
        ProgramSettings::default(),
    )
    .expect("brolgac compilation failed");
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 64000 && exec \"$0\"")
        .arg(&exe)
        .env_remove("JRT_GC_STRESS")
        .test_output(name);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{stdout}\n{stderr}", out.status);
    assert_eq!(stdout, expected, "{stderr}");
}

/// A write that has to wait copies its array in a program with a hook. With no memory for the
/// copy it throws `OutOfMemoryError`, and the stream still works. The JVM keeps such a copy
/// outside its heap, where `-Xmx` does not reach, so this checks the native program alone. ASan
/// reserves more address space than the limit allows, so it is skipped there.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a refused allocation is forced with an address-space limit, which macOS rejects"
)]
fn a_waiting_write_with_no_memory_for_its_copy_throws() {
    if under_asan() {
        return;
    }
    let (workdir, binaries) = javac_with_stdlib(&[fixture("WriteCopyMemory.java")]);
    let exe = workdir.path().join("WriteCopyMemory");
    compile_program_to_executable_with_options(
        &binaries,
        "WriteCopyMemory",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
        ProgramSettings::default(),
    )
    .expect("brolgac compilation failed");
    let (name, fifo) = make_fifo(&workdir, "fifo")
        .split_once('=')
        .expect("a variable and its value");
    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 320000 && exec \"$0\"")
        .arg(&exe)
        .env(name, fifo)
        .test_output("WriteCopyMemory");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{stderr}", out.status);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        "refused: Java heap space\nsmall\nhook\n",
        "{stderr}"
    );
}

/// The heap cannot take the stack's address space after startup, and registered hooks keep
/// their own stacks even when the heap fills what remains. ASan maps too much address space for
/// this limit.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a full address space is forced with an address-space limit, which macOS rejects"
)]
fn a_deep_call_with_the_address_space_full_throws_and_runs_hooks() {
    if under_asan() {
        return;
    }
    let (workdir, binaries) = javac_with_stdlib(&[fixture("DeepWhenFull.java")]);
    let exe = workdir.path().join("DeepWhenFull");
    compile_program_to_executable_with_options(
        &binaries,
        "DeepWhenFull",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
        ProgramSettings::default(),
    )
    .expect("brolgac compilation failed");
    for args in [&[][..], &["two"][..]] {
        let jvm = oracle::java()
            .arg("-Xmx128m")
            .arg("-XX:+UseSerialGC")
            .arg("-cp")
            .arg(workdir.path())
            .arg("DeepWhenFull")
            .args(args)
            .output()
            .expect("failed to invoke java");
        assert!(jvm.status.success(), "{jvm:?}");
        let out = Command::new("sh")
            .arg("-c")
            .arg("ulimit -v 307200 && exec \"$0\" \"$@\"")
            .arg(&exe)
            .args(args)
            .env_remove("JRT_GC_STRESS")
            .test_output("DeepWhenFull");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{stdout}\n{stderr}");
        let mut actual: Vec<_> = stdout.lines().collect();
        let expected = String::from_utf8(jvm.stdout).expect("java prints UTF-8");
        let mut expected: Vec<_> = expected.lines().collect();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected, "{stderr}");
        assert!(
            stdout.contains("full: StackOverflowError, deep true"),
            "{stdout}"
        );
        assert!(stdout.contains("hook 1"), "{stdout}");
        assert_eq!(stdout.contains("hook 2"), !args.is_empty());
    }

    let out = Command::new("sh")
        .arg("-c")
        .arg("ulimit -s 131072 && ulimit -v 64000 && exec \"$0\"")
        .arg(&exe)
        .env("BROLGA_STACK_SIZE", "128m")
        .test_output("DeepWhenFull");
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("Not enough address space for a stack"),
        "{out:?}"
    );
}

/// When `System`'s initializer fails, the program reports the failure natively and exits with
/// status 1, as the JVM fails to start. Only a changed library can make `System` fail, so the
/// test builds one from a copy whose `System` initializer throws.
#[test]
fn failed_system_initializer_is_reported_natively() {
    let work = TempDir::new().unwrap();
    let workspace = work.path().join("workspace");
    for root in brolgac::stdlib::SOURCE_ROOTS {
        copy_dir(&workspace_root().join(root), &workspace.join(root));
    }
    let system = workspace.join("jstdlib/java/lang/System.java");
    let source = fs::read_to_string(&system).unwrap();
    let source = source.replacen(
        "    static {\n",
        "    static {\n        if (\"\".isEmpty()) {\n            throw new IllegalStateException(\"system marker\");\n        }\n",
        1,
    );
    fs::write(&system, source).unwrap();
    let stdlib = work.path().join("stdlib");
    brolgac::stdlib::compile(&workspace, &stdlib).unwrap_or_else(|e| panic!("{e}"));

    let program = work.path().join("program");
    fs::create_dir_all(&program).unwrap();
    fs::write(
        program.join("Main.java"),
        "public class Main { public static void main(String[] a) { System.out.println(\"main\"); } }",
    )
    .unwrap();
    let javac = javac_command()
        .arg("-d")
        .arg(&program)
        .arg(program.join("Main.java"))
        .output()
        .unwrap();
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let exe = work.path().join("main");
    let compile = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .arg("-cp")
        .arg(&program)
        .args(["--main", "Main", "-o"])
        .arg(&exe)
        .arg("--stdlib")
        .arg(&stdlib)
        .arg("--runtime")
        .arg(runtime_staticlib())
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&exe).test_output("Main with a failing System initializer");
    assert_eq!(
        (
            run.status.code(),
            String::from_utf8(run.stdout).unwrap(),
            String::from_utf8(run.stderr).unwrap()
        ),
        (
            Some(1),
            String::new(),
            "Error occurred during initialization of VM\n\
             java.lang.ExceptionInInitializerError\n"
                .to_owned()
        )
    );
}

/// The runtime creates objects of its root classes without a `new`, and so without running
/// their initializers. Our library gives each of them an initializer no program can observe:
/// none is lazy. A library supplied in place of ours is unsupported.
#[test]
fn runtime_root_classes_have_no_lazy_initializer() {
    use brolgac::{
        layout::RUNTIME_CLASSES,
        testing::{WrongAnalysis, class_init_outcome},
    };

    let entry = "RuntimeClassInit";
    let (_workdir, binaries) = javac_with_stdlib(&[fixture("RuntimeClassInit.java")]);
    let outcome = class_init_outcome(&binaries, entry, WrongAnalysis::default()).unwrap();
    // Arrays have no initializer, and `Cloneable` is an interface, which has no instances.
    let classes = RUNTIME_CLASSES
        .iter()
        .map(|(c, _)| *c)
        .filter(|c| !c.starts_with('[') && *c != "java/lang/Cloneable");
    for class in classes {
        assert!(
            outcome.initialized.contains(class),
            "{entry} does not initialize {class}"
        );
        assert!(
            !outcome.lazy.contains(class),
            "{class} has a lazy initializer"
        );
    }
}

/// The JVM's own launcher. A version manager's wrapper on the `PATH` can change the signal
/// dispositions it hands on.
fn java_launcher() -> &'static Path {
    static LAUNCHER: OnceLock<PathBuf> = OnceLock::new();
    LAUNCHER.get_or_init(|| {
        let out = oracle::java()
            .args(["-XshowSettings:properties", "-version"])
            .output()
            .expect("failed to invoke java");
        let settings = String::from_utf8_lossy(&out.stderr);
        let home = settings
            .lines()
            .find_map(|line| line.trim().strip_prefix("java.home = "))
            .expect("java prints java.home");
        Path::new(home).join("bin").join("java")
    })
}

/// Which system's waits and writes a compiled fixture runs on.
#[derive(Clone, Copy, PartialEq)]
enum Waits {
    Host,
    /// macOS's, run on Linux by a runtime built for the tests. The JIT has a runtime of its own,
    /// so it has no such build.
    Macos,
}

/// A fixture compiled once and run many times, `MODE` picking what each run does.
struct ModalFixture {
    class: &'static str,
    waits: Waits,
    classes: TempDir,
    /// The program compiled ahead of time, with and without the Java optimizer.
    exes: [(&'static str, PathBuf); 2],
    /// The class files the JIT reads.
    jit_inputs: Vec<PathBuf>,
}

impl ModalFixture {
    fn new(class: &'static str) -> Self {
        Self::on(class, Waits::Host)
    }

    fn on(class: &'static str, waits: Waits) -> Self {
        let runtime = match waits {
            Waits::Host => runtime_staticlib(),
            Waits::Macos => macos_waits_staticlib(),
        };
        let classes = TempDir::new().expect("failed to create temp dir");
        compile_java_stages(
            &[vec![fixtures_dir().join(format!("{class}.java"))]],
            classes.path(),
        );
        let mut app_classes = Vec::new();
        collect_files_with_ext(classes.path(), "class", &mut app_classes);
        app_classes.sort();
        let mut binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
        for p in &app_classes {
            binaries.push(fs::read(p).expect("failed to read .class file"));
        }
        let exes = [
            ("optimized", OptConfig::all_enabled()),
            ("unoptimized", OptConfig::disabled()),
        ]
        .map(|(label, opt)| {
            let exe = classes.path().join(label);
            compile_program_to_executable_with_options(
                &binaries,
                class,
                runtime,
                &exe,
                opt,
                Default::default(),
            )
            .expect("brolgac compilation failed");
            (label, exe)
        });
        let stdlib = classes.path().join("jstdlib");
        fs::create_dir_all(&stdlib).expect("failed to create jstdlib dir");
        let mut jit_inputs = Vec::new();
        for (idx, bytes) in stdlib_classes().iter().enumerate() {
            let p = stdlib.join(format!("stdlib_{idx}.class"));
            fs::write(&p, bytes).expect("failed to write jstdlib .class file");
            jit_inputs.push(p);
        }
        jit_inputs.extend(app_classes);
        Self {
            class,
            waits,
            classes,
            exes,
            jit_inputs,
        }
    }

    /// The AOT builds, and the JIT when `jit` asks for it and it runs on the same waits.
    fn compiled(&self, jit: bool) -> Vec<Compiled<'_>> {
        let mut all: Vec<_> = self
            .exes
            .iter()
            .map(|(label, exe)| Compiled::Binary(label, exe))
            .collect();
        all.extend((jit && self.waits == Waits::Host).then_some(Compiled::Jit));
        all
    }

    /// The command that runs the program on the JVM, or compiled, under `env` with
    /// `signal_setup`, which sets the signal dispositions both sides inherit whatever the test
    /// process's own are.
    fn command(&self, how: Option<Compiled<'_>>, mode: &str, signal_setup: &[&str]) -> Command {
        self.finish(Self::env_command(mode, signal_setup), how)
    }

    /// [`Self::command`] with `library`, which [`build_library`] made, loaded into the program.
    fn command_with(
        &self,
        library: &Path,
        how: Option<Compiled<'_>>,
        mode: &str,
        signal_setup: &[&str],
    ) -> Command {
        let mut cmd = Self::env_command(mode, signal_setup);
        platform::preload(&mut cmd, library);
        allow_preload(&mut cmd);
        self.finish(cmd, how)
    }

    /// Adds the program itself to `cmd`.
    fn finish(&self, mut cmd: Command, how: Option<Compiled<'_>>) -> Command {
        let Some(how) = how else {
            self.add_jvm(&mut cmd, &[]);
            return cmd;
        };
        match how {
            Compiled::Binary(_, exe) => {
                cmd.arg(exe);
            }
            Compiled::Jit => {
                cmd.arg(env!("CARGO_BIN_EXE_brolgac"))
                    .args(&self.jit_inputs)
                    .args(["--main", self.class, "--run"]);
            }
        }
        cmd
    }

    /// [`Self::command`] on the JVM, with further options for it.
    fn jvm_command(&self, mode: &str, signal_setup: &[&str], options: &[&str]) -> Command {
        let mut cmd = Self::env_command(mode, signal_setup);
        self.add_jvm(&mut cmd, options);
        cmd
    }

    fn add_jvm(&self, cmd: &mut Command, options: &[&str]) {
        cmd.arg(java_launcher())
            .args(oracle::java().get_args())
            .args(options)
            .arg("-cp")
            .arg(self.classes.path())
            .arg(self.class);
    }

    fn env_command(mode: &str, signal_setup: &[&str]) -> Command {
        let mut cmd = Command::new("env");
        cmd.args(signal_setup).env("MODE", mode);
        start_with_default_signals(&mut cmd);
        cmd
    }

    fn what(&self, how: Compiled<'_>, mode: &str) -> String {
        let label = match how {
            Compiled::Binary(label, _) => label,
            Compiled::Jit => "JIT",
        };
        format!("{} {mode} ({label})", self.class)
    }
}

#[test]
fn shutdown_hooks_match_openjdk() {
    let fixture = ModalFixture::new("ShutdownHooks");
    // Hooks run in an order the JVM leaves open, so their lines are compared sorted.
    let sorted = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes);
        let mut lines: Vec<&str> = text.lines().collect();
        lines.sort_unstable();
        lines.join("\n")
    };
    let modes = [
        "return",
        "exit",
        "runtimeExit",
        "uncaught",
        "halt",
        "haltInHook",
        "api",
        "during",
        "many",
        "throwing",
        "threadLocals",
        "allocating",
        "deep",
        "inInitializer",
        "exitDeepInHook",
    ];
    std::thread::scope(|scope| {
        let fixture = &fixture;
        let runs = modes.map(|mode| {
            scope.spawn(move || {
                // `deep` exits just short of a stack overflow. The stack its frames leave free
                // depends on whether the JVM has compiled them, so it only interprets them.
                let options: &[&str] = if mode == "deep" { &["-Xint"] } else { &[] };
                let mut jvm = signalled_process(fixture.jvm_command(mode, &[], options), &[], mode);
                if mode == "many" {
                    jvm.stdout = sorted(&jvm.stdout).into_bytes();
                }
                for how in fixture.compiled(matches!(mode, "exit" | "many")) {
                    let what = fixture.what(how, mode);
                    let mut actual = fixture.command(Some(how), mode, &[]).test_output(&what);
                    if mode == "many" {
                        actual.stdout = sorted(&actual.stdout).into_bytes();
                    }
                    assert_same_output(&what, &actual, &jvm);
                }
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// Logging closes its handlers at every end of a program but `halt`.
#[test]
fn a_handler_first_added_by_a_hook_is_closed() {
    let out = run_fixture_natively("LoggingShutdownLateAdd", &[], &[]);
    let mut lines: Vec<&str> = out.lines().collect();
    lines.sort_unstable();
    assert_eq!(
        lines,
        ["closed", "main done", "published during shutdown"],
        "{out}"
    );
}

#[test]
fn logging_closes_its_handlers_at_the_end_like_openjdk() {
    let fixture = ModalFixture::new("LoggingShutdown");
    // Which logger comes first is open, so the lines are compared sorted.
    let sorted = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes);
        let mut lines: Vec<&str> = text.lines().collect();
        lines.sort_unstable();
        lines.join("\n")
    };
    for mode in ["return", "exit", "uncaught", "halt", "signal", "fresh"] {
        let signalled = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
        let steps: &[Step] = if mode == "signal" { &signalled } else { &[] };
        let run = |how| {
            let cmd = fixture.command(how, mode, &[]);
            let what = how.map_or_else(
                || format!("LoggingShutdown {mode} on the JVM"),
                |how| fixture.what(how, mode),
            );
            let mut output = signalled_process(cmd, steps, &what);
            output.stdout = sorted(&output.stdout).into_bytes();
            output
        };
        let jvm = run(None);
        for how in fixture.compiled(mode == "return") {
            assert_same_output(&fixture.what(how, mode), &run(Some(how)), &jvm);
        }
    }
    assert_fixture_parity_all_modes("LoggingShutdownThreads", &[]);
}

/// A file that waits for deletion is still deleted at a signal once every hook has been removed.
#[test]
fn a_signal_deletes_a_file_after_the_last_hook_is_removed() {
    let fixture = ModalFixture::new("DeleteAfterHookRemoved");
    let steps = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
    let in_folder = |how| {
        let folder = TempDir::new().expect("temp dir");
        let mut cmd = fixture.command(how, "", &[]);
        cmd.current_dir(folder.path());
        (folder, cmd)
    };
    let (folder, cmd) = in_folder(None);
    let jvm = signalled_process(cmd, &steps, "DeleteAfterHookRemoved on the JVM");
    assert!(!folder.path().join("gone").exists(), "the JVM deletes");
    for how in fixture.compiled(false) {
        let what = fixture.what(how, "");
        let (folder, cmd) = in_folder(Some(how));
        let (stdout, mut actual) =
            test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                follow_steps(output, input, signal, stop, &steps)
            });
        actual.stdout = stdout;
        assert_same_output(&what, &actual, &jvm);
        assert!(!folder.path().join("gone").exists(), "{what}");
    }
}

/// One step in driving a program that waits to be signalled.
#[derive(Clone, Copy)]
enum Step {
    /// Read the program's output up to and including this line.
    Await(&'static str),
    Signal(libc::c_int),
    /// Write this to the program's input.
    Input(&'static str),
    /// Close the test's end of the program's output, so that its next write has no reader. A
    /// [`Step::Signal`] or [`Step::Input`] may follow.
    HangUp,
    /// End the connection of the socket the program writes to, and keep the test's end open.
    ShutDown,
    /// Give the program a moment to fill its output pipe and block. On a slow machine the next
    /// step only comes before it does.
    Settle,
    /// Wait for the program to end, leaving its output unread.
    AwaitEnd,
    /// Give a program that must not end a moment to do so, then kill it. A slow machine can
    /// only make a program that would have ended look as if it would not.
    Kill,
}

/// Follows `steps` and returns everything the program wrote to standard output. Every wait is
/// for the program's own output, so no step depends on timing.
fn follow_steps(
    output: impl std::io::Read + std::os::fd::AsFd,
    mut input: impl Write,
    signal: &dyn Fn(libc::c_int),
    kill: &dyn Fn(),
    steps: &[Step],
) -> Vec<u8> {
    let mut output = Some(output);
    let mut seen = Vec::new();
    for &step in steps {
        match step {
            Step::Await(line) => {
                let output = output.as_mut().expect("the output is open");
                let wanted = format!("{line}\n");
                let mut byte = [0];
                while !seen.ends_with(wanted.as_bytes()) {
                    // A program that ends early is reported by the comparison.
                    if output.read(&mut byte).expect("read the program's output") == 0 {
                        return seen;
                    }
                    seen.push(byte[0]);
                }
            }
            Step::Signal(number) => signal(number),
            Step::Input(text) => input
                .write_all(text.as_bytes())
                .expect("write the program's input"),
            Step::HangUp => hang_up(output.take().expect("the output is open")),
            Step::ShutDown => {
                use std::os::fd::AsRawFd;

                let output = output.as_ref().expect("the output is open").as_fd();
                // SAFETY: `shutdown` takes no pointers, and the descriptor is open.
                let ended = unsafe { libc::shutdown(output.as_raw_fd(), libc::SHUT_RDWR) };
                assert_eq!(ended, 0, "{}", std::io::Error::last_os_error());
            }
            Step::Settle => std::thread::sleep(std::time::Duration::from_millis(300)),
            Step::AwaitEnd => {
                // Its time limit ensures that the program ends.
                await_end_of_writers(output.as_ref().expect("the output is open"), None);
            }
            Step::Kill => {
                std::thread::sleep(std::time::Duration::from_millis(300));
                kill();
            }
        }
    }
    if let Some(mut output) = output {
        output
            .read_to_end(&mut seen)
            .expect("read the program's output");
    }
    seen
}

/// Waits until no process holds the writing side of `output` any more, leaving what was written
/// unread. Returns whether that happened within `limit`.
fn await_end_of_writers(
    output: &impl std::os::fd::AsFd,
    limit: Option<std::time::Duration>,
) -> bool {
    use std::os::fd::AsRawFd;

    let start = std::time::Instant::now();
    // Linux reports a hang-up whether or not it is asked for, and macOS only when it is.
    let mut hangup = libc::pollfd {
        fd: output.as_fd().as_raw_fd(),
        events: libc::POLLHUP,
        revents: 0,
    };
    while hangup.revents & (libc::POLLHUP | libc::POLLERR) == 0 {
        if limit.is_some_and(|limit| start.elapsed() > limit) {
            return false;
        }
        // macOS does not wake a call that waits when the last writer goes with output unread, so
        // each call is short. It also returns early while output waits unread.
        // SAFETY: One live `pollfd`.
        let ready = unsafe { libc::poll(&mut hangup, 1, 100) };
        assert!(ready >= 0, "wait for the program to end");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    true
}

/// Has `cmd` start with SIGHUP, SIGINT, SIGTERM and SIGXFSZ at their default actions, which a
/// test run can inherit as ignored. The test launcher does the same for a compiled program.
fn start_with_default_signals(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;

    // SAFETY: The closure calls only `signal`, which is async-signal-safe.
    unsafe {
        cmd.pre_exec(|| {
            for number in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM, libc::SIGXFSZ] {
                if libc::signal(number, libc::SIG_DFL) == libc::SIG_ERR {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        })
    };
}

/// Closes the reading end of a pipe or socket, and returns once a write to it has no reader.
///
/// Another test thread may be starting a process, which holds a copy of every descriptor from its
/// fork to its exec. Until that copy closes too, the pipe still has a reader.
fn hang_up(output: impl std::os::fd::AsFd) {
    use std::os::fd::AsRawFd;

    if platform::end_connection(output.as_fd()) {
        return;
    }
    let fd = output.as_fd().as_raw_fd();
    let writer = fs::File::options()
        .write(true)
        .open(format!("/proc/self/fd/{fd}"))
        .expect("open the pipe's writing end");
    drop(output);
    let mut pipe = libc::pollfd {
        fd: writer.as_raw_fd(),
        events: 0,
        revents: 0,
    };
    // A pipe's writing end reports an error once the last reader is gone.
    // SAFETY: One live `pollfd`.
    let ready = unsafe { libc::poll(&mut pipe, 1, 60_000) };
    assert_eq!(
        (ready, pipe.revents),
        (1, libc::POLLERR),
        "wait for the pipe to lose its readers"
    );
}

/// [`follow_steps`] on a process the test supervisor does not run: the JVM, or `docker`.
fn signalled_process(cmd: Command, steps: &[Step], what: &str) -> std::process::Output {
    let (output, child_output) = std::io::pipe().expect("stdout pipe");
    signalled_process_over(cmd, output, child_output.into(), steps, what)
}

/// [`signalled_process`] with standard output on a channel the caller made.
fn signalled_process_over(
    mut cmd: Command,
    output: impl std::io::Read + std::os::fd::AsFd,
    child_output: std::os::fd::OwnedFd,
    steps: &[Step],
    what: &str,
) -> std::process::Output {
    use std::{io::Read, sync::mpsc, time::Duration};

    let mut child = dies_with_test(&mut cmd)
        .stdin(Stdio::piped())
        .stdout(child_output)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{what}: failed to start: {e}"));
    // The command holds the program's end, and the channel only hangs up once that is closed.
    drop(cmd);
    let pid_u32 = child.id();
    let pid = libc::pid_t::try_from(pid_u32).expect("a pid fits in pid_t");
    let send = move |number| {
        // SAFETY: The child is not reaped until after the last call, so the pid is its own.
        assert_eq!(unsafe { libc::kill(pid, number) }, 0, "signal the process");
    };
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let errors = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr.read_to_end(&mut bytes).expect("read stderr");
        bytes
    });
    let (done, deadline) = mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        if deadline.recv_timeout(Duration::from_secs(120)) != Err(mpsc::RecvTimeoutError::Timeout) {
            return None;
        }
        let stopped = oracle::stop(pid_u32, || None);
        (stopped.jvms > 0).then_some(stopped.report)
    });
    let stdout = follow_steps(
        output,
        child.stdin.take().expect("stdin is piped"),
        &send,
        &|| send(libc::SIGKILL),
        steps,
    );
    // The deadline holds until the program has exited, which `has_exited` sees without reaping
    // it, so the watchdog's pid is still the child's.
    has_exited(pid, true);
    drop(done);
    if let Some(report) = watchdog.join().expect("the watchdog panicked") {
        panic!(
            "{what}: the JVM did not end within two minutes\n{report}\n--- stdout ---\n{}",
            String::from_utf8_lossy(&stdout)
        );
    }
    std::process::Output {
        status: child.wait().expect("failed to wait for the process"),
        stdout,
        stderr: errors.join().expect("stderr reader panicked"),
    }
}

/// Whether the child `pid` has exited, waiting until it has when `block` is set. The child is left
/// unreaped, so its pid is not reused until something reaps it.
fn has_exited(pid: libc::pid_t, block: bool) -> bool {
    let id = libc::id_t::try_from(pid).expect("a pid is positive");
    let flags = libc::WEXITED | libc::WNOWAIT | if block { 0 } else { libc::WNOHANG };
    loop {
        // SAFETY: An all-zero `siginfo_t` is a valid value, and the zero `si_pid` stays when no
        // child has exited.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `waitid` writes one `siginfo_t` through a pointer to a local.
        let result = unsafe { libc::waitid(libc::P_PID, id, &mut info, flags) };
        if result == -1 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
        {
            continue;
        }
        assert_eq!(
            result,
            0,
            "look at the child: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: `waitid` filled in a child's exit, or left the field zero.
        return unsafe { info.si_pid() } != 0;
    }
}

struct SignalCase {
    mode: &'static str,
    /// Options to `env` that change the signal dispositions the program starts with.
    setup: &'static [&'static str],
    steps: Vec<Step>,
    jit: bool,
}

impl SignalCase {
    fn sets_signals_with_env(&self) -> bool {
        self.setup.iter().any(|word| word.starts_with("--"))
    }

    fn hangs_up_a_pipe(&self) -> bool {
        self.steps.iter().any(|step| matches!(step, Step::HangUp))
    }
}

fn assert_signal_parity(fixture: &ModalFixture, cases: &[SignalCase]) {
    std::thread::scope(|scope| {
        let runs: Vec<_> = cases
            .iter()
            .map(|case| {
                scope.spawn(move || {
                    let what = format!("{} on the JVM", case.mode);
                    let jvm = signalled_process(
                        fixture.command(None, case.mode, case.setup),
                        &case.steps,
                        &what,
                    );
                    for how in fixture.compiled(case.jit) {
                        let what = format!("{} {:?}", fixture.what(how, case.mode), case.setup);
                        let cmd = fixture.command(Some(how), case.mode, case.setup);
                        let (stdout, mut actual) = test_program::signalled_output(
                            &cmd,
                            &what,
                            |output, input, stop, signal| {
                                follow_steps(output, input, signal, stop, &case.steps)
                            },
                        );
                        actual.stdout = stdout;
                        let mut jvm = jvm.clone();
                        // What a program had written to a full pipe depends on when the signal
                        // arrived.
                        if case.mode == "writing" {
                            actual.stdout.clear();
                            jvm.stdout.clear();
                        }
                        // A signal during the hooks that run after `main` returns races on
                        // the JVM, which exits with 0 or 143. `Runtime.exit` documents that
                        // it does nothing once the shutdown has begun, so the status is 0.
                        if case.mode == "duringReturnHooks" {
                            jvm.status = std::os::unix::process::ExitStatusExt::from_raw(0);
                        }
                        assert_same_output(&what, &actual, &jvm);
                    }
                })
            })
            .collect();
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A case whose signal arrives once the program says it is ready.
fn when_ready(mode: &'static str, signal: libc::c_int) -> SignalCase {
    SignalCase {
        mode,
        setup: &[],
        steps: vec![Step::Await("ready"), Step::Signal(signal)],
        jit: false,
    }
}

/// The shutdown sequence as the `Runtime` documentation describes it and OpenJDK 25 runs it:
/// the hooks run beside the program's threads, which keep running, and the process ends when
/// the hooks end. A hook that waits for `main` gets it, `main` can return or call `exit` during
/// the hooks, `halt` ends at once, a second signal changes nothing, a daemon runs beside the
/// hooks, and a hook that waits for good keeps the process alive until SIGKILL. The shutdowns
/// that `exit` and the last thread's end begin let the hooks run past a thread that never
/// blocks, and a signal at a prompt runs the hooks. A hook that closes the stream `main` waits
/// in and opens another file leaves both whole, and `main`'s end of a FIFO stays open until its
/// transfer ends. A write sends what its array held when it began,
/// whatever other threads do, a file opens while a hook waits for it without sleeping, and a hook
/// cannot be removed once the signal has come. Each case runs plain and, where a collection
/// could free what a waiting thread holds, collecting on every allocation.
#[test]
fn the_shutdown_sequence_matches_openjdk_in_each_case() {
    use libc::SIGTERM;

    let stress: &'static [&'static str] = &["JRT_GC_STRESS=1"];
    let signalled = |mode, setup| SignalCase {
        setup,
        ..when_ready(mode, SIGTERM)
    };
    let mut cases = Vec::new();
    for mode in [
        "continues",
        "mainReturns",
        "synchronized",
        "longLibrary",
        "mainExit",
        "hookHalt",
        "mainHalt",
        "daemon",
        "prompt",
    ] {
        cases.push(signalled(mode, &[]));
        cases.push(signalled(mode, stress));
    }
    let signal_twice = |mode, marker, then: &[Step]| {
        let mut steps = vec![
            Step::Await("ready"),
            Step::Signal(SIGTERM),
            Step::Await(marker),
            Step::Signal(SIGTERM),
        ];
        steps.extend_from_slice(then);
        SignalCase {
            mode,
            setup: &[],
            steps,
            jit: false,
        }
    };
    cases.push(signal_twice("secondSignal", "hook-start", &[]));
    cases.push(signal_twice("lockForever", "hook-enter", &[Step::Kill]));
    cases.push(signal_twice("hookExit", "other-hook", &[Step::Kill]));
    for mode in ["exitSpinning", "workerLastDaemonSpins"] {
        cases.push(SignalCase {
            mode,
            setup: &[],
            steps: Vec::new(),
            jit: false,
        });
    }
    cases.push(SignalCase {
        jit: true,
        ..signalled("continues", &[])
    });
    let fifo_dir = TempDir::new().expect("create a temp dir");
    // `main` has to wait in the stream before the signal comes.
    let waiting = [Step::Await("ready"), Step::Settle, Step::Signal(SIGTERM)];
    let ready = [Step::Await("ready"), Step::Signal(SIGTERM)];
    // The hook has to close the stream before `main` can go on.
    let [await_ready, settle, signal] = waiting;
    let then_read = [await_ready, settle, signal, settle];
    let then_typed = [await_ready, settle, signal, settle, Step::Input("typed\n")];
    for (mode, steps) in [
        ("closedWhileReading", &waiting[..]),
        ("closedWhileWriting", &waiting),
        ("closedStandardIn", &then_typed),
        ("closedStandardOut", &then_read),
        ("closedOnlyReader", &waiting),
        ("closedOnlyWriter", &waiting),
        ("arrayChangedWhileWriting", &waiting),
        ("twoWriters", &waiting),
        ("readsWhileMainSkips", &waiting),
        ("opensWhileHookSpins", &ready),
        ("opensWhileHookYields", &ready),
        ("opensFifoWhileHookYields", &ready),
        ("opensFifoWhileHookWorks", &ready),
        ("daemonOpens", &[]),
    ] {
        if mode.starts_with("closed")
            && !on_linux(
                "needs a macOS expectation: the JVM hangs there in a hook's `close` of a pipe that `main` waits on",
            )
        {
            continue;
        }
        for stress in ["JRT_GC_STRESS=0", "JRT_GC_STRESS=1"] {
            let fifo = make_fifo(&fifo_dir, &format!("{mode}-{stress}"));
            cases.push(SignalCase {
                mode,
                setup: Box::leak(Box::new([fifo, stress])),
                steps: steps.to_vec(),
                jit: false,
            });
        }
    }
    let program = ModalFixture::new("ShutdownSequence");
    assert_signal_parity(&program, &cases);
    assert_removal_after_a_signal_is_refused(&program);
}

/// A hook cannot be removed once a signal has arrived. The JVM, which starts its shutdown on
/// another thread, is signalled when ready and waits for the hook before it removes. Our program
/// gets no signal from the test. A preloaded library raises it inside a `stat`, so it is there,
/// with no poll since, through a long library call and at the removal.
fn assert_removal_after_a_signal_is_refused(program: &ModalFixture) {
    const MODE: &str = "removesAfterSignal";

    let work = TempDir::new().expect("create a temp dir");
    let shim = build_library(
        work.path(),
        "raise_at_stat",
        include_str!("raise_at_stat.c"),
    );
    let marker = work.path().join("marker");
    let marker_setting = format!("MARKER={}", marker.to_str().expect("a UTF-8 path"));
    for stress in ["JRT_GC_STRESS=0", "JRT_GC_STRESS=1"] {
        let setup = [stress, marker_setting.as_str()];
        let mut on_jvm = program.command(None, MODE, &setup);
        on_jvm.env("AWAIT_HOOK", "1");
        let steps = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
        let jvm = signalled_process(on_jvm, &steps, "removesAfterSignal on the JVM");
        for how in program.compiled(false) {
            let what = format!("{} {stress}", program.what(how, MODE));
            let mut cmd = program.command_with(&shim, Some(how), MODE, &setup);
            cmd.env_remove("AWAIT_HOOK").env("RAISE_AT_STAT", &marker);
            let (stdout, mut actual) =
                test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                    follow_steps(output, input, signal, stop, &[])
                });
            actual.stdout = stdout;
            assert_same_output(&what, &actual, &jvm);
        }
    }
}

/// Builds the library `name` from `source` in `work`. It puts its own functions in front of the
/// system's, as `replace.h` says, once `ModalFixture::command_with` loads it into a program.
fn build_library(work: &Path, name: &str, source: &str) -> PathBuf {
    let (code, library) = (format!("{name}.c"), format!("{name}.so"));
    fs::write(work.join("replace.h"), include_str!("replace.h")).expect("write replace.h");
    fs::write(work.join(&code), source).expect("write the library's source");
    run_tool(
        work,
        "cc",
        &[
            "-shared",
            "-fPIC",
            "-O1",
            "-o",
            &library,
            &code,
            "-ldl",
            "-lpthread",
        ],
    );
    work.join(library)
}

/// Lets a preloaded library into a program that an ASan build made, whose runtime checks that it
/// loads first.
fn allow_preload(cmd: &mut Command) {
    if under_asan() {
        let asan = match std::env::var("ASAN_OPTIONS") {
            Ok(options) => format!("{options}:verify_asan_link_order=0"),
            Err(_) => "verify_asan_link_order=0".to_owned(),
        };
        cmd.env("ASAN_OPTIONS", asan);
    }
}

/// A lookup the resolver never answers holds up no other thread, no stop signal with its hooks,
/// no `System.exit` and no end of `main`.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: the resolver is stood in for with `LD_PRELOAD`"
)]
fn a_lookup_that_never_returns_holds_up_nothing() {
    let fixture = ModalFixture::new("SocketStuck");
    let work = TempDir::new().expect("scratch dir");
    let library = build_library(work.path(), "resolver", include_str!("resolver.c"));
    let signalled = [
        Step::Await("ready"),
        Step::Settle,
        Step::Signal(libc::SIGTERM),
    ];
    for (mode, steps) in [
        ("signalInMain", &signalled[..]),
        ("signalInThread", &signalled),
        ("exit", &[]),
        ("mainEnds", &[]),
        ("others", &[]),
    ] {
        let command = |how| fixture.command_with(&library, how, mode, &[]);
        let what = format!("{mode} on the JVM");
        let jvm = signalled_process(command(None), steps, &what);
        for how in fixture.compiled(true) {
            let what = fixture.what(how, mode);
            let (stdout, mut actual) = test_program::signalled_output(
                &command(Some(how)),
                &what,
                |output, input, stop, signal| follow_steps(output, input, signal, stop, steps),
            );
            actual.stdout = stdout;
            assert_same_output(&what, &actual, &jvm);
        }
    }
}

/// Runs the program with standard error on the channel of standard output.
const ONE_CHANNEL: [&str; 3] = ["sh", "-c", "exec \"$0\" \"$@\" 2>&1"];

/// Starts a reader of `FIFO` that leaves after one byte, and runs the program beside it.
const LEAVING_READER: [&str; 3] = [
    "sh",
    "-c",
    "head -c 1 \"$FIFO\" >/dev/null & exec \"$0\" \"$@\"",
];

/// A write with no reader throws `IOException: Broken pipe` from the file streams and sets
/// `checkError` on the print streams. The program goes on, its `finally` blocks and hook run, and
/// its status is its own, also when an exception ends it or standard error has no reader either.
/// A reader that leaves while a write waits for room does the same. SIGPIPE and SIGXFSZ from
/// another process change nothing, and the program starts with both handled even when it inherits
/// them ignored. With a hook registered the runtime writes another way, so each case runs with one
/// and without.
#[test]
fn a_write_with_no_reader_matches_openjdk() {
    use libc::{SIGPIPE, SIGXFSZ};

    let fifo_dir = TempDir::new().expect("create a temp dir");
    let after_closing = &[Step::Await("ready"), Step::HangUp, Step::Input("closed\n")][..];
    let while_writing = &[Step::Await("ready"), Step::Settle, Step::HangUp][..];
    let signalled = &[
        Step::Await("ready"),
        Step::Settle,
        Step::Signal(SIGPIPE),
        Step::Signal(SIGXFSZ),
        Step::Settle,
        Step::Signal(SIGPIPE),
        Step::Signal(SIGXFSZ),
    ][..];
    let signalled_at_read = &[signalled, &[Step::Input("typed\n")]].concat()[..];
    let mut cases = Vec::new();
    for (mode, start, steps) in [
        ("files", &[][..], &[][..]),
        ("text", &[], &[]),
        ("newReader", &[], &[]),
        ("stdout", &[], after_closing),
        ("stdout", &["--ignore-signal=PIPE"], after_closing),
        ("stdout", &["--block-signal=PIPE"], after_closing),
        ("stdoutExit", &[], after_closing),
        ("stdoutUncaught", &[], after_closing),
        ("both", &ONE_CHANNEL, after_closing),
        ("bothUncaught", &ONE_CHANNEL, after_closing),
        ("leaving", &[], while_writing),
        ("leavingFile", &LEAVING_READER, &[]),
        ("leavingString", &LEAVING_READER, &[]),
        ("disposition", &[], &[]),
        ("disposition", &["--ignore-signal=PIPE,XFSZ"], &[]),
        ("signalledAtRead", &[], signalled_at_read),
        ("signalledAtSleep", &[], signalled),
        ("signalledAtLoop", &[], signalled),
        ("signalledAtWrite", &[], signalled),
    ] {
        for hook in [false, true] {
            let fifo = make_fifo(&fifo_dir, &format!("{}", cases.len()));
            let (options, command): (Vec<&str>, Vec<&str>) =
                start.iter().partition(|word| word.starts_with("--"));
            let mut setup = options;
            setup.push(fifo);
            setup.extend(hook.then_some("HOOK=1"));
            setup.extend(command);
            cases.push(SignalCase {
                mode,
                setup: Vec::leak(setup),
                steps: steps.to_vec(),
                jit: matches!(mode, "files" | "stdout" | "disposition"),
            });
        }
    }
    cases.retain(|case| {
        !case.sets_signals_with_env()
            || on_linux("needs a macOS port: GNU `env` ignores or blocks a signal for the program")
    });
    cases.retain(|case| {
        !case.hangs_up_a_pipe()
            || on_linux("needs a macOS port: a pipe is reopened through `/proc/self/fd` to hang up")
    });
    cases.retain(|case| {
        case.mode != "disposition"
            || on_linux("needs a macOS port: the dispositions are read from `/proc/self/status`")
    });
    let fixture = ModalFixture::new("BrokenPipe");
    assert_signal_parity(&fixture, &cases);

    // A parent process can hand a program a socket for standard output, and end the connection with
    // or without closing its own end. On macOS the program can still write in the second case.
    let after_shutdown = &[
        Step::Await("ready"),
        Step::ShutDown,
        Step::Input("closed\n"),
    ][..];
    for ((_, kind), steps) in socket_kinds()
        .into_iter()
        .flat_map(|kind| [(kind, after_closing), (kind, after_shutdown)])
    {
        let messages = |socket: std::fs::File| Messages {
            socket,
            unread: Default::default(),
        };
        // The end stays open until the program has ended, unless a step closes it.
        let pair = || {
            let pair = socket_pair(kind);
            let kept = steps.iter().any(|step| matches!(step, Step::ShutDown));
            let kept = kept.then(|| pair.0.try_clone().expect("share the socket"));
            (pair, kept)
        };
        let ((output, child_output), kept) = pair();
        let jvm = signalled_process_over(
            fixture.command(None, "stdout", &["HOOK=1"]),
            messages(output.into()),
            child_output,
            steps,
            "writing to a closed socket on the JVM",
        );
        drop(kept);
        for how in fixture.compiled(false) {
            let what = fixture.what(how, "stdout on a closed socket");
            let cmd = fixture.command(Some(how), "stdout", &["HOOK=1"]);
            let (ends, kept) = pair();
            let (stdout, mut actual) = test_program::signalled_output_over(
                &cmd,
                &what,
                ends,
                |output, input, stop, signal| {
                    let output = Messages {
                        socket: output,
                        unread: Default::default(),
                    };
                    follow_steps(output, input, signal, stop, steps)
                },
            );
            drop(kept);
            actual.stdout = stdout;
            assert_same_output(&what, &actual, &jvm);
        }
    }
}

/// A program that starts with a standard stream closed keeps the files and folders it opens apart
/// from that stream: printing on it adds nothing to an open file, and closing it closes no folder.
/// The JVM ends with a segmentation fault when standard input is closed this way, so the delete
/// runs on the compiled program alone.
#[test]
fn an_opened_file_never_takes_the_number_of_a_closed_standard_stream() {
    let closed = |redirect: &str| -> [String; 3] {
        ["sh", "-c", &format!("exec \"$0\" \"$@\" {redirect}")].map(String::from)
    };
    for class in ["StandardDescriptors478", "StandardDescriptorsHooked478"] {
        let fixture = ModalFixture::new(class);
        let hooked = class == "StandardDescriptorsHooked478";
        let modes: &[_] = if hooked {
            &[("out", ">&-"), ("in", "<&-")]
        } else {
            &[("out", ">&-"), ("err", "2>&-")]
        };
        for &(mode, redirect) in modes {
            let start = closed(redirect);
            let start = start.each_ref().map(String::as_str);
            let jvm = (mode != "in").then(|| {
                oracle::Java::wrap(fixture.command(None, mode, &start))
                    .output()
                    .expect("the JVM runs")
            });
            for how in fixture.compiled(true) {
                let what = fixture.what(how, mode);
                let native = fixture.command(Some(how), mode, &start).test_output(&what);
                if let Some(jvm) = &jvm {
                    assert_same_output(&what, &native, jvm);
                } else {
                    assert!(native.status.success(), "{what}: {native:?}");
                    assert_eq!(
                        String::from_utf8_lossy(&native.stdout),
                        "mine=false other=true\n",
                        "{what}"
                    );
                }
            }
        }
    }
}

/// Runs the program with a file size limit of 65536 bytes. POSIX counts the limit in units of 512.
const SIZE_LIMIT: [&str; 3] = ["sh", "-c", "ulimit -f 128 && exec \"$0\" \"$@\""];

/// [`SIZE_LIMIT`] with standard output in the file `OUT`, then with standard error there too.
const LIMITED_OUTPUT: [&str; 3] = ["sh", "-c", "ulimit -f 128 && exec \"$0\" \"$@\" >\"$OUT\""];
const LIMITED_STREAMS: [&str; 3] = [
    "sh",
    "-c",
    "ulimit -f 128 && exec \"$0\" \"$@\" >\"$OUT\" 2>&1",
];

/// A write or a `setLength` past the file size limit throws `IOException: File too large` and
/// keeps what fits, and one on standard output sets `checkError`. The program goes on, its
/// `finally` blocks and hook run, and its status is its own, whether it starts with SIGXFSZ at its
/// default action, ignored or blocked.
#[test]
fn a_write_past_the_file_size_limit_matches_openjdk() {
    let dir = TempDir::new().expect("create a temp dir");
    let source = dir.path().join("source");
    fs::write(&source, [0; 200_000]).expect("write the file to copy");
    let mut cases = Vec::new();
    for (mode, disposition, command) in [
        ("files", None, &SIZE_LIMIT),
        ("files", Some("--ignore-signal=XFSZ"), &SIZE_LIMIT),
        ("files", Some("--block-signal=XFSZ"), &SIZE_LIMIT),
        ("stdout", None, &LIMITED_OUTPUT),
        ("stdoutExit", None, &LIMITED_OUTPUT),
        ("uncaught", None, &LIMITED_OUTPUT),
        ("uncaughtBoth", None, &LIMITED_STREAMS),
    ] {
        for hook in [false, true] {
            let out = dir.path().join(format!("out{}", cases.len()));
            // The compiler stays in the process of a JIT run, where the limit would stop it
            // storing an entry in the test build's JIT cache.
            let mut setup = Vec::new();
            setup.extend(disposition);
            setup.extend(["-u", "BROLGAC_TEST_JIT_CACHE"]);
            for (name, path) in [("DIR", dir.path()), ("SOURCE", &source), ("OUT", &out)] {
                setup.push(String::leak(format!("{name}={}", path.display())));
            }
            setup.extend(hook.then_some("HOOK=1"));
            setup.extend(command);
            cases.push(SignalCase {
                mode,
                setup: Vec::leak(setup),
                steps: Vec::new(),
                jit: cases.is_empty(),
            });
        }
    }
    cases.retain(|case| {
        !case.sets_signals_with_env()
            || on_linux("needs a macOS port: GNU `env` ignores or blocks a signal for the program")
    });
    assert_signal_parity(&ModalFixture::new("FileSizeLimit"), &cases);
}

/// What the runtime itself prints on standard error, such as the refusal of a bad limit, is lost
/// when standard error cannot take it, and the program still ends with the status it has for that.
#[test]
fn a_runtime_report_that_cannot_be_written_keeps_the_status() {
    let (workdir, binaries) = javac_with_stdlib(&[fixture("BrokenPipe.java")]);
    let exe = workdir.path().join("BrokenPipe");
    compile_program_to_executable_with_opts(
        &binaries,
        "BrokenPipe",
        runtime_staticlib(),
        &exe,
        OptConfig::all_enabled(),
    )
    .expect("brolgac compilation failed");
    let (reader, closed) = std::io::pipe().expect("a pipe");
    drop(reader);
    let reports = [
        ("a full device", Stdio::from(platform::full_stream())),
        ("a closed pipe", Stdio::from(closed)),
    ];
    for (name, stderr) in reports {
        let status = dies_with_test(&mut Command::new(&exe))
            .env("BROLGA_MAX_HEAP", "none")
            .stderr(stderr)
            .status()
            .expect("start the program");
        assert_eq!(status.code(), Some(1), "{name}: {status}");
    }
}

/// The lowest hard limit of open files under which the tests of the limit can tell a raised soft
/// limit from a kept one.
const OPEN_FILES_NEEDED: u64 = 512;

/// The hard limit of open files that the test process, and so each program it starts, runs under.
fn hard_open_file_limit() -> u64 {
    let mut files = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `files` is a valid out-pointer.
    let status = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut files) };
    assert_eq!(status, 0, "the limit of open files is readable");
    assert!(
        files.rlim_max >= OPEN_FILES_NEEDED,
        "this test needs a hard limit of open files of at least {OPEN_FILES_NEEDED}, not {}",
        files.rlim_max
    );
    files.rlim_max
}

/// Runs `OpenFileLimit`, which opens up to `wanted` files and prints its limits, as the shell
/// script `limits` starts it, on the JVM and compiled, and compares them. `premise` is how the
/// JVM's output must begin, or the limits test nothing.
fn assert_open_files_parity(fixture: &ModalFixture, limits: &str, wanted: u64, premise: &str) {
    let start = ["sh", "-c", limits];
    let wanted = wanted.to_string();
    let jvm = oracle::Java::wrap(fixture.command(None, &wanted, &start))
        .output()
        .expect("the JVM runs");
    assert!(
        jvm.stdout.starts_with(premise.as_bytes()),
        "{limits}: {jvm:?}"
    );
    for how in fixture.compiled(true) {
        let what = format!("{} under {limits}", fixture.what(how, &wanted));
        let native = fixture
            .command(Some(how), &wanted, &start)
            .test_output(&what);
        assert_same_output(&what, &native, &jvm);
    }
}

/// A program starts with its soft limit for open files raised to the hard limit, as a JVM does,
/// so it opens more files than the soft limit it was given.
#[test]
fn a_low_soft_limit_on_open_files_is_raised_as_on_openjdk() {
    // Room below the hard limit for the descriptors a JVM holds for itself.
    let wanted = 2000.min(hard_open_file_limit() - 100);
    let fixture = ModalFixture::new("OpenFileLimit");
    assert_open_files_parity(
        &fixture,
        "ulimit -Sn 256 && exec \"$0\" \"$@\"",
        wanted,
        &format!("opened {wanted}\n"),
    );
}

/// The raised limit counts for sockets too: two descriptors for each connection.
#[test]
fn a_program_holds_more_connections_than_the_soft_limit_on_open_files() {
    let wanted = 500.min((hard_open_file_limit() - 100) / 2);
    let fixture = ModalFixture::new("SocketOpenFiles");
    assert_open_files_parity(
        &fixture,
        "ulimit -Sn 256 && exec \"$0\" \"$@\"",
        wanted,
        &format!("opened {wanted}\n"),
    );
}

/// The hard limit holds: a program reaches it, past the soft limit, and fails there as on the JVM.
/// With the soft limit already at the hard limit there is nothing to raise.
#[test]
fn a_low_hard_limit_on_open_files_is_reached_as_on_openjdk() {
    hard_open_file_limit();
    let fixture = ModalFixture::new("OpenFileLimit");
    assert_open_files_parity(
        &fixture,
        "ulimit -Sn 256 && ulimit -Hn 512 && exec \"$0\" \"$@\"",
        2000,
        "over 400: true, then ",
    );
    assert_open_files_parity(
        &fixture,
        "ulimit -n 256 && exec \"$0\" \"$@\"",
        2000,
        "over 400: false, then ",
    );
}

/// A program sets its limits for open files to what a JVM sets them to, whatever it starts with.
/// Linux takes the hard limit. macOS takes at most 1048576, and lowers a soft limit above that.
#[test]
fn the_limits_on_open_files_are_those_of_openjdk() {
    let allowed = hard_open_file_limit();
    let fixture = ModalFixture::new("OpenFileLimit");
    let work = TempDir::new().expect("scratch dir");
    fs::write(
        work.path().join("open_file_limit.c"),
        include_str!("open_file_limit.c"),
    )
    .expect("write the library");
    let flags = ["-shared", "-fPIC", "-o", "library", "open_file_limit.c"];
    run_tool(work.path(), "cc", &flags);
    let library = work.path().join("library");

    let mut limits = vec!["true".to_owned()];
    for (soft, hard) in [
        (256, 512),
        (512, 512),
        (256, 10_000),
        (256, 300_000),
        (256, 1 << 20),
        (256, 2_000_000),
        (1_500_000, 2_000_000),
        (2_000_000, 2_000_000),
    ] {
        // Only root may raise the hard limit.
        if hard <= allowed {
            limits.push(format!("ulimit -Sn {soft} && ulimit -Hn {hard}"));
        }
    }
    for limits in limits {
        // Set last, because macOS takes the variable away from a program of its own, like `sh`.
        let script = format!(
            "{limits} && export LD_PRELOAD=\"$LIBRARY\" DYLD_INSERT_LIBRARIES=\"$LIBRARY\" && \
             exec \"$0\" \"$@\""
        );
        let command = |how| {
            let mut cmd = fixture.command(how, "1", &["sh", "-c", &script]);
            cmd.env("LIBRARY", &library);
            allow_preload(&mut cmd);
            cmd
        };
        let jvm = oracle::Java::wrap(command(None))
            .output()
            .expect("the JVM runs");
        assert!(
            String::from_utf8_lossy(&jvm.stdout).contains("limits at exit: soft "),
            "{limits}: {jvm:?}"
        );
        for how in fixture.compiled(true) {
            let what = format!("{} under {limits}", fixture.what(how, "1"));
            let native = command(Some(how)).test_output(&what);
            assert_same_output(&what, &native, &jvm);
        }
    }
}

/// A timed wait on a condition releases the lock for its length, so the shutdown hook a signal
/// starts finds the lock free.
#[test]
fn a_timed_condition_wait_releases_the_lock_to_a_hook_as_on_openjdk() {
    // The program is in its wait only a moment after it prints `ready`.
    let cases: Vec<SignalCase> = ["nanos", "time", "until", "writeNanos", "writeTime"]
        .into_iter()
        .map(|mode| SignalCase {
            mode,
            setup: &[],
            steps: vec![
                Step::Await("ready"),
                Step::Settle,
                Step::Signal(libc::SIGTERM),
            ],
            jit: false,
        })
        .collect();
    assert_signal_parity(&ModalFixture::new("LocksSignalled"), &cases);
}

/// A binding reads back, nests and is left as on the JVM, also when the body ends with an
/// exception, an error or a stack overflow.
#[test]
fn scoped_value_bindings_match_openjdk() {
    assert_fixture_parity_all_modes("ScopedValueBindings", &[]);
}

/// No other thread sees a binding, whether it was started inside one, runs the same carrier or
/// takes the next task of a thread whose last one failed.
#[test]
fn scoped_value_bindings_stay_on_their_own_thread() {
    assert_fixture_parity_all_modes("ScopedValueThreads", &[]);
}

/// A shutdown hook that a signal starts while `main` is inside a binding sees none of it, and
/// its own leaves `main`'s as it was.
#[test]
fn a_hook_at_a_signal_shares_no_scoped_value_binding_with_main() {
    let case = SignalCase {
        jit: true,
        ..when_ready("", libc::SIGTERM)
    };
    assert_signal_parity(&ModalFixture::new("ScopedValueSignal"), &[case]);
}

#[test]
fn thread_sleep_and_interrupts_match_openjdk() {
    assert_fixture_parity_all_modes("ThreadSleep", &[]);
}

/// Default and builder names, flags, states at the start and end, argument checks, and what
/// an uncaught exception prints. Ids differ from the JVM's, so the fixture masks them.
#[test]
fn thread_names_flags_and_checks_match_openjdk() {
    assert_fixture_parity_all_modes("ThreadIdentity", &[]);
}

#[test]
fn thread_builder_names_and_factory_state_match_openjdk() {
    assert_fixture_parity_all_modes("ThreadNames", &[]);
}

#[test]
fn thread_groups_and_stack_trace_listing_match_openjdk() {
    assert_fixture_parity_all_modes("ThreadGroups", &[]);
}

#[test]
fn a_shutdown_hook_appears_in_all_stack_traces() {
    assert_fixture_parity_all_modes("ThreadGroupHooks", &[]);
}

#[test]
fn common_pool_and_delayer_threads_appear_in_all_stack_traces() {
    assert_fixture_parity_all_modes("ThreadGroupPool", &[]);
}

#[test]
fn thread_group_uncaught_handler_receives_direct_and_nested_failures() {
    assert_fixture_parity_all_modes("ThreadGroupHandlerOnly", &[]);
}

#[test]
fn thread_group_uncaught_priority_matches_openjdk() {
    assert_fixture_parity_all_modes("ThreadGroupHandlerPriority", &[]);
}

/// Permits, blockers and timed parks, what an interrupt ends and what an unpark leaves alone, an
/// ended thread whose task a later one reuses, and a notify an interrupt must not lose.
#[test]
fn parks_and_interrupts_between_threads_match_openjdk() {
    assert_fixture_parity_all_modes("ThreadPark", &[]);
}

/// Fixed, single-thread and cached pools: thread names and replacement, `shutdown`,
/// `shutdownNow`, `close` with and without an interrupt, `invokeAll` and `invokeAny`.
#[test]
fn executor_pools_match_openjdk() {
    assert_fixture_parity_all_modes("ExecutorPools", &[]);
}

/// Program code that throws inside an executor or a future, a replacement thread that cannot be
/// had, and time limits and arguments that are bad from the start.
#[test]
fn executor_and_future_failures_match_openjdk() {
    assert_fixture_parity_all_modes("ExecutorFailures", &[]);
}

/// A fan-out on the thread-per-task executor, its `close` and `shutdownNow`, and a task dropped
/// because a virtual thread does not keep the program alive.
#[test]
fn a_virtual_thread_executor_matches_openjdk() {
    assert_fixture_parity_all_modes("ExecutorVirtual", &[]);
}

/// `ThreadPoolExecutor`: the documented exceptions, a thread for each task up to the core size,
/// then the queue, then threads up to the maximum, then the handler; the four handlers over three
/// queues, before and after shutdown; the hooks and the counts inside them; a thread a task's
/// exception ended is replaced; prestarting; sizes, keep-alive time and core time-out changed
/// while running; `remove` and `purge`; `shutdown`, `shutdownNow`, `awaitTermination` with an
/// interrupt and with no time, and `close`; and the pools `Executors` makes, cast to the class.
#[test]
fn thread_pool_executor_matches_openjdk() {
    assert_fixture_parity_all_modes("ThreadPoolMethods", &[]);
}

/// A shut-down pool terminates when `remove`, `purge` or `execute` takes its last queued task
/// while its threads wait; then seeded rounds of random calls, which account for every task and
/// for one `terminated` call each.
#[test]
fn a_shut_down_pool_ends_when_its_last_queued_task_is_taken_out() {
    assert_fixture_parity_all_modes("ThreadPoolDrain", &[]);
}

/// `setCorePoolSize`: its errors, how many threads a larger core size starts for the queued
/// tasks, with a factory that answers null, throws or empties the queue, and when the idle and
/// busy threads a smaller one leaves over end.
#[test]
fn a_new_core_size_starts_and_ends_threads_as_openjdk_does() {
    assert_fixture_parity_all_modes("ThreadPoolCoreSize", &[]);
}

/// `ExecutorService.close`, the default method: the calls it makes on a program's executor, with
/// interrupts before and during the wait and each call throwing.
#[test]
fn closing_an_executor_calls_it_as_openjdk_does() {
    assert_fixture_parity_all_modes("ExecutorClose", &[]);
}

/// `invokeAll` of `AbstractExecutorService`: the calls on the tasks, the executor and its
/// futures, the states left after a time limit or an interrupt, and each call throwing.
#[test]
fn invoke_all_calls_and_cancels_as_openjdk_does() {
    assert_fixture_parity_all_modes("ExecutorInvokeAll", &[]);
}

/// A cached pool that `main` never shuts down ends its idle thread when the keep-alive time,
/// set short through the cast to `ThreadPoolExecutor`, is over, and the program ends.
#[test]
fn a_forgotten_cached_pool_ends_with_its_idle_time() {
    assert_fixture_parity_all_modes("ThreadPoolForgotten", &[]);
}

/// Code a pool calls may call back into the pool, let other threads run, or throw, and the pool
/// stays whole: a factory that submits, shuts the pool down, throws, or makes no thread or a used
/// one; a handler that submits again or shuts down; hooks that throw; a queue of the program's
/// that refuses, throws, submits or shuts down from `offer`, or throws from `take`; tasks that
/// submit to, resize, shut down and wait for their own pool; a thread whose `interrupt`
/// throws; and what the pool decided before such a call still holds when it acts: `purge`
/// removes the future it asked, a queue that starts a thread from `isEmpty` does not take the
/// pool past its maximum, the last thread stays when its timed `poll` refilled the queue, and
/// `invokeAny` makes each future as it submits it.
#[test]
fn a_thread_pool_stays_whole_across_the_code_it_calls() {
    assert_fixture_parity_all_modes("ThreadPoolCallbacks", &[]);
}

/// `Gatherers.mapConcurrent`: the results in order, the bound on calls, and a failure, an early
/// end and an interrupt, each of which leaves no call running.
#[test]
fn map_concurrent_matches_openjdk() {
    assert_fixture_parity_all_modes("StreamMapConcurrent", &[]);
}

/// `FutureTask`'s states, messages, hooks, waits and cancellation, and `Future`'s default methods.
#[test]
fn future_outcomes_match_openjdk() {
    assert_fixture_parity_all_modes("FutureOutcomes", &[]);
}

/// `ExecutorCompletionService` on executors that hold their tasks: tasks that finish, fail, are
/// cancelled, are run twice or are rejected, the executor's own futures, a queue the program
/// gives, null arguments, and an interrupt before `take` or `poll`.
#[test]
fn completion_service_methods_match_openjdk() {
    assert_fixture_parity_all_modes("CompletionServiceMethods", &[]);
}

/// `ExecutorCompletionService` with threads: waiters served in arrival order, an interrupt in
/// `take` and in a timed `poll`, and a cancelled, a failed and a rejected task.
#[test]
fn completion_service_threads_match_openjdk() {
    assert_fixture_parity_all_modes("CompletionServiceThreads", &[]);
}

/// The `CHAIN_LENGTH` of the fixtures that complete long chains of stages. A collection on every
/// allocation takes time in proportion to the live heap, so under GC stress they are shorter.
fn chain_length() -> &'static str {
    if under_gc_stress() { "5000" } else { "100000" }
}

/// `CompletableFuture` stages on futures the program completes, with no thread: values, failures,
/// wrapping, cancellation, `allOf`, `anyOf` and a chain too long for a recursive completion.
#[test]
fn completable_future_stages_match_openjdk() {
    assert_fixture_parity_all_modes("CompletableStages", &[("CHAIN_LENGTH", chain_length())]);
}

/// Stages on the common pool and on executors, nested waits, time-outs and interrupted waits.
#[test]
fn completable_future_async_stages_match_openjdk() {
    assert_fixture_parity_all_modes("CompletableAsync", &[]);
}

#[test]
fn a_futures_dependents_run_in_openjdks_order() {
    assert_fixture_parity_all_modes("CompletionOrder", &[("CHAIN_LENGTH", chain_length())]);
}

#[test]
fn a_programs_own_completion_stage_inherits_the_default_methods() {
    assert_fixture_parity_all_modes("CompletionStageDefaults", &[]);
}

/// `completedStage`, `failedStage` and `minimalCompletionStage` return stages that offer only the
/// methods of `CompletionStage`, as the JVM's do: every other method throws
/// `UnsupportedOperationException`, dependents are stages of the same kind, and
/// `toCompletableFuture` gives a future of its own.
#[test]
fn minimal_completion_stages_match_openjdk() {
    assert_fixture_parity_all_modes("MinimalStages", &[]);
}

/// `anyOf` of one minimal stage returns an ordinary future, which the documentation allows: the
/// JVM's is a minimal stage too, and its `join` throws.
#[test]
fn any_of_a_minimal_stage_returns_a_future_of_its_own() {
    let expected = [
        "a completed stage: first",
        "a pending stage, done: false",
        "a pending stage: second",
        "a plain future: true",
    ];
    assert_eq!(
        run_fixture_natively("MinimalStageDifferences", &[], &[]).trim_end(),
        expected.join("\n")
    );
}

/// A program that uses futures but asks for none of the three methods links no minimal stage.
#[test]
fn only_a_program_that_asks_for_a_minimal_stage_links_one() {
    let links_minimal_stage = |name: &str| {
        let workdir = TempDir::new().expect("failed to create temp dir");
        compile_java_stages(
            &[vec![fixtures_dir().join(format!("{name}.java"))]],
            workdir.path(),
        );
        let (unopt, opt) = assert_class_dir_parity_in(
            workdir.path(),
            name,
            &[Invocation {
                env: &[("CHAIN_LENGTH", chain_length())],
                ..Default::default()
            }],
            Default::default(),
            None,
            IrText::Keep,
        );
        // Every program declares the class; only one that reaches it has a function of it. The
        // helper both minimal paths share counts too: `copy` calling it made the optimized
        // build of a plain futures program larger.
        let links = |artifacts: &CompileArtifacts| {
            let ir = artifacts.java_ir_before_opt();
            ir.matches("java/util/concurrent/CompletableFuture$MinimalStage")
                .count()
                > 1
                || ir.contains("followedBy")
        };
        assert_eq!(links(&unopt), links(&opt), "{name}");
        links(&opt)
    };
    assert!(links_minimal_stage("MinimalStages"));
    for name in [
        "CompletableStages",
        "CompletableAsync",
        "CompletionOrder",
        "CompletionStageDefaults",
    ] {
        assert!(!links_minimal_stage(name), "{name} links a minimal stage");
    }
}

/// Threads contending for a `ReentrantLock` queue and park: queue reporting, a fair lock's order,
/// a timed `tryLock` behind a waiter, interrupts and timeouts, as the API documentation specifies.
#[test]
fn reentrant_locks_queue_contending_threads() {
    assert_fixture_parity_all_modes("LocksContended", &[]);
}

/// A `Condition` wait gives up every hold and takes it back; `signal` wakes the longest waiter,
/// `signalAll` every one, and interrupts and timeouts end a wait as the API documentation says.
#[test]
fn condition_waits_match_openjdk() {
    assert_fixture_parity_all_modes("LocksConditionWait", &[]);
}

#[test]
fn expired_timed_lock_waits_release_and_leave_their_queues() {
    let oracle_dir = TempDir::new().expect("create oracle classes dir");
    compile_java_stages(&[vec![fixture("LocksTimedFar.java")]], oracle_dir.path());
    let oracle_output = java_classpath(oracle_dir.path(), ".", "LocksTimedFar");
    assert_eq!(
        oracle_output,
        concat!(
            "awaitNanos MIN: ok\n",
            "await MIN: ok\n",
            "tryLock MIN: ok\n",
            "tryLock saturated DAYS: ok\n",
            "read tryLock MIN: ok\n",
            "write tryLock MIN: ok\n",
            "fair awaitNanos MIN: ok\n",
            "fair awaitNanos zero: ok\n",
            "free tryLock MIN: ok\n",
            "interrupted tryLock MIN: ok\n",
            "interrupted await MIN: ok\n",
            "semaphore MIN: ok\n",
            "latch MIN: ok\n",
            "poll MIN: ok\n",
            "offer MIN: ok\n",
            "future MIN: ok\n",
            "park MIN: ok\n",
        ),
        "the JVM must complete every timed-wait case"
    );
    assert_fixture_parity_all_modes("LocksTimedFar", &[]);
}

/// Threads wait on a `CountDownLatch` until it opens, and queue on a `Semaphore`: a fair one
/// lets waiters go first except to an untimed `tryAcquire`, a first waiter that wants more than
/// there is keeps the others waiting, and interrupts and time-outs end a wait.
#[test]
fn latches_and_semaphores_queue_waiting_threads() {
    assert_fixture_parity_all_modes("LatchSemaphoreThreads", &[]);
}

/// While one thread is inside the code a copy-on-write list's bulk change calls, another
/// thread's change waits for it, so the bulk change stays whole and the other one is kept; two
/// threads that each search and then write give one outcome.
#[test]
fn copy_on_write_changes_stay_whole_between_threads() {
    assert_fixture_parity_all_modes("CopyOnWriteThreads", &[]);
}

/// A thread in the middle of an iteration, or inside the code a search or a bulk call of a
/// `ConcurrentLinkedQueue` or `ConcurrentLinkedDeque` runs, goes on over a collection that
/// another thread changed at the switch; two threads walk one in turns; and a producer, a
/// consumer and an iterating observer share one.
#[test]
fn concurrent_linked_queues_stay_whole_between_threads() {
    assert_fixture_parity_all_modes("ConcurrentLinkedThreads", &[]);
}

/// Threads wait on the blocking queues: several takers and several adders are all served, by
/// name in the order they came on the fair queue; timed waits are served or run out; an
/// interrupt ends a wait or stops one from starting; a waiter that leaves does not hold up the
/// one behind it; every removing method lets a waiting adder in; `drainTo` moves what was there
/// and then lets adders in; a `SynchronousQueue` hands over between threads; and callbacks that
/// let other threads run lose and repeat no element.
#[test]
fn blocking_queues_serve_waiting_threads_in_order() {
    assert_fixture_parity_all_modes("BlockingQueueThreads", &[]);
}

/// A producer and a consumer thread pass a million elements through an `ArrayBlockingQueue` and
/// through a `LinkedBlockingQueue`, in order and with none missing.
#[test]
fn a_producer_and_a_consumer_exchange_a_million_elements_in_order() {
    assert_fixture_parity_all_modes("BlockingQueueExchange", &[]);
}

/// A thread in the middle of an iteration, or inside a comparison, a function or a test that a
/// `ConcurrentSkipListMap` runs, goes on over a map that another thread changed at the switch;
/// a function is applied again to what the other thread wrote, so two threads that count in
/// `compute` and `merge`, each inside its function as the other writes, lose no count; and a
/// producer, a consumer and an iterating observer share one.
#[test]
fn skip_list_maps_and_sets_stay_whole_between_threads() {
    assert_fixture_parity_all_modes("SkipListThreads", &[]);
}

/// Readers share a `ReentrantReadWriteLock`, writers wait for them, a fair reader waits behind a
/// queued writer, and downgrading, upgrading and giving up behave as the API documentation says.
#[test]
fn read_write_locks_queue_contending_threads() {
    assert_fixture_parity_all_modes("LocksReadWrite", &[]);
}

/// Read holds are found by the thread's identity, whatever its `hashCode` and `equals` say.
#[test]
fn read_holds_belong_to_the_thread_not_to_its_hash() {
    assert_fixture_parity_all_modes("LocksThreadIdentity", &[]);
}

/// `ThreadLocalRandom.current()` is one object, and each thread draws from a generator of its own.
#[test]
fn thread_local_random_matches_openjdk() {
    assert_fixture_parity_all_modes("ThreadRandom", &[]);
}

/// With the kernel's random bytes fixed, a thread that takes turns with another draws what it
/// draws when it runs alone. The JVM's seeds cannot be fixed, so it gives no expected values.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a GNU `ld` script links a C `clock_gettime` and `getrandom` in"
)]
fn thread_local_random_draws_are_not_changed_by_another_thread() {
    let (_workdir, exe) = program_with_fixed_entropy("ThreadRandom");
    let run = |mode: &str| {
        let out = Command::new(&exe)
            .env("BROLGAC_TEST_ENTROPY", "A")
            .arg(mode)
            .test_output("ThreadRandom");
        assert!(out.status.success(), "{out:?}");
        out
    };
    let alone = run("alone");
    assert_same_output("by turns", &run("turns"), &alone);
}

/// Each thread's `ThreadLocal` values are its own across switches; inheritable ones are copied at
/// construction unless a builder turns that off; a nested `initialValue` grows the values.
#[test]
fn thread_locals_are_per_thread_and_inherited_at_construction() {
    assert_fixture_parity_all_modes("ThreadLocalsPerThread", &[]);
}

/// A subclass's constructor body runs after its thread has taken the inheritable values, and a
/// `childValue` that throws leaves the constructor or the builder.
#[test]
fn a_thread_inherits_before_a_subclass_constructor_body_runs() {
    assert_fixture_parity_all_modes("ThreadLocalsSubclass", &[]);
}

/// `setCurrentBlocker` reads nothing of `Thread`'s before the running thread is made.
#[test]
fn a_blocker_can_be_set_before_any_thread_is_made() {
    assert_fixture_parity_all_modes("ThreadBlockerFirst", &[]);
}

/// With no hook registered the program ends without running the hooks' method, which reads what
/// only a made `Thread` sets.
#[test]
fn a_program_that_registers_no_hook_ends_with_no_thread_made() {
    assert_fixture_parity_all_modes("HookNeverRegistered", &[]);
    assert_fixture_parity_all_modes("HookNeverRegistered", &[("HOOK_EXIT", "1")]);
}

/// Threads that take turns set, change and remove inheritable values; each keeps its own, and a
/// child made after each change copies the value its parent held when the child was constructed.
#[test]
fn inheritable_values_stay_per_thread_while_threads_take_turns() {
    assert_fixture_parity_all_modes("InheritConcurrent", &[]);
}

/// A new thread copies the inheritable values its parent holds, also ones a `childValue` removed,
/// changed or added on the way, and instances made and dropped beside them change nothing.
#[test]
fn a_thread_inherits_what_its_parent_holds_at_each_child_value_call() {
    assert_fixture_parity_all_modes("InheritListed", &[]);
}

#[test]
fn inherited_values_survive_collections_until_the_thread_stores_them() {
    assert_fixture_parity_all_modes("InheritRoots", &[]);
}

/// In a program that starts no thread, a shutdown hook takes main's inheritable values at its
/// construction and starts its other thread locals empty.
#[test]
fn a_hook_inherits_thread_locals_at_construction() {
    assert_fixture_parity_all_modes("ThreadLocalHooks", &[]);
}

/// In a program that starts no thread, a `ThreadLocal` and its value are collected together: one
/// made in a loop stays within a heap that could not hold all the values at once.
#[test]
fn dropped_thread_locals_do_not_keep_their_values() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(32 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("ThreadLocalsDropped", settings);
}

/// In a program with threads, a plain `ThreadLocal` and the values every thread holds in it are
/// collected together: instances made in a loop on main and on a second thread stay within a heap
/// that could not hold all the values at once.
#[test]
fn dropped_thread_locals_do_not_keep_their_values_in_a_program_with_threads() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(32 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("ThreadLocalsDroppedThreaded", settings);
}

/// A long-lived `ThreadLocal` used by many short-lived threads does not keep the value of each
/// thread that ended, while the threads still alive keep theirs.
#[test]
fn a_thread_local_does_not_keep_the_values_of_ended_threads() {
    let settings = ProgramSettings {
        limits: Limits {
            max_heap: Some(32 << 20),
            stack_size: None,
        },
        ..Default::default()
    };
    assert_fixture_parity_with_settings("ThreadLocalsEndedThreads", settings);
}

/// Whether a program can start a thread is decided when it is built, so values stored before the
/// first start are where each thread looks for them.
#[test]
fn thread_locals_stored_before_a_thread_starts_are_found() {
    assert_fixture_parity_all_modes("ThreadLocalsBeforeStart", &[]);
}

/// An exception that escapes a thread goes to its own handler, the default one, or the printed
/// report; a handler or report that throws gets the JVM's line; main's handler sees main's new
/// name, and the status stays 1.
#[test]
fn uncaught_exceptions_reach_the_handlers_as_on_the_jvm() {
    assert_fixture_parity_all_modes("ThreadHandlers", &[]);
}

/// A program that starts no thread sets the default handler, which a stack overflow escaping
/// main reaches at the top of the stack.
#[test]
fn the_default_handler_takes_an_overflow_that_escapes_main() {
    assert_fixture_parity_all_modes("MainDefaultHandler", &[]);
}

/// A child that joins main wakes when main ends, after main's exception has reached the default
/// handler while main was alive.
#[test]
fn a_thread_that_joins_main_wakes_when_main_ends() {
    assert_fixture_parity_all_modes("ThreadJoinsMain", &[]);
}

/// A new thread is a daemon when the thread that makes it is, unless it is set otherwise.
#[test]
fn a_new_thread_inherits_its_daemon_flag_unless_set() {
    assert_fixture_parity_all_modes("ThreadDaemons", &[]);
}

/// A timer runs its tasks by time, at a fixed delay or a fixed rate.
#[test]
fn a_timer_runs_tasks_by_time_at_a_fixed_delay_or_rate() {
    assert_fixture_parity_all_modes("TimerTimes", &[]);
}

/// A timer refuses what the JVM refuses, and `cancel` and `purge` count as there.
#[test]
fn a_timer_refuses_cancels_and_purges_as_on_the_jvm() {
    assert_fixture_parity_all_modes("TimerErrors", &[]);
}

/// A run cancelled before it is due never happens, and a waiting timer keeps no finished task.
#[test]
fn a_timer_drops_cancelled_runs_and_frees_finished_tasks() {
    assert_fixture_parity_all_modes("TimerCancels", &[]);
}

/// A timer that only the running `schedule` call refers to still takes the task.
#[test]
fn a_timer_stays_reachable_while_it_schedules() {
    assert_fixture_parity_all_modes("TimerReach", &[]);
}

/// A timer's thread ends at `cancel`, at a throwing task, or once a dropped timer has no task
/// left; only a daemon one lets the program end first.
#[test]
fn a_timer_thread_ends_as_on_the_jvm() {
    assert_fixture_parity_all_modes("TimerThread", &[]);
}

/// Each shutdown hook runs on a thread of its own, so hooks wait for each other; a hook started
/// before the shutdown does not run again; the process ends when the hooks end, even with a
/// non-daemon thread a hook started still asleep.
#[test]
fn each_shutdown_hook_runs_on_a_thread_of_its_own() {
    assert_fixture_parity_all_modes("ShutdownHookThreads", &[]);
}

/// Every timed call at the edges of its range: negative, zero, `Long.MIN_VALUE` and
/// `Long.MAX_VALUE` times, and deadlines whose sum with the clock overflows. Each either returns
/// at once or waits for another thread's act, as on the JVM.
#[test]
fn timed_calls_at_the_edges_of_their_range_match_the_jvm() {
    assert_fixture_parity_all_modes("ThreadTimeLimits", &[]);
}

/// `TimeUnit.timedWait` and `TimeUnit.timedJoin` match OpenJDK on non-positive, sub-millisecond,
/// ordinary, interrupted, null, unowned and overflowing timeouts.
#[test]
fn time_unit_timed_wait_and_join_match_the_jvm() {
    assert_fixture_parity_all_modes("TimeUnitTimed", &[]);
}

/// A worker's `exit` runs the hooks, and a hook's `halt` ends the process with its status.
#[test]
fn a_hook_halts_after_a_worker_exits() {
    assert_fixture_parity_all_modes("ExitThenHalt", &[]);
}

#[test]
fn thread_local_random_and_random_streams_match_openjdk() {
    assert_fixture_parity_all_modes("RandomStreams", &[]);
}

/// `SplittableRandom` has the documented members, exceptions and stream contents, and its
/// samplers pass the same statistical checks as the JVM's, including after splits. The values
/// themselves are compared by `SplittableRandomValues`.
#[test]
fn splittable_random_samplers_pass_the_same_checks_as_openjdk() {
    // A collection on every allocation makes each draw slow, so under GC stress the program
    // draws an eighth of the samples; its statistical checks hold at that size.
    let divisor = if under_gc_stress() { "8" } else { "1" };
    assert_fixture_parity_all_modes("SplittableRandomSamplers", &[("SAMPLE_DIVISOR", divisor)]);
}

#[test]
fn splittable_random_gives_the_values_of_openjdk_for_a_seed() {
    assert_fixture_parity_all_modes("SplittableRandomValues", &[]);
}

#[test]
fn random_generator_defaults_match_openjdk() {
    assert_fixture_parity_all_modes("RandomGeneratorDefaults", &[]);
}

#[test]
fn default_gaussian_and_exponential_samplers_pass_the_same_distribution_checks_as_openjdk() {
    assert_fixture_parity_all_modes("RandomDistributions", &[]);
}

#[test]
fn signals_stop_a_program_with_hooks_as_on_openjdk() {
    signals_stop_hooked_programs(&ModalFixture::new("Signals"));
}

fn signals_stop_hooked_programs(fixture: &ModalFixture) {
    use libc::{SIGHUP, SIGINT, SIGTERM};
    let mut cases: Vec<SignalCase> = [
        "recursion",
        "mutualRecursion",
        "allocating",
        "stream",
        "catching",
        "initializer",
        "removed",
        "printed",
        "hookThrows",
        "unhookedPrinted",
        "unhookedReading",
        "unhookedSleeping",
    ]
    .map(|mode| when_ready(mode, SIGTERM))
    .into();
    // Before the sleep begins, and well inside it.
    cases.push(when_ready("sleeping", SIGINT));
    cases.push(SignalCase {
        mode: "sleeping",
        setup: &[],
        steps: vec![Step::Await("ready"), Step::Settle, Step::Signal(SIGTERM)],
        jit: true,
    });
    for signal in [SIGTERM, SIGINT, SIGHUP] {
        cases.push(when_ready("loop", signal));
        cases.push(when_ready("unhookedLoop", signal));
    }
    cases.push(SignalCase {
        jit: true,
        ..when_ready("reading", SIGTERM)
    });
    // The signal finds the program blocked on a full pipe, which nothing reads until it has
    // ended.
    cases.push(SignalCase {
        mode: "writing",
        setup: &[],
        steps: vec![
            Step::Await("ready"),
            Step::Settle,
            Step::Signal(SIGTERM),
            Step::AwaitEnd,
        ],
        jit: false,
    });
    // Every byte arrives, in order, through a pipe that is often full.
    cases.push(SignalCase {
        mode: "output",
        setup: &[],
        steps: vec![Step::Settle],
        jit: false,
    });
    cases.push(SignalCase {
        mode: "duringSignalHooks",
        setup: &[],
        steps: vec![
            Step::Await("ready"),
            Step::Signal(SIGTERM),
            Step::Await("in hook"),
            Step::Signal(SIGINT),
            Step::Signal(SIGTERM),
            Step::Input("g"),
        ],
        jit: false,
    });
    for mode in ["duringExitHooks", "duringReturnHooks"] {
        cases.push(SignalCase {
            mode,
            setup: &[],
            steps: vec![
                Step::Await("in hook"),
                Step::Signal(SIGTERM),
                Step::Input("g"),
            ],
            jit: false,
        });
    }
    // `Runtime.exit` blocks for good once the shutdown has begun, and no signal ends that.
    cases.push(SignalCase {
        mode: "exitInHook",
        setup: &[],
        steps: vec![Step::Await("in hook"), Step::Signal(SIGTERM), Step::Kill],
        jit: false,
    });
    // A signal ignored at startup stays ignored.
    for (setup, signal) in [
        (&["--ignore-signal=TERM"], SIGTERM),
        (&["--ignore-signal=INT"], SIGINT),
        (&["--ignore-signal=HUP"], SIGHUP),
    ] {
        cases.push(SignalCase {
            mode: "ignored",
            setup,
            steps: vec![Step::Await("ready"), Step::Signal(signal), Step::Input("g")],
            jit: false,
        });
    }
    // A signal blocked at startup is unblocked.
    for (setup, signal) in [
        (&["--block-signal=TERM"], SIGTERM),
        (&["--block-signal=INT"], SIGINT),
        (&["--block-signal=HUP"], SIGHUP),
    ] {
        cases.push(SignalCase {
            setup,
            ..when_ready("loop", signal)
        });
    }
    cases.retain(|case| {
        !case.sets_signals_with_env()
            || on_linux("needs a macOS port: GNU `env` ignores or blocks a signal for the program")
    });
    assert_signal_parity(fixture, &cases);
}

#[test]
fn signals_stop_a_program_without_hooks_as_on_openjdk() {
    use libc::{SIGHUP, SIGINT, SIGTERM};
    let mut cases: Vec<SignalCase> = [SIGTERM, SIGINT, SIGHUP]
        .map(|signal| when_ready("loop", signal))
        .into();
    cases.push(SignalCase {
        jit: true,
        ..when_ready("reading", SIGTERM)
    });
    cases.push(SignalCase {
        mode: "halt",
        setup: &[],
        steps: vec![Step::Await("ready")],
        jit: false,
    });
    assert_signal_parity(&ModalFixture::new("SignalsUnhooked"), &cases);
}

#[test]
fn deletion_waits_for_completed_shutdown_during_signals_and_deadlock() {
    use std::os::unix::ffi::OsStrExt;

    let fixture = ModalFixture::new("FileDeleteSignals");
    for mode in ["read", "open", "write"] {
        for signal in [libc::SIGTERM, libc::SIGHUP] {
            for how in [None]
                .into_iter()
                .chain(fixture.compiled(false).into_iter().map(Some))
            {
                let dir = TempDir::new().expect("create a work directory");
                if mode == "open" {
                    let path =
                        std::ffi::CString::new(dir.path().join("fifo").as_os_str().as_bytes())
                            .expect("FIFO path has no NUL");
                    // SAFETY: `path` is a live NUL-terminated string.
                    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
                }
                let mut command = fixture.command(how, mode, &[]);
                command.current_dir(dir.path());
                let steps = [
                    Step::Await("ready"),
                    Step::Settle,
                    Step::Signal(signal),
                    Step::AwaitEnd,
                ];
                let output = signalled_process(command, &steps, mode);
                assert_eq!(output.status.code(), Some(128 + signal), "{mode} {signal}");
                assert!(!dir.path().join("kept").exists(), "{mode} {signal}");
            }
        }
    }
    for how in fixture.compiled(false) {
        let dir = TempDir::new().expect("create a work directory");
        let mut command = fixture.command(Some(how), "deadlock", &[]);
        command.current_dir(dir.path());
        let output = signalled_process(
            command,
            &[Step::Await("in hook"), Step::AwaitEnd],
            "deadlock during shutdown",
        );
        assert_eq!(output.status.code(), Some(1));
        assert!(dir.path().join("kept").exists(), "deadlock keeps the file");
    }
}

/// Reads a socket a whole message at a time, so that a short read loses nothing.
struct Messages<R> {
    socket: R,
    unread: std::collections::VecDeque<u8>,
}

impl<R: std::io::Read> std::io::Read for Messages<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.unread.is_empty() {
            let mut message = vec![0; 1 << 17];
            let n = self.socket.read(&mut message)?;
            self.unread.extend(&message[..n]);
        }
        self.unread.read(buf)
    }
}

impl<R: std::os::fd::AsFd> std::os::fd::AsFd for Messages<R> {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        self.socket.as_fd()
    }
}

/// The socket types a parent process can hand a program here.
fn socket_kinds() -> Vec<(&'static str, libc::c_int)> {
    let mut kinds = vec![("stream", libc::SOCK_STREAM)];
    if on_linux("Linux only: macOS has no `SOCK_SEQPACKET` socket in the Unix domain") {
        kinds.push(("seqpacket", libc::SOCK_SEQPACKET));
    }
    kinds
}

/// A connected pair of Unix sockets of one of [`socket_kinds`].
fn socket_pair(kind: libc::c_int) -> (std::os::fd::OwnedFd, std::os::fd::OwnedFd) {
    if kind == libc::SOCK_STREAM {
        let (one, other) = std::os::unix::net::UnixStream::pair().expect("a socket pair");
        (one.into(), other.into())
    } else {
        assert_eq!(kind, libc::SOCK_SEQPACKET);
        platform::seqpacket_pair()
    }
}

/// A parent process can hand a program a socket for standard output. The signal finds the program
/// blocked on it, full, as in the `writing` case on a pipe.
#[test]
fn a_signal_stops_a_program_writing_to_a_full_socket_as_on_openjdk() {
    signals_stop_a_writer_to_a_full_socket(&ModalFixture::new("Signals"));
}

fn signals_stop_a_writer_to_a_full_socket(fixture: &ModalFixture) {
    let steps = [
        Step::Await("ready"),
        Step::Settle,
        Step::Signal(libc::SIGTERM),
        Step::AwaitEnd,
    ];
    let messages = |socket: std::fs::File| Messages {
        socket,
        unread: Default::default(),
    };
    for (name, kind) in socket_kinds() {
        let (output, child_output) = socket_pair(kind);
        let mut jvm = signalled_process_over(
            fixture.command(None, "writing", &[]),
            messages(output.into()),
            child_output,
            &steps,
            &format!("writing to a {name} socket on the JVM"),
        );
        // How much was written depends on when the signal arrived.
        jvm.stdout.clear();
        for how in fixture.compiled(false) {
            let what = fixture.what(how, &format!("writing to a {name} socket"));
            let cmd = fixture.command(Some(how), "writing", &[]);
            let (_, actual) = test_program::signalled_output_over(
                &cmd,
                &what,
                socket_pair(kind),
                |output, input, stop, signal| {
                    let output = Messages {
                        socket: output,
                        unread: Default::default(),
                    };
                    follow_steps(output, input, signal, stop, &steps)
                },
            );
            assert_same_output(&what, &actual, &jvm);
        }
    }
}

/// The image the corpus runs programs in, as `scripts/corpus_run.py` pins it.
fn container_image() -> String {
    let script = workspace_root().join("scripts").join("corpus_run.py");
    fs::read_to_string(script)
        .expect("read scripts/corpus_run.py")
        .lines()
        .find_map(|line| line.strip_prefix("IMAGE = \""))
        .and_then(|rest| rest.strip_suffix('"'))
        .expect("corpus_run.py names its image")
        .to_owned()
}

/// A container this test started, removed even when the test fails.
struct Container(String);

impl Drop for Container {
    fn drop(&mut self) {
        // A container that ran to its end has already removed itself.
        let _ = Command::new("docker")
            .args(["rm", "--force", &self.0])
            .output();
    }
}

/// A program with a hook tries each write without blocking, which a file refuses. Its standard
/// output can be a file from the start, already written to, or open for appending.
#[test]
fn a_program_with_a_hook_writes_to_an_inherited_file() {
    hooked_programs_write_to_an_inherited_file(&ModalFixture::new("Signals"));
}

fn hooked_programs_write_to_an_inherited_file(fixture: &ModalFixture) {
    let redirected = |how: Option<Compiled<'_>>| {
        let program = fixture.command(how, "output", &[]);
        let scratch = tempfile::tempdir().expect("scratch folder");
        let mut shell = Command::new("sh");
        shell
            .arg("-c")
            .arg(concat!(
                r#"{ echo before; "$@"; echo after; } > shared && "#,
                r#"echo before > appended && "$@" >> appended && echo after >> appended && "#,
                "cmp shared appended && cat shared"
            ))
            .arg("sh")
            .arg(program.get_program())
            .args(program.get_args())
            .envs(
                program
                    .get_envs()
                    .map(|(name, value)| (name, value.expect("a set variable"))),
            )
            .current_dir(scratch.path());
        (shell, scratch)
    };
    let (mut shell, _scratch) = redirected(None);
    // The shell does not `exec` the JVM, so a JVM that hangs is ended with the shell's group.
    dies_with_test(&mut shell);
    let jvm = oracle::Java::wrap(shell).output().expect("run the JVM");
    assert!(jvm.status.success(), "the JVM failed: {}", jvm.status);
    for how in fixture.compiled(false) {
        let what = fixture.what(how, "output into a file");
        let (mut shell, _scratch) = redirected(Some(how));
        assert_same_output(&what, &shell.test_output(&what), &jvm);
    }
}

/// The kernel delivers a signal to the first process of a container only when that process has
/// a handler for it (pid_namespaces(7)). `docker run` forwards the signals it gets.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: a container's first process is that of a Linux PID namespace"
)]
fn signals_stop_a_containers_first_process() {
    // The leak check cannot run in a container with no capabilities.
    if under_asan() {
        return;
    }
    let image = &container_image();
    let local = Command::new("docker")
        .args(["image", "inspect", image])
        .output()
        .is_ok_and(|out| out.status.success());
    if !local {
        println!("SKIP pid1: no docker, or {image} is not local");
        return;
    }
    let hooked = ModalFixture::new("Signals");
    let unhooked = ModalFixture::new("SignalsUnhooked");
    std::thread::scope(|scope| {
        let runs = [
            (&hooked, "loop", libc::SIGTERM),
            (&hooked, "reading", libc::SIGINT),
            (&unhooked, "loop", libc::SIGHUP),
            (&unhooked, "reading", libc::SIGTERM),
        ]
        .map(|(fixture, mode, signal)| {
            scope.spawn(move || {
                let what = format!("{} {mode} as PID 1", fixture.class);
                let steps = [Step::Await("ready"), Step::Signal(signal)];
                let jvm = signalled_process(fixture.command(None, mode, &[]), &steps, &what);
                let name = format!(
                    "brolgac-pid1-{}-{}-{mode}",
                    std::process::id(),
                    fixture.class
                );
                let owner =
                    std::env::var("BROLGAC_CONTAINER_OWNER").unwrap_or_else(|_| name.clone());
                let _container = Container(name.clone());
                let mut run = Command::new("docker");
                run.args(["run", "--rm", "--interactive", "--name", &name])
                    .arg("--label")
                    .arg(format!("brolgac.owner={owner}"))
                    .args(["--network", "none", "--read-only", "--cap-drop", "ALL"])
                    .args(["--security-opt", "no-new-privileges", "--pids-limit", "256"])
                    .args(["--memory", "2g", "--user", "65534:65534"])
                    .arg("--env")
                    .arg(format!("MODE={mode}"))
                    .arg("--volume")
                    .arg(format!("{}:/program:ro", fixture.exes[0].1.display()))
                    .args([image, "/program"]);
                assert_same_output(&what, &signalled_process(run, &steps, &what), &jvm);
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A compiled loop skips its poll only when it is proven to end quickly. A loop that only looks
/// counted never ends, so this test hangs on it if its poll is missing. A loop with a slow or
/// long body ends, so without its poll the hook runs late and reports that the loop is over.
#[test]
fn signals_stop_loops_that_must_poll() {
    let cases = [
        "stepFromVariable",
        "stepIsZero",
        "boundMoves",
        "longCounter",
        "byteCounter",
        "wrapsPastLessOrEqual",
        "wrapsPastGreaterOrEqual",
        "wrapsPastByStride",
        "wrapsPastParameterByStride",
        "strideMissesNotEqual",
        "counterReset",
        "stepSkipped",
        "staleCounter",
        "throwSkipsStep",
        "innerLoopForever",
        "slowIntDivision",
        "slowTwoRemainders",
        "slowLongRemainder",
        "slowDoubleDivision",
        "slowDoubleRemainder",
        "slowSquareRoot",
        "slowConversion",
        "slowLongBody",
    ]
    .map(|mode| when_ready(mode, libc::SIGTERM));
    assert_signal_parity(&ModalFixture::new("SignalLoops"), &cases);
}

/// A loop with a small `if` beside its signal check still stops.
#[test]
fn signals_stop_loops_with_a_small_if() {
    let cases =
        ["besideBackEdge", "continuing", "nestedThrow"].map(|mode| when_ready(mode, libc::SIGTERM));
    assert_signal_parity(&ModalFixture::new("IfSelectStops"), &cases);
}

/// Makes a FIFO in `dir` and returns the setting of `FIFO` that names it.
fn make_fifo(dir: &TempDir, name: &str) -> &'static str {
    use std::os::unix::ffi::OsStrExt;

    let fifo = dir.path().join(name);
    let path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("a path has no NUL");
    // SAFETY: `path` is a live NUL-terminated string.
    let made = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
    assert_eq!(made, 0, "mkfifo: {}", std::io::Error::last_os_error());
    Box::leak(format!("FIFO={}", fifo.display()).into_boxed_str())
}

/// A signal that arrives while library code runs waits until the library returns to program
/// code or waits, so a hook sees every library object whole: a `ConcurrentHashMap` caught
/// moving each entry to new bins still finds every key. Program loops whose every step is a
/// library call still stop, as does one whose body is only an inlined library call and an
/// inlined program call, and so does a program waiting to open a FIFO that no one writes, or
/// to read one whose writer never writes, even when the signal came during a library call
/// before the open.
#[test]
fn a_signal_waits_for_library_code_and_the_hook_sees_it_whole_as_on_openjdk() {
    use std::os::unix::fs::OpenOptionsExt;

    let fifo_dir = TempDir::new().expect("create a temp dir");
    let unopened: &[&str] = Box::leak(Box::new([make_fifo(&fifo_dir, "unopened")]));
    let silent: &[&str] = Box::leak(Box::new([make_fifo(&fifo_dir, "silent")]));
    // Linux opens a FIFO for reading and writing at once without waiting. This end writes
    // nothing, so the program's open returns and its read waits.
    let _writer = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_CLOEXEC)
        .open(fifo_dir.path().join("silent"))
        .expect("open the FIFO's other end");
    let cases = [
        // Every allocation collecting would take hours over three million entries.
        SignalCase {
            setup: &["JRT_GC_STRESS=0"],
            ..when_ready("mapGrowing", libc::SIGTERM)
        },
        SignalCase {
            jit: true,
            ..when_ready("listLoop", libc::SIGTERM)
        },
        when_ready("mapLoop", libc::SIGTERM),
        when_ready("callsLoop", libc::SIGTERM),
        SignalCase {
            setup: unopened,
            ..when_ready("sortThenFifo", libc::SIGTERM)
        },
        // The open or the read has begun before the signal comes.
        SignalCase {
            mode: "fifo",
            setup: unopened,
            steps: vec![
                Step::Await("ready"),
                Step::Settle,
                Step::Signal(libc::SIGTERM),
            ],
            jit: false,
        },
        SignalCase {
            mode: "fifo",
            setup: silent,
            steps: vec![
                Step::Await("ready"),
                Step::Settle,
                Step::Signal(libc::SIGTERM),
            ],
            jit: false,
        },
    ];
    assert_signal_parity(&ModalFixture::new("SignalLibrary"), &cases);
}

/// javac ends a `synchronized` block with a handler that an edge enters backward, so the handler
/// polls for signals. The poll comes after the handler has read the exception it caught.
#[test]
fn a_synchronized_block_ends_a_program_that_has_hooks_as_on_openjdk() {
    let cases = [
        SignalCase {
            mode: "exit",
            setup: &[],
            steps: vec![],
            jit: true,
        },
        when_ready("spin", libc::SIGTERM),
        when_ready("throwing", libc::SIGTERM),
        when_ready("calling", libc::SIGTERM),
    ];
    assert_signal_parity(&ModalFixture::new("SyncPoll"), &cases);
}

/// A program that starts no thread keeps running beside its hook after a signal. In
/// `hookWrite`, `main` spins when the signal comes, and the hook writes a field `main` read
/// before the loop: `main`, resumed from the loop's poll, reads the new value. In `generate`,
/// `main` spins in a library loop whose only program code is an inlined supplier, which polls
/// where the library enters it. `generateStatic`, `iterateStatic`, `iterateArgument` and
/// `iterateIdentity` do the same with callbacks the optimizer inlines until nothing of the
/// callback's own frame is left, or nothing but its return. In `rootAcrossPoll`, collecting on every allocation, an array
/// that only `main`'s frame holds stays whole while the hook allocates. In `sleeping` and
/// `waiting`, every task waits when the signal comes, so the scheduler sees it while idle; `main`
/// wakes or is released while the hook runs, and the hook ends after `main` has printed. In
/// `hookClose`, the hook closes the arena of the segment `main` reads in a peeled loop.
#[test]
fn a_program_keeps_running_beside_its_hook_after_a_signal_as_on_openjdk() {
    let cases = [
        SignalCase {
            jit: true,
            ..when_ready("hookWrite", libc::SIGTERM)
        },
        when_ready("hookClose", libc::SIGTERM),
        when_ready("generate", libc::SIGTERM),
        when_ready("generateStatic", libc::SIGTERM),
        when_ready("iterateStatic", libc::SIGTERM),
        when_ready("iterateArgument", libc::SIGTERM),
        when_ready("iterateIdentity", libc::SIGTERM),
        SignalCase {
            setup: &["JRT_GC_STRESS=1"],
            ..when_ready("rootAcrossPoll", libc::SIGTERM)
        },
        when_ready("sleeping", libc::SIGTERM),
        when_ready("waiting", libc::SIGTERM),
    ];
    assert_signal_parity(&ModalFixture::new("SignalSwitch"), &cases);
}

/// The fixture above fails when load elimination takes a poll for an op that runs nothing:
/// `main` then reads the value it loaded before the loop, or never leaves the loop. A build
/// whose proof checks trap aborts where the stale value is used instead. A build with proof
/// checks and no wrong fact passes the check that no task switches inside a method proved unable
/// to switch.
#[test]
fn a_poll_taken_for_an_op_that_runs_nothing_hides_the_hook_s_write() {
    use std::os::unix::process::ExitStatusExt;

    let entry = "SignalSwitch";
    let (workdir, binaries) = javac_with_stdlib(&[fixture("SignalSwitch.java")]);
    let build = |name: &str, planted: bool, proof_checks| {
        let exe = workdir.path().join(name);
        brolgac::testing::compile_program_removing(
            &binaries,
            entry,
            runtime_staticlib(),
            &exe,
            OptConfig {
                proof_checks,
                ..OptConfig::all_enabled()
            },
            brolgac::testing::WrongAnalysis {
                poll_effect_free: planted,
                ..Default::default()
            },
        )
        .expect("compilation must succeed");
        exe
    };
    let run = |exe: &Path, mode: &str| {
        let mut cmd = Command::new("env");
        cmd.env("MODE", mode).arg(exe);
        let steps = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
        signalled_process(cmd, &steps, &format!("{entry} {mode} {}", exe.display()))
    };
    let checked = run(
        &build("checked", false, brolgac::ProofChecks::Trap),
        "hookWrite",
    );
    assert_eq!(
        String::from_utf8_lossy(&checked.stdout),
        "ready\nhook wrote\nmain 0 42\nhook end\n",
        "{checked:?}"
    );
    assert_eq!(checked.status.code(), Some(143), "{checked:?}");

    let trapped = run(
        &build("trapping", true, brolgac::ProofChecks::Trap),
        "hookWrite",
    );
    assert_eq!(trapped.status.signal(), Some(libc::SIGABRT), "{trapped:?}");
    let stderr = String::from_utf8_lossy(&trapped.stderr);
    assert!(
        stderr.contains("a load the optimizer removed would have given another value"),
        "{stderr}"
    );

    // Trusting the same fact shows the fault itself, and never the true output. Either `main`
    // keeps the `done` it loaded before its loop, so the hook, which lets `main` run at each of
    // its own polls, gives up after ten seconds and halts with status 3, or `main` leaves the
    // loop and prints the `value` it loaded before it.
    let planted = run(
        &build("trusting", true, brolgac::ProofChecks::Trust),
        "hookWrite",
    );
    let outcome = (
        String::from_utf8_lossy(&planted.stdout).into_owned(),
        planted.status.code(),
    );
    let never_saw_done = (
        "ready\nhook wrote\nmain never saw done\n".to_owned(),
        Some(3),
    );
    let stale_value = (
        "ready\nhook wrote\nmain 0 0\nhook end\n".to_owned(),
        Some(143),
    );
    assert!(
        outcome == never_saw_done || outcome == stale_value,
        "{planted:?}"
    );
}

/// Lowering fails the compile when the placement of polls leaves out the poll where library code
/// enters inlined program code. In each program a stream's library loop calls a callback that the
/// optimizer inlines until nothing of the callback's own frame is left, or nothing but its
/// return, so no surviving op shows where the program code was entered. The hook is a thread with
/// nothing to run, so the stream's callbacks are the program's only lambdas. The true build of
/// each compiles.
#[test]
fn a_callback_entered_with_no_poll_fails_the_compile() {
    let shapes = [
        (
            "GenerateStatic",
            "System.out.println(IntStream.generate(() -> step()).sum());",
        ),
        (
            "IterateStatic",
            "IntStream.iterate(0, x -> step()).forEach(x -> {});",
        ),
        (
            "IterateArgument",
            "IntStream.iterate(0, x -> step(x)).forEach(x -> {});",
        ),
        (
            "IterateIdentity",
            "IntStream.iterate(0, x -> x).forEach(x -> {});",
        ),
    ];
    std::thread::scope(|scope| {
        let runs: Vec<_> = shapes
            .iter()
            .map(|&(class, statement)| {
                spawn_in_test(scope, move || {
                    let source = format!(
                        "import java.util.stream.IntStream;\n\
                         public class {class} {{\n\
                         \x20   static volatile int v;\n\
                         \x20   static int step() {{ return ++v; }}\n\
                         \x20   static int step(int x) {{ return x + 1; }}\n\
                         \x20   public static void main(String[] args) {{\n\
                         \x20       Runtime.getRuntime().addShutdownHook(new Thread());\n\
                         \x20       {statement}\n\
                         \x20   }}\n\
                         }}\n"
                    );
                    let classes = javac_sources_dir(&[(&format!("{class}.java"), &source)]);
                    let binaries = classes_with_stdlib(classes.path());
                    let build = |unpolled_entries: bool| {
                        let exe = classes.path().join(format!("{class}-{unpolled_entries}"));
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            brolgac::testing::compile_program_removing(
                                &binaries,
                                class,
                                runtime_staticlib(),
                                &exe,
                                OptConfig::all_enabled(),
                                // The lambda's adapter begins with a poll, which would stand
                                // right before the entry inlined into it.
                                brolgac::testing::WrongAnalysis {
                                    unpolled_entries,
                                    unpolled_adapters: unpolled_entries,
                                    ..Default::default()
                                },
                            )
                        }))
                    };
                    assert!(
                        matches!(build(false), Ok(Ok(_))),
                        "{class}: the true build compiles"
                    );
                    let panic = build(true).expect_err("the planted build fails the compile");
                    let message = panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic.downcast_ref::<&str>().copied())
                        .unwrap_or_default();
                    assert!(
                        message.contains(&format!("enters program code `{class}.lambda$main$"))
                            && message.ends_with("from the library with no poll on the way"),
                        "{class}: {message}"
                    );
                })
            })
            .collect();
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A method reference or a constructor reference to library code becomes a class with no frame
/// of its own, and a library loop that calls it runs no program method. A signal stops that loop
/// in the unoptimized build, the optimized build and the JIT, and the hook runs as it does on
/// OpenJDK. The last two modes run program code in the loop and need nothing new.
#[test]
fn a_signal_stops_a_library_loop_that_calls_a_method_reference() {
    let cases = [
        SignalCase {
            jit: true,
            ..when_ready("bound", libc::SIGTERM)
        },
        SignalCase {
            jit: true,
            ..when_ready("constructor", libc::SIGTERM)
        },
        SignalCase {
            jit: true,
            ..when_ready("unbound", libc::SIGTERM)
        },
        when_ready("bridge", libc::SIGTERM),
        when_ready("inlined", libc::SIGTERM),
        when_ready("static", libc::SIGTERM),
        when_ready("interface", libc::SIGTERM),
        when_ready("lambda", libc::SIGTERM),
        when_ready("programReference", libc::SIGTERM),
    ];
    assert_signal_parity(&ModalFixture::new("SignalAdapters"), &cases);
}

/// The poll at the head of an adapter stands in the method that made it, at the line of the
/// reference, also after the optimizer has inlined the reference's target into the adapter, and
/// for the bridge the functional interface's second method gets. The target's own locations
/// (here `Math.abs`) must not become the poll's line.
#[test]
fn an_adapter_polls_at_the_line_of_its_reference_after_optimization() {
    let sources = [
        (
            "Line",
            "import java.util.stream.IntStream;\n\
             public class Line {\n\
             \x20   public static void main(String[] args) {\n\
             \x20       Runtime.getRuntime().addShutdownHook(new Thread());\n\
             \x20       System.out.println(IntStream.iterate(0, Math::abs).limit(3).sum());\n\
             \x20   }\n\
             }\n",
            "Line.main:5",
            1,
        ),
        (
            "Bridged",
            "import java.util.stream.Stream;\n\
             public class Bridged {\n\
             \x20   interface Maker { StringBuilder get(); }\n\
             \x20   interface Builder extends java.util.function.Supplier<StringBuilder>, Maker {}\n\
             \x20   public static void main(String[] args) {\n\
             \x20       Runtime.getRuntime().addShutdownHook(new Thread());\n\
             \x20       Builder builder = StringBuilder::new;\n\
             \x20       System.out.println(Stream.generate(builder).limit(3).count());\n\
             \x20   }\n\
             }\n",
            "Bridged.main:7",
            // The loop calls the bridge, `get()Object`, so only that method is reachable.
            1,
        ),
    ];
    for (class, source, expected, methods) in sources {
        let classes = javac_sources_dir(&[(&format!("{class}.java"), source)]);
        let binaries = classes_with_stdlib(classes.path());
        for opt in [OptConfig::all_enabled(), OptConfig::disabled()] {
            let polls = brolgac::testing::poll_frames(&binaries, class, &opt)
                .expect("the program compiles");
            let adapter_prefix = format!("jm_{class}_24_24Lambda_24");
            let adapters: Vec<_> = polls
                .iter()
                .filter(|(symbol, _)| symbol.starts_with(&adapter_prefix))
                .collect();
            assert_eq!(adapters.len(), methods, "{class}: {polls:?}");
            for (symbol, at) in adapters {
                assert_eq!(at, &[expected], "{class} {symbol}");
            }
        }
    }
}

/// Lowering fails the compile when an adapter a program created for a method reference can be
/// entered from library code with no poll. The unoptimized build enters it by a call, so the
/// adapter must begin with a poll. The optimizer can inline it into a library loop, and then a
/// poll must stand where the loop enters it. The true build of each compiles.
#[test]
fn an_adapter_entered_with_no_poll_fails_the_compile() {
    let build =
        |class: &str, statement: &str, opt: OptConfig, wrong: brolgac::testing::WrongAnalysis| {
            let source = format!(
                "import java.util.stream.*;\n\
             public class {class} {{\n\
             \x20   public static void main(String[] args) {{\n\
             \x20       Runtime.getRuntime().addShutdownHook(new Thread());\n\
             \x20       {statement}\n\
             \x20   }}\n\
             }}\n"
            );
            let classes = javac_sources_dir(&[(&format!("{class}.java"), &source)]);
            let binaries = classes_with_stdlib(classes.path());
            let exe = classes.path().join("adapter");
            let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                brolgac::testing::compile_program_removing(
                    &binaries,
                    class,
                    runtime_staticlib(),
                    &exe,
                    opt,
                    wrong,
                )
            }));
            built.map_err(|panic| {
                panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_default()
            })
        };
    let no_head_poll = brolgac::testing::WrongAnalysis {
        unpolled_adapters: true,
        ..Default::default()
    };
    let no_entry_poll = brolgac::testing::WrongAnalysis {
        unpolled_entries: true,
        ..Default::default()
    };
    let bound = "System.out.println(IntStream.generate(\"abc\"::length).sum());";
    // The optimizer inlines this adapter into the list's loop.
    let inlined =
        "new java.util.ArrayList<>(java.util.List.of(\"a\", \"b\")).forEach(String::length);";
    for opt in [OptConfig::all_enabled(), OptConfig::disabled()] {
        for (class, statement) in [("Bound", bound), ("Inlined", inlined)] {
            assert!(
                matches!(
                    build(class, statement, opt.clone(), Default::default()),
                    Ok(Ok(_))
                ),
                "{class}: the true build compiles"
            );
            let message = build(class, statement, opt.clone(), no_head_poll)
                .expect_err("a build whose adapters begin with no poll fails the compile");
            assert!(
                message.contains("an adapter a program created")
                    && message.ends_with("does not begin with a poll"),
                "{class}: {message}"
            );
        }
    }
    let message = build("Inlined", inlined, OptConfig::all_enabled(), no_entry_poll)
        .expect_err("a build whose entries have no poll fails the compile");
    assert!(
        message.contains("enters program code `Inlined.main`")
            && message.ends_with("from the library with no poll on the way"),
        "{message}"
    );
}

/// A loop proven to end has no poll inside, so a signal that arrives in it is seen after it.
#[test]
fn a_signal_waits_for_a_loop_that_ends() {
    let fixture = ModalFixture::new("SignalLoops");
    std::thread::scope(|scope| {
        let fixture = &fixture;
        let runs = [
            "endsUpToMaximum",
            "endsDownToMinimum",
            "endsByStride",
            "endsNotEqual",
            "endsAtParameter",
            "endsDividingByConstant",
            "endsFilteringByRemainder",
        ]
        .map(|mode| {
            scope.spawn(move || {
                let steps = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
                let mut jvm = signalled_process(fixture.command(None, mode, &[]), &steps, mode);
                // The JVM may stop in the middle of the loop.
                jvm.stdout = String::from_utf8_lossy(&jvm.stdout)
                    .replace("hook inside the loop", "hook")
                    .into_bytes();
                for how in fixture.compiled(false) {
                    let what = fixture.what(how, mode);
                    let cmd = fixture.command(Some(how), mode, &[]);
                    let (stdout, mut actual) = test_program::signalled_output(
                        &cmd,
                        &what,
                        |output, input, stop, signal| {
                            follow_steps(output, input, signal, stop, &steps)
                        },
                    );
                    actual.stdout = stdout;
                    assert_same_output(&what, &actual, &jvm);
                }
            })
        });
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A fixture built once, run under several environments on OpenJDK and as an optimized native
/// binary.
struct Launched {
    class_name: &'static str,
    classes: TempDir,
    exe: PathBuf,
    _exe_dir: TempDir,
}

impl Launched {
    fn new(class_name: &'static str) -> Self {
        let classes = TempDir::new().expect("a scratch folder");
        compile_java_stages(
            &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
            classes.path(),
        );
        let mut binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
        let mut paths = Vec::new();
        collect_files_with_ext(classes.path(), "class", &mut paths);
        paths.sort();
        for path in &paths {
            binaries.push(fs::read(path).expect("a class file reads"));
        }
        let exe_dir = TempDir::new().expect("a scratch folder");
        let exe = exe_dir.path().join(class_name);
        compile_program_to_executable_with_opts(
            &binaries,
            class_name,
            runtime_staticlib(),
            &exe,
            OptConfig::all_enabled(),
        )
        .unwrap_or_else(|e| panic!("{class_name} compilation failed: {e}"));
        Launched {
            class_name,
            classes,
            exe,
            _exe_dir: exe_dir,
        }
    }

    fn jvm(&self, env: &[(&str, &str)]) -> std::process::Output {
        oracle::java()
            .arg("-cp")
            .arg(self.classes.path())
            .arg(self.class_name)
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .output()
            .expect("java runs")
    }

    fn native(&self, env: &[(&str, &str)]) -> std::process::Output {
        Command::new(&self.exe)
            .envs(env.iter().copied())
            .test_output(self.class_name)
    }

    /// Compares a run with the JVM's, for options the JVM refuses and this runtime refuses with a
    /// line of its own after the JVM's message. That line must name the flag that skips the
    /// option; the rest of the output must equal the JVM's.
    fn assert_parity_with_hint(&self, env: &[(&str, &str)]) {
        let native = self.native(env);
        let (stderr, hint) = split_hint(&native);
        assert!(
            hint.starts_with("brolgac: ") && hint.contains("-XX:+IgnoreUnrecognizedVMOptions"),
            "{env:?}: the last line is {hint:?}"
        );
        let stripped = std::process::Output {
            stderr: stderr.into_bytes(),
            ..native
        };
        assert_same_output(
            &format!("{} under {env:?}", self.class_name),
            &stripped,
            &self.jvm(env),
        );
    }

    /// [`Self::jvm`] with `dir` as the working directory.
    fn jvm_in(&self, dir: &Path, env: &[(&str, &str)]) -> std::process::Output {
        oracle::java()
            .arg("-cp")
            .arg(self.classes.path())
            .arg(self.class_name)
            .current_dir(dir)
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .output()
            .expect("java runs")
    }

    /// [`Self::native`] with `dir` as the working directory.
    fn native_in(&self, dir: &Path, env: &[(&str, &str)]) -> std::process::Output {
        Command::new(&self.exe)
            .current_dir(dir)
            .envs(env.iter().copied())
            .test_output(self.class_name)
    }

    fn assert_parity(&self, env: &[(&str, &str)]) {
        assert_same_output(
            &format!("{} under {env:?}", self.class_name),
            &self.native(env),
            &self.jvm(env),
        );
    }
}

const TOOL_OPTIONS: &str = "JAVA_TOOL_OPTIONS";

/// The standard error of `out` without its last line, and that line.
fn split_hint(out: &std::process::Output) -> (String, String) {
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let body = stderr
        .strip_suffix('\n')
        .expect("stderr ends with a newline");
    let at = body.rfind('\n').map_or(0, |at| at + 1);
    (stderr[..at].to_owned(), body[at..].to_owned())
}

/// `out` without the lines this runtime adds for each option it skips, which the JVM does not
/// print, and those lines.
fn without_skip_lines(out: &std::process::Output) -> (std::process::Output, Vec<String>) {
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let (skips, kept): (Vec<&str>, Vec<&str>) = stderr
        .lines()
        .partition(|line| line.starts_with("brolgac: skipped JAVA_TOOL_OPTIONS option: "));
    let mut kept = kept.join("\n");
    if !kept.is_empty() {
        kept.push('\n');
    }
    (
        std::process::Output {
            status: out.status,
            stdout: out.stdout.clone(),
            stderr: kept.into_bytes(),
        },
        skips.iter().map(|line| (*line).to_owned()).collect(),
    )
}

#[test]
fn java_tool_options_set_system_properties_as_on_openjdk() {
    // Definitions, quoting, a later definition winning, the empty name, and the properties the
    // JVM keeps against `-D`. Every mode runs this one.
    let options = "-Dx=1 -Dx=2 -Dy='a b' \"-D\"z -Dw= -D'p q'=a=b -D=v -Duser.name=zed \
                   -Djava.version=ZZ -Djava.specification.version=ZZ -Djava.vm.name=ZZ \
                   -Djava.vendor=ZZ -Djava.class.version=ZZ -Dnative.encoding=ZZ";
    assert_fixture_parity_all_modes("JavaToolOptions", &[(TOOL_OPTIONS, options)]);
}

#[test]
fn java_tool_options_reach_the_platform_properties_programs_read() {
    let options = "-Duser.timezone=Asia/Tokyo -Dfile.encoding=ISO-8859-1 -Duser.language=de \
                   -Duser.country=DE -Djava.io.tmpdir=/var/tmp -Duser.dir=/usr";
    assert_fixture_parity_all_modes("JavaToolOptions", &[(TOOL_OPTIONS, options)]);
}

#[test]
fn java_tool_options_set_the_heap_and_stack_limits_as_on_openjdk() {
    for options in [
        "-Xmx64m",
        "-Xmx2G -Xss2m",
        "-Xmx1t",
        "-Xmx64m -Xmx128m -Xss0 -Dx=1",
    ] {
        assert_fixture_parity_all_modes("JavaToolOptions", &[(TOOL_OPTIONS, options)]);
    }
}

#[test]
fn an_empty_java_tool_options_only_prints_the_pickup_line() {
    let launched = Launched::new("JavaToolOptions");
    for options in ["", "   ", "-Dx=1 "] {
        launched.assert_parity(&[(TOOL_OPTIONS, options)]);
    }
    let out = launched.native(&[(TOOL_OPTIONS, "")]);
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "Picked up JAVA_TOOL_OPTIONS: \n"
    );
}

#[test]
fn java_tool_options_that_cannot_be_used_end_the_program_as_on_openjdk() {
    let launched = Launched::new("JavaToolOptions");
    for options in [
        "-Dx='open",
        "-Dx=\"open'",
        "-Xmx",
        "-Xmx0",
        "-Xmx64x",
        "-Xmx1.5g",
        "-Xss",
        "-Xssfast",
        "-Dx=1 -Xmx-1",
        "-XX:IgnoreUnrecognizedVMOptions",
        "-XX:IgnoreUnrecognizedVMOptions=1",
        "-XX:+IgnoreUnrecognizedVMOptions=1",
        "-XX:-IgnoreUnrecognizedVMOptions=1",
        "-XX:+IgnoreUnrecognizedVMOptions -Xmx0",
        "-XX:+IgnoreUnrecognizedVMOptions -XX:MaxHeapSize",
        "-XX:+IgnoreUnrecognizedVMOptions -Xss",
        "-XX:+IgnoreUnrecognizedVMOptions -XX:ThreadStackSize=abc",
        "-Xmx0 -XX:+Bogus",
    ] {
        launched.assert_parity(&[(TOOL_OPTIONS, options)]);
    }
}

/// An option the runtime does not handle ends the program in the JVM's words for that form, and
/// one more line names the flag that starts it anyway. The JVM reports the first such option.
#[test]
fn an_unknown_java_tool_option_stops_the_program_as_on_openjdk() {
    let launched = Launched::new("JavaToolOptions");
    for options in [
        "-XX:+Bogus",
        "-XX:-Bogus",
        "-XX:Bogus",
        "-XX:Bogus=3",
        "-XX:BogusSize=3",
        "-XX:+Bogus=3",
        "-XX:",
        "-XX:+",
        "-XX:=3",
        "-Xbogus",
        "-X",
        "-bogus",
        "--bogus",
        "--bogus=3",
        "-",
        "plain",
        "-Dx y=1",
        "''",
        "-Dx=1 -XX:+Bogus -Xbogus",
        "-XX:-IgnoreUnrecognizedVMOptions -XX:+Bogus",
        "-XX:+IgnoreUnrecognizedVMOptions -XX:-IgnoreUnrecognizedVMOptions -Xbogus",
        "-XX:+Bogus -Xmx0",
    ] {
        launched.assert_parity_with_hint(&[(TOOL_OPTIONS, options)]);
    }
}

/// The JVM knows these, so it starts. This runtime does not handle them, and "no list of options
/// that pass silently" means it stops, with the message it gives an unknown option.
#[test]
fn a_jvm_option_the_runtime_lacks_is_refused_until_the_flag_skips_it() {
    let launched = Launched::new("JavaToolOptions");
    for (option, message) in [
        ("-XX:+UseG1GC", "Unrecognized VM option 'UseG1GC'"),
        ("-Xms8m", "Unrecognized option: -Xms8m"),
        ("-ea", "Unrecognized option: -ea"),
    ] {
        let jvm = launched.jvm(&[(TOOL_OPTIONS, option)]);
        assert_eq!(jvm.status.code(), Some(0), "{option}: the JVM starts");
        let out = launched.native(&[(TOOL_OPTIONS, option)]);
        assert_eq!(out.status.code(), Some(1), "{option}: {out:?}");
        assert!(out.stdout.is_empty(), "{option}: {out:?}");
        let (stderr, hint) = split_hint(&out);
        assert_eq!(
            stderr,
            format!(
                "Picked up JAVA_TOOL_OPTIONS: {option}\n{message}\n\
                 Error: Could not create the Java Virtual Machine.\n\
                 Error: A fatal exception has occurred. Program will exit.\n"
            )
        );
        assert!(hint.contains("-XX:+IgnoreUnrecognizedVMOptions"), "{hint}");
    }
}

/// With the flag, in any position and in the JVM's last-setting-wins order, the options the
/// runtime does not handle are skipped, each named on a line of its own. Nothing else differs
/// from the JVM.
#[test]
fn the_ignore_flag_skips_each_unknown_option_and_names_it() {
    let launched = Launched::new("JavaToolOptions");
    let flag = "-XX:+IgnoreUnrecognizedVMOptions";
    for (options, skipped) in [
        (
            format!("{flag} -XX:+Bogus -XX:BogusSize=3 -Xbogus --bogus -bogus"),
            vec![
                "-XX:+Bogus",
                "-XX:BogusSize=3",
                "-Xbogus",
                "--bogus",
                "-bogus",
            ],
        ),
        (
            format!("-XX:+Bogus -Dx=1 {flag} -Xbogus"),
            vec!["-XX:+Bogus", "-Xbogus"],
        ),
        (format!("-Xbogus -Xmx64m {flag}"), vec!["-Xbogus"]),
        (
            format!("-XX:-IgnoreUnrecognizedVMOptions {flag} -XX:+UseG1GC -Xms8m -ea"),
            vec!["-XX:+UseG1GC", "-Xms8m", "-ea"],
        ),
        (format!("{flag} word -"), vec!["word", "-"]),
        (format!("{flag} -Dx=1"), vec![]),
    ] {
        let native = launched.native(&[(TOOL_OPTIONS, &options)]);
        let jvm = launched.jvm(&[(TOOL_OPTIONS, &options)]);
        let (stripped, lines) = without_skip_lines(&native);
        assert_same_output(&options, &stripped, &jvm);
        let expected: Vec<String> = skipped
            .iter()
            .map(|option| format!("brolgac: skipped JAVA_TOOL_OPTIONS option: {option}"))
            .collect();
        assert_eq!(lines, expected, "{options}");
    }
}

/// The flag does not skip a limit this runtime cannot honour. The JVM starts for each of these,
/// because it honours the flags or skips the spelling, and skipping one here would remove a
/// deployer's limit.
#[test]
fn the_ignore_flag_does_not_skip_a_limit_the_runtime_cannot_honour() {
    let launched = Launched::new("JavaToolOptions");
    let flag = "-XX:+IgnoreUnrecognizedVMOptions";
    for option in ["-xmx64m", "-XMX64m", "-xss512k"] {
        let options = format!("{flag} {option}");
        let out = launched.native(&[(TOOL_OPTIONS, &options)]);
        assert_eq!(out.status.code(), Some(1), "{options}: {out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            format!(
                "Picked up JAVA_TOOL_OPTIONS: {options}\nUnrecognized option: {option}\n\
                 Error: Could not create the Java Virtual Machine.\n\
                 Error: A fatal exception has occurred. Program will exit.\n"
            ),
            "no hint, because the flag would not help"
        );
    }
    for option in [
        "-XX:MaxRAMPercentage=10",
        "-XX:MaxRAM=1g",
        "-XX:MinRAMPercentage=50",
    ] {
        for options in [format!("{flag} {option}"), format!("{option} {flag}")] {
            let out = launched.native(&[(TOOL_OPTIONS, &options)]);
            assert_eq!(out.status.code(), Some(1), "{options}: {out:?}");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains(&format!("does not support {option}")),
                "{options}: {stderr}"
            );
        }
    }
}

#[test]
fn the_limit_variables_win_over_java_tool_options() {
    let launched = Launched::new("JavaToolOptions");
    let out = launched.native(&[(TOOL_OPTIONS, "-Xmx64m"), ("BROLGA_MAX_HEAP", "32m")]);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("maxMemory = 33554432\n"),
        "{out:?}"
    );
    let out = launched.native(&[(TOOL_OPTIONS, "-Xmx64m")]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("maxMemory = 67108864\n"));
}

#[test]
fn the_other_java_option_variables_are_not_read() {
    let launched = Launched::new("JavaToolOptions");
    let env = [
        ("JDK_JAVA_OPTIONS", "-Dx=jdk"),
        ("_JAVA_OPTIONS", "-Dx=underscore"),
        ("JAVA_OPTS", "-Dx=opts"),
    ];
    let out = launched.native(&env);
    assert!(out.stderr.is_empty(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("x = <null>"));
}

/// Heap limits in the spellings the JVM accepts, and the ones it refuses.
#[test]
fn java_tool_options_take_the_jvms_other_spellings_of_a_limit() {
    let launched = Launched::new("JavaToolOptions");
    for options in [
        "-Xmx0x4000000",
        "-Xmx0X40M",
        "-XX:MaxHeapSize=64m",
        "-XX:MaxHeapSize=0x4000000",
        "-Xmx64m -XX:MaxHeapSize=128m",
        "-XX:MaxHeapSize=128m -Xmx64m",
        "-XX:ThreadStackSize=512",
        "-XX:ThreadStackSize=0",
        // Refused by the JVM, and so here.
        "-XX:MaxHeapSize=",
        "-XX:MaxHeapSize=abc",
        "-XX:MaxHeapSize=0",
        "-XX:MaxHeapSize",
        "-XX:ThreadStackSize=abc",
        "-xmx64m",
        "-XMX64m",
        "-xss512k",
    ] {
        launched.assert_parity(&[(TOOL_OPTIONS, options)]);
    }
}

/// A flag that would limit the heap from the machine's memory cannot be honoured, and a program
/// that dropped it would run with no limit, so it ends naming the flag.
#[test]
fn java_tool_options_refuse_a_heap_limit_they_cannot_apply() {
    let launched = Launched::new("JavaToolOptions");
    for option in [
        "-XX:MaxRAMPercentage=10",
        "-XX:MaxRAM=1g",
        "-XX:MinRAMPercentage=50",
    ] {
        let out = launched.native(&[(TOOL_OPTIONS, option)]);
        assert_eq!(out.status.code(), Some(1), "{option}: {out:?}");
        assert!(out.stdout.is_empty(), "{option}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(&format!("does not support {option}")) && stderr.contains("-Xmx"),
            "{option}: {stderr}"
        );
    }
}

/// The compiled limit stands for the JVM's command line, which wins over the variable in both
/// directions.
#[test]
fn the_compiled_heap_limit_wins_over_java_tool_options_as_the_command_line_does() {
    let classes = TempDir::new().expect("a scratch folder");
    compile_java_stages(
        &[vec![fixtures_dir().join("JavaToolOptions.java")]],
        classes.path(),
    );
    for (compiled, tool) in [(64 << 20, "-Xmx128m"), (128 << 20, "-Xmx64m")] {
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: Some(compiled),
                stack_size: None,
            },
            ..Default::default()
        };
        assert_class_dir_parity_in(
            classes.path(),
            "JavaToolOptions",
            &[Invocation {
                env: &[(TOOL_OPTIONS, tool)],
                ..Default::default()
            }],
            settings,
            None,
            IrText::Drop,
        );
    }
}

/// The same order for the stack: the variable, then the compiled size, then the tool options.
#[test]
fn the_compiled_stack_size_wins_over_java_tool_options() {
    let (_classes, binaries) = javac_with_stdlib(&[fixture("RecursionDepth.java")]);
    let exe_dir = TempDir::new().expect("a scratch folder");
    let build = |name: &str, stack_size: Option<usize>| {
        let exe = exe_dir.path().join(name);
        let settings = ProgramSettings {
            limits: Limits {
                max_heap: None,
                stack_size,
            },
            ..Default::default()
        };
        compile_program_to_executable_with_options(
            &binaries,
            "RecursionDepth",
            runtime_staticlib(),
            &exe,
            OptConfig::all_enabled(),
            settings,
        )
        .expect("brolgac compilation failed");
        exe
    };
    let small = build("small", Some(512 << 10));
    let large = build("large", Some(16 << 20));
    let unset = build("unset", None);
    let depth = |exe: &Path, env: &[(&str, &str)]| {
        let out = Command::new(exe)
            .env_remove("BROLGA_STACK_SIZE")
            .envs(env.iter().copied())
            .test_output("RecursionDepth");
        String::from_utf8_lossy(&out.stdout).trim().to_owned()
    };
    assert_eq!(depth(&small, &[(TOOL_OPTIONS, "-Xss16m")]), "shallow");
    assert_eq!(depth(&large, &[(TOOL_OPTIONS, "-Xss512k")]), "deep");
    assert_eq!(depth(&unset, &[(TOOL_OPTIONS, "-Xss16m")]), "deep");
    assert_eq!(
        depth(&unset, &[(TOOL_OPTIONS, "-XX:ThreadStackSize=16384")]),
        "deep"
    );
    assert_eq!(depth(&unset, &[(TOOL_OPTIONS, "-Xss512k")]), "shallow");
    assert_eq!(
        depth(
            &small,
            &[(TOOL_OPTIONS, "-Xss512k"), ("BROLGA_STACK_SIZE", "16m")]
        ),
        "deep"
    );
}

/// A relative path in `java.nio.file` resolves against `-Duser.dir` in every call, so no program
/// can see one call use another folder than the next. `java.io` opens against the working
/// directory, as on the JVM.
#[test]
fn nio_paths_follow_a_user_dir_option_in_every_call_as_on_openjdk() {
    let launched = Launched::new("UserDirNio");
    let run = |native: bool| {
        let base = TempDir::new().expect("a scratch folder");
        let work = TempDir::new().expect("a scratch folder");
        fs::write(work.path().join("outside.txt"), "outside").expect("the file is written");
        let option = format!("-Duser.dir={}", base.path().display());
        let env = [(TOOL_OPTIONS, option.as_str()), ("MODE", "nio")];
        let out = if native {
            launched.native_in(work.path(), &env)
        } else {
            launched.jvm_in(work.path(), &env)
        };
        let created: Vec<bool> = ["out/logs", "io.txt"]
            .iter()
            .map(|name| base.path().join(name).exists())
            .collect();
        // The folder's name differs between the runs, and the `Picked up` line shows it.
        let named = base.path().display().to_string();
        let without = |bytes: &[u8]| {
            String::from_utf8_lossy(bytes)
                .replace(&named, "<base>")
                .into_bytes()
        };
        let out = std::process::Output {
            stdout: without(&out.stdout),
            stderr: without(&out.stderr),
            ..out
        };
        (out, created)
    };
    let (jvm, jvm_created) = run(false);
    let (native, native_created) = run(true);
    assert_same_output("UserDirNio nio", &native, &jvm);
    assert_eq!(
        native_created, jvm_created,
        "what each run left in the folder"
    );
    assert!(String::from_utf8_lossy(&native.stdout).contains("read back: nio"));
}

/// `Files.createDirectories` makes a missing `-Duser.dir` folder along with what is below it.
#[test]
fn create_directories_makes_a_missing_user_dir_folder_as_on_openjdk() {
    let launched = Launched::new("UserDirNio");
    let run = |native: bool| {
        let base = TempDir::new().expect("a scratch folder");
        let work = TempDir::new().expect("a scratch folder");
        let missing = base.path().join("none");
        let option = format!("-Duser.dir={}", missing.display());
        let env = [(TOOL_OPTIONS, option.as_str()), ("MODE", "missing")];
        let out = if native {
            launched.native_in(work.path(), &env)
        } else {
            launched.jvm_in(work.path(), &env)
        };
        let named = missing.display().to_string();
        let without = |bytes: &[u8]| {
            String::from_utf8_lossy(bytes)
                .replace(&named, "<base>")
                .into_bytes()
        };
        let out = std::process::Output {
            stdout: without(&out.stdout),
            stderr: without(&out.stderr),
            ..out
        };
        (out, missing.join("a/b").is_dir())
    };
    let (jvm, jvm_made) = run(false);
    let (native, native_made) = run(true);
    assert_same_output("UserDirNio missing", &native, &jvm);
    assert_eq!(native_made, jvm_made, "what each run left");
}

/// A relative `-Duser.dir` gives `File.getCanonicalPath` the path as written, where it used to
/// throw an unchecked exception.
#[test]
fn a_relative_user_dir_gives_a_canonical_path_as_on_openjdk() {
    let launched = Launched::new("UserDirNio");
    let work = TempDir::new().expect("a scratch folder");
    let env = [(TOOL_OPTIONS, "-Duser.dir=rel"), ("MODE", "canonical")];
    assert_same_output(
        "UserDirNio canonical",
        &launched.native_in(work.path(), &env),
        &launched.jvm_in(work.path(), &env),
    );
}

/// `file.encoding` and `stdin.encoding` name a charset in any case, and a value outside ASCII
/// names none.
#[test]
fn a_system_property_selects_a_charset_by_any_case_of_its_name() {
    let launched = Launched::new("CharsetProperties");
    for name in [
        "ISO-8859-1",
        "LATIN1",
        "l1",
        "\u{130}SO-8859-1",
        "I\u{17f}O-8859-1",
        "nosuch",
        "COMPAT",
        "compat",
        "Compat",
    ] {
        let options = format!("-Dfile.encoding={name} -Dstdin.encoding={name}");
        launched.assert_parity(&[(TOOL_OPTIONS, options.as_str()), ("LC_ALL", "C.UTF-8")]);
    }
}

/// The default charset, the temporary folder and the date `Properties.store` writes are the ones
/// the program started with.
#[test]
fn the_startup_charset_and_temporary_folder_ignore_later_property_changes() {
    let launched = Launched::new("StartupProperties");
    let tmp = TempDir::new().expect("a scratch folder");
    let tmp_option = format!("-Djava.io.tmpdir={}", tmp.path().display());
    for options in [
        format!("-Dfile.encoding=ISO-8859-1 {tmp_option}"),
        format!("-Dfile.encoding=utf8 {tmp_option}"),
        format!("-Dfile.encoding=Bogus {tmp_option}"),
        format!("'-Djava.properties.date=one day' {tmp_option}"),
        format!("-Djava.properties.date= {tmp_option}"),
        tmp_option.clone(),
    ] {
        launched.assert_parity(&[(TOOL_OPTIONS, options.as_str())]);
    }
    // COMPAT names the native encoding, which `LC_ALL=C` makes ASCII.
    let compat = format!("-Dfile.encoding=COMPAT {tmp_option}");
    launched.assert_parity(&[(TOOL_OPTIONS, compat.as_str()), ("LC_ALL", "C")]);
    assert_eq!(
        fs::read_dir(tmp.path()).expect("the folder reads").count(),
        0,
        "the program removed its temporary files"
    );
}

/// Case mapping that follows the default locale follows a `-Duser.language` option.
#[test]
fn a_user_language_option_selects_the_case_mapping_rules_as_on_openjdk() {
    for language in ["tr", "az", "lt", "en"] {
        let option = format!("-Duser.language={language}");
        assert_fixture_parity_all_modes("LocaleCaseMapping", &[(TOOL_OPTIONS, option.as_str())]);
    }
}

/// The open-window fixture with `open_window.c` loaded, which puts a signal inside its open.
struct OpenWindow {
    fixture: ModalFixture,
    work: TempDir,
    shim: PathBuf,
    fifo: PathBuf,
}

impl OpenWindow {
    fn new() -> Self {
        Self::on(Waits::Host)
    }

    fn on(waits: Waits) -> Self {
        let work = TempDir::new().expect("scratch dir");
        let shim = build_library(work.path(), "open_window", include_str!("open_window.c"));
        let fifo = work.path().join("fifo");
        let path = std::ffi::CString::new(fifo.to_str().expect("a UTF-8 path"))
            .expect("a path holds no NUL");
        // SAFETY: `path` is a C string.
        let made = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
        assert_eq!(made, 0, "mkfifo: {}", std::io::Error::last_os_error());
        Self {
            fixture: ModalFixture::on("OpenWindow", waits),
            work,
            shim,
            fifo,
        }
    }

    /// [`Self::run`] of a compiled program, with `signal_setup` changing the signals it starts
    /// with.
    fn run_from(
        &self,
        how: Compiled<'_>,
        path: &Path,
        signal_setup: &[&str],
        env: &[(&str, &str)],
        steps: &[Step],
    ) -> std::process::Output {
        let what = format!("{} {env:?}", self.fixture.what(how, ""));
        let mut cmd = self
            .fixture
            .command_with(&self.shim, Some(how), "", signal_setup);
        cmd.env("OPEN_WINDOW_PATH", path).envs(env.iter().copied());
        let (stdout, mut output) =
            test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                follow_steps(output, input, signal, stop, steps)
            });
        output.stdout = stdout;
        output
    }

    /// Runs the program `how`, or on the JVM, with the shim and `env`.
    fn run(
        &self,
        how: Option<Compiled<'_>>,
        path: &Path,
        env: &[(&str, &str)],
        steps: &[Step],
    ) -> std::process::Output {
        let what = how.map_or_else(
            || "OpenWindow on the JVM".to_owned(),
            |how| format!("{} {env:?}", self.fixture.what(how, "")),
        );
        let mut cmd = self.fixture.command_with(&self.shim, how, "", &[]);
        cmd.env("OPEN_WINDOW_PATH", path).envs(env.iter().copied());
        if how.is_none() {
            return signalled_process(cmd, steps, &what);
        }
        let (stdout, mut output) =
            test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                follow_steps(output, input, signal, stop, steps)
            });
        output.stdout = stdout;
        output
    }
}

/// The lines of a run's standard output, in order of their text.
fn sorted_lines(output: &std::process::Output) -> Vec<String> {
    let text = String::from_utf8_lossy(&output.stdout);
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    lines.sort_unstable();
    lines
}

/// What `open_window.c` records.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Seen {
    CreateOk,
    CreateRefused,
    ArmOk,
    ArmRefused,
    StopOk,
    StopRefused,
    Periodic,
    Signal,
    Enter,
    Retry,
    Stat,
    StatInterrupted,
    AfterStat,
    Marker,
    Rang,
}

/// A run's events, each with the signal it concerns or 0, and the run with the shim's lines
/// taken out of its standard error.
struct Log {
    events: Vec<(Seen, i32)>,
    output: std::process::Output,
}

impl Log {
    fn read(mut output: std::process::Output) -> Self {
        let text = String::from_utf8_lossy(&output.stderr).into_owned();
        let mut events = Vec::new();
        let mut rest = String::new();
        for line in text.lines() {
            let Some(event) = line.strip_prefix("shim: ") else {
                rest.push_str(line);
                rest.push('\n');
                continue;
            };
            let (name, signal) = event.rsplit_once(' ').expect("a name and a signal");
            let seen = match name {
                "create-ok" => Seen::CreateOk,
                "create-refused" => Seen::CreateRefused,
                "arm-ok" => Seen::ArmOk,
                "arm-refused" => Seen::ArmRefused,
                "stop-ok" => Seen::StopOk,
                "stop-refused" => Seen::StopRefused,
                "periodic" => Seen::Periodic,
                "signal" => Seen::Signal,
                "enter" => Seen::Enter,
                "retry" => Seen::Retry,
                "stat" => Seen::Stat,
                "stat-interrupted" => Seen::StatInterrupted,
                "after-stat" => Seen::AfterStat,
                "marker" => Seen::Marker,
                "rang" => Seen::Rang,
                // `unexpected`, a call the system itself refused, ends here too.
                _ => panic!("the shim failed: {text}"),
            };
            events.push((seen, signal.parse().expect("a signal number")));
        }
        output.stderr = rest.into_bytes();
        Self { events, output }
    }

    fn count(&self, seen: Seen) -> usize {
        self.events.iter().filter(|event| event.0 == seen).count()
    }

    /// Asserts that a tick the runtime armed is stopped, or its stop tried, before the program
    /// goes on to another attempt, looks at the file, or runs a hook. A refused arm leaves none
    /// to stop, because a one-shot that has fired is spent.
    fn assert_stopped_before_going_on(&self, what: &str) {
        let mut owed = false;
        for &(seen, _) in &self.events {
            match seen {
                Seen::ArmOk => owed = true,
                Seen::ArmRefused | Seen::StopOk | Seen::StopRefused => owed = false,
                Seen::Retry | Seen::Stat | Seen::StatInterrupted | Seen::Marker => {
                    assert!(
                        !owed,
                        "{what}: {seen:?} came before the stop in {:?}",
                        self.events
                    );
                }
                _ => {}
            }
        }
    }

    /// Asserts that `order` happened in that order, with anything between.
    fn assert_order(&self, order: &[(Seen, i32)], what: &str) {
        let mut events = self.events.iter();
        for wanted in order {
            assert!(
                events.any(|event| event == wanted),
                "{what}: no {wanted:?} in its place in {:?}",
                self.events
            );
        }
    }
}

/// A signal that lands after the runtime's last look and before the `open` of a FIFO ends the
/// wait with no second signal, in every build and under `--run`, as on the JVM. An open that
/// fails as the signal lands reports its own error, whatever stopping the timer leaves behind.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn a_signal_just_before_an_open_ends_its_wait() {
    let program = OpenWindow::new();
    let steps = [Step::Await("ready")];
    for signal in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
        let number = signal.to_string();
        let env = [
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", "window"),
            ("OPEN_WINDOW_LOG", "1"),
        ];
        let jvm = Log::read(program.run(None, &program.fifo, &env, &steps));
        for how in program.fixture.compiled(true) {
            let what = format!("{} signal {signal}", program.fixture.what(how, "window"));
            let run = Log::read(program.run(Some(how), &program.fifo, &env, &steps));
            assert_same_output(&what, &run.output, &jvm.output);
            run.assert_order(
                &[
                    (Seen::Signal, signal),
                    (Seen::ArmOk, signal),
                    (Seen::Enter, 0),
                    (Seen::Marker, 0),
                ],
                &what,
            );
            run.assert_stopped_before_going_on(&what);
            assert_eq!(run.count(Seen::Signal), 1, "{what}");
            assert_eq!(run.count(Seen::Periodic), 0, "{what}");
        }
    }

    // The JVM gives the message for a name that does not exist, and the status of a run that a
    // signal stops.
    let missing = program.work.path().join("missing");
    let jvm = program.run(None, &missing, &[], &steps);
    let term = libc::SIGTERM;
    let number = term.to_string();
    let stopped_jvm = program.run(
        None,
        &program.fifo,
        &[
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", "blocked"),
        ],
        &steps,
    );
    for (refuse, stopped) in [("", Seen::StopOk), ("stop", Seen::StopRefused)] {
        let env = [
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", "enoent"),
            ("OPEN_WINDOW_REFUSE", refuse),
            ("OPEN_WINDOW_LOG", "1"),
        ];
        for how in program.fixture.compiled(true) {
            let what = format!("{} {refuse}", program.fixture.what(how, "enoent"));
            let run = Log::read(program.run(Some(how), &missing, &env, &steps));
            assert_eq!(sorted_lines(&run.output), sorted_lines(&jvm), "{what}");
            assert_eq!(
                run.output.status.code(),
                stopped_jvm.status.code(),
                "{what}"
            );
            assert_eq!(
                String::from_utf8_lossy(&run.output.stderr),
                String::from_utf8_lossy(&jvm.stderr),
                "{what}"
            );
            run.assert_stopped_before_going_on(&what);
            assert_eq!(run.count(Seen::Periodic), 0, "{what}");
            run.assert_order(
                &[(Seen::ArmOk, term), (stopped, term), (Seen::Marker, 0)],
                &what,
            );
            assert_eq!(run.count(stopped), 1, "{what}");
        }
    }
}

/// An open that no signal reaches makes no timer call, under `--run` too, where the runtime is
/// reset around the program.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn an_open_no_signal_reaches_makes_no_timer_call() {
    let program = OpenWindow::new();
    let regular = program.work.path().join("regular");
    fs::write(&regular, b"A").expect("write the file");
    let steps = [Step::Await("ready")];
    let jvm = program.run(None, &regular, &[], &steps);
    let env = [("OPEN_WINDOW_REFUSE", "arm,stop"), ("OPEN_WINDOW_LOG", "1")];
    for how in program.fixture.compiled(true) {
        let what = program.fixture.what(how, "no signal");
        let run = Log::read(program.run(Some(how), &regular, &env, &steps));
        assert_same_output(&what, &run.output, &jvm);
        assert_eq!(run.count(Seen::Marker), 1, "{what}");
        // The three timers show that the shim is in place.
        assert_eq!(run.count(Seen::CreateOk), 3, "{what}");
        for set in [
            Seen::ArmOk,
            Seen::ArmRefused,
            Seen::StopOk,
            Seen::StopRefused,
        ] {
            assert_eq!(run.count(set), 0, "{what}");
        }
    }
}

/// One way the system refuses a timer call, and what must happen then.
struct Refusal {
    /// The shim's mode, which says when the signals come.
    mode: &'static str,
    /// The calls the shim refuses.
    refused: &'static str,
    /// Events that must come in this order.
    order: Vec<(Seen, i32)>,
    /// How many signals the shim sends.
    signals: usize,
}

/// A refused timer call ends nothing. Where it leaves the window open, a second signal ends the
/// wait, and a signal that finds the open waiting ends it at once.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn a_refused_timer_call_ends_nothing() {
    let program = OpenWindow::new();
    let steps = [Step::Await("ready")];
    let term = libc::SIGTERM;
    let number = term.to_string();
    let jvm = program.run(
        None,
        &program.fifo,
        &[
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", "blocked"),
        ],
        &steps,
    );
    let signal = (Seen::Signal, term);
    let enter = (Seen::Enter, 0);
    let marker = (Seen::Marker, 0);
    let refusal = |mode, refused, order: &[(Seen, i32)], signals| Refusal {
        mode,
        refused,
        order: order.to_vec(),
        signals,
    };
    let armed = (Seen::ArmOk, term);
    let not_armed = (Seen::ArmRefused, term);
    let cases = [
        refusal(
            "blocked",
            "create",
            &[(Seen::CreateRefused, term), enter, signal, marker],
            1,
        ),
        refusal("blocked", "arm", &[enter, signal, not_armed, marker], 1),
        refusal(
            "rescue",
            "arm",
            &[signal, not_armed, enter, signal, marker],
            2,
        ),
        refusal(
            "rearm",
            "rearm",
            &[signal, armed, not_armed, enter, signal, marker],
            2,
        ),
        refusal(
            "blocked",
            "stop",
            &[enter, signal, armed, (Seen::StopRefused, term), marker],
            1,
        ),
    ];
    for Refusal {
        mode,
        refused: refuse,
        order,
        signals,
    } in cases
    {
        let env = [
            ("OPEN_WINDOW_SIGNAL", number.as_str()),
            ("OPEN_WINDOW_MODE", mode),
            ("OPEN_WINDOW_REFUSE", refuse),
            ("OPEN_WINDOW_LOG", "1"),
        ];
        for how in program.fixture.compiled(true) {
            let what = format!("{} {refuse}", program.fixture.what(how, mode));
            let run = Log::read(program.run(Some(how), &program.fifo, &env, &steps));
            assert_same_output(&what, &run.output, &jvm);
            run.assert_order(&order, &what);
            run.assert_stopped_before_going_on(&what);
            assert_eq!(run.count(Seen::Signal), signals, "{what}");
            assert_eq!(run.count(Seen::Periodic), 0, "{what}");
            if refuse == "create" {
                assert_eq!(run.count(Seen::ArmOk), 0, "{what}");
                assert_eq!(run.count(Seen::ArmRefused), 0, "{what}");
            }
        }
    }
}

/// A signal that interrupts the look at the file, once the shutdown has begun, does not take
/// the ready hook's turn away: the look is made again before the FIFO is opened.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn an_interrupted_look_at_a_file_leaves_the_hooks_their_turn() {
    let program = OpenWindow::new();
    let steps = [Step::Await("ready")];
    let term = libc::SIGTERM;
    let number = term.to_string();
    let env = |mode: &'static str| {
        [
            ("OPEN_WINDOW_SIGNAL", number.clone()),
            ("OPEN_WINDOW_MODE", mode.to_owned()),
            ("OPEN_WINDOW_LOG", "1".to_owned()),
        ]
    };
    fn borrowed<'a>(env: &'a [(&'a str, String)]) -> Vec<(&'a str, &'a str)> {
        env.iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect()
    }
    let jvm = Log::read(program.run(None, &program.fifo, &borrowed(&env("window")), &steps));
    for how in program.fixture.compiled(true) {
        let what = program.fixture.what(how, "statfail");
        let run = Log::read(program.run(
            Some(how),
            &program.fifo,
            &borrowed(&env("statfail")),
            &steps,
        ));
        assert_same_output(&what, &run.output, &jvm.output);
        run.assert_order(
            &[
                (Seen::Signal, term),
                (Seen::StatInterrupted, 0),
                (Seen::Stat, 0),
                (Seen::Marker, 0),
            ],
            &what,
        );
        assert_eq!(run.count(Seen::StatInterrupted), 3, "{what}");
        assert_eq!(run.count(Seen::Stat), 1, "{what}");
        // The hooks end the program, so the FIFO is not entered again.
        assert_eq!(run.count(Seen::Retry), 0, "{what}");
        run.assert_stopped_before_going_on(&what);
    }
}

/// A look that succeeds is made once, though it leaves `EINTR` in `errno`: the look at the
/// FIFO, and the hook's look at a file that exists.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn a_look_that_succeeds_is_made_once_whatever_errno_holds() {
    let program = OpenWindow::new();
    let mut after = program.fifo.clone().into_os_string();
    after.push(".after");
    fs::write(after, b"A").expect("write the file the hook opens");
    let steps = [Step::Await("ready")];
    let term = libc::SIGTERM;
    let number = term.to_string();
    let env = [
        ("OPEN_WINDOW_SIGNAL", number.as_str()),
        ("OPEN_WINDOW_MODE", "statstale"),
        ("OPEN_WINDOW_LOG", "1"),
    ];
    let jvm = Log::read(program.run(None, &program.fifo, &env, &steps));
    for how in program.fixture.compiled(true) {
        let what = program.fixture.what(how, "statstale");
        let run = Log::read(program.run(Some(how), &program.fifo, &env, &steps));
        assert_same_output(&what, &run.output, &jvm.output);
        assert_eq!(run.count(Seen::Stat), 1, "{what}: {:?}", run.events);
        assert_eq!(run.count(Seen::AfterStat), 1, "{what}: {:?}", run.events);
        // The hook runs, and opens its file after its one look.
        run.assert_order(
            &[(Seen::Stat, 0), (Seen::AfterStat, 0), (Seen::Marker, 0)],
            &what,
        );
        assert_eq!(run.count(Seen::Marker), 1, "{what}: {:?}", run.events);
    }
}

/// A look at the file that takes several tick periods has no tick running beside it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds an open and reads `/proc/self/task`"
)]
fn a_slow_look_at_a_file_has_no_tick_beside_it() {
    let program = OpenWindow::new();
    let steps = [Step::Await("ready")];
    let term = libc::SIGTERM;
    let number = term.to_string();
    let env = [
        ("OPEN_WINDOW_SIGNAL", number.as_str()),
        ("OPEN_WINDOW_MODE", "statslow"),
        ("OPEN_WINDOW_LOG", "1"),
    ];
    let jvm = Log::read(program.run(None, &program.fifo, &env, &steps));
    for how in program.fixture.compiled(true) {
        let what = program.fixture.what(how, "statslow");
        let run = Log::read(program.run(Some(how), &program.fifo, &env, &steps));
        assert_same_output(&what, &run.output, &jvm.output);
        run.assert_order(
            &[
                (Seen::Signal, term),
                (Seen::ArmOk, term),
                (Seen::Enter, 0),
                (Seen::StopOk, term),
                (Seen::Stat, 0),
                (Seen::Marker, 0),
            ],
            &what,
        );
        let looked = run
            .events
            .iter()
            .position(|event| event.0 == Seen::Stat)
            .expect("the look is recorded");
        assert!(
            !run.events[looked..].iter().any(|e| e.0 == Seen::ArmOk),
            "{what}: {:?}",
            run.events
        );
        run.assert_stopped_before_going_on(&what);
    }
}

/// The write-window fixture with `write_window.c` loaded, which holds the program's marked write
/// in the kernel.
struct WriteWindow {
    fixture: ModalFixture,
    _work: TempDir,
    shim: PathBuf,
}

/// One run of it: what the shim recorded, and the run with those lines taken out of its standard
/// error.
struct WriteRun {
    events: Vec<String>,
    output: std::process::Output,
}

impl WriteRun {
    /// How many events have `name`, with or without a value.
    fn count(&self, name: &str) -> usize {
        self.events
            .iter()
            .filter(|event| event.split(' ').next() == Some(name))
            .count()
    }

    /// The marked writes that returned a count.
    fn writes(&self) -> Vec<&String> {
        self.all("wrote")
    }

    /// The messages left in the datagram socket.
    fn messages(&self) -> Vec<&String> {
        self.all("message")
    }

    /// The events of `name` that have a value.
    fn all(&self, name: &str) -> Vec<&String> {
        self.events
            .iter()
            .filter(|event| {
                event
                    .split_once(' ')
                    .is_some_and(|(first, _)| first == name)
            })
            .collect()
    }

    /// Asserts that the first event equal to each of `wanted` comes in that order.
    fn assert_order(&self, what: &str, wanted: &[&str]) {
        let at: Vec<Option<usize>> = wanted
            .iter()
            .map(|wanted| self.events.iter().position(|event| event == wanted))
            .collect();
        assert!(
            at.iter().all(Option::is_some) && at.is_sorted(),
            "{what}: {wanted:?} in {:?}",
            self.events
        );
    }
}

impl WriteWindow {
    fn new() -> Self {
        Self::on(Waits::Host)
    }

    fn on(waits: Waits) -> Self {
        let work = TempDir::new().expect("scratch dir");
        let shim = build_library(work.path(), "write_window", include_str!("write_window.c"));
        Self {
            fixture: ModalFixture::on("WriteWindow", waits),
            _work: work,
            shim,
        }
    }

    /// Runs the program compiled `how` with the shim and `env`.
    fn run(&self, how: Compiled<'_>, mode: &str, env: &[(&str, &str)], steps: &[Step]) -> WriteRun {
        self.run_from(how, mode, &[], env, steps)
    }

    /// [`Self::run`] with `signal_setup` changing the signals the program starts with.
    fn run_from(
        &self,
        how: Compiled<'_>,
        mode: &str,
        signal_setup: &[&str],
        env: &[(&str, &str)],
        steps: &[Step],
    ) -> WriteRun {
        let what = format!("{} {env:?}", self.fixture.what(how, mode));
        let mut cmd = self
            .fixture
            .command_with(&self.shim, Some(how), mode, signal_setup);
        cmd.env("WRITE_WINDOW_LOG", "1")
            .env("WRITE_WINDOW_SIGNAL", libc::SIGTERM.to_string())
            .envs(env.iter().copied());
        let (stdout, mut output) =
            test_program::signalled_output(&cmd, &what, |output, input, stop, signal| {
                follow_steps(output, input, signal, stop, steps)
            });
        output.stdout = stdout;
        let text = String::from_utf8_lossy(&output.stderr).into_owned();
        let (events, rest): (Vec<&str>, Vec<&str>) =
            text.lines().partition(|line| line.starts_with("shim: "));
        let events = events
            .iter()
            .map(|line| line["shim: ".len()..].to_owned())
            .collect();
        output.stderr = rest
            .iter()
            .flat_map(|line| format!("{line}\n").into_bytes())
            .collect();
        WriteRun { events, output }
    }

    /// What the JVM does with the same program, signalled once it is ready.
    fn jvm(&self, mode: &str, target: &str, steps: &[Step]) -> std::process::Output {
        let mut cmd = self.fixture.command(None, mode, &[]);
        cmd.env("TARGET", target);
        signalled_process(cmd, steps, &format!("WriteWindow {mode} on the JVM"))
    }
}

/// Asserts the status, the standard error and, in any order, the lines of standard output.
/// Hooks run beside the writer on the JVM, so it leaves the order open.
fn assert_same_lines(what: &str, native: &std::process::Output, jvm: &std::process::Output) {
    assert_eq!(native.status.code(), jvm.status.code(), "{what}");
    assert_eq!(sorted_lines(native), sorted_lines(jvm), "{what}");
    assert_eq!(
        String::from_utf8_lossy(&native.stderr),
        String::from_utf8_lossy(&jvm.stderr),
        "{what}"
    );
}

/// A signal that lands after the wait for room and before the `write` that may block, or between
/// that write's look at the signal and the call, runs the hook with no second signal. No write is
/// made while the signal is pending, which the held write would show by stalling.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_signal_just_before_a_blocking_write_runs_the_hook() {
    let program = WriteWindow::new();
    for signal in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
        let number = signal.to_string();
        let steps = [Step::Await("ready"), Step::Signal(signal)];
        for target in ["out", "file"] {
            let jvm = program.jvm("held", target, &steps);
            for (nowait, point) in [("full", "write"), ("refused", "write"), ("full", "wait")] {
                let env = [
                    ("TARGET", target),
                    ("WRITE_WINDOW_SIGNAL", number.as_str()),
                    ("WRITE_WINDOW_NOWAIT", nowait),
                    ("WRITE_WINDOW_RAISE", point),
                    ("WRITE_WINDOW_HOLD", "1"),
                ];
                for how in program.fixture.compiled(true) {
                    let what = format!("{} {env:?}", program.fixture.what(how, "held"));
                    let run = program.run(how, "held", &env, &[]);
                    assert_same_lines(&what, &run.output, &jvm);
                    assert_eq!(run.count("raise"), 1, "{what}: {:?}", run.events);
                    assert_eq!(run.count("interrupted"), 1, "{what}: {:?}", run.events);
                    assert_eq!(run.count("stalled"), 0, "{what}: {:?}", run.events);
                }
            }
        }
    }
}

/// During a signal's shutdown, a write by a thread that was not writing when the signal came
/// does not keep a ready hook from running.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_ready_hook_interrupts_another_threads_blocked_write() {
    let program = WriteWindow::new();
    let term = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
    for target in ["out", "file"] {
        let jvm = program.jvm("later", target, &term);
        for nowait in ["full", "refused"] {
            let env = [
                ("TARGET", target),
                ("WRITE_WINDOW_NOWAIT", nowait),
                ("WRITE_WINDOW_HOLD", "1"),
            ];
            for how in program.fixture.compiled(true) {
                let what = format!("{} {env:?}", program.fixture.what(how, "later"));
                let run = program.run(how, "later", &env, &term);
                assert_same_lines(&what, &run.output, &jvm);
                assert_eq!(run.count("interrupted"), 1, "{what}: {:?}", run.events);
                assert_eq!(run.count("stalled"), 0, "{what}: {:?}", run.events);
            }
        }
    }
}

/// No write is interrupted when `System.exit` or the end of the last thread began the shutdown,
/// or when a hook writes.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_write_outside_a_signal_shutdown_or_by_a_hook_sets_no_timer() {
    let program = WriteWindow::new();
    let term = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
    for (mode, steps) in [("exit", &[][..]), ("natural", &[]), ("hookwriter", &term)] {
        let jvm = program.jvm(mode, "out", steps);
        let env = [("WRITE_WINDOW_NOWAIT", "full"), ("WRITE_WINDOW_HOLD", "1")];
        for how in program.fixture.compiled(true) {
            let what = program.fixture.what(how, mode);
            let run = program.run(how, mode, &env, steps);
            assert_same_lines(&what, &run.output, &jvm);
            assert_eq!(run.count("held"), 1, "{what}: {:?}", run.events);
            assert_eq!(run.count("stalled"), 1, "{what}: {:?}", run.events);
            assert_eq!(run.count("arm"), 0, "{what}: {:?}", run.events);
        }
    }
}

/// A write to a descriptor whose type the runtime cannot ask for goes in one call, as before,
/// though the question would be answered the second time.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_write_to_a_descriptor_of_unknown_type_stays_whole() {
    let program = WriteWindow::new();
    let jvm = program.jvm("large", "out", &[]);
    for target in ["out", "file"] {
        // Alone, and with a call that no signal cut short.
        for interrupted in [None, Some(("WRITE_WINDOW_EINTR", "1"))] {
            let mut env = vec![
                ("TARGET", target),
                ("WRITE_WINDOW_NOWAIT", "refused"),
                ("WRITE_WINDOW_FSTAT", "fail"),
            ];
            env.extend(interrupted);
            for how in program.fixture.compiled(true) {
                let what = format!("{} {env:?}", program.fixture.what(how, "large"));
                let run = program.run(how, "large", &env, &[]);
                assert_same_output(&what, &run.output, &jvm);
                assert_eq!(run.count("fstat-failed"), 1, "{what}: {:?}", run.events);
                let faked = usize::from(interrupted.is_some());
                assert_eq!(run.count("faked-eintr"), faked, "{what}: {:?}", run.events);
                assert_eq!(run.writes(), ["wrote 12288"], "{what}: {:?}", run.events);
            }
        }
    }
}

/// The JVM's output without the large write, which a compiled run here sends to the shim's
/// datagram socket and not to standard output.
fn without_the_large_write(mut jvm: std::process::Output) -> std::process::Output {
    jvm.stdout = jvm
        .stdout
        .split_inclusive(|&byte| byte == b'\n')
        .filter(|line| !line.starts_with(b"MARK"))
        .flatten()
        .copied()
        .collect();
    jvm
}

/// A timer's tick that cuts short the write of an unknown descriptor, before it moved anything,
/// leaves the write whole: a datagram socket that has room only once a hook has run gets one
/// message.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_timer_tick_does_not_split_an_unknown_descriptors_write() {
    let program = WriteWindow::new();
    let term = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
    let jvm = without_the_large_write(program.jvm("largelater", "file", &term));
    let env = [
        ("TARGET", "file"),
        ("WRITE_WINDOW_NOWAIT", "refused"),
        ("WRITE_WINDOW_FSTAT", "fail"),
        ("WRITE_WINDOW_DGRAM", "1"),
    ];
    for how in program.fixture.compiled(true) {
        let what = format!("{} {env:?}", program.fixture.what(how, "largelater"));
        let run = program.run(how, "largelater", &env, &term);
        assert_same_lines(&what, &run.output, &jvm);
        assert_eq!(run.count("fstat-failed"), 1, "{what}: {:?}", run.events);
        assert_eq!(run.count("stalled"), 0, "{what}: {:?}", run.events);
        run.assert_order(&what, &["arm", "interrupted", "hook", "wrote 12288"]);
        assert_eq!(
            run.messages(),
            ["message 12288"],
            "{what}: {:?}",
            run.events
        );
    }
}

/// A signal that comes while the runtime asks an unknown descriptor's type leaves the write of
/// the whole range to be made after the hooks' turn, in one call.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_signal_before_an_unknown_descriptors_write_does_not_split_it() {
    let program = WriteWindow::new();
    for signal in [libc::SIGHUP, libc::SIGINT, libc::SIGTERM] {
        let number = signal.to_string();
        let steps = [Step::Await("ready"), Step::Signal(signal)];
        for target in ["out", "file"] {
            let jvm = program.jvm("largeheld", target, &steps);
            // A file stream's socket has room only once a hook has run. A write of standard
            // output holds the monitor that the hook's print needs, and is held in the shim's
            // own pipe instead.
            let file = target == "file";
            let jvm = if file {
                without_the_large_write(jvm)
            } else {
                jvm
            };
            let env = [
                ("TARGET", target),
                ("WRITE_WINDOW_SIGNAL", number.as_str()),
                ("WRITE_WINDOW_NOWAIT", "refused"),
                ("WRITE_WINDOW_FSTAT", "fail"),
                ("WRITE_WINDOW_RAISE", "fstat"),
                if file {
                    ("WRITE_WINDOW_DGRAM", "1")
                } else {
                    ("WRITE_WINDOW_HOLD", "1")
                },
            ];
            for how in program.fixture.compiled(true) {
                let what = format!("{} {env:?}", program.fixture.what(how, "largeheld"));
                let run = program.run(how, "largeheld", &env, &[]);
                assert_same_lines(&what, &run.output, &jvm);
                assert_eq!(run.count("raise"), 1, "{what}: {:?}", run.events);
                assert_eq!(run.count("stalled"), 0, "{what}: {:?}", run.events);
                assert_eq!(run.writes(), ["wrote 12288"], "{what}: {:?}", run.events);
                if file {
                    let raised = format!("raise {signal}");
                    run.assert_order(&what, &[&raised, "hook", "wrote 12288"]);
                    assert_eq!(
                        run.messages(),
                        ["message 12288"],
                        "{what}: {:?}",
                        run.events
                    );
                }
            }
        }
    }
}

/// A system that refuses to arm the timer leaves the write waiting, with its bytes intact.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: a preloaded library holds a write and watches Linux's timer calls"
)]
fn a_refused_timer_leaves_a_write_and_its_bytes_alone() {
    let program = WriteWindow::new();
    let term = [Step::Await("ready"), Step::Signal(libc::SIGTERM)];
    let jvm = program.jvm("held", "out", &term);
    let env = [
        ("WRITE_WINDOW_NOWAIT", "full"),
        ("WRITE_WINDOW_RAISE", "write"),
        ("WRITE_WINDOW_HOLD", "1"),
        ("WRITE_WINDOW_REFUSE", "arm"),
    ];
    for how in program.fixture.compiled(true) {
        let what = program.fixture.what(how, "refused arm");
        let run = program.run(how, "held", &env, &[]);
        assert_same_lines(&what, &run.output, &jvm);
        assert!(run.count("arm-refused") > 0, "{what}: {:?}", run.events);
        assert_eq!(run.count("stalled"), 1, "{what}: {:?}", run.events);
    }
}

/// The runtime entries, of `names`, whose address the compiled program code of `exe` takes or
/// calls. Cranelift calls a runtime function through a register loaded with its address.
#[cfg(target_arch = "x86_64")]
fn entries_the_program_calls<'a>(exe: &Path, names: &[&'a str]) -> Vec<&'a str> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic};
    use object::{Object, ObjectSection, ObjectSymbol, SymbolKind};

    let bytes = fs::read(exe).expect("read the executable");
    let file = object::File::parse(&*bytes).expect("an ELF file");
    let mut targets = std::collections::HashSet::new();
    for symbol in file.symbols().filter(|s| {
        s.kind() == SymbolKind::Text && s.name().is_ok_and(|n| n == "main" || n.starts_with("jm_"))
    }) {
        let section = file
            .section_by_index(symbol.section_index().expect("code has a section"))
            .expect("the section exists");
        let code = section
            .data_range(symbol.address(), symbol.size())
            .expect("the function lies in its section")
            .expect("a text section has file data");
        let decoder = Decoder::with_ip(64, code, symbol.address(), DecoderOptions::NONE);
        for instr in decoder.into_iter().collect::<Vec<Instruction>>() {
            if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
                targets.insert(instr.ip_rel_memory_address());
            } else if instr.flow_control() == FlowControl::Call {
                targets.insert(instr.near_branch_target());
            }
        }
    }
    names
        .iter()
        .copied()
        .filter(|&name| {
            file.symbols()
                .any(|s| s.name() == Ok(name) && targets.contains(&s.address()))
        })
        .collect()
}

/// The code of a program that can register a hook calls the entries whose opens and writes a
/// timer can interrupt, in place of their bases, and no other program's code does. No executable holds
/// the installer of `--run`.
#[cfg(target_arch = "x86_64")]
#[test]
fn only_a_program_that_can_register_a_hook_calls_the_hook_entries() {
    use brolgac::Symbols;
    use object::{Object, ObjectSymbol};

    let replace = "java.nio.file.Files.move(java.nio.file.Path.of(args[0]), \
                   java.nio.file.Path.of(args[1]), \
                   java.nio.file.StandardCopyOption.REPLACE_EXISTING);";
    // One call of each write entry: standard output's, and a file's.
    let writes = "System.out.println(); \
                  try (var out = new java.io.FileOutputStream(args[1])) { out.write(1); }";
    let hook = "Runtime.getRuntime().addShutdownHook(new Thread(() -> {}));";
    let bases: Vec<&str> = brolga_rt::hook_entries().iter().map(|e| e.base).collect();
    let alternates: Vec<&str> = brolga_rt::hook_entries()
        .iter()
        .map(|e| e.spec.name)
        .collect();
    let names = [bases.as_slice(), alternates.as_slice()].concat();
    let work = TempDir::new().expect("temp dir");
    for (class, hooks) in [("Plain", ""), ("Hooked", hook)] {
        let source = work.path().join(format!("{class}.java"));
        fs::write(
            &source,
            format!(
                "public class {class} {{ public static void main(String[] args) \
                 throws java.io.IOException {{ {hooks} {replace} {writes} }} }}"
            ),
        )
        .expect("write the source");
        let (_classes, binaries) = javac_with_stdlib(&[source]);
        for (mode, config) in [
            ("opt", OptConfig::all_enabled()),
            ("unopt", OptConfig::disabled()),
        ] {
            let exe = work.path().join(format!("{class}-{mode}"));
            let opt = OptConfig {
                symbols: Symbols::Kept,
                ..test_build(config)
            };
            compile_program_to_executable_with_opts(
                &binaries,
                class,
                runtime_staticlib(),
                &exe,
                opt,
            )
            .expect("compiles");

            let expected: Vec<&str> = if hooks.is_empty() {
                // Such a program sets no runner.
                bases
                    .iter()
                    .copied()
                    .filter(|&base| base != "jrt_set_shutdown_runner")
                    .collect()
            } else {
                alternates.clone()
            };
            let called = entries_the_program_calls(&exe, &names);
            assert_eq!(called, expected, "{class} {mode}");

            let bytes = fs::read(&exe).expect("read the executable");
            let file = object::File::parse(&*bytes).expect("an ELF file");
            assert!(
                !file
                    .symbols()
                    .filter_map(|s| s.name().ok())
                    .any(|name| name.contains("reinstall_signal")),
                "{class} {mode}"
            );
        }
    }
}

#[test]
fn message_digests_match_openjdk() {
    assert_fixture_parity_all_modes("MessageDigests", &[]);
}

/// A program's own `MessageDigest` sees the calls, ranges and buffers it sees on the JVM.
#[test]
fn a_programs_own_message_digest_behaves_as_on_the_jvm() {
    assert_fixture_parity_all_modes("MessageDigestSubclasses", &[]);
}

/// `Permission`, `PermissionCollection`, `Guard` and `AccessControlException`.
#[test]
fn security_permissions_match_openjdk() {
    assert_fixture_parity_all_modes("SecurityPermissions", &[]);
}

#[test]
fn security_permission_streams_match_openjdk() {
    assert_fixture_parity_all_modes("SecurityPermissionStreams", &[]);
}

/// The security properties a program sets itself. No name a JVM presets is read.
#[test]
fn security_properties_a_program_sets_match_openjdk() {
    assert_fixture_parity_all_modes("SecurityProperties", &[]);
}

/// Loads and stores of every value layout in native memory, and each check in the order a JVM
/// makes it.
#[test]
fn native_memory_access_and_checks_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignAccess", &[]);
}

/// No segment is reached after its arena closed, from a cleanup action or from another thread.
#[test]
fn arena_lifetimes_and_cleanups_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignLifetime", &[]);
}

#[test]
fn layouts_strings_and_allocators_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignLayouts", &[]);
}

/// The optimizer assumes of a segment store only that it changes no field, static or array
/// element. It forwards no load from native memory, and a lifetime that ends inside a loop is
/// seen by the next access.
#[test]
fn native_memory_is_read_again_after_every_store_and_close() {
    let (_, opt) = assert_fixture_parity_keeping_ir("ForeignOptimizer");
    // The properties above are about accesses that are part of the loop, so make sure they are.
    if optimizer_runs() {
        for (method, descriptor) in [
            (
                "mix",
                "(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;\
                 Ljava/lang/foreign/MemorySegment;J)J",
            ),
            (
                "countUp",
                "(Ljava/lang/foreign/MemorySegment;Ljava/lang/foreign/MemorySegment;)V",
            ),
            (
                "readUntilShut",
                "(Ljava/lang/foreign/Arena;Ljava/lang/foreign/MemorySegment;\
                 Ljava/lang/foreign/ValueLayout$OfInt;[I)V",
            ),
        ] {
            let symbol =
                brolga_frontend::mangle_method_symbol("ForeignOptimizer", method, descriptor);
            let body = extract_func_ir(opt.jrt_ir(), &symbol);
            assert!(body.contains("jrt.native_load"), "{method}:\n{body}");
            assert!(
                !body.contains("foreign_Region__get") && !body.contains("foreign_Region__set"),
                "{method} calls an accessor:\n{body}"
            );
        }
    }
}

/// Where a JVM reads memory it no longer owns, or that no segment covers, its answer changes from
/// run to run, so these two are compared with what they have to be.
#[test]
fn native_memory_that_is_gone_or_outside_a_segment_is_not_read() {
    assert_eq!(
        run_fixture_natively("ForeignOwnAnswers", &[], &[]).trim_end(),
        "a cleanup reads 42\nan unterminated string: IndexOutOfBoundsException"
    );
}

/// The product of the counts is taken as a number, not as what is left of it in a long. A JVM
/// accepts the first call and throws `ArithmeticException` for the second, so these two are compared
/// with what the documentation asks for.
#[test]
fn reshape_counts_with_a_product_past_long_are_not_wrapped() {
    assert_eq!(
        run_fixture_natively("ForeignReshape", &[], &[]).trim_end(),
        "given: Element counts do not match expected size: 0\n\
         inferred: [0:[4294967296:[4294967296:[]]]]\n\
         array: [0, 4294967296, 4294967296]"
    );
}

/// A program that starts no thread tells "main" and a shutdown hook apart another way than one
/// with tasks does.
#[test]
fn a_confined_arena_keeps_a_shutdown_hook_out() {
    assert_fixture_parity_all_modes("ForeignHooks", &[]);
}

/// `ofAddress`, `fill`, `copy`, `copyFrom`, `mismatch` and `toArray`: what they leave behind, with
/// overlapping ranges and either byte order, and that the optimizer reads again what they write.
#[test]
fn bulk_memory_operations_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignBulk", &[]);
}

/// Each bulk method with each fault alone and each pair of faults: the exception a JVM picks, and
/// no byte or element changed by a call that fails.
#[test]
fn bulk_memory_checks_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignBulkChecks", &[]);
}

/// Seeded random bulk operations, each compared by the program with a `byte[]` and loops.
#[test]
fn random_bulk_memory_operations_match_a_model() {
    assert_fixture_parity_all_modes("ForeignBulkModel", &[]);
}

#[test]
fn a_refused_array_copy_names_the_class_as_openjdk_does() {
    assert_fixture_parity_all_modes("ForeignBulkNames", &[]);
}

#[test]
fn a_bulk_operation_is_whole_when_another_thread_closes_the_arena() {
    assert_fixture_parity_all_modes("ForeignBulkClose", &[]);
}

/// The C library of the `ForeignCall*` fixtures. It is compiled into the build folder, beside its
/// place and renamed into it, so a concurrent test process never loads a half-written one.
fn foreign_library() -> &'static str {
    static LIBRARY: OnceLock<String> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let source = fixtures_dir().join("native/foreign_calls.c");
        compile_c_library(&source, "foreigncalls")
    })
}

fn compile_c_library(source: &Path, name: &str) -> String {
    compile_c_library_with(source, name, &[])
}

/// [`compile_c_library`], with arguments for the C compiler after the source.
fn compile_c_library_with(source: &Path, name: &str, arguments: &[&str]) -> String {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("foreign");
    fs::create_dir_all(&folder).expect("create the library folder");
    let file = format!(
        "{}{name}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let staging = folder.join(format!("{file}.{}", std::process::id()));
    let built = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-Wall", "-Werror", "-o"])
        .arg(&staging)
        .arg(source)
        .args(arguments)
        .output()
        .expect("run cc");
    assert!(
        built.status.success(),
        "cc failed on {}: {}",
        source.display(),
        String::from_utf8_lossy(&built.stderr)
    );
    let library = folder.join(file);
    fs::rename(&staging, &library).expect("put the library in its place");
    library
        .into_os_string()
        .into_string()
        .expect("a build folder path is UTF-8")
}

/// The environment of a `ForeignCall*` fixture, on the JVM and compiled.
fn foreign_env() -> [(&'static str, &'static str); 1] {
    [("FOREIGN_LIB", foreign_library())]
}

/// Whether C can call back into Java here. A build for another processor refuses `upcallStub`, which
/// `check_mode` tests.
const CALLBACKS: bool = cfg!(target_arch = "x86_64");

/// The C library of the `ForeignUpcall*` fixtures, built without frame pointers.
fn upcall_env() -> [(&'static str, &'static str); 1] {
    static LIBRARY: OnceLock<String> = OnceLock::new();
    let library = LIBRARY.get_or_init(|| {
        compile_c_library_with(
            &fixtures_dir().join("native/upcalls.c"),
            "upcalls",
            &["-fomit-frame-pointer", "-pthread", "-lm"],
        )
    });
    [("UPCALL_LIB", library)]
}

/// A callback takes each of more than 64 arguments as the kind C passed it.
#[test]
fn a_callback_with_more_than_64_arguments_takes_each_as_its_kind() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignManyArguments", &[]);
}

#[test]
fn c_calls_back_into_java() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignUpcalls", &upcall_env());
}

/// `qsort` with a Java comparator, and callbacks that take and return addresses.
#[test]
fn callbacks_take_and_return_addresses() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignUpcallPointers", &upcall_env());
}

#[test]
fn a_handle_bound_to_its_function_is_called_beside_callbacks() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignBoundCallback", &upcall_env());
}

#[test]
fn a_thousand_callbacks_nest() {
    if !CALLBACKS {
        return;
    }
    let [library] = upcall_env();
    // A JVM takes the size from the fixture's thread. Plain builds fit the default one, and
    // a runtime with AddressSanitizer does not.
    let env = [library, ("BROLGA_STACK_SIZE", "64m")];
    assert_fixture_parity_all_modes("ForeignUpcallNest", &env);
}

/// A shutdown hook calls C, which calls back into a callback that outlasts a time slice beside
/// another hook, sleeps, yields, collects and calls C again.
#[test]
fn a_shutdown_hook_takes_a_callback() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignUpcallHooks", &upcall_env());
}

/// A callback that waits for a socket holds the whole program until the socket is ready or the
/// time is up, also while another thread could run.
#[test]
fn a_callback_waits_for_sockets() {
    if CALLBACKS {
        assert_fixture_parity_all_modes("ForeignUpcallSockets", &upcall_env());
    }
}

/// Cases that a JVM with one carrier can't show: a virtual thread's callback, and a read behind
/// another thread's read of the same socket. That one ends by its time limit or with a report.
#[test]
fn a_callback_waits_for_a_socket_alone() {
    if !CALLBACKS {
        return;
    }
    let (folder, program) = build_fixture_natively("ForeignUpcallSockets");
    let run = |mode: &str| {
        Command::new(&program)
            .arg(mode)
            .envs(upcall_env())
            .output()
            .expect("run the program")
    };
    let jvm = oracle::java()
        .args([
            "-Djdk.virtualThreadScheduler.parallelism=2",
            "-Djdk.virtualThreadScheduler.maxPoolSize=2",
            "-cp",
        ])
        .arg(folder.path())
        .args(["ForeignUpcallSockets", "virtual"])
        .envs(upcall_env())
        .output()
        .expect("run java");
    assert_same_output("virtual", &run("virtual"), &jvm);

    let limited = run("queued-with-a-limit");
    assert_eq!(
        String::from_utf8_lossy(&limited.stdout),
        "queued: Read timed out\nread -2\n"
    );
    let refused = run("queued");
    assert_eq!(refused.status.code(), Some(1));
    let report = String::from_utf8_lossy(&refused.stderr);
    assert!(
        report.contains("had to wait for another thread"),
        "{report}"
    );
}

/// A stop signal that arrives in a callback waits for C to return, and the callback can still open
/// a file and write to a terminal. On the JVM the hook runs beside the callback, so the order there is left to chance.
#[test]
fn a_callback_opens_and_writes_after_a_stop_signal() {
    if !CALLBACKS {
        return;
    }
    let (_folder, program) = build_fixture_natively("ForeignUpcallSignal");
    let output = Command::new(&program)
        .envs(upcall_env())
        .test_output("ForeignUpcallSignal");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "raised 0, read -1\nwrote\nhook\n"
    );
    assert_eq!(output.status.code(), Some(143));
}

/// Every way a callback ends the program or waits, with and without a hook or a deletion, beside
/// each kind of other thread, and with stop signals. Decision 0202 says what each does, and none
/// may hang. A JVM gives a callback's thread an OS thread of its own, so there is none to compare.
#[test]
fn a_callback_ends_or_waits_the_same_beside_any_thread() {
    if !CALLBACKS {
        return;
    }
    #[derive(Clone, Copy, PartialEq)]
    enum Does {
        Returns(&'static str),
        Halts,
        Exits(i32),
        NeverFinishes,
    }
    use Does::{Exits, Halts, NeverFinishes, Returns};
    let operations = [
        ("halt", Halts),
        ("exit", Exits(3)),
        ("uncaught", Exits(1)),
        ("sleep", Returns("waited")),
        ("yield", Returns("returned")),
        ("wait", NeverFinishes),
        ("wait-limit", Returns("waited")),
        ("park", NeverFinishes),
        ("park-limit", Returns("returned")),
        ("park-permit", Returns("in time")),
        ("join", NeverFinishes),
        ("join-limit", Returns("waited")),
        ("monitor", NeverFinishes),
        ("class-init", NeverFinishes),
        ("queue", NeverFinishes),
        ("queue-limit", Returns("null, waited")),
        ("queue-cleared", Returns("cleared")),
        ("accept", Returns("accepted")),
        ("accept-limit", Returns("timed out")),
        ("socket-read", Returns("timed out")),
        ("read-nonblocking", Returns("refused")),
        ("write-nonblocking", Returns("refused")),
    ];
    use test_program::{RunLimits, run_with_limits};

    let (folder, program) = build_fixture_natively("ForeignUpcallEnds");
    let source = fs::read_to_string(fixtures_dir().join("ForeignUpcallEnds.java"))
        .expect("read the fixture");
    let line = 1 + source
        .lines()
        .position(|line| line.ends_with("// the signal's call"))
        .expect("the marked line");
    let stuck = format!(
        "brolgac: call to C has not returned: \
         ForeignUpcallEnds.call(ForeignUpcallEnds.java:{line})\n"
    );
    let mut cases = Vec::new();
    for (op, does) in operations {
        for registered in ["hook", "in-hook", "deletion", "nothing"] {
            for others in ["none", "sleeps", "io", "waits"] {
                for signals in ["none", "one", "two"] {
                    // A signal in a hook changes nothing, as on a JVM.
                    if registered != "in-hook" || signals == "none" {
                        cases.push((op, does, registered, others, signals));
                    }
                }
            }
        }
    }
    use std::sync::atomic::{AtomicUsize, Ordering};

    let next = AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::new());
    let run = |at: usize| {
        let (op, does, registered, others, signals) = cases[at];
        let file = folder.path().join(format!("deleted-{at}"));
        fs::write(&file, "x").expect("write the file to delete");
        let mut command = Command::new(&program);
        command
            .envs(upcall_env())
            .args([op, registered, others, signals])
            .arg(&file);
        // The idle limit of this ends a program that hangs.
        let limits = RunLimits::for_command(&command);
        let what = format!("{op} {registered} {others} {signals}");
        // Input that stays open and never comes.
        let (input, _open) = std::io::pipe().expect("stdin pipe");
        let out = match run_with_limits(&mut command, &what, input.into(), limits) {
            Ok(out) => out,
            Err(limit) => return Some(format!("{what}: {limit}")),
        };

        let shut_down = registered == "hook" || registered == "in-hook";
        let signalled = signals != "none";
        // A signal that nothing defers ends the program as it comes.
        let at_once = signalled && registered == "nothing";
        let report = "had to wait for another thread";
        let mut printed = String::new();
        if registered == "in-hook" {
            printed.push_str("hook\n");
        }
        printed.push_str("in\n");
        let (status, said, deleted) = if at_once {
            (143, "", false)
        } else {
            match does {
                Halts => (4, "", false),
                NeverFinishes => (1, report, false),
                Exits(_) if shut_down => (1, report, false),
                // A signal that came first decides the status.
                Exits(_) if signalled => (143, "", true),
                Exits(status) => (status, "", true),
                Returns(_) if signals == "two" => (143, stuck.as_str(), false),
                Returns(result) => {
                    printed.push_str(result);
                    printed.push('\n');
                    if registered == "hook" {
                        printed.push_str("hook\n");
                    }
                    let status = if signalled { 143 } else { 0 };
                    (status, "", registered == "deletion")
                }
            }
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let gone = registered == "deletion" && !file.exists();
        // An exception that leaves a callback prints its trace first.
        let said_it = if op == "uncaught" && !at_once {
            stderr.contains("Unrecoverable uncaught exception") && stderr.contains(said)
        } else if said == report {
            stderr.contains(report)
        } else {
            stderr == said
        };
        let right = out.status.code() == Some(status)
            && stdout == printed
            && said_it
            && gone == (deleted && registered == "deletion");
        (!right).then(|| {
            format!(
                "{what}: {:?}, printed {stdout:?}, deleted {gone}, said {stderr:?}; \
                 expected {status}, {printed:?}, deleted {deleted}, {said:?}",
                out.status
            )
        })
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    if at >= cases.len() {
                        return;
                    }
                    if let Some(failure) = run(at) {
                        failures.lock().expect("no run panics").push(failure);
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().expect("no run panics");
    failures.sort();
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// A callback's read or write that C lets through in part, interrupts, or meets with a descriptor
/// that no longer blocks fails with an exception, and each byte before that arrives once.
#[test]
fn a_callback_reports_a_read_or_write_that_stops_half_way() {
    if !on_linux("Linux only: C comes before the runtime's calls by LD_PRELOAD") || !CALLBACKS {
        return;
    }
    use test_program::{RunLimits, run_with_limits};

    let library = compile_c_library_with(
        &fixtures_dir().join("native/callback_io.c"),
        "callback_io",
        &["-fomit-frame-pointer", "-ldl"],
    );
    let (_folder, program) = build_fixture_natively("ForeignUpcallPartialIo");
    let mut cases = Vec::new();
    for socket in ["0", "1"] {
        cases.push(["read", "0", "0", socket]);
        for kind in ["0", "1", "2", "3"] {
            for descriptor in ["0", "1", "2"] {
                cases.push(["file", descriptor, kind, socket]);
            }
            for descriptor in ["1", "2"] {
                cases.push(["print", descriptor, kind, socket]);
            }
        }
    }
    let mut failures = Vec::new();
    for case in cases {
        let [how, _, kind, _] = case;
        let what = case.join(" ");
        let mut command = Command::new(&program);
        command
            .env("CALLBACK_IO_LIB", &library)
            .env("LD_PRELOAD", &library)
            .args(case);
        if under_asan() {
            let options = std::env::var("ASAN_OPTIONS").unwrap_or_default();
            command.env(
                "ASAN_OPTIONS",
                format!("{options}:verify_asan_link_order=0"),
            );
        }
        let limits = RunLimits::for_command(&command);
        let out = run_with_limits(&mut command, &what, std::process::Stdio::null(), limits)
            .unwrap_or_else(|limit| panic!("{what}: {limit}"));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        // A small buffer takes what the system lets it. The others stop after 4,096 bytes.
        let results: &[&str] = match (how, kind) {
            ("read", _) => &["refused"],
            (_, "3") => &["refused after 4096", "refused after a part"],
            _ => &["refused after 4096"],
        };
        let signalled = how == "read" || kind == "1";
        let status = if signalled { 143 } else { 0 };
        let right = results.iter().any(|result| {
            // A stop waits for the callback, and may come before what main does after it.
            stdout == format!("{result}\nreturned\nhook\n")
                || signalled && stdout == format!("{result}\nhook\n")
        });
        if !right || out.status.code() != Some(status) {
            failures.push(format!(
                "{what}: {:?}, printed {stdout:?}, said {stderr:?}",
                out.status
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `upcallStub` refuses a target that declares exceptions, among its other checks.
#[test]
fn checks_before_a_callback_stub_match_openjdk() {
    if !CALLBACKS {
        return;
    }
    assert_fixture_parity_all_modes("ForeignUpcallChecks", &[]);
}

/// A callback that breaks a rule ends the program with a report: no `finally` block of the
/// code that called C runs, and nothing hangs.
#[test]
fn a_callback_that_breaks_a_rule_ends_with_a_report() {
    if !CALLBACKS {
        return;
    }
    let (folder, program) = build_fixture_natively("ForeignUpcallReports");
    let cases = [
        (
            "jumped-and-called",
            134,
            "start",
            "from a stack of its own, or after it jumped",
        ),
        (
            "jumped-and-returned",
            134,
            "start",
            "C jumped over a call from Java to C",
        ),
        ("own-stack", 134, "start", "from a stack of its own"),
        (
            "at-exit",
            134,
            "start\nfinally\nend",
            "outside a call from Java to C",
        ),
        ("thread", 1, "start", "on a thread of its own"),
        (
            "closed",
            134,
            "start\ncalled",
            "whose arena has been closed",
        ),
        ("exit", 3, "start", ""),
        ("exit-on-thread", 3, "start", ""),
        (
            "exit-on-thread-with-hook",
            1,
            "start",
            "had to wait for another thread",
        ),
        ("halt", 4, "start", ""),
        // `halt` runs no hook, as on a JVM.
        ("halt-with-hook", 4, "start", ""),
        ("halt-on-virtual-with-hook", 4, "start", ""),
        ("halt-in-hook", 4, "start\nfinally\nend\nhook", ""),
        // A JVM waits for good here: `exit` never returns once the shutdown has begun.
        (
            "exit-in-hook",
            1,
            "start\nfinally\nend\nhook",
            "had to wait for another thread",
        ),
        (
            "uncaught",
            1,
            "start",
            "Unrecoverable uncaught exception encountered",
        ),
        ("overflow", 1, "start", "java.lang.StackOverflowError"),
        (
            "uncaught-on-thread",
            1,
            "start",
            "Unrecoverable uncaught exception encountered",
        ),
        (
            "uncaught-on-virtual",
            1,
            "start",
            "Unrecoverable uncaught exception encountered",
        ),
        (
            "misaligned-argument",
            1,
            "start",
            "IllegalArgumentException: Invalid alignment constraint for address",
        ),
        ("null-result", 1, "start", "java.lang.NullPointerException"),
        ("print-throws", 1, "start", ""),
        ("string-throws", 1, "start", ""),
        ("message-throws", 1, "start", ""),
        ("print-exits", 5, "start", ""),
        (
            "err-replaced",
            1,
            "start\nreplaced: java.lang.IllegalStateException: from the callback\n\
             replaced: Unrecoverable uncaught exception encountered. The VM will now exit",
            "",
        ),
        ("err-closed", 1, "start", ""),
        // A JVM runs the hook. A callback cannot, and says so.
        (
            "uncaught-with-hook",
            1,
            "start",
            "had to wait for another thread",
        ),
        ("held-monitor", 1, "start", "had to wait for another thread"),
        ("join", 1, "start", "had to wait for another thread"),
        ("wait", 1, "start", "had to wait for another thread"),
        ("park", 1, "start", "had to wait for another thread"),
        ("class-init", 1, "start", "had to wait for another thread"),
        (
            "exit-with-hook",
            1,
            "start",
            "had to wait for another thread",
        ),
        ("static-stack", 134, "start", "from a stack of its own"),
        (
            "own-stack-on-thread",
            134,
            "start",
            "from a stack of its own",
        ),
        (
            "static-stack-on-thread",
            134,
            "start",
            "from a stack of its own",
        ),
        (
            "own-stack-on-virtual",
            134,
            "start",
            "from a stack of its own",
        ),
        (
            "static-stack-on-virtual",
            134,
            "start",
            "from a stack of its own",
        ),
        ("below-on-thread", 134, "start", "from a stack of its own"),
        ("below-on-virtual", 134, "start", "from a stack of its own"),
    ];
    for (case, status, printed, report) in cases {
        let mut command = Command::new(&program);
        command.envs(upcall_env()).env("UPCALL_CASE", case);
        let out = command.test_output(case);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(status), "{case}: {stderr}");
        assert_eq!(stdout.trim_end(), printed, "{case}");
        assert!(stderr.contains(report), "{case}: {stderr}");
    }
    let file = folder.path().join("to-delete");
    fs::write(&file, "").expect("write the file");
    let mut command = Command::new(&program);
    command
        .envs(upcall_env())
        .env("UPCALL_CASE", "exit-with-a-deletion")
        .env("UPCALL_FILE", &file);
    let out = command.test_output("exit-with-a-deletion");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(3), "{stderr}");
    assert!(!file.exists(), "the file is deleted: {stderr}");
}

#[test]
fn an_exception_that_leaves_a_callback_ends_as_on_a_jvm() {
    if !CALLBACKS {
        return;
    }
    let cases = [
        "plain",
        "cause",
        "checked",
        "error",
        "print-throws",
        "print-throws-again",
        "print-exits",
        "print-halts",
        "print-nothing",
        "print-nothing-on-thread",
        "print-nothing-on-virtual",
        "print-exits-on-thread",
        "print-halts-on-virtual",
        "print-calls-back",
        "print-swaps-err",
        "string-throws",
        "string-exits",
        "message-throws",
        "cause-throws",
        "err-closed",
        "err-null",
        "err-buffered",
        "err-replaced",
        "err-throws",
    ];
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join("ForeignUpcallThrows.java")]],
        workdir.path(),
    );
    let env = upcall_env();
    let args = cases.map(|case| [case]);
    let runs = args.each_ref().map(|args| Invocation {
        args,
        env: &env,
        ..Invocation::default()
    });
    assert_class_dir_parity_in(
        workdir.path(),
        "ForeignUpcallThrows",
        &runs,
        Default::default(),
        None,
        IrText::Drop,
    );
}

#[test]
fn calls_to_c_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignCalls", &foreign_env());
}

/// A downcall handle bound to its function calls it, beside a handle of a Java method.
#[test]
fn bound_downcall_handles_match_openjdk() {
    assert_fixture_parity_all_modes("MethodHandleForeign", &foreign_env());
}

/// Each handle type, argument, function and descriptor is checked before C runs.
#[test]
fn checks_before_a_call_to_c_match_openjdk() {
    assert_fixture_parity_all_modes("ForeignCallChecks", &foreign_env());
}

#[test]
fn loading_a_c_library_matches_openjdk() {
    if !on_linux("needs a macOS port: the fixture names ELF libraries") {
        return;
    }
    let library = foreign_library();
    let folder = Path::new(library)
        .parent()
        .and_then(Path::to_str)
        .expect("the library is in a folder");
    let mut env = vec![("FOREIGN_LIB", library), ("LD_LIBRARY_PATH", folder)];
    if !jvm_searches_multiarch_folders() {
        env.push(("FOREIGN_HIDE_FOLDERS", "1"));
    }
    assert_fixture_parity_all_modes("ForeignCallLoading", &env);
}

/// Whether this JVM looks for libraries in the host's multiarch folders, as the builds of Debian
/// and Ubuntu do. A compiled program does so on every host that has them, whichever JVM is there.
fn jvm_searches_multiarch_folders() -> bool {
    let settings = oracle::java()
        .args(["-XshowSettings:properties", "-version"])
        .output()
        .expect("run the JVM");
    let settings = String::from_utf8_lossy(&settings.stderr);
    assert!(settings.contains("java.library.path"), "{settings}");
    settings.contains("-linux-gnu/jni")
}

/// A question about a closed library runs none of its code: it neither loads the library again nor
/// unloads it. A JVM crashes there once the library is unloaded, so that half has no JVM to compare
/// with.
#[test]
fn a_closed_library_is_not_loaded_again() {
    let source = fixtures_dir().join("native/foreign_counted.c");
    let library = compile_c_library(&source, "foreigncounted");
    let env = [("FOREIGN_COUNTED", library.as_str())];
    assert_fixture_parity_all_modes("ForeignCallClosed", &env);

    let closed = "java.lang.IllegalStateException: Already closed";
    let foreign = "java.lang.WrongThreadException: Attempted access outside owning thread";
    let expected = format!(
        "constructed\nopen = true\ndestroyed\n\
         closed 'counted_answer' ! {closed}\n\
         closed 'no_such_function' ! {closed}\n\
         closed '' ! {closed}\n\
         closed 'counted_answer' ! {closed}\n\
         or-throw ! {closed}\n\
         before another lookup ! {closed}\n\
         null ! NullPointerException\n\
         known from another thread ! {foreign}\n\
         unknown from another thread ! {foreign}\n\
         done = true\n"
    );
    let env = [
        ("FOREIGN_COUNTED", library.as_str()),
        ("FOREIGN_UNLOADED", "1"),
    ];
    assert_eq!(
        run_fixture_natively("ForeignCallClosed", &env, &[]),
        expected
    );
}

/// The library of the `ForeignFp*` fixtures, which change the floating-point settings.
fn fp_library() -> &'static str {
    static LIBRARY: OnceLock<String> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let source = fixtures_dir().join("native/foreign_fp.c");
        compile_c_library_with(&source, "foreignfp", &["-lm"])
    })
}

/// Each thread and shutdown hook keeps the settings C gave it, through every way of giving way to
/// another thread, and a library's constructors change them as far as they do on a JVM.
#[test]
fn floating_point_settings_stay_with_their_thread_as_on_openjdk() {
    if !on_linux("needs a macOS port: the fixture names ELF libraries")
        || !cfg!(target_arch = "x86_64")
    {
        return;
    }
    let source = fixtures_dir().join("native/foreign_fp_loaded.c");
    let mut loaded = Vec::new();
    for action in 1..=5 {
        let define = format!("-DACTION={action}");
        loaded.push(compile_c_library_with(
            &source,
            &format!("foreignfploaded{action}"),
            &[&define, "-lm"],
        ));
    }
    // The fixture puts the action's number and `.so` after this.
    let prefix = loaded[0]
        .strip_suffix("1.so")
        .expect("a library is named for its action");
    let env = [("FOREIGN_FP", fp_library()), ("FOREIGN_FP_LOADED", prefix)];
    assert_fixture_parity_all_modes("ForeignFpControl", &env);
}

/// The text of a number, the number a text names, and `Math`'s `sin`, `cos` and `tan` do not
/// follow settings that C changed. A JVM misreads a decimal under another rounding mode, and hands
/// its x87 word and a carrier's settings to other threads, so there is no JVM to compare with.
#[test]
fn number_text_and_trigonometry_keep_their_results_after_c_changed_the_settings() {
    if !on_linux("needs a macOS port: the fixture names ELF libraries")
        || !cfg!(target_arch = "x86_64")
    {
        return;
    }
    let env = [("FOREIGN_FP", fp_library())];
    for opt in [OptConfig::all_enabled(), OptConfig::disabled()] {
        assert_eq!(
            run_fixture_natively_with("ForeignFpOwn", opt, &env, &[]),
            "down: 0 of true differ\n\
             up: 0 of true differ\n\
             zero: 0 of true differ\n\
             flush: 0 of true differ\n\
             a new thread reads 0\n\
             another reads 0\n\
             the virtual thread that changed reads 1\n\
             main reads 0\n"
        );
    }
}

/// A call to C may write any native memory, has effects every time it is made, and is made where
/// the program makes it.
#[test]
fn the_optimizer_keeps_every_call_to_c() {
    assert_fixture_parity_all_modes("ForeignCallOptimizer", &foreign_env());
}

/// Loops of calls to C check once what a call cannot change, and still throw at the call a JVM
/// throws at.
#[test]
fn a_loop_of_calls_to_c_throws_where_a_jvm_does() {
    assert_fixture_parity_all_modes("ForeignCallLoop", &foreign_env());
}

#[test]
fn a_loop_of_calls_to_c_sees_what_a_callback_changed() {
    if !CALLBACKS {
        return;
    }
    let [upcalls] = upcall_env();
    let [calls] = foreign_env();
    assert_fixture_parity_all_modes("ForeignUpcallLoop", &[upcalls, calls]);
}

#[test]
fn a_loop_of_calls_to_c_sees_an_arena_that_a_shutdown_hook_closed() {
    assert_fixture_parity_all_modes("ForeignCallHookClose", &foreign_env());
}

/// How one run of `ForeignCallSignals` is to end.
enum SignalledEnd {
    /// The signal's shutdown ran to its end, or ended the program at once.
    Status(libc::c_int),
    /// The signal ended a program that waits in the call to C on the line that ends in `marker`,
    /// in `method`, and the program says so.
    NamesCall {
        signal: libc::c_int,
        method: &'static str,
        marker: &'static str,
    },
    /// The signal ended a program that waits for a library to load, and the program says so.
    Loading(libc::c_int),
    /// The program kept waiting until the test killed it.
    Waits,
}

/// With a hook, a stop signal that finds a program in a call to C waits for the call to return,
/// and one that follows before Java has run again ends the program, naming the call. A call that
/// returns in between, and a signal that finds no call to C, change nothing. A JVM runs its hooks
/// on another thread while C runs, so only the program without a hook has a JVM to compare with.
#[test]
fn a_later_signal_ends_a_program_whose_call_to_c_has_not_returned() {
    use SignalledEnd::{Loading, NamesCall, Status, Waits};
    use Step::{Await, Input, Kill, Signal};
    use libc::{SIGINT, SIGTERM};

    if !on_linux("needs a macOS port: the runtime watches for signals in calls to C on Linux") {
        return;
    }
    let signals = compile_c_library(
        &fixtures_dir().join("native/foreign_signals.c"),
        "foreignsignals_observed",
    );
    let hangs = compile_c_library(
        &fixtures_dir().join("native/foreign_hangs.c"),
        "foreignhangs",
    );
    let source = fs::read_to_string(fixtures_dir().join("ForeignCallSignals.java"))
        .expect("read the fixture");
    let fixture = ModalFixture::new("ForeignCallSignals");
    let line_of = |marker: &str| {
        1 + source
            .lines()
            .position(|line| line.ends_with(marker))
            .expect("the fixture marks the call")
    };

    let returned = "in C\nreturned\nhook\nhook done\n";
    let twice = || {
        vec![
            Await("in C"),
            Signal(SIGINT),
            Await("handled INT"),
            Signal(SIGTERM),
        ]
    };
    let stuck_in_main = |marker| NamesCall {
        signal: SIGTERM,
        method: "main",
        marker,
    };
    let cases = [
        (
            "gcBoth",
            vec![
                Await("collecting"),
                Signal(SIGINT),
                Await("handled INT"),
                Signal(SIGTERM),
                Await("handled TERM"),
                Input("x"),
            ],
            "allocated 32000000\ncollecting\ncollected\nreturned\nhook\nhook done\n",
            Status(SIGINT),
        ),
        (
            "gcBetween",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Input("x"),
                Await("collecting"),
                Signal(SIGTERM),
                Await("handled TERM"),
                Input("y"),
            ],
            "allocated 32000000\nin C\ncollecting\ncollected\nreturned\nhook\nhook done\n",
            Status(SIGINT),
        ),
        (
            "equal",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Signal(SIGINT),
            ],
            "in C\n",
            NamesCall {
                signal: SIGINT,
                method: "main",
                marker: "// equal in main",
            },
        ),
        (
            "merged",
            vec![
                Await("blocked"),
                Signal(SIGINT),
                Signal(SIGINT),
                Input("x"),
                Await("handled INT"),
                Await("in C"),
                Signal(SIGTERM),
            ],
            "blocked\nin C\n",
            stuck_in_main("// merged in main"),
        ),
        (
            "unhooked",
            vec![Await("in C"), Signal(SIGINT)],
            "in C\n",
            Status(SIGINT),
        ),
        (
            "once",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Input("x"),
            ],
            returned,
            Status(SIGINT),
        ),
        (
            "stuck",
            vec![Await("in C"), Signal(SIGINT), Await("handled INT"), Kill],
            "in C\n",
            Waits,
        ),
        (
            "stuck",
            twice(),
            "in C\n",
            stuck_in_main("// stuck in main"),
        ),
        ("deep", twice(), "in C\n", stuck_in_main("// deep in main")),
        ("loading", twice(), "in C\n", Loading(SIGTERM)),
        // Signals that a thread of C's own sends, to the process and to itself.
        ("threadOnce", vec![], returned, Status(SIGINT)),
        ("directedOnce", vec![], returned, Status(SIGINT)),
        ("thread", vec![], "in C\n", stuck_in_main("// sent in main")),
        (
            "directed",
            vec![],
            "in C\n",
            stuck_in_main("// sent to itself in main"),
        ),
        // The call returns between the two signals, so the second finds a hook's short call. A
        // line is awaited again only after another, or the wait for it would end at once.
        (
            "between",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Input("x"),
                Await("hook"),
                Await("in C"),
                Signal(SIGTERM),
                Await("handled TERM"),
                Input("y"),
            ],
            "in C\nreturned\nhook\nin C\nhook done\n",
            Status(SIGINT),
        ),
        (
            "betweenStuck",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Input("x"),
                Await("hook"),
                Await("in C"),
                Input("y"),
                Await("again"),
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Signal(SIGTERM),
            ],
            "in C\nreturned\nhook\nin C\nagain\nin C\n",
            NamesCall {
                signal: SIGTERM,
                method: "hook",
                marker: "// stuck in the hook",
            },
        ),
        // `exit` began this shutdown, so the first signal is the one that waits.
        (
            "exitStuck",
            twice(),
            "hook\nin C\n",
            NamesCall {
                signal: SIGTERM,
                method: "hook",
                marker: "// stuck at exit",
            },
        ),
        // Two signals while a hook waits for input, outside C.
        (
            "javaHook",
            vec![
                Await("in C"),
                Signal(SIGINT),
                Await("handled INT"),
                Input("x"),
                Await("hook"),
                Signal(SIGINT),
                Await("handled INT"),
                Signal(SIGTERM),
                Await("handled TERM"),
                Input("y"),
            ],
            "in C\nreturned\nhook\nread 121\nhook done\n",
            Status(SIGINT),
        ),
        // Two signals while library code runs with no poll.
        (
            "library",
            vec![
                Await("sorting allocation"),
                Signal(SIGINT),
                Await("handled INT"),
                Signal(SIGTERM),
                Await("handled TERM"),
                Input("x"),
            ],
            "sorting\nsorting allocation\nsorted 999\nreturned\nhook\nhook done\n",
            Status(SIGINT),
        ),
    ];

    let with_libraries = |mut cmd: Command| {
        cmd.env("FOREIGN_SIGNALS", &signals)
            .env("FOREIGN_HANGS", &hangs);
        cmd
    };
    for (label, exe) in &fixture.exes {
        use std::os::unix::process::ExitStatusExt;
        let mut cmd =
            with_libraries(fixture.command(Some(Compiled::Binary(label, exe)), "stuck", &[]));
        cmd.env("LD_PRELOAD", &signals)
            .env("SIGNAL_BEFORE_MAIN", label);
        allow_preload(&mut cmd);
        let ran = cmd.test_output(&format!("stop before runtime setup ({label})"));
        assert_eq!(ran.status.signal(), Some(SIGTERM), "{ran:?}");
        assert!(ran.stdout.is_empty() && ran.stderr.is_empty(), "{ran:?}");
    }
    std::thread::scope(|scope| {
        let runs: Vec<_> = cases
            .iter()
            .map(|(mode, steps, printed, end)| {
                let (fixture, with_libraries, line_of) = (&fixture, &with_libraries, &line_of);
                let signals = &signals;
                scope.spawn(move || {
                    use std::os::unix::process::ExitStatusExt;

                    if *mode == "unhooked" {
                        let what = format!("{mode} on the JVM");
                        let cmd = with_libraries(fixture.command(None, mode, &[]));
                        let jvm = signalled_process(cmd, steps, &what);
                        assert_eq!(String::from_utf8_lossy(&jvm.stdout), *printed, "{what}");
                        assert_eq!(jvm.status.code(), Some(128 + SIGINT), "{what}");
                    }
                    let jit = matches!(*mode, "once" | "stuck");
                    for how in fixture.compiled(jit) {
                        let what = fixture.what(how, mode);
                        let mut cmd = with_libraries(fixture.command(Some(how), mode, &[]));
                        if mode.starts_with("gc") || *mode == "library" {
                            cmd.env("LD_PRELOAD", signals);
                            allow_preload(&mut cmd);
                        }
                        let (stdout, ran) =
                            test_program::signalled_output(&cmd, &what, |out, input, stop, to| {
                                follow_steps(out, input, to, stop, steps)
                            });
                        // The observer's delivery acknowledgments are consumed by the steps above.
                        let stdout = String::from_utf8_lossy(&stdout)
                            .replace("handled INT\n", "")
                            .replace("handled TERM\n", "");
                        let stderr = String::from_utf8_lossy(&ran.stderr);
                        assert_eq!(stdout, *printed, "{what}: {stderr}");
                        let (status, said) = match *end {
                            Status(signal) => (Some(128 + signal), String::new()),
                            NamesCall {
                                signal,
                                method,
                                marker,
                            } => (
                                Some(128 + signal),
                                format!(
                                    "brolgac: call to C has not returned: ForeignCallSignals.\
                                     {method}(ForeignCallSignals.java:{})\n",
                                    line_of(marker)
                                ),
                            ),
                            Loading(signal) => (
                                Some(128 + signal),
                                "brolgac: call to C has not returned: loading a library\n"
                                    .to_owned(),
                            ),
                            Waits => {
                                assert_eq!(ran.status.signal(), Some(libc::SIGKILL), "{what}");
                                (None, String::new())
                            }
                        };
                        assert_eq!(ran.status.code(), status, "{what}: {stderr}");
                        assert_eq!(stderr, said, "{what}");
                    }
                })
            })
            .collect();
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A stop signal that finds a callback running waits until C has returned, and one that follows
/// before then ends the program, naming the call. A JVM runs its hooks while C runs, so only the
/// program without a hook has a JVM to compare with.
#[test]
fn a_later_signal_ends_a_program_that_stays_in_a_callback() {
    use SignalledEnd::{NamesCall, Status, Waits};
    use Step::{Await, Input, Kill, Settle, Signal};
    use libc::{SIGINT, SIGTERM};

    if !on_linux("needs a macOS port: the runtime watches for signals in calls to C on Linux")
        || !CALLBACKS
    {
        return;
    }
    let env = upcall_env();
    let source = fs::read_to_string(fixtures_dir().join("ForeignUpcallSignals.java"))
        .expect("read the fixture");
    let fixture = ModalFixture::new("ForeignUpcallSignals");
    let line_of = |marker: &str| {
        1 + source
            .lines()
            .position(|line| line.ends_with(marker))
            .expect("the fixture marks the call")
    };

    let started = "in the callback\n";
    let once = || vec![Await("in the callback"), Signal(SIGINT), Settle, Input("x")];
    let twice = || {
        vec![
            Await("in the callback"),
            Signal(SIGINT),
            Settle,
            Signal(SIGTERM),
        ]
    };
    let stuck = |method, marker| NamesCall {
        signal: SIGTERM,
        method,
        marker,
    };
    let cases = [
        (
            "unhooked",
            vec![Await("in the callback"), Signal(SIGINT)],
            started,
            Status(SIGINT),
        ),
        (
            "spin",
            once(),
            "in the callback\ncallback done Item[key=7, name=kept]\nreturned\nhook\nhook done\n",
            Status(SIGINT),
        ),
        (
            "read",
            once(),
            "in the callback\ncallback done\nreturned\nhook\nhook done\n",
            Status(SIGINT),
        ),
        (
            "late",
            once(),
            "in the callback\ncallback done\nread true\nrefused: Shutdown in progress\n\
             returned\nhook\nhook done\n",
            Status(SIGINT),
        ),
        (
            "spin",
            vec![Await("in the callback"), Signal(SIGINT), Settle, Kill],
            started,
            Waits,
        ),
        ("spin", twice(), started, stuck("main", "// stuck spinning")),
        ("read", twice(), started, stuck("main", "// stuck reading")),
        (
            "quick",
            twice(),
            started,
            stuck("main", "// stuck between callbacks"),
        ),
        ("sleeps", twice(), started, stuck("main", "// stuck asleep")),
        (
            "after",
            twice(),
            started,
            stuck("main", "// stuck after the callback"),
        ),
        (
            "nested",
            twice(),
            started,
            stuck("nested", "// stuck in the callback"),
        ),
        ("thread", twice(), started, stuck("call", "// through call")),
        (
            "virtual",
            twice(),
            started,
            stuck("call", "// through call"),
        ),
        // `exit` began this shutdown, so the first signal is the one that waits.
        (
            "exit",
            twice(),
            "hook\nin the callback\n",
            stuck("call", "// through call"),
        ),
    ];

    std::thread::scope(|scope| {
        let runs: Vec<_> = cases
            .iter()
            .map(|(mode, steps, printed, end)| {
                let (fixture, env, line_of) = (&fixture, &env, &line_of);
                scope.spawn(move || {
                    use std::os::unix::process::ExitStatusExt;

                    let with_library = |mut cmd: Command| {
                        cmd.envs(*env);
                        cmd
                    };
                    if *mode == "unhooked" {
                        let what = format!("{mode} on the JVM");
                        let cmd = with_library(fixture.command(None, mode, &[]));
                        let jvm = signalled_process(cmd, steps, &what);
                        assert_eq!(String::from_utf8_lossy(&jvm.stdout), *printed, "{what}");
                        assert_eq!(jvm.status.code(), Some(128 + SIGINT), "{what}");
                    }
                    for how in fixture.compiled(*mode == "spin") {
                        let what = fixture.what(how, mode);
                        let cmd = with_library(fixture.command(Some(how), mode, &[]));
                        let (stdout, ran) =
                            test_program::signalled_output(&cmd, &what, |out, input, stop, to| {
                                follow_steps(out, input, to, stop, steps)
                            });
                        let stdout = String::from_utf8_lossy(&stdout);
                        let stderr = String::from_utf8_lossy(&ran.stderr);
                        assert_eq!(stdout, *printed, "{what}: {stderr}");
                        let (status, said) = match *end {
                            Status(signal) => (Some(128 + signal), String::new()),
                            NamesCall {
                                signal,
                                method,
                                marker,
                            } => (
                                Some(128 + signal),
                                format!(
                                    "brolgac: call to C has not returned: ForeignUpcallSignals.\
                                     {method}(ForeignUpcallSignals.java:{})\n",
                                    line_of(marker)
                                ),
                            ),
                            Waits => {
                                assert_eq!(ran.status.signal(), Some(libc::SIGKILL), "{what}");
                                (None, String::new())
                            }
                            SignalledEnd::Loading(_) => unreachable!("no case loads a library"),
                        };
                        assert_eq!(ran.status.code(), status, "{what}: {stderr}");
                        assert_eq!(stderr, said, "{what}");
                    }
                })
            })
            .collect();
        for run in runs {
            join_rethrowing(run);
        }
    });
}

/// A JVM crashes where C runs out of stack, so there is no JVM to compare with.
#[test]
fn c_has_a_megabyte_of_stack_on_every_thread() {
    let expected: String = [
        "main",
        "thread",
        "small thread",
        "virtual thread",
        "thread of a thread",
        "main again",
    ]
    .iter()
    .map(|at| format!("{at} 2048 2048 true\n"))
    .collect();
    assert_eq!(
        run_fixture_natively("ForeignCallStack", &foreign_env(), &[]),
        expected
    );
}

/// One C type as the generated programs of [`many_signatures`] write it.
struct CKind {
    c: &'static str,
    java: &'static str,
    layout: &'static str,
}

const C_KINDS: [CKind; 9] = {
    const fn kind(c: &'static str, java: &'static str, layout: &'static str) -> CKind {
        CKind { c, java, layout }
    }
    [
        kind("_Bool", "boolean", "JAVA_BOOLEAN"),
        kind("int8_t", "byte", "JAVA_BYTE"),
        kind("uint16_t", "char", "JAVA_CHAR"),
        kind("int16_t", "short", "JAVA_SHORT"),
        kind("int32_t", "int", "JAVA_INT"),
        kind("int64_t", "long", "JAVA_LONG"),
        kind("float", "float", "JAVA_FLOAT"),
        kind("double", "double", "JAVA_DOUBLE"),
        kind("void *", "MemorySegment", "ADDRESS"),
    ]
};

/// A C file with one function of each signature, which folds what it receives into a number, and
/// a Java program that calls them all and prints that number and what each returns. The
/// signatures are a few long ones and then random ones from `seed`.
fn many_signatures(seed: u64) -> (String, String) {
    let mut state = seed;
    let mut random = move || {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Indices into `C_KINDS`: more of one class than there are registers for it, the classes
    // mixed, and narrow values that end up on the stack.
    let repeated = |kinds: &[usize], times: usize| kinds.repeat(times);
    let mut signatures: Vec<(Vec<usize>, Option<usize>)> = vec![
        (repeated(&[4], 20), Some(5)),
        (repeated(&[5], 20), Some(4)),
        (repeated(&[6], 20), Some(6)),
        (repeated(&[7], 20), Some(7)),
        (repeated(&[5, 7], 20), Some(5)),
        (repeated(&[4, 6], 20), Some(7)),
        (repeated(&[0, 1, 2, 3], 8), Some(1)),
        (repeated(&[1, 6, 3, 7, 0, 8, 2], 6), Some(8)),
        (repeated(&[7, 5], 60), None),
        (repeated(&[1], 240), Some(3)),
    ];
    for _ in 0..100 {
        let count = usize::try_from(random() % 31).expect("a small number");
        let mut kind = || usize::try_from(random() % 9).expect("a small number");
        let params = (0..count).map(|_| kind()).collect();
        let result = kind();
        let result = (random() % 10 != 0).then_some(result);
        signatures.push((params, result));
    }

    let mut c = String::from(
        "#include <stdint.h>\n#include <string.h>\n\
         static uint64_t last;\n\
         uint64_t last_received(void) { return last; }\n\
         void *as_pointer(uint64_t value) { return (void *) (uintptr_t) value; }\n\
         static uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3u; }\n\
         static uint64_t of_float(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }\n\
         static uint64_t of_double(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }\n",
    );
    let mut methods = String::new();
    let mut calls = String::new();
    for (number, (params, result)) in signatures.iter().enumerate() {
        let c_result = result.map_or("void", |r| C_KINDS[r].c);
        let c_params: Vec<String> = params
            .iter()
            .enumerate()
            .map(|(i, &k)| format!("{} a{i}", C_KINDS[k].c))
            .collect();
        let c_params = if c_params.is_empty() {
            "void".to_owned()
        } else {
            c_params.join(", ")
        };
        c.push_str(&format!(
            "{c_result} s{number}({c_params}) {{\n    uint64_t h = 0xcbf29ce484222325u;\n"
        ));
        for (i, &k) in params.iter().enumerate() {
            let value = match C_KINDS[k].java {
                "float" => format!("of_float(a{i})"),
                "double" => format!("of_double(a{i})"),
                "MemorySegment" => format!("(uint64_t) (uintptr_t) a{i}"),
                _ => format!("(uint64_t) (int64_t) a{i}"),
            };
            c.push_str(&format!("    h = mix(h, {value});\n"));
        }
        c.push_str("    last = h;\n");
        if let Some(r) = *result {
            let value = match C_KINDS[r].java {
                "boolean" => "(h >> 40) & 1",
                "long" => "(int64_t) h",
                "float" => "(float) (h >> 44) / 16.0f",
                "double" => "(double) (h >> 14) / 8.0",
                "MemorySegment" => "(void *) (uintptr_t) (h >> 32)",
                _ => "(h >> 32)",
            };
            c.push_str(&format!("    return {value};\n"));
        }
        c.push_str("}\n");

        let args: Vec<String> = params
            .iter()
            .map(|&k| {
                let bits = random();
                match C_KINDS[k].java {
                    "boolean" => (bits & 1 == 1).to_string(),
                    "byte" => format!("(byte) {}", bits as i8),
                    "char" => format!("(char) {}", bits as u16),
                    "short" => format!("(short) {}", bits as i16),
                    "int" => (bits as i32).to_string(),
                    "long" => format!("{}L", bits as i64),
                    "float" => format!("{:?}f", f64::from(bits as i32 >> 8) / 64.0),
                    "double" => format!("{:?}", (bits as i64 >> 22) as f64 / 1024.0),
                    _ => format!("at({}L)", bits >> 20),
                }
            })
            .collect();
        let layouts: Vec<&str> = params.iter().map(|&k| C_KINDS[k].layout).collect();
        let descriptor = match *result {
            None => format!("FunctionDescriptor.ofVoid({})", layouts.join(", ")),
            Some(r) => {
                let mut all = vec![C_KINDS[r].layout];
                all.extend(layouts);
                format!("FunctionDescriptor.of({})", all.join(", "))
            }
        };
        // Every other function is passed to the call instead of bound into the handle.
        let (handle, args) = if number % 2 == 0 {
            (
                format!("LINKER.downcallHandle(find(\"s{number}\"), {descriptor})"),
                args,
            )
        } else {
            let mut passed = vec![format!("find(\"s{number}\")")];
            passed.extend(args);
            (format!("LINKER.downcallHandle({descriptor})"), passed)
        };
        let call = format!("f.invokeExact({})", args.join(",\n                "));
        let (call, printed) = match result.map(|r| C_KINDS[r].java) {
            None => (call, "\"\""),
            Some("MemorySegment") => (
                format!("MemorySegment r = (MemorySegment) {call}"),
                "r.address()",
            ),
            Some(java) => (format!("{java} r = ({java}) {call}"), "r"),
        };
        methods.push_str(&format!(
            "    static void s{number}() throws Throwable {{\n        \
             MethodHandle f = {handle};\n        {call};\n        \
             System.out.println(\"s{number} \" + {printed} + \" \" + (long) LAST.invokeExact());\n    \
             }}\n"
        ));
        calls.push_str(&format!("        s{number}();\n"));
    }
    let java = format!(
        "import java.lang.foreign.*;\n\
         import java.lang.invoke.MethodHandle;\n\
         import java.nio.file.Path;\n\
         import static java.lang.foreign.ValueLayout.*;\n\n\
         public class ForeignCallMany {{\n    \
         static final Linker LINKER = Linker.nativeLinker();\n    \
         static final SymbolLookup LIB = SymbolLookup.libraryLookup(\n            \
         Path.of(System.getenv(\"FOREIGN_LIB\")), Arena.global());\n    \
         static MemorySegment find(String name) {{ return LIB.findOrThrow(name); }}\n    \
         static final MethodHandle LAST =\n            \
         LINKER.downcallHandle(find(\"last_received\"), FunctionDescriptor.of(JAVA_LONG));\n    \
         static final MethodHandle AS_POINTER = LINKER.downcallHandle(\n            \
         find(\"as_pointer\"), FunctionDescriptor.of(ADDRESS, JAVA_LONG));\n    \
         static MemorySegment at(long value) throws Throwable {{\n        \
         return (MemorySegment) AS_POINTER.invokeExact(value);\n    }}\n\
         {methods}    \
         public static void main(String[] args) throws Throwable {{\n{calls}    }}\n}}\n"
    );
    (c, java)
}

/// Any number of arguments of mixed types arrives as it does from a JVM, in registers and on the
/// stack.
#[test]
fn calls_to_c_with_many_arguments_match_openjdk() {
    let (c, java) = many_signatures(0x0605_0379);
    let folder = TempDir::new().expect("a temporary folder");
    let c_file = folder.path().join("many.c");
    fs::write(&c_file, c).expect("write the C file");
    let java_file = folder.path().join("ForeignCallMany.java");
    fs::write(&java_file, java).expect("write the Java file");
    let library = compile_c_library(&c_file, "foreignmany");
    let classes = folder.path().join("classes");
    fs::create_dir(&classes).expect("create the class folder");
    compile_java_stages(&[vec![java_file]], &classes);
    assert_class_dir_parity_all_modes(
        &classes,
        "ForeignCallMany",
        &[("FOREIGN_LIB", &library)],
        None,
    );
}

#[test]
fn a_struct_by_value_is_refused_when_the_handle_is_made() {
    let printed = run_fixture_natively("ForeignCallRefused", &[], &[]);
    let lines: Vec<&str> = printed.lines().collect();
    assert_eq!(lines.len(), 3, "{printed}");
    for line in lines {
        assert!(
            line.starts_with("brolgac does not pass structs or unions by value yet (#379): "),
            "{printed}"
        );
    }
}

#[test]
fn a_stream_handler_closed_while_it_publishes_matches_openjdk() {
    assert_fixture_parity_all_modes("LoggingStreamClose", &[]);
}

/// OpenJDK does not start in a deleted folder, so there is no JVM to compare with.
#[test]
fn a_deleted_start_folder_fails_only_what_needs_it() {
    let (workdir, exe) = build_fixture_natively("DeletedStartFolder");
    let gone = workdir.path().join("gone");
    fs::create_dir(&gone).expect("create the folder to delete");
    let out = Command::new("/bin/sh")
        .args(["-c", r#"cd "$1" && rmdir "$1" && exec "$2""#, "sh"])
        .arg(&gone)
        .arg(&exe)
        .test_output("DeletedStartFolder");
    assert!(out.status.success(), "{out:?}");
    let error = "java.lang.Error: Could not determine current working directory";
    let mut expected = vec![format!("os: {}", platform::OS_NAME)];
    for what in [
        "user.dir",
        "user.dir or",
        "absolute",
        "empty",
        "absoluteFile",
        "canonical",
        "toUri",
        "toAbsolutePath",
        "path toUri",
        "toRealPath",
    ] {
        expected.push(format!("{what}: {error}"));
    }
    expected.extend(
        [
            "already absolute: /a /a",
            "exists: false false",
            "write: java.nio.file.NoSuchFileException: a",
            "set: /elsewhere",
        ]
        .map(str::to_owned),
    );
    let printed = String::from_utf8_lossy(&out.stdout);
    assert_eq!(printed.lines().collect::<Vec<_>>(), expected);
}

/// A program that ends with a lock held writes its records wherever the JVM does. Where the JVM
/// waits for good, on a handler's or its stream's monitor, we end with the deadlock report.
#[test]
fn logging_is_closed_with_a_lock_held_like_openjdk() {
    let fixture = ModalFixture::new("LoggingShutdownLocks");
    let mut modes = Vec::new();
    for target in ["out", "custom"] {
        for lock in [
            "Logger.class",
            "logger",
            "root",
            "LogRecord.class",
            "Runtime",
        ] {
            for how in ["exit", "other", "hook"] {
                modes.push(format!("{target} {lock} {how}"));
            }
        }
    }
    modes.extend(
        [
            "custom handler exit",
            "buffered Logger.class exit",
            "buffered System.out exit",
            "printstream Logger.class exit",
            "printstream System.out exit",
        ]
        .map(str::to_owned),
    );
    // A hook runs beside the closing of the handlers, so the lines are compared sorted.
    let sorted = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes);
        let mut lines: Vec<&str> = text.lines().collect();
        lines.sort_unstable();
        lines.join("\n")
    };
    for mode in &modes {
        let run = |how| {
            let what = format!("LoggingShutdownLocks {mode}");
            let mut output = signalled_process(fixture.command(how, mode, &[]), &[], &what);
            output.stdout = sorted(&output.stdout).into_bytes();
            output
        };
        let jvm = run(None);
        for how in fixture.compiled(false) {
            let mut actual = run(Some(how));
            let mut expected = jvm.clone();
            // A hook runs beside the closing: whether its line gets past a closed stream, and
            // whether the handler it adds is closed, are both open.
            if mode.ends_with(" hook") {
                for output in [&mut actual, &mut expected] {
                    let text = String::from_utf8_lossy(&output.stdout);
                    let kept = text
                        .lines()
                        .filter(|line| *line != "hook done" && *line != "tail");
                    output.stdout = kept.collect::<Vec<_>>().join("\n").into_bytes();
                }
            }
            assert_same_output(&fixture.what(how, mode), &actual, &expected);
        }
    }
}

/// `com.sun.net.httpserver`: what a server sends for exact request bytes, byte for byte.
#[test]
fn the_http_server_answers_byte_for_byte_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerWire", &[]);
}

#[test]
fn the_http_server_classes_and_states_match_openjdk() {
    assert_fixture_parity_all_modes("HttpServerApi", &[]);
}

#[test]
fn http_headers_check_and_store_names_and_values_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpHeaders", &[]);
}

#[test]
fn http_basic_authentication_answers_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpBasicAuth", &[]);
}

#[test]
fn the_http_server_answers_many_connections_on_virtual_threads() {
    assert_fixture_parity_all_modes("HttpServerLoad", &[]);
}

/// Every mutator of read-only headers and every documented null check of the package.
#[test]
fn the_http_server_package_refuses_changes_and_nulls_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerChecks", &[]);
}

/// The same checks where OpenJDK returns, though the documentation says to throw.
#[test]
fn the_http_server_package_throws_where_its_documentation_says() {
    let (_folder, program) = build_fixture_natively("HttpServerChecks");
    let run = Command::new(program)
        .arg("strict")
        .test_output("the documented checks");
    let text = String::from_utf8_lossy(&run.stdout);
    assert_eq!(text.lines().count(), 45, "{text}");
    for line in text.lines() {
        let documented =
            if line.starts_with("of ") || line.starts_with("with ") || line.starts_with("request ")
            {
                "UnsupportedOperationException"
            } else {
                "NullPointerException"
            };
        assert!(line.ends_with(&format!(": {documented}")), "{line}\n{text}");
    }
}

#[test]
fn the_http_server_stops_within_its_delay_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerStop", &[]);
}

/// `stop` where OpenJDK waits past the delay, or out of the documented order.
#[test]
fn the_http_server_never_waits_past_the_delay_of_stop() {
    let (_folder, program) = build_fixture_natively("HttpServerStop");
    let race = Command::new(&program)
        .arg("race")
        .test_output("start against stop");
    assert!(race.status.success(), "{race:?}");
    assert_eq!(
        String::from_utf8_lossy(&race.stdout),
        "start against stop: 200 of 200\n"
    );
    let run = Command::new(program)
        .arg("strict")
        .test_output("the stopping server");
    let text = String::from_utf8_lossy(&run.stdout);
    for executor in ["default", "own", "virtual"] {
        for kind in ["latch", "sleep", "read", "write"] {
            for delay in [0, 1] {
                let then = match kind {
                    "read" | "write" => ", the handler got an IOException",
                    _ => "",
                };
                let line = format!("{executor} {kind} stop({delay}) at the delay{then}\n");
                assert!(text.contains(&line), "{line}{text}");
            }
        }
        for line in [
            format!("{executor} stop(30) after the handler true true\n"),
            format!("{executor} second stop(0) at the delay\nits connection is closed true\n"),
            format!("{executor} third stop(3) true\n"),
        ] {
            assert!(text.contains(&line), "{line}{text}");
        }
    }
    assert!(
        text.contains("stop(20) with a request queued behind it, early true\n"),
        "{text}"
    );
    for executor in ["default", "own", "virtual"] {
        for when in ["while waiting", "before"] {
            let line =
                format!("{executor} stop(20) interrupted {when}: early true, interrupted true\n");
            assert!(text.contains(&line), "{line}{text}");
        }
    }
    assert!(
        text.ends_with(
            "never started stop(5) early\nnever started again early\nunbound stop(5) early\n"
        ),
        "{text}"
    );
}

/// What `maxReqTime` and `maxRspTime`, in seconds, cover, and the values that set no limit. The
/// JVM reads them once, so each value is a run of its own, and all runs go at the same time.
#[test]
fn the_http_server_times_requests_and_responses_as_openjdk_does() {
    // The limits are one second, and a request takes longer when each allocation collects.
    if under_gc_stress() {
        return;
    }
    let (folder, program) = build_fixture_natively("HttpServerTimes");
    let classes = folder.path();
    let program = program.as_path();
    let waited = |labels: &[&str], said: &str| -> String {
        labels
            .iter()
            .map(|label| format!("{label}:{said}\n"))
            .collect()
    };
    let failed = " read failed head failed write failed close failed";
    let before_head = " read head failed write failed close failed";
    let before_body = " read head write failed close failed";
    let worked = " read head write close";
    let request = [
        ("unfinished head", ""),
        ("late body", failed),
        ("body read late", failed),
        ("body read late, no executor", failed),
        ("body never read", " head failed"),
        ("body never sent, answered unread", " head"),
        ("late trailer", failed),
        ("slow after reading", worked),
        ("slow with no body", worked),
    ];
    let response = [
        ("slow before the head", before_head),
        ("slow before the head, no executor", before_head),
        ("slow before the body", before_body),
        ("slow before reading a bodyless request", failed),
        ("slow after reading", before_head),
        ("late body is not the response", worked),
        ("slow before reading", worked),
    ];
    let lines = |cases: &[(&str, &str)]| -> String {
        cases
            .iter()
            .map(|(label, said)| waited(&[label], said))
            .collect()
    };
    let unlimited = waited(
        &[
            "late body",
            "body read late",
            "slow before the head",
            "slow before the body",
        ],
        worked,
    );
    let mut runs: Vec<(Vec<&str>, String)> = vec![
        (vec!["request"], lines(&request)),
        (vec!["response"], lines(&response)),
    ];
    for value in [
        "2147483647",
        "4294967297",
        "9223372036854775807",
        "99999999999999999999",
        "0",
        "-1",
    ] {
        runs.push((vec!["both", value], unlimited.clone()));
    }
    let native = |args: &[&str]| {
        let run = Command::new(program)
            .args(args)
            .test_output("the timed server");
        (
            String::from_utf8_lossy(&run.stdout).into_owned(),
            String::from_utf8_lossy(&run.stderr).into_owned(),
        )
    };
    std::thread::scope(|scope| {
        for (args, said) in &runs {
            spawn_in_test(scope, move || {
                let (jvm, (stdout, stderr)) = std::thread::scope(|both| {
                    let jvm = both.spawn(|| {
                        oracle::java()
                            .arg("-cp")
                            .arg(classes)
                            .arg("HttpServerTimes")
                            .args(args)
                            .output()
                            .expect("failed to invoke java")
                    });
                    let ours = native(args);
                    (join_rethrowing(jvm), ours)
                });
                assert!(jvm.status.success(), "{args:?}: {jvm:?}");
                assert_eq!(stdout, String::from_utf8_lossy(&jvm.stdout), "{args:?}");
                assert_eq!(&stderr, said, "{args:?}");
            });
        }
        spawn_in_test(scope, || {
            let (stdout, stderr) = native(&["unread"]);
            assert_eq!(stdout, "answered unread, then slow: nothing early\n");
            assert_eq!(
                stderr,
                "answered unread, then slow: head write failed flush failed\n"
            );
        });
    });
}

/// Which context each spelling of a path reaches, and so which paths pass an authenticator by.
#[test]
fn the_http_server_matches_every_spelling_of_a_path_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerPaths", &[]);
}

/// The single-file fixture's output in all three builds, for output the JVM does not share.
fn assert_native_output_all_modes(class_name: &str, expected: &str) {
    assert_native_output_all_modes_with(class_name, &[], expected);
}

fn assert_native_output_all_modes_with(class_name: &str, env: &[(&str, &str)], expected: &str) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    let folder = workdir.path();
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        folder,
    );
    let mut classes = Vec::new();
    collect_files_with_ext(folder, "class", &mut classes);
    let mut binaries = stdlib_classes().to_vec();
    binaries.extend(
        classes
            .iter()
            .map(|p| fs::read(p).expect("read a fixture class")),
    );
    let mut jit_inputs = classes;
    for (i, bytes) in stdlib_classes().iter().enumerate() {
        let path = folder.join(format!("stdlib_{i}.class"));
        fs::write(&path, bytes).expect("write a library class");
        jit_inputs.push(path);
    }
    let check = |label: &str, command: &mut Command| {
        let run = command
            .envs(env.iter().copied())
            .test_output(&format!("{class_name} {label}"));
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            expected,
            "{label}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    };
    for (label, opt) in [
        ("unoptimized", OptConfig::disabled()),
        ("optimized", OptConfig::all_enabled()),
    ] {
        let program = folder.join(label);
        compile_program_to_executable_with_opts(
            &binaries,
            class_name,
            runtime_staticlib(),
            &program,
            opt,
        )
        .unwrap_or_else(|e| panic!("{label} compilation of {class_name} failed: {e}"));
        check(label, &mut Command::new(program));
    }
    if !jit_repeats_plain_run() {
        check(
            "JIT",
            Command::new(env!("CARGO_BIN_EXE_brolgac"))
                .args(&jit_inputs)
                .args(["--main", class_name, "--run"]),
        );
    }
}

/// How far apart the cuts of `HttpServerPieces` are, where each request costs far more.
fn pieces_step() -> &'static str {
    if under_gc_stress() || under_asan() {
        "32"
    } else {
        "1"
    }
}

/// A head and a chunked body, cut in two and sent byte by byte.
#[test]
fn the_http_server_answers_a_head_in_pieces_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerPieces", &[("HTTP_CUT_STEP", pieces_step())]);
}

/// Each fault and limit, with the head cut in two and sent byte by byte.
#[test]
fn the_http_server_refuses_a_head_in_pieces_as_it_does_a_whole_one() {
    let (_folder, program) = build_fixture_natively("HttpServerPieces");
    let mut command = Command::new(program);
    command.arg("strict");
    // The output is the same at every step.
    command.env("HTTP_CUT_STEP", pieces_step());
    let mut expected =
        include_str!("../../../../tests/fixtures/HttpServerPieces.expected").to_string();
    // Heads of 32 MiB take minutes under ASan.
    if under_asan() {
        command.env("HTTP_LARGE_HEADS", "no");
        expected = expected
            .split_inclusive('\n')
            .filter(|line| !line.contains("from the allowance"))
            .collect();
    }
    let run = command.test_output("the heads in pieces");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        expected,
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Requests behind each other on one connection, cut anywhere, each end at the right byte.
#[test]
fn the_http_server_ends_pipelined_requests_at_the_right_byte_in_pieces() {
    let (_folder, program) = build_fixture_natively("HttpServerPipelined");
    let run = Command::new(program)
        .env("HTTP_CUT_STEP", pieces_step())
        .test_output("pipelined requests in pieces");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        include_str!("../../../../tests/fixtures/HttpServerPipelined.expected"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Status codes, lengths, lists, versions, trailers and folds. The expected output was read line
/// by line against RFC 9110 and 9112.
#[test]
fn the_http_server_sends_and_reads_messages_as_the_rfcs_say() {
    assert_native_output_all_modes(
        "HttpServerMessages",
        include_str!("../../../../tests/fixtures/HttpServerMessages.expected"),
    );
}

/// Each pair of threads on one exchange, and a context changed while requests read it.
#[test]
fn the_http_server_keeps_one_response_whole_across_threads() {
    let (_folder, program) = build_fixture_natively("HttpServerThreads");
    let run = Command::new(program).test_output("the shared exchanges");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        include_str!("../../../../tests/fixtures/HttpServerThreads.expected"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Each way an exchange ends, with its connection leaving before and after it: the server then
/// holds nothing, as it says itself through `TestHooks`.
#[test]
fn the_http_server_holds_nothing_once_its_exchanges_are_over() {
    let folder = javac_class_dir(&[
        fixtures_dir().join("httpserver/HttpServerHolds.java"),
        fixtures_dir().join("tasks/jvm/brolga/internal/TestHooks.java"),
    ]);
    let mut paths = Vec::new();
    collect_files_with_ext(folder.path(), "class", &mut paths);
    paths.retain(|p| !p.starts_with(folder.path().join("brolga")));
    let mut binaries = stdlib_classes().to_vec();
    binaries.extend(
        paths
            .iter()
            .map(|p| fs::read(p).expect("read a fixture class")),
    );
    let program = folder.path().join("HttpServerHolds");
    compile_program_to_executable_with_opts(
        &binaries,
        "HttpServerHolds",
        runtime_staticlib(),
        &program,
        OptConfig::all_enabled(),
    )
    .unwrap_or_else(|e| panic!("HttpServerHolds compilation failed: {e}"));
    let run = Command::new(program).test_output("the held exchanges");
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "{text}{run:?}");
    let (last, cases) = text
        .trim_end()
        .rsplit_once('\n')
        .map(|(cases, last)| (last, cases))
        .expect("many lines");
    assert_eq!(last, "ends with a handler running and a request waiting");
    for line in cases.lines() {
        assert!(line.ends_with(": nothing held"), "{line}\n{text}");
    }
    assert_eq!(cases.lines().count(), 76, "{text}");
}

/// The floor rate's cap, kept connections, trailer limits and draining connections. The waits
/// are shortened through `TestHooks`, so the fixture compiles against a stand-in for it.
#[test]
fn the_http_server_bounds_what_a_client_can_hold() {
    let folder = javac_class_dir(&[
        fixtures_dir().join("httpserver/HttpServerFloor.java"),
        fixtures_dir().join("tasks/jvm/brolga/internal/TestHooks.java"),
    ]);
    let mut paths = Vec::new();
    collect_files_with_ext(folder.path(), "class", &mut paths);
    paths.retain(|p| !p.starts_with(folder.path().join("brolga")));
    let mut binaries = stdlib_classes().to_vec();
    binaries.extend(
        paths
            .iter()
            .map(|p| fs::read(p).expect("read a fixture class")),
    );
    let program = folder.path().join("HttpServerFloor");
    compile_program_to_executable_with_opts(
        &binaries,
        "HttpServerFloor",
        runtime_staticlib(),
        &program,
        OptConfig::all_enabled(),
    )
    .unwrap_or_else(|e| panic!("HttpServerFloor compilation failed: {e}"));
    // The large trailers are 100 MB, which take minutes under ASan.
    let mut command = Command::new(program);
    let large = if under_asan() {
        command.env("HTTP_LARGE_HEADS", "no");
        ""
    } else {
        "a line without end, no header limit: failed, too many large request heads at once\n\
         trailers count against what all may hold: true\n"
    };
    let run = command.test_output("the bounded server");
    let expected = format!(
        "a request that stalls after 16 MB is given up true\n\
         a response that stalls after 16 MB is given up true\n\
         kept, later: 100 then 200\n\
         kept, later: 404\n\
         kept, later: 400\n\
         one trailer line within the limit: read\n\
         two lines past it together: failed, malformed chunked body\n\
         201 trailer fields: failed, too many trailer fields\n\
         {large}\
         jdk.httpserver.maxConnections 1 while one drains: it goes on with 200, the other got nothing\n\
         sun.net.httpserver.maxIdleConnections 1 while one drains: it goes on with 200, the other got 200 then 200\n"
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        expected,
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// Requests given up in a queue let go of their memory, and what stays of them holds a place.
#[test]
fn the_http_server_lets_go_of_requests_given_up_in_a_queue() {
    assert_native_output_all_modes(
        "HttpServerHeld",
        "20 MB of heads expired in two queues, and are let go true\n\
         then both answer true\n\
         no executor: two expired in the queue, a new connection is refused false\n\
         no executor: with a handler running, stop returned in time true\n\
         pool of one: two expired in the queue, a new connection is refused true\n\
         pool of one: released, then answers true\n\
         pool of one: with requests expired in the queue, stop returned in time true\n",
    );
}

/// Dropped tasks are noticed by collections the server causes, and kept ones stay.
#[test]
fn the_http_server_notices_tasks_the_executor_dropped() {
    assert_native_output_all_modes(
        "HttpServerDropped",
        "dropped, expired: nothing, nothing\n\
         then answers true\n\
         waiting, the other task dropped: 204, nothing, 204\n\
         dropped, clients gone: then answers true\n\
         dropped, clients waiting: then answers true, they got nothing, nothing\n\
         dropped, and the program collects: nothing\n\
         waiting, the other task run late: 204, nothing, 204\n\
         kept: full true, still waiting, run 204\n\
         all begun: full true, no collection true\n\
         full with a task waiting: collects, seldom true\n\
         an Error: nothing, the executor got from the handler\n\
         run twice at once: 20 answered, 20 runs\n",
    );
}

/// What an executor does with a task, how a handler ends and answers from another thread.
#[test]
fn the_http_server_treats_executors_and_handlers_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerExecutors", &[]);
}

/// A write past the stated length, and a body left short.
#[test]
fn the_http_server_refuses_a_write_past_the_length_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpServerTooMany", &[]);
}

/// A short body whose `close` failure the handler catches: OpenJDK leaves the client waiting.
#[test]
fn the_http_server_closes_on_a_short_body_the_handler_catches() {
    let (_folder, program) = build_fixture_natively("HttpServerTooMany");
    let run = Command::new(program)
        .arg("waits")
        .test_output("the short bodies");
    let text = String::from_utf8_lossy(&run.stdout);
    // 2 ways to fall short one byte at a time, 6 by each array method.
    assert_eq!(text.matches("\n  <closed>\n").count(), 14, "{text}");
    assert_eq!(
        text.matches("close=insufficient bytes written to stream")
            .count(),
        14,
        "{text}"
    );
}

/// `Headers.of` refuses every change.
#[test]
fn http_headers_of_refuses_every_change_as_openjdk_does() {
    assert_fixture_parity_all_modes("HttpHeadersFixed", &[]);
}

/// Handlers that outlive their connection or their exchange still count against the limits.
#[test]
fn the_http_server_counts_handlers_that_outlive_their_connections() {
    // The large heads are 38 MB, which take minutes under ASan.
    let (env, heads): (&[_], _) = if under_asan() {
        (&[("HTTP_LARGE_HEADS", "no")], "")
    } else {
        (
            &[],
            "heads that handlers keep stay counted true\n\
             released, another is read true\n",
        )
    };
    let expected = format!(
        "two handlers outlive their connections, a new one is refused true\n\
         released, then answers true\n\
         with handlers that outlive their connections, stop returned in time true\n\
         started, then thrown: nothing, a new one is refused true, stop waited for it true\n\
         kept: 204, then still waiting, released 204\n\
         with a request waiting for a place, stop returned in time true, it got nothing\n\
         {heads}"
    );
    assert_native_output_all_modes_with("HttpServerOutlived", env, &expected);
}

/// The server refuses requests that two servers in a row could read differently (RFC 9112), and
/// response headers that would end a line.
#[test]
fn the_http_server_refuses_ambiguous_requests_and_split_answers() {
    let (_folder, program) = build_fixture_natively("HttpServerWire");
    let run = Command::new(program)
        .arg("strict")
        .test_output("the refusing server");
    let text = String::from_utf8_lossy(&run.stdout);
    let refused = text
        .matches(" -> HTTP/1.1 400 Bad Request answers 1")
        .count();
    // 12 heads that are invalid, 9 lone line feeds or carriage returns in a head, 9 in a chunked
    // body and 16 malformed chunk extensions.
    assert_eq!(refused, 46, "{text}");
    assert!(text.contains("path=/echo body=hi"), "blanks: {text}");
    assert!(
        text.contains("handler: read failed, code 400")
            && text.contains("handler: IOException stream is closed"),
        "{text}"
    );
    assert!(text.contains("path=/echo body=hello"), "trailers: {text}");
    assert!(text.contains("X-later: 1  Injected: yes"), "{text}");
    assert!(!text.contains("\n  Injected"), "{text}");
    assert!(
        text.contains("handler: IOException invalid response header name"),
        "{text}"
    );
    assert!(
        text.contains("handler: IOException insufficient bytes written to stream"),
        "{text}"
    );
}

/// The limits against slow, silent and greedy clients, most of which the JVM does not have.
#[test]
fn the_http_server_gives_up_slow_silent_and_greedy_clients() {
    let (_folder, program) = build_fixture_natively("HttpServerLimits");
    // The large heads are 60 MB, which take minutes under ASan.
    let mut command = Command::new(program);
    let large = if under_asan() {
        command.env("HTTP_LARGE_HEADS", "no");
        ""
    } else {
        "answers beside many large heads true\n"
    };
    let run = command.test_output("the limited server");
    let expected = format!(
        "an idle connection ends true\n\
         an unfinished head ends true\n\
         an unfinished body ends true\n\
         its handler was told\n\
         a client that reads nothing is given up\n\
         a head past the size limit ends true\n\
         a head line without end ends true\n\
         {large}\
         answers beside more silent clients than it keeps true\n\
         stopped\n"
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        expected,
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn a_stop_signal_during_concatenation_conversion_keeps_strings_rooted() {
    assert_signal_parity(
        &ModalFixture::new("ConcatSignal"),
        &[SignalCase {
            jit: true,
            ..when_ready("convert", libc::SIGTERM)
        }],
    );
}
