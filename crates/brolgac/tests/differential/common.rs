//! Helpers shared by more than one test module.

use std::{
    collections::HashSet,
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
    thread::{Scope, ScopedJoinHandle},
};

use brolgac::{
    Assertions, CompileArtifacts, CompilerError, OptConfig, ProgramSettings, ProofChecks, Symbols,
};
use tempfile::TempDir;

use crate::{
    compile_cache, javac_cache, oracle,
    platform::on_linux,
    test_program::{self, TestProgram},
    test_stdlib,
};

/// The build configuration `BROLGAC_TEST_BUILD` asks for, put over the one a test chose. `unopt`
/// turns the Java optimizer off, as `--opt-java=off` does; `notrap` trusts the optimizer's proofs,
/// as a release compiler does; `symbols` keeps symbols, as `--no-strip` does. Principle 1 says
/// every configuration passes every differential test. Tests that inspect what the optimizer did
/// skip those checks under `unopt`.
///
/// An AddressSanitizer run keeps symbols too, so its reports name functions.
pub(crate) fn test_build(opt: OptConfig) -> OptConfig {
    let opt = if under_asan() {
        OptConfig {
            symbols: Symbols::Kept,
            ..opt
        }
    } else {
        opt
    };
    match std::env::var("BROLGAC_TEST_BUILD").as_deref() {
        Err(_) => opt,
        Ok("unopt") => without_optimizer(&opt),
        Ok("notrap") => OptConfig {
            proof_checks: ProofChecks::Trust,
            ..opt
        },
        Ok("symbols") => OptConfig {
            symbols: Symbols::Kept,
            ..opt
        },
        Ok(other) => panic!("BROLGAC_TEST_BUILD={other}: expected unopt, notrap or symbols"),
    }
}

/// `opt` with every optimization pass off, keeping what it says about IR text, IR verification,
/// CLIF verification, proof checks, the CPU level and symbols.
pub(crate) fn without_optimizer(opt: &OptConfig) -> OptConfig {
    OptConfig {
        keep_ir_text: opt.keep_ir_text,
        verify_ir: opt.verify_ir,
        verify_codegen: opt.verify_codegen,
        proof_checks: opt.proof_checks,
        target_cpu: opt.target_cpu,
        symbols: opt.symbols,
        ..OptConfig::disabled()
    }
}

/// The running test's name, which libtest gives to the thread it runs the test on.
fn test_name() -> String {
    std::thread::current()
        .name()
        .expect("a compile runs on a thread named for its test; spawn it with `spawn_in_test`")
        .to_owned()
}

/// Spawns a scoped thread named for the running test, so that [`log_compile`] knows which test
/// its compiles belong to.
pub(crate) fn spawn_in_test<'scope, T: Send + 'scope>(
    scope: &'scope Scope<'scope, '_>,
    body: impl FnOnce() -> T + Send + 'scope,
) -> ScopedJoinHandle<'scope, T> {
    std::thread::Builder::new()
        .name(test_name())
        .spawn_scoped(scope, body)
        .expect("spawn a test thread")
}

/// Appends one JSON line describing a compile to the file `BROLGAC_TEST_STATS_LOG` names: the
/// test, a hash of the program, whether the optimizer ran, and its stats. Read by
/// `scripts/build_config_sample.py`.
pub(crate) fn log_compile(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    opt: &OptConfig,
    artifacts: &CompileArtifacts,
) {
    // Named before the log is asked for, so that an unnamed thread fails every run.
    let test = test_name();
    let Some(path) = std::env::var_os("BROLGAC_TEST_STATS_LOG") else {
        return;
    };
    let mut program = DefaultHasher::new();
    (class_binaries, entry_class).hash(&mut program);
    let line = serde_json::json!({
        "test": test,
        "program": format!("{:016x}", program.finish()),
        "optimizer": *opt != without_optimizer(opt),
        "opt_stats": artifacts.opt_stats,
    });
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("open the compile stats log");
    file.write_all(format!("{line}\n").as_bytes())
        .expect("write the compile stats log");
}

/// False under `BROLGAC_TEST_BUILD=unopt`. A test that checks what the optimizer did still
/// compares its output with the JVM's, then skips those checks.
pub(crate) fn optimizer_runs() -> bool {
    std::env::var("BROLGAC_TEST_BUILD").as_deref() != Ok("unopt")
}

pub(crate) fn compile_program_to_executable_with_opts(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
) -> Result<CompileArtifacts, CompilerError> {
    let opt_config = test_build(opt_config);
    brolgac::compile_program_to_executable_with_opts(
        class_binaries,
        entry_class,
        runtime_lib,
        output_exe,
        opt_config.clone(),
    )
    .inspect(|artifacts| log_compile(class_binaries, entry_class, &opt_config, artifacts))
}

/// Compiles through [`compile_cache`] when `BROLGAC_TEST_COMPILE_CACHE` names a cache folder.
pub(crate) fn compile_program_to_executable_with_options(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings: ProgramSettings,
) -> Result<CompileArtifacts, CompilerError> {
    let opt_config = test_build(opt_config);
    let Some(root) = compile_cache::root() else {
        return brolgac::compile_program_to_executable_with_options(
            class_binaries,
            entry_class,
            runtime_lib,
            output_exe,
            opt_config.clone(),
            settings,
        )
        .inspect(|artifacts| log_compile(class_binaries, entry_class, &opt_config, artifacts));
    };
    let program = compile_cache::Program {
        class_binaries,
        entry_class,
        opt_config: &opt_config,
        settings,
    };
    compile_cache::compile_and_link(
        &root,
        compile_cache::this_compiler(),
        &program,
        runtime_lib,
        output_exe,
    )
    .map(|(artifacts, _)| artifacts)
    .inspect(|artifacts| log_compile(class_binaries, entry_class, &opt_config, artifacts))
}

pub(crate) fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("brolgac crate must live under <workspace>/crates/brolgac")
        .to_path_buf()
}

/// Runs a javac command through [`javac_cache`], whose entries live in the target folder.
pub(crate) trait CachedJavac {
    fn cached_output(&mut self) -> std::io::Result<std::process::Output>;
}

impl CachedJavac for Command {
    fn cached_output(&mut self) -> std::io::Result<std::process::Output> {
        let target = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root().join("target"));
        Ok(javac_cache::output(self, &target.join("test-javac-cache")))
    }
}

/// `javac` with the JVM's optimizing compiler off. A short javac run spends most of its CPU
/// in C2; with C1 only it uses about half the CPU and writes the same class files. A JVM that
/// does not know the flag ignores it instead of refusing to start.
pub(crate) fn javac_command() -> Command {
    let mut cmd = Command::new("javac");
    cmd.args([
        "-J-XX:+IgnoreUnrecognizedVMOptions",
        "-J-XX:TieredStopAtLevel=1",
    ]);
    cmd
}

/// Whether this binary links programs against the AddressSanitizer runtime.
pub(crate) fn under_asan() -> bool {
    std::env::var_os("JRT_LINK_ASAN").is_some()
}

/// Whether every program this binary runs collects at each allocation.
pub(crate) fn under_gc_stress() -> bool {
    std::env::var("JRT_GC_STRESS").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

/// Whether a JIT run here repeats the plain run byte for byte. The compiler binary runs programs
/// on its own runtime, which no sanitizer instruments, and reads neither `BROLGAC_TEST_BUILD`
/// nor `JRT_RUNTIME_LIB`; `JRT_LINK_ASAN` only reaches the AOT link. GC stress is the one mode
/// variable its runtime reads.
pub(crate) fn jit_repeats_plain_run() -> bool {
    (under_asan() || std::env::var_os("BROLGAC_TEST_BUILD").is_some()) && !under_gc_stress()
}

/// A locale whose codeset is ISO-8859-15, which the machine needs to have installed.
pub(crate) const ISO_8859_15_LOCALE: &str = "en_US.ISO-8859-15";

/// Whether [`ISO_8859_15_LOCALE`] is installed, as `locale -a` lists it.
pub(crate) fn iso_8859_15_locale_is_installed() -> bool {
    on_linux("needs a macOS port: the locale is looked up and named as glibc spells it")
        && Command::new("locale").arg("-a").output().is_ok_and(|out| {
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .any(|name| name.eq_ignore_ascii_case("en_US.iso885915"))
        })
}

pub(crate) fn runtime_staticlib() -> &'static Path {
    static LIB_PATH: OnceLock<PathBuf> = OnceLock::new();
    LIB_PATH.get_or_init(|| {
        if let Some(override_path) = std::env::var_os("JRT_RUNTIME_LIB") {
            let lib = PathBuf::from(override_path);
            assert!(
                lib.is_file(),
                "JRT_RUNTIME_LIB does not exist at {}",
                lib.display()
            );
            return lib;
        }
        build_runtime(None)
    })
}

/// A runtime with the waits and writes of macOS. On macOS it is the host's own. On Linux it is the
/// runtime under its `test-macos-waits` feature, and `JRT_MACOS_WAITS_LIB` names one already
/// built, as a sanitizer build is.
pub(crate) fn macos_waits_staticlib() -> &'static Path {
    if crate::platform::HOST_WAITS_ARE_MACOS {
        return runtime_staticlib();
    }
    static LIB_PATH: OnceLock<PathBuf> = OnceLock::new();
    LIB_PATH.get_or_init(|| {
        let lib = std::env::var_os("JRT_MACOS_WAITS_LIB")
            .map_or_else(|| build_runtime(Some("test-macos-waits")), PathBuf::from);
        let marker = b"JRT_TEST_MACOS_WAITS";
        let bytes = fs::read(&lib).expect("failed to read the runtime with the macOS waits");
        assert!(
            bytes.windows(marker.len()).any(|window| window == marker),
            "{} is not built with the macOS waits",
            lib.display()
        );
        lib
    })
}

/// Builds the runtime the differential tests link. A build with a feature has a target folder of
/// its own, named for the feature, so that neither build replaces the other's library.
fn build_runtime(feature: Option<&str>) -> PathBuf {
    let root = workspace_root();
    let mut target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let mut cargo = Command::new("cargo");
    cargo
        .args(["build", "--profile", "test-runtime", "-p", "brolga-rt"])
        .current_dir(&root);
    if let Some(feature) = feature {
        target_dir.push(feature.trim_start_matches("test-"));
        cargo
            .args(["--features", feature, "--target-dir"])
            .arg(&target_dir);
    }
    let status = cargo
        .status()
        .expect("failed to invoke cargo build -p brolga-rt");
    assert!(status.success(), "building brolga-rt staticlib failed");

    let lib = target_dir.join("test-runtime").join("libbrolga_rt.a");
    assert!(lib.is_file(), "expected staticlib at {}", lib.display());
    lib
}

pub(crate) fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("failed to read directory") {
        let path = entry.expect("failed to read dir entry").path();
        if path.is_dir() {
            collect_files_with_ext(&path, ext, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

pub(crate) const JIT_STDLIB: &str = "BROLGAC_TEST_JIT_STDLIB";

/// The standard library for this test binary, as a folder for the command line.
pub(crate) fn stdlib_dir() -> &'static Path {
    static PARENT_STDLIB: OnceLock<Option<PathBuf>> = OnceLock::new();
    PARENT_STDLIB
        .get_or_init(|| std::env::var_os(JIT_STDLIB).map(PathBuf::from))
        .as_deref()
        .unwrap_or_else(test_stdlib::dir)
}

pub(crate) fn stdlib_classes() -> &'static [Vec<u8>] {
    static STDLIB: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    STDLIB.get_or_init(|| {
        let mut classes = Vec::new();
        collect_files_with_ext(stdlib_dir(), "class", &mut classes);
        classes.sort();
        classes
            .iter()
            .map(|p| fs::read(p).expect("failed to read stdlib .class file"))
            .collect()
    })
}

pub(crate) fn jspecify_annotations_cp() -> &'static Path {
    static ANN_DIR: OnceLock<PathBuf> = OnceLock::new();
    ANN_DIR.get_or_init(|| {
        let ann_src = workspace_root().join("tests").join("annotations");
        let mut sources = Vec::new();
        collect_files_with_ext(&ann_src, "java", &mut sources);
        sources.sort();
        assert!(!sources.is_empty(), "expected JSpecify annotation sources");

        // One folder per annotation source content, written by renaming a finished staging
        // folder into place. Test binaries can run at the same time, and none rewrites a folder
        // another reads.
        let mut hasher = DefaultHasher::new();
        for src in &sources {
            src.file_name().hash(&mut hasher);
            fs::read(src)
                .expect("failed to read annotation source")
                .hash(&mut hasher);
        }
        let target_dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root().join("target"));
        let out_dir = target_dir.join(format!(
            "test-jspecify-annotations-{:016x}",
            hasher.finish()
        ));
        if out_dir.is_dir() {
            return out_dir;
        }
        fs::create_dir_all(&target_dir).expect("failed to create target dir");
        let staging = tempfile::Builder::new()
            .prefix(".jspecify-")
            .tempdir_in(&target_dir)
            .expect("failed to create annotations staging dir");

        let javac = javac_command()
            .arg("-d")
            .arg(staging.path())
            .args(&sources)
            .cached_output()
            .expect("failed to compile JSpecify test annotations");
        assert!(
            javac.status.success(),
            "javac failed for JSpecify test annotations: {}",
            String::from_utf8_lossy(&javac.stderr)
        );
        // A process that finished first leaves a folder with the same contents.
        let staged = staging.keep();
        if fs::rename(&staged, &out_dir).is_err() {
            fs::remove_dir_all(&staged).expect("failed to remove annotations staging dir");
        }
        assert!(out_dir.is_dir(), "missing {}", out_dir.display());
        out_dir
    })
}

pub(crate) fn assert_differential_parity(class_name: &str) -> CompileArtifacts {
    assert_differential_parity_with_opts(class_name, OptConfig::all_enabled())
}

pub(crate) fn assert_differential_parity_with_opts(
    class_name: &str,
    opt_config: OptConfig,
) -> CompileArtifacts {
    let fixture = workspace_root()
        .join("tests")
        .join("fixtures")
        .join(format!("{class_name}.java"));
    assert!(fixture.is_file(), "missing fixture {}", fixture.display());

    let workdir = TempDir::new().expect("failed to create temp dir");
    let ann_cp = jspecify_annotations_cp();

    let javac = javac_command()
        .arg("-cp")
        .arg(ann_cp)
        .arg("-d")
        .arg(workdir.path())
        .arg(&fixture)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(
        javac.status.success(),
        "javac failed for {class_name}: {}",
        String::from_utf8_lossy(&javac.stderr)
    );

    let run_cp = format!("{}:{}", workdir.path().display(), ann_cp.display());
    let jvm_out = oracle::java()
        .arg("-cp")
        .arg(&run_cp)
        .arg(class_name)
        .output()
        .expect("failed to invoke java");

    let mut class_paths = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut class_paths);
    class_paths.sort();
    assert!(
        !class_paths.is_empty(),
        "javac produced no .class files for {class_name}"
    );

    let mut class_binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
    for p in &class_paths {
        class_binaries.push(fs::read(p).expect("failed to read compiled .class file"));
    }
    let exe_path = workdir.path().join(class_name);
    let artifacts = compile_program_to_executable_with_opts(
        &class_binaries,
        class_name,
        runtime_staticlib(),
        &exe_path,
        OptConfig {
            keep_ir_text: true,
            ..opt_config
        },
    )
    .expect("brolgac compilation failed");

    let native_out = Command::new(&exe_path).test_output(class_name);

    assert_eq!(
        native_out.status.code(),
        jvm_out.status.code(),
        "exit code mismatch for {class_name}\n--- jvm stderr ---\n{}\n--- native stderr ---\n{}",
        String::from_utf8_lossy(&jvm_out.stderr),
        String::from_utf8_lossy(&native_out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&native_out.stdout),
        String::from_utf8_lossy(&jvm_out.stdout),
        "stdout mismatch for {class_name}"
    );
    assert_eq!(
        String::from_utf8_lossy(&native_out.stderr),
        String::from_utf8_lossy(&jvm_out.stderr),
        "stderr mismatch for {class_name}"
    );

    artifacts
}

pub(crate) fn extract_func_ir<'a>(module_ir: &'a str, func_substring: &str) -> &'a str {
    let header_needle = "builtin.func @".to_string();
    let mut search_from = 0;
    let line_start = loop {
        let rel = module_ir[search_from..]
            .find(&header_needle)
            .unwrap_or_else(|| panic!("function `{func_substring}` not found in IR"));
        let hdr_pos = search_from + rel;
        let line_end = module_ir[hdr_pos..]
            .find('\n')
            .map_or(module_ir.len(), |i| hdr_pos + i);
        if module_ir[hdr_pos..line_end].contains(func_substring) {
            break module_ir[..hdr_pos].rfind('\n').map_or(0, |i| i + 1);
        }
        search_from = line_end;
    };
    let rest = &module_ir[line_start..];
    let after_first_line = rest.find('\n').map_or(rest.len(), |i| i + 1);
    let end = rest[after_first_line..]
        .find("\n    builtin.func @")
        .map_or(rest.len(), |i| after_first_line + i);
    &rest[..end]
}

pub(crate) fn assert_multi_source_differential_parity(
    sources: &[PathBuf],
    entry_class: &str,
    opt_config: OptConfig,
) -> CompileArtifacts {
    assert_multi_source_differential_parity_with_env(sources, entry_class, opt_config, &[])
}

pub(crate) fn assert_multi_source_differential_parity_with_env(
    sources: &[PathBuf],
    entry_class: &str,
    opt_config: OptConfig,
    native_env: &[(&str, &str)],
) -> CompileArtifacts {
    for src in sources {
        assert!(src.is_file(), "missing Java source {}", src.display());
    }

    let workdir = TempDir::new().expect("failed to create temp dir");
    let ann_cp = jspecify_annotations_cp();

    let javac = javac_command()
        .arg("-cp")
        .arg(ann_cp)
        .arg("-d")
        .arg(workdir.path())
        .args(sources)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(
        javac.status.success(),
        "javac failed for {entry_class}: {}",
        String::from_utf8_lossy(&javac.stderr)
    );

    let run_cp = format!("{}:{}", workdir.path().display(), ann_cp.display());
    let jvm_main = entry_class.replace('/', ".");
    let jvm_out = oracle::java()
        .arg("-cp")
        .arg(&run_cp)
        .arg(&jvm_main)
        .output()
        .expect("failed to invoke java");

    let mut class_paths = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut class_paths);
    class_paths.sort();
    assert!(
        !class_paths.is_empty(),
        "javac produced no .class files for {entry_class}"
    );

    let mut class_binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
    for p in &class_paths {
        class_binaries.push(fs::read(p).expect("failed to read compiled .class file"));
    }
    let exe_name = entry_class.rsplit('/').next().unwrap_or(entry_class);
    let exe_path = workdir.path().join(exe_name);
    let artifacts = compile_program_to_executable_with_opts(
        &class_binaries,
        entry_class,
        runtime_staticlib(),
        &exe_path,
        opt_config,
    )
    .expect("brolgac compilation failed");

    let mut native_cmd = Command::new(&exe_path);
    for &(k, v) in native_env {
        native_cmd.env(k, v);
    }
    let native_out = native_cmd.test_output(entry_class);

    assert_eq!(
        native_out.status.code(),
        jvm_out.status.code(),
        "exit code mismatch for {entry_class}\n--- jvm stderr ---\n{}\n--- native stderr ---\n{}",
        String::from_utf8_lossy(&jvm_out.stderr),
        String::from_utf8_lossy(&native_out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&native_out.stdout),
        String::from_utf8_lossy(&jvm_out.stdout),
        "stdout mismatch for {entry_class}"
    );
    assert_eq!(
        String::from_utf8_lossy(&native_out.stderr),
        String::from_utf8_lossy(&jvm_out.stderr),
        "stderr mismatch for {entry_class}"
    );

    artifacts
}

pub(crate) fn assert_jit_cli_parity(sources: &[PathBuf], entry_class: &str, extra_args: &[&str]) {
    for src in sources {
        assert!(src.is_file(), "missing Java source {}", src.display());
    }

    let workdir = TempDir::new().expect("failed to create temp dir");
    let app_dir = workdir.path().join("app");
    let stdlib_dir = workdir.path().join("jstdlib");
    fs::create_dir_all(&app_dir).expect("failed to create app dir");
    fs::create_dir_all(&stdlib_dir).expect("failed to create jstdlib dir");

    let ann_cp = jspecify_annotations_cp();
    let javac = javac_command()
        .arg("-cp")
        .arg(ann_cp)
        .arg("-d")
        .arg(&app_dir)
        .args(sources)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(
        javac.status.success(),
        "javac failed for {entry_class}: {}",
        String::from_utf8_lossy(&javac.stderr)
    );

    let run_cp = format!("{}:{}", app_dir.display(), ann_cp.display());
    let jvm_main = entry_class.replace('/', ".");
    let jvm_out = oracle::java()
        .arg("-cp")
        .arg(&run_cp)
        .arg(&jvm_main)
        .output()
        .expect("failed to invoke java");

    let mut class_paths = Vec::new();
    for (idx, bytes) in stdlib_classes().iter().enumerate() {
        let p = stdlib_dir.join(format!("stdlib_{idx}.class"));
        fs::write(&p, bytes).expect("failed to write jstdlib .class file");
        class_paths.push(p);
    }
    let mut app_classes = Vec::new();
    collect_files_with_ext(&app_dir, "class", &mut app_classes);
    app_classes.sort();
    assert!(
        !app_classes.is_empty(),
        "javac produced no .class files for {entry_class}"
    );
    class_paths.extend(app_classes);

    let jit_out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .args(&class_paths)
        .arg("--main")
        .arg(entry_class)
        .arg("--run")
        .args(extra_args)
        .test_output(entry_class);

    assert_eq!(
        jit_out.status.code(),
        jvm_out.status.code(),
        "JIT exit code mismatch for {entry_class}\n--- jvm stderr ---\n{}\n--- jit stderr ---\n{}",
        String::from_utf8_lossy(&jvm_out.stderr),
        String::from_utf8_lossy(&jit_out.stderr),
    );
    assert_eq!(
        String::from_utf8_lossy(&jit_out.stdout),
        String::from_utf8_lossy(&jvm_out.stdout),
        "JIT stdout mismatch for {entry_class}"
    );
    assert_eq!(
        String::from_utf8_lossy(&jit_out.stderr),
        String::from_utf8_lossy(&jvm_out.stderr),
        "JIT stderr mismatch for {entry_class}"
    );
}

pub(crate) fn fixtures_dir() -> PathBuf {
    workspace_root().join("tests").join("fixtures")
}

/// Compiles `stages` in order into `out`, each stage on top of the classes of the earlier ones,
/// so a later stage can change a class that earlier stages were compiled against.
pub(crate) fn compile_java_stages(stages: &[Vec<PathBuf>], out: &Path) {
    compile_java_stages_for(stages, out, None);
}

/// [`compile_java_stages`] with `javac --release <release>` when `release` is given. A class
/// file below version 55 reaches code that `javac` 25 never emits, such as an `invokespecial`
/// on another instance.
pub(crate) fn compile_java_stages_for(stages: &[Vec<PathBuf>], out: &Path, release: Option<u32>) {
    for sources in stages {
        assert!(!sources.is_empty(), "empty compilation stage");
        let mut javac = javac_command();
        if let Some(release) = release {
            javac.arg("--release").arg(release.to_string());
        }
        let javac = javac
            .arg("-cp")
            .arg(out)
            .arg("-d")
            .arg(out)
            .args(sources)
            .cached_output()
            .expect("failed to invoke javac");
        assert!(
            javac.status.success(),
            "javac failed for {sources:?}: {}",
            String::from_utf8_lossy(&javac.stderr)
        );
    }
}

/// The stack trace comparison rule: both outputs go through it before they are compared.
///
/// - A frame line printed with a module, such as `at java.base/java.util.ArrayList.get(...)`,
///   is removed, because the library is a different implementation from the JDK's. Both sides
///   print a module only for a library class: the JVM for every class in a named module, a
///   compiled program `java.base` for every class of its library. Which module the JVM names
///   does not matter, because the line is removed either way. A frame with no module is a
///   program frame and is compared exactly, whatever its package.
/// - In a printed trace that lost such a line on either side, the count in `\t... n more` is
///   masked, because it counts library frames too. The frames it stands for are printed in the
///   enclosing trace, where they are compared.
/// - Every other line is compared exactly: exception lines, `Caused by:`, `Suppressed:`,
///   circular references, every program frame with its class, method, file and line, and the
///   `... n more` count of every trace that lost no line.
///
/// A trace is a run of frame, `... n more` and caption lines; the k-th trace of one output is
/// paired with the k-th of the other.
pub(crate) fn apply_trace_rule(actual: &[u8], jvm: &[u8]) -> (String, String) {
    let actual = TraceLines::parse(actual);
    let jvm = TraceLines::parse(jvm);
    let masked: HashSet<usize> = actual
        .lossy_traces
        .union(&jvm.lossy_traces)
        .copied()
        .collect();
    (actual.render(&masked), jvm.render(&masked))
}

/// One output's lines, each with the trace it belongs to, after library frames are removed.
pub(crate) struct TraceLines {
    /// The kept lines: the line, and its trace's index when it is a `... n more` line.
    pub(crate) lines: Vec<(String, Option<usize>)>,
    /// Traces from which a library frame line was removed.
    pub(crate) lossy_traces: HashSet<usize>,
}

impl TraceLines {
    pub(crate) fn parse(output: &[u8]) -> Self {
        let text = String::from_utf8_lossy(output);
        let mut lines = Vec::new();
        let mut lossy_traces = HashSet::new();
        let mut trace = 0;
        let mut in_trace = false;
        for line in text.split_inclusive('\n') {
            let kind = TraceLine::of(line);
            match kind {
                TraceLine::Other => {
                    if in_trace {
                        trace += 1;
                    }
                    in_trace = false;
                    lines.push((line.to_owned(), None));
                }
                TraceLine::LibraryFrame => {
                    in_trace = true;
                    lossy_traces.insert(trace);
                }
                TraceLine::More => {
                    in_trace = true;
                    lines.push((line.to_owned(), Some(trace)));
                }
                TraceLine::Frame | TraceLine::Caption => {
                    in_trace = true;
                    lines.push((line.to_owned(), None));
                }
            }
        }
        Self {
            lines,
            lossy_traces,
        }
    }

    pub(crate) fn render(&self, masked: &HashSet<usize>) -> String {
        self.lines
            .iter()
            .map(|(line, more_of)| match more_of {
                Some(trace) if masked.contains(trace) => {
                    let tabs = line.len() - line.trim_start_matches('\t').len();
                    format!("{}... <n> more\n", "\t".repeat(tabs))
                }
                _ => line.clone(),
            })
            .collect()
    }
}

pub(crate) enum TraceLine {
    Frame,
    LibraryFrame,
    More,
    Caption,
    Other,
}

impl TraceLine {
    pub(crate) fn of(line: &str) -> Self {
        let body = line.trim_start_matches('\t');
        let indented = body.len() < line.len();
        let body = body.trim_end();
        if indented && let Some(frame) = body.strip_prefix("at ") {
            // `[loader/][module[@version]]/class.method(...)`: the segment before the class is
            // the module, empty when only a loader is shown.
            let call = frame.split('(').next().unwrap_or(frame);
            let mut segments = call.rsplit('/');
            segments.next();
            return if segments.next().is_some_and(|module| !module.is_empty()) {
                TraceLine::LibraryFrame
            } else {
                TraceLine::Frame
            };
        }
        if indented
            && body
                .strip_prefix("... ")
                .and_then(|rest| rest.strip_suffix(" more"))
                .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
        {
            return TraceLine::More;
        }
        if body.starts_with("Caused by: ") || body.starts_with("Suppressed: ") {
            return TraceLine::Caption;
        }
        TraceLine::Other
    }
}

pub(crate) fn assert_same_output(
    what: &str,
    actual: &std::process::Output,
    jvm: &std::process::Output,
) {
    assert_eq!(
        actual.status.code(),
        jvm.status.code(),
        "{what}: exit code mismatch\n--- jvm stderr ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&jvm.stderr),
        String::from_utf8_lossy(&actual.stderr),
    );
    let (actual_out, jvm_out) = apply_trace_rule(&actual.stdout, &jvm.stdout);
    assert_eq!(actual_out, jvm_out, "{what}: stdout mismatch");
    let (actual_err, jvm_err) = apply_trace_rule(&actual.stderr, &jvm.stderr);
    assert_eq!(actual_err, jvm_err, "{what}: stderr mismatch");
}

/// Fails when a fixture stops at an uncaught exception that its source doesn't announce. Both
/// sides would stop at the same place, and nothing would compare the statements after it.
fn assert_ends_as_declared(entry: &str, jvm: &std::process::Output) {
    const DECLARED: &str = "ends with an uncaught exception";
    let stderr = String::from_utf8_lossy(&jvm.stderr);
    if jvm.status.code() != Some(1) || !stderr.contains("Exception in thread \"main\"") {
        return;
    }
    let Ok(source) = fs::read_to_string(fixtures_dir().join(format!("{entry}.java"))) else {
        return;
    };
    assert!(
        source.to_lowercase().contains(DECLARED),
        "{entry} stops at an uncaught exception on the JVM, so nothing after it is compared. \
         Catch it, or write \"{DECLARED}\" in a comment of the fixture.\n{stderr}"
    );
}

/// Opens `stdin` as a regular file for one run, so `available()` reports exactly what is left.
pub(crate) fn stdin_file(stdin: Option<&Path>) -> Stdio {
    stdin.map_or_else(Stdio::null, |path| {
        Stdio::from(fs::File::open(path).expect("failed to open stdin file"))
    })
}

/// Checks that the classes in `class_dir` behave exactly as on OpenJDK when compiled ahead of
/// time without and with Java-level optimization, and when run under the JIT. Every run, the
/// JVM's included, gets the same environment, standard input and arguments. Returns the
/// unoptimized and optimized compile artifacts.
pub(crate) fn assert_class_dir_parity_all_modes(
    class_dir: &Path,
    entry: &str,
    env: &[(&str, &str)],
    stdin: Option<&Path>,
) -> (CompileArtifacts, CompileArtifacts) {
    assert_class_dir_parity_in(
        class_dir,
        entry,
        &[Invocation {
            env,
            stdin,
            ..Default::default()
        }],
        Default::default(),
        None,
        IrText::Drop,
    )
}

/// What every run of one differential test hands the program, the JVM's included.
#[derive(Clone, Copy, Default)]
pub(crate) struct Invocation<'a> {
    /// JVM options before the class name, such as its collector selection.
    pub(crate) jvm_options: &'a [&'a str],
    /// Environment variables to set.
    pub(crate) env: &'a [(&'a str, &'a str)],
    /// A file every run reads as standard input.
    pub(crate) stdin: Option<&'a Path>,
    /// Arguments after the class name, as `java App args` takes them.
    pub(crate) args: &'a [&'a str],
}

/// A fresh working directory for one run, filled by the fixture's setup function. Each run gets
/// its own, so files one run leaves behind cannot change what the next run sees.
pub(crate) struct ScratchDir(pub(crate) TempDir);

impl ScratchDir {
    pub(crate) fn new(setup: fn(&Path)) -> Self {
        let dir = TempDir::new().expect("failed to create scratch dir");
        setup(dir.path());
        Self(dir)
    }
}

impl Drop for ScratchDir {
    /// Gives the owner back every permission a fixture removed, so the folder can be deleted.
    fn drop(&mut self) {
        fn restore(path: &Path) {
            use std::os::unix::fs::PermissionsExt;
            let Ok(meta) = fs::symlink_metadata(path) else {
                return;
            };
            if meta.is_symlink() {
                return;
            }
            let mode = meta.permissions().mode() | 0o700;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
            if meta.is_dir()
                && let Ok(entries) = fs::read_dir(path)
            {
                for entry in entries.flatten() {
                    restore(&entry.path());
                }
            }
        }
        restore(self.0.path());
    }
}

/// Whether a parity helper keeps the printed IR in the artifacts it returns. Printing costs
/// compile time, and a compile cache stores the text, so only tests that read it keep it.
#[derive(Clone, Copy)]
pub(crate) enum IrText {
    Keep,
    /// Keeps the IR and compiles every function into the optimized build, so a test can read the
    /// lowered body of a method that is inlined at every call.
    KeepWithEveryBody,
    Drop,
}

/// Compiles the classes in `class_dir` once, then checks that each of `invocations` behaves
/// exactly as on OpenJDK ahead of time without and with Java-level optimization, and under the
/// JIT, with every run in its own [`ScratchDir`] when `scratch` names a setup function.
pub(crate) fn assert_class_dir_parity_in(
    class_dir: &Path,
    entry: &str,
    invocations: &[Invocation<'_>],
    settings: ProgramSettings,
    scratch: Option<fn(&Path)>,
    ir: IrText,
) -> (CompileArtifacts, CompileArtifacts) {
    assert_class_dir_with_exit_in(
        class_dir,
        entry,
        invocations,
        settings,
        scratch,
        ir,
        ExpectedExit::Any,
        |_, what, actual, jvm| assert_same_output(what, actual, jvm),
        stdlib_classes(),
    )
}

/// Uses a fixture-specific comparison for a documented difference in error reporting.
pub(crate) fn assert_class_dir_parity_in_with(
    class_dir: &Path,
    entry: &str,
    invocations: &[Invocation<'_>],
    settings: ProgramSettings,
    scratch: Option<fn(&Path)>,
    ir: IrText,
    compare: fn(&Invocation<'_>, &str, &std::process::Output, &std::process::Output),
) -> (CompileArtifacts, CompileArtifacts) {
    assert_class_dir_with_exit_in(
        class_dir,
        entry,
        invocations,
        settings,
        scratch,
        ir,
        ExpectedExit::Any,
        compare,
        stdlib_classes(),
    )
}

/// As parity, requiring a successful JVM run so matching failures cannot pass.
pub(crate) fn assert_class_dir_success_in(
    class_dir: &Path,
    entry: &str,
    invocations: &[Invocation<'_>],
    settings: ProgramSettings,
    scratch: Option<fn(&Path)>,
    ir: IrText,
) -> (CompileArtifacts, CompileArtifacts) {
    assert_class_dir_with_exit_in(
        class_dir,
        entry,
        invocations,
        settings,
        scratch,
        ir,
        ExpectedExit::Success,
        |_, what, actual, jvm| assert_same_output(what, actual, jvm),
        stdlib_classes(),
    )
}

/// Uses the same JVM/AOT/JIT checks with test-built replacements for library classes.
pub(crate) fn assert_class_dir_parity_with_library(
    class_dir: &Path,
    entry: &str,
    invocations: &[Invocation<'_>],
    library: &[Vec<u8>],
) -> (CompileArtifacts, CompileArtifacts) {
    assert_class_dir_with_exit_in(
        class_dir,
        entry,
        invocations,
        ProgramSettings::default(),
        None,
        IrText::Drop,
        ExpectedExit::Success,
        |_, what, actual, jvm| assert_same_output(what, actual, jvm),
        library,
    )
}

enum ExpectedExit {
    Any,
    Success,
}

#[allow(
    clippy::too_many_arguments,
    reason = "one private body for ordinary and fault-injected parity checks"
)]
fn assert_class_dir_with_exit_in(
    class_dir: &Path,
    entry: &str,
    invocations: &[Invocation<'_>],
    settings: ProgramSettings,
    scratch: Option<fn(&Path)>,
    ir: IrText,
    exit: ExpectedExit,
    compare: fn(&Invocation<'_>, &str, &std::process::Output, &std::process::Output),
    library: &[Vec<u8>],
) -> (CompileArtifacts, CompileArtifacts) {
    let enable = settings.assertions == Assertions::Enabled;
    let limits = settings.limits;
    let jvm_limits: Vec<String> = [
        limits.max_heap.map(|b| format!("-Xmx{b}")),
        limits.stack_size.map(|b| format!("-Xss{b}")),
    ]
    .into_iter()
    .flatten()
    .collect();
    let compiled_limits: Vec<String> = [
        limits
            .max_heap
            .map(|b| ["--max-heap".to_owned(), b.to_string()]),
        limits
            .stack_size
            .map(|b| ["--stack-size".to_owned(), b.to_string()]),
    ]
    .into_iter()
    .flatten()
    .flatten()
    .collect();
    let in_scratch = |cmd: &mut Command| -> Option<ScratchDir> {
        let dir = scratch.map(ScratchDir::new)?;
        cmd.current_dir(dir.0.path());
        Some(dir)
    };
    let jvm_outs: Vec<_> = invocations
        .iter()
        .map(|run| {
            let mut jvm_cmd = oracle::java();
            let jvm_dir = scratch.map(ScratchDir::new);
            if let Some(dir) = &jvm_dir {
                jvm_cmd.current_dir(dir.0.path());
            }
            let output = jvm_cmd
                .args(enable.then_some("-ea"))
                .args(run.jvm_options)
                .args(&jvm_limits)
                .arg("-cp")
                .arg(class_dir)
                .arg(entry.replace('/', "."))
                .args(run.args)
                .envs(run.env.iter().copied())
                .stdin(stdin_file(run.stdin))
                .output()
                .expect("failed to invoke java");
            if matches!(exit, ExpectedExit::Success) {
                assert!(
                    output.status.success(),
                    "{entry} must finish on the JVM: {output:?}"
                );
            }
            output
        })
        .collect();
    for jvm in &jvm_outs {
        assert_ends_as_declared(entry, jvm);
    }

    let mut app_classes = Vec::new();
    collect_files_with_ext(class_dir, "class", &mut app_classes);
    app_classes.sort();
    assert!(!app_classes.is_empty(), "no .class files for {entry}");
    let mut class_binaries: Vec<Vec<u8>> = library.to_vec();
    for p in &app_classes {
        class_binaries.push(fs::read(p).expect("failed to read .class file"));
    }

    let exe_dir = TempDir::new().expect("failed to create temp dir");
    let stdlib_dir = exe_dir.path().join("jstdlib");
    fs::create_dir_all(&stdlib_dir).expect("failed to create jstdlib dir");
    let mut jit_inputs = Vec::new();
    for (idx, bytes) in library.iter().enumerate() {
        let p = stdlib_dir.join(format!("stdlib_{idx}.class"));
        fs::write(&p, bytes).expect("failed to write jstdlib .class file");
        jit_inputs.push(p);
    }
    jit_inputs.extend(app_classes);

    // The three modes are independent processes, so they run side by side.
    let class_binaries = &class_binaries;
    let jvm_outs = &jvm_outs;
    let exe_dir = exe_dir.path();
    let jit_inputs = &jit_inputs;
    let (unopt, opt) = std::thread::scope(|scope| {
        let aot = |idx: usize, label: &'static str, opt_config: OptConfig| {
            spawn_in_test(scope, move || {
                let exe_path = exe_dir.join(format!("{}-{idx}", entry.replace('/', "_")));
                let compiled = compile_program_to_executable_with_options(
                    class_binaries,
                    entry,
                    runtime_staticlib(),
                    &exe_path,
                    OptConfig {
                        keep_ir_text: !matches!(ir, IrText::Drop),
                        drop_uncalled: opt_config.drop_uncalled
                            && !matches!(ir, IrText::KeepWithEveryBody),
                        ..opt_config
                    },
                    settings,
                )
                .unwrap_or_else(|e| panic!("{label} compilation of {entry} failed: {e}"));
                for (run, jvm_out) in invocations.iter().zip(jvm_outs) {
                    let mut cmd = Command::new(&exe_path);
                    let _dir = in_scratch(&mut cmd);
                    let native_out = cmd
                        .args(run.args)
                        .envs(run.env.iter().copied())
                        .test_output_with_input(&format!("{entry} {label}"), stdin_file(run.stdin));
                    compare(
                        run,
                        &format!("{entry} {label} {:?}", run.args),
                        &native_out,
                        jvm_out,
                    );
                }
                compiled
            })
        };
        let unopt = aot(0, "AOT unoptimized", OptConfig::disabled());
        let opt = aot(1, "AOT optimized", OptConfig::all_enabled());
        let jit = (!jit_repeats_plain_run()).then(|| {
            scope.spawn(move || {
                for (run, jvm_out) in invocations.iter().zip(jvm_outs) {
                    let mut jit_cmd = Command::new(env!("CARGO_BIN_EXE_brolgac"));
                    let _dir = in_scratch(&mut jit_cmd);
                    let jit_out = jit_cmd
                        .args(jit_inputs)
                        .arg("--main")
                        .arg(entry)
                        .arg("--run")
                        .args(enable.then_some("--enable-assertions"))
                        .args(&compiled_limits)
                        .arg("--")
                        .args(run.args)
                        .envs(run.env.iter().copied())
                        .test_output_with_input(&format!("{entry} JIT"), stdin_file(run.stdin));
                    compare(
                        run,
                        &format!("{entry} JIT {:?}", run.args),
                        &jit_out,
                        jvm_out,
                    );
                }
            })
        });
        let results = (join_rethrowing(unopt), join_rethrowing(opt));
        if let Some(jit) = jit {
            join_rethrowing(jit);
        }
        results
    });
    (unopt, opt)
}

/// Waits for a scoped thread and passes on its panic, so the test fails with the thread's message.
pub(crate) fn join_rethrowing<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Runs the single-file fixture `tests/fixtures/<class_name>.java` in all three modes.
pub(crate) fn assert_fixture_parity_all_modes(
    class_name: &str,
    env: &[(&str, &str)],
) -> (CompileArtifacts, CompileArtifacts) {
    assert_fixture_parity_with_stdin(class_name, env, None)
}

/// [`assert_fixture_parity_all_modes`] for a fixture compiled with `javac --release <release>`.
pub(crate) fn assert_fixture_parity_release(
    class_name: &str,
    release: u32,
) -> (CompileArtifacts, CompileArtifacts) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages_for(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
        Some(release),
    );
    assert_class_dir_parity_in(
        workdir.path(),
        class_name,
        &[Invocation::default()],
        Default::default(),
        None,
        IrText::Drop,
    )
}

/// [`assert_fixture_parity_all_modes`], returning artifacts that keep the printed IR.
pub(crate) fn assert_fixture_parity_keeping_ir(
    class_name: &str,
) -> (CompileArtifacts, CompileArtifacts) {
    fixture_parity_with_ir(class_name, IrText::Keep)
}

/// [`assert_fixture_parity_keeping_ir`] with every function compiled into the optimized build,
/// so a test can read the lowered body of a method that is inlined at every call.
pub(crate) fn assert_fixture_parity_keeping_every_body(
    class_name: &str,
) -> (CompileArtifacts, CompileArtifacts) {
    fixture_parity_with_ir(class_name, IrText::KeepWithEveryBody)
}

/// [`OptConfig::all_enabled`] with every function compiled, so a test can read the lowered body
/// of a method that is inlined at every call.
pub(crate) fn optimized_with_every_body() -> OptConfig {
    OptConfig {
        drop_uncalled: false,
        ..OptConfig::all_enabled()
    }
}

fn fixture_parity_with_ir(class_name: &str, ir: IrText) -> (CompileArtifacts, CompileArtifacts) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
    );
    assert_class_dir_parity_in(
        workdir.path(),
        class_name,
        &[Invocation::default()],
        Default::default(),
        None,
        ir,
    )
}

/// Runs the single-file fixture in all three modes, each run given `args`.
pub(crate) fn assert_fixture_parity_with_args(
    class_name: &str,
    args: &[&str],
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
            args,
            ..Default::default()
        }],
        Default::default(),
        None,
        IrText::Drop,
    )
}

/// Runs the single-file fixture in all three modes, each run reading `stdin` when given.
pub(crate) fn assert_fixture_parity_with_stdin(
    class_name: &str,
    env: &[(&str, &str)],
    stdin: Option<&[u8]>,
) -> (CompileArtifacts, CompileArtifacts) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
    );
    let stdin_path = stdin.map(|bytes| {
        let path = workdir.path().join("stdin.bin");
        fs::write(&path, bytes).expect("failed to write stdin file");
        path
    });
    assert_class_dir_parity_all_modes(workdir.path(), class_name, env, stdin_path.as_deref())
}

/// Runs the single-file fixture on OpenJDK and as an optimized native binary with stdout and
/// stderr writing to one file, so the two streams must also interleave as on the JVM.
pub(crate) fn assert_fixture_merged_streams_parity(class_name: &str, env: &[(&str, &str)]) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
    );
    let mut app_classes = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut app_classes);
    app_classes.sort();
    let mut class_binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
    for p in &app_classes {
        class_binaries.push(fs::read(p).expect("failed to read .class file"));
    }

    let outdir = TempDir::new().expect("failed to create temp dir");
    let run_merged = |cmd: &mut oracle::Java, name: &str| {
        let path = outdir.path().join(name);
        let file = fs::File::create(&path).expect("failed to create output file");
        let written = file.try_clone().expect("failed to share output file");
        let status = cmd
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(file.try_clone().expect("failed to share output file"))
            .stderr(file)
            .spawn_with_output(move || oracle::read_written(&written))
            .expect("failed to run program")
            .wait()
            .expect("failed to wait for the program");
        (
            status.code(),
            fs::read(&path).expect("failed to read output file"),
        )
    };

    let (jvm_code, jvm_bytes) = run_merged(
        oracle::java()
            .arg("-cp")
            .arg(workdir.path())
            .arg(class_name),
        "jvm.txt",
    );
    let exe_path = outdir.path().join(class_name);
    compile_program_to_executable_with_opts(
        &class_binaries,
        class_name,
        runtime_staticlib(),
        &exe_path,
        OptConfig::all_enabled(),
    )
    .unwrap_or_else(|e| panic!("compilation of {class_name} failed: {e}"));
    let (status, bytes) = test_program::merged_output(
        Command::new(&exe_path).envs(env.iter().copied()),
        class_name,
    );
    let code = status.code();
    assert_eq!(
        code, jvm_code,
        "{class_name} merged streams: exit code mismatch"
    );
    let (native_text, jvm_text) = apply_trace_rule(&bytes, &jvm_bytes);
    assert_eq!(
        native_text, jvm_text,
        "{class_name} merged streams: output mismatch"
    );
}

/// The locales the default-locale tests install, as (source, installed name). The tests point
/// `LOCPATH` at them, so they run the same on a machine that lacks them. A machine needs
/// `localedef` and the sources in `/usr/share/i18n/locales` (Debian and Ubuntu: `locales`).
pub(crate) const TEST_LOCALES: &[(&str, &str)] = &[
    ("en_US", "en_US.UTF-8"),
    ("en_GB", "en_GB.UTF-8"),
    ("de_DE", "de_DE.UTF-8"),
    ("fr_FR", "fr_FR.UTF-8"),
    ("tr_TR", "tr_TR.UTF-8"),
    ("az_AZ", "az_AZ.UTF-8"),
    ("lt_LT", "lt_LT.UTF-8"),
    ("th_TH", "th_TH.UTF-8"),
    ("zh_TW", "zh_TW.UTF-8"),
    ("he_IL", "he_IL.UTF-8"),
    ("sr_RS", "sr_RS.UTF-8"),
    ("sr_RS@latin", "sr_RS.UTF-8@latin"),
    ("nb_NO", "no_NO.UTF-8@nynorsk"),
    ("ar_EG", "ar_EG.UTF-8"),
];

/// The folder of [`TEST_LOCALES`], built once into the build folder and shared by every test
/// process. Each locale is built beside its place and renamed into it, so two processes never
/// see a half-written one.
pub(crate) fn test_locale_folder() -> &'static Path {
    static FOLDER: OnceLock<PathBuf> = OnceLock::new();
    FOLDER.get_or_init(|| {
        let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("locales");
        fs::create_dir_all(&root).expect("failed to create the locale folder");
        for (source, name) in TEST_LOCALES {
            let place = root.join(name);
            if place.is_dir() {
                continue;
            }
            let staging = root.join(format!("{name}.{}", std::process::id()));
            // `-c` makes localedef finish despite warnings, which it reports with a failing status.
            let _ = Command::new("localedef")
                .args(["-c", "-i", source, "-f", "UTF-8"])
                .arg(&staging)
                .output();
            let built = staging.is_dir();
            // A concurrent process may have renamed its copy first, which is as good.
            let _ = fs::rename(&staging, &place);
            let _ = fs::remove_dir_all(&staging);
            assert!(
                built || place.is_dir(),
                "localedef could not build {name}; it needs the locale sources, in the `locales` package"
            );
        }
        root
    })
}

/// The environment for a locale test: every locale variable empty, then the `NAME=value` pairs
/// of `settings`, and `LOCPATH` at the folder of test locales. Without that folder a test runs
/// with the system's own locales, still against the JVM under the same environment.
pub(crate) fn locale_environment(settings: &str) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = [
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_COLLATE",
        "LC_MONETARY",
        "LC_PAPER",
        "LC_NAME",
        "LC_ADDRESS",
        "LC_TELEPHONE",
        "LC_MEASUREMENT",
        "LC_IDENTIFICATION",
        "LANGUAGE",
    ]
    .map(|name| (name.to_owned(), String::new()))
    .to_vec();
    if on_linux("needs a macOS port: test locales are built by `localedef`, found by `LOCPATH`") {
        env.push((
            "LOCPATH".to_owned(),
            test_locale_folder().display().to_string(),
        ));
    }
    for pair in settings.split_whitespace() {
        let (name, value) = pair.split_once('=').expect("a NAME=value pair");
        env.retain(|(n, _)| n != name);
        env.push((name.to_owned(), value.to_owned()));
    }
    env
}

/// Whether each locale that `settings` names is there or missing as the test expects. Linux has
/// the test locales in `LOCPATH`. Elsewhere the system's own decide, and a locale that is missing
/// makes the program and the JVM fall back alike, so a comparison would pass without it. A case
/// that cannot run prints why, straight to standard error so that the line shows when the test
/// harness captures output.
pub(crate) fn locales_take_effect(settings: &str) -> bool {
    if on_linux("needs a macOS port: test locales are built by `localedef`, found by `LOCPATH`") {
        return true;
    }
    for pair in settings.split_whitespace() {
        let (name, value) = pair.split_once('=').expect("a NAME=value pair");
        // An empty variable names no locale.
        if name != "LANG" && !name.starts_with("LC_") || value.is_empty() {
            continue;
        }
        let language = value.split(['.', '@']).next().expect("a first part");
        let expected = matches!(language, "C" | "POSIX")
            || TEST_LOCALES
                .iter()
                .any(|&(_, installed)| installed == value);
        if system_has_locale(value) != expected {
            let state = if expected {
                "not installed"
            } else {
                "installed"
            };
            writeln!(
                std::io::stderr(),
                "SKIP locale: [{settings}]: {value} is {state}"
            )
            .expect("write to stderr");
            return false;
        }
    }
    true
}

/// Whether the C library accepts the locale `name`, as `setlocale` would.
fn system_has_locale(name: &str) -> bool {
    let name = std::ffi::CString::new(name).expect("no NUL in a locale name");
    // SAFETY: `name` is NUL-terminated, and a null base asks for a new object.
    let locale = unsafe { libc::newlocale(libc::LC_ALL_MASK, name.as_ptr(), std::ptr::null_mut()) };
    if locale.is_null() {
        return false;
    }
    // SAFETY: `newlocale` returned this object and nothing else holds it.
    unsafe { libc::freelocale(locale) };
    true
}

/// Compiles Java `sources` with `javac` into a fresh directory and returns it with the class
/// binaries, `jstdlib` first.
pub(crate) fn javac_with_stdlib(sources: &[PathBuf]) -> (TempDir, Vec<Vec<u8>>) {
    let workdir = javac_class_dir(sources);
    let binaries = classes_with_stdlib(workdir.path());
    (workdir, binaries)
}

pub(crate) fn javac_class_dir(sources: &[PathBuf]) -> TempDir {
    javac_class_dir_for(sources, None)
}

/// [`javac_with_stdlib`] with `javac --release <release>`.
pub(crate) fn javac_with_stdlib_release(
    sources: &[PathBuf],
    release: u32,
) -> (TempDir, Vec<Vec<u8>>) {
    let workdir = javac_class_dir_for(sources, Some(release));
    let binaries = classes_with_stdlib(workdir.path());
    (workdir, binaries)
}

fn javac_class_dir_for(sources: &[PathBuf], release: Option<u32>) -> TempDir {
    let workdir = TempDir::new().expect("failed to create temp dir");
    let mut javac = javac_command();
    if let Some(release) = release {
        javac.arg("--release").arg(release.to_string());
    }
    let javac = javac
        .arg("-g")
        .arg("-d")
        .arg(workdir.path())
        .args(sources)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(
        javac.status.success(),
        "javac failed for {sources:?}: {}",
        String::from_utf8_lossy(&javac.stderr)
    );
    workdir
}

pub(crate) fn classes_with_stdlib(dir: &Path) -> Vec<Vec<u8>> {
    let mut class_paths = Vec::new();
    collect_files_with_ext(dir, "class", &mut class_paths);
    class_paths.sort();
    let mut binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
    binaries.extend(
        class_paths
            .iter()
            .map(|p| fs::read(p).expect("read .class")),
    );
    binaries
}

/// Runs a reachability fixture against OpenJDK with the optimizer on and off, and through the
/// JIT, so each mode must keep the methods only the tested edge reaches.
pub(crate) fn assert_reachability_fixture(source: PathBuf, entry_class: &str) {
    let sources = [source];
    assert_multi_source_differential_parity(&sources, entry_class, OptConfig::all_enabled());
    assert_multi_source_differential_parity(&sources, entry_class, OptConfig::disabled());
    assert_jit_cli_parity(&sources, entry_class, &[]);
}

pub(crate) fn fixture(name: &str) -> PathBuf {
    workspace_root().join("tests/fixtures").join(name)
}

pub(crate) fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).expect("the copy target folder is creatable");
    for entry in fs::read_dir(from).expect("the source folder is readable") {
        let entry = entry.expect("a folder entry is readable");
        let target = to.join(entry.file_name());
        if entry
            .file_type()
            .expect("an entry has a file type")
            .is_dir()
        {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("a file is copyable");
        }
    }
}

/// Compiles with `brolgac -cp`, runs the binary, and returns its standard output.
pub(crate) fn compile_and_run_classpath(
    work: &Path,
    classpath: &str,
    main: Option<&str>,
) -> String {
    let exe = compile_classpath(work, classpath, main);
    let run = Command::new(&exe).test_output(main.unwrap_or(classpath));
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("UTF-8 output")
}

/// Compiles with `brolgac -cp` and returns the path of the binary.
pub(crate) fn compile_classpath(work: &Path, classpath: &str, main: Option<&str>) -> PathBuf {
    let exe = work.join(format!("cp-{}", classpath.len() + main.map_or(0, str::len)));
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_brolgac"));
    cmd.current_dir(work)
        .args(["-cp", classpath, "-o"])
        .arg(&exe)
        .arg("--stdlib")
        .arg(stdlib_dir())
        .arg("--runtime")
        .arg(runtime_staticlib());
    if let Some(main) = main {
        cmd.args(["--main", main]);
    }
    let compiled = cmd.output().expect("failed to run brolgac");
    assert!(
        compiled.status.success(),
        "brolgac -cp {classpath} failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    exe
}

pub(crate) fn java_classpath(work: &Path, classpath: &str, main: &str) -> String {
    let run = oracle::java()
        .current_dir(work)
        .args(["-cp", classpath, main])
        .output()
        .expect("failed to run java");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("UTF-8 output")
}

pub(crate) fn run_tool(work: &Path, tool: &str, args: &[&str]) {
    let out = Command::new(tool)
        .current_dir(work)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {tool}: {e}"));
    assert!(
        out.status.success(),
        "{tool} {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// One way to run a compiled program.
#[derive(Clone, Copy)]
pub(crate) enum Compiled<'a> {
    Binary(&'static str, &'a Path),
    Jit,
}

/// Builds `class_name` with the optimizer on, and returns the folder that holds the program.
pub(crate) fn build_fixture_natively(class_name: &str) -> (TempDir, PathBuf) {
    build_fixture_with(class_name, OptConfig::all_enabled())
}

fn build_fixture_with(class_name: &str, opt: OptConfig) -> (TempDir, PathBuf) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{class_name}.java"))]],
        workdir.path(),
    );
    let mut class_binaries: Vec<Vec<u8>> = stdlib_classes().to_vec();
    let mut class_paths = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut class_paths);
    for path in &class_paths {
        class_binaries.push(fs::read(path).expect("read fixture class"));
    }
    let exe_path = workdir.path().join(class_name);
    compile_program_to_executable_with_opts(
        &class_binaries,
        class_name,
        runtime_staticlib(),
        &exe_path,
        opt,
    )
    .unwrap_or_else(|e| panic!("{class_name} compilation failed: {e}"));
    (workdir, exe_path)
}

/// Compiles a fixture with brolgac alone and runs it, for output the JVM does not share.
pub(crate) fn run_fixture_natively(
    class_name: &str,
    env: &[(&str, &str)],
    unset: &[&str],
) -> String {
    run_fixture_natively_with(class_name, OptConfig::all_enabled(), env, unset)
}

/// [`run_fixture_natively`] with a build of the caller's choosing.
pub(crate) fn run_fixture_natively_with(
    class_name: &str,
    opt: OptConfig,
    env: &[(&str, &str)],
    unset: &[&str],
) -> String {
    let (_workdir, exe_path) = build_fixture_with(class_name, opt);
    let mut command = Command::new(&exe_path);
    command.envs(env.iter().copied());
    for name in unset {
        command.env_remove(name);
    }
    let out = command.test_output(class_name);
    assert!(out.status.success(), "{class_name} failed: {out:?}");
    String::from_utf8(out.stdout).expect("UTF-8 output")
}

/// The `Code` attribute of `class`'s method `name` with `descriptor`, as its instructions and
/// exception table.
pub(crate) fn method_code<'c>(
    class: &'c mut ristretto_classfile::ClassFile,
    name: &str,
    descriptor: &str,
) -> (
    &'c mut Vec<ristretto_classfile::attributes::Instruction>,
    &'c mut Vec<ristretto_classfile::attributes::ExceptionTableEntry>,
) {
    use ristretto_classfile::attributes::Attribute;

    let pool = &class.constant_pool;
    let utf8 = |i: u16| pool.try_get_utf8(i).expect("a name").to_rust_string();
    let method = class
        .methods
        .iter_mut()
        .find(|m| utf8(m.name_index) == name && utf8(m.descriptor_index) == descriptor)
        .unwrap_or_else(|| panic!("no method {name}{descriptor}"));
    match method
        .attributes
        .iter_mut()
        .find(|a| matches!(a, Attribute::Code { .. }))
    {
        Some(Attribute::Code {
            code,
            exception_table,
            ..
        }) => (code, exception_table),
        _ => panic!("{name}{descriptor} has no code"),
    }
}

/// Writes each `(file name, text)` source into a temporary folder and compiles them with `javac`,
/// returning the class folder.
pub(crate) fn javac_sources_dir(sources: &[(&str, &str)]) -> TempDir {
    let src = TempDir::new().expect("temp dir");
    let paths: Vec<PathBuf> = sources
        .iter()
        .map(|(file, text)| {
            let path = src.path().join(file);
            fs::write(&path, text).expect("write source");
            path
        })
        .collect();
    javac_class_dir(&paths)
}

/// Replaces the first `target` instruction in `class_name`'s method `name` with `value`, and
/// rewrites the class file in `class_dir`. The method keeps its other instructions and its stack
/// map, so `value` must take as many bytes as `target` when the method has branches. The line
/// and variable tables go, because their offsets no longer match.
pub(crate) fn replace_first_instruction(
    class_dir: &Path,
    class_name: &str,
    name: &str,
    descriptor: &str,
    target: ristretto_classfile::attributes::Instruction,
    value: &[ristretto_classfile::attributes::Instruction],
) {
    use ristretto_classfile::{ClassFile, attributes::Attribute};

    let path = class_dir.join(format!("{class_name}.class"));
    let mut class =
        ClassFile::from_bytes(&fs::read(&path).expect("read the class")).expect("parse the class");
    {
        let (code, _) = method_code(&mut class, name, descriptor);
        let at = code
            .iter()
            .position(|i| *i == target)
            .unwrap_or_else(|| panic!("{name}{descriptor} has no {target:?}"));
        code.splice(at..=at, value.iter().cloned());
    }
    let pool = class.constant_pool.clone();
    let method = class
        .methods
        .iter_mut()
        .find(|m| {
            pool.try_get_utf8(m.name_index)
                .is_ok_and(|n| n.to_rust_string() == name)
                && pool
                    .try_get_utf8(m.descriptor_index)
                    .is_ok_and(|d| d.to_rust_string() == descriptor)
        })
        .expect("the method exists");
    for attribute in &mut method.attributes {
        if let Attribute::Code {
            max_stack,
            attributes,
            ..
        } = attribute
        {
            *max_stack = (*max_stack).max(4);
            attributes.retain(|a| matches!(a, Attribute::StackMapTable { .. }));
        }
    }
    let mut bytes = Vec::new();
    class.to_bytes(&mut bytes).expect("serialize the class");
    fs::write(&path, bytes).expect("write the class");
}

/// Has the program `cmd` starts get SIGKILL when the thread that starts it ends, so that a test
/// run that is killed leaves no program behind. For a program that may spin for good, which only
/// the test stops. The kernel watches the starting thread, so that thread must wait for the
/// program.
pub(crate) fn dies_with_test(cmd: &mut Command) -> &mut Command {
    crate::platform::end_with_starting_thread(cmd);
    cmd
}
