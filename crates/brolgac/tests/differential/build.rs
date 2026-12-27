//! Build options, project files, the library folder and index, caches, and the linker's output.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

use brolgac::{
    Assertions, Limits, OptConfig, ProgramSettings, Symbols, VerifyCodegen, project::ProjectSetting,
};
use tempfile::TempDir;

use super::common::{
    CachedJavac, assert_same_output, collect_files_with_ext, compile_java_stages,
    compile_program_to_executable_with_opts, copy_dir, fixture, fixtures_dir, javac_class_dir,
    javac_command, javac_with_stdlib, join_rethrowing, jspecify_annotations_cp, run_tool,
    runtime_staticlib, spawn_in_test, stdlib_classes, stdlib_dir, test_build, under_asan,
    workspace_root,
};
use crate::{
    compile_cache, javac_cache, oracle,
    platform::{self, on_linux},
    test_program::TestProgram,
    test_stdlib,
};

#[test]
fn reachable_nonempty_finalizer_warns_once_and_other_classes_do_not() {
    // Explanation example: `new Child()` produces this warning when `Child` inherits an overridden, nonempty `finalize()` from `Parent`.
    for (fixture_name, expected) in [
        ("FinalizerWarning.java", Some("FinalizerWarning$Parent")),
        (
            "findings/FinalizerNativeWarning.java",
            Some("FinalizerNativeWarning$Native"),
        ),
        ("FinalizerNoWarning.java", None),
    ] {
        let classes = javac_class_dir(&[fixture(fixture_name)]);
        let main = Path::new(fixture_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("a fixture has a UTF-8 stem");
        let run = |args: &[&str]| {
            Command::new(env!("CARGO_BIN_EXE_brolgac"))
                .arg("--no-project")
                .arg("-cp")
                .arg(classes.path())
                .args(["--main", main])
                .args(args)
                .arg("--stdlib")
                .arg(stdlib_dir())
                .arg("--runtime")
                .arg(runtime_staticlib())
                .output()
                .expect("run brolgac")
        };
        let check = run(&["--check", "--format=json"]);
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&check.stdout).expect("check JSON");
        let warnings = report["class_path_findings"].as_array();
        match expected {
            Some(class) => {
                let warnings = warnings.expect("finalizer warnings");
                assert_eq!(warnings.len(), 1, "{report}");
                assert_eq!(warnings[0]["kind"]["type"], "FinalizerNeverRuns");
                assert_eq!(warnings[0]["kind"]["class"], class);
                assert_eq!(warnings[0]["category"], "Ignored");
            }
            None => assert!(warnings.is_none(), "{report}"),
        }
        let output = TempDir::new().expect("output folder");
        let executable = output.path().join("program");
        let build = run(&["-o", executable.to_str().expect("UTF-8 path")]);
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let stderr = String::from_utf8_lossy(&build.stderr);
        assert_eq!(
            stderr.matches("finalizer never runs").count(),
            usize::from(expected.is_some()),
            "{stderr}"
        );
        assert_eq!(
            stderr.contains("warning[FinalizerNeverRuns]"),
            expected.is_some(),
            "{stderr}"
        );
        let binary = fs::read(&executable).expect("read built program");
        let json_build = run(&[
            "-o",
            executable.to_str().expect("UTF-8 path"),
            "--format=json",
        ]);
        assert!(
            json_build.status.success(),
            "{}",
            String::from_utf8_lossy(&json_build.stderr)
        );
        let build_report: serde_json::Value =
            serde_json::from_slice(&json_build.stdout).expect("build JSON");
        assert_eq!(
            build_report["findings"]
                .as_array()
                .expect("build findings")
                .len(),
            usize::from(expected.is_some()),
            "{build_report}"
        );
        assert_eq!(fs::read(&executable).expect("read rebuilt program"), binary);
    }
}

/// The status page's "Stack traces" row quotes the library's packages.
#[test]
fn status_page_quotes_the_library_packages() {
    let features = fs::read_to_string(workspace_root().join("tests/status/features.toml"))
        .expect("failed to read features.toml");
    let quoted = brolga_frontend::LIBRARY_PACKAGES
        .iter()
        .map(|p| format!("`{p}`"))
        .collect::<Vec<_>>()
        .join(", ");
    assert!(
        features.contains(&format!("({quoted})")),
        "the Stack traces row must quote ({quoted})"
    );
}

/// Each class and member of the library that a program can name and OpenJDK 25 lacks is on the
/// list of approved public surface.
#[test]
fn the_library_adds_no_unlisted_public_surface() {
    let output = Command::new("python3")
        .arg(workspace_root().join("scripts/guards/public_surface.py"))
        .arg("library")
        .arg(test_stdlib::dir())
        .output()
        .expect("python3 runs");
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A cached javac run, whether it stores the entry or replays it, leaves the output folder as
/// javac itself does.
#[test]
fn cached_javac_writes_what_javac_writes() {
    let source = fixture("LambdaMarkers.java");
    let compile = |cached: bool| {
        let out = TempDir::new().expect("failed to create temp dir");
        let mut cmd = javac_command();
        cmd.arg("-d").arg(out.path()).arg(&source);
        let status = if cached {
            cmd.cached_output()
        } else {
            cmd.output()
        }
        .expect("failed to invoke javac")
        .status;
        assert!(status.success());
        let mut files = Vec::new();
        collect_files_with_ext(out.path(), "class", &mut files);
        files.sort();
        files
            .iter()
            .map(|f| {
                let rel = f.strip_prefix(out.path()).expect("under out").to_owned();
                (rel, fs::read(f).expect("class file"))
            })
            .collect::<Vec<_>>()
    };
    let real = compile(false);
    assert!(!real.is_empty());
    assert_eq!(compile(true), real, "first cached run");
    assert_eq!(compile(true), real, "replayed run");
}

/// The compile cache compiles again when anything in its key changes: a class byte, the class
/// order, the entry class, an option, a program setting or the compiler. A hit returns the
/// artifacts the compile returned and links a program that prints the same.
#[test]
fn compile_cache_misses_on_a_changed_option_or_class_byte() {
    use compile_cache::{Program, Source};

    let workdir = TempDir::new().expect("failed to create temp dir");
    compile_java_stages(&[vec![fixture("CompileCacheProbe.java")]], workdir.path());
    let read = |name: &str| fs::read(workdir.path().join(name)).expect("class file");
    let probe = read("CompileCacheProbe.class");
    let other = read("CompileCacheProbeOther.class");
    let mut changed = probe.clone();
    let at = changed
        .windows(11)
        .position(|w| w == b"cache probe")
        .expect("the probe's string constant");
    changed[at + 9] = b'B';

    let with = |app: &[&Vec<u8>]| {
        let mut classes = stdlib_classes().to_vec();
        classes.extend(app.iter().map(|c| (*c).clone()));
        classes
    };
    let classes = with(&[&probe, &other]);
    let reordered = with(&[&other, &probe]);
    let byte_changed = with(&[&changed, &other]);
    let opt = OptConfig {
        keep_ir_text: true,
        ..OptConfig::all_enabled()
    };
    let no_inline = OptConfig {
        inline: false,
        ..opt.clone()
    };
    let assertions = ProgramSettings {
        assertions: Assertions::Enabled,
        ..ProgramSettings::default()
    };
    let limits = ProgramSettings {
        limits: Limits {
            max_heap: Some(64 << 20),
            stack_size: None,
        },
        ..ProgramSettings::default()
    };

    let root = TempDir::new().expect("failed to create cache dir");
    let compiler = compile_cache::this_compiler();
    let run = |compiler: &[u8], program: Program<'_>| {
        let exe = workdir.path().join("probe");
        let (artifacts, source) = compile_cache::compile_and_link(
            root.path(),
            compiler,
            &program,
            runtime_staticlib(),
            &exe,
        )
        .expect("compile");
        let out = Command::new(&exe).test_output(program.entry_class);
        assert!(out.status.success());
        (
            artifacts,
            source,
            String::from_utf8(out.stdout).expect("utf-8"),
        )
    };
    let program = |classes, entry_class, opt_config, settings| Program {
        class_binaries: classes,
        entry_class,
        opt_config,
        settings,
    };
    let default = ProgramSettings::default();

    let (first, source, out) = run(
        compiler,
        program(&classes, "CompileCacheProbe", &opt, default),
    );
    assert_eq!((source, out.as_str()), (Source::Compiled, "cache probe\n"));
    // A change that only the link reads reuses the object, and the link follows it.
    let kept = OptConfig {
        symbols: Symbols::Kept,
        ..opt.clone()
    };
    let exe = workdir.path().join("probe");
    assert_eq!(symbol_table(&exe), (false, false));
    let (_, source, out) = run(
        compiler,
        program(&classes, "CompileCacheProbe", &kept, default),
    );
    assert_eq!((source, out.as_str()), (Source::Cached, "cache probe\n"));
    assert_eq!(symbol_table(&exe), (true, true));
    let (hit, source, out) = run(
        compiler,
        program(&classes, "CompileCacheProbe", &opt, default),
    );
    assert_eq!((source, out.as_str()), (Source::Cached, "cache probe\n"));
    assert_eq!(hit.java_ir(), first.java_ir());
    assert_eq!(hit.jrt_ir(), first.jrt_ir());
    assert_eq!(hit.opt_stats, first.opt_stats);
    assert_eq!(hit.resources, first.resources);

    let misses = [
        (
            "class byte",
            compiler,
            program(&byte_changed, "CompileCacheProbe", &opt, default),
            "cache proBe\n",
        ),
        (
            "class order",
            compiler,
            program(&reordered, "CompileCacheProbe", &opt, default),
            "cache probe\n",
        ),
        (
            "entry class",
            compiler,
            program(&classes, "CompileCacheProbeOther", &opt, default),
            "other entry\n",
        ),
        (
            "option",
            compiler,
            program(&classes, "CompileCacheProbe", &no_inline, default),
            "cache probe\n",
        ),
        (
            "assertions",
            compiler,
            program(&classes, "CompileCacheProbe", &opt, assertions),
            "cache probe\n",
        ),
        (
            "limits",
            compiler,
            program(&classes, "CompileCacheProbe", &opt, limits),
            "cache probe\n",
        ),
        (
            "compiler",
            &[0u8; 32][..],
            program(&classes, "CompileCacheProbe", &opt, default),
            "cache probe\n",
        ),
    ];
    for (what, compiler, program, expected) in misses {
        let (_, source, out) = run(compiler, program);
        assert_eq!(
            (source, out.as_str()),
            (Source::Compiled, expected),
            "changed {what}"
        );
    }
}

/// The test library's folder is named by the javac cache's key for its javac run, so editing or
/// adding a library source gives a new folder, which is then built. Restoring a source returns
/// to the first folder, because the key reads contents, not times.
#[test]
fn library_folder_follows_every_library_source() {
    let workspace = TempDir::new().unwrap();
    for root in brolgac::stdlib::SOURCE_ROOTS {
        copy_dir(&workspace_root().join(root), &workspace.path().join(root));
    }
    let key = || {
        let out = TempDir::new().unwrap();
        javac_cache::key(&test_stdlib::command(workspace.path(), out.path()))
    };
    let original = key();
    assert_eq!(key(), original, "an unchanged tree keeps its folder");

    let jstdlib_source = workspace.path().join("jstdlib/java/lang/Enum.java");
    let text = fs::read_to_string(&jstdlib_source).unwrap();
    fs::write(&jstdlib_source, format!("{text}// edited\n")).unwrap();
    assert_ne!(
        key(),
        original,
        "an edited jstdlib source gives a new folder"
    );
    fs::write(&jstdlib_source, &text).unwrap();
    assert_eq!(
        key(),
        original,
        "the restored source returns to the first folder"
    );

    let classlib_source = workspace.path().join("classlib/src/java/util/EnumSet.java");
    let text = fs::read_to_string(&classlib_source).unwrap();
    fs::write(&classlib_source, format!("{text}// edited\n")).unwrap();
    assert_ne!(
        key(),
        original,
        "an edited classlib source gives a new folder"
    );
    fs::write(&classlib_source, &text).unwrap();

    fs::write(
        workspace.path().join("jstdlib/java/lang/AddedForTest.java"),
        "package java.lang;\n\nfinal class AddedForTest {\n}\n",
    )
    .unwrap();
    assert_ne!(key(), original, "an added source gives a new folder");
}

/// The class files under `dir` in the order the command line walks a class path folder: each
/// folder's entries sorted, folders entered where they sort.
fn walk_class_path(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("the class path folder is readable")
        .map(|e| e.expect("a folder entry is readable").path())
        .collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            walk_class_path(&entry, out);
        } else if entry.extension().is_some_and(|e| e == "class") {
            out.push(entry);
        }
    }
}

/// The library index lists every class file of the test library in class path order, and holds
/// for each exactly the facts a parse of that file gives.
#[test]
fn library_index_round_trips_every_class() {
    use brolga_frontend::{facts::ClassFacts, index::LibraryIndex};

    let dir = test_stdlib::dir();
    let index = LibraryIndex::open(dir).unwrap_or_else(|e| panic!("{e}"));
    let mut walked = Vec::new();
    walk_class_path(dir, &mut walked);
    let walked: Vec<String> = walked
        .iter()
        .map(|p| p.strip_prefix(dir).unwrap().to_str().unwrap().to_owned())
        .collect();
    let recorded: Vec<&str> = index
        .files
        .records
        .iter()
        .map(|r| r.path.as_str())
        .collect();
    assert_eq!(recorded, walked, "the index lists the class path order");
    assert_eq!(index.facts.len(), recorded.len());
    for (i, facts) in index.facts.iter().enumerate() {
        let bytes = index.files.read(i).unwrap_or_else(|e| panic!("{e}"));
        let cf = ristretto_classfile::ClassFile::from_slice(&bytes).unwrap();
        let mut parsed = ClassFacts::from_class_file(&cf).unwrap();
        // The index leaves out nests, because no program class is in one with a library class.
        parsed.nest_host = None;
        parsed.nest_members.clear();
        assert!(
            *facts == parsed,
            "{}: the index's facts differ from a parse of the file",
            recorded[i]
        );
    }
}

/// A library index from another compiler, a damaged or missing index, and a class file that is
/// gone or changed after the index was written are each refused, naming the folder.
#[test]
fn library_index_refuses_a_stale_folder() {
    use brolga_frontend::index::{INDEX_FILE, IndexError, LibraryIndex};

    let lib = TempDir::new().unwrap();
    let dir = lib.path();
    copy_dir(test_stdlib::dir(), dir);
    let index_path = dir.join(INDEX_FILE);
    let original = fs::read(&index_path).unwrap();
    let refused = |what: &str, check: fn(&IndexError) -> bool| {
        let e = LibraryIndex::open(dir).expect_err(what);
        assert!(check(&e), "{what}: {e:?}");
        let message = e.to_string();
        assert!(
            message.contains(&dir.display().to_string()) && message.contains("--build-stdlib"),
            "{what}: {message}"
        );
    };

    // Bytes 8 to 40 hold the compiler key, 40 to 72 the content key.
    let mut other_key = original.clone();
    other_key[8] ^= 1;
    fs::write(&index_path, &other_key).unwrap();
    refused("another compiler's key", |e| {
        matches!(e, IndexError::Stale { .. })
    });
    let mut other_content = original.clone();
    other_content[40] ^= 1;
    fs::write(&index_path, &other_content).unwrap();
    refused("a wrong content key", |e| {
        matches!(e, IndexError::Corrupt { .. })
    });
    fs::write(&index_path, &original[..original.len() - 1]).unwrap();
    refused("a truncated index", |e| {
        matches!(e, IndexError::Corrupt { .. })
    });
    fs::remove_file(&index_path).unwrap();
    refused("no index", |e| matches!(e, IndexError::Missing { .. }));
    fs::write(&index_path, &original).unwrap();

    let index = LibraryIndex::open(dir).unwrap_or_else(|e| panic!("{e}"));
    let position = |path: &str| {
        index
            .files
            .records
            .iter()
            .position(|r| r.path == path)
            .unwrap()
    };
    let string = position("java/lang/String.class");
    let integer = position("java/lang/Integer.class");
    let string_path = dir.join("java/lang/String.class");
    let bytes = fs::read(&string_path).unwrap();
    let read_refused = |what: &str, check: fn(&IndexError) -> bool| {
        let e = index.files.read(string).expect_err(what);
        assert!(check(&e), "{what}: {e:?}");
        let message = e.to_string();
        assert!(
            message.contains("java/lang/String.class")
                && message.contains(&dir.display().to_string()),
            "{what}: {message}"
        );
        index
            .files
            .read(integer)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
    };

    let mut same_size = bytes.clone();
    *same_size.last_mut().unwrap() ^= 1;
    fs::write(&string_path, &same_size).unwrap();
    read_refused("a changed byte", |e| {
        matches!(e, IndexError::ClassChanged { .. })
    });
    let mut longer = bytes.clone();
    longer.push(0);
    fs::write(&string_path, &longer).unwrap();
    read_refused("a longer file", |e| {
        matches!(e, IndexError::ClassChanged { .. })
    });
    fs::remove_file(&string_path).unwrap();
    read_refused("a deleted file", |e| {
        matches!(e, IndexError::ClassMissing { .. })
    });
    fs::write(&string_path, &bytes).unwrap();
    assert_eq!(index.files.read(string).unwrap(), bytes);
}

/// A program compiled against the indexed test library is byte-identical to the same program
/// compiled against that library's class files parsed in full, for the budget's hello and a sample
/// of fixtures. Both sides start from the same bytes and the same
/// settings record, so only the library path differs.
#[test]
fn library_index_compiles_match_full_parse() {
    use brolga_frontend::{IndexedLibrary, LibraryClasses};

    let dir = test_stdlib::dir();
    let mut walked = Vec::new();
    walk_class_path(dir, &mut walked);
    let library_bytes: Vec<Vec<u8>> = walked.iter().map(|p| fs::read(p).unwrap()).collect();
    let mut programs: Vec<(String, Vec<PathBuf>, String)> = vec![(
        "Hello".to_owned(),
        vec![workspace_root().join("tests/budget/Hello.java")],
        "Hello".to_owned(),
    )];
    for name in [
        "LambdaClassNames",
        "EnumPatternSwitches",
        "InterfacesAndItables",
        "RuntimeClassInit",
        "Exceptions",
        "RecordsAndSwitches",
        "LinkedHashMapAccessOrder",
        "FunctionInterfaces",
    ] {
        programs.push((
            name.to_owned(),
            vec![fixture(&format!("{name}.java"))],
            name.to_owned(),
        ));
    }

    let out = TempDir::new().unwrap();
    let runtime = runtime_staticlib();
    let opt = test_build(OptConfig::all_enabled());
    std::thread::scope(|scope| {
        for (name, sources, entry) in &programs {
            let (out, library_bytes, opt) = (out.path(), &library_bytes, &opt);
            scope.spawn(move || {
                let classes = TempDir::new().unwrap();
                let javac = javac_command()
                    .arg("-cp")
                    .arg(jspecify_annotations_cp())
                    .arg("-d")
                    .arg(classes.path())
                    .args(sources)
                    .cached_output()
                    .expect("failed to invoke javac");
                assert!(javac.status.success(), "javac failed for {name}");
                let mut paths = Vec::new();
                collect_files_with_ext(classes.path(), "class", &mut paths);
                paths.sort();
                let program: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();

                let (library, facts) =
                    LibraryClasses::open(&[dir.to_owned()]).unwrap_or_else(|e| panic!("{e}"));
                let indexed = out.join(format!("{name}-index"));
                brolgac::compile_program_to_executable_retaining(
                    Some(IndexedLibrary {
                        classes: &library,
                        facts,
                    }),
                    &program,
                    Default::default(),
                    entry,
                    runtime,
                    &indexed,
                    opt.clone(),
                    ProgramSettings::default(),
                    None,
                    &[],
                )
                .unwrap_or_else(|e| panic!("{name} against the index: {e}"));

                let mut all = library_bytes.clone();
                all.extend(program);
                let parsed = out.join(format!("{name}-parsed"));
                brolgac::compile_program_to_executable_with_resources(
                    &all,
                    entry,
                    runtime,
                    &parsed,
                    opt.clone(),
                    ProgramSettings::default(),
                    None,
                    &[],
                )
                .unwrap_or_else(|e| panic!("{name} against parsed classes: {e}"));
                assert!(
                    fs::read(&indexed).unwrap() == fs::read(&parsed).unwrap(),
                    "{name}: the executable built through the library index differs from the \
                     one built from the parsed class files"
                );
            });
        }
    });
}

/// Through the command line, a library folder whose index no longer matches a class the program
/// reaches is refused, naming the class or the folder, while the same folder passed as class
/// files compiles. A class the program never reaches is not read, so editing it changes
/// nothing, as `--stdlib`'s help says.
#[test]
fn compiling_against_a_stale_library_index_is_refused() {
    use brolga_frontend::index::INDEX_FILE;

    let work = TempDir::new().unwrap();
    let lib = work.path().join("lib");
    copy_dir(test_stdlib::dir(), &lib);
    let hello = javac_class_dir(&[workspace_root().join("tests/budget/Hello.java")]);
    let brolgac = |args: &[&std::ffi::OsStr], out: &str| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(work.path())
            .arg("--no-project")
            .args(args)
            .args(["--main", "Hello", "--runtime"])
            .arg(runtime_staticlib())
            .args(["-o", out])
            .output()
            .unwrap()
    };
    let with_index = |out: &str| {
        brolgac(
            &[
                "-cp".as_ref(),
                hello.path().as_os_str(),
                "--stdlib".as_ref(),
                lib.as_os_str(),
            ],
            out,
        )
    };
    let refused = |out: &str, expected: &[&str]| {
        let result = with_index(out);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        for text in expected {
            assert!(stderr.contains(text), "expected {text:?} in: {stderr}");
        }
        assert!(!work.path().join(out).exists(), "{out} must not be written");
    };
    let compiles = |result: std::process::Output, what: &str| {
        assert!(
            result.status.success(),
            "{what}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    let lib_text = lib.display().to_string();

    // An edit to a class hello never reaches is not seen.
    let unreached = lib.join("java/time/chrono/ChronoPeriodImpl.class");
    let unreached_bytes = fs::read(&unreached).unwrap();
    let mut edited = unreached_bytes.clone();
    edited.push(0);
    fs::write(&unreached, &edited).unwrap();
    compiles(with_index("unreached"), "an edited unreached class");
    fs::write(&unreached, &unreached_bytes).unwrap();

    // One byte of `String`'s source file name, at the same length, so the file still parses.
    let string = lib.join("java/lang/String.class");
    let original = fs::read(&string).unwrap();
    let at = original
        .windows(b"String.java".len())
        .position(|w| w == b"String.java")
        .expect("String.class names its source file");
    let mut changed = original.clone();
    changed[at + 5] = b'h';
    fs::write(&string, &changed).unwrap();
    refused(
        "changed",
        &[
            "java/lang/String.class",
            &lib_text,
            "changed after its library index",
        ],
    );
    let run = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .current_dir(work.path())
        .arg("--no-project")
        .arg("-cp")
        .arg(hello.path())
        .arg("--stdlib")
        .arg(&lib)
        .args(["--main", "Hello", "--run"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.code() == Some(1) && stderr.contains("changed after its library index"),
        "--run: {stderr}"
    );
    // `--check` stops the same way: the message as text, or a `failed` report with it as JSON.
    let check = |format: &str| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(work.path())
            .arg("--no-project")
            .arg("-cp")
            .arg(hello.path())
            .arg("--stdlib")
            .arg(&lib)
            .args(["--main", "Hello", "--check", &format!("--format={format}")])
            .output()
            .unwrap()
    };
    let text = check("text");
    let stderr = String::from_utf8_lossy(&text.stderr);
    assert!(
        text.status.code() == Some(1)
            && text.stdout.is_empty()
            && stderr.contains("changed after its library index"),
        "--check: {stderr}"
    );
    let json = check("json");
    assert_eq!(json.status.code(), Some(1));
    let report: serde_json::Value =
        serde_json::from_slice(&json.stdout).expect("--check --format=json prints a report");
    assert_eq!(report["outcome"], "failed", "{report}");
    let error = report["error"].as_str().expect("an error");
    assert!(
        error.contains("changed after its library index") && stderr.contains(error),
        "{report}"
    );
    compiles(
        brolgac(
            &[lib.as_os_str(), "-cp".as_ref(), hello.path().as_os_str()],
            "positional",
        ),
        "the changed folder as class files",
    );
    fs::write(&string, &original).unwrap();

    fs::remove_file(&string).unwrap();
    refused(
        "deleted",
        &[
            "java/lang/String.class",
            &lib_text,
            "is listed in the library index",
        ],
    );
    fs::write(&string, &original).unwrap();

    let index = lib.join(INDEX_FILE);
    let index_bytes = fs::read(&index).unwrap();
    let mut other_key = index_bytes.clone();
    other_key[8] ^= 1;
    fs::write(&index, &other_key).unwrap();
    refused("stale", &[&lib_text, "written by another build of brolgac"]);
    fs::write(&index, &index_bytes).unwrap();

    compiles(with_index("restored"), "the restored folder");
}

/// A copy of the compiler in a fresh folder, beside which it looks for its standard library, and
/// a compiled `Hello` to give it.
struct CopiedCompiler {
    dir: TempDir,
}

impl CopiedCompiler {
    fn new() -> Self {
        let dir = TempDir::new().expect("temp dir");
        fs::create_dir(dir.path().join("bin")).expect("bin dir");
        fs::copy(
            env!("CARGO_BIN_EXE_brolgac"),
            dir.path().join("bin/brolgac"),
        )
        .expect("copy compiler");
        let source = dir.path().join("Hello.java");
        fs::write(
            &source,
            "public class Hello { public static void main(String[] a) { System.out.println(\"hello\"); } }",
        )
        .expect("write source");
        run_tool(dir.path(), "javac", &["-d", "classes", "Hello.java"]);
        CopiedCompiler { dir }
    }

    fn stdlib(&self) -> PathBuf {
        self.dir.path().join("bin/stdlib")
    }

    /// Compiles `Hello` with the class path form, which uses the library beside the compiler.
    fn compile(&self, output: &str) -> std::process::Output {
        Command::new(self.dir.path().join("bin/brolgac"))
            .current_dir(self.dir.path())
            .args([
                "-cp",
                "classes",
                "--main",
                "Hello",
                "-o",
                output,
                "--runtime",
            ])
            .arg(runtime_staticlib())
            .output()
            .expect("failed to run the copied compiler")
    }
}

/// A folder named `stdlib` that brolgac did not create is never deleted or replaced, whether it
/// is a directory or a symbolic link, and the error names it.
#[test]
fn a_foreign_stdlib_folder_beside_the_compiler_survives() {
    let copied = CopiedCompiler::new();
    let foreign = copied.stdlib();
    fs::create_dir(&foreign).expect("foreign dir");
    fs::write(foreign.join("keep.txt"), "mine").expect("foreign file");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "compiled over a foreign stdlib folder: {stderr}"
    );
    assert!(stderr.contains(&foreign.display().to_string()), "{stderr}");
    assert_eq!(
        fs::read_to_string(foreign.join("keep.txt")).expect("file survives"),
        "mine"
    );
    assert_eq!(fs::read_dir(&foreign).expect("dir survives").count(), 1);

    fs::remove_file(foreign.join("keep.txt")).expect("clear");
    fs::remove_dir(&foreign).expect("clear");
    let target = copied.dir.path().join("elsewhere");
    fs::create_dir(&target).expect("link target");
    fs::write(target.join("keep.txt"), "mine").expect("target file");
    std::os::unix::fs::symlink(&target, &foreign).expect("symlink");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "compiled over a symlinked stdlib folder: {stderr}"
    );
    assert!(stderr.contains(&foreign.display().to_string()), "{stderr}");
    assert!(
        fs::symlink_metadata(&foreign)
            .expect("link survives")
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        fs::read_to_string(target.join("keep.txt")).expect("target survives"),
        "mine"
    );
}

/// Several compilers started at once against a missing library: one builds it, the others wait,
/// and every compile succeeds with a working binary.
#[test]
fn concurrent_compilers_share_one_library_build() {
    let copied = CopiedCompiler::new();
    let children: Vec<_> = (0..4)
        .map(|i| {
            Command::new(copied.dir.path().join("bin/brolgac"))
                .current_dir(copied.dir.path())
                .args([
                    "-cp",
                    "classes",
                    "--main",
                    "Hello",
                    "-o",
                    &format!("hello-{i}"),
                    "--runtime",
                ])
                .arg(runtime_staticlib())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn compiler")
        })
        .collect();
    for (i, child) in children.into_iter().enumerate() {
        let out = child.wait_with_output().expect("wait for compiler");
        assert!(
            out.status.success(),
            "compiler {i}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let run = Command::new(copied.dir.path().join(format!("hello-{i}"))).test_output("hello");
        assert_eq!(String::from_utf8_lossy(&run.stdout), "hello\n");
    }
    // The library is complete and replaced by nobody afterwards.
    let again = copied.compile("hello-again");
    assert!(
        again.status.success(),
        "{}",
        String::from_utf8_lossy(&again.stderr)
    );
    assert!(!String::from_utf8_lossy(&again.stderr).contains("built the standard library"));
}

/// `--build-stdlib` writes only into a missing or empty folder, so it never replaces anything,
/// not even a library it built before.
#[test]
fn build_stdlib_writes_only_into_a_missing_or_empty_folder() {
    let tmp = TempDir::new().expect("temp dir");
    let build = |out: &Path| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--build-stdlib")
            .arg(out)
            .output()
            .expect("run brolgac")
    };
    let foreign = tmp.path().join("out");
    fs::create_dir_all(foreign.join("generated-sources")).expect("foreign dir");
    fs::write(foreign.join("generated-sources/keep.txt"), "mine").expect("foreign file");
    let out = build(&foreign);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "built into a foreign folder: {stderr}"
    );
    assert!(stderr.contains(&foreign.display().to_string()), "{stderr}");
    assert_eq!(
        fs::read_to_string(foreign.join("generated-sources/keep.txt")).expect("file survives"),
        "mine"
    );

    let fresh = tmp.path().join("fresh");
    let out = build(&fresh);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::write(fresh.join("mine.txt"), "mine").expect("user file");
    let out = build(&fresh);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "rebuilt over an earlier build: {stderr}"
    );
    assert!(stderr.contains("missing or empty"), "{stderr}");
    assert_eq!(
        fs::read_to_string(fresh.join("mine.txt")).expect("survives"),
        "mine"
    );

    let empty = tmp.path().join("empty");
    fs::create_dir(&empty).expect("empty dir");
    let out = build(&empty);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The library is built for Java 25 whatever `javac` builds it: a newer one writes class files
/// of Java 25's version and the library states Java 25 as its release, naming the `javac` that
/// built it only as `java.version`. An older one is refused before anything is written. A shim
/// `javac` reports each version and hands every other run to the real one.
#[test]
fn the_library_is_java_25_whatever_javac_builds_it() {
    let tmp = TempDir::new().expect("temp dir");
    let real = String::from_utf8(
        Command::new("sh")
            .args(["-c", "command -v javac"])
            .output()
            .expect("find javac")
            .stdout,
    )
    .expect("a UTF-8 path");
    let build = |reported: &str, out: &Path| {
        let shims = tmp.path().join(format!("shim-{reported}"));
        fs::create_dir_all(&shims).expect("shim folder");
        let shim = shims.join("javac");
        fs::write(
            &shim,
            format!(
                "#!/bin/sh\nif [ \"$1\" = -version ]; then echo \"javac {reported}\"; exit 0; fi\nexec {} \"$@\"\n",
                real.trim()
            ),
        )
        .expect("write shim");
        fs::set_permissions(&shim, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .expect("make the shim executable");
        let path = std::env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![shims];
        paths.extend(std::env::split_paths(&path));
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .env("PATH", std::env::join_paths(paths).expect("a PATH"))
            .arg("--build-stdlib")
            .arg(out)
            .output()
            .expect("run brolgac")
    };

    let old = tmp.path().join("old");
    let out = build("21.0.2", &old);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "javac 21 built the library: {stderr}"
    );
    assert!(
        stderr.contains("javac 21.0.2 cannot build the standard library, which is Java 25"),
        "{stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(!old.exists(), "a refused build wrote {}", old.display());

    let newer = tmp.path().join("newer");
    let out = build("28-ea", &newer);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut classes = Vec::new();
    collect_files_with_ext(&newer, "class", &mut classes);
    assert!(classes.len() > 1000, "{} classes", classes.len());
    for class in &classes {
        let bytes = fs::read(class).expect("class file");
        assert_eq!(
            u16::from_be_bytes([bytes[6], bytes[7]]),
            69,
            "{}",
            class.display()
        );
    }
    let build_jdk = fs::read(newer.join("java/lang/BuildJdk.class")).expect("BuildJdk");
    let has = |text: &str| build_jdk.windows(text.len()).any(|w| w == text.as_bytes());
    // `java.version` names the javac; the release and class version are the library's.
    assert!(has("28-ea") && has("69.0") && !has("72.0"), "BuildJdk");
}

/// The default library folder's lock file and stamp are not followed through symbolic links,
/// an empty stamp does not make a folder the compiler's, a rebuild swaps folders by renaming,
/// and folders left by an interrupted rebuild are named but never removed.
#[test]
fn the_default_library_folder_follows_no_links_and_swaps_by_rename() {
    let copied = CopiedCompiler::new();
    let bin = copied.dir.path().join("bin");
    let elsewhere = copied.dir.path().join("elsewhere");
    fs::create_dir(&elsewhere).expect("elsewhere");

    let lock = bin.join("stdlib.lock");
    std::os::unix::fs::symlink(elsewhere.join("made-by-lock"), &lock).expect("lock link");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains("cannot lock") && stderr.contains("--stdlib"),
        "{stderr}"
    );
    assert!(
        !elsewhere.join("made-by-lock").exists(),
        "the lock link was followed"
    );
    fs::remove_file(&lock).expect("clear lock link");

    let stdlib = copied.stdlib();
    fs::create_dir(&stdlib).expect("stdlib dir");
    fs::write(stdlib.join("keep.txt"), "mine").expect("user file");
    fs::write(elsewhere.join("stamp"), "x").expect("stamp target");
    std::os::unix::fs::symlink(elsewhere.join("stamp"), stdlib.join(".brolgac-stamp"))
        .expect("stamp link");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "replaced a folder with a linked stamp: {stderr}"
    );
    assert!(stderr.contains(&stdlib.display().to_string()), "{stderr}");
    assert_eq!(
        fs::read_to_string(stdlib.join("keep.txt")).expect("survives"),
        "mine"
    );
    fs::remove_file(stdlib.join(".brolgac-stamp")).expect("clear stamp link");
    fs::write(stdlib.join(".brolgac-stamp"), "").expect("empty stamp");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "replaced a folder with an empty stamp: {stderr}"
    );
    assert_eq!(
        fs::read_to_string(stdlib.join("keep.txt")).expect("survives"),
        "mine"
    );
    fs::remove_dir_all(&stdlib).expect("clear stdlib");

    let crashed_old = bin.join("stdlib.old-crash");
    fs::create_dir(&crashed_old).expect("old leftover");
    fs::write(crashed_old.join(".brolgac-stamp"), "x").expect("old stamp");
    let crashed_build = bin.join("stdlib.building-crash");
    fs::create_dir(&crashed_build).expect("building leftover");
    let out = copied.compile("hello");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(
        crashed_old.exists() && crashed_build.exists(),
        "a leftover was removed"
    );
    assert!(
        stderr.contains("interrupted library rebuild")
            && stderr.contains("stdlib.old-crash")
            && stderr.contains("stdlib.building-crash"),
        "{stderr}"
    );
    fs::remove_dir_all(&crashed_old).expect("clear leftover");
    fs::remove_dir_all(&crashed_build).expect("clear leftover");

    fs::write(stdlib.join(".brolgac-stamp"), "1 2 3 4\n").expect("age the library");
    let out = copied.compile("hello");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_ne!(
        fs::read_to_string(stdlib.join(".brolgac-stamp")).expect("stamp"),
        "1 2 3 4\n"
    );
    let leftovers: Vec<_> = fs::read_dir(&bin)
        .expect("bin")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("stdlib.old-"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

/// A compiler reading the library holds a shared lock on `stdlib.lock`, so a compiler that
/// finds the library stale waits for it before building or replacing anything, and then
/// rebuilds it.
#[test]
fn a_stale_library_is_not_replaced_while_a_reader_holds_it() {
    let copied = CopiedCompiler::new();
    let first = copied.compile("hello");
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let stamp = copied.stdlib().join(".brolgac-stamp");
    fs::write(&stamp, "1 2 3 4\n").expect("make the library stale");

    let reader = fs::File::open(copied.dir.path().join("bin/stdlib.lock")).expect("lock file");
    reader.lock_shared().expect("shared lock");
    let mut child = Command::new(copied.dir.path().join("bin/brolgac"))
        .current_dir(copied.dir.path())
        .args([
            "-cp",
            "classes",
            "--main",
            "Hello",
            "-o",
            "hello-2",
            "--runtime",
        ])
        .arg(runtime_staticlib())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn compiler");
    std::thread::sleep(std::time::Duration::from_secs(3));
    assert!(
        child.try_wait().expect("poll").is_none(),
        "finished while the reader held the lock"
    );
    let building: Vec<_> = fs::read_dir(copied.dir.path().join("bin"))
        .expect("bin")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains("building"))
        .collect();
    assert!(
        building.is_empty(),
        "started building under a reader: {building:?}"
    );
    assert_eq!(fs::read_to_string(&stamp).expect("stamp"), "1 2 3 4\n");

    reader.unlock().expect("unlock");
    let out = child.wait_with_output().expect("wait");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("built the standard library"), "{stderr}");
    assert_ne!(fs::read_to_string(&stamp).expect("stamp"), "1 2 3 4\n");
}

/// The data that only `Class.getInterfaces`, the members about nesting and `Array.newInstance`
/// give a binary, by the symbols of `fixture` built with its symbols kept.
fn class_metadata_symbols(fixture: &str) -> Vec<String> {
    use object::{Object, ObjectSymbol};

    let work = TempDir::new().expect("temp dir");
    compile_java_stages(
        &[vec![fixtures_dir().join(format!("{fixture}.java"))]],
        work.path(),
    );
    let exe = work.path().join("program");
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .arg("--no-strip")
        .arg("-cp")
        .arg(work.path())
        .args(["--main", fixture, "--no-project", "-o"])
        .arg(&exe)
        .arg("--stdlib")
        .arg(stdlib_dir())
        .arg("--runtime")
        .arg(runtime_staticlib())
        .output()
        .expect("brolgac");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(exe).expect("the binary is readable");
    let file = object::File::parse(&*bytes).expect("the binary is an object file");
    file.symbols()
        .filter_map(|symbol| symbol.name().ok())
        // `_R` begins a function of the runtime's, which an unoptimized one keeps.
        .filter(|name| !name.starts_with("_R"))
        .filter(|name| name.ends_with("_relations") || name.ends_with("jrt_array_records"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn a_program_that_asks_for_no_class_metadata_carries_none() {
    assert_eq!(
        class_metadata_symbols("ClassMetadataUnused"),
        Vec::<String>::new()
    );
    let asked = class_metadata_symbols("ClassKinds");
    assert!(
        asked.iter().any(|name| name.ends_with("_relations")),
        "{asked:?}"
    );
    let made = class_metadata_symbols("ReflectArrayClasses");
    assert!(
        made.iter().any(|name| name.ends_with("jrt_array_records")),
        "{made:?}"
    );
}

/// Whether the binary at `exe` has a static symbol table, and whether it names the program's
/// methods. A stripped Mach-O binary still has a table, so there the names answer both.
fn symbol_table(exe: &Path) -> (bool, bool) {
    use object::{Object, ObjectSymbol};

    let bytes = fs::read(exe).expect("the binary is readable");
    let file = object::File::parse(&*bytes).expect("the binary is an object file");
    let mach_o = file.format() == object::BinaryFormat::MachO;
    // Mach-O puts `_` before every name.
    let method = if mach_o { "_jm_" } else { "jm_" };
    let names_methods = file
        .symbols()
        .any(|symbol| symbol.name().is_ok_and(|name| name.starts_with(method)));
    let has_table = if mach_o {
        names_methods
    } else {
        file.section_by_name(".symtab").is_some()
    };
    (has_table, names_methods)
}

/// The code of each generated method (`jm_` symbols) of the binary at `exe`, with its address. A
/// Mach-O symbol has no size, so there a method lasts until the next symbol.
fn generated_code(exe: &Path) -> Vec<(u64, Vec<u8>)> {
    use object::{Object, ObjectSection, ObjectSymbol, SymbolKind};

    let bytes = fs::read(exe).expect("the binary is readable");
    let file = object::File::parse(&*bytes).expect("the binary is an object file");
    let macho = file.format() == object::BinaryFormat::MachO;
    let starts: std::collections::BTreeSet<u64> = file
        .symbols()
        .filter(|symbol| symbol.kind() == SymbolKind::Text)
        .map(|symbol| symbol.address())
        .collect();
    let mut methods = Vec::new();
    for symbol in file.symbols() {
        let name = symbol.name().expect("a symbol has a readable name");
        // Mach-O puts an underscore before every name.
        let name = if macho {
            name.strip_prefix('_').unwrap_or(name)
        } else {
            name
        };
        if symbol.kind() != SymbolKind::Text || !name.starts_with("jm_") {
            continue;
        }
        let size = if macho {
            let next = starts.range(symbol.address() + 1..).next();
            next.map_or(0, |next| next - symbol.address())
        } else {
            symbol.size()
        };
        if size == 0 {
            continue;
        }
        let section = file
            .section_by_index(symbol.section_index().expect("a text symbol has a section"))
            .expect("a symbol's section exists");
        let code = section
            .data_range(symbol.address(), size)
            .expect("a symbol's range lies in its section")
            .expect("a text section has file data");
        methods.push((symbol.address(), code.to_vec()));
    }
    methods
}

/// The encodings of the instructions in the program's generated methods of the binary at `exe`,
/// with how many use each.
#[cfg(target_arch = "x86_64")]
fn generated_encodings(exe: &Path) -> std::collections::BTreeMap<String, usize> {
    use iced_x86::{Decoder, DecoderOptions};

    let mut counts = std::collections::BTreeMap::new();
    for (address, code) in generated_code(exe) {
        for instr in Decoder::with_ip(64, &code, address, DecoderOptions::NONE) {
            *counts.entry(format!("{:?}", instr.encoding())).or_insert(0) += 1;
        }
    }
    counts
}

/// The extension of ARMv8.0 that the instruction `word` belongs to, of those Cranelift can use:
/// `lse`, `fp16`, `dotprod`, `i8mm` and `pauth`. The patterns are from the Arm Architecture
/// Reference Manual's encoding index for A64.
#[cfg(target_arch = "aarch64")]
fn extension_above_armv8_0(word: u32) -> Option<&'static str> {
    let is = |mask: u32, value: u32| word & mask == value;
    // Atomic memory operations with their `swp`, then `cas`, then `casp`.
    if is(0x3b20_0c00, 0x3820_0000) || is(0x3fa0_7c00, 0x08a0_7c00) || is(0xbfa0_7c00, 0x0820_7c00)
    {
        return Some("lse");
    }
    // Scalar floating point on half precision. ARMv8.0 has only the conversions, `fcvt`.
    if is(0x5fe0_0000, 0x1ee0_0000) && !is(0xffff_7c00, 0x1ee2_4000) {
        return Some("fp16");
    }
    // `fmadd` and its three relatives on half precision.
    if is(0xffc0_0000, 0x1fc0_0000) {
        return Some("fp16");
    }
    if is(0x9f20_fc00, 0x0e00_9400) {
        return Some("dotprod");
    }
    // `usdot`, then the matrix products `smmla`, `ummla` and `usmmla`.
    if is(0xbfe0_fc00, 0x0e80_9c00) || is(0xdfe0_f400, 0x4e80_a400) {
        return Some("i8mm");
    }
    // Branches and returns that check a pointer. The forms in the hint space run everywhere.
    if is(0xfe9f_f800, 0xd61f_0800) || is(0xfe9f_f800, 0xd71f_0800) {
        return Some("pauth");
    }
    None
}

/// How many instructions the generated methods of the binary at `exe` hold, and how many of them
/// belong to each extension of ARMv8.0.
#[cfg(target_arch = "aarch64")]
fn generated_extensions(exe: &Path) -> (usize, std::collections::BTreeMap<&'static str, usize>) {
    let mut total = 0;
    let mut counts = std::collections::BTreeMap::new();
    for (_, code) in generated_code(exe) {
        for word in code.as_chunks().0 {
            total += 1;
            if let Some(extension) = extension_above_armv8_0(u32::from_le_bytes(*word)) {
                *counts.entry(extension).or_insert(0) += 1;
            }
        }
    }
    (total, counts)
}

/// Every test build verifies its CLIF, and the check changes no byte of what is built.
#[test]
fn the_codegen_verifier_is_on_in_a_test_build_and_changes_no_byte() {
    for opt in [OptConfig::all_enabled(), OptConfig::disabled()] {
        assert_eq!(test_build(opt).verify_codegen, VerifyCodegen::On);
    }
    let (work, classes) = javac_with_stdlib(&[fixture("StripParity.java")]);
    let build = |verify_codegen| {
        let exe = work.path().join("built");
        let opt = OptConfig {
            verify_codegen,
            ..OptConfig::all_enabled()
        };
        compile_program_to_executable_with_opts(
            &classes,
            "StripParity",
            runtime_staticlib(),
            &exe,
            opt,
        )
        .expect("compile");
        fs::read(&exe).expect("the built binary")
    };
    assert!(build(VerifyCodegen::On) == build(VerifyCodegen::Off));
}

/// Stripping changes only the file's size. Built both ways, a program prints what the JVM prints,
/// stack traces included, and a panic in the runtime reads the same whatever `RUST_BACKTRACE` says.
#[test]
fn a_program_prints_the_same_stripped_and_with_symbols() {
    use std::os::unix::process::ExitStatusExt;

    let work = TempDir::new().expect("temp dir");
    let classes = work.path().join("classes");
    let javac = javac_command()
        .arg("-d")
        .arg(&classes)
        .arg(fixture("StripParity.java"))
        .cached_output()
        .expect("javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let build = |flags: &[&str], name: &str| {
        let exe = work.path().join(name);
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .args(flags)
            .arg("-cp")
            .arg(&classes)
            .args(["--main", "StripParity", "--no-project", "-o"])
            .arg(&exe)
            .arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime_staticlib())
            .output()
            .expect("brolgac");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        exe
    };
    let stripped = build(&[], "stripped");
    let kept = build(&["--no-strip"], "kept");
    assert_eq!(symbol_table(&stripped), (false, false));
    assert_eq!(symbol_table(&kept), (true, true));
    let size = |exe: &Path| fs::metadata(exe).unwrap().len();
    assert!(size(&stripped) < size(&kept));

    let java = oracle::java()
        .arg("-cp")
        .arg(&classes)
        .arg("StripParity")
        .output()
        .expect("java");
    let observed = |out: &std::process::Output| {
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    for exe in [&stripped, &kept] {
        let out = Command::new(exe).test_output("StripParity");
        assert_eq!(observed(&out), observed(&java), "{}", exe.display());
    }

    // A value the runtime cannot read makes it panic.
    for backtrace in ["0", "1", "full"] {
        let [without, with] = [&stripped, &kept].map(|exe| {
            let out = Command::new(exe)
                .env("JRT_GC_STRESS", "often")
                .env("RUST_BACKTRACE", backtrace)
                .test_output("StripParity");
            assert_eq!(out.status.signal(), Some(libc::SIGABRT), "{out:?}");
            observed(&out)
        });
        assert_eq!(without, with, "RUST_BACKTRACE={backtrace}");
        let (_, stdout, stderr) = without;
        assert_eq!(stdout, "");
        let lines: Vec<&str> = stderr.lines().collect();
        assert!(
            matches!(
                lines[..],
                [place, message]
                    if place.starts_with("brolga runtime panicked at ")
                        && message.starts_with("invalid JRT_GC_STRESS=\"often\"")
            ),
            "RUST_BACKTRACE={backtrace}: {stderr}"
        );
    }
}

/// Rust's default panic hook prints instruction pointers when `RUST_BACKTRACE` asks, and a
/// privileged program's caller must not see them. The panic hook is the first call `main` makes,
/// so no runtime code can panic before it exists, and the signal handlers are the second.
#[cfg(target_arch = "x86_64")]
#[test]
fn main_installs_the_panic_hook_before_anything_else() {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind};
    use object::{Object, ObjectSection, ObjectSymbol, SymbolKind};

    let work = TempDir::new().expect("temp dir");
    let classes = work.path().join("classes");
    let javac = javac_command()
        .arg("-d")
        .arg(&classes)
        .arg(fixture("StripParity.java"))
        .cached_output()
        .expect("javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let exe = work.path().join("kept");
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .args(["--no-strip", "--no-project", "--main", "StripParity", "-cp"])
        .arg(&classes)
        .arg("-o")
        .arg(&exe)
        .arg("--stdlib")
        .arg(stdlib_dir())
        .arg("--runtime")
        .arg(runtime_staticlib())
        .output()
        .expect("brolgac");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let bytes = fs::read(&exe).expect("the binary is readable");
    let file = object::File::parse(&*bytes).expect("the binary is an object file");
    let symbol = |name: &str| {
        file.symbols()
            .find(|s| s.kind() == SymbolKind::Text && s.name() == Ok(name) && s.size() > 0)
            .unwrap_or_else(|| panic!("the binary has no function {name}"))
    };
    let main = symbol("main");
    let section = file
        .section_by_index(main.section_index().expect("main has a section"))
        .expect("main's section exists");
    let code = section
        .data_range(main.address(), main.size())
        .expect("main's range lies in its section")
        .expect("a text section has file data");
    // Cranelift calls a runtime function through a register loaded with its address.
    let mut loaded = std::collections::HashMap::new();
    let mut calls = Vec::new();
    for instr in Decoder::with_ip(64, code, main.address(), DecoderOptions::NONE) {
        if instr.mnemonic() == Mnemonic::Lea && instr.is_ip_rel_memory_operand() {
            loaded.insert(instr.op0_register(), instr.ip_rel_memory_address());
        } else if instr.flow_control() == FlowControl::IndirectCall
            && instr.op0_kind() == OpKind::Register
        {
            calls.push(loaded[&instr.op0_register()]);
        } else if instr.flow_control() == FlowControl::Call {
            calls.push(instr.near_branch_target());
        }
        if calls.len() == 2 {
            break;
        }
    }
    assert_eq!(
        calls,
        [
            symbol("jrt_install_panic_hook").address(),
            symbol("jrt_install_signal_handlers").address()
        ],
        "main's first two calls"
    );
}

/// Builds `tests/fixtures/<main>.java` at `flags`, checks that it prints what the JVM prints, and
/// returns the binary and its settings record.
fn build_at_cpu_level(work: &Path, main: &str, flags: &[&str], name: &str) -> (PathBuf, String) {
    let classes = work.join("classes");
    let javac = javac_command()
        .arg("-d")
        .arg(&classes)
        .arg(workspace_root().join(format!("tests/fixtures/{main}.java")))
        .cached_output()
        .expect("javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let java = oracle::java()
        .arg("-cp")
        .arg(&classes)
        .arg(main)
        .output()
        .expect("java")
        .stdout;
    let exe = work.join(name);
    // `generated_code` finds the methods by symbol.
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .args(flags)
        .arg("--no-strip")
        .arg("-cp")
        .arg(&classes)
        .arg("--main")
        .arg(main)
        .arg("--no-project")
        .arg("-o")
        .arg(&exe)
        .arg("--stdlib")
        .arg(stdlib_dir())
        .arg("--runtime")
        .arg(runtime_staticlib())
        .output()
        .expect("brolgac");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        Command::new(&exe).test_output(main).stdout,
        java,
        "{flags:?}"
    );
    let settings = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .arg("--settings")
        .arg(&exe)
        .output()
        .expect("brolgac --settings");
    let record = String::from_utf8(settings.stdout).expect("the settings record is UTF-8");
    (exe, record)
}

/// A default build needs only x86-64-v2, whatever CPU built it: its generated methods hold no
/// VEX or EVEX instruction. `--target-cpu=native` uses the build machine's AVX where it has
/// one. Both print what the JVM prints, and the settings record names each level.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_default_build_needs_only_x86_64_v2_and_records_its_level() {
    let work = TempDir::new().expect("temp dir");
    let (default, record) = build_at_cpu_level(work.path(), "OrbitSteps", &[], "default");
    assert!(record.contains("target-cpu = \"x86-64-v2\""), "{record}");
    let encodings = generated_encodings(&default);
    assert!(
        encodings.get("Legacy").is_some_and(|&n| n > 1000),
        "{encodings:?}"
    );
    assert_eq!(encodings.len(), 1, "only legacy encodings: {encodings:?}");

    let native = ["--target-cpu=native"];
    let (native, record) = build_at_cpu_level(work.path(), "OrbitSteps", &native, "native");
    assert!(record.contains("target-cpu = \"native\""), "{record}");
    if std::arch::is_x86_feature_detected!("avx") {
        let encodings = generated_encodings(&native);
        assert!(
            encodings.contains_key("VEX"),
            "native uses AVX: {encodings:?}"
        );
    }
}

/// A default build needs only ARMv8.0, whatever CPU built it: its generated methods hold no
/// instruction of a later extension. `--target-cpu=native` loads the smallest `double` through a
/// half-precision register where the build machine has them, and an ARMv8.0 CPU stops there with
/// an illegal instruction. Both print what the JVM prints, and the settings record names each
/// level.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_default_build_needs_only_armv8_0_and_records_its_level() {
    let work = TempDir::new().expect("temp dir");
    let (default, record) = build_at_cpu_level(work.path(), "SmallestDoubles", &[], "default");
    let (total, extensions) = generated_extensions(&default);
    assert!(total > 1000, "{total} instructions");
    assert!(extensions.is_empty(), "only ARMv8.0: {extensions:?}");
    assert!(record.contains("target-cpu = \"armv8.0-a\""), "{record}");

    let native = ["--target-cpu=native"];
    let (native, record) = build_at_cpu_level(work.path(), "SmallestDoubles", &native, "native");
    assert!(record.contains("target-cpu = \"native\""), "{record}");
    if std::arch::is_aarch64_feature_detected!("fp16") {
        let (_, extensions) = generated_extensions(&native);
        assert!(
            extensions.contains_key("fp16"),
            "native uses fp16: {extensions:?}"
        );
    }
}

/// A project file sets the program's settings, each command-line override is printed, and the
/// binary records the settings it was built with. The record holds the same bytes across build
/// settings, a rebuild gives the same binary, the same classes in another folder give the same
/// binary, and a file above a directory holding `.git` never applies. `java` with and without `-ea` gives the expected output.
#[test]
fn project_file_sets_settings_reports_overrides_and_is_recorded() {
    let work = TempDir::new().expect("temp dir");
    let app = work.path().join("app");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::create_dir(app.join(".git")).unwrap();
    fs::write(
        app.join("src/Hi.java"),
        "public class Hi { public static void main(String[] a) { boolean on = false; \
         assert on = true; System.out.println(\"assertions \" + on); } }",
    )
    .unwrap();
    let javac = javac_command()
        .arg("-d")
        .arg(app.join("build"))
        .arg(app.join("src/Hi.java"))
        .cached_output()
        .expect("javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    fs::write(
        app.join("brolga.toml"),
        "[program]\nmain = \"Hi\"\nclasspath = [\"build\"]\nassertions = false\n",
    )
    .unwrap();

    let java = |ea: bool| {
        let mut cmd = oracle::java();
        if ea {
            cmd.arg("-ea");
        }
        let out = cmd
            .arg("-cp")
            .arg(app.join("build"))
            .arg("Hi")
            .output()
            .expect("java");
        String::from_utf8(out.stdout).unwrap()
    };
    let build = |cwd: &Path, args: &[&str], exe: &str| {
        let exe = work.path().join(exe);
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(cwd)
            .args(args)
            .arg("-o")
            .arg(&exe)
            .arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime_staticlib())
            .output()
            .expect("brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        (exe, stderr)
    };
    let run = |exe: &Path| String::from_utf8(Command::new(exe).test_output("Hi").stdout).unwrap();
    let settings = |exe: &Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--settings")
            .arg(exe)
            .output()
            .expect("brolgac --settings");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };

    // The file alone: no override, assertions off as it says.
    let (plain, stderr) = build(&app, &[], "plain");
    assert!(!stderr.contains("from the command line"), "{stderr}");
    assert_eq!(run(&plain), java(false));

    // `-ea` overrides the file, and the build says so.
    let (ea, stderr) = build(&app, &["-ea"], "ea");
    assert!(
        stderr.contains("brolgac: assertions = true from the command line, brolga.toml says false"),
        "{stderr}"
    );
    assert_eq!(run(&ea), java(true));
    let record = settings(&ea);
    for line in [
        "project-file = true",
        "main = \"Hi\"",
        "classpath = [\"build\"]",
        "[[overrides]]",
    ] {
        assert!(record.contains(line), "{line} missing from\n{record}");
    }
    assert!(
        !record.contains(&*work.path().to_string_lossy()),
        "no absolute path:\n{record}"
    );

    // A rebuild is the same bytes, and the optimizer's settings leave the record alone.
    let (again, _) = build(&app, &[], "again");
    assert_eq!(fs::read(&plain).unwrap(), fs::read(&again).unwrap());
    for flags in [
        &["--opt-java=off"][..],
        &["--trap-proofs"],
        &["--opt-java=off", "--trap-proofs"],
    ] {
        let (exe, _) = build(&app, flags, "flags");
        assert_eq!(settings(&exe), settings(&plain), "{flags:?}");
        assert_eq!(run(&exe), java(false), "{flags:?}");
    }

    // Found from a subdirectory.
    let (sub, stderr) = build(&app.join("src"), &[], "sub");
    assert!(stderr.contains("brolgac: project file"), "{stderr}");
    assert_eq!(run(&sub), java(false));

    // A file above `.git` does not apply; the command line then reports itself in one line.
    fs::write(
        work.path().join("brolga.toml"),
        "[program]\nmain = \"Nope\"\n",
    )
    .unwrap();
    let other = work.path().join("other");
    fs::create_dir_all(other.join(".git")).unwrap();
    let cp = app.join("build").display().to_string();
    let (from_other, stderr) = build(&other, &["-cp", &cp, "--main", "Hi"], "from-other");
    assert!(
        !stderr.contains("brolga.toml"),
        "naming the program prints nothing: {stderr}"
    );

    // The same class in a folder with a longer name, named by an absolute path, gives the same
    // bytes, and neither binary holds a path of this machine.
    let moved = work.path().join("a-folder-with-a-longer-name/build");
    fs::create_dir_all(&moved).unwrap();
    fs::copy(app.join("build/Hi.class"), moved.join("Hi.class")).unwrap();
    let moved_cp = moved.display().to_string();
    let (moved_exe, _) = build(&other, &["-cp", &moved_cp, "--main", "Hi"], "moved");
    let bytes = fs::read(&from_other).unwrap();
    assert!(
        bytes == fs::read(&moved_exe).unwrap(),
        "the class path's folder changed the binary:\n{}",
        settings(&moved_exe)
    );
    let work_path = work.path().to_string_lossy();
    assert!(
        !bytes
            .windows(work_path.len())
            .any(|w| w == work_path.as_bytes()),
        "the binary holds {work_path}"
    );
    let (_, stderr) = build(&other, &["-cp", &cp, "--main", "Hi", "-ea"], "other-ea");
    assert!(
        stderr.contains("brolgac: no brolga.toml; from the command line: assertions = true\n"),
        "{stderr}"
    );
    let (_, stderr) = build(
        &other,
        &["--no-project", "-cp", &cp, "--main", "Hi"],
        "quiet",
    );
    assert!(!stderr.contains("brolga.toml"), "{stderr}");

    // Under `--run` both streams are the program's, with or without a file, overridden or not.
    let jvm = |ea: bool| {
        let mut cmd = oracle::java();
        if ea {
            cmd.arg("-ea");
        }
        cmd.arg("-cp")
            .arg(app.join("build"))
            .arg("Hi")
            .output()
            .expect("java")
    };
    let brolgac = |cwd: &Path, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(cwd)
            .args(args)
            .arg("--stdlib")
            .arg(stdlib_dir())
            .test_output("Hi")
    };
    let run_overridden = brolgac(&app, &["-ea", "--run"]);
    assert_same_output("--run over brolga.toml", &run_overridden, &jvm(true));
    let run_no_file = brolgac(&other, &["-cp", &cp, "--main", "Hi", "--run"]);
    assert_same_output("--run without brolga.toml", &run_no_file, &jvm(false));

    // `--check` lists the override in its report and prints nothing about settings.
    let check = brolgac(&app, &["-ea", "--check", "--format=json"]);
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&check.stdout).expect("check JSON");
    assert_eq!(
        report["project_overrides"],
        serde_json::json!([{"setting": "assertions", "file": false, "command-line": true}])
    );
    let stderr = String::from_utf8_lossy(&check.stderr);
    assert!(!stderr.contains("from the command line"), "{stderr}");
}

/// A folder with the classes `First` and `Second`, which print their own names, and an empty
/// folder `out` for builds to write into.
struct OutputFolder {
    work: TempDir,
}

impl OutputFolder {
    fn new() -> Self {
        let work = TempDir::new().expect("temp dir");
        let sources = ["First", "Second"].map(|name| {
            let path = work.path().join(format!("{name}.java"));
            let text = format!(
                "public class {name} {{ public static void main(String[] args) \
                 {{ System.out.println(\"{name}\"); }} }}"
            );
            fs::write(&path, text).expect("write source");
            path
        });
        let compiled = javac_command()
            .arg("-d")
            .arg(work.path().join("classes"))
            .args(&sources)
            .cached_output()
            .expect("run javac");
        assert!(
            compiled.status.success(),
            "{}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        fs::create_dir(work.path().join("out")).expect("output folder");
        Self { work }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.work.path().join(name)
    }

    fn build(&self, main: &str, output: &str, runtime: &Path) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_brolgac"));
        cmd.current_dir(self.path("out"))
            .args(["--no-project", "--main", main, "-o", output, "-cp"])
            .arg(self.path("classes"))
            .arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime);
        cmd
    }

    /// The names in `out`.
    fn written(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(self.path("out"))
            .expect("read the output folder")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    fn run(&self, output: &str) -> String {
        let run = Command::new(self.path("out").join(output)).test_output(output);
        assert!(
            run.status.success(),
            "{output}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        String::from_utf8(run.stdout).expect("UTF-8 output")
    }

    /// Puts the shell script `body` first on `cmd`'s `PATH` as `cc`. The script finds the real
    /// one in `$REAL_CC`.
    fn replace_cc(&self, cmd: &mut Command, body: &str) {
        use std::os::unix::fs::PermissionsExt;

        let path = std::env::var_os("PATH").expect("PATH");
        let real = std::env::split_paths(&path)
            .map(|dir| dir.join("cc"))
            .find(|cc| cc.is_file())
            .expect("cc on PATH");
        let bin = self.path("bin");
        let script = bin.join("cc");
        if !script.exists() {
            fs::create_dir_all(&bin).expect("script folder");
            fs::write(&script, format!("#!/bin/sh\n{body}")).expect("write script");
            fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        let with_script =
            std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path)))
                .expect("PATH");
        cmd.env("PATH", with_script).env("REAL_CC", real);
    }
}

fn assert_built(cmd: &mut Command) {
    let out = cmd.output().expect("run brolgac");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A build changes its output and no file beside it, so a user's files there survive, whatever
/// they are called. An output that already exists is replaced.
#[test]
fn a_build_writes_only_its_output() {
    let folder = OutputFolder::new();
    let out = folder.path("out");
    fs::write(out.join("app.o"), "mine").expect("write");
    fs::write(out.join("server.o"), "mine too").expect("write");
    fs::write(folder.path("elsewhere"), "linked to").expect("write");
    std::os::unix::fs::symlink(folder.path("elsewhere"), out.join("link.o")).expect("symlink");
    fs::create_dir(out.join("folder.o")).expect("mkdir");
    fs::write(out.join("folder.o/kept"), "kept").expect("write");

    // `server.v2` shares a stem with `server.o`, and `own.o` is itself named as an object file.
    for output in ["app", "link", "folder", "server.v2", "own.o"] {
        assert_built(&mut folder.build("First", output, runtime_staticlib()));
        assert_eq!(folder.run(output), "First\n", "{output}");
    }
    fs::write(out.join("app"), "an old build").expect("write");
    assert_built(&mut folder.build("Second", "app", runtime_staticlib()));
    assert_eq!(folder.run("app"), "Second\n");

    assert_eq!(
        folder.written(),
        [
            "app",
            "app.o",
            "folder",
            "folder.o",
            "link",
            "link.o",
            "own.o",
            "server.o",
            "server.v2"
        ]
    );
    let read = |path: PathBuf| fs::read_to_string(path).expect("read");
    assert_eq!(read(out.join("app.o")), "mine");
    assert_eq!(read(out.join("server.o")), "mine too");
    assert_eq!(read(out.join("folder.o/kept")), "kept");
    assert_eq!(read(folder.path("elsewhere")), "linked to");
    assert!(
        fs::symlink_metadata(out.join("link.o"))
            .expect("link.o")
            .is_symlink()
    );
}

/// A failed link leaves no file behind, and its message says what the object file's path is.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS expectation: GNU ld's messages and the object's path under /proc"
)]
fn a_failed_link_leaves_nothing_behind() {
    let folder = OutputFolder::new();
    fs::write(folder.path("out/app.o"), "mine").expect("write");
    // An archive with no members, so every runtime symbol the program uses is undefined.
    let runtime = folder.path("empty.a");
    fs::write(&runtime, "!<arch>\n").expect("write archive");
    let temp = folder.path("tmp");
    fs::create_dir(&temp).expect("mkdir");

    let out = folder
        .build("First", "app", &runtime)
        .env("TMPDIR", &temp)
        .output()
        .expect("run brolgac");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    for expected in [
        "linker failed: /proc/",
        "in the linker's output is the object file brolgac made from your program",
        "undefined reference to",
    ] {
        assert!(stderr.contains(expected), "{expected}: {stderr}");
    }
    assert_eq!(folder.written(), ["app.o"]);
    assert_eq!(
        fs::read_to_string(folder.path("out/app.o")).expect("read"),
        "mine"
    );
    assert_eq!(fs::read_dir(&temp).expect("read tmp").count(), 0);
}

/// Builds over a binary and over a symlink with each failing build of `failures`, and checks that
/// each names its error and leaves the output path as it was. `failures` gets the output's name
/// and returns each build with what its message says.
fn assert_failed_builds_keep_the_output(
    folder: &OutputFolder,
    failures: impl Fn(&str) -> Vec<(Command, &'static str)>,
) {
    use std::os::unix::fs::{MetadataExt, symlink};

    let out = folder.path("out");
    assert_built(&mut folder.build("First", "app", runtime_staticlib()));
    fs::write(folder.path("target"), "linked to").expect("write");
    symlink(folder.path("target"), out.join("link")).expect("symlink");
    let identity = || {
        ["app", "link"].map(|name| {
            let found = fs::symlink_metadata(out.join(name)).expect(name);
            (found.ino(), found.mode(), found.mtime(), found.mtime_nsec())
        })
    };
    let before = identity();
    let bytes = fs::read(out.join("app")).expect("read app");
    let temp = folder.path("tmp");
    fs::create_dir(&temp).expect("mkdir");

    for output in ["app", "link"] {
        for (mut cmd, expected) in failures(output) {
            let failed = cmd.env("TMPDIR", &temp).output().expect("run brolgac");
            let stderr = String::from_utf8_lossy(&failed.stderr);
            assert_eq!(failed.status.code(), Some(1), "{stderr}");
            assert!(stderr.contains(expected), "{expected}: {stderr}");
        }
    }

    assert_eq!(identity(), before);
    assert_eq!(fs::read(out.join("app")).expect("read app"), bytes);
    assert_eq!(
        fs::read_link(out.join("link")).expect("still a link"),
        folder.path("target")
    );
    assert_eq!(
        fs::read_to_string(folder.path("target")).expect("read"),
        "linked to"
    );
    assert_eq!(folder.written(), ["app", "link"]);
    assert_eq!(fs::read_dir(&temp).expect("read tmp").count(), 0);
}

/// A build whose link fails leaves the output path as it was, whether the linker wrote nothing
/// or stopped part way.
#[test]
fn a_failed_link_keeps_the_previous_output() {
    const FAIL_PART_WAY: &str = r#"
while [ "$1" != "-o" ]; do shift; done
echo partial > "$2"
exit 1
"#;
    let folder = OutputFolder::new();
    let empty = folder.path("empty.a");
    fs::write(&empty, "!<arch>\n").expect("write archive");
    assert_failed_builds_keep_the_output(&folder, |output| {
        let undefined_symbols = folder.build("Second", output, &empty);
        let mut part_way = folder.build("Second", output, runtime_staticlib());
        folder.replace_cc(&mut part_way, FAIL_PART_WAY);
        vec![
            (undefined_symbols, "linker failed"),
            (part_way, "linker failed"),
        ]
    });
}

/// A build whose copy of the linked executable stops part way leaves the output path as it was.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: only Linux copies the executable with cp"
)]
fn a_failed_copy_keeps_the_previous_output() {
    use std::os::unix::fs::PermissionsExt;

    let folder = OutputFolder::new();
    // A `cp` that fills part of its destination, then fails.
    let tools = folder.path("failing-cp");
    fs::create_dir(&tools).expect("mkdir");
    fs::write(
        tools.join("cp"),
        "#!/bin/sh\necho partial > \"$3\"\necho disk full >&2\nexit 1\n",
    )
    .expect("write script");
    fs::set_permissions(tools.join("cp"), fs::Permissions::from_mode(0o755)).expect("chmod");
    let path = std::env::var_os("PATH").expect("PATH");
    let with_failing_cp =
        std::env::join_paths(std::iter::once(tools).chain(std::env::split_paths(&path)))
            .expect("PATH");
    assert_failed_builds_keep_the_output(&folder, |output| {
        let mut no_copy = folder.build("Second", output, runtime_staticlib());
        no_copy.env("PATH", &with_failing_cp);
        vec![(no_copy, "disk full")]
    });
}

/// An output that is one of the inputs is refused, and the input keeps its bytes.
#[test]
fn an_output_that_is_an_input_is_refused() {
    let folder = OutputFolder::new();
    let jar = folder.path("out").join("app.jar");
    let packed = Command::new("jar")
        .args(["--create", "--file"])
        .arg(&jar)
        .arg("-C")
        .arg(folder.path("classes"))
        .arg(".")
        .output()
        .expect("run jar");
    assert!(packed.status.success(), "{packed:?}");
    let project = folder.path("out").join("brolga.toml");
    fs::write(
        &project,
        "[program]\nclasspath = [\"app.jar\"]\nmain = \"First\"\n",
    )
    .expect("write");

    let class = folder.path("classes").join("First.class");
    let build = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(folder.path("out"))
            .args(args)
            .arg("--runtime")
            .arg(runtime_staticlib())
            .output()
            .expect("run brolgac")
    };
    let cases: [(&Path, &[&str]); 4] = [
        (
            &jar,
            &[
                "--no-project",
                "--main=First",
                "-cp",
                "app.jar",
                "-o",
                "app.jar",
            ],
        ),
        (
            &class,
            &[
                "--no-project",
                "--main=First",
                "-cp",
                "../classes",
                "-o",
                "../classes/First.class",
            ],
        ),
        (&project, &["-o", "brolga.toml"]),
        (&jar, &["-o", "../out/app.jar"]),
    ];
    for (input, args) in cases {
        let before = fs::read(input).expect("read the input");
        let refused = build(args);
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains("would overwrite an input of this build"),
            "{args:?}: {stderr}"
        );
        assert!(
            fs::read(input).expect("read the input") == before,
            "{args:?} changed {}",
            input.display()
        );
    }
}

/// A build treats an output that is not a plain file as `cc -o` does: a symlink to a file with
/// contents is replaced, a device takes the bytes, and a directory or a missing folder is an
/// error.
#[test]
fn an_output_that_is_not_a_plain_file_is_treated_as_cc_treats_it() {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt, symlink};

    let folder = OutputFolder::new();
    let out = folder.path("out");
    let source = folder.path("empty.c");
    fs::write(&source, "int main(void) { return 0; }\n").expect("write");
    let cc = |output: &str| {
        Command::new("cc")
            .arg(&source)
            .args(["-o", output])
            .current_dir(&out)
            .output()
            .expect("run cc")
    };
    let brolgac = |output: &str| {
        folder
            .build("First", output, runtime_staticlib())
            .output()
            .expect("run brolgac")
    };
    type Build<'a> = &'a dyn Fn(&str) -> std::process::Output;
    let both: [(&str, Build); 2] = [("cc", &cc), ("brolgac", &brolgac)];

    for (who, build) in both {
        let target = folder.path(&format!("{who}-target"));
        fs::write(&target, "linked to").expect("write");
        let [link, device, directory] =
            ["link", "device", "directory"].map(|kind| format!("{who}-{kind}"));
        symlink(&target, out.join(&link)).expect("symlink");
        symlink("/dev/null", out.join(&device)).expect("symlink");
        fs::create_dir(out.join(&directory)).expect("mkdir");
        fs::write(out.join(&directory).join("kept"), "kept").expect("write");

        for output in [&link, &device] {
            let built = build(output);
            assert!(
                built.status.success(),
                "{output}: {}",
                String::from_utf8_lossy(&built.stderr)
            );
        }
        assert!(
            fs::symlink_metadata(out.join(&link))
                .expect("link")
                .is_file(),
            "{who} replaces the link"
        );
        assert_eq!(fs::read_to_string(&target).expect("read"), "linked to");
        // Apple's linker replaces a link to a device, and `brolgac` keeps it everywhere.
        if who == "brolgac"
            || on_linux("needs a macOS expectation: `cc` replaces a link to a device")
        {
            assert_eq!(
                fs::read_link(out.join(&device)).expect("still a link"),
                Path::new("/dev/null"),
                "{who}"
            );
            assert!(
                fs::metadata(out.join(&device))
                    .expect("device")
                    .file_type()
                    .is_char_device(),
                "{who}"
            );
        }

        for output in [directory.as_str(), "missing/app"] {
            assert!(!build(output).status.success(), "{who}: {output}");
        }
        assert_eq!(
            fs::read_to_string(out.join(&directory).join("kept")).expect("read"),
            "kept"
        );
        assert!(!out.join("missing").exists(), "{who}");
    }

    assert_eq!(folder.run("brolgac-link"), "First\n");
    let mode = |name: &str| {
        fs::metadata(out.join(name))
            .expect(name)
            .permissions()
            .mode()
    };
    assert_eq!(mode("brolgac-link"), mode("cc-link"));
    let refused = brolgac("brolgac-directory");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("cannot write the output brolgac-directory: "),
        "{stderr}"
    );
    // A link to nothing is replaced too, where `cc` would create its target.
    symlink(folder.path("absent"), out.join("brolgac-dangling")).expect("symlink");
    assert_built(&mut folder.build("First", "brolgac-dangling", runtime_staticlib()));
    assert_eq!(folder.run("brolgac-dangling"), "First\n");
    assert!(!folder.path("absent").exists());

    // Nothing is left of the copies that could not be renamed.
    assert_eq!(
        folder.written(),
        [
            "brolgac-dangling",
            "brolgac-device",
            "brolgac-directory",
            "brolgac-link",
            "cc-device",
            "cc-directory",
            "cc-link"
        ]
    );
}

/// Two builds whose links overlap each link their own object file, into different outputs or
/// into the same one, which ends up holding one of the two executables whole.
#[test]
fn builds_at_once_into_one_folder_link_their_own_objects() {
    // The first build's `cc` writes half of its executable where it was told to, waits while the
    // second writes all of its own, then writes the other half. Were the two told to write one
    // file, it would hold parts of both. Each also keeps what it linked.
    const IN_TURNS: &str = r#"
out=
previous=
for argument in "$@"; do
    [ "$previous" = -o ] && out=$argument
    previous=$argument
done
whole="$TURNS/$ROLE"
"$REAL_CC" "$@" -o "$whole" || exit 1
await() {
    tries=0
    while [ ! -e "$TURNS/$1" ]; do
        tries=$((tries + 1))
        [ "$tries" -lt 2400 ] || exit 1
        sleep 0.05
    done
}
if [ "$ROLE" = First ]; then
    half=$(($(wc -c < "$whole") / 2))
    head -c "$half" "$whole" > "$out"
    touch "$TURNS/half-written"
    await all-written
    dd if="$whole" of="$out" bs="$half" skip=1 seek=1 conv=notrunc status=none
    chmod +x "$out"
else
    await half-written
    cat "$whole" > "$out"
    chmod +x "$out"
    touch "$TURNS/all-written"
fi
"#;
    let folder = OutputFolder::new();
    let read = |path: PathBuf| fs::read(path).expect("read an executable");
    // The two names differ only after the dot.
    for (round, outputs) in [["app.first", "app.second"], ["app", "app"]]
        .iter()
        .enumerate()
    {
        let turns = folder.path(&format!("turns-{round}"));
        fs::create_dir(&turns).expect("mkdir");
        let builds: Vec<_> = ["First", "Second"]
            .into_iter()
            .zip(outputs)
            .map(|(main, output)| {
                let mut cmd = folder.build(main, output, runtime_staticlib());
                folder.replace_cc(&mut cmd, IN_TURNS);
                cmd.env("TURNS", &turns)
                    .env("ROLE", main)
                    .stderr(Stdio::piped())
                    .spawn()
                    .expect("spawn brolgac")
            })
            .collect();
        for build in builds {
            let out = build.wait_with_output().expect("wait for brolgac");
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let linked = ["First", "Second"].map(|main| read(turns.join(main)));
        let built = outputs.map(|output| read(folder.path("out").join(output)));
        if outputs[0] == outputs[1] {
            assert!(
                linked.contains(&built[0]),
                "the output is neither executable"
            );
        } else {
            assert!(built == linked, "an output is not its own executable");
        }
    }
    assert_eq!(folder.run("app.first"), "First\n");
    assert_eq!(folder.run("app.second"), "Second\n");
    let last = folder.run("app");
    assert!(last == "First\n" || last == "Second\n", "{last}");
    assert_eq!(folder.written(), ["app", "app.first", "app.second"]);
}

/// A umask that takes the owner's own access still gives an executable with the mode `cc` would
/// give. An empty `TMPDIR` means `/tmp` and not the current folder, and one that cannot be
/// written is reported as that.
#[test]
fn the_link_does_not_depend_on_the_umask_or_an_empty_tmpdir() {
    use std::os::unix::{fs::PermissionsExt, process::CommandExt};

    let under_umask = |mut cmd: Command, umask: libc::mode_t| {
        // SAFETY: `umask` is async-signal-safe.
        unsafe {
            cmd.pre_exec(move || {
                libc::umask(umask);
                Ok(())
            });
        }
        cmd
    };
    let folder = OutputFolder::new();
    // Compiled ahead, since `cc` cannot compile under a umask that takes read access from the
    // files it passes between its stages.
    let source = folder.path("main.c");
    fs::write(&source, "int main(void) { return 0; }\n").expect("write source");
    let object = folder.path("main.o");
    let mut compile = Command::new("cc");
    compile.arg("-c").arg(&source).arg("-o").arg(&object);
    assert_built(&mut compile);
    let mode = |path: PathBuf| {
        let found = fs::metadata(path).expect("the executable");
        found.permissions().mode() & 0o777
    };
    for umask in [0o022, 0o077, 0o222, 0o477] {
        let reference = folder.path(&format!("cc-{umask:o}"));
        let mut cc = Command::new("cc");
        cc.arg(&object).arg("-o").arg(&reference);
        assert_built(&mut under_umask(cc, umask));
        let output = format!("app-{umask:o}");
        // Once where there is no output, and once over the one just built.
        for _ in 0..2 {
            let build = folder.build("First", &output, runtime_staticlib());
            assert_built(&mut under_umask(build, umask));
        }
        assert_eq!(
            mode(folder.path("out").join(&output)),
            mode(reference),
            "umask {umask:o}"
        );
        // A program that cannot read its own file cannot be traced, which LeakSanitizer needs.
        let owner_only = fs::Permissions::from_mode(0o700);
        fs::set_permissions(folder.path("out").join(&output), owner_only).expect("chmod");
        assert_eq!(folder.run(&output), "First\n");
    }

    let linked_to = folder.path("linked-to");
    let mut build = folder.build("First", "app", runtime_staticlib());
    folder.replace_cc(
        &mut build,
        "printf '%s\\n' \"$@\" > \"$LINKED_TO\"\nexec \"$REAL_CC\" \"$@\"\n",
    );
    assert_built(build.env("LINKED_TO", &linked_to).env("TMPDIR", ""));
    let arguments = fs::read_to_string(&linked_to).expect("cc's arguments");
    assert!(
        arguments
            .lines()
            .any(|a| a.starts_with("/tmp/brolgac-link-")),
        "{arguments}"
    );

    let failed = folder
        .build("First", "app", runtime_staticlib())
        .env("TMPDIR", folder.path("absent"))
        .output()
        .expect("run brolgac");
    let stderr = String::from_utf8_lossy(&failed.stderr);
    assert_eq!(failed.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("cannot make a folder for the linker's output under"),
        "{stderr}"
    );
    assert!(!stderr.contains("linker failed"), "{stderr}");
}

/// A build stopped by a signal while the linker runs leaves the output path as it was and
/// nothing beside it. The linker's unfinished output stays in its folder under `TMPDIR`. The
/// linker opens the object file by its path and inherits no descriptor for it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS port: its cc reads /proc, and the object file has a folder there"
)]
fn a_signal_during_the_link_keeps_the_previous_output() {
    use std::os::unix::process::{CommandExt, ExitStatusExt};

    const STALL: &str = r#"
ls -l /proc/$$/fd > "$PROBE/descriptors"
head -c 4 "$1" > "$PROBE/magic"
while [ "$1" != "-o" ]; do shift; done
echo partial > "$2"
touch "$PROBE/linking"
exec sleep 600
"#;
    let folder = OutputFolder::new();
    fs::write(folder.path("out/app"), "the previous build").expect("write");
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGKILL] {
        let probe = folder.path(&format!("probe-{signal}"));
        let temp = probe.join("tmp");
        fs::create_dir_all(&temp).expect("mkdir");
        let mut cmd = folder.build("First", "app", runtime_staticlib());
        folder.replace_cc(&mut cmd, STALL);
        cmd.env("PROBE", &probe)
            .env("TMPDIR", &temp)
            .process_group(0);
        // SAFETY: `signal` is async-signal-safe. A test run in the background inherits an
        // ignored SIGINT, which the compiler would inherit in turn.
        unsafe {
            cmd.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGTERM, libc::SIG_DFL);
                Ok(())
            });
        }
        let mut build = cmd.spawn().expect("spawn brolgac");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while !probe.join("linking").exists() {
            assert!(
                build.try_wait().expect("poll brolgac").is_none(),
                "brolgac ended before it linked"
            );
            assert!(std::time::Instant::now() < deadline, "no link started");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let pid = libc::pid_t::try_from(build.id()).expect("pid");
        // SAFETY: the child has not been waited for, so its pid is still its own.
        assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
        let status = build.wait().expect("wait for brolgac");
        // SAFETY: the group holds only what this build started: the stalled linker.
        assert_eq!(unsafe { libc::kill(-pid, libc::SIGKILL) }, 0);

        assert_eq!(status.signal(), Some(signal));
        assert_eq!(folder.written(), ["app"], "signal {signal}");
        assert_eq!(
            fs::read_to_string(folder.path("out/app")).expect("read"),
            "the previous build",
            "signal {signal}"
        );
        let left: Vec<String> = fs::read_dir(&temp)
            .expect("read tmp")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            matches!(&left[..], [one] if one.starts_with("brolgac-link-")),
            "signal {signal}: {left:?}"
        );
        assert_eq!(fs::read(probe.join("magic")).expect("magic"), b"\x7fELF");
        let descriptors = fs::read_to_string(probe.join("descriptors")).expect("descriptors");
        assert!(!descriptors.contains("memfd"), "{descriptors}");
    }
}

/// Runs `brolgac` in `work` on `classes` with the test library and runtime.
fn brolgac_in(work: &Path, classes: &str, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .current_dir(work)
        .args(["--no-project", "-cp", classes, "--main", "app.Main"])
        .args(args)
        .arg("--stdlib")
        .arg(stdlib_dir())
        .arg("--runtime")
        .arg(runtime_staticlib())
        .output()
        .expect("run brolgac")
}

/// Compiles `main` (the body of `app.Main.main`) beside `Helper` and `Report` into `classes`.
fn why_program(work: &Path, classes: &str, main: &str) {
    let src = work.join(format!("{classes}-src/app"));
    fs::create_dir_all(&src).expect("source folder");
    let sources = [
        (
            "Main.java",
            format!(
                "package app;\npublic class Main {{\n    public static void main(String[] args) {{\n        {main}\n    }}\n}}\n"
            ),
        ),
        (
            "Helper.java",
            "package app;\npublic class Helper {\n    static String go() {\n        return new Report().render();\n    }\n}\n".to_owned(),
        ),
        (
            "Report.java",
            "package app;\npublic class Report {\n    String render() {\n        return java.time.LocalDate.of(2026, 12, 13)\n            .format(java.time.format.DateTimeFormatter.ofPattern(\"yyyy MMM dd\"));\n    }\n}\n".to_owned(),
        ),
        (
            "Absent.java",
            "package app;\npublic class Absent {\n    static int f() { return 1; }\n}\n".to_owned(),
        ),
    ];
    let mut args = vec!["-d".to_owned(), classes.to_owned()];
    for (name, text) in sources {
        fs::write(src.join(name), text).expect("write source");
        args.push(format!("{classes}-src/app/{name}"));
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    run_tool(work, "javac", &args);
}

/// `--why` prints a chain to a class, step by step, and the chain is the reason: with
/// the call it names taken out, nothing reaches the class. A class the program has and does not
/// reach, and one it lacks, are each named as such. The option leaves the binary unchanged, and
/// `--check` gives the same chain.
#[test]
fn why_names_the_chain_and_removing_its_reference_drops_the_class() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    why_program(
        work,
        "with",
        "if (args.length > 3) System.out.println(Helper.go());",
    );
    why_program(work, "without", "System.out.println(args.length);");

    let text = brolgac_in(work, "with", &["-o", "with-why", "--why=app.Report"]);
    let stderr = String::from_utf8_lossy(&text.stderr);
    assert!(text.status.success(), "{stderr}");
    let chain: Vec<&str> = stderr
        .lines()
        .skip_while(|line| !line.starts_with("why app.Report: reached"))
        .skip(1)
        .take_while(|line| line.starts_with("  "))
        .map(str::trim)
        .collect();
    assert_eq!(chain.len(), 3, "{stderr}");
    assert!(
        chain[0].starts_with("main") && chain[0].contains("app/Main.main"),
        "{stderr}"
    );
    assert!(
        chain[1].starts_with("call") && chain[1].contains("app/Helper.go()"),
        "{stderr}"
    );
    assert!(
        chain[1].contains("from app/Main.main([Ljava/lang/String;)V (pc="),
        "{stderr}"
    );
    // `new` both initializes and instantiates the class; either reaches it.
    assert!(
        chain[2].starts_with("new") && chain[2].contains("app/Report "),
        "{stderr}"
    );
    assert!(chain[2].contains("from app/Helper.go()"), "{stderr}");

    // The option changes no byte of the binary.
    let plain = brolgac_in(work, "with", &["-o", "with-plain"]);
    assert!(plain.status.success());
    assert_eq!(
        fs::read(work.join("with-why")).expect("binary"),
        fs::read(work.join("with-plain")).expect("binary"),
        "--why changed the binary"
    );

    // The same chain as JSON, from a build and from `--check`.
    let json_chain = |args: &[&str]| {
        let out = brolgac_in(work, "with", args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
        assert_eq!(report["why"]["status"], "reached", "{report}");
        report["why"]["chain"].clone()
    };
    let built = json_chain(&["-o", "with-json", "--why=app.Report", "--format=json"]);
    let checked = json_chain(&["--check", "--why=app.Report", "--format=json"]);
    assert_eq!(built, checked);
    let kinds: Vec<&str> = built
        .as_array()
        .expect("steps")
        .iter()
        .map(|step| step["kind"].as_str().expect("a kind"))
        .collect();
    assert_eq!(kinds, ["main", "call", "new"]);
    assert_eq!(built[1]["location"]["class"], "app/Main");
    assert_eq!(built[2]["location"]["method_name"], "go");

    // Without the call the chain names, nothing reaches the class.
    for (classes, target, status) in [
        ("without", "app.Report", "not reached"),
        ("with", "app.Absent", "not reached"),
        ("with", "nope.Gone", "not in the program"),
    ] {
        let out = brolgac_in(work, classes, &["-o", "other", &format!("--why={target}")]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        assert!(
            stderr.contains(&format!("why {target}: {status}\n"))
                || stderr.contains(&format!("why {target}: {status} (")),
            "{classes} {target}: {stderr}"
        );
    }

    // `--size-drivers` needs a build, and neither option explains `--run`.
    for args in [
        &["--check", "--size-drivers"][..],
        &["--run", "--why=app.Report"][..],
        &["-o", "x", "--size-drivers=0"][..],
    ] {
        let out = brolgac_in(work, "with", args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Compiles the program of `why_follows_dispatch_services_and_lambdas` into `classes`, with a
/// service file for `app.Main$Greeter`.
fn why_dispatch_program(work: &Path, classes: &str) {
    let src = work.join(format!("{classes}-src/app"));
    fs::create_dir_all(&src).expect("source folder");
    let main = r#"package app;

import java.util.ServiceLoader;

public class Main {
    public interface Greeter { String greet(); }
    public static class Provided implements Greeter {
        public String greet() { return ViaProvider.text(); }
    }
    static class Outer { static class Inner { static int go() { return 7; } } }

    public static void main(String[] args) {
        // The runtime calls `toString` too; only this `new` creates a `Money`.
        Object money = step1();
        System.out.println(money);
        // The pass reaches the call to `describe` before it reaches `new Late` in `make`.
        Base early = new Plain();
        early.describe();
        Base late = make();
        late.describe();
        // It reaches `new Shout` before the first call to `loud`.
        Base shout = new Shout();
        System.out.println(shout.loud());
        for (Greeter g : ServiceLoader.load(Greeter.class)) System.out.println(g.greet());
        Runnable lambda = () -> ViaLambda.hit();
        lambda.run();
        Runnable reference = Main::work;
        reference.run();
        System.out.println(Outer.Inner.go() + Helper.one() + args.length);
    }

    static Object step1() { return step2(); }
    static Object step2() { return new Money(5); }
    static Base make() { return new Late(); }
    static void work() { ViaReference.hit(); }
}

class Money {
    final int cents;
    Money(int cents) { this.cents = cents; }
    @Override public String toString() { return ViaMoney.text(cents); }
}
abstract class Base {
    abstract void describe();
    String loud() { return "base"; }
}
class Plain extends Base { void describe() {} }
class Late extends Base { void describe() { ViaLate.run(); } }
class Shout extends Base { void describe() {} String loud() { return ViaShout.text(); } }
class ViaMoney { static String text(int cents) { return "$" + cents; } }
class ViaLate { static void run() { System.out.println("late"); } }
class ViaShout { static String text() { return "shout"; } }
class ViaProvider { static String text() { return "provided"; } }
class ViaLambda { static void hit() { System.out.println("lambda"); } }
class ViaReference { static void hit() { System.out.println("reference"); } }
class Helper { static int one() { return 1; } }
"#;
    fs::write(src.join("Main.java"), main).expect("write source");
    run_tool(
        work,
        "javac",
        &["-d", classes, &format!("{classes}-src/app/Main.java")],
    );
    let services = work.join(classes).join("META-INF/services");
    fs::create_dir_all(&services).expect("services folder");
    fs::write(services.join("app.Main$Greeter"), "app.Main$Provided\n").expect("service file");
}

/// A method dispatch reaches needs its call and its class's instantiation. The chain follows
/// the one a chain from `main` reaches, the `new` when `main` reaches both, and names the
/// other: in either order of the two, and for a class whose method a runtime call also
/// dispatches to. Service providers, lambdas and method references are named by what they
/// stand for, not by generated code, a generated class asked for by name is named with what it
/// stands for, and a nested class can be named with dots. `--size-drivers` leaves out a
/// method the link drops, and neither option changes the binary.
#[test]
fn why_follows_dispatch_services_and_lambdas() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    why_dispatch_program(work, "classes");
    let report = |target: &str| -> Vec<serde_json::Value> {
        let out = brolgac_in(
            work,
            "classes",
            &["--check", &format!("--why={target}"), "--format=json"],
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
        assert_eq!(report["why"]["status"], "reached", "{target}: {report}");
        report["why"]["chain"].as_array().expect("steps").clone()
    };
    let chain = |target: &str| -> Vec<serde_json::Value> {
        let steps = report(target);
        let text = serde_json::to_string(&steps).expect("JSON");
        assert!(
            !text.contains("ServiceTable") && !text.contains("BundleTable"),
            "{target} names generated code: {text}"
        );
        steps
    };
    let step_to = |steps: &[serde_json::Value], to: &str| -> usize {
        steps
            .iter()
            .position(|s| s["to"] == to)
            .unwrap_or_else(|| panic!("no step to {to}: {steps:#?}"))
    };

    // The class itself: its `new`, not the runtime's call to `toString`.
    let money = chain("app.Money");
    let kinds: Vec<&str> = money.iter().map(|s| s["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["main", "call", "call", "new"], "{money:#?}");
    assert_eq!(money[3]["location"]["method_name"], "step2");

    // Through `Money.toString`, which the runtime also calls: the chain starts at `main`, runs
    // through the `new` in `step2`, and names the call beside the dispatch.
    let via_money = chain("app.ViaMoney");
    assert_eq!(via_money[0]["kind"], "main", "{via_money:#?}");
    let at = step_to(&via_money, "app/Money.toString()Ljava/lang/String;");
    assert_eq!(via_money[at - 1]["to"], "app/Money instantiated");
    assert_eq!(via_money[at - 1]["location"]["method_name"], "step2");
    assert_eq!(via_money[at]["needs"][0]["cause"], "call", "{via_money:#?}");

    // `main` reaches both the call and the `new`, whichever the pass reached first: the chain
    // follows the `new` and names the call.
    for (target, method, instance, made_in, called) in [
        (
            "app.ViaLate",
            "app/Late.describe()V",
            "app/Late instantiated",
            "make",
            "app/Base.describe()V",
        ),
        (
            "app.ViaShout",
            "app/Shout.loud()Ljava/lang/String;",
            "app/Shout instantiated",
            "main",
            "app/Base.loud()Ljava/lang/String;",
        ),
    ] {
        let steps = chain(target);
        let at = step_to(&steps, method);
        assert_eq!(steps[at - 1]["to"], instance, "{steps:#?}");
        assert_eq!(steps[at - 1]["location"]["method_name"], made_in);
        assert_eq!(steps[at]["needs"][0]["cause"], "call", "{steps:#?}");
        assert_eq!(steps[at]["needs"][0]["to"], called);
        assert_eq!(steps[at]["needs"][0]["location"]["method_name"], "main");
    }

    // A provider: the service, and the file that lists it.
    let via_provider = chain("app.ViaProvider");
    let at = step_to(&via_provider, "the providers of service app.Main$Greeter");
    assert_eq!(via_provider[at]["kind"], "service_provider");
    let at = step_to(&via_provider, "app/Main$Provided instantiated");
    let via = via_provider[at]["via"].as_str().expect("the file");
    assert!(
        via.starts_with("listed in ") && via.ends_with("META-INF/services/app.Main$Greeter"),
        "{via}"
    );

    // A lambda and a method reference: a step to the method they call, from where they are
    // written, and nothing of the class the compiler made for them.
    for (target, calls, written) in [
        ("app.ViaLambda", "app/Main.lambda$main$0()V", "a lambda"),
        ("app.ViaReference", "app/Main.work()V", "a method reference"),
    ] {
        let steps = chain(target);
        let at = step_to(&steps, calls);
        assert_eq!(steps[at]["via"], written, "{steps:#?}");
        assert_eq!(steps[at]["location"]["method_name"], "main");
        assert_eq!(steps[at]["needs"][0]["to"], "java/lang/Runnable.run()V");
        assert!(
            !serde_json::to_string(&steps)
                .expect("JSON")
                .contains("$$Lambda$"),
            "{target}: {steps:#?}"
        );
    }

    // A generated class asked for by its own name: the chain ends at it, with what it stands
    // for.
    for (target, ends_with) in [
        (
            "app.Main$$Lambda$1",
            "a method reference calling app/Main.work()V",
        ),
        ("brolga.internal.ServiceTable", "the service table"),
    ] {
        let steps = report(target);
        let last = steps.last().expect("a step");
        assert!(steps.len() > 1, "{target}: {steps:#?}");
        assert_eq!(last["via"], ends_with, "{target}: {steps:#?}");
        assert!(
            last["to"]
                .as_str()
                .is_some_and(|to| to.starts_with(&target.replace('.', "/"))),
            "{target}: {steps:#?}"
        );
    }

    // A nested class, named with dots.
    let nested = chain("app.Main.Outer.Inner");
    assert_eq!(
        nested.last().expect("a step")["to"],
        "app/Main$Outer$Inner.go()I"
    );

    // `--throws` prints only its own report, so it does not take `--why`.
    let out = brolgac_in(
        work,
        "classes",
        &["--check", "--why=app.Money", "--throws-all"],
    );
    assert_eq!(out.status.code(), Some(2));

    // The ranking leaves out `Helper.one`, which every caller inlines and the link drops, and
    // neither option changes a byte of the binary.
    let build = |output: &str, args: &[&str]| -> std::process::Output {
        let mut all = vec!["-o", output];
        all.extend(args);
        let out = brolgac_in(work, "classes", &all);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out
    };
    build("plain", &[]);
    build("why", &["--why=app.ViaLate"]);
    let ranked = build("ranked", &["--size-drivers=100", "--format=json"]);
    let report: serde_json::Value = serde_json::from_slice(&ranked.stdout).expect("JSON");
    let callees: Vec<&str> = report["size_drivers"]["references"]
        .as_array()
        .expect("references")
        .iter()
        .map(|r| r["callee"].as_str().expect("a callee"))
        .collect();
    assert!(
        callees.contains(&"app/Main.step1()Ljava/lang/Object;"),
        "{callees:?}"
    );
    assert!(!callees.contains(&"app/Helper.one()I"), "{callees:?}");
    build("symbols", &["--no-strip"]);
    let symbols = Command::new("nm")
        .current_dir(work)
        .arg("symbols")
        .output()
        .expect("run nm");
    assert!(symbols.status.success());
    assert!(
        !String::from_utf8_lossy(&symbols.stdout).contains("app_Helper"),
        "the link kept Helper.one, so the test no longer shows a dropped method"
    );
    let plain = fs::read(work.join("plain")).expect("binary");
    for other in ["why", "ranked"] {
        assert!(
            fs::read(work.join(other)).expect("binary") == plain,
            "{other} differs from the plain build"
        );
    }
}

/// A fact about the program decides which arm of `Thread.currentThread` the binary keeps: the
/// one that reads `ShutdownHooks.running` without threads, the other with them. A chain through
/// the arm pruning removes says so. (`why_follows_the_instantiation_a_shared_call_reaches` shows
/// a step in code that runs only once a fact holds.)
#[test]
fn why_follows_the_arm_a_fact_keeps() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    let programs = [
        (
            "single",
            "System.out.println(Thread.currentThread().getName());",
        ),
        (
            "threads",
            "Thread worker = new Thread(() -> System.out.println(Thread.currentThread().getName()));\n        worker.start();\n        try { worker.join(); } catch (InterruptedException e) { throw new RuntimeException(e); }",
        ),
    ];
    for (classes, main) in programs {
        let src = work.join(format!("{classes}-src/app"));
        fs::create_dir_all(&src).expect("source folder");
        fs::write(
            src.join("Main.java"),
            format!(
                "package app;\npublic class Main {{\n    public static void main(String[] args) {{\n        {main}\n    }}\n}}\n"
            ),
        )
        .expect("write source");
        run_tool(
            work,
            "javac",
            &["-d", classes, &format!("{classes}-src/app/Main.java")],
        );
    }
    let chain = |classes: &str| -> Vec<serde_json::Value> {
        let out = brolgac_in(
            work,
            classes,
            &[
                "--check",
                "--why=brolga.internal.ShutdownHooks",
                "--format=json",
            ],
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
        assert_eq!(report["why"]["status"], "reached", "{report}");
        report["why"]["chain"].as_array().expect("steps").clone()
    };
    let in_current_thread =
        |step: &serde_json::Value| step["location"]["method_name"] == "currentThread";

    // Without threads the arm stays, and the chain runs through it as through any code.
    let single = chain("single");
    let last = single.last().expect("a step");
    assert!(in_current_thread(last), "{single:#?}");
    assert!(
        single.iter().all(|s| s.get("pruned").is_none()),
        "{single:#?}"
    );
    assert!(
        single
            .iter()
            .flat_map(|s| s["needs"].as_array().into_iter().flatten())
            .all(|n| n["cause"] != "fact"),
        "{single:#?}"
    );

    // With threads pruning removes that arm: the chain still needs it, as nothing else reaches
    // the class, and marks the step.
    let threads = chain("threads");
    let last = threads.last().expect("a step");
    assert!(in_current_thread(last), "{threads:#?}");
    assert_eq!(last["pruned"], true, "{threads:#?}");
}

/// Compiles `files`, each a class of package `app` with its source, into `classes`, and writes
/// each service file of `services`, by service and the providers it lists.
fn why_sources(work: &Path, classes: &str, files: &[(&str, &str)], services: &[(&str, &str)]) {
    let src = work.join(format!("{classes}-src/app"));
    fs::create_dir_all(&src).expect("source folder");
    let mut args = vec!["-d".to_owned(), classes.to_owned()];
    for (class, body) in files {
        fs::write(src.join(format!("{class}.java")), body).expect("write source");
        args.push(format!("{classes}-src/app/{class}.java"));
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    run_tool(work, "javac", &args);
    let folder = work.join(classes).join("META-INF/services");
    fs::create_dir_all(&folder).expect("services folder");
    for (service, providers) in services {
        fs::write(folder.join(service), providers).expect("service file");
    }
}

/// The `--why` report for `target` in the program in `classes`, as JSON.
fn why_report(work: &Path, classes: &str, target: &str) -> serde_json::Value {
    let out = brolgac_in(
        work,
        classes,
        &["--check", &format!("--why={target}"), "--format=json"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
    report["why"].clone()
}

/// The steps of the `--why` chain to `target` in the program in `classes`.
fn why_steps(work: &Path, classes: &str, target: &str) -> Vec<serde_json::Value> {
    let why = why_report(work, classes, target);
    assert_eq!(why["status"], "reached", "{target}: {why}");
    why["chain"].as_array().expect("steps").clone()
}

/// Paths and files take text apart without `String.split`, so a program that uses them links no
/// regex engine.
#[test]
fn a_program_with_paths_and_files_links_no_regex_engine() {
    let work = TempDir::new().expect("temp dir");
    let work = work.path();
    let main = r#"package app;
import java.nio.file.*;
public class Main {
    public static void main(String[] args) throws Exception {
        Path file = Path.of(".").resolve("hello.txt");
        System.out.println(file.getFileName() + " " + file.getNameCount() + file.endsWith("x"));
        Files.writeString(file, "hi");
        System.out.println(Files.readString(file) + Files.exists(file));
        System.out.println(file.toRealPath(LinkOption.NOFOLLOW_LINKS));
        System.out.println(Files.getFileStore(file).type());
        System.out.println(Files.readAttributes(file, "size,isDirectory"));
        try (var list = Files.list(Path.of("."))) {
            System.out.println(list.count());
        }
    }
}
"#;
    why_sources(work, "paths", &[("Main", main)], &[]);
    let why = why_report(work, "paths", "java.util.regex.RegexCompiler");
    assert_eq!(why["status"], "not_reached", "{why}");
}

/// Only macOS composes the names that `java.io.File` gives and a glob compares, so a program built
/// for Linux links no normalization tables for them.
#[test]
fn a_program_that_lists_files_links_normalization_only_where_names_are_composed() {
    let work = TempDir::new().expect("temp dir");
    let work = work.path();
    let main = r#"package app;
import java.io.File;
import java.nio.file.FileSystems;
import java.nio.file.Path;
public class Main {
    public static void main(String[] args) throws Exception {
        System.out.println(new File(".").list().length + new File(".").getCanonicalPath());
        System.out.println(FileSystems.getDefault().getPathMatcher("glob:*").matches(Path.of(".")));
    }
}
"#;
    why_sources(work, "names", &[("Main", main)], &[]);
    let why = why_report(work, "names", "brolga.internal.Normalization");
    let linked = why["status"] != "not_reached";
    let composes = !on_linux("Linux only: names stay as the folder stores them");
    assert_eq!(linked, composes, "{why}");
}

/// What a program is built for decides whether it composes names, and not the machine that builds
/// it.
#[test]
fn an_object_for_macos_composes_file_names_on_any_host() {
    use object::{Object, ObjectSymbol};

    let class = "ListedNamesExist";
    let (_classes, binaries) = javac_with_stdlib(&[fixture(&format!("{class}.java"))]);
    let dir = TempDir::new().unwrap();
    let object_path = dir.path().join("apple.o");
    brolgac::testing::compile_program_to_apple_object(
        &binaries,
        class,
        &object_path,
        test_build(OptConfig::default()),
        b"",
    )
    .expect("the Apple object");
    let bytes = fs::read(&object_path).unwrap();
    let object = object::File::parse(&*bytes).expect("an object");
    let composes = object.symbols().any(|symbol| {
        symbol
            .name()
            .is_ok_and(|name| name.contains("Normalization"))
    });
    assert!(composes);
}

/// Every generated factory implements one `create`, so each call to it dispatches to every
/// provider and bundle class. A chain to a provider or a bundle's neighbour still runs through
/// the lookup that lists it, and names no shared call beside it: with two services, one
/// iterated and one only loaded, the loaded one's provider is there because of its own load,
/// and a zone provider is there because of `ZoneId.of`, not a bundle looked up before it.
/// Removing the load the chain names takes the provider out. A step that dispatch reaches in
/// code that runs only once a fact holds names both the call and the fact's cause. A class
/// created in two places is named by one `new`, and by the other once that one is gone.
#[test]
fn why_follows_the_instantiation_a_shared_call_reaches() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    let to = |steps: &[serde_json::Value]| -> Vec<String> {
        steps
            .iter()
            .map(|s| format!("{} {}", s["to"], s["via"]))
            .collect()
    };

    // Two services: `Runnable` is iterated, `Supplier` only loaded.
    let services = |load: &str| {
        format!(
            "package app;\npublic class Main {{\n    public static void main(String[] args) {{\n        for (Runnable r : java.util.ServiceLoader.load(Runnable.class)) r.run();\n        {load}\n    }}\n}}\n"
        )
    };
    let providers = [
        (
            "R",
            "package app;\npublic class R implements Runnable {\n    public void run() { System.out.println(\"r\"); }\n}\n",
        ),
        (
            "Q",
            "package app;\npublic class Q implements java.util.function.Supplier<String> {\n    public String get() { return \"q\"; }\n}\n",
        ),
    ];
    let files = [
        ("java.lang.Runnable", "app.R\n"),
        ("java.util.function.Supplier", "app.Q\n"),
    ];
    let with = services(
        "System.out.println(java.util.ServiceLoader.load(java.util.function.Supplier.class) != null);",
    );
    let without = services("System.out.println(args.length);");
    why_sources(
        work,
        "services",
        &[&[("Main", with.as_str())][..], &providers].concat(),
        &files,
    );
    why_sources(
        work,
        "unloaded",
        &[&[("Main", without.as_str())][..], &providers].concat(),
        &files,
    );
    let q = why_steps(work, "services", "app.Q");
    let names = to(&q);
    assert!(
        names
            .iter()
            .any(|n| n.contains("the providers of service java.util.function.Supplier")),
        "{q:#?}"
    );
    assert!(names.iter().all(|n| !n.contains("Runnable")), "{q:#?}");
    let last = q.last().expect("a step");
    assert_eq!(last["to"], "app/Q instantiated", "{q:#?}");
    assert!(last["needs"].is_null(), "{q:#?}");
    assert_eq!(
        why_report(work, "unloaded", "app.Q")["status"],
        "not_reached"
    );

    // A bundle looked up before a zone provider is needed.
    why_sources(
        work,
        "zones",
        &[
            (
                "Main",
                "package app;\npublic class Main {\n    public static void main(String[] args) {\n        java.util.ResourceBundle bundle = java.util.ResourceBundle.getBundle(\"app.Msg\");\n        System.out.println(bundle.getString(\"hi\"));\n        System.out.println(java.time.ZoneId.of(\"Test/Zone\"));\n    }\n}\n",
            ),
            (
                "Msg",
                "package app;\npublic class Msg extends java.util.ListResourceBundle {\n    protected Object[][] getContents() { return new Object[][] {{\"hi\", \"hello\"}}; }\n}\n",
            ),
            (
                "Z",
                "package app;\nimport java.time.zone.ZoneRules;\npublic class Z extends java.time.zone.ZoneRulesProvider {\n    protected java.util.Set<String> provideZoneIds() { return java.util.Set.of(\"Test/Zone\"); }\n    protected ZoneRules provideRules(String id, boolean caching) { return ZoneRules.of(java.time.ZoneOffset.ofHours(3)); }\n    protected java.util.NavigableMap<String, ZoneRules> provideVersions(String id) { return new java.util.TreeMap<>(java.util.Map.of(\"1\", provideRules(id, false))); }\n}\n",
            ),
        ],
        &[("java.time.zone.ZoneRulesProvider", "app.Z\n")],
    );
    let z = why_steps(work, "zones", "app.Z");
    let text = serde_json::to_string(&z).expect("JSON");
    assert!(!text.contains("ServiceFactory"), "{z:#?}");
    let names = to(&z);
    assert!(
        names.iter().any(|n| n.contains("java/time/ZoneId.of(")),
        "{z:#?}"
    );
    assert!(
        names
            .iter()
            .all(|n| !n.contains("bundle") && !n.contains("ResourceBundle")),
        "{z:#?}"
    );
    assert!(
        names
            .iter()
            .any(|n| n.contains("the providers of service java.time.zone.ZoneRulesProvider")),
        "{z:#?}"
    );

    // A handler that only an uncaught exception's dispatch calls, in the arm that runs once a
    // program can set a handler.
    why_sources(
        work,
        "handler",
        &[(
            "Main",
            "package app;\npublic class Main {\n    public static void main(String[] args) throws Exception {\n        Thread.setDefaultUncaughtExceptionHandler(new Handler());\n        Thread worker = new Thread(() -> { throw new IllegalStateException(\"boom\"); });\n        worker.start();\n        worker.join();\n    }\n}\nclass Handler implements Thread.UncaughtExceptionHandler {\n    public void uncaughtException(Thread t, Throwable e) { ViaHandler.report(e); }\n}\nclass ViaHandler {\n    static void report(Throwable e) { System.out.println(\"caught \" + e.getMessage()); }\n}\n",
        )],
        &[],
    );
    let handler = why_steps(work, "handler", "app.ViaHandler");
    let at = handler
        .iter()
        .position(|s| {
            s["to"] == "app/Handler.uncaughtException(Ljava/lang/Thread;Ljava/lang/Throwable;)V"
        })
        .unwrap_or_else(|| panic!("no dispatch step: {handler:#?}"));
    let needs = handler[at]["needs"].as_array().expect("needs");
    assert_eq!(needs.len(), 2, "{handler:#?}");
    assert_eq!(needs[0]["cause"], "call");
    assert_eq!(needs[0]["location"]["method_name"], "dispatchUncaught");
    assert_eq!(needs[1]["cause"], "fact");
    assert_eq!(
        needs[1]["to"],
        "java/lang/Thread.setDefaultUncaughtExceptionHandler(Ljava/lang/Thread$UncaughtExceptionHandler;)V"
    );

    // A class created in two places.
    let twice = |first: &str| {
        format!(
            "package app;\npublic class Main {{\n    public static void main(String[] args) {{\n        System.out.println(args.length > 5 ? first() : second());\n    }}\n    static Object first() {{ return {first}; }}\n    static Object second() {{ return new Twice(2); }}\n}}\nclass Twice {{\n    final int n;\n    Twice(int n) {{ this.n = n; }}\n}}\n"
        )
    };
    why_sources(work, "twice", &[("Main", &twice("new Twice(1)"))], &[]);
    why_sources(work, "once", &[("Main", &twice("null"))], &[]);
    for (classes, made_in) in [("twice", "first"), ("once", "second")] {
        let steps = why_steps(work, classes, "app.Twice");
        let last = steps.last().expect("a step");
        assert_eq!(last["kind"], "new", "{steps:#?}");
        assert_eq!(last["location"]["method_name"], made_in, "{steps:#?}");
    }
}

/// A class the runtime brings in by itself is explained by its runtime root, in one step, also
/// when the program's own code leads to another `new` of it.
#[test]
fn why_explains_a_class_the_runtime_holds_by_its_root() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    why_sources(
        work,
        "logs",
        &[(
            "Main",
            "package app;\npublic class Main {\n    public static void main(String[] args) {\n        java.util.logging.Logger.getLogger(\"x\").info(\"hello\");\n    }\n}\n",
        )],
        &[],
    );
    let steps = why_steps(work, "logs", "java.lang.OutOfMemoryError");
    assert_eq!(steps.len(), 1, "{steps:#?}");
    assert_eq!(steps[0]["kind"], "runtime_root", "{steps:#?}");
    assert_eq!(steps[0]["to"], "java/lang/OutOfMemoryError instantiated");
}

/// The reference `--size-drivers` ranks first brings in at least the bytes it states: a build
/// without it has that many fewer bytes of Java methods, and not much more fewer (the optimizer
/// may treat what is left differently). Two runs print the same ranking.
#[test]
fn the_top_size_driver_saves_at_least_the_bytes_it_states() {
    let tmp = TempDir::new().expect("temp dir");
    let work = tmp.path();
    why_program(
        work,
        "with",
        "if (args.length > 3) System.out.println(Helper.go());",
    );
    why_program(work, "without", "System.out.println(args.length);");
    let ranking = |classes: &str| {
        let out = brolgac_in(
            work,
            classes,
            &[
                "-o",
                &format!("{classes}-bin"),
                "--size-drivers=3",
                "--format=json",
            ],
        );
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("JSON");
        (report["size_drivers"].clone(), out.stdout)
    };
    let (with, first) = ranking("with");
    let (_, second) = ranking("with");
    assert_eq!(first, second, "two runs rank differently");
    let references = with["references"].as_array().expect("references");
    let call = references
        .iter()
        .find(|r| r["callee"] == "app/Helper.go()Ljava/lang/String;")
        .unwrap_or_else(|| panic!("the call of `go` is not ranked: {with}"));
    assert_eq!(call["location"]["class"], "app/Main", "{with}");
    // `go` is inlined at its one call and has no code of its own, so the call of it brings in
    // no more than the references inside it.
    assert_eq!(call["bytes"], references[0]["bytes"], "{with}");
    let stated = call["bytes"].as_u64().expect("bytes");
    let (without, _) = ranking("without");
    let before = with["method_bytes"].as_u64().expect("bytes");
    let after = without["method_bytes"].as_u64().expect("bytes");
    let saved = before - after;
    assert!(
        saved >= stated,
        "the ranking states {stated} bytes, and removing the call saved {saved}"
    );
    assert!(
        saved <= stated + stated / 4,
        "the ranking states {stated} bytes, and removing the call saved {saved}, much more"
    );
    assert!(with["text_bytes"].as_u64().expect("bytes") > before);
}

/// No invocation ends with a panic because a standard stream cannot be written. Output that
/// cannot be written to a full standard output ends the run with status 1 and the reason on
/// standard error, and with standard error full too it still ends with status 1. A reader that
/// closed the pipe ends the run quietly with the status it would have had, also when standard
/// error is closed. A standard error that is full or closed changes no status. Every invocation
/// the usage line names is listed here, run or with the reason it is not.
#[test]
fn an_unwritable_standard_stream_never_ends_the_run_with_a_panic() {
    let work = TempDir::new().unwrap();
    fs::write(
        work.path().join("Native.java"),
        "public class Native {\n    static native int m();\n    \
         public static void main(String[] a) {\n        System.out.println(m());\n    }\n}\n",
    )
    .unwrap();
    fs::write(
        work.path().join("calls.txt"),
        "java/lang/String length ()I instance\n",
    )
    .unwrap();
    let classes = javac_class_dir(&[
        workspace_root().join("tests/budget/Hello.java"),
        work.path().join("Native.java"),
    ]);
    let brolgac = |args: &[String], stdout: Stdio, stderr: Stdio| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(work.path())
            .args(args)
            .stdin(fs::File::open(work.path().join("calls.txt")).unwrap())
            .stdout(stdout)
            .stderr(stderr)
            .output()
            .unwrap()
    };
    let full = || Stdio::from(platform::full_stream());
    let closed = || {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        Stdio::from(writer)
    };
    let program = |main: &str, args: &[&str]| -> Vec<String> {
        let mut all: Vec<String> = vec![
            "--no-project".into(),
            "-cp".into(),
            classes.path().display().to_string(),
            "--stdlib".into(),
            stdlib_dir().display().to_string(),
            "--runtime".into(),
            runtime_staticlib().display().to_string(),
            "--main".into(),
            main.into(),
        ];
        all.extend(args.iter().map(|arg| (*arg).to_owned()));
        all
    };
    let alone = |args: &[&str]| -> Vec<String> { args.iter().map(|a| (*a).to_owned()).collect() };
    // Each invocation, the status it ends with when every stream can be written, and what it
    // writes to standard output, by the name its message gives it; `None` writes nothing there.
    let cases: Vec<(Vec<String>, i32, Option<&str>)> = vec![
        (alone(&["--help"]), 0, Some("the help")),
        (alone(&["--explain"]), 0, Some("the explanation")),
        (alone(&["--agents.md"]), 0, Some("the guide")),
        (alone(&["--version"]), 0, Some("the version")),
        (alone(&["--builtin-classes"]), 0, Some("the class list")),
        (alone(&["--builtin-calls"]), 0, Some("the answers")),
        (
            program("Hello", &["-o", "hello", "--format=json"]),
            0,
            Some("the report"),
        ),
        (alone(&["--settings", "hello"]), 0, Some("the settings")),
        (
            program("Native", &["-o", "native", "--format=json"]),
            3,
            Some("the report"),
        ),
        (
            program("Hello", &["--check", "--format=json"]),
            0,
            Some("the report"),
        ),
        (
            program("Native", &["--check", "--format=json"]),
            3,
            Some("the report"),
        ),
        (
            program("Hello", &["--check", "--format=text"]),
            0,
            Some("the report"),
        ),
        (
            program("Hello", &["--check", "--throws-all"]),
            0,
            Some("the report"),
        ),
        (
            program("Hello", &["-o", "hello-ir", "--dump-ir"]),
            0,
            Some("the IR"),
        ),
        (program("Hello", &["-o", "hello-text"]), 0, None),
        (program("Native", &["-o", "native-text"]), 3, None),
    ];
    // `--notices` reads the notices of a release, which a development build lacks; `dist` runs
    // it from a release archive. `--build-stdlib` compiles the whole library each time.
    let not_run = ["--notices", "--build-stdlib"];
    let usage = brolgac(&[], Stdio::piped(), Stdio::piped());
    let usage = String::from_utf8_lossy(&usage.stderr);
    let modes = usage
        .lines()
        .find(|line| line.contains("--settings"))
        .expect("the usage line lists the invocations that are not builds");
    for mode in modes
        .split_whitespace()
        .filter(|word| word.starts_with("--"))
    {
        let name = mode.split('=').next().unwrap();
        assert!(
            not_run.contains(&name) || cases.iter().any(|(args, _, _)| args[0] == name),
            "{name} from the usage line is not in the cases"
        );
    }

    for (args, written, what) in &cases {
        let written = Some(*written);
        let out = brolgac(args, Stdio::piped(), Stdio::piped());
        assert_eq!(
            out.status.code(),
            written,
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout.is_empty(), what.is_none(), "{args:?}");

        let out = brolgac(args, full(), Stdio::piped());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("panicked"), "{args:?} full: {stderr}");
        match what {
            Some(what) => {
                assert_eq!(out.status.code(), Some(1), "{args:?} full: {stderr}");
                assert!(
                    stderr.contains(&format!(
                        "brolgac: cannot write {what} to standard output: "
                    )),
                    "{args:?} full: {stderr}"
                );
            }
            None => assert_eq!(out.status.code(), written, "{args:?} full: {stderr}"),
        }

        let out = brolgac(args, closed(), Stdio::piped());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), written, "{args:?} closed: {stderr}");
        assert!(
            !stderr.contains("cannot write") && !stderr.contains("panicked"),
            "{args:?} closed: {stderr}"
        );

        // With standard error unwritable, nothing can be said, and nothing panics.
        let out = brolgac(args, Stdio::piped(), full());
        assert_eq!(out.status.code(), written, "{args:?} standard error full");
        let out = brolgac(args, Stdio::piped(), closed());
        assert_eq!(out.status.code(), written, "{args:?} standard error closed");
        let out = brolgac(args, full(), full());
        let status = if what.is_some() { Some(1) } else { written };
        assert_eq!(out.status.code(), status, "{args:?} both full");
        let out = brolgac(args, closed(), closed());
        assert_eq!(out.status.code(), written, "{args:?} both closed");
    }
    assert!(work.path().join("hello").is_file(), "the binary stays");
}

/// A program with sockets and no threads makes blocking calls, so it takes nothing of the poller
/// from the system. One with threads does.
#[test]
fn a_program_with_sockets_links_only_what_it_uses() {
    use object::{Object, ObjectSymbol};

    // A sanitizer's runtime stands in front of the system's calls whatever the program does.
    if super::common::under_asan() {
        return;
    }
    for (class, polls, resolves) in [
        // A program that only listens has no name to look up. One that connects may be given the
        // wildcard address, which it looks its own name up for.
        ("SocketListenOnly", false, false),
        ("SocketLoopback", false, true),
        ("SocketThreads", true, true),
        ("SocketStuck", true, true),
    ] {
        let (_classes, binaries) = javac_with_stdlib(&[fixture(&format!("{class}.java"))]);
        let dir = TempDir::new().unwrap();
        let exe = dir.path().join(class);
        brolgac::compile_program_to_executable_with_options(
            &binaries,
            class,
            super::common::runtime_staticlib(),
            &exe,
            super::common::test_build(OptConfig::default()),
            Default::default(),
        )
        .expect("the program builds");
        let bytes = fs::read(&exe).unwrap();
        let file = object::File::parse(&*bytes).expect("the binary is an object file");
        // Mach-O puts `_` before every name, and lists what it imports among its other symbols.
        let (prefix, poller) = match file.format() {
            object::BinaryFormat::MachO => ("_", "_kqueue"),
            object::BinaryFormat::Elf => ("", "epoll_create1"),
            format => panic!("an executable has an unsupported format: {format:?}"),
        };
        let imports = file
            .symbols()
            .chain(file.dynamic_symbols())
            .any(|symbol| symbol.is_undefined() && symbol.name() == Ok(poller));
        assert_eq!(imports, polls, "{class}");
        // The entry the program's own object asks the runtime for: a runtime built without
        // optimizing keeps every entry in every binary.
        let object_path = dir.path().join("program.o");
        brolgac::testing::compile_program_to_object(
            &binaries,
            class,
            &object_path,
            super::common::test_build(OptConfig::default()),
            Default::default(),
        )
        .expect("the program compiles");
        let bytes = fs::read(&object_path).unwrap();
        let object = object::File::parse(&*bytes).expect("an object");
        let looks_up = object.symbols().any(|symbol| {
            symbol.is_undefined() && symbol.name() == Ok(&format!("{prefix}jrt_names_lookup"))
        });
        assert_eq!(looks_up, resolves, "{class}");
    }
}

/// A program that reaches a socket or only looks names up builds for macOS, and its object asks
/// the runtime for the entries.
#[test]
fn a_program_that_reaches_a_socket_builds_for_macos() {
    use object::{Object, ObjectSymbol};

    for (class, entry) in [
        ("SocketLoopback", "_jrt_net_open"),
        ("SocketStuck", "_jrt_names_lookup"),
        ("HttpServerWire", "_jrt_net_open"),
    ] {
        let (_classes, binaries) = javac_with_stdlib(&[fixture(&format!("{class}.java"))]);
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("apple.o");
        brolgac::testing::compile_program_to_apple_object(
            &binaries,
            class,
            &path,
            test_build(OptConfig::default()),
            b"",
        )
        .expect("the program compiles");
        let bytes = fs::read(&path).unwrap();
        let object = object::File::parse(&*bytes).expect("an object");
        assert!(
            object
                .symbols()
                .any(|symbol| symbol.is_undefined() && symbol.name() == Ok(entry)),
            "{class}"
        );
    }
}

/// This links nothing. It reads the object back against what Apple's linker needs, and against
/// the ELF object of the same program.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "needs a macOS expectation: it compares with the host's object, which is ELF on Linux"
)]
fn the_object_for_apple_silicon_reads_back_as_mach_o() {
    use object::{
        Architecture, Object, ObjectKind, ObjectSection, ObjectSymbol, macho,
        read::macho::MachOFile64,
    };

    let (_classes, binaries) = javac_with_stdlib(&[fixture("StripParity.java")]);
    let dir = TempDir::new().unwrap();
    let [apple, elf] = ["apple.o", "elf.o"].map(|name| dir.path().join(name));
    let record = b"the settings record";
    brolgac::testing::compile_program_to_apple_object(
        &binaries,
        "StripParity",
        &apple,
        test_build(OptConfig::default()),
        record,
    )
    .expect("the Apple object");
    brolgac::testing::compile_program_to_object(
        &binaries,
        "StripParity",
        &elf,
        test_build(OptConfig::default()),
        ProgramSettings::default(),
    )
    .expect("the ELF object");

    let bytes = fs::read(&apple).unwrap();
    let file = MachOFile64::<object::Endianness>::parse(&*bytes).expect("a Mach-O object");
    assert_eq!(file.architecture(), Architecture::Aarch64);
    assert_eq!(file.kind(), ObjectKind::Relocatable);
    let endian = file.endian();

    let (version, _) = file
        .build_version()
        .expect("readable load commands")
        .expect("LC_BUILD_VERSION");
    assert_eq!(version.platform.get(endian), macho::PLATFORM_MACOS);
    assert_eq!(
        version.minos.get(endian),
        macho::Version::new(15, 0, 0),
        "the minimum system"
    );

    let object::FileFlags::MachO { flags } = file.flags() else {
        panic!("Mach-O flags");
    };
    assert_ne!(
        flags.0 & macho::MH_SUBSECTIONS_VIA_SYMBOLS.0,
        0,
        "without this flag the linker keeps or drops a whole section"
    );

    // A name longer than 16 bytes would not read back as written.
    let sections: BTreeSet<(String, String)> = file
        .sections()
        .map(|s| {
            let segment = s.segment_name().expect("a name").expect("a segment");
            (segment.to_owned(), s.name().expect("a name").to_owned())
        })
        .collect();
    let expected = [
        ("__TEXT", "__text"),
        ("__TEXT", "__const"),
        ("__TEXT", "__brolgasettings"),
        ("__DATA", "__const"),
        ("__DATA", "__data"),
        ("__DATA", "__bss"),
    ]
    .map(|(segment, name)| (segment.to_owned(), name.to_owned()));
    assert!(
        sections.is_subset(&BTreeSet::from(expected.clone())),
        "{sections:?}"
    );
    for needed in &expected[..3] {
        assert!(sections.contains(needed), "{needed:?} in {sections:?}");
    }
    assert_eq!(
        brolgac::project::read_record(&apple).expect("a record"),
        "the settings record"
    );

    // The same program has the same symbols in both formats. Mach-O puts `_` before each.
    let symbols = |path: &Path, prefix: &str| {
        let bytes = fs::read(path).unwrap();
        let file = object::File::parse(&*bytes).expect("an object");
        let (mut defined, mut undefined) = (BTreeSet::new(), BTreeSet::new());
        for symbol in file.symbols() {
            let name = symbol.name().expect("a name");
            if name.is_empty() || symbol.kind() == object::SymbolKind::Section {
                continue;
            }
            if symbol.kind() == object::SymbolKind::File {
                continue;
            }
            let name = name
                .strip_prefix(prefix)
                .unwrap_or_else(|| panic!("{name} lacks {prefix:?}"))
                .to_owned();
            if symbol.is_undefined() {
                undefined.insert(name);
            } else {
                defined.insert(name);
            }
        }
        (defined, undefined)
    };
    let (mut defined, undefined) = symbols(&apple, "_");
    let (elf_defined, elf_undefined) = symbols(&elf, "");
    // Only the Apple object was given a settings record.
    assert!(defined.remove("brolga_project_settings"));
    assert_eq!(defined, elf_defined);
    assert_eq!(undefined, elf_undefined);
    assert!(defined.contains("main") && !undefined.is_empty());

    let kept: Vec<&str> = file
        .symbols()
        .filter(|symbol| {
            let object::SymbolFlags::MachO { n_desc, .. } = symbol.flags() else {
                panic!("Mach-O symbol flags");
            };
            n_desc.0 & macho::N_NO_DEAD_STRIP.0 != 0
        })
        .map(|symbol| symbol.name().expect("a name"))
        .collect();
    assert_eq!(kept, ["_brolga_project_settings"]);
    let main = file.symbol_by_name("_main").expect("main");
    assert!(main.is_global(), "the C startup code calls main");

    // Functions keep their 64-byte boundary. The entries of removed methods are packed.
    let text = file.section_by_name("__text").expect("code");
    assert!(text.align() >= 64, "{}", text.align());
    let mut starts = BTreeSet::new();
    for symbol in file.symbols() {
        if symbol.section_index() != Some(text.index()) {
            continue;
        }
        let name = symbol.name().expect("a name");
        let boundary = if name.starts_with("_jremoved_") {
            4
        } else {
            64
        };
        assert_eq!(symbol.address() % boundary, 0, "{name}");
        starts.insert(symbol.address() - text.address());
    }

    // The linker moves and drops code symbol by symbol, so a branch with no relocation stays
    // inside its own function.
    let code = text.data().expect("code bytes");
    let relocated: BTreeSet<usize> = text
        .macho_relocations()
        .expect("relocations")
        .iter()
        .map(|r| r.info(endian).r_address as usize)
        .collect();
    let code_end = u64::try_from(code.len()).expect("a code size");
    let (mut jumps, mut conditional) = (0, 0);
    for (index, bytes) in code.as_chunks::<4>().0.iter().enumerate() {
        let at = index * 4;
        if relocated.contains(&at) {
            continue;
        }
        let Some((offset, is_conditional)) = local_branch(u32::from_le_bytes(*bytes)) else {
            continue;
        };
        let at = u64::try_from(at).expect("a code offset");
        let start = *starts.range(..=at).next_back().expect("a function");
        let end = starts.range(at + 1..).next().copied().unwrap_or(code_end);
        let target = at.checked_add_signed(offset).expect("inside the section");
        assert!(
            (start..end).contains(&target),
            "the branch at {at:#x} to {target:#x} leaves {start:#x}..{end:#x}"
        );
        if is_conditional {
            conditional += 1;
        } else {
            jumps += 1;
        }
    }
    assert!(jumps > 0 && conditional > 0);

    // Each relocation is of a kind that fits the bytes it changes.
    let mut seen = BTreeSet::new();
    for section in file.sections() {
        let name = section.name().expect("a name");
        let data = section.data().expect("section bytes");
        let in_data = section.segment_name() == Ok(Some("__DATA"));
        for relocation in section.macho_relocations().expect("relocations") {
            let info = relocation.info(endian);
            let at = info.r_address as usize;
            let kind = info.r_type;
            let shape = (info.r_pcrel, info.r_length, info.r_extern);
            if kind == macho::ARM64_RELOC_UNSIGNED {
                assert!(in_data, "a pointer in {name} would change read-only code");
                assert_eq!((shape.0, shape.1), (false, 3), "{name}+{at}");
                // Apple's linker rejects or warns about a pointer that is not aligned.
                assert!(section.align() >= 8, "{name}");
                assert_eq!((section.address() + at as u64) % 8, 0, "{name}+{at}");
            } else {
                assert_eq!(name, "__text", "{kind:?} at {name}+{at}");
                let word = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
                let (fits, pc_relative) = if kind == macho::ARM64_RELOC_BRANCH26 {
                    // `b` or `bl`.
                    (word & 0x7c00_0000 == 0x1400_0000, true)
                } else if kind == macho::ARM64_RELOC_PAGE21
                    || kind == macho::ARM64_RELOC_GOT_LOAD_PAGE21
                {
                    // `adrp`.
                    (word & 0x9f00_0000 == 0x9000_0000, true)
                } else if kind == macho::ARM64_RELOC_PAGEOFF12 {
                    // A 64-bit `add` immediate, or a load or store at an unsigned offset.
                    (
                        word & 0xffc0_0000 == 0x9100_0000 || word & 0x3b00_0000 == 0x3900_0000,
                        false,
                    )
                } else if kind == macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 {
                    // A 64-bit `ldr` at an unsigned offset.
                    (word & 0xffc0_0000 == 0xf940_0000, false)
                } else {
                    panic!("unexpected {kind:?} at {name}+{at}");
                };
                assert!(fits, "{kind:?} at {name}+{at} changes {word:#010x}");
                assert_eq!(shape, (pc_relative, 2, true), "{kind:?} at {name}+{at}");
            }
            seen.insert(kind.0);
        }
    }
    for kind in [
        macho::ARM64_RELOC_UNSIGNED,
        macho::ARM64_RELOC_BRANCH26,
        macho::ARM64_RELOC_GOT_LOAD_PAGE21,
        macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12,
    ] {
        assert!(seen.contains(&kind.0), "no {kind:?} in {seen:?}");
    }

    // Data is laid out alike for both processors, so its references match one for one. Code
    // differs, so each function is held to the same set of targets.
    let empty: BTreeSet<String> = object::File::parse(&*fs::read(&elf).unwrap())
        .expect("an object")
        .symbols()
        .filter(|symbol| symbol.is_definition() && symbol.size() == 0)
        .map(|symbol| symbol.name().expect("a name").to_owned())
        .collect();
    let mut ours = referrers(&apple, "_", &empty);
    let theirs = referrers(&elf, "", &empty);
    let settings = ours.remove("brolga_project_settings").expect("the record");
    assert!(settings.references.is_empty());
    assert!(ours.keys().eq(theirs.keys()), "the same symbols");

    let targets = |referrer: &Referrer| -> BTreeSet<String> {
        referrer
            .references
            .iter()
            .map(|(_, target, _)| target.clone())
            .collect()
    };
    let (mut in_data, mut in_code) = (0, 0);
    let mut differences = Vec::new();
    for (name, one) in &ours {
        let other = &theirs[name];
        assert_eq!(one.is_code, other.is_code, "{name}");
        if one.is_code {
            let (one, other) = (targets(one), targets(other));
            in_code += one.len();
            if one != other {
                differences.push(format!(
                    "{name}: Apple only {:?}, ELF only {:?}",
                    one.difference(&other).collect::<Vec<_>>(),
                    other.difference(&one).collect::<Vec<_>>()
                ));
            }
        } else {
            in_data += one.references.len();
            if one.references != other.references {
                differences.push(format!(
                    "{name}: Apple {:?}, ELF {:?}",
                    one.references, other.references
                ));
            }
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
    assert!(in_data > 0 && in_code > 0);
}

/// Where the unrelocated AArch64 branch `word` goes, as an offset from itself, and whether it
/// is conditional. `bl` counts, since a call that leaves its function needs a relocation too.
fn local_branch(word: u32) -> Option<(i64, bool)> {
    // A signed count of words in the `bits` bits above `shift`.
    let words = |shift: u32, bits: u32| {
        let field = (word << (32 - shift - bits)).cast_signed() >> (32 - bits);
        i64::from(field) * 4
    };
    if word & 0x7c00_0000 == 0x1400_0000 {
        // `b` and `bl`.
        Some((words(0, 26), false))
    } else if word & 0xff00_0010 == 0x5400_0000 || word & 0x7e00_0000 == 0x3400_0000 {
        // `b.cond`, `cbz` and `cbnz`.
        Some((words(5, 19), true))
    } else if word & 0x7e00_0000 == 0x3600_0000 {
        // `tbz` and `tbnz`.
        Some((words(5, 14), true))
    } else {
        None
    }
}

/// A defined symbol of an object file, with what it refers to.
struct Referrer {
    is_code: bool,
    /// The offset in the symbol, the target and the addend of each reference, in offset order.
    references: Vec<(u64, String, i64)>,
}

/// The defined symbols of the object at `path`. `prefix` is what its format puts before a name.
/// `empty` names the data objects with no bytes, which share an address with the next one.
fn referrers(path: &Path, prefix: &str, empty: &BTreeSet<String>) -> BTreeMap<String, Referrer> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget, SectionKind, SymbolKind};

    let bytes = fs::read(path).expect("read the object");
    let file = object::File::parse(&*bytes).expect("an object");
    let spelled = |symbol: &object::Symbol| {
        let name = symbol.name().expect("a name");
        name.strip_prefix(prefix)
            .expect("a prefixed name")
            .to_owned()
    };
    let mut found = BTreeMap::new();
    for section in file.sections() {
        let mut starts = BTreeMap::new();
        for symbol in file.symbols() {
            let named = !symbol.name().expect("a name").is_empty()
                && !matches!(symbol.kind(), SymbolKind::Section | SymbolKind::File);
            if !named || symbol.section_index() != Some(section.index()) {
                continue;
            }
            let name = spelled(&symbol);
            let is_code = section.kind() == SectionKind::Text;
            let referrer = Referrer {
                is_code,
                references: Vec::new(),
            };
            found.insert(name.clone(), referrer);
            if !empty.contains(&name) {
                let at = symbol.address() - section.address();
                let other = starts.insert(at, name);
                assert!(other.is_none(), "two symbols with bytes at {at:#x}");
            }
        }
        for (offset, relocation) in section.relocations() {
            let RelocationTarget::Symbol(index) = relocation.target() else {
                panic!("a reference without a symbol at {offset:#x}");
            };
            let target = spelled(&file.symbol_by_index(index).expect("the target"));
            let mut addend = relocation.addend();
            // A Mach-O pointer keeps its addend in the bytes it changes.
            if relocation.has_implicit_addend() && section.kind() != SectionKind::Text {
                let at = usize::try_from(offset).expect("an offset");
                let data = section.data().expect("section bytes");
                addend += i64::from_le_bytes(data[at..at + 8].try_into().expect("a pointer"));
            }
            let (start, name) = starts
                .range(..=offset)
                .next_back()
                .expect("a symbol holds the reference");
            let referrer: &mut Referrer = found.get_mut(name).expect("a defined symbol");
            referrer.references.push((offset - start, target, addend));
        }
    }
    for referrer in found.values_mut() {
        referrer.references.sort();
    }
    found
}

/// The commands of `text`: each code span that runs `brolgac` or `javac`.
fn named_commands(text: &str) -> Vec<Vec<String>> {
    text.lines()
        .flat_map(|line| line.split('`').skip(1).step_by(2))
        .filter(|span| span.starts_with("brolgac ") || span.starts_with("javac "))
        .map(|span| span.split_whitespace().map(str::to_owned).collect())
        .collect()
}

/// Runs a command as the `--agents.md` guide writes it, in `dir`. A command that builds, checks
/// or runs a program also gets the tests' library and runtime, and one that runs it is limited
/// as the program is.
fn run_as_written(dir: &Path, command: &[String]) -> std::process::Output {
    let (tool, args) = command.split_first().expect("a command has a name");
    let mut run = if tool == "javac" {
        javac_command()
    } else {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
    };
    run.current_dir(dir).args(args);
    if tool == "brolgac" && !["--help", "--explain"].contains(&args[0].as_str()) {
        run.arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime_staticlib());
    }
    if args.iter().any(|arg| arg == "--run") {
        run.test_output("App")
    } else {
        run.output().expect("the command runs")
    }
}

fn printed(args: &[&str]) -> String {
    let empty = TempDir::new().expect("an empty folder");
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .env_clear()
        .current_dir(empty.path())
        .args(args)
        .output()
        .expect("brolgac runs");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("UTF-8 text")
}

/// A project in an empty folder: `src/App.java` holds `app`, and `lib.jar` a class it may call.
fn guide_project(app: &str) -> TempDir {
    let work = TempDir::new().expect("a project folder");
    let dir = work.path();
    for folder in ["src", "lib"] {
        fs::create_dir(dir.join(folder)).expect("a source folder");
    }
    fs::write(dir.join("src/App.java"), app).expect("the program writes");
    fs::write(
        dir.join("lib/Lib.java"),
        "public class Lib { public static int one() { return 1; } }\n",
    )
    .expect("the library writes");
    run_tool(dir, "javac", &["-d", "lib/classes", "lib/Lib.java"]);
    run_tool(
        dir,
        "jar",
        &["--create", "--file", "lib.jar", "-C", "lib/classes", "."],
    );
    work
}

#[test]
fn the_agents_guide_and_the_lists_it_names_need_no_project_and_no_tools() {
    let guide = printed(&["--agents.md"]);
    assert!(guide.starts_with("# brolgac "), "{guide}");
    let (_, after) = guide
        .split_once("source checkout, `")
        .expect("a development build says where its documents are");
    let root = Path::new(after.split_once('`').expect("the path closes").0);
    assert!(root.join("docs/findings-json.md").is_file(), "{root:?}");
    for name in ["LeftOut", "Differences"] {
        let page = printed(&["--explain", name]);
        assert!(page.starts_with(&format!("# {name}\n")), "{page}");
    }
}

#[test]
fn every_entry_of_the_agents_guide_has_a_command_or_a_document() {
    let guide = printed(&["--agents.md"]);
    let entries: Vec<&str> = guide
        .lines()
        .filter(|line| line.starts_with("- "))
        .collect();
    assert!(!entries.is_empty(), "{guide}");
    for entry in entries {
        let document = ["`docs/", "`tests/", "`INSTALL.md"]
            .iter()
            .any(|start| entry.contains(start));
        assert!(document || !named_commands(entry).is_empty(), "{entry}");
    }
}

/// Runs `commands` in `dir`, each of which must succeed. The program that `--run` runs and the
/// one built as `app` must behave as `App` does on a JVM with `class_path`.
fn follow_the_guide(dir: &Path, commands: &[Vec<String>], class_path: &str) {
    let mut runs = Vec::new();
    for command in commands {
        let out = run_as_written(dir, command);
        assert!(
            out.status.success(),
            "{command:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        if command.iter().any(|word| word == "--run") {
            runs.push(("--run", out));
        } else if command.iter().any(|word| word == "--format=json") {
            let report: serde_json::Value =
                serde_json::from_slice(&out.stdout).expect("one JSON document");
            assert_eq!(report["summary"]["program_findings"], 0, "{report}");
        }
    }
    let built = Command::new(dir.join("app")).test_output("App");
    runs.push(("the built program", built));
    assert_eq!(runs.len(), 2, "the guide runs and builds: {commands:?}");
    let jvm = oracle::java()
        .current_dir(dir)
        .args(["-cp", class_path, "App"])
        .output()
        .expect("java runs");
    for (what, out) in &runs {
        assert_same_output(what, out, &jvm);
    }
}

/// Writes the project file that `--help` shows, which the guide says is enough for a bare
/// check. Its class path is `classes` and `lib.jar`.
fn write_the_project_file_of_help(dir: &Path) {
    let help = printed(&["--help"]);
    let project: Vec<&str> = help
        .lines()
        .skip_while(|line| line.trim() != "[program]")
        .take_while(|line| line.trim() == "[program]" || line.contains(" = "))
        .map(str::trim)
        .collect();
    assert_eq!(
        project.len(),
        1 + ProjectSetting::ALL.len(),
        "a header and every key: {project:?}"
    );
    fs::write(dir.join("brolga.toml"), project.join("\n")).expect("the project file writes");
}

/// Every command of the guide that can run as printed. The one left out takes the name of a
/// finding, which `a_refused_build_is_answered_as_the_agents_guide_says` gets from a refusal.
fn commands_that_run_as_printed(guide: &str) -> Vec<Vec<String>> {
    let (named, commands): (Vec<_>, Vec<_>) = named_commands(guide)
        .into_iter()
        .partition(|command| command.iter().any(|word| word == "<name>"));
    assert_eq!(named, [["brolgac", "--explain", "<name>"]]);
    assert!(commands.len() >= 10, "{commands:?}");
    commands
}

#[test]
fn every_command_the_agents_guide_names_runs() {
    let commands = commands_that_run_as_printed(&printed(&["--agents.md"]));
    let work = guide_project(
        "public class App { public static void main(String[] args) { \
         System.out.println(\"hello\"); } }\n",
    );
    let dir = work.path();
    write_the_project_file_of_help(dir);
    follow_the_guide(dir, &commands, "classes");
}

/// What the guide says about a project with jars, up to the class paths it gives: the commands
/// that compile the sources, and those that check, run or build and have `-cp`.
const JAR_SENTENCE: &str = "With jars, put them on `-cp` to compile the sources, and to check, \
     run or build the program where the command has `-cp`: ";

/// The guide's commands for a project with `lib.jar`, and the class path it gives `brolgac`.
/// The commands the jar sentence names get the class paths it gives. The others, the lookups
/// among them, are as printed.
fn guide_commands_with_the_jar() -> (Vec<Vec<String>>, String) {
    let guide = printed(&["--agents.md"]);
    let (_, after) = guide
        .split_once(JAR_SENTENCE)
        .unwrap_or_else(|| panic!("the guide does not say {JAR_SENTENCE:?}:\n{guide}"));
    let paths = after.lines().next().expect("the class paths follow");
    let spans: Vec<&str> = paths.split('`').skip(1).step_by(2).collect();
    let [for_javac, "javac", for_brolgac, "brolgac"] = spans[..] else {
        panic!("a class path for `javac`, then one for `brolgac`: {paths}");
    };
    let mut commands = commands_that_run_as_printed(&guide);
    for command in &mut commands {
        let compiles = command[0] == "javac";
        let path = if compiles { for_javac } else { for_brolgac };
        match command.iter().position(|word| word == "-cp") {
            Some(at) => command[at + 1] = path.to_owned(),
            None if compiles => {
                command.splice(1..1, ["-cp", path].map(str::to_owned));
            }
            None => {}
        }
    }
    (commands, for_brolgac.to_owned())
}

const APP_THAT_CALLS_THE_JAR: &str = "public class App { public static void main(String[] args) { \
     System.out.println(Lib.one()); } }\n";

#[test]
fn the_agents_guide_takes_a_jar_on_every_class_path() {
    let work = guide_project(APP_THAT_CALLS_THE_JAR);
    write_the_project_file_of_help(work.path());
    let (commands, class_path) = guide_commands_with_the_jar();
    follow_the_guide(work.path(), &commands, &class_path);
}

#[test]
fn a_class_nothing_uses_fails_only_a_check_without_a_main_class() {
    let work = guide_project(APP_THAT_CALLS_THE_JAR);
    let dir = work.path();
    // Primitive types in patterns are a preview feature in Java 25, so javac marks the class.
    fs::write(
        dir.join("lib/Unused.java"),
        "public class Unused { public static boolean small(int i) { \
         return i instanceof byte b; } }\n",
    )
    .expect("the unused class writes");
    run_tool(
        dir,
        "javac",
        &[
            "--release",
            "25",
            "--enable-preview",
            "-d",
            "lib/classes",
            "lib/Unused.java",
        ],
    );
    run_tool(
        dir,
        "jar",
        &["--create", "--file", "lib.jar", "-C", "lib/classes", "."],
    );

    // What the guide says about the exit status of the checks.
    let guide = printed(&["--agents.md"]);
    for said in [
        "(exit 3: yes; without a main class, a completed check lists gaps and exits 0)",
        "only a class it needs must load; on failure, read stderr",
    ] {
        assert!(guide.contains(said), "{said:?} is not in:\n{guide}");
    }

    let (commands, _) = guide_commands_with_the_jar();
    for javac in commands.iter().filter(|command| command[0] == "javac") {
        assert!(run_as_written(dir, javac).status.success(), "{javac:?}");
    }
    let check = commands
        .iter()
        .find(|command| command.iter().any(|word| word == "--check"))
        .expect("the guide checks a program");
    let mut without_main = check.clone();
    let main = without_main
        .iter()
        .position(|word| word == "--main")
        .expect("the check names a main class");
    without_main.drain(main..=main + 1);
    let out = run_as_written(dir, check);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(!stderr.contains("PreviewClassFile"), "{stderr}");
    let out = run_as_written(dir, &without_main);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(3), "{stderr}");
    assert!(stderr.contains("error[PreviewClassFile]"), "{stderr}");

    // A check of a jar that cannot be read does not complete either.
    fs::write(dir.join("lib.jar"), "not an archive").expect("the jar writes");
    for command in [check, &without_main] {
        let out = run_as_written(dir, command);
        assert_eq!(out.status.code(), Some(1), "{command:?}");
    }
}

#[test]
fn a_refused_build_is_answered_as_the_agents_guide_says() {
    let commands = named_commands(&printed(&["--agents.md"]));
    let work = guide_project(
        "public class App { public static void main(String[] args) throws Exception { \
         System.out.println(String.class.getMethod(\"length\").invoke(\"abc\")); } }\n",
    );
    let dir = work.path();
    let has = |command: &[String], word: &str| command.iter().any(|w| w == word);
    let javac = commands.first().expect("the guide compiles first");
    assert!(run_as_written(dir, javac).status.success(), "{javac:?}");

    let check = commands
        .iter()
        .find(|c| has(c, "--check") && !has(c, "--format=json") && has(c, "classes"))
        .expect("the guide checks a program");
    let out = run_as_written(dir, check);
    assert_eq!(out.status.code(), Some(3), "{check:?}");
    let text = String::from_utf8_lossy(&out.stdout);
    let (_, after) = text.split_once("error[").expect("a refusal has a name");
    let name = after.split_once(']').expect("the name closes").0;

    let explain: Vec<String> = commands
        .iter()
        .find(|c| has(c, "<name>"))
        .expect("the guide explains a name")
        .iter()
        .map(|word| word.replace("<name>", name))
        .collect();
    let out = run_as_written(dir, &explain);
    assert!(out.status.success(), "{explain:?}");
    assert!(out.stdout.starts_with(b"# Reflection\n"), "{explain:?}");

    let json = commands
        .iter()
        .find(|c| has(c, "--format=json"))
        .expect("the guide prints JSON");
    let out = run_as_written(dir, json);
    assert_eq!(out.status.code(), Some(3), "{json:?}");
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one JSON document");
    assert_eq!(report["ranked_gaps"][0]["cause"], "Reflection", "{report}");

    // Without a main class the check lists the gaps and ends with status 0, as the guide warns.
    let all: Vec<String> = ["brolgac", "-cp", "classes", "--check"]
        .map(str::to_owned)
        .into();
    let out = run_as_written(dir, &all);
    assert_eq!(out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out.stdout).contains("error["));
}

/// The executables of the program `source` built on one thread and on eight.
fn built_on_one_thread_and_on_eight(source: &Path) -> [Vec<u8>; 2] {
    let ann_cp = jspecify_annotations_cp();
    let workdir = TempDir::new().expect("temp folder");
    let classes = workdir.path().join("classes");
    let javac = javac_command()
        .arg("-cp")
        .arg(ann_cp)
        .arg("-d")
        .arg(&classes)
        .arg(source)
        .cached_output()
        .expect("run javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let mut paths = Vec::new();
    collect_files_with_ext(&classes, "class", &mut paths);
    paths.sort();
    let mut binaries = stdlib_classes().to_vec();
    binaries.extend(paths.iter().map(|p| fs::read(p).expect("a class file")));
    let entry = source
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("a fixture has a UTF-8 stem");
    [1, 8].map(|threads| {
        let exe = workdir.path().join(format!("{entry}-{threads}"));
        compile_program_to_executable_with_opts(
            &binaries,
            entry,
            runtime_staticlib(),
            &exe,
            OptConfig {
                jobs: NonZeroUsize::new(threads),
                ..OptConfig::all_enabled()
            },
        )
        .unwrap_or_else(|e| panic!("{entry} does not build: {e}"));
        fs::read(&exe).expect("the built program")
    })
}

#[test]
fn a_build_is_the_same_bytes_on_one_thread_and_on_many() {
    // Every 29th fixture, so that the sample spans the areas the names group. Those whose calls this
    // system refuses do not build.
    let callbacks = cfg!(target_arch = "x86_64");
    let refused = |path: &Path| {
        !callbacks
            && fs::read_to_string(path)
                .expect("a fixture's source")
                .contains("upcallStub")
    };
    let mut fixtures = Vec::new();
    for entry in fs::read_dir(fixtures_dir()).expect("the fixtures folder") {
        let path = entry.expect("a folder entry").path();
        if path.extension().is_some_and(|e| e == "java") && !refused(&path) {
            fixtures.push(path);
        }
    }
    fixtures.sort();
    let mut programs: Vec<PathBuf> = fixtures.into_iter().step_by(29).collect();
    assert!(programs.len() >= 20, "{} fixtures", programs.len());
    let benchmarks = workspace_root().join("tests").join("benchmarks");
    let largest = fs::read_dir(&benchmarks)
        .expect("the benchmarks folder")
        .map(|entry| entry.expect("a folder entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "java"))
        .max_by_key(|path| {
            (
                fs::metadata(path).expect("a source file").len(),
                path.clone(),
            )
        })
        .expect("a benchmark");
    programs.push(largest);
    programs.push(fixtures_dir().join("CompileThreadsUneven.java"));

    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let builders: Vec<_> = (0..4)
            .map(|_| {
                spawn_in_test(scope, || {
                    while let Some(source) = programs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let [one, many] = built_on_one_thread_and_on_eight(source);
                        assert!(one == many, "{}: the builds differ", source.display());
                    }
                })
            })
            .collect();
        builders.into_iter().for_each(join_rethrowing);
    });
}

/// Threads map far more memory than they use, so a build under a limit on it starts none.
#[test]
fn a_build_under_a_memory_limit_passes_however_many_threads_are_asked_for() {
    // Only Linux holds a process to such a limit, and a sanitized compiler cannot start in one.
    if !on_linux("Linux only: other systems do not hold a process to a memory limit")
        || under_asan()
    {
        return;
    }
    let classes = javac_class_dir(&[fixture("CompileThreadsUneven.java")]);
    let out = TempDir::new().expect("output folder");
    // In KiB. The limit is far above what the build takes on one thread, and far below what 64
    // threads map for a program of this size.
    for limit in ["-v", "-d"] {
        let build = Command::new("sh")
            .arg("-c")
            .arg(format!("ulimit {limit} 1048576 && exec \"$@\""))
            .arg("sh")
            .arg(env!("CARGO_BIN_EXE_brolgac"))
            .args(["--no-project", "-j64", "--main=CompileThreadsUneven"])
            .arg("-cp")
            .arg(classes.path())
            .arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime_staticlib())
            .arg("-o")
            .arg(out.path().join("program"))
            .output()
            .expect("run brolgac");
        assert!(
            build.status.success(),
            "ulimit {limit}: {}",
            String::from_utf8_lossy(&build.stderr)
        );
    }
}

/// A runtime function that only a dispatch table names stays in the table when a call can select
/// it there. Otherwise the entry is a stand-in, which the binary names by its method. The linked
/// symbols cannot show this here: a runtime with debug assertions refers to every function.
#[test]
fn a_native_method_no_call_selects_leaves_the_tables() {
    let stand_ins = |class: &str| -> Box<dyn Fn(&str) -> bool> {
        let work = TempDir::new().expect("temp dir");
        compile_java_stages(&[vec![fixture(&format!("{class}.java"))]], work.path());
        let exe = work.path().join("program");
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("-cp")
            .arg(work.path())
            .args(["--main", class, "--no-project", "-o"])
            .arg(&exe)
            .arg("--stdlib")
            .arg(stdlib_dir())
            .arg("--runtime")
            .arg(runtime_staticlib())
            .output()
            .expect("brolgac");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&exe).expect("the binary is readable");
        Box::new(move |method: &str| {
            let name = format!("java/lang/String.{method}");
            bytes.windows(name.len()).any(|w| w == name.as_bytes())
        })
    };
    let through_tables = ["isEmpty()Z", "charAt(I)C", "length()I"];
    let never_called = [
        "indexOf(Ljava/lang/String;)I",
        "replace(CC)Ljava/lang/String;",
        "toUpperCase()Ljava/lang/String;",
        // `Comparable`'s call goes to a bridge, which calls the runtime function directly.
        "compareTo(Ljava/lang/String;)I",
    ];
    let used = stand_ins("NativeThroughCharSequence");
    for method in through_tables {
        assert!(!used(method), "{method} is called through a table");
    }
    for method in never_called {
        assert!(used(method), "{method} is never called");
    }
    // Printing reads a `CharSequence`, so a hello world selects `charAt` and `length`.
    let unused = stand_ins("CompileCacheProbe");
    for method in ["isEmpty()Z", "compareTo(Ljava/lang/String;)I"] {
        assert!(unused(method), "{method} is never called");
    }
}
