use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    os::unix::fs::PermissionsExt,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use brolga_frontend::{
    BootstrapMismatch, CallKind, ClassFacts, ConcatPart, Finding, FindingCategory, FindingKind,
    FrontendError, ImplementationMismatch, LambdaPart, MethodHandleKind, UnloadableSuperclass,
    hierarchy::build_program_metadata,
};
use brolgac::{
    CHECK_JSON_SCHEMA_VERSION, CheckReport, CompilerError, ExceptionCheckScope,
    ExceptionFindingKind, ExceptionFindingsSection, MissingMemberKind, PerfFinding, PerfKind,
    PerformanceReport, PerformanceSection, THROWS_JSON_SCHEMA_VERSION, check_program_bytes,
    opt::decisions::{
        BoundsBlocker, CastBlocker, DevirtBlocker, EscapeUse, InlineBlocker, LoadKiller,
    },
    perf::Blocker,
};
use tempfile::TempDir;

mod javac_cache;
mod oracle;
mod platform;
mod test_stdlib;

use gated::{
    check_program_bytes_with_stdlib, check_reachable_program_bytes_with_stdlib,
    check_reachable_program_exceptions_with_stdlib,
    check_reachable_program_performance_with_stdlib, check_reachable_program_why_with_stdlib,
};

/// The compiler's check entry points that take the standard library. Each call lifts the whole
/// library into its own IR context, about 0.37 GB at peak for a whole-program check, and the
/// tests run side by side, so a few permits bound how many calls are in flight at once.
mod gated {
    use std::sync::{Condvar, Mutex};

    use brolgac::{CheckReport, CompilerError, ExceptionCheckScope};

    const PERMITS: usize = 8;

    static FREE: Mutex<usize> = Mutex::new(PERMITS);
    static RELEASED: Condvar = Condvar::new();

    struct Permit;

    impl Permit {
        fn take() -> Self {
            let mut free = FREE.lock().expect("permit count");
            while *free == 0 {
                free = RELEASED.wait(free).expect("permit count");
            }
            *free -= 1;
            Permit
        }
    }

    impl Drop for Permit {
        fn drop(&mut self) {
            *FREE.lock().expect("permit count") += 1;
            RELEASED.notify_one();
        }
    }

    pub fn check_program_bytes_with_stdlib(
        program: &[Vec<u8>],
        stdlib: &[Vec<u8>],
    ) -> Result<CheckReport, CompilerError> {
        let _permit = Permit::take();
        let report = brolgac::check_program_bytes_with_stdlib(program, stdlib);
        // A whole-program check frees about 250 MB.
        crate::platform::release_unused_heap();
        report
    }

    pub fn check_reachable_program_bytes_with_stdlib(
        program: &[Vec<u8>],
        stdlib: &[Vec<u8>],
        entry_class: &str,
    ) -> Result<CheckReport, CompilerError> {
        let _permit = Permit::take();
        brolgac::check_reachable_program_bytes_with_stdlib(program, stdlib, entry_class)
    }

    pub fn check_reachable_program_performance_with_stdlib(
        program: &[Vec<u8>],
        stdlib: &[Vec<u8>],
        entry_class: &str,
    ) -> Result<CheckReport, CompilerError> {
        let _permit = Permit::take();
        brolgac::check_reachable_program_performance_with_stdlib(program, stdlib, entry_class)
    }

    pub fn check_reachable_program_exceptions_with_stdlib(
        program: &[Vec<u8>],
        stdlib: &[Vec<u8>],
        entry_class: &str,
        scope: ExceptionCheckScope,
    ) -> Result<CheckReport, CompilerError> {
        let _permit = Permit::take();
        brolgac::check_reachable_program_exceptions_with_stdlib(program, stdlib, entry_class, scope)
    }

    /// The reachable check with `--why` for `target`, which records every edge reachability
    /// follows and asserts that each item it reached has a recorded path from the root.
    pub fn check_reachable_program_why_with_stdlib(
        program: &[Vec<u8>],
        stdlib: &[Vec<u8>],
        entry_class: &str,
        target: &str,
    ) -> Result<CheckReport, CompilerError> {
        let _permit = Permit::take();
        let request = brolgac::why::WhyRequest {
            target: Some(target.to_owned()),
            ..Default::default()
        };
        brolgac::check_reachable_program_with_options_with_stdlib(
            program,
            Default::default(),
            stdlib,
            entry_class,
            false,
            None,
            Some(&request),
        )
    }
}

/// Runs a javac command through [`javac_cache`], whose entries live in the target folder.
trait CachedJavac {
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
fn javac_command() -> Command {
    let mut cmd = Command::new("javac");
    cmd.args([
        "-J-XX:+IgnoreUnrecognizedVMOptions",
        "-J-XX:TieredStopAtLevel=1",
    ]);
    cmd
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("brolgac crate must live under <workspace>/crates/brolgac")
        .to_path_buf()
}

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("failed to read directory") {
        let path = entry.expect("failed to read dir entry").path();
        if path.is_dir() {
            collect_files_with_ext(&path, ext, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

fn stdlib_classes_dir() -> &'static Path {
    test_stdlib::dir()
}

fn stdlib_classes() -> &'static [Vec<u8>] {
    static STDLIB: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    STDLIB.get_or_init(|| {
        let mut class_paths = Vec::new();
        collect_files_with_ext(stdlib_classes_dir(), "class", &mut class_paths);
        class_paths.sort();
        assert!(!class_paths.is_empty(), "expected compiled stdlib classes");
        class_paths
            .iter()
            .map(|p| fs::read(p).expect("failed to read stdlib .class file"))
            .collect()
    })
}

fn jspecify_annotations_cp() -> &'static Path {
    static ANN_DIR: OnceLock<PathBuf> = OnceLock::new();
    ANN_DIR.get_or_init(|| {
        let ann_src = workspace_root().join("tests").join("annotations");
        let mut sources = Vec::new();
        collect_files_with_ext(&ann_src, "java", &mut sources);
        sources.sort();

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
            .expect("failed to compile JSpecify annotations");
        assert!(
            javac.status.success(),
            "javac failed for annotations: {}",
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

fn compile_java_sources(sources: &[PathBuf], extra_args: &[&str]) -> (TempDir, Vec<PathBuf>) {
    for src in sources {
        assert!(src.is_file(), "missing Java source {}", src.display());
    }
    let workdir = TempDir::new().expect("failed to create temp dir");
    let ann_cp = jspecify_annotations_cp();
    let javac = javac_command()
        .arg("-g")
        .arg("-cp")
        .arg(ann_cp)
        .args(extra_args)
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
    let mut class_paths = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut class_paths);
    class_paths.sort();
    (workdir, class_paths)
}

/// A class file for `class_name` with `public static int run(int)`, whose body calls a `jsr`
/// subroutine. Only class files older than Java 6 contain one, and the frontend rejects it;
/// tests that need a frontend rejection use this, because `javac` 25 output reaches none.
fn legacy_subroutine_class(class_name: &str) -> Vec<u8> {
    use ristretto_classfile::{
        ClassAccessFlags, ClassFile, ConstantPool, Method, MethodAccessFlags,
        attributes::{Attribute, Instruction},
    };
    let mut cp = ConstantPool::default();
    let this_class = cp.add_class(class_name).expect("constant pool");
    let super_class = cp.add_class("java/lang/Object").expect("constant pool");
    let code_name = cp.add_utf8("Code").expect("constant pool");
    let name_index = cp.add_utf8("run").expect("constant pool");
    let descriptor_index = cp.add_utf8("(I)I").expect("constant pool");
    let class_file = ClassFile {
        constant_pool: cp,
        access_flags: ClassAccessFlags::PUBLIC | ClassAccessFlags::SUPER,
        this_class,
        super_class,
        methods: vec![Method {
            access_flags: MethodAccessFlags::PUBLIC | MethodAccessFlags::STATIC,
            name_index,
            descriptor_index,
            attributes: vec![Attribute::Code {
                name_index: code_name,
                max_stack: 2,
                max_locals: 2,
                // `jsr` at byte 1 reaches the subroutine at byte 5, which stores its return
                // address and returns.
                code: vec![
                    Instruction::Iload_0,
                    Instruction::Jsr(4),
                    Instruction::Ireturn,
                    Instruction::Astore_1,
                    Instruction::Ret(1),
                ],
                exception_table: Vec::new(),
                attributes: Vec::new(),
            }],
        }],
        ..ClassFile::default()
    };
    let mut bytes = Vec::new();
    class_file
        .to_bytes(&mut bytes)
        .expect("class file serializes");
    bytes
}

/// A class named `class_name` whose methods are each `public static void name(Object)` with the
/// given code, for locking `javac` never emits.
fn object_methods_class(
    class_name: &str,
    methods: Vec<(&str, Vec<ristretto_classfile::attributes::Instruction>)>,
) -> Vec<u8> {
    use ristretto_classfile::{
        ClassAccessFlags, ClassFile, ConstantPool, Method, MethodAccessFlags, attributes::Attribute,
    };
    let mut cp = ConstantPool::default();
    let this_class = cp.add_class(class_name).expect("constant pool");
    let super_class = cp.add_class("java/lang/Object").expect("constant pool");
    let code_name = cp.add_utf8("Code").expect("constant pool");
    let descriptor_index = cp.add_utf8("(Ljava/lang/Object;)V").expect("constant pool");
    let methods = methods
        .into_iter()
        .map(|(name, code)| Method {
            access_flags: MethodAccessFlags::PUBLIC | MethodAccessFlags::STATIC,
            name_index: cp.add_utf8(name).expect("constant pool"),
            descriptor_index,
            attributes: vec![Attribute::Code {
                name_index: code_name,
                max_stack: 2,
                max_locals: 2,
                code,
                exception_table: Vec::new(),
                attributes: Vec::new(),
            }],
        })
        .collect();
    let class_file = ClassFile {
        constant_pool: cp,
        access_flags: ClassAccessFlags::PUBLIC | ClassAccessFlags::SUPER,
        this_class,
        super_class,
        methods,
        ..ClassFile::default()
    };
    let mut bytes = Vec::new();
    class_file
        .to_bytes(&mut bytes)
        .expect("class file serializes");
    bytes
}

fn compile_check_gaps_without_missing_dep() -> (TempDir, Vec<PathBuf>, Vec<Vec<u8>>) {
    let dir = workspace_root().join("tests").join("check_fixtures");
    let sources = vec![
        dir.join("MissingDep.java"),
        dir.join("LegacySubroutine.java"),
        dir.join("CheckModeGaps.java"),
    ];
    let (workdir, mut class_paths) = compile_java_sources(&sources, &[]);
    fs::write(
        workdir.path().join("LegacySubroutine.class"),
        legacy_subroutine_class("LegacySubroutine"),
    )
    .expect("failed to write LegacySubroutine.class");
    // Remove MissingDep.class so it acts as a missing dependency in check mode.
    let missing_class = workdir.path().join("MissingDep.class");
    assert!(missing_class.is_file());
    fs::remove_file(&missing_class).expect("failed to remove MissingDep.class");
    class_paths.retain(|p| p.file_name().and_then(|n| n.to_str()) != Some("MissingDep.class"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    (workdir, class_paths, binaries)
}

fn all_program_findings(report: &CheckReport) -> Vec<&Finding> {
    report
        .program_classes
        .iter()
        .flat_map(|c| c.methods.iter())
        .flat_map(|m| m.findings.iter())
        .collect()
}

/// A lookup whose class the program does not name is a finding, as is a method reference to a
/// lookup.
#[test]
fn a_lookup_of_an_unnamed_class_is_a_finding() {
    // Explanation example: a lookup on `target.getClass()` reports this finding.
    // Explanation example: `Finder find = lookup::findStatic;` reports this finding.
    let source = workspace_root().join("tests/fixtures/findings/DynamicMethodLookup.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_program_bytes_with_stdlib(&read_classes(&paths), stdlib_classes())
        .expect("the check runs");
    let mut found: Vec<String> = all_program_findings(&report)
        .iter()
        .map(|finding| format!("{:?}", finding.kind))
        .collect();
    found.sort();
    assert_eq!(
        found,
        [
            r#"DynamicMethodLookup { method: "findStatic" }"#,
            r#"DynamicMethodLookup { method: "findVirtual" }"#,
            r#"MethodLookupReference { method: "Lookup.findStatic" }"#,
        ]
    );
}

/// The members of the reflect type interfaces that read an annotation, or a variable's
/// declaration, are findings.
#[test]
fn members_left_out_of_the_reflect_type_interfaces_are_findings() {
    let source = workspace_root().join("tests/fixtures/findings/ReflectTypeMembers.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_program_bytes_with_stdlib(&read_classes(&paths), stdlib_classes())
        .expect("the check runs");
    let mut found: Vec<String> = all_program_findings(&report)
        .iter()
        .map(|finding| match &finding.kind {
            FindingKind::UnresolvedMethod { owner, name, .. } => format!("{owner}.{name}"),
            other => format!("{other:?}"),
        })
        .collect();
    found.sort();
    let element = |name: &str| format!("java/lang/reflect/AnnotatedElement.{name}");
    assert_eq!(
        found,
        [
            element("getAnnotation"),
            element("getAnnotations"),
            element("getAnnotationsByType"),
            element("getDeclaredAnnotation"),
            element("getDeclaredAnnotations"),
            element("getDeclaredAnnotationsByType"),
            element("isAnnotationPresent"),
            "java/lang/reflect/TypeVariable.getAnnotatedBounds".to_owned(),
            "java/lang/reflect/TypeVariable.getGenericDeclaration".to_owned(),
        ]
    );
}

/// A helper that a handle, a method reference or a lambda can also call has callers that name
/// any class, so its lookup names none.
#[test]
fn a_lookup_in_a_helper_with_other_callers_is_a_finding() {
    let source = workspace_root().join("tests/fixtures/findings/HelperThroughHandle.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_program_bytes_with_stdlib(&read_classes(&paths), stdlib_classes())
        .expect("the check runs");
    let mut found: Vec<(String, String)> = all_program_findings(&report)
        .iter()
        .map(|finding| {
            assert!(
                matches!(finding.kind, FindingKind::DynamicMethodLookup { .. }),
                "{:?}",
                finding.kind
            );
            (
                finding.location.class.clone(),
                finding.location.method_name.clone(),
            )
        })
        .collect();
    found.sort();
    let at = |class: &str, method: &str| (class.to_owned(), method.to_owned());
    assert_eq!(
        found,
        [
            at("HelperThroughHandle", "captured"),
            at("HelperThroughHandle", "handled"),
            at("HelperThroughHandle$Base", "referred"),
        ]
    );
}

/// A helper whose handle a lookup itself can give has a caller that names any class, so its
/// lookup names none.
#[test]
fn a_lookup_in_a_helper_that_a_lookup_can_give_is_a_finding() {
    let source = workspace_root().join("tests/fixtures/findings/HelperThroughLookup.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_program_bytes_with_stdlib(&read_classes(&paths), stdlib_classes())
        .expect("the check runs");
    let found = all_program_findings(&report);
    assert!(
        found.iter().any(|finding| {
            matches!(finding.kind, FindingKind::DynamicMethodLookup { .. })
                && finding.location.method_name == "call"
        }),
        "{:?}",
        found.iter().map(|f| &f.kind).collect::<Vec<_>>()
    );
}

/// A lookup by a computed name is a performance finding, and one by a constant name is not.
/// `MethodHandleNames` has a method for each way a name is or is not a constant.
#[test]
fn a_computed_lookup_is_a_performance_finding() {
    let computed = |fixture: &str| {
        let source = workspace_root().join(format!("tests/fixtures/{fixture}.java"));
        let (_dir, paths) = compile_java_sources(&[source], &[]);
        let report = check_reachable_program_performance_with_stdlib(
            &read_classes(&paths),
            stdlib_classes(),
            fixture,
        )
        .expect("the check runs");
        let Some(PerformanceSection::Analyzed(performance)) = &report.performance else {
            panic!("{fixture}: the program is analyzed");
        };
        performance
            .program_findings
            .iter()
            .filter(|finding| finding.kind == PerfKind::ComputedLookup)
            .map(|finding| finding.location.method_name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(computed("MethodHandleAnalyses"), ["through"]);
    // The lambda that passes a null name, which narrows nothing.
    let null_name = computed("MethodHandleLookups");
    assert!(
        matches!(&null_name[..], [lambda] if lambda.starts_with("lambda$main$")),
        "{null_name:?}"
    );
    let mut names = computed("MethodHandleNames");
    names.sort();
    assert_eq!(
        names,
        [
            "computedHelper",
            "constantType",
            // The lambdas that pass a null name and a lone surrogate.
            "lambda$refusals$10",
            "lambda$refusals$7",
            "notInlined",
            "oneBranch",
            "sideBySide",
            "twoBranches",
        ]
    );
}

/// A field lookup with a computed argument is a performance finding, and one with constant
/// arguments is not.
#[test]
fn a_computed_field_lookup_is_a_performance_finding() {
    let computed = |fixture: &str| {
        let source = workspace_root().join(format!("tests/fixtures/{fixture}.java"));
        let (_dir, paths) = compile_java_sources(&[source], &[]);
        let report = check_reachable_program_performance_with_stdlib(
            &read_classes(&paths),
            stdlib_classes(),
            fixture,
        )
        .expect("the check runs");
        let Some(PerformanceSection::Analyzed(performance)) = &report.performance else {
            panic!("{fixture}: the program is analyzed");
        };
        performance
            .program_findings
            .iter()
            .filter(|finding| finding.kind == PerfKind::ComputedFieldLookup)
            .count()
    };
    assert_ne!(computed("VarHandleSearch"), 0);
    assert_eq!(computed("VarHandleModes"), 0);
}

/// A `newUpdater` with a computed argument is a performance finding, and one with constants is
/// not.
#[test]
fn a_computed_field_updater_is_a_performance_finding() {
    let computed = |fixture: &str| {
        let source = workspace_root().join(format!("tests/fixtures/{fixture}.java"));
        let (_dir, paths) = compile_java_sources(&[source], &[]);
        let report = check_reachable_program_performance_with_stdlib(
            &read_classes(&paths),
            stdlib_classes(),
            fixture,
        )
        .expect("the check runs");
        let Some(PerformanceSection::Analyzed(performance)) = &report.performance else {
            panic!("{fixture}: the program is analyzed");
        };
        performance
            .program_findings
            .iter()
            .filter(|finding| finding.kind == PerfKind::ComputedFieldLookup)
            .count()
    };
    assert_ne!(computed("FieldUpdaterChecks"), 0);
    assert_eq!(computed("FieldUpdaterOperations"), 0);
}

/// A method reference to `newUpdater` has nothing to run.
#[test]
fn a_method_reference_to_new_updater_is_a_finding() {
    let source = workspace_root().join("tests/fixtures/findings/FieldUpdaterReference.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_program_bytes_with_stdlib(&read_classes(&paths), stdlib_classes())
        .expect("the check runs");
    let mut found: Vec<String> = all_program_findings(&report)
        .iter()
        .map(|finding| format!("{:?}", finding.kind))
        .collect();
    found.sort();
    assert_eq!(
        found,
        [r#"MethodLookupReference { method: "AtomicIntegerFieldUpdater.newUpdater" }"#; 2]
    );
}

/// With constant arguments, a lookup of a JDK field the library lacks is a finding at build time.
#[test]
fn a_constant_lookup_of_a_field_the_library_lacks_is_a_finding() {
    let source = workspace_root().join("tests/fixtures/findings/LacksFieldLookup.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let report = check_reachable_program_bytes_with_stdlib(
        &read_classes(&paths),
        stdlib_classes(),
        "LacksFieldLookup",
    )
    .expect("the check runs");
    let findings: Vec<String> = all_program_findings(&report)
        .iter()
        .map(|finding| format!("{:?}", finding.kind))
        .collect();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].starts_with("UnresolvedField") && findings[0].contains("global"),
        "{findings:?}"
    );
}

/// A library addition must retire its release refusal probe in the same change.
#[test]
fn release_refusals_still_name_missing_apis() {
    #[derive(serde::Deserialize)]
    struct RequiredAbsence {
        probe: String,
        source: String,
        kind: String,
        owner: String,
        member: String,
    }

    let root = workspace_root();
    let listed = Command::new("python3")
        .args(["scripts/release_probes.py", "refusal-members"])
        .current_dir(&root)
        .output()
        .expect("read release refusal APIs");
    assert!(
        listed.status.success(),
        "{}",
        String::from_utf8_lossy(&listed.stderr)
    );
    let required: Vec<RequiredAbsence> =
        serde_json::from_slice(&listed.stdout).expect("release refusal APIs parse");
    let mut sources: Vec<PathBuf> = required
        .iter()
        .map(|entry| root.join(&entry.source))
        .collect();
    sources.sort();
    sources.dedup();
    let (_workdir, class_paths) = compile_java_sources(&sources, &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|path| fs::read(path).expect("compiled release probe reads"))
        .collect();
    let report = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("release refusal sources check");
    let findings = all_program_findings(&report);
    for entry in required {
        let class = Path::new(&entry.source)
            .file_stem()
            .and_then(|name| name.to_str())
            .expect("release refusal source has a class name");
        let nested = format!("{class}$");
        let at_probe = |finding: &Finding| {
            finding.location.class == class || finding.location.class.starts_with(&nested)
        };
        let matching = |finding: &Finding| match (&*entry.kind, &finding.kind) {
            ("method", FindingKind::UnresolvedMethod { owner, name, .. }) => {
                owner == &entry.owner && name == &entry.member
            }
            ("native", FindingKind::NativeMethod { owner, name, .. }) => {
                owner == &entry.owner && name == &entry.member
            }
            ("class" | "super", FindingKind::MissingSupertype(missing)) => {
                missing.supertype == entry.owner
            }
            ("class" | "method", FindingKind::UnresolvedClass { class }) => class == &entry.owner,
            ("class", FindingKind::UnresolvedMethod { missing_class, .. })
            | ("class", FindingKind::UnresolvedField { missing_class, .. }) => {
                missing_class.as_deref() == Some(entry.owner.as_str())
            }
            _ => false,
        };
        let relevant: Vec<&Finding> = findings
            .iter()
            .copied()
            .filter(|finding| at_probe(finding))
            .collect();
        let seen: Vec<String> = relevant
            .iter()
            .map(|finding| finding.kind.to_string())
            .collect();
        assert!(
            relevant.iter().copied().any(matching),
            "release refusal probe {} no longer finds missing {} {}.{}; findings: {seen:?}",
            entry.probe,
            entry.kind,
            entry.owner,
            entry.member
        );
    }
}

fn assert_sources_check_clean(sources: &[PathBuf]) {
    let (_workdir, class_paths) = compile_java_sources(sources, &[]);
    assert_classes_check_clean(&class_paths, &format!("{sources:?}"));
}

/// Checks the fixture in `tests/fixtures/staged/<name>/`, compiled as `compile_staged` does.
fn assert_staged_fixture_check_clean(name: &str) {
    let (_workdir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/staged").join(name));
    assert_classes_check_clean(&class_paths, name);
}

/// Compiles `root/stage1`, then `stage2` and `stage3` if present each over the classes before
/// it, as the differential test does, and returns every class file.
fn compile_staged(root: &Path) -> (TempDir, Vec<PathBuf>) {
    let workdir = TempDir::new().expect("failed to create temp dir");
    for stage in ["stage1", "stage2", "stage3"] {
        if stage == "stage3" && !root.join(stage).is_dir() {
            continue;
        }
        let mut sources = Vec::new();
        collect_files_with_ext(&root.join(stage), "java", &mut sources);
        sources.sort();
        let javac = javac_command()
            .arg("-cp")
            .arg(workdir.path())
            .arg("-d")
            .arg(workdir.path())
            .args(&sources)
            .cached_output()
            .expect("failed to invoke javac");
        assert!(
            javac.status.success(),
            "javac failed for {sources:?}: {}",
            String::from_utf8_lossy(&javac.stderr)
        );
    }
    let mut class_paths = Vec::new();
    collect_files_with_ext(workdir.path(), "class", &mut class_paths);
    class_paths.sort();
    (workdir, class_paths)
}

fn assert_classes_check_clean(class_paths: &[PathBuf], what: &str) {
    let program_binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_program_bytes_with_stdlib(&program_binaries, stdlib_classes())
        .expect("check mode must not fail with hard error");
    assert_report_clean(&report, what);
}

/// Checks that `report` holds findings, all of a kind that `expected` accepts.
fn assert_only_refused(report: &CheckReport, what: &str, expected: impl Fn(&FindingKind) -> bool) {
    let findings: Vec<&Finding> = report
        .program_classes
        .iter()
        .chain(&report.stdlib_issues)
        .flat_map(|class| &class.methods)
        .flat_map(|method| &method.findings)
        .collect();
    assert!(
        !findings.is_empty() && findings.iter().all(|finding| expected(&finding.kind)),
        "expected {what} to be refused for this system alone, got:\n{}",
        report.format_text()
    );
}

/// C calls back into Java on x86-64 only.
fn is_callback_refusal(kind: &FindingKind) -> bool {
    matches!(kind, FindingKind::MissingImplementation { owner, name, .. }
        if owner == "java/lang/foreign/Linker" && name == "upcallStub")
}

fn assert_report_clean(report: &CheckReport, what: &str) {
    assert_eq!(
        report.summary.program_findings,
        0,
        "expected 0 program findings for {what}, got:\n{}",
        report.format_text()
    );
    assert_eq!(
        report.summary.stdlib_findings,
        0,
        "expected 0 jstdlib findings for {what}, got:\n{}",
        report.format_text()
    );
    assert_eq!(
        report.summary.program_classes_clean, report.summary.program_classes_total,
        "all program classes must be clean"
    );
    assert!(report.ranked_gaps.is_empty());
    assert!(report.missing_dependencies.is_empty());
    assert!(report.stdlib_issues.is_empty());
}

#[test]
fn check_mode_reports_all_gaps_across_methods_and_classes() {
    let (_workdir, _paths, program_binaries) = compile_check_gaps_without_missing_dep();
    let report = check_program_bytes_with_stdlib(&program_binaries, stdlib_classes())
        .expect("check mode must succeed");

    // 4 program classes (CheckModeGaps, CheckModeGaps$Secondary, CheckModeGaps$CleanHelper,
    // LegacySubroutine); only CleanHelper has 0 findings.
    assert_eq!(report.summary.program_classes_total, 4);
    assert_eq!(report.summary.program_classes_clean, 1);
    assert_eq!(report.summary.program_methods_total, 11);
    assert_eq!(report.summary.program_methods_clean, 7);
    assert_eq!(report.summary.program_findings, 8);
    assert_eq!(report.summary.stdlib_findings, 0);
    assert_eq!(
        report.summary.stdlib_classes_clean,
        report.summary.stdlib_classes_total
    );
    assert_eq!(report.summary.missing_jdk_classes, 1);
    assert_eq!(report.summary.missing_dependencies, 1);

    // Every finding carries exact category, kind data, class/method, bytecode offset, and line.
    #[derive(Debug, PartialEq, Eq)]
    struct ObservedFinding {
        category: FindingCategory,
        class: String,
        method_name: String,
        method_descriptor: String,
        line: Option<u32>,
        kind: FindingKind,
    }

    let actual: Vec<ObservedFinding> = all_program_findings(&report)
        .into_iter()
        .map(|f| {
            assert!(
                f.location.bytecode_offset.is_some(),
                "every bytecode finding must record bytecode_offset: {f:?}"
            );
            ObservedFinding {
                category: f.category,
                class: f.location.class.clone(),
                method_name: f.location.method_name.clone(),
                method_descriptor: f.location.method_descriptor.clone(),
                line: f.location.line,
                kind: f.kind.clone(),
            }
        })
        .collect();

    let expected = vec![
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps".to_owned(),
            method_name: "callMissingSystemAndSourceVersion".to_owned(),
            method_descriptor: "(I)J".to_owned(),
            line: Some(12),
            kind: FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "java/lang/Character".to_owned(),
                name: "getName".to_owned(),
                descriptor: "(I)Ljava/lang/String;".to_owned(),
                missing_class: None,
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps".to_owned(),
            method_name: "callMissingSystemAndSourceVersion".to_owned(),
            method_descriptor: "(I)J".to_owned(),
            line: Some(13),
            kind: FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "javax/lang/model/SourceVersion".to_owned(),
                name: "isKeyword".to_owned(),
                descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
                missing_class: Some("javax/lang/model/SourceVersion".to_owned()),
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps".to_owned(),
            method_name: "callMissingSystemAndSourceVersion".to_owned(),
            method_descriptor: "(I)J".to_owned(),
            line: Some(14),
            kind: FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "javax/lang/model/SourceVersion".to_owned(),
                name: "isIdentifier".to_owned(),
                descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
                missing_class: Some("javax/lang/model/SourceVersion".to_owned()),
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps".to_owned(),
            method_name: "useMissingDepAndErr".to_owned(),
            method_descriptor: "()Ljava/lang/String;".to_owned(),
            line: Some(19),
            kind: FindingKind::UnresolvedField {
                owner: "java/util/logging/Logger".to_owned(),
                name: "global".to_owned(),
                descriptor: "Ljava/util/logging/Logger;".to_owned(),
                is_static: true,
                missing_class: None,
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps".to_owned(),
            method_name: "useMissingDepAndErr".to_owned(),
            method_descriptor: "()Ljava/lang/String;".to_owned(),
            line: Some(20),
            kind: FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "MissingDep".to_owned(),
                name: "formatValue".to_owned(),
                descriptor: "(I)Ljava/lang/String;".to_owned(),
                missing_class: Some("MissingDep".to_owned()),
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps$Secondary".to_owned(),
            method_name: "castToMissing".to_owned(),
            method_descriptor: "(Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
            line: Some(25),
            kind: FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "javax/lang/model/SourceVersion".to_owned(),
                name: "isKeyword".to_owned(),
                descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
                missing_class: Some("javax/lang/model/SourceVersion".to_owned()),
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "CheckModeGaps$Secondary".to_owned(),
            method_name: "castToMissing".to_owned(),
            method_descriptor: "(Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
            line: Some(26),
            kind: FindingKind::UnresolvedClass {
                class: "MissingDep".to_owned(),
            },
        },
        ObservedFinding {
            category: FindingCategory::Unsupported,
            class: "LegacySubroutine".to_owned(),
            method_name: "run".to_owned(),
            method_descriptor: "(I)I".to_owned(),
            line: None,
            kind: FindingKind::UnsupportedInstruction {
                opcode: 0xa8,
                mnemonic: "jsr".to_owned(),
            },
        },
    ];

    assert_eq!(actual, expected);

    // Verify partial-analysis flag is set only for methods that aborted during lifting.
    let legacy_cls = report
        .program_classes
        .iter()
        .find(|c| c.class == "LegacySubroutine")
        .expect("LegacySubroutine present");
    assert!(legacy_cls.methods[0].partially_analyzed);
    let main_cls = report
        .program_classes
        .iter()
        .find(|c| c.class == "CheckModeGaps")
        .expect("CheckModeGaps present");
    assert!(
        !main_cls
            .methods
            .iter()
            .find(|m| m.name == "callMissingSystemAndSourceVersion")
            .unwrap()
            .partially_analyzed
    );

    // Ranked gaps operate at member granularity: SourceVersion.isKeyword affects 2 distinct program
    // classes and ranks #1, while SourceVersion.isIdentifier is its own 1-class gap.
    assert_eq!(
        report.ranked_gaps[0].kind,
        FindingKind::UnresolvedMethod {
            call_kind: CallKind::Static,
            owner: "javax/lang/model/SourceVersion".to_owned(),
            name: "isKeyword".to_owned(),
            descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
            missing_class: Some("javax/lang/model/SourceVersion".to_owned()),
        }
    );
    assert_eq!(report.ranked_gaps[0].program_classes, 2);
    assert_eq!(report.ranked_gaps[0].program_methods, 2);
    assert_eq!(report.ranked_gaps[0].occurrences, 2);
    assert!(report.ranked_gaps.iter().any(|g| {
        g.kind
            == FindingKind::UnresolvedMethod {
                call_kind: CallKind::Static,
                owner: "javax/lang/model/SourceVersion".to_owned(),
                name: "isIdentifier".to_owned(),
                descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
                missing_class: Some("javax/lang/model/SourceVersion".to_owned()),
            }
            && g.program_classes == 1
    }));
}

#[test]
fn check_mode_attributes_missing_dependency_and_separates_stdlib_bugs() {
    let (_workdir, _paths, program_binaries) = compile_check_gaps_without_missing_dep();
    let report = check_program_bytes_with_stdlib(&program_binaries, stdlib_classes())
        .expect("check mode must succeed");

    // Verify missing JDK class (javax/lang/model/SourceVersion) is separated from third-party
    // missing_dependencies and lists both distinct SourceVersion members with their counts.
    assert_eq!(report.missing_jdk_classes.len(), 1);
    let source_version_dep = &report.missing_jdk_classes[0];
    assert_eq!(source_version_dep.class, "javax/lang/model/SourceVersion");
    assert_eq!(source_version_dep.program_classes, 2);
    assert_eq!(source_version_dep.program_methods, 2);
    assert_eq!(source_version_dep.direct_references, 0);
    assert_eq!(source_version_dep.members.len(), 2);
    assert_eq!(
        source_version_dep.members[0].member,
        MissingMemberKind::Method {
            call_kind: CallKind::Static,
            owner: "javax/lang/model/SourceVersion".to_owned(),
            name: "isKeyword".to_owned(),
            descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
        }
    );
    assert_eq!(source_version_dep.members[0].program_classes, 2);
    assert_eq!(
        source_version_dep.members[1].member,
        MissingMemberKind::Method {
            call_kind: CallKind::Static,
            owner: "javax/lang/model/SourceVersion".to_owned(),
            name: "isIdentifier".to_owned(),
            descriptor: "(Ljava/lang/CharSequence;)Z".to_owned(),
        }
    );
    assert_eq!(source_version_dep.members[1].program_classes, 1);

    // Verify third-party MissingDep attribution: 1 direct checkcast + 1 static method call.
    assert_eq!(report.missing_dependencies.len(), 1);
    let missing_dep = &report.missing_dependencies[0];
    assert_eq!(missing_dep.class, "MissingDep");
    assert_eq!(missing_dep.program_classes, 2);
    assert_eq!(missing_dep.program_methods, 2);
    assert_eq!(missing_dep.direct_references, 1);
    assert_eq!(missing_dep.members.len(), 1);
    assert_eq!(
        missing_dep.members[0].member,
        MissingMemberKind::Method {
            call_kind: CallKind::Static,
            owner: "MissingDep".to_owned(),
            name: "formatValue".to_owned(),
            descriptor: "(I)Ljava/lang/String;".to_owned(),
        }
    );
    assert_eq!(missing_dep.referenced_by.len(), 2);
    assert_eq!(missing_dep.referenced_by[0].class, "CheckModeGaps");
    assert_eq!(
        missing_dep.referenced_by[0].method_name,
        "useMissingDepAndErr"
    );
    assert_eq!(missing_dep.referenced_by[0].line, Some(20));
    assert_eq!(
        missing_dep.referenced_by[1].class,
        "CheckModeGaps$Secondary"
    );
    assert_eq!(missing_dep.referenced_by[1].method_name, "castToMissing");
    assert_eq!(missing_dep.referenced_by[1].line, Some(26));

    // Verify a finding inside a class passed as jstdlib is isolated into `stdlib_issues` and
    // never pollutes program counts, ranked gaps, or missing class sections.
    let tmp = TempDir::new().expect("temp dir");
    let clean_prog_src = tmp.path().join("CleanProg.java");
    fs::write(
        &clean_prog_src,
        "public class CleanProg { public static int id(int x) { return x; } }\n",
    )
    .expect("write CleanProg.java");
    let (_prog_dir, prog_paths) = compile_java_sources(&[clean_prog_src], &[]);
    let clean_prog_bins: Vec<Vec<u8>> = prog_paths
        .iter()
        .map(|p| fs::read(p).expect("read CleanProg.class"))
        .collect();

    let bad_stdlib_src = tmp.path().join("FakeStdlibBug.java");
    fs::write(
        &bad_stdlib_src,
        "public class FakeStdlibBug { public static long bad() { return Character.getName(65).length(); } }\n",
    )
    .expect("write FakeStdlibBug.java");
    let (_std_dir, std_paths) = compile_java_sources(&[bad_stdlib_src], &[]);
    let mut stdlib_bins = stdlib_classes().to_vec();
    for p in &std_paths {
        stdlib_bins.push(fs::read(p).expect("read FakeStdlibBug.class"));
    }

    let stdlib_report = check_program_bytes_with_stdlib(&clean_prog_bins, &stdlib_bins)
        .expect("check mode must succeed");
    assert_eq!(stdlib_report.summary.program_findings, 0);
    assert_eq!(stdlib_report.summary.program_classes_clean, 1);
    assert_eq!(stdlib_report.summary.program_classes_total, 1);
    assert!(stdlib_report.ranked_gaps.is_empty());
    assert!(stdlib_report.missing_jdk_classes.is_empty());
    assert!(stdlib_report.missing_dependencies.is_empty());
    assert_eq!(stdlib_report.summary.stdlib_findings, 1);
    assert_eq!(stdlib_report.stdlib_issues.len(), 1);
    assert_eq!(stdlib_report.stdlib_issues[0].class, "FakeStdlibBug");
    assert_eq!(
        stdlib_report.stdlib_issues[0]
            .methods
            .iter()
            .find(|m| m.name == "bad")
            .unwrap()
            .findings[0]
            .kind,
        FindingKind::UnresolvedMethod {
            call_kind: CallKind::Static,
            owner: "java/lang/Character".to_owned(),
            name: "getName".to_owned(),
            descriptor: "(I)Ljava/lang/String;".to_owned(),
            missing_class: None,
        }
    );
}

/// Compiles a program that must be rejected before linking, and returns the error.
fn compile_error(tmp: &TempDir, binaries: &[Vec<u8>], entry_class: &str) -> CompilerError {
    let exe = tmp.path().join(format!("{entry_class}.bin"));
    let unused_runtime = tmp.path().join("no-runtime.a");
    brolgac::compile_program_to_executable(binaries, entry_class, &unused_runtime, &exe)
        .err()
        .unwrap_or_else(|| panic!("compiling {entry_class} must fail"))
}

#[test]
fn check_mode_matches_normal_compile_rejection_findings() {
    let tmp = TempDir::new().expect("temp dir");

    // 1. Frontend finding: normal compile and check mode produce the exact same Finding.
    let frontend_src = tmp.path().join("FrontendReject.java");
    fs::write(
        &frontend_src,
        "public class FrontendReject {\n    public static void main(String[] args) {\n        int y = Legacy.run(1);\n    }\n}\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("Legacy.java"),
        "public class Legacy { public static int run(int x) { return x; } }\n",
    )
    .unwrap();
    let (dir1, paths1) = compile_java_sources(&[frontend_src, tmp.path().join("Legacy.java")], &[]);
    fs::write(
        dir1.path().join("Legacy.class"),
        legacy_subroutine_class("Legacy"),
    )
    .unwrap();
    let bins1: Vec<Vec<u8>> = paths1.iter().map(|p| fs::read(p).unwrap()).collect();

    let check1 = check_program_bytes(&bins1).expect("check succeeds");
    let check_finding1 = all_program_findings(&check1)[0].clone();

    let err1 = compile_error(&tmp, &bins1, "FrontendReject");
    assert_eq!(
        err1.findings(),
        std::slice::from_ref(&check_finding1),
        "{err1}"
    );

    // The reachable check lifts the method when it reaches it, and lists it as partially analyzed.
    let reached1 =
        check_reachable_program_bytes_with_stdlib(&bins1, stdlib_classes(), "FrontendReject")
            .expect("check succeeds");
    assert_eq!(all_program_findings(&reached1), [&check_finding1]);
    let legacy = reached1
        .program_classes
        .iter()
        .find(|c| c.class == "Legacy")
        .expect("Legacy is reached");
    assert!(
        legacy
            .methods
            .iter()
            .any(|m| m.name == "run" && m.partially_analyzed),
        "{}",
        reached1.format_text()
    );

    // 2. Lowering finding: normal compile and check mode produce the exact same Finding.
    let lowering_src = tmp.path().join("LoweringReject.java");
    fs::write(
        &lowering_src,
        "public class LoweringReject {\n    public static void main(String[] args) {\n        long t = Character.getName(65).length();\n        System.out.println(t);\n    }\n}\n",
    )
    .unwrap();
    let (_dir2, paths2) = compile_java_sources(&[lowering_src], &[]);
    let bins2: Vec<Vec<u8>> = paths2.iter().map(|p| fs::read(p).unwrap()).collect();

    let check2 = check_program_bytes(&bins2).expect("check succeeds");
    let check_finding2 = all_program_findings(&check2)[0].clone();

    let err2 = compile_error(&tmp, &bins2, "LoweringReject");
    assert_eq!(err2.findings().first(), Some(&check_finding2), "{err2}");

    // 3. A method with the signature of a package-private method in another package overrides
    // nothing (JVMS §5.4.5). It gets its own vtable slot, so the program checks clean.
    let base_src = tmp.path().join("Base.java");
    fs::write(
        &base_src,
        "package lib;\npublic class Base {\n    int peek() { return 1; }\n    public int call() { return peek(); }\n}\n",
    )
    .unwrap();
    let derived_src = tmp.path().join("Derived.java");
    fs::write(
        &derived_src,
        "public class Derived extends lib.Base {\n    public int peek() { return 2; }\n    public static void main(String[] args) {\n        new Derived().call();\n    }\n}\n",
    )
    .unwrap();
    let (_dir3, paths3) = compile_java_sources(&[base_src, derived_src], &[]);
    let bins3: Vec<Vec<u8>> = paths3.iter().map(|p| fs::read(p).unwrap()).collect();

    let check3 = check_program_bytes(&bins3).expect("check succeeds");
    assert!(
        all_program_findings(&check3).is_empty(),
        "{}",
        check3.format_text()
    );
}

#[test]
fn check_mode_cli_text_and_json_layout() {
    let (workdir, _paths, _bins) = compile_check_gaps_without_missing_dep();
    let cli = env!("CARGO_BIN_EXE_brolgac");

    // 1. Human-readable text output via directory arguments + `--stdlib`.
    let text_out = Command::new(cli)
        .arg("--check")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg(workdir.path())
        .output()
        .expect("failed to invoke brolgac --check");
    assert!(
        text_out.status.success(),
        "CLI --check failed: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let text = String::from_utf8(text_out.stdout).expect("valid UTF-8 text output");
    assert!(text.contains("Program classes: 1/4 clean (3 with findings)"));
    assert!(text.contains("Program methods: 7/11 clean (4 with findings, 8 total findings)"));
    assert!(text.contains("Missing JDK classes: 1 unresolved class"));
    assert!(text.contains("Missing class-path dependencies: 1 unresolved class"));
    assert!(text.contains(
        "1. [Unsupported] UnresolvedMethod:LanguageModel — javax.lang.model.SourceVersion.isKeyword(CharSequence) (2 classes, 2 methods, 2 sites)"
    ));
    assert!(text.contains("javax.lang.model: missing. Planned: #444."));
    assert!(text.contains("\nMissing JDK classes:\n"));
    assert!(text.contains("\nMissing class-path dependencies:\n"));
    assert!(text.contains("[checking stopped at the first unsupported operation]"));

    // 2. Stable JSON output via `--format=json`, parsed directly with `serde_json`.
    let json_out = Command::new(cli)
        .arg("--check")
        .arg("--format=json")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg(workdir.path())
        .output()
        .expect("failed to invoke brolgac --check --format=json");
    assert!(
        json_out.status.success(),
        "CLI --check --format=json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_str = String::from_utf8(json_out.stdout).expect("valid UTF-8 JSON output");
    let data: serde_json::Value =
        serde_json::from_str(&json_str).expect("CLI JSON output must be valid JSON");

    let top_obj = data.as_object().expect("top-level JSON must be object");
    for key in [
        "schema_version",
        "scope",
        "summary",
        "ranked_gaps",
        "missing_jdk_classes",
        "missing_dependencies",
        "program_classes",
        "stdlib_issues",
    ] {
        assert!(top_obj.contains_key(key), "missing top-level key `{key}`");
    }
    assert_eq!(top_obj.len(), 8);
    assert_eq!(data["schema_version"], CHECK_JSON_SCHEMA_VERSION);

    let s = &data["summary"];
    assert_eq!(s["program_classes_clean"], 1);
    assert_eq!(s["program_classes_total"], 4);
    assert_eq!(s["program_methods_clean"], 7);
    assert_eq!(s["program_methods_total"], 11);
    assert_eq!(s["program_findings"], 8);
    assert_eq!(s["stdlib_findings"], 0);
    assert!(s["stdlib_classes_total"].as_u64().unwrap() > 0);
    assert_eq!(s["stdlib_classes_clean"], s["stdlib_classes_total"]);
    assert_eq!(s["missing_jdk_classes"], 1);
    assert_eq!(s["missing_dependencies"], 1);
    assert_eq!(data["stdlib_issues"], serde_json::json!([]));

    assert_eq!(
        data["ranked_gaps"][0],
        serde_json::json!({
            "category": "Unsupported",
            "cause": "LanguageModel",
            "feature_line": "javax.lang.model: missing. Planned: #444.",
            "gap": "planned",
            "kind": {
                "type": "UnresolvedMethod",
                "call_kind": "static",
                "owner": "javax/lang/model/SourceVersion",
                "name": "isKeyword",
                "descriptor": "(Ljava/lang/CharSequence;)Z",
                "missing_class": "javax/lang/model/SourceVersion"
            },
            "program_classes": 2,
            "program_methods": 2,
            "occurrences": 2
        })
    );

    assert_eq!(
        data["missing_jdk_classes"][0]["class"],
        "javax/lang/model/SourceVersion"
    );
    assert_eq!(
        data["missing_jdk_classes"][0]["members"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(data["missing_dependencies"][0]["class"], "MissingDep");
    assert_eq!(data["missing_dependencies"][0]["direct_references"], 1);
    assert_eq!(
        data["missing_dependencies"][0]["members"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let prog_classes = data["program_classes"].as_array().unwrap();
    let legacy_cls = prog_classes
        .iter()
        .find(|c| c["class"] == "LegacySubroutine")
        .expect("LegacySubroutine in program_classes");
    let run_method = &legacy_cls["methods"][0];
    assert_eq!(run_method["name"], "run");
    assert_eq!(run_method["partially_analyzed"], true);
    assert_eq!(
        run_method["findings"][0]["kind"],
        serde_json::json!({
            "type": "UnsupportedInstruction",
            "opcode": 0xa8,
            "mnemonic": "jsr"
        })
    );
    assert_eq!(run_method["findings"][0]["location"]["bytecode_offset"], 1);

    // Determinism check: running twice produces byte-identical JSON.
    let json_out2 = Command::new(cli)
        .arg("--check")
        .arg("--format=json")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg(workdir.path())
        .output()
        .expect("failed to invoke brolgac --check --format=json (second run)");
    assert_eq!(json_str.as_bytes(), json_out2.stdout.as_slice());
}

/// A check's JSON report and text list the same findings in the same order, with the same name and
/// place.
#[test]
fn check_json_and_text_list_the_same_findings() {
    let (workdir, _paths, _bins) = compile_check_gaps_without_missing_dep();
    let check = |format: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--check")
            .arg(format!("--format={format}"))
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg(workdir.path())
            .output()
            .expect("failed to invoke brolgac --check");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("UTF-8 output")
    };

    // Text: each named finding in the program section.
    let text = check("text");
    let (_, program) = text
        .split_once("\nPer-class findings (program):\n")
        .expect("a program section");
    let program = program.split("\n\n").next().expect("the section");
    let from_text: Vec<&str> = program
        .lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with("error["))
        .collect();

    let json: serde_json::Value = serde_json::from_str(&check("json")).expect("valid JSON");
    let mut from_json = Vec::new();
    let mut kinds = std::collections::BTreeSet::new();
    for class in json["program_classes"].as_array().expect("classes") {
        for method in class["methods"].as_array().expect("methods") {
            for f in method["findings"].as_array().expect("findings") {
                let location = &f["location"];
                assert_eq!(location["class"], class["class"]);
                assert_eq!(location["method_name"], method["name"]);
                assert_eq!(location["method_descriptor"], method["descriptor"]);
                let kind = f["kind"]["type"].as_str().expect("a kind");
                kinds.insert(kind.to_owned());
                let name = match f["cause"].as_str() {
                    Some(cause) => format!("{kind}:{cause}"),
                    None => kind.to_owned(),
                };
                let class = location["class"]
                    .as_str()
                    .expect("a class")
                    .replace('/', ".");
                let method = location["method_name"].as_str().expect("a method name");
                let line = match location["line"].as_u64() {
                    Some(line) => format!(", line {line}"),
                    None => String::new(),
                };
                from_json.push(format!("error[{name}]: {class}.{method}{line}: "));
            }
        }
    }
    assert!(kinds.len() >= 3, "the fixture has several kinds: {kinds:?}");
    assert_eq!(from_json.len(), from_text.len(), "{text}");
    for (line, expected) in from_text.iter().zip(&from_json) {
        assert!(
            line.starts_with(expected),
            "the text says `{line}`, the JSON `{expected}`"
        );
    }
}

#[test]
fn check_mode_clean_on_inline_array_alloc() {
    let fixture = workspace_root().join("tests/fixtures/InlineArrayAlloc.java");
    assert_sources_check_clean(&[fixture]);
}

#[test]
fn check_mode_clean_on_all_differential_fixtures() {
    let fixtures_dir = workspace_root().join("tests/fixtures");
    let mut fixture_files = Vec::new();
    collect_files_with_ext(&fixtures_dir, "java", &mut fixture_files);
    fixture_files.sort();
    assert!(!fixture_files.is_empty(), "expected differential fixtures");

    let staged_dir = fixtures_dir.join("staged");
    let packages_dir = fixtures_dir.join("packages");
    let resources_dir = fixtures_dir.join("resources");
    // The service fixture needs its class path's service files, which only the CLI reads;
    // `service_loader_matches_java_cp` covers it.
    let services_dir = fixtures_dir.join("services");
    // Likewise the `java.time` provider fixture; `time_providers_match_java_cp` checks it.
    let time_providers_dir = fixtures_dir.join("time-providers");
    // Likewise the detector fixture; `file_type_detectors_match_java_cp` checks it.
    let file_type_detectors_dir = fixtures_dir.join("file-type-detectors");
    // The bundle fixture needs its class path's properties files and generated bundle table;
    // `resource_bundles_match_java_cp` checks it.
    let bundles_dir = fixtures_dir.join("resourcebundle");
    let gaps_dir = fixtures_dir.join("gaps");
    // Fixtures under `library/` are classes of the library's packages, which their own tests
    // compile into java.base.
    let library_dir = fixtures_dir.join("library");
    // Fixtures under `findings/` stop at a finding on purpose; their own tests assert it.
    let findings_dir = fixtures_dir.join("findings");
    // Task fixtures compile with `lib/Tasks` and against the JVM's `TestHooks`, whose class the
    // library's replaces.
    let tasks_dir = fixtures_dir.join("tasks");
    // So do the fixtures under `httpserver/`, which call one of the hooks.
    let httpserver_dir = fixtures_dir.join("httpserver");
    let task_sources = [
        tasks_dir.join("lib/Tasks.java"),
        tasks_dir.join("jvm/brolga/internal/TestHooks.java"),
    ];
    let check_fixture = |fixture: &Path| {
        let task = fixture.starts_with(&tasks_dir) || fixture.starts_with(&httpserver_dir);
        let mut sources = vec![fixture.to_path_buf()];
        if task {
            sources.extend(task_sources.iter().cloned());
        }
        let (workdir, mut class_paths) = compile_java_sources(&sources, &[]);
        if task {
            class_paths.retain(|p| !p.starts_with(workdir.path().join("brolga/internal")));
        }
        let binaries: Vec<Vec<u8>> = class_paths
            .iter()
            .map(|p| fs::read(p).expect("failed to read .class"))
            .collect();
        let what = fixture.display().to_string();
        let entry = fixture.file_stem().and_then(|s| s.to_str()).expect("stem");
        let calls_back = !cfg!(target_arch = "x86_64")
            && fs::read_to_string(fixture)
                .expect("a fixture's source")
                .contains("upcallStub");
        // Fixtures under `gaps/` have gaps only in code that cannot execute.
        if !fixture.starts_with(&gaps_dir) {
            let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
                .expect("check mode must not fail with hard error");
            if calls_back {
                assert_only_refused(&whole, &what, is_callback_refusal);
            } else {
                assert_report_clean(&whole, &what);
            }
        }
        // With `--why`, reachability records its edges and asserts that every item it reached
        // has a recorded path from the root, so an edge added without recording fails here.
        let reachable =
            check_reachable_program_why_with_stdlib(&binaries, stdlib_classes(), entry, entry)
                .expect("reachable check must not fail with hard error");
        let what_reached = format!("{what} (reachable)");
        if calls_back {
            assert_only_refused(&reachable, &what_reached, is_callback_refusal);
        } else {
            assert_report_clean(&reachable, &what_reached);
        }
        assert!(
            matches!(reachable.why, Some(brolgac::why::WhyAnswer::Reached { .. })),
            "{what}: the entry class is reached: {:?}",
            reachable.why
        );
    };

    let mut jobs: Vec<Box<dyn Fn() + Sync + '_>> = fixture_files
        .iter()
        .filter(|f| {
            !f.starts_with(&staged_dir)
                && !f.starts_with(&packages_dir)
                && !f.starts_with(&resources_dir)
                && !f.starts_with(&services_dir)
                && !f.starts_with(&time_providers_dir)
                && !f.starts_with(&file_type_detectors_dir)
                && !f.starts_with(&bundles_dir)
                && !f.starts_with(&findings_dir)
                && !f.starts_with(&library_dir)
                && (!f.starts_with(&tasks_dir) || f.parent() == Some(tasks_dir.as_path()))
        })
        .map(|f| Box::new(move || check_fixture(f)) as Box<dyn Fn() + Sync>)
        .collect();
    for name in [
        "AccessStillAllowed",
        "ChangedMembers",
        "FieldLookupOrder",
        "SlotSelection",
    ] {
        jobs.push(Box::new(move || assert_staged_fixture_check_clean(name)));
    }
    // Each folder under `packages/` is one program whose classes span several packages.
    for entry in fs::read_dir(&packages_dir).expect("tests/fixtures/packages") {
        let mut sources = Vec::new();
        collect_files_with_ext(&entry.expect("fixture folder").path(), "java", &mut sources);
        sources.sort();
        jobs.push(Box::new(move || assert_sources_check_clean(&sources)));
    }
    let mut resource_sources = Vec::new();
    collect_files_with_ext(&resources_dir, "java", &mut resource_sources);
    jobs.push(Box::new(move || {
        assert_sources_check_clean(&resource_sources)
    }));
    run_in_parallel(&jobs);
}

/// Runs every job, several at a time, and panics after all have finished if any panicked.
fn run_in_parallel(jobs: &[Box<dyn Fn() + Sync + '_>]) {
    const WORKERS: usize = 8;
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..WORKERS.min(jobs.len()) {
            scope.spawn(|| {
                while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    // A job's panic has printed its message. The worker goes on, so that one run
                    // shows every failure.
                    if catch_unwind(AssertUnwindSafe(job)).is_err() {
                        failed.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let failed = failed.into_inner();
    assert_eq!(failed, 0, "{failed} of {} jobs failed", jobs.len());
}

/// Compiles the `java.base` sources under `root`, which change classes of the JDK. Returns the
/// folder of class files and the `--patch-module` value that puts them in the module.
fn compile_patch(root: &Path) -> (TempDir, String) {
    let patch = TempDir::new().expect("failed to create temp dir");
    let mut sources = Vec::new();
    collect_files_with_ext(root, "java", &mut sources);
    sources.sort();
    let javac = javac_command()
        .arg("--patch-module")
        .arg(format!("java.base={}", root.display()))
        .arg("-d")
        .arg(patch.path())
        .args(&sources)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(
        javac.status.success(),
        "{}",
        String::from_utf8_lossy(&javac.stderr)
    );
    let module = format!("java.base={}", patch.path().display());
    (patch, module)
}

fn read_classes(paths: &[PathBuf]) -> Vec<Vec<u8>> {
    paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect()
}

/// A program of `tests/fixtures/findings/` or `gaps/`, built as the test that names it does.
struct FindingProgram {
    what: String,
    entry: String,
    classes: Vec<Vec<u8>>,
}

/// The programs that one file or folder of `tests/fixtures/findings/` or `gaps/` holds.
fn finding_programs(path: &Path) -> Vec<FindingProgram> {
    let findings_dir = workspace_root().join("tests/fixtures/findings");
    let name = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .expect("a fixture has a UTF-8 name");
    let program = |what: String, entry: &str, classes| FindingProgram {
        what,
        entry: entry.to_owned(),
        classes,
    };
    let staged = |root: &Path, entry: &str| {
        let (_dir, paths) = compile_staged(root);
        let mut classes = read_classes(&paths);
        if entry == "ChangedAccess" {
            for (path, class) in paths.iter().zip(&mut classes) {
                if path
                    .file_name()
                    .is_some_and(|file| file == "Nest$Open.class")
                {
                    *class = without_public_flag(class);
                }
            }
        }
        program(root.display().to_string(), entry, classes)
    };
    let patched = |library: &str| {
        let (_patch, module) = compile_patch(&findings_dir.join(library));
        let (_dir, paths) =
            compile_java_sources(&[path.to_path_buf()], &["--patch-module", &module]);
        program(path.display().to_string(), name, read_classes(&paths))
    };
    match name {
        // The libraries that other fixtures compile against.
        "changed-library" | "patched-jdk" => Vec::new(),
        "ChangedAccess" | "ChangedSupertypes" | "VersionSkew" => vec![staged(path, name)],
        "ChangedKinds" | "ChangedVisibility" | "NestHostFailure" => vec![staged(path, "b/Main")],
        "ChangedLibraryMembers" => vec![patched("changed-library")],
        "NewAbstractLibraryClass" | "NewAbstractLibraryClassRef" => vec![patched("patched-jdk")],
        "staged" => [
            ("ConstructorRefToInterface", "Ref8"),
            ("LibraryDefault", "C3"),
            ("MarkerInterface", "D9"),
            ("ObjectFinalize", "D10"),
        ]
        .map(|(folder, entry)| staged(&path.join(folder), entry))
        .into(),
        "GlueNames" => [
            "Array",
            "Call",
            "DeclaredType",
            "Field",
            "MethodReference",
            "StaticCall",
            "Superclass",
        ]
        .map(|case| {
            let (_dir, classes) = glue_names_program(case);
            program(format!("GlueNames/{case}"), "Main", classes)
        })
        .into(),
        _ => {
            assert!(
                path.extension()
                    .is_some_and(|extension| extension == "java"),
                "{}: say in `finding_programs` how this folder is built",
                path.display()
            );
            let (_dir, paths) = compile_java_sources(&[path.to_path_buf()], &[]);
            // A class whose name starts with `Gone` is compiled against and then left out.
            let kept: Vec<PathBuf> = paths
                .into_iter()
                .filter(|p| {
                    let file = p.file_name().and_then(|f| f.to_str()).expect("file name");
                    !file.starts_with("Gone")
                })
                .collect();
            vec![program(
                path.display().to_string(),
                name,
                read_classes(&kept),
            )]
        }
    }
}

/// Asserts that the default build, `--opt-java=off`, `--run` and the reachable check name the
/// same findings of `program`, in the same order.
fn assert_builds_name_what_the_check_lists(program: &FindingProgram) {
    let FindingProgram {
        what,
        entry,
        classes,
    } = program;
    let listed: Vec<Finding> =
        match check_reachable_program_bytes_with_stdlib(classes, stdlib_classes(), entry) {
            Ok(report) => report
                .stdlib_issues
                .iter()
                .chain(&report.program_classes)
                .flat_map(|class| &class.methods)
                .flat_map(|method| method.findings.clone())
                .collect(),
            Err(error) => {
                assert!(error.finding().is_some(), "{what}: {error}");
                error.findings().to_vec()
            }
        };
    let program = with_stdlib(classes);
    let out = TempDir::new().expect("temp dir");
    // With no runtime to link, a build that finds nothing stops at the link.
    let no_runtime = out.path().join("no-runtime.a");
    for (build, config) in [
        ("default", brolgac::OptConfig::all_enabled()),
        ("--opt-java=off", brolgac::OptConfig::disabled()),
    ] {
        let error = brolgac::compile_program_to_executable_with_opts(
            &program,
            entry,
            &no_runtime,
            &out.path().join("program"),
            config,
        )
        .expect_err("there is no runtime to link");
        if listed.is_empty() {
            assert!(
                matches!(error, CompilerError::Linker(_)),
                "{what}, {build}: the check is clean, and the build stops with {error}"
            );
        } else {
            assert_eq!(error.findings(), listed, "{what}, {build}");
        }
    }
    // A JIT run of a program with no findings would run it.
    if !listed.is_empty() {
        let error =
            brolgac::run_program_jit_with_opts(&program, entry, brolgac::OptConfig::all_enabled())
                .expect_err("the program has findings");
        assert_eq!(error.findings(), listed, "{what}, --run");
    }
}

#[test]
fn builds_name_the_findings_the_reachable_check_lists() {
    let mut paths = Vec::new();
    for folder in ["findings", "gaps"] {
        let root = workspace_root().join("tests/fixtures").join(folder);
        for entry in fs::read_dir(root).expect("a fixture folder") {
            paths.push(entry.expect("fixture").path());
        }
    }
    paths.sort();
    let jobs: Vec<Box<dyn Fn() + Sync + '_>> = paths
        .iter()
        .map(|path| {
            Box::new(move || {
                for program in finding_programs(path) {
                    assert_builds_name_what_the_check_lists(&program);
                }
            }) as Box<dyn Fn() + Sync>
        })
        .collect();
    run_in_parallel(&jobs);
}

/// A build prints every finding and not only the first, as text and in the JSON report.
#[test]
fn a_build_reports_every_finding() {
    let src = TempDir::new().expect("temp dir");
    let source = src.path().join("TwoGaps.java");
    fs::write(
        &source,
        "public class TwoGaps {\n    static void first() {\n        \
         System.out.println(TwoGaps.class.getDeclaredMethods().length);\n    }\n    \
         static void second() throws Exception {\n        \
         System.out.println(TwoGaps.class.getDeclaredFields().length);\n    }\n    \
         public static void main(String[] args) throws Exception {\n        second();\n        \
         first();\n    }\n}\n",
    )
    .expect("write source");
    let (workdir, _) = compile_java_sources(&[source], &[]);
    let build = |format: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(workdir.path())
            .args(["--no-project", "-o", "out", "--runtime", "no-runtime.a"])
            .args(["--stdlib".as_ref(), stdlib_classes_dir().as_os_str()])
            .args(["-cp", ".", "--main", "TwoGaps", format])
            .output()
            .expect("run brolgac");
        assert!(!output.status.success(), "{output:?}");
        output
    };

    let text = String::from_utf8(build("--format=text").stderr).expect("UTF-8 output");
    let first = text.find("getDeclaredMethods").expect("first's finding");
    let second = text.find("getDeclaredFields").expect("second's finding");
    assert!(first < second, "the methods are listed by name: {text}");

    let json: serde_json::Value =
        serde_json::from_slice(&build("--format=json").stdout).expect("a JSON report");
    let methods: Vec<&str> = json["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .map(|finding| {
            finding["location"]["method_name"]
                .as_str()
                .expect("a method")
        })
        .collect();
    assert_eq!(methods, ["first", "second"], "{json}");
}

/// A class passed with `--stdlib` is listed with the library's issues, also when its name is
/// outside the library's and the JDK's packages. A build lists it there as the check does.
#[test]
fn builds_list_a_passed_library_class_where_the_check_does() {
    let src = TempDir::new().expect("temp dir");
    fs::create_dir(src.path().join("zlib")).expect("package folder");
    // The program's class sorts first by name, and the library's is listed first.
    let sources = [
        (
            "Alpha.java",
            "public class Alpha { public static void main(String[] args) { System.out.println(\
             Alpha.class.getDeclaredMethods().length + zlib.Helper.fields()); } }",
        ),
        (
            "zlib/Helper.java",
            "package zlib; public class Helper { public static int fields() { \
             return Helper.class.getDeclaredFields().length; } }",
        ),
    ]
    .map(|(file, text)| {
        let path = src.path().join(file);
        fs::write(&path, text).expect("write source");
        path
    });
    let (workdir, _) = compile_java_sources(&sources, &[]);
    let [app, library] = ["app", "library"].map(|folder| workdir.path().join(folder));
    fs::create_dir(&app).expect("program folder");
    fs::create_dir_all(library.join("zlib")).expect("library folder");
    fs::rename(workdir.path().join("Alpha.class"), app.join("Alpha.class")).expect("move");
    let helper = library.join("zlib/Helper.class");
    fs::rename(workdir.path().join("zlib/Helper.class"), &helper).expect("move");
    brolga_frontend::index::write_index(&library, &[helper]).expect("index the library");

    let brolgac = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(workdir.path())
            .args(["--no-project", "--runtime", "no-runtime.a"])
            .args(["--stdlib".as_ref(), stdlib_classes_dir().as_os_str()])
            .args(["--stdlib", "library", "-cp", "app", "--main", "Alpha"])
            .args(args)
            .output()
            .expect("run brolgac");
        assert!(!output.status.success(), "{args:?}: {output:?}");
        output
    };
    let json = |args: &[&str]| -> serde_json::Value {
        let output = brolgac(&[args, &["--format=json"]].concat());
        serde_json::from_slice(&output.stdout).expect("a JSON report")
    };
    let expected = ["zlib/Helper", "Alpha"];

    let report = json(&["--check"]);
    let listed: Vec<&str> = ["stdlib_issues", "program_classes"]
        .iter()
        .flat_map(|group| report[group].as_array().expect("classes"))
        .filter(|class| {
            class["methods"]
                .as_array()
                .expect("methods")
                .iter()
                .any(|method| !method["findings"].as_array().expect("findings").is_empty())
        })
        .map(|class| class["class"].as_str().expect("a name"))
        .collect();
    assert_eq!(listed, expected, "{report}");

    for build in ["--opt-java=on", "--opt-java=off"] {
        let report = json(&["-o", "out", build]);
        let named: Vec<&str> = report["findings"]
            .as_array()
            .expect("findings")
            .iter()
            .map(|finding| finding["location"]["class"].as_str().expect("a class"))
            .collect();
        assert_eq!(named, expected, "{build}: {report}");
    }

    let run = String::from_utf8(brolgac(&["--run"]).stderr).expect("UTF-8 output");
    let library_gap = run.find("getDeclaredFields").expect("the library's gap");
    let program_gap = run.find("getDeclaredMethods").expect("the program's gap");
    assert!(library_gap < program_gap, "{run}");
}

#[test]
fn class_file_redefining_a_builtin_is_a_finding() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let lang = src_dir.path().join("java").join("lang");
    fs::create_dir_all(&lang).expect("failed to create java/lang");
    let source = lang.join("ArithmeticException.java");
    fs::write(
        &source,
        "package java.lang;\npublic class ArithmeticException extends RuntimeException {}\n",
    )
    .expect("failed to write source");
    let patch = format!("java.base={}", src_dir.path().display());
    let (_workdir, class_paths) = compile_java_sources(&[source], &["--patch-module", &patch]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    let err = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect_err("a class file must not replace a compiler built-in");
    assert!(
        err.to_string()
            .contains("redefines java/lang/ArithmeticException"),
        "unexpected error: {err}"
    );
}

#[test]
fn class_path_classes_in_reserved_packages_are_refused() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let sources = [
        (
            "java/foo/A.java",
            "package java.foo;\npublic class A { public static int f() { return 1; } }\n",
        ),
        (
            "brolga/internal/C.java",
            "package brolga.internal;\npublic class C { public static int f() { return 2; } }\n",
        ),
        (
            "javax/foo/B.java",
            "package javax.foo;\npublic class B { public static int f() { return 3; } }\n",
        ),
        (
            "brolga/User.java",
            "package brolga;\npublic class User { public static int f() { return 4; } }\n",
        ),
        (
            concat!("jdk/internal/", "brolga/Old.java"),
            concat!("package jdk.internal.", "brolga;\npublic class Old {}\n"),
        ),
        (
            "app/Main.java",
            "package app;\npublic class Main {\n    public static void main(String[] a) {\n        \
             System.out.println(javax.foo.B.f());\n    }\n}\n",
        ),
    ];
    let mut paths = Vec::new();
    for (rel, text) in sources {
        let path = src_dir.path().join(rel);
        fs::create_dir_all(path.parent().unwrap()).expect("failed to create package folder");
        fs::write(&path, text).expect("failed to write source");
        paths.push(path);
    }
    let (workdir, _class_paths) = compile_java_sources(&paths, &[]);
    let check = |main: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--check")
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(workdir.path())
            .args(main)
            .output()
            .expect("failed to invoke brolgac --check")
    };
    // The program needs neither class, so the check of what it reaches is clean.
    let needed = check(&["--main", "app.Main"]);
    assert!(
        needed.status.success(),
        "{}",
        String::from_utf8_lossy(&needed.stderr)
    );
    let out = check(&[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "reserved classes must be refused: {stderr}"
    );
    for class in ["java/foo/A", "brolga/internal/C"] {
        assert!(
            stderr.contains(&format!(
                "error[ReservedPackage]: {}: the class path defines {class} in a package reserved",
                class.replace('/', ".")
            )),
            "{class} must be named: {stderr}"
        );
    }
    assert!(
        !stderr.contains("javax/foo/B"),
        "the JVM accepts javax.* from the class path: {stderr}"
    );
    for class in ["brolga/User", concat!("jdk/internal/", "brolga/Old")] {
        assert!(
            !stderr.contains(class),
            "{class} must stay available: {stderr}"
        );
    }
}

/// The program `tests/fixtures/findings/GlueNames/<case>/Main.java`, written against the stub in
/// `stubs/` as a program written against this library's own class would be. Returns the folder
/// that holds the program's class files, which has no copy of the stub, and the class files.
fn glue_names_program(case: &str) -> (TempDir, Vec<Vec<u8>>) {
    let root = workspace_root().join("tests/fixtures/findings/GlueNames");
    let stubs = TempDir::new().expect("failed to create temp dir");
    let program = TempDir::new().expect("failed to create temp dir");
    for (classpath, out, source) in [
        (
            stubs.path(),
            stubs.path(),
            root.join("stubs/brolga/internal/WaitQueue.java"),
        ),
        (
            stubs.path(),
            program.path(),
            root.join(case).join("Main.java"),
        ),
    ] {
        let javac = javac_command()
            .arg("-cp")
            .arg(classpath)
            .arg("-d")
            .arg(out)
            .arg(&source)
            .cached_output()
            .expect("failed to invoke javac");
        assert!(
            javac.status.success(),
            "javac failed for {}: {}",
            source.display(),
            String::from_utf8_lossy(&javac.stderr)
        );
    }
    let mut class_paths = Vec::new();
    collect_files_with_ext(program.path(), "class", &mut class_paths);
    class_paths.sort();
    let binaries = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    (program, binaries)
}

/// A program class that names a class of the glue package is a finding in check mode and in a
/// compile, at the class, whichever way the class file refers to it. Six of the seven forms
/// stop on a JVM with `NoClassDefFoundError`, because the class is not there. A parameter type
/// that nothing calls does not stop a JVM, and is a finding all the same.
#[test]
fn a_program_class_naming_the_glue_package_is_a_finding() {
    for (case, jvm_fails) in [
        ("Call", true),
        ("StaticCall", true),
        ("Field", true),
        ("Array", true),
        ("Superclass", true),
        ("MethodReference", true),
        ("DeclaredType", false),
    ] {
        let (dir, program) = glue_names_program(case);
        let java = oracle::java()
            .arg("-cp")
            .arg(dir.path())
            .arg("Main")
            .output()
            .expect("failed to run java");
        let stderr = String::from_utf8_lossy(&java.stderr);
        assert_eq!(java.status.success(), !jvm_fails, "{case}: {stderr}");
        if jvm_fails {
            assert!(stderr.contains("NoClassDefFoundError"), "{case}: {stderr}");
        }
        assert_class_refused(
            &program,
            "Main",
            &FindingKind::ReservedPackageReference {
                class: "Main".to_owned(),
                target: "brolga/internal/WaitQueue".to_owned(),
            },
        );
    }
}

/// Names that resemble the glue package, in a string, a descriptor held as text and a program that
/// calls the library classes which use the package themselves, are not references to it.
#[test]
fn names_that_only_resemble_the_glue_package_are_not_findings() {
    assert_sources_check_clean(&[
        workspace_root().join("tests/fixtures/findings/GlueNameLookalikes.java")
    ]);
}

#[test]
fn class_file_redefining_the_stdlib_string_is_a_finding() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let lang = src_dir.path().join("java").join("lang");
    fs::create_dir_all(&lang).expect("failed to create java/lang");
    let source = lang.join("String.java");
    fs::write(
        &source,
        "package java.lang;\npublic final class String {\n    private int extra;\n}\n",
    )
    .expect("failed to write source");
    let patch = format!("java.base={}", src_dir.path().display());
    let (_workdir, class_paths) = compile_java_sources(&[source], &["--patch-module", &patch]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    let err = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect_err("a class file must not replace the standard library's String");
    assert!(
        err.to_string()
            .contains("two class files define java/lang/String"),
        "unexpected error: {err}"
    );
}

#[test]
fn compiling_without_a_standard_library_names_the_missing_class() {
    let src_dir = TempDir::new().expect("temp source dir");
    let source = src_dir.path().join("Sum.java");
    fs::write(
        &source,
        "public class Sum { public static void main(String[] args) { int sum = 1 + 2; } }",
    )
    .expect("write Sum.java");
    let (workdir, classes) = compile_java_sources(&[source], &[]);
    let empty = workdir.path().join("empty");
    fs::create_dir(&empty).expect("empty input dir");
    let empty = empty.to_str().expect("UTF-8 path");
    let cli = env!("CARGO_BIN_EXE_brolgac");
    let class = classes[0].to_str().expect("UTF-8 class path");
    let class_dir = workdir.path().to_str().expect("UTF-8 class directory");

    // A `--stdlib` folder is read through its index, so a folder without one is refused before
    // any class is looked up, with a message that says how to make one.
    let no_index = format!("{empty} has no library index");
    let cases: [(&[&str], &[&str]); 4] = [
        (
            &[class],
            &[
                "standard library class java/lang/String is missing",
                "--stdlib <dir>",
            ],
        ),
        (
            &[class, "--main", "Sum"],
            &[
                "standard library class java/lang/String is missing",
                "--stdlib <dir>",
            ],
        ),
        (
            &[class, "-cp", empty, "--main", "Sum"],
            &[
                "standard library class java/lang/String is missing",
                "--stdlib <dir>",
            ],
        ),
        (
            &["-cp", class_dir, "--main", "Sum", "--stdlib", empty],
            &[&no_index, "build one with --build-stdlib"],
        ),
    ];
    for (input, expected) in cases {
        for mode in [&["-o", "out"][..], &["--run"][..], &["--check"][..]] {
            // Check mode reads `--stdlib` folders through the index as well.
            if mode == ["--check"] && !input.contains(&"--stdlib") {
                continue;
            }
            let out = Command::new(cli)
                .current_dir(workdir.path())
                .arg("--no-project")
                .args(input)
                .args(mode)
                .output()
                .expect("run brolgac");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(1), "{input:?} {mode:?}: {stderr}");
            assert!(
                expected.iter().all(|text| stderr.contains(text)),
                "{input:?} {mode:?}: {stderr}"
            );
        }
    }
    assert!(!workdir.path().join("out").exists());
}

/// The mistakes a first user makes fail with a message that says what to do instead.
#[test]
fn first_mistakes_say_what_to_do() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let sources = [
        (
            "Greets",
            "public class Greets { public static void main(String[] args) { System.out.println(1); } }",
        ),
        (
            "Connects",
            "public class Connects { public static void main(String[] args) throws Exception { \
             new java.net.DatagramSocket().close(); } }",
        ),
    ]
    .map(|(name, text)| {
        let path = src_dir.path().join(format!("{name}.java"));
        fs::write(&path, text).expect("write source");
        path
    });
    let (workdir, _) = compile_java_sources(&sources, &[]);
    let classes = workdir.path().to_str().expect("UTF-8 class directory");
    let stdlib = stdlib_classes_dir().to_str().expect("UTF-8 library path");
    let empty = workdir.path().join("empty");
    fs::create_dir(&empty).expect("empty input dir");
    let empty = empty.to_str().expect("UTF-8 path");
    let build = |input: &[&str], path: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brolgac"));
        command
            .current_dir(workdir.path())
            .args(["--no-project", "-o", "out", "--runtime", "no-runtime.a"])
            .args(input);
        if let Some(path) = path {
            command.env("PATH", path);
        }
        let out = command.output().expect("run brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{input:?}: {stderr}");
        stderr
    };
    let with_library =
        |main: &str| build(&["--stdlib", stdlib, "-cp", classes, "--main", main], None);

    let cases = [
        (
            build(&["Greets.java"], None),
            "Greets.java is Java source, and brolgac compiles class files",
        ),
        (
            build(&["-cp", classes, "--main", "Greets.class"], None),
            "not the file name Greets.class",
        ),
        (
            build(
                &["--stdlib", stdlib, "-cp", empty, "--main", "Greets"],
                None,
            ),
            "no class files to compile",
        ),
        (
            with_library("greets"),
            "no class `greets` on the class path",
        ),
        (
            with_library("Connects"),
            "--check in place of -o lists everything",
        ),
        (
            build(&["Greets.class", "--main", "Greets"], None),
            "pass their folder with -cp instead",
        ),
        (
            build(
                &["--stdlib", stdlib, "-cp", classes, "--main", "Greets"],
                Some(empty),
            ),
            "cannot run the C compiler `cc`",
        ),
    ];
    for (stderr, expected) in cases {
        assert!(
            stderr.contains(expected),
            "expected {expected:?} in: {stderr}"
        );
    }
}

/// A class path file the compiler cannot read is named with the I/O error, both when a build
/// embeds it as a resource and when `--check` reads it as a service file.
#[test]
fn an_unreadable_class_path_file_is_named_with_its_error() {
    let src_dir = TempDir::new().expect("temp source dir");
    let source = src_dir.path().join("Reads.java");
    fs::write(
        &source,
        "public class Reads { public static void main(String[] args) { \
         System.out.println(Reads.class.getResourceAsStream(\"/data.txt\")); } }",
    )
    .expect("write Reads.java");
    let (workdir, _) = compile_java_sources(&[source], &[]);
    let unreadable = |name: &str| {
        let path = workdir.path().join(name);
        fs::create_dir_all(path.parent().expect("a parent")).expect("resource folder");
        fs::write(&path, "x").expect("write resource");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).expect("remove permissions");
        assert!(
            fs::File::open(&path).is_err(),
            "this test needs a user that file permissions apply to, so not root"
        );
        path
    };
    let fails_naming = |mode: &[&str], file: &Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(workdir.path())
            .args(["--no-project", "--main", "Reads", "--stdlib"])
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(workdir.path())
            .args(mode)
            .output()
            .expect("run brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{mode:?}: {stderr}");
        let expected = format!(
            "cannot read {} on the class path: Permission denied",
            file.display()
        );
        assert!(
            stderr.contains(&expected),
            "expected {expected:?} in: {stderr}"
        );
        assert!(
            !stderr.contains("codegen") && !stderr.contains("Cranelift"),
            "{stderr}"
        );
    };

    let resource = unreadable("data.txt");
    fails_naming(&["-o", "out", "--runtime", "no-runtime.a"], &resource);
    let service = unreadable("META-INF/services/java.time.chrono.Chronology");
    fails_naming(&["--check"], &service);
}

/// A class the JDK launcher refuses to start fails to build, and so does `--check --main`. The
/// message says what a launchable `main` needs.
#[test]
fn a_class_with_no_launchable_main_says_why() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Unlaunchable.java");
    fs::write(
        &source,
        r#"class NoMain {}
class PrivateMain { private static void main(String[] args) {} }
class ReturnsInt { static int main(String[] args) { return 0; } }
abstract class Abstract { void main() {} }
interface DefaultOnly { default void main() {} }
class PrivateConstructor { private PrivateConstructor() {} void main() {} }
class NeedsArgument { NeedsArgument(int n) {} void main() {} }
class Outer { class Member { void main() {} } }
class NoFallback { private NoFallback() {} void main(String[] args) {} static void main() {} }
"#,
    )
    .expect("failed to write source");
    let (workdir, _) = compile_java_sources(&[source], &[]);
    let no_main = "has no `main` to launch";
    let is_abstract = "is abstract, so its `main` has no object to run on";
    let no_constructor = "has no non-private constructor without parameters";
    for (class, name, expected) in [
        ("NoMain", "NoMain", no_main),
        ("PrivateMain", "PrivateMain", no_main),
        ("ReturnsInt", "ReturnsInt", no_main),
        ("Abstract", "Abstract", is_abstract),
        ("DefaultOnly", "DefaultOnly", is_abstract),
        ("PrivateConstructor", "PrivateConstructor", no_constructor),
        ("NeedsArgument", "NeedsArgument", no_constructor),
        ("Outer$Member", "Outer$Member", no_constructor),
        ("NoFallback", "NoFallback", no_constructor),
    ] {
        let binary = workdir.path().join("out");
        let check_mode = vec![std::ffi::OsStr::new("--check")];
        let build_mode = vec![std::ffi::OsStr::new("-o"), binary.as_os_str()];
        for mode in [check_mode, build_mode] {
            let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
                .arg("--no-project")
                .args(&mode)
                .arg("--stdlib")
                .arg(stdlib_classes_dir())
                .arg(workdir.path())
                .arg("--main")
                .arg(class)
                .output()
                .expect("failed to invoke brolgac");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{class} {mode:?} must fail");
            assert!(
                stderr.contains(&format!("class `{name}` {expected}")),
                "{class} {mode:?}: {stderr}"
            );
        }
        assert!(!workdir.path().join("out").exists());
    }
}

/// Launching a class whose supertype is missing names that supertype, in a build and in a
/// check, wherever the `main` it would run is declared.
#[test]
fn launching_a_class_with_a_missing_supertype_names_it() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Missing.java");
    fs::write(
        &source,
        r#"class Gone {}
class GoneWithMain { void main() {} }
interface GoneFace {}
class Fine { void main() {} }
class InstanceMain extends Gone { void main() {} }
class StaticMain extends Gone { static void main() {} }
class Inherits extends GoneWithMain {}
class InheritsFromFine extends Fine implements GoneFace {}
"#,
    )
    .expect("failed to write source");
    let (workdir, _) = compile_java_sources(&[source], &[]);
    for gone in ["Gone.class", "GoneWithMain.class", "GoneFace.class"] {
        fs::remove_file(workdir.path().join(gone)).expect("failed to remove a class");
    }
    for (class, missing) in [
        ("InstanceMain", "Gone"),
        ("StaticMain", "Gone"),
        ("Inherits", "GoneWithMain"),
        ("InheritsFromFine", "GoneFace"),
    ] {
        let binary = workdir.path().join("out");
        let check_mode = vec![std::ffi::OsStr::new("--check")];
        let build_mode = vec![std::ffi::OsStr::new("-o"), binary.as_os_str()];
        for mode in [check_mode, build_mode] {
            let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
                .arg("--no-project")
                .args(&mode)
                .arg("--stdlib")
                .arg(stdlib_classes_dir())
                .arg(workdir.path())
                .arg("--main")
                .arg(class)
                .output()
                .expect("failed to invoke brolgac");
            let said = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                said.contains(&format!("missing class {missing}, the super"))
                    && !said.contains("panicked"),
                "{class} {mode:?}: {said}"
            );
        }
        assert!(!binary.exists());
    }
}

/// A class compiled with `--enable-preview` is refused by `--check` and by a build, which name
/// the class and its version. Primitive types in patterns are a preview feature in Java 25
/// (JEP 507), so javac marks this class preview.
#[test]
fn a_preview_class_file_is_refused() {
    // Explanation example: `javac --enable-preview --release 25 Preview.java` produces a preview class file when the source uses a Java 25 preview feature.
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Preview.java");
    fs::write(
        &source,
        "public class Preview {\n    static String kind(int i) {\n        return switch (i) {\n            \
         case byte b -> \"byte\";\n            case int j -> \"int\";\n        };\n    }\n\n    \
         public static void main(String[] args) {\n        System.out.println(kind(5));\n    }\n}\n",
    )
    .expect("failed to write source");
    let (workdir, class_paths) =
        compile_java_sources(&[source], &["--release", "25", "--enable-preview"]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();

    let expected = FindingKind::PreviewClassFile {
        class: "Preview".into(),
        major: 69,
        minor: 0xFFFF,
    };
    let refusal = |err: CompilerError| match err {
        CompilerError::Frontend(FrontendError::Unsupported(finding)) => finding.kind,
        other => panic!("expected a finding, got {other}"),
    };
    let check = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect_err("--check must refuse a preview class file");
    assert_eq!(refusal(check), expected);
    let reachable =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "Preview")
            .expect_err("--check --main must refuse a preview class file");
    assert_eq!(refusal(reachable), expected);
    let tmp = TempDir::new().expect("failed to create temp dir");
    assert_eq!(refusal(compile_error(&tmp, &binaries, "Preview")), expected);

    let message = "Preview is class file version 69.65535, compiled with --enable-preview";
    let binary = tmp.path().join("preview");
    let check_mode = vec![std::ffi::OsStr::new("--check")];
    let build_mode = vec![std::ffi::OsStr::new("-o"), binary.as_os_str()];
    let run_mode = vec![std::ffi::OsStr::new("--run")];
    for mode in [check_mode, build_mode, run_mode] {
        let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--no-project")
            .args(&mode)
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg(workdir.path())
            .arg("--main")
            .arg("Preview")
            .output()
            .expect("failed to invoke brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(3), "{mode:?}: {stderr}");
        assert!(
            stderr.contains(message),
            "{mode:?} must name the class: {stderr}"
        );
    }
    assert!(!binary.exists(), "a refused build writes no binary");
}

/// The library's own entry points refuse a class file newer than Java 25, whether or not the
/// parser reads its version.
#[test]
fn a_newer_class_file_is_refused() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Newer.java");
    fs::write(
        &source,
        "public class Newer { public static void main(String[] args) {} }",
    )
    .expect("failed to write source");
    let (_workdir, class_paths) = compile_java_sources(&[source], &["--release", "25"]);
    let compiled = fs::read(&class_paths[0]).expect("failed to read compiled .class");

    for major in [70u16, 99] {
        let mut bytes = compiled.clone();
        bytes[6..8].copy_from_slice(&major.to_be_bytes());
        let binaries = [bytes];
        let expected = FindingKind::NewerClassFile {
            class: "Newer".into(),
            major,
            minor: 0,
            source: None,
        };
        let refusal = |err: CompilerError| match err {
            CompilerError::Frontend(FrontendError::Unsupported(finding)) => finding.kind,
            other => panic!("expected a finding, got {other}"),
        };
        let check = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
            .expect_err("--check must refuse a newer class file");
        assert_eq!(refusal(check), expected);
        let tmp = TempDir::new().expect("failed to create temp dir");
        assert_eq!(refusal(compile_error(&tmp, &binaries, "Newer")), expected);
    }
}

/// A circular chain of superclasses or superinterfaces is a finding. javac cannot write one,
/// and the JVM refuses it with `ClassCircularityError`, but a hand-made class file can hold one,
/// and every superclass walk in the compiler would loop on it.
#[test]
fn a_circular_class_hierarchy_is_a_finding() {
    use ristretto_classfile::ClassFile;
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let sources: Vec<PathBuf> = [
        ("A", "class A {}"),
        ("B", "class B extends A {}"),
        ("I", "interface I {}"),
        ("J", "interface J extends I {}"),
    ]
    .iter()
    .map(|(name, text)| {
        let path = src_dir.path().join(format!("{name}.java"));
        fs::write(&path, text).expect("failed to write source");
        path
    })
    .collect();
    let (_workdir, class_paths) = compile_java_sources(&sources, &[]);
    let original = |name: &str| {
        let path = class_paths
            .iter()
            .find(|p| p.file_stem().is_some_and(|s| s == name))
            .expect("compiled class");
        fs::read(path).expect("failed to read compiled .class")
    };
    let check = |edit: &dyn Fn(&str, &mut ClassFile)| {
        let binaries: Vec<Vec<u8>> = ["A", "B", "I", "J"]
            .iter()
            .map(|name| {
                let mut class = ClassFile::from_bytes(&original(name)).expect("parse");
                edit(name, &mut class);
                let mut bytes = Vec::new();
                class.to_bytes(&mut bytes).expect("serialize");
                bytes
            })
            .collect();
        check_program_bytes_with_stdlib(&binaries, stdlib_classes())
    };

    check(&|_, _| ()).expect("the unedited hierarchy is not circular");
    /// A name, the edit that makes the cycle, and the class the finding names.
    type Cycle<'a> = (&'a str, &'a dyn Fn(&str, &mut ClassFile), &'a str);
    let cycles: [Cycle<'_>; 3] = [
        (
            "A extends A",
            &|name, class| {
                if name == "A" {
                    class.super_class = class.this_class;
                }
            },
            "A",
        ),
        (
            "A extends B extends A",
            &|name, class| {
                if name == "A" {
                    class.super_class = class.constant_pool.add_class("B").expect("add");
                }
            },
            "A",
        ),
        (
            "I extends J extends I",
            &|name, class| {
                if name == "I" {
                    class.interfaces = vec![class.constant_pool.add_class("J").expect("add")];
                }
            },
            "I",
        ),
    ];
    for (case, edit, class) in cycles {
        let err = check(edit).expect_err(case);
        assert!(
            err.to_string().contains(&format!(
                "{class} is in a circular chain of superclasses or superinterfaces"
            )),
            "{case}: {err}"
        );
    }
}

/// A lambda whose instantiated parameter type cannot convert to the implementation's. `javac`
/// never writes one, so the test edits the instantiated method type in the class file. The JVM
/// verifies the class and rejects the call site only when it links, so this is a finding.
#[test]
fn an_unadaptable_lambda_parameter_is_a_finding() {
    // Explanation example: a lambda site edited to pass `Boolean` to an implementation taking `Number` produces this finding.
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Unadaptable.java");
    fs::write(
        &source,
        "import java.util.function.Function;\n\
         public class Unadaptable {\n\
             static String show(Number n) { return \"n\" + n; }\n\
             public static void main(String[] a) {\n\
                 Function<Integer, String> f = Unadaptable::show;\n\
                 System.out.println(f.apply(1));\n\
             }\n\
         }\n",
    )
    .expect("failed to write source");
    let (workdir, class_paths) = compile_java_sources(&[source], &[]);
    let path = class_paths
        .iter()
        .find(|p| p.file_stem().is_some_and(|s| s == "Unadaptable"))
        .expect("compiled class");
    let bytes = fs::read(path).expect("failed to read compiled .class");
    check_program_bytes_with_stdlib(std::slice::from_ref(&bytes), stdlib_classes())
        .map(|report| assert_report_clean(&report, "unedited Unadaptable"))
        .expect("the unedited lambda compiles");

    // Same length, so the constant pool entry keeps its size.
    let instantiated = b"(Ljava/lang/Integer;)Ljava/lang/String;";
    let edited_type = b"(Ljava/lang/Boolean;)Ljava/lang/String;";
    let at = bytes
        .windows(instantiated.len())
        .position(|w| w == instantiated)
        .expect("instantiated method type in the constant pool");
    let mut edited = bytes.clone();
    edited[at..at + instantiated.len()].copy_from_slice(edited_type);
    fs::write(path, &edited).expect("failed to write edited .class");

    let java = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("Unadaptable")
        .output()
        .expect("failed to run java");
    let stderr = String::from_utf8_lossy(&java.stderr);
    assert!(
        stderr.contains("java.lang.BootstrapMethodError")
            && stderr.contains("LambdaConversionException"),
        "the JVM rejects the call site when it links: {stderr}"
    );

    let report = check_program_bytes_with_stdlib(&[edited], stdlib_classes())
        .expect("check mode reports the lambda");
    let findings = all_program_findings(&report);
    assert!(
        findings.iter().any(|f| f.kind
            == FindingKind::UnadaptableLambdaType {
                from: "Ljava/lang/Boolean;".to_owned(),
                to: "Ljava/lang/Number;".to_owned(),
            }),
        "{findings:#?}"
    );
}

/// One edit of a lambda site's bootstrap arguments.
#[derive(Clone, Copy)]
enum SiteEdit {
    InterfaceType(&'static str),
    InstantiatedType(&'static str),
    /// Switches the site to `altMetafactory` with this one bridge type.
    Bridge(&'static str),
    /// Points the implementation handle at this static method of the same class.
    Implementation(&'static str, &'static str),
    /// Points the implementation handle at a method: its kind, whether the reference is to an
    /// interface method, and the owner, name and descriptor.
    Handle(
        ristretto_classfile::ReferenceKind,
        bool,
        &'static str,
        &'static str,
        &'static str,
    ),
    /// Replaces the implementation handle with one that reads this static field.
    FieldHandle(&'static str, &'static str, &'static str),
    /// Changes the type the site returns.
    Result(&'static str),
    /// Switches the site to `altMetafactory` with this one marker.
    Marker(&'static str),
}

fn edit_lambda_site(class: &[u8], edit: SiteEdit) -> Vec<u8> {
    use ristretto_classfile::{
        ClassFile, Constant, ConstantPool, ReferenceKind,
        attributes::{Attribute, BootstrapMethod},
    };
    /// The `altMetafactory` handle, and the flags and one-entry list it takes after the three
    /// arguments `metafactory` has.
    fn alt_metafactory(cp: &mut ConstantPool, flag: i32, entry: u16) -> (u16, [u16; 3]) {
        let factory = cp
            .add_class("java/lang/invoke/LambdaMetafactory")
            .expect("add");
        let alt = cp
            .add_method_ref(
                factory,
                "altMetafactory",
                "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;\
                 Ljava/lang/invoke/MethodType;[Ljava/lang/Object;)Ljava/lang/invoke/CallSite;",
            )
            .expect("add");
        let handle = cp
            .add_method_handle(ReferenceKind::InvokeStatic, alt)
            .expect("add");
        let flag = cp.add_integer(flag).expect("add");
        let count = cp.add_integer(1).expect("add");
        (handle, [flag, count, entry])
    }
    const FLAG_MARKERS: i32 = 2;
    const FLAG_BRIDGES: i32 = 4;

    let mut class = ClassFile::from_bytes(class).expect("parse");
    let this = class.this_class;
    let cp = &mut class.constant_pool;
    let methods = class
        .attributes
        .iter_mut()
        .find_map(|a| match a {
            Attribute::BootstrapMethods { methods, .. } => Some(methods),
            _ => None,
        })
        .expect("a class with a lambda has bootstrap methods");
    // String concatenation has a bootstrap too; only a lambda's starts with a method type.
    let (
        bootstrap,
        BootstrapMethod {
            bootstrap_method_ref,
            arguments,
        },
    ) = methods
        .iter_mut()
        .enumerate()
        .find(|(_, m)| matches!(cp.try_get(m.arguments[0]), Ok(Constant::MethodType(_))))
        .expect("the lambda's bootstrap method");
    match edit {
        SiteEdit::InterfaceType(ty) => arguments[0] = cp.add_method_type(ty).expect("add"),
        SiteEdit::InstantiatedType(ty) => arguments[2] = cp.add_method_type(ty).expect("add"),
        SiteEdit::Bridge(ty) => {
            let ty = cp.add_method_type(ty).expect("add");
            let (alt, extras) = alt_metafactory(cp, FLAG_BRIDGES, ty);
            *bootstrap_method_ref = alt;
            arguments.extend(extras);
        }
        SiteEdit::Marker(name) => {
            let marker = cp.add_class(name).expect("add");
            let (alt, extras) = alt_metafactory(cp, FLAG_MARKERS, marker);
            *bootstrap_method_ref = alt;
            arguments.extend(extras);
        }
        SiteEdit::Implementation(name, descriptor) => {
            let method = cp.add_method_ref(this, name, descriptor).expect("add");
            arguments[1] = cp
                .add_method_handle(ReferenceKind::InvokeStatic, method)
                .expect("add");
        }
        SiteEdit::Handle(kind, interface, owner, name, descriptor) => {
            let owner = cp.add_class(owner).expect("add");
            let method = if interface {
                cp.add_interface_method_ref(owner, name, descriptor)
            } else {
                cp.add_method_ref(owner, name, descriptor)
            }
            .expect("add");
            arguments[1] = cp.add_method_handle(kind, method).expect("add");
        }
        SiteEdit::FieldHandle(owner, name, descriptor) => {
            let owner = cp.add_class(owner).expect("add");
            let field = cp.add_field_ref(owner, name, descriptor).expect("add");
            arguments[1] = cp
                .add_method_handle(ReferenceKind::GetStatic, field)
                .expect("add");
        }
        SiteEdit::Result(ty) => {
            let (index, name, descriptor) = (1..u16::try_from(cp.len()).expect("pool size"))
                .find_map(|index| match cp.try_get(index) {
                    Ok(Constant::InvokeDynamic {
                        bootstrap_method_attr_index,
                        name_and_type_index,
                    }) if usize::from(*bootstrap_method_attr_index) == bootstrap => {
                        let (name, descriptor) = cp
                            .try_get_name_and_type(*name_and_type_index)
                            .expect("name and type");
                        let name = cp.try_get_utf8(*name).expect("name").to_rust_string();
                        let descriptor = cp.try_get_utf8(*descriptor).expect("descriptor");
                        Some((index, name, descriptor.to_rust_string()))
                    }
                    _ => None,
                })
                .expect("the lambda's invokedynamic constant");
            let params = &descriptor[..=descriptor.find(')').expect("method descriptor")];
            let name_and_type_index = cp
                .add_name_and_type(name, format!("{params}{ty}"))
                .expect("add");
            cp.set(
                index,
                Constant::InvokeDynamic {
                    bootstrap_method_attr_index: u16::try_from(bootstrap).expect("index"),
                    name_and_type_index,
                },
            )
            .expect("replace");
        }
    }
    let mut bytes = Vec::new();
    class.to_bytes(&mut bytes).expect("serialize");
    bytes
}

/// Edits to the lambda site of `source`'s class, and the finding the edited class must give, or
/// `None` where the site still links. The JVM decides which it is: it must fail exactly where a
/// finding is expected.
fn check_site_edits(name: &str, source: &str, cases: &[(&[SiteEdit], Option<FindingKind>)]) {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let path = src_dir.path().join(format!("{name}.java"));
    fs::write(&path, source).expect("failed to write source");
    let (workdir, class_paths) = compile_java_sources(&[path], &[]);
    let main = class_paths
        .iter()
        .position(|p| p.file_stem().is_some_and(|s| s == name))
        .expect("compiled class");
    let originals: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    let tmp = TempDir::new().expect("temp dir");
    for (number, (edits, expected)) in cases.iter().enumerate() {
        let case = format!("{name} case {number}, {expected:?}");
        let mut program = originals.clone();
        for &edit in *edits {
            program[main] = edit_lambda_site(&program[main], edit);
        }
        fs::write(&class_paths[main], &program[main]).expect("failed to write edited .class");
        let java = oracle::java()
            .arg("-cp")
            .arg(workdir.path())
            .arg(name)
            .output()
            .expect("failed to run java");
        assert_eq!(
            java.status.success(),
            expected.is_none(),
            "{case}: {}",
            String::from_utf8_lossy(&java.stderr)
        );

        let reached = check_reachable_program_bytes_with_stdlib(&program, stdlib_classes(), name)
            .expect("check mode reports the lambda");
        let Some(kind) = expected else {
            assert_report_clean(&reached, &case);
            continue;
        };
        let findings = all_program_findings(&reached);
        assert!(
            findings.iter().any(|f| f.kind == *kind),
            "{case}: {findings:#?}"
        );
        let error = compile_error(&tmp, &with_stdlib(&program), name);
        assert_eq!(
            error.finding().map(|f| &f.kind),
            Some(kind),
            "{case}: {error}"
        );
        // Check mode without an entry class also builds the lambda's own methods.
        let whole = check_program_bytes_with_stdlib(&program, stdlib_classes())
            .expect("check mode reports the lambda");
        assert!(
            all_program_findings(&whole).iter().any(|f| f.kind == *kind),
            "{case}"
        );
    }
}

fn unadaptable(from: &str, to: &str) -> Option<FindingKind> {
    Some(FindingKind::UnadaptableLambdaType {
        from: from.to_owned(),
        to: to.to_owned(),
    })
}

fn non_interface(class: &str) -> Option<FindingKind> {
    Some(FindingKind::LambdaNonInterface {
        class: class.to_owned(),
    })
}

fn mismatch(
    handle_kind: MethodHandleKind,
    owner: &str,
    name: &str,
    descriptor: &str,
    mismatch: ImplementationMismatch,
) -> Option<FindingKind> {
    Some(FindingKind::LambdaImplementationMismatch {
        handle_kind,
        owner: owner.to_owned(),
        name: name.to_owned(),
        descriptor: descriptor.to_owned(),
        mismatch,
    })
}

const OBJECT: &str = "Ljava/lang/Object;";
const STRING: &str = "Ljava/lang/String;";
const INTEGER: &str = "Ljava/lang/Integer;";

/// The method types of a lambda that disagree on a parameter or return type. The JVM verifies
/// each edited class and rejects the call site when it links.
#[test]
fn a_lambda_method_type_disagreement_is_a_finding() {
    use SiteEdit::{Bridge, Implementation, InstantiatedType, InterfaceType};
    check_site_edits(
        "Types",
        "import java.util.function.Function;\n\
         public class Types {\n\
             static String show(Number n) { return \"n\" + n; }\n\
             static String text(String s) { return s; }\n\
             static String digits(int n) { return \"d\" + n; }\n\
             static int size(Number n) { return 1; }\n\
             static void sink(Number n) {}\n\
             public static void main(String[] a) {\n\
                 Function<Integer, String> f = Types::show;\n\
                 Function<Object, Object> raw = (Function) f;\n\
                 System.out.println(raw.apply(1));\n\
             }\n\
         }\n",
        &[
            (
                &[InterfaceType("(I)Ljava/lang/Object;")],
                unadaptable(INTEGER, "I"),
            ),
            (
                &[InstantiatedType("(I)Ljava/lang/String;")],
                unadaptable("I", OBJECT),
            ),
            (
                &[InterfaceType("(Ljava/lang/String;)Ljava/lang/Object;")],
                unadaptable(INTEGER, STRING),
            ),
            // A reference return is not checked against what the implementation returns.
            (
                &[InstantiatedType("(Ljava/lang/Integer;)Ljava/lang/Integer;")],
                None,
            ),
            (
                &[InterfaceType("(Ljava/lang/Object;)V")],
                unadaptable(STRING, "V"),
            ),
            (
                &[InterfaceType("(Ljava/lang/Object;)Ljava/lang/Integer;")],
                unadaptable(STRING, INTEGER),
            ),
            (
                &[Bridge("(I)Ljava/lang/Object;")],
                unadaptable(INTEGER, "I"),
            ),
            (
                &[Bridge("(Ljava/lang/Object;)Ljava/lang/Integer;")],
                unadaptable(STRING, INTEGER),
            ),
            (&[Bridge("(Ljava/lang/Number;)Ljava/lang/Object;")], None),
            (
                &[Implementation(
                    "text",
                    "(Ljava/lang/String;)Ljava/lang/String;",
                )],
                unadaptable(INTEGER, STRING),
            ),
            (&[Implementation("digits", "(I)Ljava/lang/String;")], None),
            (
                &[Implementation("size", "(Ljava/lang/Number;)I")],
                unadaptable("I", STRING),
            ),
            (
                &[Implementation("sink", "(Ljava/lang/Number;)V")],
                unadaptable("V", STRING),
            ),
            // The instantiated return only has to convert to the interface method's.
            (
                &[
                    Implementation("size", "(Ljava/lang/Number;)I"),
                    InstantiatedType("(Ljava/lang/Integer;)I"),
                ],
                None,
            ),
        ],
    );
}

/// A captured value must have the implementation parameter's exact type, and a receiver must be
/// a reference to a subtype. Neither lambda is invoked, so only the call site can report.
#[test]
fn a_lambda_capture_disagreement_is_a_finding() {
    use SiteEdit::{Handle, Implementation};
    use ristretto_classfile::ReferenceKind::InvokeVirtual;
    check_site_edits(
        "Captures",
        "public class Captures {\n\
             static void take(int x) {}\n\
             static void wide(long x) {}\n\
             static void boxed(Integer x) {}\n\
             public static void main(String[] a) {\n\
                 int x = a.length;\n\
                 Runnable r = () -> take(x);\n\
             }\n\
         }\n",
        &[
            (&[], None),
            (&[Implementation("wide", "(J)V")], unadaptable("I", "J")),
            (
                &[Implementation("boxed", "(Ljava/lang/Integer;)V")],
                unadaptable("I", INTEGER),
            ),
        ],
    );
    check_site_edits(
        "Receivers",
        "public class Receivers {\n\
             static class Other { void run() {} }\n\
             void run() {}\n\
             public static void main(String[] a) {\n\
                 Receivers r = new Receivers();\n\
                 Runnable x = r::run;\n\
             }\n\
         }\n",
        &[
            (
                &[Handle(
                    InvokeVirtual,
                    false,
                    "java/lang/Object",
                    "hashCode",
                    "()I",
                )],
                None,
            ),
            (
                &[Handle(
                    InvokeVirtual,
                    false,
                    "Receivers$Other",
                    "run",
                    "()V",
                )],
                unadaptable("LReceivers;", "LReceivers$Other;"),
            ),
        ],
    );
}

/// An implementation handle of the wrong kind for what it names, and a result or marker that is
/// not an interface.
#[test]
fn a_lambda_handle_or_interface_disagreement_is_a_finding() {
    // Explanation example: a lambda site edited to name `java.lang.String` as a marker interface produces this finding.
    use ImplementationMismatch::{
        MethodIsInstance, MethodIsStatic, Name, OwnerIsClass, OwnerIsInterface,
    };
    use MethodHandleKind as Kind;
    use SiteEdit::{FieldHandle, Handle, InstantiatedType, InterfaceType, Marker, Result};
    use ristretto_classfile::ReferenceKind::{
        InvokeInterface, InvokeStatic, InvokeVirtual, NewInvokeSpecial,
    };
    const TEXT: &str = "()Ljava/lang/String;";
    const SHOW: &str = "(Ljava/lang/Number;)Ljava/lang/String;";
    check_site_edits(
        "Handles",
        "import java.util.function.Function;\n\
         public class Handles {\n\
             interface Face {\n\
                 static String show(Number n) { return \"f\" + n; }\n\
                 default String face() { return \"face\"; }\n\
             }\n\
             static String show(Number n) { return \"n\" + n; }\n\
             static String none() { return \"none\"; }\n\
             String own(Number n) { return \"own\"; }\n\
             String name() { return \"name\"; }\n\
             public static void main(String[] a) {\n\
                 Function<Integer, String> f = Handles::show;\n\
                 System.out.println(f.apply(1) + Face.show(1));\n\
             }\n\
         }\n",
        &[
            (
                &[Handle(InvokeVirtual, false, "Handles", "none", TEXT)],
                mismatch(Kind::InvokeVirtual, "Handles", "none", TEXT, MethodIsStatic),
            ),
            (
                &[Handle(InvokeStatic, false, "Handles", "own", SHOW)],
                mismatch(Kind::InvokeStatic, "Handles", "own", SHOW, MethodIsInstance),
            ),
            (
                &[Handle(InvokeInterface, true, "Handles", "name", TEXT)],
                mismatch(Kind::InvokeInterface, "Handles", "name", TEXT, OwnerIsClass),
            ),
            (
                &[Handle(InvokeVirtual, false, "Handles$Face", "face", TEXT)],
                mismatch(
                    Kind::InvokeVirtual,
                    "Handles$Face",
                    "face",
                    TEXT,
                    OwnerIsInterface,
                ),
            ),
            (
                &[Handle(InvokeStatic, false, "Handles$Face", "show", SHOW)],
                mismatch(
                    Kind::InvokeStatic,
                    "Handles$Face",
                    "show",
                    SHOW,
                    OwnerIsInterface,
                ),
            ),
            (
                &[Handle(InvokeStatic, true, "Handles", "show", SHOW)],
                mismatch(Kind::InvokeStatic, "Handles", "show", SHOW, OwnerIsClass),
            ),
            (
                &[Handle(InvokeStatic, true, "Handles$Face", "show", SHOW)],
                None,
            ),
            (
                &[Handle(NewInvokeSpecial, false, "Handles", "show", SHOW)],
                mismatch(Kind::NewInvokeSpecial, "Handles", "show", SHOW, Name),
            ),
            (
                &[Handle(
                    InvokeVirtual,
                    false,
                    "java/lang/Number",
                    "toString",
                    TEXT,
                )],
                None,
            ),
            // A receiver is not boxed.
            (
                &[
                    Handle(InvokeVirtual, false, "java/lang/Integer", "toString", TEXT),
                    InterfaceType("(I)Ljava/lang/Object;"),
                    InstantiatedType("(I)Ljava/lang/String;"),
                ],
                unadaptable("I", INTEGER),
            ),
            (
                &[FieldHandle(
                    "java/lang/System",
                    "out",
                    "Ljava/io/PrintStream;",
                )],
                Some(FindingKind::UnsupportedMethodHandleKind {
                    kind: Kind::GetStatic,
                }),
            ),
            (
                &[Result("Ljava/lang/Object;")],
                non_interface("java/lang/Object"),
            ),
            (
                &[Result("[Ljava/util/function/Function;")],
                non_interface("[Ljava/util/function/Function;"),
            ),
            (&[Result("I")], non_interface("I")),
            (
                &[Marker("java/lang/String")],
                non_interface("java/lang/String"),
            ),
            (&[Marker("java/io/Serializable")], None),
        ],
    );
}

/// A lambda whose types depend on a class that is not on the class path. The JVM fails to link
/// it, so the call site names the missing class, in check mode with and without an entry class.
#[test]
fn a_lambda_type_with_a_missing_dependency_names_it() {
    // Each case: the missing class, the other declarations, and the body of `main`.
    let cases = [
        (
            "Middle",
            "interface Marked {}\n\
             class Middle implements Marked {}\n\
             class Leaf extends Middle {}\n",
            "Consumer<Leaf> c = Main::take; c.accept(null); }\n\
             static void take(Marked m) {",
        ),
        (
            "Gone",
            "interface Gone {}\n\
             class Impl implements Gone {}\n",
            "Consumer<Impl> c = Main::take; c.accept(null); }\n\
             static void take(Gone g) {",
        ),
        (
            "Color",
            "enum Color { RED }\n",
            "Function<Color, Integer> f = Enum::ordinal; System.out.println(f);",
        ),
        (
            "Gone",
            "interface Gone {}\n\
             class Impl implements Gone {}\n\
             interface Source { Gone get(); }\n",
            "Source s = Main::make; System.out.println(s.get()); }\n\
             static Impl make() { return null;",
        ),
    ];
    for (missing, declarations, body) in cases {
        let src_dir = TempDir::new().expect("failed to create temp dir");
        let source = src_dir.path().join("Main.java");
        let program = format!(
            "import java.util.function.*;\n\
             {declarations}\
             public class Main {{\n\
                 public static void main(String[] a) {{ {body} }}\n\
             }}\n"
        );
        fs::write(&source, &program).expect("failed to write source");
        let (workdir, class_paths) = compile_java_sources(&[source], &[]);
        let deleted = workdir.path().join(format!("{missing}.class"));
        fs::remove_file(&deleted).expect("javac wrote the class");

        let java = oracle::java()
            .arg("-cp")
            .arg(workdir.path())
            .arg("Main")
            .output()
            .expect("failed to run java");
        let stderr = String::from_utf8_lossy(&java.stderr);
        assert!(
            stderr.contains(&format!("java.lang.NoClassDefFoundError: {missing}")),
            "{program}{stderr}"
        );

        let binaries: Vec<Vec<u8>> = class_paths
            .iter()
            .filter(|p| **p != deleted)
            .map(|p| fs::read(p).expect("failed to read compiled .class"))
            .collect();
        let reachable =
            check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "Main")
                .expect("check mode reports the missing class");
        let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
            .expect("check mode reports the missing class");
        for report in [reachable, whole] {
            let findings = all_program_findings(&report);
            // The finding is the class itself, or the class whose supertype it is.
            assert!(
                findings.iter().any(|f| matches!(
                    f.kind,
                    FindingKind::UnresolvedClass { .. } | FindingKind::MissingSupertype(_)
                ) && f.kind.missing_class() == Some(missing)),
                "{program}{findings:#?}"
            );
            assert!(
                !findings
                    .iter()
                    .any(|f| matches!(f.kind, FindingKind::UnadaptableLambdaType { .. })),
                "{program}{findings:#?}"
            );
        }
    }
}

/// A lambda over a JDK class the library does not have. `javac` checked its types against the
/// whole JDK, so the findings name the class and none claims the types cannot be adapted.
#[test]
fn a_lambda_over_an_absent_jdk_class_reports_that_class() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Absent.java");
    fs::write(
        &source,
        "import java.awt.Point;\n\
         import java.awt.Window;\n\
         import java.awt.geom.Point2D;\n\
         import java.util.function.*;\n\
         public class Absent {\n\
             public static void main(String[] a) {\n\
                 ToIntFunction<Window.Type> ordinal = Enum::ordinal;\n\
                 ToDoubleFunction<Point> x = Point2D::getX;\n\
                 System.out.println(ordinal == null || x == null);\n\
             }\n\
         }\n",
    )
    .expect("failed to write source");
    let (_workdir, class_paths) = compile_java_sources(&[source], &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    let report = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("check mode reports the absent classes");
    let findings = all_program_findings(&report);
    for class in ["java/awt/Window$Type", "java/awt/Point"] {
        assert!(
            findings.iter().any(|f| f.kind
                == FindingKind::UnresolvedClass {
                    class: class.to_owned()
                }),
            "{class}: {findings:#?}"
        );
    }
    assert!(
        !findings
            .iter()
            .any(|f| matches!(f.kind, FindingKind::UnadaptableLambdaType { .. })),
        "{findings:#?}"
    );
}

/// A public library type has every public supertype the JDK gives it that the program holds.
/// A lambda that passes the type to a supertype it lacks is refused, and `instanceof` answers
/// differently from the JVM.
#[test]
fn library_types_keep_their_jdk_supertypes() {
    let classes: Vec<ClassFacts> = stdlib_classes()
        .iter()
        .map(|bytes| {
            let cf = ristretto_classfile::ClassFile::from_slice(bytes).expect("a library class");
            ClassFacts::from_class_file(&cf).expect("a library class has facts")
        })
        .collect();
    let metadata = build_program_metadata(classes, &[], None).expect("the library has metadata");
    let work = TempDir::new().expect("failed to create temp dir");
    let names = work.path().join("names");
    let list: String = metadata
        .classes
        .iter()
        .map(|class| format!("{}\n", class.name))
        .collect();
    fs::write(&names, list).expect("failed to write the class names");
    let out = oracle::java()
        .arg(workspace_root().join("tests/hierarchy/JdkSupertypes.java"))
        .arg(&names)
        .output()
        .expect("failed to run java");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let pairs = String::from_utf8(out.stdout).expect("class names are UTF-8");
    let lacking: Vec<&str> = pairs
        .lines()
        .filter(|pair| {
            let (sub, sup) = pair.split_once(' ').expect("two names");
            metadata.get(sup).is_some() && !metadata.is_subtype(sub, sup)
        })
        .collect();
    assert_eq!(lacking, Vec::<&str>::new());
    assert!(
        pairs
            .lines()
            .any(|pair| pair == "java/lang/Thread java/lang/Runnable"),
        "the JDK listing is empty or partial"
    );
}

/// `Collection.stream` calls `__jrtStream`, which the compiler redirects for a program's
/// `spliterator()`. A class the program can extend may declare `stream` only as that call,
/// because a subclass's `super.stream()` reaches it, and may not declare `parallelStream`, which
/// is `Collection`'s read of `spliterator()`.
#[test]
fn extensible_library_collections_stream_through_the_hook() {
    use ristretto_classfile::attributes::{Attribute, Instruction};

    let class_files: Vec<_> = stdlib_classes()
        .iter()
        .map(|bytes| ristretto_classfile::ClassFile::from_slice(bytes).expect("a library class"))
        .collect();
    let facts = class_files
        .iter()
        .map(|cf| ClassFacts::from_class_file(cf).expect("a library class has facts"))
        .collect();
    let metadata = build_program_metadata(facts, &[], None).expect("the library has metadata");
    // Public, or protected, which a subclass of the enclosing class can name.
    let nameable = |name: &str| {
        metadata
            .get(name)
            .is_some_and(|c| c.modifiers & 0x0005 != 0)
    };
    let mut declaring = Vec::new();
    for cf in &class_files {
        let name = cf.class_name().expect("a class name").to_rust_string();
        let class = metadata.get(&name);
        // A nested class is named through its top-level class. The JDK has no TemplateCollections.
        let extensible = class.is_some_and(|c| !c.is_interface && !c.is_final)
            && nameable(&name)
            && nameable(name.split('$').next().unwrap())
            && !name.starts_with("java/util/TemplateCollections$")
            && metadata.is_subtype(&name, "java/util/Collection");
        if !extensible {
            continue;
        }
        let cp = &cf.constant_pool;
        let utf8 = |index| cp.try_get_utf8(index).expect("a name").to_rust_string();
        for method in &cf.methods {
            if utf8(method.descriptor_index) != "()Ljava/util/stream/Stream;" {
                continue;
            }
            assert_ne!(utf8(method.name_index), "parallelStream", "{name}");
            if utf8(method.name_index) != "stream" {
                continue;
            }
            let code = method.attributes.iter().find_map(|a| match a {
                Attribute::Code { code, .. } => Some(code.as_slice()),
                _ => None,
            });
            let Some(
                &[
                    Instruction::Aload_0,
                    Instruction::Invokevirtual(call),
                    Instruction::Areturn,
                ],
            ) = code
            else {
                panic!("{name}.stream() is more than the hook call: {code:?}");
            };
            let (_, name_and_type) = cp.try_get_method_ref(call).expect("a method");
            let (called, _) = cp
                .try_get_name_and_type(*name_and_type)
                .expect("a name and type");
            assert_eq!(utf8(*called), "__jrtStream", "{name}");
            declaring.push(name.clone());
        }
    }
    assert!(
        declaring.contains(&"java/util/ArrayList".to_owned()),
        "{declaring:?}"
    );
}

/// A program method with the name and descriptor of the library's `__jrtStream` is a finding,
/// whatever its access, because the compiler adds a method of that name to a class that
/// overrides `spliterator`.
#[test]
fn a_program_method_with_the_stream_hooks_name_is_a_finding() {
    for program in [
        "ReservedStreamName",
        "ReservedStreamNamePrivate",
        "ReservedStreamNameStatic",
        "ReservedStreamNameBesideOverride",
    ] {
        let fixture = workspace_root().join(format!("tests/fixtures/findings/{program}.java"));
        let (dir, class_paths) = compile_java_sources(&[fixture], &[]);
        let binaries: Vec<Vec<u8>> = class_paths
            .iter()
            .map(|p| fs::read(p).expect("failed to read .class"))
            .collect();
        let compiled = compile_error(&dir, &with_stdlib(&binaries), program);
        assert_eq!(
            compiled.finding().map(|finding| &finding.kind),
            Some(&brolga_frontend::FindingKind::ReservedMethodName {
                class: format!("{program}$Named"),
                method: "__jrtStream".to_owned(),
            }),
            "{program}: {compiled:?}"
        );
    }
}

/// A lambda whose method types disagree on the number of parameters. The JVM verifies the class
/// and rejects the call site when it links. Check mode and a build both report a finding, also
/// where the disagreement leaves the lambda's own method unreached.
#[test]
fn a_lambda_parameter_count_mismatch_is_a_finding() {
    // Explanation example: a one-argument lambda site edited to use a two-argument implementation method produces this finding.
    use LambdaPart::{Bridge, Implementation, InstantiatedType};
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Counts.java");
    fs::write(
        &source,
        "import java.util.function.Function;\n\
         public class Counts {\n\
             static String show(Number n) { return \"n\" + n; }\n\
             static String none() { return \"none\"; }\n\
             static String two(Number a, Number b) { return \"two\" + a + b; }\n\
             public static void main(String[] a) {\n\
                 Function<Integer, String> f = Counts::show;\n\
                 System.out.println(f.apply(1));\n\
             }\n\
         }\n",
    )
    .expect("failed to write source");
    let (workdir, class_paths) = compile_java_sources(&[source], &[]);
    let path = &class_paths[0];
    let original = fs::read(path).expect("failed to read compiled .class");

    let cases = [
        (
            SiteEdit::InstantiatedType("()Ljava/lang/String;"),
            (InstantiatedType, 1, 0),
        ),
        (
            SiteEdit::InstantiatedType(
                "(Ljava/lang/Integer;Ljava/lang/Integer;)Ljava/lang/String;",
            ),
            (InstantiatedType, 1, 2),
        ),
        (
            SiteEdit::InterfaceType("()Ljava/lang/Object;"),
            (InstantiatedType, 0, 1),
        ),
        (
            SiteEdit::InterfaceType("(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;"),
            (InstantiatedType, 2, 1),
        ),
        (SiteEdit::Bridge("()Ljava/lang/Object;"), (Bridge, 1, 0)),
        (
            SiteEdit::Bridge("(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;"),
            (Bridge, 1, 2),
        ),
        (
            SiteEdit::Implementation("none", "()Ljava/lang/String;"),
            (Implementation, 1, 0),
        ),
        (
            SiteEdit::Implementation(
                "two",
                "(Ljava/lang/Number;Ljava/lang/Number;)Ljava/lang/String;",
            ),
            (Implementation, 1, 2),
        ),
    ];
    let tmp = TempDir::new().expect("temp dir");
    for (edit, (part, expected, found)) in cases {
        let case = format!("{part:?}, {found} parameters where {expected} are needed");
        let edited = edit_lambda_site(&original, edit);
        fs::write(path, &edited).expect("failed to write edited .class");
        let java = Command::new("java")
            .arg("-cp")
            .arg(workdir.path())
            .arg("Counts")
            .output()
            .expect("failed to run java");
        let stderr = String::from_utf8_lossy(&java.stderr);
        assert!(
            stderr.contains("java.lang.BootstrapMethodError")
                && stderr.contains("LambdaConversionException: Incorrect number of parameters"),
            "{case}: the JVM rejects the call site when it links: {stderr}"
        );

        let kind = FindingKind::LambdaParameterCount {
            part,
            expected,
            found,
        };
        let program = [edited];
        let whole = check_program_bytes_with_stdlib(&program, stdlib_classes())
            .expect("check mode reports the lambda");
        let reached =
            check_reachable_program_bytes_with_stdlib(&program, stdlib_classes(), "Counts")
                .expect("check mode reports the lambda");
        for report in [&whole, &reached] {
            let findings = all_program_findings(report);
            assert!(
                findings.iter().any(|f| f.kind == kind),
                "{case}: {findings:#?}"
            );
        }
        let error = compile_error(&tmp, &with_stdlib(&program), "Counts");
        assert_eq!(
            error.finding().map(|f| &f.kind),
            Some(&kind),
            "{case}: {error}"
        );
    }
}

#[test]
fn allocating_a_subclass_of_a_missing_class_is_a_finding() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let missing = src_dir.path().join("Gone.java");
    let main = src_dir.path().join("OrphanMain.java");
    fs::write(&missing, "public class Gone {}\n").expect("failed to write source");
    fs::write(
        &main,
        "public class OrphanMain {\n    public static void main(String[] args) {\n        \
         Object o = new Gone() {};\n        System.out.println(\"\" + o + String.valueOf(o));\n    }\n}\n",
    )
    .expect("failed to write source");
    let (workdir, class_paths) = compile_java_sources(&[missing, main], &[]);
    let gone = workdir.path().join("Gone.class");
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .filter(|p| **p != gone)
        .map(|p| fs::read(p).expect("failed to read compiled .class"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "OrphanMain")
            .expect("a missing superclass is a finding, not a failure");
    let findings = all_program_findings(&report);
    assert!(
        matches!(
            &findings[..],
            [finding] if finding.location.method_name == "main"
                && finding.kind.missing_class() == Some("Gone")
        ),
        "{findings:?}"
    );
    // The whole-input check lays out the subclass, which has no superclass to take slots from.
    check_program_bytes_with_stdlib(&binaries, stdlib_classes()).expect("check mode");
}

fn perf_pairs_report() -> (CheckReport, Vec<String>) {
    let source = workspace_root()
        .join("tests")
        .join("perf")
        .join("PerfPairs.java");
    let (_dir, class_paths) = compile_java_sources(std::slice::from_ref(&source), &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("a compiled class file is readable"))
        .collect();
    let report =
        check_reachable_program_performance_with_stdlib(&binaries, stdlib_classes(), "PerfPairs")
            .expect("performance check succeeds");
    let lines = fs::read_to_string(&source)
        .expect("the fixture source is readable")
        .lines()
        .map(str::to_owned)
        .collect();
    (report, lines)
}

/// A call in a loop that inlining declines because the caller's and callee's local slots would
/// pass `u16::MAX` is reported with that reason. With fewer locals the same call is inlined.
#[test]
fn inlining_reports_running_out_of_local_slots() {
    let not_inlined = |longs: usize| {
        let locals: String = (0..longs)
            .map(|i| format!("        long a{i};\n"))
            .collect();
        let source = format!(
            "public class ManyLocals {{
    static int add(int x, int y) {{
        int t = 0;
        for (int k = 0; k < y; k++) {{
            t += x;
        }}
        return t;
    }}
    static int run(int n) {{
{locals}        int r = n;
        for (int i = 1; i < 4; i++) {{
            r += add(r, i);
        }}
        return r;
    }}
    public static void main(String[] args) {{
        System.out.println(run(41));
    }}
}}
"
        );
        let dir = TempDir::new().expect("failed to create temp dir");
        let path = dir.path().join("ManyLocals.java");
        fs::write(&path, &source).expect("write generated source");
        let (_out, class_paths) = compile_java_sources(&[path], &[]);
        let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
        let report = check_reachable_program_performance_with_stdlib(
            &binaries,
            stdlib_classes(),
            "ManyLocals",
        )
        .expect("performance check succeeds");
        let lines: Vec<String> = source.lines().map(str::to_owned).collect();
        let line = line_of(&lines, "r += add(r, i);");
        analyzed(&report)
            .program_findings
            .iter()
            .filter(|f| f.kind == PerfKind::CallNotInlined && f.location.line == Some(line))
            .map(|f| f.blocker.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        not_inlined(32766),
        vec![Some(Blocker::Inline(InlineBlocker::OutOfLocalSlots))]
    );
    assert_eq!(not_inlined(100), Vec::new());
}

/// A call whose callee fits in the caller's budget, but whose callee's own inlinable calls do
/// not fit after it, is left a call: inlined, the copy would strand those calls. Kept, the callee
/// inlines them itself. With room for all of them, everything is inlined.
#[test]
fn inlining_refuses_a_callee_whose_calls_would_be_stranded() {
    // `outer` passes a method reference to `twice`. Two lambdas reach `twice`, so its call to
    // `applyAsInt` is resolved only after the first round inlines `twice` into `outer`, where the
    // receiver's class is known. The second round then finds `outer` holding an inlinable call.
    // In the first round `run` spends its 16 inlines on the deeper calls to `tiny`, so it meets
    // `outer` only in the second. Each padding statement adds a fixed number of operations to
    // `run`.
    let findings_at = |padding: usize| {
        let pad: String = (0..padding)
            .map(|i| format!("        s = s * {} + {};\n", 2 * i + 3, i))
            .collect();
        let source = format!(
            "import java.util.function.IntUnaryOperator;

public class StrandEdge {{
    public static void main(String[] args) {{
        System.out.println(run(41) + twice(x -> x + 7, args.length));
    }}
    static int run(int n) {{
        int s = n;
{pad}        for (int i = 0; i < n; i++) {{
            s += outer(i);
            for (int j = 0; j < i; j++) {{
                s += tiny(j) ^ tiny(j + 1) ^ tiny(j + 2) ^ tiny(j + 3);
                s += tiny(j + 4) ^ tiny(j + 5) ^ tiny(j + 6) ^ tiny(j + 7);
                s += tiny(j + 8) ^ tiny(j + 9) ^ tiny(j + 10) ^ tiny(j + 11);
                s += tiny(j + 12) ^ tiny(j + 13) ^ tiny(j + 14) ^ tiny(j + 15);
            }}
        }}
        return s;
    }}
    static int tiny(int x) {{
        return x + 1;
    }}
    static int outer(int x) {{
        return twice(StrandEdge::leaf, x) - 2;
    }}
    static int twice(IntUnaryOperator f, int x) {{
        return f.applyAsInt(x) + 1;
    }}
    static int leaf(int x) {{
        int a = x * 3 + 1;
        a ^= a >>> 7;
        a = a * 31 + x;
        a ^= a << 5;
        a = a * 17 + 11;
        a ^= a >>> 3;
        return a;
    }}
}}
"
        );
        let dir = TempDir::new().expect("failed to create temp dir");
        let path = dir.path().join("StrandEdge.java");
        fs::write(&path, &source).expect("write generated source");
        let (_out, class_paths) = compile_java_sources(&[path], &[]);
        let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
        let report = check_reachable_program_performance_with_stdlib(
            &binaries,
            stdlib_classes(),
            "StrandEdge",
        )
        .expect("performance check succeeds");
        let lines: Vec<String> = source.lines().map(str::to_owned).collect();
        let at = |text: &str| {
            let line = line_of(&lines, text);
            analyzed(&report)
                .program_findings
                .iter()
                .filter(|f| f.kind == PerfKind::CallNotInlined && f.location.line == Some(line))
                .map(|f| f.blocker.clone())
                .collect::<Vec<_>>()
        };
        [
            at("s += outer(i);"),
            at("return twice(StrandEdge::leaf, x) - 2;"),
            at("return f.applyAsInt(x) + 1;"),
        ]
    };
    // With room for everything, nothing is left a call.
    assert_eq!(findings_at(0), [vec![], vec![], vec![]]);

    // `outer` fits, but the call it holds does not fit after it. The window is 41 to 45.
    let [run, outer, twice] = findings_at(STRAND_EDGE_PADDING);
    assert!(
        matches!(
            run.as_slice(),
            [Some(Blocker::Inline(
                InlineBlocker::WouldStrandCalleeCalls {
                    stranded_calls: 1,
                    ..
                }
            ))]
        ),
        "{run:?}"
    );
    assert_eq!((outer, twice), (vec![], vec![]));

    // `outer` itself does not fit, which is the older reason.
    let [run, ..] = findings_at(70);
    assert!(
        matches!(
            run.as_slice(),
            [Some(Blocker::Inline(InlineBlocker::CallerTooLarge { .. }))]
        ),
        "{run:?}"
    );
}

/// Padding statements that put `StrandEdge.run` in the middle of the window where `outer` fits
/// but the call it holds does not.
const STRAND_EDGE_PADDING: usize = 43;

/// A call in a loop names the limit that refused it: the larger one for a callee that calls
/// nothing, and the usual one for a callee with a call.
#[test]
fn an_uninlined_call_in_a_loop_names_the_limit_of_its_callee() {
    // One block a case, and few operations.
    let cases = |count: usize| {
        let arms: String = (0..count)
            .map(|i| format!("            case {i} -> {};\n", i * 7 + 1))
            .collect();
        format!("        x = switch (x) {{\n{arms}            default -> 0;\n        }};\n")
    };
    let source = format!(
        "public class OftenLimits {{
    static int leaf(int x) {{
{wide}        return x;
    }}
    static int inRange(int x) {{
{middle}        return x;
    }}
    static int caller(int x) {{
{middle}        return down(x);
    }}
    static int down(int x) {{
        return x <= 0 ? 0 : down(x - 1) + 1;
    }}
    public static void main(String[] args) {{
        int s = 0;
        for (int i = 0; i < 100; i++) {{
            s += leaf(i);
            s += inRange(i);
            s += caller(i);
        }}
        System.out.println(s);
    }}
}}
",
        wide = cases(21),
        middle = cases(10),
    );
    let dir = TempDir::new().expect("failed to create temp dir");
    let path = dir.path().join("OftenLimits.java");
    fs::write(&path, &source).expect("write generated source");
    let (_out, class_paths) = compile_java_sources(&[path], &[]);
    let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let report =
        check_reachable_program_performance_with_stdlib(&binaries, stdlib_classes(), "OftenLimits")
            .expect("performance check succeeds");
    let lines: Vec<String> = source.lines().map(str::to_owned).collect();
    let at = |text: &str| {
        let line = line_of(&lines, text);
        analyzed(&report)
            .program_findings
            .iter()
            .filter(|f| f.kind == PerfKind::CallNotInlined && f.location.line == Some(line))
            .map(|f| f.blocker.clone())
            .collect::<Vec<_>>()
    };
    let too_many_blocks = |limit: usize, found: Vec<Option<Blocker>>| {
        assert!(
            matches!(
                found.as_slice(),
                [Some(Blocker::Inline(InlineBlocker::CalleeTooManyBlocks {
                    limit: named,
                    ..
                }))] if *named == limit
            ),
            "limit {limit}: {found:?}"
        );
    };
    too_many_blocks(20, at("s += leaf(i);"));
    assert_eq!(at("s += inRange(i);"), Vec::new());
    too_many_blocks(8, at("s += caller(i);"));
}

/// What a callee would inline compiled alone includes a larger callee in its own loop, so a
/// caller without room for both leaves the callee a call. `run` comes first, so it is inlined
/// into before `inner` is.
#[test]
fn inlining_reserves_room_for_a_larger_callee_in_a_callees_loop() {
    let cases: String = (0..10)
        .map(|i| format!("            case {i} -> {};\n", i * 7 + 1))
        .collect();
    // Each statement adds four operations: this many leave room for `inner`, not for `leaf` too.
    let padding: String = (0..92)
        .map(|i| format!("        s = s * {} + {i};\n", 2 * i + 3))
        .collect();
    let source = format!(
        "public class StrandLoop {{
    static int run(int n) {{
        int s = n;
{padding}        return s + inner(n);
    }}
    static int inner(int n) {{
        int s = 0;
        for (int i = 0; i < n; i++) {{
            s += leaf(i);
        }}
        return s;
    }}
    static int leaf(int x) {{
        x = switch (x) {{
{cases}            default -> 0;
        }};
        return x;
    }}
    public static void main(String[] args) {{
        System.out.println(run(41));
    }}
}}
"
    );
    let dir = TempDir::new().expect("failed to create temp dir");
    let path = dir.path().join("StrandLoop.java");
    fs::write(&path, &source).expect("write generated source");
    let (_out, class_paths) = compile_java_sources(&[path], &[]);
    let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let report =
        check_reachable_program_performance_with_stdlib(&binaries, stdlib_classes(), "StrandLoop")
            .expect("performance check succeeds");
    let findings = &analyzed(&report).program_findings;
    assert!(
        findings.iter().all(|f| f.kind != PerfKind::CallNotInlined),
        "{findings:#?}"
    );
}

fn analyzed(report: &CheckReport) -> &PerformanceReport {
    match &report.performance {
        Some(PerformanceSection::Analyzed(perf)) => perf,
        other => panic!("expected an analyzed performance section, got {other:?}"),
    }
}

fn finding_at(perf: &PerformanceReport, kind: PerfKind, line: u32) -> &PerfFinding {
    let found: Vec<&PerfFinding> = perf
        .program_findings
        .iter()
        .filter(|f| f.kind == kind && f.location.line == Some(line))
        .collect();
    assert_eq!(found.len(), 1, "expected one {kind} finding at line {line}");
    found[0]
}

/// The line of the one source line containing `text`.
fn line_of(lines: &[String], text: &str) -> u32 {
    let found: Vec<usize> = (0..lines.len())
        .filter(|&i| lines[i].contains(text))
        .collect();
    assert_eq!(found.len(), 1, "expected one line containing {text:?}");
    found[0] as u32 + 1
}

/// A method inlined into its one call leaves no finding that says it is not, or that what was
/// passed to it escapes, also in the copies that are left without a caller. A method with two
/// calls keeps both findings.
#[test]
fn a_method_inlined_into_its_one_call_has_no_finding_that_says_otherwise() {
    let filler: String = (0..14)
        .map(|i| {
            format!(
                "        h = h * {} + p.a;\n        h ^= h >>> {};\n",
                31 + 2 * i,
                i + 3
            )
        })
        .collect();
    let source = format!(
        "\
public class SoleCallerFindings {{
    // Too large for a frame, so that one passed to a call has to be allocated.
    record P(int a, int b, long c, long d, long e, long f, long g, long h) {{
        P(int a, int b) {{
            this(a, b, 0, 0, 0, 0, 0, 0);
        }}
    }}
    static int once(P p) {{
        int h = p.b;
{filler}        return h;
    }}
    static int twice(P p) {{
        int h = p.a;
{filler}        return h;
    }}
    static int run(int n) {{
        int s = 0;
        for (int i = 0; i < n; i++) {{
            s += once(new P(i, s));
            s += twice(new P(s, 1));
            s += twice(new P(s, 2));
        }}
        return s;
    }}
    public static void main(String[] args) {{
        System.out.println(run(args.length + 100));
    }}
}}
"
    );
    let dir = TempDir::new().expect("failed to create temp dir");
    let path = dir.path().join("SoleCallerFindings.java");
    fs::write(&path, &source).expect("write generated source");
    let (_out, class_paths) = compile_java_sources(&[path], &[]);
    let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let report = check_reachable_program_performance_with_stdlib(
        &binaries,
        stdlib_classes(),
        "SoleCallerFindings",
    )
    .expect("performance check succeeds");
    let lines: Vec<String> = source.lines().map(str::to_owned).collect();
    let kinds_at = |text: &str| {
        let line = line_of(&lines, text);
        analyzed(&report)
            .program_findings
            .iter()
            .filter(|f| f.location.line == Some(line))
            .map(|f| f.kind)
            .collect::<Vec<_>>()
    };
    assert_eq!(kinds_at("s += once(new P(i, s));"), []);
    for text in ["s += twice(new P(s, 1));", "s += twice(new P(s, 2));"] {
        let kinds = kinds_at(text);
        assert!(kinds.contains(&PerfKind::CallNotInlined), "{kinds:?}");
        assert!(kinds.contains(&PerfKind::AllocationEscapes), "{kinds:?}");
    }
}

/// Every program finding of the paired fixture is on a line whose `perf:` comment lists its
/// kind, and every listed kind is found there. Each optimized method of a pair has no comment,
/// so it must produce nothing.
#[test]
fn performance_findings_match_paired_fixtures() {
    let (report, lines) = perf_pairs_report();
    let perf = analyzed(&report);

    let mut expected: Vec<(u32, String)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some((_, kinds)) = line.split_once("// perf:") {
            for kind in kinds.split_whitespace() {
                expected.push((idx as u32 + 1, kind.to_owned()));
            }
        }
    }
    expected.sort();
    let mut actual: Vec<(u32, String)> = perf
        .program_findings
        .iter()
        .map(|f| {
            let line = f.location.line.expect("fixture classes have line tables");
            (line, f.kind.to_string())
        })
        .collect();
    actual.sort();
    assert_eq!(actual, expected, "findings:\n{:#?}", perf.program_findings);

    let escape = finding_at(
        perf,
        PerfKind::AllocationEscapes,
        line_of(&lines, "new Pair(i, i + 1); // perf"),
    );
    match &escape.blocker {
        Some(Blocker::Escape { use_kind, at }) => {
            assert_eq!(
                *use_kind,
                EscapeUse::StoredInStaticField {
                    owner: "PerfPairs".to_owned(),
                    name: "sink".to_owned()
                }
            );
            assert_eq!(at.line, Some(line_of(&lines, "sink = p;")));
        }
        other => panic!("unexpected escape blocker {other:?}"),
    }

    let dispatch = finding_at(
        perf,
        PerfKind::CallNotDevirtualized,
        line_of(&lines, "s.area()"),
    );
    assert_eq!(
        dispatch.blocker,
        Some(Blocker::Devirt(DevirtBlocker::SeveralTargets {
            targets: vec!["PerfPairs$Rect".to_owned(), "PerfPairs$Sq".to_owned()]
        }))
    );

    let inline = finding_at(
        perf,
        PerfKind::CallNotInlined,
        line_of(&lines, "guarded(i)"),
    );
    assert_eq!(
        inline.blocker,
        Some(Blocker::Inline(InlineBlocker::CalleeHasExceptionFlow))
    );

    let in_try = finding_at(
        perf,
        PerfKind::CallNotInlined,
        line_of(&lines, "t += checked(i); // perf"),
    );
    assert_eq!(
        in_try.blocker,
        Some(Blocker::Inline(InlineBlocker::InsideTryBlock))
    );

    let never = finding_at(
        perf,
        PerfKind::CallNotInlined,
        line_of(&lines, "fail(i) : i; // perf"),
    );
    assert_eq!(
        never.blocker,
        Some(Blocker::Inline(InlineBlocker::CalleeNeverReturns))
    );

    let bounds_line = lines
        .iter()
        .position(|l| l.trim() == "t += a[i]; // perf: BoundsCheckInLoop")
        .expect("boundsMissed's access") as u32
        + 1;
    let bounds = finding_at(perf, PerfKind::BoundsCheckInLoop, bounds_line);
    assert_eq!(
        bounds.blocker,
        Some(Blocker::Bounds(BoundsBlocker::CounterNotComparedWithLength))
    );

    let repeated = finding_at(
        perf,
        PerfKind::RepeatedLoad,
        line_of(&lines, "t += b.v; // perf: RepeatedLoad"),
    );
    match &repeated.blocker {
        Some(Blocker::Load { killer, at }) => {
            assert_eq!(
                *killer,
                LoadKiller::FieldStore {
                    owner: "PerfPairs$Box".to_owned(),
                    name: "v".to_owned()
                }
            );
            assert_eq!(at.line, Some(line_of(&lines, "other.v = i;")));
        }
        other => panic!("unexpected load blocker {other:?}"),
    }

    let after_init = finding_at(
        perf,
        PerfKind::RepeatedLoad,
        line_of(&lines, "t -= b.v; // perf: RepeatedLoad"),
    );
    match &after_init.blocker {
        Some(Blocker::Load { killer, at }) => {
            assert_eq!(
                *killer,
                LoadKiller::ClassInit {
                    class: "PerfPairs$Tally".to_owned()
                }
            );
            assert_eq!(at.line, Some(line_of(&lines, "t += Tally.count;")));
        }
        other => panic!("unexpected load blocker {other:?}"),
    }

    let cast = finding_at(
        perf,
        PerfKind::CastInLoop,
        line_of(&lines, "((Box) o).v; // perf"),
    );
    assert_eq!(cast.blocker, Some(Blocker::Cast(CastBlocker::TypeUnknown)));

    // `helper` runs in its own body and inlined twice into `twoHelpers`, so its bounds finding
    // counts three places. Every call of `twoHelpers` passes a non-null array, so its parameter
    // is proven and the two inlined copies keep no null check; `helper`'s own parameter comes
    // from that parameter, which the facts do not chain through, so its body keeps one.
    let helper_line = line_of(&lines, "// perf: BoundsCheckInLoop NullCheckInLoop");
    assert_eq!(
        finding_at(perf, PerfKind::BoundsCheckInLoop, helper_line).copies,
        3
    );
    assert_eq!(
        finding_at(perf, PerfKind::NullCheckInLoop, helper_line).copies,
        1
    );

    // `make`'s allocation is returned in its own body and stored in a static where inlined: one
    // finding, at the loop depth of the inlined copy.
    let made = finding_at(
        perf,
        PerfKind::AllocationEscapes,
        line_of(&lines, "return new Box(v); // perf"),
    );
    assert_eq!((made.copies, made.loop_depth), (2, 1));

    // Findings are ordered by loop depth, deepest first.
    let depths: Vec<u32> = perf.program_findings.iter().map(|f| f.loop_depth).collect();
    assert!(depths.windows(2).all(|w| w[0] >= w[1]), "{depths:?}");

    // The library's findings are summarized, and its Unoptimized sites counted.
    assert!(!perf.library_summary.is_empty());
    assert!(
        perf.unoptimized_demand
            .iter()
            .any(|d| d.kind == PerfKind::InterfaceCall)
    );

    let text = report.format_text();
    assert!(text.contains("\nPerformance:\n"));
    assert!(text.contains("(runs in 3 places after inlining)"));
    let json: serde_json::Value = serde_json::from_str(&report.format_json()).unwrap();
    assert_eq!(json["performance"]["status"], "analyzed");
}

/// Without the performance flag, the report has no performance section in either format.
#[test]
fn performance_section_is_absent_unless_asked_for() {
    let source = workspace_root()
        .join("tests")
        .join("perf")
        .join("PerfPairs.java");
    let (_dir, class_paths) = compile_java_sources(&[source], &[]);
    let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "PerfPairs")
            .expect("check succeeds");
    assert!(report.performance.is_none());
    assert!(!report.format_text().contains("Performance"));
    let json: serde_json::Value = serde_json::from_str(&report.format_json()).unwrap();
    assert!(json.get("performance").is_none());
}

/// A program that does not compile cannot be optimized, so the performance check does not run.
#[test]
fn performance_check_does_not_run_on_a_program_that_does_not_compile() {
    let tmp = TempDir::new().expect("temp dir");
    let src = tmp.path().join("Rejected.java");
    fs::write(
        &src,
        "public class Rejected {\n    public static void main(String[] args) {\n        System.out.println(Character.getName(65).length());\n    }\n}\n",
    )
    .unwrap();
    let (_dir, class_paths) = compile_java_sources(&[src], &[]);
    let binaries: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let report =
        check_reachable_program_performance_with_stdlib(&binaries, stdlib_classes(), "Rejected")
            .expect("check succeeds");
    match report.performance {
        Some(PerformanceSection::NotRun {
            unsupported_findings,
        }) => assert!(unsupported_findings > 0),
        other => panic!("expected NotRun, got {other:?}"),
    }
}

/// The subtype index answers what walking the hierarchy answers, for every pair of classes in
/// the whole standard library, its built-in classes and its synthesized lambda classes.
#[test]
fn subtype_index_matches_the_hierarchy_walk_over_the_whole_library() {
    let ctx = &mut pliron::context::Context::new();
    let lifted = brolga_frontend::lift_program_bytes_for_check(ctx, stdlib_classes())
        .expect("the standard library lifts");
    let meta = &lifted.metadata;
    let mut names: Vec<&str> = meta.classes.iter().map(|c| c.name.as_str()).collect();
    assert!(
        names.len() > 500,
        "expected the whole library, got {} classes",
        names.len()
    );

    // Queries can name types the metadata lacks.
    names.extend(["[I", "[Ljava/lang/Object;", "missing/Class"]);
    for &class in &names {
        assert_eq!(
            meta.transitive_interfaces(class),
            meta.transitive_interfaces_by_walk(class),
            "interfaces of {class}"
        );
        let index: Vec<&str> = meta
            .concrete_subtypes(class)
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        let walk: Vec<&str> = meta
            .concrete_subtypes_by_walk(class)
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(index, walk, "concrete subtypes of {class}");
        for &sup in &names {
            assert_eq!(
                meta.is_subtype(class, sup),
                meta.is_subtype_by_walk(class, sup),
                "{class} <: {sup}"
            );
        }
    }
}

/// The deep review's reproducer: `makeBad` runs `Object.<init>` on a `new Box` instead of
/// `Box.<init>`, so `Box`'s constructor never runs on that object. The JVM's verifier rejects
/// the class ("Call to wrong <init> method"); the frontend refuses the method with a finding
/// rather than let the field analysis prove `Box.value` non-null for an object that holds null.
#[test]
fn another_class_constructor_on_a_new_object_is_a_finding() {
    use ristretto_classfile::{
        ClassFile,
        attributes::{Attribute, Instruction},
    };

    let src = TempDir::new().expect("temp dir");
    let sources = [
        (
            "Box.java",
            "public final class Box { public final String value; \
             public Box() { this.value = \"ok\"; } }",
        ),
        (
            "GoodFactory.java",
            "public final class GoodFactory { static Box makeGood() { return new Box(); } }",
        ),
        (
            "BadInitMain.java",
            "public final class BadInitMain { static Box makeBad() { return new Box(); } \
             public static void main(String[] args) { \
             System.out.println(\"good=\" + GoodFactory.makeGood().value.length()); \
             Box b = makeBad(); System.out.println(\"bad null=\" + (b.value == null)); } }",
        ),
    ];
    let paths: Vec<PathBuf> = sources
        .iter()
        .map(|(name, text)| {
            let path = src.path().join(name);
            fs::write(&path, text).expect("write source");
            path
        })
        .collect();
    let (_workdir, class_paths) = compile_java_sources(&paths, &[]);
    let mut program: Vec<Vec<u8>> = Vec::new();
    for path in &class_paths {
        let bytes = fs::read(path).expect("read class");
        if path.file_name().and_then(|n| n.to_str()) != Some("BadInitMain.class") {
            program.push(bytes);
            continue;
        }
        let mut class = ClassFile::from_bytes(&bytes).expect("parse BadInitMain");
        let object = class
            .constant_pool
            .add_class("java/lang/Object")
            .expect("constant pool");
        let object_init = class
            .constant_pool
            .add_method_ref(object, "<init>", "()V")
            .expect("constant pool");
        let utf8 = |class: &ClassFile, i: u16| {
            class
                .constant_pool
                .try_get_utf8(i)
                .expect("a name")
                .to_rust_string()
        };
        let make_bad = class
            .methods
            .iter()
            .position(|m| utf8(&class, m.name_index) == "makeBad")
            .expect("makeBad");
        let Some(Attribute::Code { code, .. }) = class.methods[make_bad]
            .attributes
            .iter_mut()
            .find(|a| matches!(a, Attribute::Code { .. }))
        else {
            panic!("makeBad has no code");
        };
        assert!(
            matches!(
                code.as_slice(),
                [
                    Instruction::New(_),
                    Instruction::Dup,
                    Instruction::Invokespecial(_),
                    Instruction::Areturn
                ]
            ),
            "{code:?}"
        );
        code[2] = Instruction::Invokespecial(object_init);
        let mut patched = Vec::new();
        class.to_bytes(&mut patched).expect("serialize");
        program.push(patched);
    }
    let report =
        check_reachable_program_bytes_with_stdlib(&program, stdlib_classes(), "BadInitMain")
            .expect("check runs");
    let kinds: Vec<&FindingKind> = all_program_findings(&report)
        .into_iter()
        .map(|f| &f.kind)
        .collect();
    assert_eq!(
        kinds,
        [&FindingKind::ObjectUsedBeforeConstructor {
            class: "Box".to_owned()
        }]
    );
}

#[test]
fn throws_query_matches_jvm_evidence_and_paired_eliminations() {
    use std::collections::BTreeMap;

    let fixture = workspace_root().join("tests/fixtures/ThrowsQueryCases.java");
    let (workdir, _class_paths) = compile_java_sources(&[fixture], &[]);

    // Run on OpenJDK 25 to record the exact runtime exception classes observed on the JVM.
    let jvm_out = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("ThrowsQueryCases")
        .output()
        .expect("run java ThrowsQueryCases");
    assert!(
        jvm_out.status.success(),
        "JVM fixture failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&jvm_out.stdout),
        String::from_utf8_lossy(&jvm_out.stderr)
    );
    let jvm_stdout = String::from_utf8(jvm_out.stdout).expect("utf8 jvm stdout");
    assert!(
        jvm_stdout.lines().any(|l| l == "OK warm_ok"),
        "expected warm_ok on JVM:\n{jvm_stdout}"
    );

    let mut jvm_observed: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for line in jvm_stdout.lines() {
        if let Some(rest) = line.strip_prefix("THREW ") {
            let (method, exc) = rest
                .split_once('=')
                .unwrap_or_else(|| panic!("bad THREW line: {line}"));
            let list = jvm_observed.entry(method.to_owned()).or_default();
            if !list.iter().any(|e| e == exc) {
                list.push(exc.to_owned());
            }
        }
    }
    assert!(
        jvm_observed.len() >= 25,
        "expected at least 25 throwing probe methods from JVM, got {}",
        jvm_observed.len()
    );

    let cli = env!("CARGO_BIN_EXE_brolgac");
    let run_cli = |extra: &[&str]| -> std::process::Output {
        Command::new(cli)
            .arg("--no-project")
            .arg("--check")
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(workdir.path())
            .arg("--main")
            .arg("ThrowsQueryCases")
            .args(extra)
            .output()
            .expect("run brolgac --check --throws")
    };

    // 1. `--throws-all` covers every user method in deterministic sorted order.
    let all_out = run_cli(&["--throws-all"]);
    assert!(
        all_out.status.success(),
        "--throws-all failed: {}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let all_json: serde_json::Value =
        serde_json::from_slice(&all_out.stdout).expect("valid JSON from --throws-all");
    assert_eq!(all_json["schema_version"], THROWS_JSON_SCHEMA_VERSION);
    assert_eq!(all_json["status"], "ok");
    assert_eq!(all_json["query"]["kind"], "program_methods");
    assert_eq!(all_json["analysis_scope"]["kind"], "whole_program");
    let scope_note = all_json["analysis_scope"]["note"].as_str().unwrap_or("");
    assert!(
        scope_note.contains("ThrowsQueryCases") && scope_note.contains("closed-world"),
        "analysis_scope.note should describe the closed-world whole-program claim: {scope_note}"
    );
    assert_eq!(
        all_json["runtime_errors"]["excluded_implicit"],
        serde_json::json!(["java/lang/OutOfMemoryError", "java/lang/StackOverflowError"])
    );
    let rt_note = all_json["runtime_errors"]["note"].as_str().unwrap_or("");
    assert!(
        rt_note.contains("NoClassDefFoundError")
            && rt_note.contains("OutOfMemoryError")
            && rt_note.contains("StackOverflowError"),
        "runtime_errors.note should state the follow-on NoClassDefFoundError policy: {rt_note}"
    );

    let methods = all_json["methods"].as_array().expect("methods array");
    let keys: Vec<(&str, &str, &str)> = methods
        .iter()
        .map(|m| {
            (
                m["class"].as_str().unwrap(),
                m["method"].as_str().unwrap(),
                m["descriptor"].as_str().unwrap(),
            )
        })
        .collect();
    assert!(
        keys.windows(2).all(|w| w[0] <= w[1]),
        "methods must be stably sorted: {keys:?}"
    );

    let find_method = |name: &str| -> &serde_json::Value {
        methods
            .iter()
            .find(|m| m["class"] == "ThrowsQueryCases" && m["method"] == name)
            .unwrap_or_else(|| panic!("method ThrowsQueryCases.{name} missing from --throws-all"))
    };
    let exc_classes = |m: &serde_json::Value| -> Vec<String> {
        let excs = m["exceptions"].as_array().expect("exceptions array");
        let names: Vec<String> = excs
            .iter()
            .map(|e| e["class"].as_str().unwrap().to_owned())
            .collect();
        assert!(
            names.windows(2).all(|w| w[0] < w[1]),
            "exceptions must be sorted and unique: {names:?}"
        );
        names
    };

    // 2. JVM-derived soundness assertions: every exception observed by running `ThrowsQueryCases`
    // on OpenJDK 25 must appear in `--throws-all` with non-empty reasons and source lines.
    assert!(
        jvm_observed.contains_key("twoCastThrow")
            && jvm_observed["twoCastThrow"].len() >= 3
            && jvm_observed.contains_key("oneCastThrowCastFirst")
            && jvm_observed["oneCastThrowCastFirst"].len() >= 2
            && jvm_observed.contains_key("oneCastThrowUncastFirst")
            && jvm_observed["oneCastThrowUncastFirst"].len() >= 2
            && jvm_observed.contains_key("catchTwoCastRethrow")
            && jvm_observed["catchTwoCastRethrow"].len() >= 2
            && jvm_observed.contains_key("fieldThrow")
            && jvm_observed.contains_key("callResultThrow")
            && jvm_observed.contains_key("localSlotThrow")
            && jvm_observed.contains_key("bridgeMethodBadCast")
            && jvm_observed.contains_key("enumConstantsInit")
            && jvm_observed.contains_key("multiCatchNarrows")
            && jvm_observed.contains_key("nestedTryOuterCatchesInnerAndHandler"),
        "JVM probe output missing expected new cases: {jvm_observed:?}"
    );
    for (method, observed_excs) in &jvm_observed {
        let from_all = find_method(method);
        let reported = exc_classes(from_all);
        for exc in observed_excs {
            assert!(
                reported.contains(exc),
                "method ThrowsQueryCases.{method} threw {exc} on OpenJDK 25, \
                 but --throws-all reported {reported:?}"
            );
            let entry = from_all["exceptions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["class"] == exc.as_str())
                .unwrap();
            let reasons = entry["reasons"].as_array().unwrap();
            assert!(!reasons.is_empty(), "{method} -> {exc} had empty reasons");
            for r in reasons {
                assert!(
                    r["site"]["line"].as_u64().is_some(),
                    "{method} -> {exc} reason missing source line: {r}"
                );
            }
        }
    }

    // Spot-check single-method `--throws` matches `--throws-all` and verify reason kinds.
    let reason_checks: &[(&str, &str, &str, Option<&str>)] = &[
        (
            "explicitCustomException",
            "ThrowsQueryCases$CustomChecked",
            "explicit_throw",
            None,
        ),
        (
            "explicitAssertionError",
            "java/lang/AssertionError",
            "explicit_throw",
            None,
        ),
        (
            "implicitNullField",
            "java/lang/NullPointerException",
            "implicit_check",
            Some("null"),
        ),
        (
            "implicitBounds",
            "java/lang/ArrayIndexOutOfBoundsException",
            "implicit_check",
            Some("bounds"),
        ),
        (
            "implicitCast",
            "java/lang/ClassCastException",
            "implicit_check",
            Some("cast"),
        ),
        (
            "implicitArrayStore",
            "java/lang/ArrayStoreException",
            "implicit_check",
            Some("array_store"),
        ),
        (
            "implicitDivZero",
            "java/lang/ArithmeticException",
            "implicit_check",
            Some("arithmetic"),
        ),
        (
            "implicitNegativeSize",
            "java/lang/NegativeArraySizeException",
            "implicit_check",
            Some("negative_size"),
        ),
        (
            "classInitWrapsRuntime",
            "java/lang/ExceptionInInitializerError",
            "class_init",
            None,
        ),
        (
            "classInitWrapsRuntime",
            "java/lang/NoClassDefFoundError",
            "class_init",
            None,
        ),
        (
            "classInitPropagatesError",
            "ThrowsQueryCases$CustomError",
            "class_init",
            None,
        ),
        (
            "classInitPropagatesError",
            "java/lang/NoClassDefFoundError",
            "class_init",
            None,
        ),
        (
            "runtimeParseDouble",
            "java/lang/NumberFormatException",
            "runtime_native",
            None,
        ),
        (
            "virtualCallThrows",
            "ThrowsQueryCases$CustomUnchecked",
            "call",
            None,
        ),
        (
            "interfaceCallThrows",
            "java/lang/ArithmeticException",
            "call",
            None,
        ),
        (
            "bridgeMethodBadCast",
            "java/lang/ClassCastException",
            "call",
            None,
        ),
        (
            "enumConstantsInit",
            "java/lang/ExceptionInInitializerError",
            "class_init",
            None,
        ),
        (
            "enumConstantsInit",
            "java/lang/NoClassDefFoundError",
            "class_init",
            None,
        ),
    ];
    for &(method, exc, expected_kind, expected_check) in reason_checks {
        let query = format!("ThrowsQueryCases.{method}");
        let single_out = run_cli(&["--throws", &query]);
        assert!(
            single_out.status.success(),
            "--throws {query} failed: {}",
            String::from_utf8_lossy(&single_out.stderr)
        );
        let single_json: serde_json::Value =
            serde_json::from_slice(&single_out.stdout).expect("valid single JSON");
        assert_eq!(single_json["schema_version"], THROWS_JSON_SCHEMA_VERSION);
        assert_eq!(single_json["status"], "ok");
        assert_eq!(single_json["methods"][0], *find_method(method));
        let entry = single_json["methods"][0]["exceptions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["class"] == exc)
            .unwrap_or_else(|| panic!("{method} missing {exc}"));
        let reasons = entry["reasons"].as_array().unwrap();
        assert!(
            reasons.iter().any(|r| {
                r["kind"] == expected_kind && expected_check.is_none_or(|c| r["check"] == c)
            }),
            "{method} -> {exc}: expected reason {expected_kind}/{expected_check:?}, got {reasons:?}"
        );
    }

    // 3. Stated precision assertions (not JVM-derived: running a method normally on one input
    // cannot prove it never throws). Eliminated implicit checks, fully caught exceptions, pure
    // class init, and non-throwing recursive cycles must report empty exception sets.
    for empty_method in [
        "noThrowPureMath",
        "noThrowEliminatedNull",
        "noThrowEliminatedBounds",
        "noThrowEliminatedCast",
        "noThrowEliminatedArrayStore",
        "noThrowCaughtExact",
        "noThrowCaughtSuper",
        "noThrowPureClinit",
        "noThrowRecA",
        "noThrowRecB",
    ] {
        let reported = exc_classes(find_method(empty_method));
        assert!(
            reported.is_empty(),
            "paired must-not-appear method {empty_method} reported unexpected exceptions: {reported:?}"
        );
    }

    // 4. Stated catch-narrowing and finally precision assertions (complementing the positive
    // JVM-derived escaping classes checked in step 2).
    for narrow_method in [
        "catchWrapOther",
        "tryCatchFinallySharedHandler",
        "catchNarrowLeavesSibling",
        "multiCatchNarrows",
    ] {
        let reported = exc_classes(find_method(narrow_method));
        assert!(
            reported.contains(&"ThrowsQueryCases$CustomChecked".to_owned()),
            "{narrow_method} must include CustomChecked: {reported:?}"
        );
        assert!(
            !reported.contains(&"ThrowsQueryCases$CustomUnchecked".to_owned()),
            "{narrow_method} caught CustomUnchecked and must not report it: {reported:?}"
        );
    }
    assert!(
        !exc_classes(find_method("multiCatchNarrows"))
            .contains(&"ThrowsQueryCases$CustomAltUnchecked".to_owned()),
        "multiCatchNarrows caught CustomAltUnchecked and must not report it"
    );
    let nested_reported = exc_classes(find_method("nestedTryOuterCatchesInnerAndHandler"));
    assert!(
        nested_reported.contains(&"ThrowsQueryCases$CustomAltChecked".to_owned()),
        "nestedTryOuterCatchesInnerAndHandler must include CustomAltChecked: {nested_reported:?}"
    );
    assert!(
        !nested_reported.contains(&"ThrowsQueryCases$CustomUnchecked".to_owned())
            && !nested_reported.contains(&"ThrowsQueryCases$CustomChecked".to_owned()),
        "nestedTryOuterCatchesInnerAndHandler caught inner and handler exceptions: {nested_reported:?}"
    );
    assert_eq!(
        exc_classes(find_method("finallyPreserves")),
        vec!["ThrowsQueryCases$CustomUnchecked".to_owned()],
        "finally must not widen exception set"
    );
    // Stated precision check: `localSlotThrow` assigns only two fresh `new` exceptions, so it
    // should resolve without falling back to `Throwable` or adding spurious `NullPointerException`.
    assert_eq!(
        exc_classes(find_method("localSlotThrow")),
        vec![
            "ThrowsQueryCases$CustomChecked".to_owned(),
            "ThrowsQueryCases$CustomUnchecked".to_owned(),
        ],
        "localSlotThrow should resolve both assigned exception classes cleanly"
    );
}

#[test]
fn throws_query_cli_errors_and_disambiguation() {
    let fixture = workspace_root().join("tests/fixtures/ThrowsQueryCases.java");
    let (workdir, _class_paths) = compile_java_sources(&[fixture], &[]);
    let cli = env!("CARGO_BIN_EXE_brolgac");

    let run_cli = |extra: &[&str]| -> std::process::Output {
        Command::new(cli)
            .arg("--no-project")
            .arg("--check")
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(workdir.path())
            .arg("--main")
            .arg("ThrowsQueryCases")
            .args(extra)
            .output()
            .expect("run brolgac")
    };

    // Unknown method returns structured JSON error and exit code 1.
    let unknown = run_cli(&["--throws", "ThrowsQueryCases.doesNotExist"]);
    assert_eq!(unknown.status.code(), Some(1));
    let unknown_json: serde_json::Value =
        serde_json::from_slice(&unknown.stdout).expect("valid error JSON");
    assert_eq!(unknown_json["schema_version"], THROWS_JSON_SCHEMA_VERSION);
    assert_eq!(unknown_json["status"], "error");
    assert_eq!(unknown_json["error"]["kind"], "unknown_method");
    assert_eq!(
        unknown_json["error"]["query"],
        "ThrowsQueryCases.doesNotExist"
    );

    // Malformed query returns structured invalid_method_query error and exit code 1.
    let invalid = run_cli(&["--throws", "NotAMethodName"]);
    assert_eq!(invalid.status.code(), Some(1));
    let invalid_json: serde_json::Value =
        serde_json::from_slice(&invalid.stdout).expect("valid invalid JSON");
    assert_eq!(invalid_json["status"], "error");
    assert_eq!(invalid_json["error"]["kind"], "invalid_method_query");

    // Overloaded method without descriptor returns ambiguous_method with sorted candidates.
    let ambig = run_cli(&["--throws", "ThrowsQueryCases.overloaded"]);
    assert_eq!(ambig.status.code(), Some(1));
    let ambig_json: serde_json::Value =
        serde_json::from_slice(&ambig.stdout).expect("valid ambiguous JSON");
    assert_eq!(ambig_json["status"], "error");
    assert_eq!(ambig_json["error"]["kind"], "ambiguous_method");
    let descs: Vec<&str> = ambig_json["error"]["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["descriptor"].as_str().unwrap())
        .collect();
    assert_eq!(descs, vec!["(I)I", "(II)I"]);

    // Descriptor disambiguates cleanly.
    let one_arg = run_cli(&["--throws", "ThrowsQueryCases.overloaded(I)I"]);
    assert!(one_arg.status.success());
    let one_json: serde_json::Value =
        serde_json::from_slice(&one_arg.stdout).expect("valid disambiguated JSON");
    assert_eq!(one_json["status"], "ok");
    assert!(
        one_json["methods"][0]["exceptions"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let two_arg = run_cli(&["--throws", "ThrowsQueryCases.overloaded(II)I"]);
    assert!(two_arg.status.success());
    let two_json: serde_json::Value =
        serde_json::from_slice(&two_arg.stdout).expect("valid disambiguated JSON");
    assert_eq!(
        two_json["methods"][0]["exceptions"][0]["class"],
        "java/lang/ArithmeticException"
    );

    // Invalid flag combinations exit with status 2.
    let bad_combo = run_cli(&[
        "--throws",
        "ThrowsQueryCases.overloaded(I)I",
        "--throws-all",
    ]);
    assert_eq!(bad_combo.status.code(), Some(2));
    let bad_text = run_cli(&["--throws-all", "--format=text"]);
    assert_eq!(bad_text.status.code(), Some(2));
    let bad_perf = run_cli(&["--throws-all", "--perf"]);
    assert_eq!(bad_perf.status.code(), Some(2));

    // Unsupported program reports structured unsupported_program error.
    let src = TempDir::new().expect("temp dir");
    let bad_java = src.path().join("UnsupportedThrows.java");
    fs::write(
        &bad_java,
        "public class UnsupportedThrows { \
         public static void main(String[] args) throws Exception { \
             Class.forName(\"java.lang.String\"); \
         } }",
    )
    .expect("write UnsupportedThrows");
    let (bad_work, _) = compile_java_sources(&[bad_java], &[]);
    let unsup = Command::new(cli)
        .arg("--no-project")
        .arg("--check")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg("-cp")
        .arg(bad_work.path())
        .arg("--main")
        .arg("UnsupportedThrows")
        .arg("--throws-all")
        .output()
        .expect("run unsupported throws");
    assert_eq!(unsup.status.code(), Some(3));
    let unsup_json: serde_json::Value =
        serde_json::from_slice(&unsup.stdout).expect("valid unsupported JSON");
    assert_eq!(unsup_json["status"], "error");
    assert_eq!(unsup_json["error"]["kind"], "unsupported_program");
    assert!(
        unsup_json["error"]["unsupported_findings"]
            .as_u64()
            .unwrap()
            > 0
    );
}

/// The library's classes followed by `program`'s, as a compile takes them.
fn with_stdlib(program: &[Vec<u8>]) -> Vec<Vec<u8>> {
    stdlib_classes().iter().chain(program).cloned().collect()
}

/// A qualified enum label on an enum missing from the class path is an unresolved field, as a
/// read of the constant is, in check mode and in a compile alike.
#[test]
fn enum_label_of_a_missing_class_is_a_finding() {
    let fixture = workspace_root().join("tests/fixtures/findings/EnumLabelOfMissingClass.java");
    let (dir, class_paths) = compile_java_sources(&[fixture], &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(
        &binaries,
        stdlib_classes(),
        "EnumLabelOfMissingClass",
    )
    .expect("a missing enum is a finding, not a failure");
    let findings = all_program_findings(&report);
    let [finding] = findings[..] else {
        panic!("expected one finding: {findings:?}");
    };
    assert_eq!(
        finding.kind,
        brolga_frontend::FindingKind::UnresolvedField {
            owner: "java/lang/management/MemoryType".to_owned(),
            name: "HEAP".to_owned(),
            descriptor: "Ljava/lang/management/MemoryType;".to_owned(),
            is_static: true,
            missing_class: Some("java/lang/management/MemoryType".to_owned()),
        },
        "{finding}"
    );
    assert_eq!(
        (
            finding.location.class.as_str(),
            finding.location.method_name.as_str()
        ),
        ("EnumLabelOfMissingClass", "name"),
        "{finding}"
    );
    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("a missing enum is a finding, not a failure");
    assert!(
        all_program_findings(&whole).contains(&finding),
        "whole-input check reports the same finding: {:?}",
        all_program_findings(&whole)
    );
    let compiled = compile_error(&dir, &with_stdlib(&binaries), "EnumLabelOfMissingClass");
    assert_eq!(
        compiled.finding(),
        Some(finding),
        "a compile stops at the same finding: {compiled:?}"
    );
}

/// A program class that implements a library interface may rely on a default the JDK's version
/// of that interface has and this library's lacks. The fixture stands in for one with
/// `futureDefault`, which `RandomGenerator` does not declare. The entry selects no method, so the
/// call is a `MissingImplementation` finding, not a stub.
#[test]
fn an_entry_a_library_interface_may_fill_is_a_finding() {
    // Explanation example: a class implementing `I3` without `futureDefault` reaches this finding when `I3.futureDefault` is called.
    let (dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/staged/LibraryDefault"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "C3")
        .expect("a missing implementation is a finding, not a failure");
    let findings = all_program_findings(&report);
    let [finding] = findings[..] else {
        panic!("expected one finding: {findings:?}");
    };
    assert_eq!(
        finding.kind,
        FindingKind::MissingImplementation {
            class: "C3".to_owned(),
            owner: "I3".to_owned(),
            name: "futureDefault".to_owned(),
            descriptor: "(DD)Ljava/util/stream/DoubleStream;".to_owned(),
        },
        "{finding}"
    );
    let compiled = compile_error(&dir, &with_stdlib(&binaries), "C3");
    assert_eq!(
        compiled.finding(),
        Some(finding),
        "a compile stops at the same finding: {compiled:?}"
    );
}

/// An empty entry whose only library supertype is a marker interface is not a finding: a type
/// that declares nothing in this library cannot give the class an implementation in the JDK.
#[test]
fn an_entry_only_a_library_marker_interface_reaches_is_not_a_finding() {
    let (_dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/staged/MarkerInterface"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "D9")
        .expect("the program compiles");
    let findings = all_program_findings(&report);
    assert!(findings.is_empty(), "{findings:?}");
}

/// An empty entry for a method the JDK's `Object` declares and the bundled one lacks is a
/// finding: on the JDK the call selects `Object.finalize` and returns.
#[test]
fn an_entry_the_jdk_object_fills_is_a_finding() {
    let (_dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/staged/ObjectFinalize"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "D10")
        .expect("a missing implementation is a finding, not a failure");
    let findings = all_program_findings(&report);
    let [finding] = findings[..] else {
        panic!("expected one finding: {findings:?}");
    };
    assert_eq!(
        finding.kind,
        FindingKind::MissingImplementation {
            class: "D10".to_owned(),
            owner: "I10".to_owned(),
            name: "finalize".to_owned(),
            descriptor: "()V".to_owned(),
        },
        "{finding}"
    );
}

/// A constructor reference to a class that became an interface is a finding at the
/// `invokedynamic`, where the JVM refuses to link the site with `IncompatibleClassChangeError`.
#[test]
fn a_constructor_reference_to_an_interface_is_a_finding() {
    // Explanation example: a constructor reference to `K8` cannot link after `K8` becomes an interface.
    let (_dir, class_paths) = compile_staged(
        &workspace_root().join("tests/fixtures/findings/staged/ConstructorRefToInterface"),
    );
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "Ref8")
        .expect("a refused lambda site is a finding, not a failure");
    let findings = all_program_findings(&report);
    let [finding] = findings[..] else {
        panic!("expected one finding: {findings:?}");
    };
    assert_eq!(
        finding.kind,
        FindingKind::LambdaImplementationMismatch {
            handle_kind: MethodHandleKind::NewInvokeSpecial,
            owner: "K8".to_owned(),
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            mismatch: ImplementationMismatch::OwnerIsInterface,
        },
        "{finding}"
    );
}

/// A `new` or a constructor reference of a class library type that is abstract here, in a
/// program compiled against a library where it is concrete, is a finding: the JDK's class may be
/// concrete, so throwing `InstantiationError` would change what the program does.
#[test]
fn new_of_an_abstract_library_class_is_a_finding() {
    // Explanation example: `new java.time.zone.ZoneRules()` compiled against a patched concrete declaration reports this finding when the supplied library declares it abstract.
    let findings_dir = workspace_root().join("tests/fixtures/findings");
    let (_patch, patched_base) = compile_patch(&findings_dir.join("patched-jdk"));
    for program in ["NewAbstractLibraryClass", "NewAbstractLibraryClassRef"] {
        let (_dir, class_paths) = compile_java_sources(
            &[findings_dir.join(format!("{program}.java"))],
            &["--patch-module", &patched_base],
        );
        let binaries: Vec<Vec<u8>> = class_paths
            .iter()
            .map(|p| fs::read(p).expect("failed to read .class"))
            .collect();
        let report =
            check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), program)
                .expect("an abstract library class is a finding, not a failure");
        let findings = all_program_findings(&report);
        let [finding] = findings[..] else {
            panic!("{program}: expected one finding: {findings:?}");
        };
        assert_eq!(
            finding.kind,
            FindingKind::AbstractLibraryClass {
                class: "java/time/zone/ZoneRules".to_owned(),
            },
            "{program}: {finding}"
        );
    }
}

/// An instruction that contradicts a program class throws when it runs, so neither check
/// reports it. The whole-input check of `ChangedMembers` runs with the other fixtures.
#[test]
fn changed_member_kinds_are_not_findings_in_reachable_code() {
    let (_dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/staged/ChangedMembers"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "ChangedMembers")
            .expect("a changed member is not a failure");
    assert_report_clean(&report, "ChangedMembers (reachable)");
}

/// A class library type of another shape than the program was compiled against is a finding,
/// not a throw: the JDK's type may agree with the program.
#[test]
fn changed_library_members_are_findings() {
    let findings_dir = workspace_root().join("tests/fixtures/findings");
    let (_patch, patched_base) = compile_patch(&findings_dir.join("changed-library"));
    let (_dir, class_paths) = compile_java_sources(
        &[findings_dir.join("ChangedLibraryMembers.java")],
        &["--patch-module", &patched_base],
    );
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(
        &binaries,
        stdlib_classes(),
        "ChangedLibraryMembers",
    )
    .expect("a changed library member is a finding, not a failure");
    let mut found: Vec<(&str, Option<CallKind>, String)> = all_program_findings(&report)
        .into_iter()
        .map(|finding| {
            let method = finding.location.method_name.as_str();
            match &finding.kind {
                FindingKind::UnresolvedMethod {
                    call_kind,
                    owner,
                    name,
                    ..
                } => (method, Some(*call_kind), format!("{owner}.{name}")),
                FindingKind::UnresolvedField { owner, name, .. } => {
                    (method, None, format!("{owner}.{name}"))
                }
                _ => panic!("expected an unresolved member: {finding}"),
            }
        })
        .collect();
    found.sort_by_key(|(method, ..)| *method);
    let member = |method, kind, target: &str| (method, kind, target.to_owned());
    assert_eq!(
        found,
        [
            member(
                "classCall",
                Some(CallKind::Virtual),
                "java/lang/Runnable.run"
            ),
            member(
                "instanceCall",
                Some(CallKind::Virtual),
                "java/util/Arrays.hashCode"
            ),
            member("instanceField", None, "java/math/BigInteger.ONE"),
            member(
                "interfaceCall",
                Some(CallKind::Interface),
                "java/util/Random.nextInt"
            ),
            member(
                "interfaceStatic",
                Some(CallKind::Static),
                "java/util/Objects.hashCode"
            ),
        ]
    );
}

/// A superclass that became an interface, or a superinterface that became a class, stops the
/// JVM loading the class and its subtypes. The compiler does not model that, so each reachable
/// use of such a class is a finding, and so is each of its methods in a whole-input check.
#[test]
fn classes_with_a_supertype_of_the_wrong_kind_are_findings() {
    // Explanation example: code compiled when `Base` was a class cannot use a newer `Base` that is an interface in its superclass position.
    let (_dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/ChangedSupertypes"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    // Each finding as the class and method it is in, and the class whose supertype is wrong.
    let found = |report: &CheckReport| {
        let mut found: Vec<(String, String, String)> = all_program_findings(report)
            .into_iter()
            .map(|finding| {
                let FindingKind::WrongSupertype(wrong) = &finding.kind else {
                    panic!("expected a wrong supertype: {finding}");
                };
                let location = &finding.location;
                (
                    location.class.clone(),
                    location.method_name.clone(),
                    wrong.class.clone(),
                )
            })
            .collect();
        found.sort();
        found
    };
    let owned = |rows: &[(&str, &str, &str)]| {
        rows.iter()
            .map(|&(class, method, wrong)| (class.to_owned(), method.to_owned(), wrong.to_owned()))
            .collect::<Vec<_>>()
    };
    let calls = [
        ("Calls", "arrayOf", "Impl"),
        ("Calls", "catching", "Failure"),
        ("Calls", "enumLabel", "Shade"),
        ("Calls", "grandchild", "Sub"),
        ("Calls", "implementer", "Impl"),
        ("Calls", "lambda", "Maker"),
        ("Calls", "lambdaType", "Sub"),
        ("Calls", "reference", "Impl"),
        ("Calls", "subclass", "Sub"),
        ("Calls", "switchLabel", "Sub"),
        ("Calls", "throughAbstract", "Middle"),
        ("Calls", "throughInterface", "Narrow"),
        ("Calls", "typeTest", "Impl"),
    ];

    let reachable =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "ChangedSupertypes")
            .expect("a wrong supertype is a finding, not a failure");
    assert_eq!(found(&reachable), owned(&calls));

    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("a wrong supertype is a finding, not a failure");
    let mut expected = owned(&calls);
    expected.extend(owned(&[
        ("Failure", "<init>", "Failure"),
        ("Impl", "<init>", "Impl"),
        ("Impl", "f", "Impl"),
        ("Leaf", "<init>", "Sub"),
        ("Middle", "<init>", "Middle"),
        ("Shade", "$values", "Shade"),
        ("Shade", "<clinit>", "Shade"),
        ("Shade", "<init>", "Shade"),
        ("Shade", "valueOf", "Shade"),
        ("Shade", "values", "Shade"),
        ("Sub", "<init>", "Sub"),
        ("Sub", "m", "Sub"),
    ]));
    expected.sort();
    assert_eq!(found(&whole), expected);

    let mut program = stdlib_classes().to_vec();
    program.extend(binaries);
    let tmp = TempDir::new().expect("temp dir");
    let error = compile_error(&tmp, &program, "ChangedSupertypes");
    assert!(
        matches!(
            error.finding().map(|f| &f.kind),
            Some(FindingKind::WrongSupertype(_))
        ),
        "{error}"
    );
}

/// The classes of `tests/fixtures/findings/<name>.java`, without those whose names start with
/// `Gone`.
fn compile_without_gone(name: &str) -> Vec<Vec<u8>> {
    let source = workspace_root().join(format!("tests/fixtures/findings/{name}.java"));
    let (_dir, class_paths) = compile_java_sources(&[source], &[]);
    class_paths
        .iter()
        .filter(|p| {
            let file = p.file_name().and_then(|f| f.to_str()).expect("file name");
            !file.starts_with("Gone")
        })
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect()
}

#[test]
fn a_jdk_owned_super_call_has_the_class_loading_cause() {
    let source = workspace_root().join("tests/status/ClassLoading.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let binaries: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| fs::read(path).expect("class reads"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "ClassLoading")
            .expect("check mode");
    let causes = report_causes(&report);
    assert_eq!(causes, ["RuntimeClassLoading"]);
    assert!(
        report
            .format_text()
            .contains("UnresolvedMethod:RuntimeClassLoading")
    );
}

#[test]
fn explanation_selectors_cover_missing_calls_beyond_the_status_probes() {
    let source = workspace_root().join("tests/status/ExplainSelectors.java");
    let (_dir, paths) = compile_java_sources(&[source], &[]);
    let binaries: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| fs::read(path).expect("class reads"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "ExplainSelectors")
            .expect("check mode");
    let causes = report_causes(&report);
    for cause in [
        "HijrahCalendar",
        "URIAndURL",
        "ScheduledExecutors",
        "CompletableFuture",
        "ClassLookup",
        "MethodHandles",
        "RuntimeBytecode",
        "MissingFromLibrary",
        "References",
        "ForkJoin",
        "ProcessExecution",
    ] {
        assert!(
            causes.contains(&cause.to_owned()),
            "{cause} absent from {causes:?}"
        );
    }
    let text = report.format_text();
    assert!(text.contains("See #104"), "{text}");
    assert!(text.contains("Planned: #339"), "{text}");
    assert!(!text.contains("#501"), "{text}");
}

fn report_causes(report: &CheckReport) -> Vec<String> {
    fn visit(value: &serde_json::Value, found: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(fields) => {
                if let Some(cause) = fields.get("cause").and_then(serde_json::Value::as_str) {
                    found.push(cause.to_owned());
                }
                for value in fields.values() {
                    visit(value, found);
                }
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    visit(value, found);
                }
            }
            _ => {}
        }
    }
    let json: serde_json::Value =
        serde_json::from_str(&report.format_json()).expect("report reads");
    let mut found = Vec::new();
    visit(&json, &mut found);
    found.sort();
    found.dedup();
    found
}

#[test]
fn a_present_jar_with_a_removed_member_has_version_mismatch_cause() {
    // Explanation example: a program compiled to call `Widget.oldMethod()` fails when the supplied `Widget` has only `newMethod()`.
    let (_dir, paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/VersionSkew"));
    let binaries: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| fs::read(path).expect("class reads"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "VersionSkew")
            .expect("check mode");
    let causes = report_causes(&report);
    assert_eq!(causes, ["VersionMismatch"]);
    assert!(
        report
            .format_text()
            .contains("UnresolvedMethod:VersionMismatch")
    );
    let text = report.format_text();
    assert!(text.contains("Widget.stop(int)"), "{text}");
    assert!(text.contains("Widget.stop"), "{text}");
    assert!(!text.contains("ThreadControl"), "{text}");
    fn check_stop_pairs(
        value: &serde_json::Value,
        pairs: &mut std::collections::BTreeSet<(String, String)>,
    ) {
        match value {
            serde_json::Value::Object(fields) => {
                if let Some(kind) = fields.get("kind").and_then(serde_json::Value::as_object)
                    && kind.get("owner").and_then(serde_json::Value::as_str) == Some("Widget")
                    && kind.get("name").and_then(serde_json::Value::as_str) == Some("stop")
                {
                    assert_eq!(
                        fields.get("cause"),
                        Some(&serde_json::json!("VersionMismatch"))
                    );
                    assert!(!fields.contains_key("feature_line"));
                    pairs.insert((
                        kind["type"].as_str().expect("kind type").to_owned(),
                        kind["descriptor"].as_str().expect("descriptor").to_owned(),
                    ));
                }
                for value in fields.values() {
                    check_stop_pairs(value, pairs);
                }
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    check_stop_pairs(value, pairs);
                }
            }
            _ => {}
        }
    }
    let json: serde_json::Value =
        serde_json::from_str(&report.format_json()).expect("report JSON reads");
    let mut pairs = std::collections::BTreeSet::new();
    check_stop_pairs(&json, &mut pairs);
    assert!(
        pairs.contains(&("UnresolvedMethod".to_owned(), "(I)V".to_owned())),
        "{pairs:?}"
    );
    assert!(
        pairs.contains(&("UnresolvedField".to_owned(), "I".to_owned())),
        "{pairs:?}"
    );
}

#[test]
fn a_missing_jar_has_missing_dependency_cause() {
    // Explanation example: `Widget.oldMethod()` needs the jar that supplies `Widget` when that class is missing from `-cp`.
    let (_dir, paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/VersionSkew"));
    let binaries: Vec<Vec<u8>> = paths
        .iter()
        .filter(|path| path.file_stem().and_then(|name| name.to_str()) != Some("Widget"))
        .map(|path| fs::read(path).expect("class reads"))
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "VersionSkew")
            .expect("check mode");
    let causes = report_causes(&report);
    assert!(
        causes.contains(&"MissingDependency".to_owned()),
        "{causes:?}"
    );
    assert!(
        !causes.contains(&"VersionMismatch".to_owned()),
        "{causes:?}"
    );
    assert!(
        !causes.contains(&"RuntimeClassLoading".to_owned()),
        "{causes:?}"
    );
}

#[test]
fn explain_works_without_a_project_or_library() {
    let dir = TempDir::new().expect("temporary folder");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(dir.path())
            .args(args)
            .output()
            .expect("run compiler")
    };
    let full = run(&["--explain", "UnresolvedMethod:Reflection"]);
    assert!(
        full.status.success(),
        "{}",
        String::from_utf8_lossy(&full.stderr)
    );
    assert!(full.stdout.starts_with(b"# Reflection\n"));
    let short = run(&["--explain", "Reflection"]);
    assert!(short.status.success());
    assert_eq!(full.stdout, short.stdout);
    let list = run(&["--explain"]);
    assert!(list.status.success());
    assert!(String::from_utf8_lossy(&list.stdout).contains("Reflection"));
    let causes = run(&["--explain", "UnresolvedMethod"]);
    assert!(causes.status.success());
    assert!(String::from_utf8_lossy(&causes.stdout).contains("VersionMismatch"));
    let feature = run(&["--explain", "JMX"]);
    assert!(feature.status.success());
    assert!(feature.stdout.starts_with(b"# JMX\n"));
    let unknown = run(&["--explain", "Reflectoin"]);
    assert_eq!(unknown.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("Reflection"));
}

/// Each finding as the class and method it is in, and the class it could not resolve.
fn unresolved_class_findings(report: &CheckReport) -> Vec<(String, String, String)> {
    let mut found: Vec<(String, String, String)> = all_program_findings(report)
        .into_iter()
        .map(|finding| {
            let FindingKind::UnresolvedClass { class } = &finding.kind else {
                panic!("expected an unresolved class: {finding}");
            };
            let location = &finding.location;
            (
                location.class.clone(),
                location.method_name.clone(),
                class.clone(),
            )
        })
        .collect();
    found.sort();
    found
}

/// A type test of a type the program does not contain has no answer: the JVM may have the type,
/// and an object that is an instance of it. Each is a finding that names the type, and a build
/// stops at it whatever the optimizer could have made of the test.
#[test]
fn type_tests_of_absent_types_are_findings() {
    let binaries = compile_without_gone("AbsentTypeTests");
    let listener = "java/awt/event/ActionListener";
    let calls = [
        ("Calls", "arrayCast", listener),
        ("Calls", "arrayTest", listener),
        // The test, and the cast that binds its result.
        ("Calls", "binding", listener),
        ("Calls", "binding", listener),
        ("Calls", "cast", listener),
        ("Calls", "catching", "java/sql/SQLException"),
        ("Calls", "goneArrayTest", "Gone"),
        ("Calls", "goneCast", "Gone"),
        ("Calls", "goneCatching", "GoneError"),
        ("Calls", "goneSwitchLabel", "Gone"),
        ("Calls", "goneSwitchLabel", "Gone"),
        ("Calls", "goneTypeTest", "Gone"),
        ("Calls", "lambda", listener),
        ("Calls", "switchLabel", listener),
        ("Calls", "switchLabel", listener),
        ("Calls", "typeTest", listener),
    ];

    let reachable =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "AbsentTypeTests")
            .expect("an absent type is a finding, not a failure");
    assert_eq!(unresolved_class_findings(&reachable), owned_rows(&calls));

    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("an absent type is a finding, not a failure");
    let mut expected = calls.to_vec();
    expected.extend([
        ("Calls", "neverCalled", "java/sql/SQLException"),
        ("CatchOnly", "main", "GoneError"),
        ("ExactTypeTest", "main", listener),
    ]);
    assert_eq!(unresolved_class_findings(&whole), owned_rows(&expected));

    let mut program = stdlib_classes().to_vec();
    program.extend(binaries.iter().cloned());
    let tmp = TempDir::new().expect("temp dir");
    for entry in ["AbsentTypeTests", "ExactTypeTest", "CatchOnly"] {
        let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), entry)
            .expect("check mode");
        let error = compile_error(&tmp, &program, entry);
        assert!(!error.findings().is_empty(), "{entry}: {error}");
        assert_eq!(
            error.findings().iter().collect::<Vec<_>>(),
            all_program_findings(&report),
            "{entry}"
        );
    }
}

/// Naming an absent type in a field, a signature or a supertype list is no type test, and a type
/// test in a method nothing calls stops no build. The differential test builds and runs the
/// same program.
#[test]
fn absent_types_that_are_never_tested_are_findings_only_in_a_whole_input_check() {
    let binaries = compile_without_gone("AbsentTypeUses");

    let reachable =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "AbsentTypeUses")
            .expect("check mode");
    assert_report_clean(&reachable, "AbsentTypeUses (reachable)");

    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes()).expect("check mode");
    assert_eq!(
        unresolved_class_findings(&whole),
        owned_rows(&[
            ("AbsentTypeUses", "neverCalled", "Gone"),
            (
                "AbsentTypeUses",
                "neverCalled",
                "java/awt/event/ActionListener"
            ),
        ])
    );
}

/// Each finding as the class and method it is in, and the supertype the program lacks.
fn missing_supertype_findings(report: &CheckReport) -> Vec<(String, String, String)> {
    let mut found: Vec<(String, String, String)> = all_program_findings(report)
        .into_iter()
        .map(|finding| {
            let FindingKind::MissingSupertype(missing) = &finding.kind else {
                panic!("expected a missing supertype: {finding}");
            };
            assert_eq!(finding.kind.missing_class(), Some(&*missing.supertype));
            let location = &finding.location;
            (
                location.class.clone(),
                location.method_name.clone(),
                missing.supertype.clone(),
            )
        })
        .collect();
    found.sort();
    found
}

fn owned_rows(rows: &[(&str, &str, &str)]) -> Vec<(String, String, String)> {
    let mut rows: Vec<_> = rows
        .iter()
        .map(|&(class, method, missing)| (class.to_owned(), method.to_owned(), missing.to_owned()))
        .collect();
    rows.sort();
    rows
}

/// The JVM throws `NoClassDefFoundError` when it loads a class with a supertype that is not
/// there. The compiler does not model that, so each reachable use of such a class is a finding
/// that names the missing class, and so is each of its methods in a whole-input check.
#[test]
fn classes_with_a_missing_supertype_are_findings() {
    let binaries = compile_without_gone("MissingSupertypes");
    let listener = "java/awt/event/MouseAdapter";
    let calls = [
        ("Calls", "allocate", "Gone"),
        ("Calls", "array", "Gone"),
        ("Calls", "arrayCast", "Gone"),
        ("Calls", "arrayOfArrays", "Gone"),
        ("Calls", "arrayTest", "Gone"),
        ("Calls", "cast", "Gone"),
        ("Calls", "catching", "GoneFailure"),
        ("Calls", "fieldRead", "Gone"),
        ("Calls", "fieldWrite", "Gone"),
        ("Calls", "grandchild", "Gone"),
        ("Calls", "implementer", "GoneMarker"),
        ("Calls", "interfaceCall", "GoneMarker"),
        ("Calls", "jdkSuperclass", listener),
        ("Calls", "lambda", "GoneMarker"),
        ("Calls", "literal", "Gone"),
        ("Calls", "missingTarget", "GoneTask"),
        ("Calls", "reference", "Gone"),
        ("Calls", "staticCall", "Gone"),
        ("Calls", "staticRead", "Gone"),
        ("Calls", "staticWrite", "Gone"),
        ("Calls", "subinterface", "GoneMarker"),
        ("Calls", "switchLabel", "Gone"),
        ("Calls", "typeTest", "Gone"),
        ("Calls", "virtualCall", "Gone"),
    ];

    let reachable =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "MissingSupertypes")
            .expect("a missing supertype is a finding, not a failure");
    assert_eq!(missing_supertype_findings(&reachable), owned_rows(&calls));
    let causes = report_causes(&reachable);
    assert!(causes.contains(&"Desktop".to_owned()), "{causes:?}");
    assert!(
        causes.contains(&"MissingDependency".to_owned()),
        "{causes:?}"
    );
    assert!(
        !causes.contains(&"VersionMismatch".to_owned()),
        "{causes:?}"
    );
    for finding in all_program_findings(&reachable) {
        let FindingKind::MissingSupertype(missing) = &finding.kind else {
            continue;
        };
        let expected = if missing.supertype.starts_with("java/awt/") {
            "Desktop"
        } else {
            "MissingDependency"
        };
        assert_eq!(
            brolgac::explain::cause(&finding.kind, &reachable.hierarchy),
            Some(expected),
            "{finding}"
        );
    }

    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes())
        .expect("a missing supertype is a finding, not a failure");
    let mut expected = calls.to_vec();
    expected.extend([
        ("Grandchild", "<init>", "Gone"),
        ("Implementer", "<init>", "GoneMarker"),
        ("Listener", "<init>", listener),
        ("Orphan", "<init>", "Gone"),
        ("Orphan", "move", "Gone"),
        ("Orphan", "run", "Gone"),
        ("OrphanFailure", "<init>", "GoneFailure"),
    ]);
    assert_eq!(missing_supertype_findings(&whole), owned_rows(&expected));

    let mut program = stdlib_classes().to_vec();
    program.extend(binaries);
    let tmp = TempDir::new().expect("temp dir");
    let error = compile_error(&tmp, &program, "MissingSupertypes");
    assert!(
        matches!(
            error.finding().map(|f| &f.kind),
            Some(FindingKind::MissingSupertype(_))
        ),
        "{error}"
    );
}

/// A class with a missing supertype that nothing uses does not stop a build, and neither does a
/// used class that lacks only an interface of the JDK. The differential test builds and runs
/// the same program.
#[test]
fn unused_classes_with_a_missing_supertype_are_findings_only_in_a_whole_input_check() {
    let binaries = compile_without_gone("UnusedOrphanClasses");

    let reachable = check_reachable_program_bytes_with_stdlib(
        &binaries,
        stdlib_classes(),
        "UnusedOrphanClasses",
    )
    .expect("check mode");
    assert_report_clean(&reachable, "UnusedOrphanClasses (reachable)");

    let whole = check_program_bytes_with_stdlib(&binaries, stdlib_classes()).expect("check mode");
    assert_eq!(
        missing_supertype_findings(&whole),
        owned_rows(&[
            ("Grandchild", "<init>", "Gone"),
            ("Implementer", "<init>", "GoneMarker"),
            ("Implementer", "many", "GoneMarker"),
            ("Narrow", "self", "GoneMarker"),
            ("Orphan", "<clinit>", "Gone"),
            ("Orphan", "<init>", "Gone"),
            ("Orphan", "same", "Gone"),
            ("OrphanFailure", "<init>", "GoneFailure"),
        ])
    );
}

/// The class file `bytes` with `superclass` in place of its superclass, or with none.
fn with_superclass(bytes: &[u8], superclass: Option<&str>) -> Vec<u8> {
    use ristretto_classfile::ClassFile;
    let mut class = ClassFile::from_bytes(bytes).expect("parse");
    class.super_class = superclass.map_or(0, |name| {
        class.constant_pool.add_class(name).expect("add class")
    });
    let mut edited = Vec::new();
    class.to_bytes(&mut edited).expect("serialize");
    edited
}

/// javac writes no class that extends `java/lang/Class` or that has no superclass, and the JVM
/// loads neither. Neither is under `Object` in the superclass tree, so a type test of one is a
/// finding.
#[test]
fn classes_with_a_superclass_no_class_may_have_are_findings() {
    let tmp = TempDir::new().expect("temp dir");
    let source = tmp.path().join("BadSuperclass.java");
    fs::write(
        &source,
        "public class BadSuperclass {\n\
         \x20   public static void main(String[] args) {\n\
         \x20       System.out.println(new Object() instanceof Edited);\n\
         \x20   }\n\
         }\n\
         class Edited {}\n",
    )
    .unwrap();
    let (_dir, class_paths) = compile_java_sources(&[source], &[]);
    for superclass in [Some("java/lang/Class"), None] {
        let binaries: Vec<Vec<u8>> = class_paths
            .iter()
            .map(|p| {
                let bytes = fs::read(p).expect("failed to read .class");
                if p.file_name().is_some_and(|name| name == "Edited.class") {
                    with_superclass(&bytes, superclass)
                } else {
                    bytes
                }
            })
            .collect();
        let report =
            check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "BadSuperclass")
                .expect("a bad superclass is a finding, not a failure");
        let found: Vec<&FindingKind> = all_program_findings(&report)
            .into_iter()
            .map(|finding| &finding.kind)
            .collect();
        assert_eq!(
            found,
            [&FindingKind::UnloadableSuperclass(UnloadableSuperclass {
                class: "Edited".to_owned(),
                superclass: superclass.map(str::to_owned),
            })]
        );
    }
}

/// The class file `bytes` without its own `ACC_PUBLIC`. Its other attributes stay.
fn without_public_flag(bytes: &[u8]) -> Vec<u8> {
    use ristretto_classfile::{ClassAccessFlags, ClassFile};
    let mut class = ClassFile::from_bytes(bytes).expect("parse");
    assert!(class.access_flags.contains(ClassAccessFlags::PUBLIC));
    class.access_flags -= ClassAccessFlags::PUBLIC;
    let mut edited = Vec::new();
    class.to_bytes(&mut edited).expect("serialize");
    edited
}

/// A member that changed kind and also left the caller's reach makes the JVM throw
/// `IllegalAccessError`. The compiler does not model that, so where it cannot show that the
/// caller has access, the instruction is a finding.
#[test]
fn changed_members_out_of_reach_are_findings() {
    // Explanation example: a changed member in `Nest$Open` can produce this finding when the supplied class also loses public access.
    let (_dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/ChangedAccess"));
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| {
            let bytes = fs::read(p).expect("failed to read .class");
            if p.file_name().is_some_and(|name| name == "Nest$Open.class") {
                without_public_flag(&bytes)
            } else {
                bytes
            }
        })
        .collect();
    let report =
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "ChangedAccess")
            .expect("an unproven access is a finding, not a failure");
    let mut found: Vec<(&str, String)> = all_program_findings(&report)
        .into_iter()
        .map(|finding| {
            let FindingKind::UnprovenAccess { owner, name, .. } = &finding.kind else {
                panic!("expected an unproven access: {finding}");
            };
            assert_eq!(finding.location.class, "Calls");
            assert!(finding.location.line.is_some(), "{finding}");
            (
                finding.location.method_name.as_str(),
                name.as_ref()
                    .map_or_else(|| owner.clone(), |name| format!("{owner}.{name}")),
            )
        })
        .collect();
    found.sort();
    let expected = [
        ("classNowHidden", "other/Narrowed"),
        ("classNowHiddenInterface", "other/Open"),
        ("fieldNowPackageElsewhere", "other/Wide.value"),
        ("fieldNowStaticPrivate", "Members.field"),
        ("instanceNowStaticPrivate", "Members.instance"),
        ("methodNowPackageElsewhere", "other/Wide.go"),
        ("nestedFlagCleared", "other/Nest$Open"),
        ("staticFieldNowPrivate", "Members.shared"),
        ("staticNowInstancePrivate", "Members.fixed"),
    ];
    assert_eq!(
        found,
        expected.map(|(method, member)| (method, member.to_owned()))
    );
}

/// Every kind of use of a class or member that stopped being accessible after its user was
/// compiled: one class of `ChangedVisibility` each. The JVM says which uses it refuses. The
/// uses it allows are in the same file, so that they stay free of findings.
#[test]
fn uses_that_lost_their_access_are_findings_where_the_jvm_throws() {
    /// Uses that are refused here although the JVM runs them: it resolves no class for a `null`
    /// or for a handler that nothing throws to, and its verifier sees that a local declared as
    /// the superclass holds the subclass.
    const ONLY_REFUSED_HERE: [&str; 4] = [
        "CNullCheckcast",
        "CNullInstanceof",
        "CSubInBaseLocal",
        "CUnthrownCatch",
    ];
    let (dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/ChangedVisibility"));
    let jvm = oracle::java()
        .current_dir(dir.path())
        .args(["-cp", ".", "b.Main"])
        .output()
        .expect("failed to run java");
    assert!(jvm.status.success(), "{jvm:?}");
    let outcomes: BTreeMap<String, String> = String::from_utf8_lossy(&jvm.stdout)
        .lines()
        .filter_map(|line| line.split_once(' '))
        .filter(|(class, _)| class.starts_with('C'))
        .map(|(class, outcome)| (class.to_owned(), outcome.to_owned()))
        .collect();
    let errors = [
        "BootstrapMethodError",
        "IllegalAccessError",
        "VerifyError",
        "ok",
    ];
    for (class, outcome) in &outcomes {
        assert!(errors.contains(&outcome.as_str()), "{class}: {outcome}");
    }

    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "b/Main")
        .expect("findings, not a failure");
    let refused: BTreeSet<String> = all_program_findings(&report)
        .into_iter()
        .map(|finding| {
            assert!(
                matches!(finding.kind, FindingKind::UnprovenAccess { .. }),
                "{finding}"
            );
            // A use in a nested class is one of the case around it.
            let class = finding.location.class.trim_start_matches("b/");
            class.split('$').next().unwrap_or(class).to_owned()
        })
        // A class that cannot be loaded is also refused in its own constructor.
        .filter(|class| outcomes.contains_key(class))
        .collect();
    let expected: BTreeSet<String> = outcomes
        .iter()
        .filter(|(class, outcome)| *outcome != "ok" || ONLY_REFUSED_HERE.contains(&class.as_str()))
        .map(|(class, _)| class.clone())
        .collect();
    assert_eq!(refused, expected);
}

/// Every private use between two classes of a nest, in one program of `NestHostFailure` for each
/// way their host can fail, and one with a sound host. The JVM says which uses it refuses, and
/// those are the findings. A damaged file is the command line's to set aside, so this runs it.
#[test]
fn private_uses_through_a_failed_nest_host_are_findings_where_the_jvm_throws() {
    let fixture = workspace_root().join("tests/fixtures/findings/NestHostFailure");
    let (dir, _) = compile_staged(&fixture);
    let classes = dir.path();

    // These hosts are replaced by ones that list only some of the classes that claim them.
    let hosts = TempDir::new().expect("temp dir");
    let mut sources = Vec::new();
    collect_files_with_ext(&fixture.join("hosts"), "java", &mut sources);
    sources.sort();
    let javac = javac_command()
        .arg("-d")
        .arg(hosts.path())
        .args(&sources)
        .cached_output()
        .expect("failed to invoke javac");
    assert!(javac.status.success(), "{javac:?}");
    for host in ["UnlistedBoth", "UnlistedOwner", "UnlistedUser"] {
        let file = format!("b/{host}.class");
        fs::copy(hosts.path().join(&file), classes.join(&file)).expect("replace a host");
    }
    for gone in ["a/Gone", "a/Gone2", "b/Missing"] {
        fs::remove_file(classes.join(format!("{gone}.class"))).expect("remove a class");
    }
    for damaged in ["a/Broken", "b/Damaged"] {
        let path = classes.join(format!("{damaged}.class"));
        let bytes = fs::read(&path).expect("read a class");
        fs::write(&path, &bytes[..bytes.len() / 2]).expect("truncate a class");
    }
    // `b/Moved` and the classes that claim it name a host in another package, `c/Moved`.
    fs::create_dir(classes.join("c")).expect("a package folder");
    for entry in fs::read_dir(classes.join("b")).expect("the package") {
        let path = entry.expect("a class").path();
        if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with("Moved"))
        {
            let mut bytes = fs::read(&path).expect("read a class");
            // The constant pool entry of the name `b/Moved`: tag, length and text.
            let entry = b"\x01\x00\x07b/Moved";
            while let Some(at) = bytes.windows(entry.len()).position(|w| w == entry) {
                bytes[at + 3] = b'c';
            }
            fs::write(&path, bytes).expect("rename a host");
        }
    }
    fs::rename(classes.join("b/Moved.class"), classes.join("c/Moved.class")).expect("move");

    let jvm = oracle::java()
        .current_dir(classes)
        .args(["-cp", ".", "b.Main"])
        .output()
        .expect("failed to run java");
    assert!(jvm.status.success(), "{jvm:?}");
    let mut uses = BTreeSet::new();
    let mut thrown = BTreeSet::new();
    for line in String::from_utf8_lossy(&jvm.stdout).lines() {
        let [host, method, outcome] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}");
        };
        let found = (format!("b/{host}$Y"), method.to_owned());
        match outcome {
            // The use on `null` passed the access check.
            "ok" | "NullPointerException" => {}
            "IllegalAccessError" => {
                thrown.insert(found.clone());
            }
            _ => panic!("{line}"),
        }
        uses.insert(found);
    }
    assert!(!thrown.is_empty() && thrown.len() < uses.len());

    let check = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .args([
            "--no-project",
            "--check",
            "--format=json",
            "--main",
            "b.Main",
        ])
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg("-cp")
        .arg(classes)
        .output()
        .expect("run brolgac");
    let report: serde_json::Value = serde_json::from_slice(&check.stdout).expect("a JSON report");
    let mut refused = BTreeSet::new();
    for class in report["program_classes"].as_array().expect("classes") {
        for method in class["methods"].as_array().expect("methods") {
            let found = (
                class["class"].as_str().expect("a name").to_owned(),
                method["name"].as_str().expect("a name").to_owned(),
            );
            let findings = method["findings"].as_array().expect("findings");
            if !findings.is_empty() && uses.contains(&found) {
                refused.insert(found);
            }
        }
    }
    assert_eq!(refused, thrown);
}

/// Uses of a class that became an interface, or the other way round, and of a method that
/// changed between static and instance: one method of `ChangedKinds` each. A wrong kind stops
/// the JVM before it looks for the method, so a call on a class it may access is no finding,
/// whatever became of the method. A method reference there is one, for the kind alone.
#[test]
fn a_class_of_the_other_kind_is_not_refused_for_access_to_its_methods() {
    let (dir, class_paths) =
        compile_staged(&workspace_root().join("tests/fixtures/findings/ChangedKinds"));
    let jvm = oracle::java()
        .current_dir(dir.path())
        .args(["-cp", ".", "b.Main"])
        .output()
        .expect("failed to run java");
    assert!(jvm.status.success(), "{jvm:?}");
    let mut expected = BTreeMap::new();
    let mut uses = 0;
    for line in String::from_utf8_lossy(&jvm.stdout).lines() {
        let (name, outcome) = line.split_once(' ').expect("a use and its outcome");
        let method = name[..1].to_lowercase() + &name[1..];
        let kind = match outcome {
            "IllegalAccessError" => Some("UnprovenAccess"),
            "IncompatibleClassChangeError" if name.ends_with("Ref") => {
                Some("LambdaImplementationMismatch")
            }
            // A `new` of an interface throws `InstantiationError`.
            "IncompatibleClassChangeError" | "InstantiationError" | "NullPointerException" => None,
            "ok" => None,
            _ => panic!("{line}"),
        };
        uses += 1;
        if let Some(kind) = kind {
            expected.insert(method, kind);
        }
    }
    assert!(!expected.is_empty() && expected.len() < uses);

    let report = check_reachable_program_bytes_with_stdlib(
        &read_classes(&class_paths),
        stdlib_classes(),
        "b/Main",
    )
    .expect("findings, not a failure");
    let found: BTreeMap<String, &str> = all_program_findings(&report)
        .into_iter()
        .map(|finding| {
            let kind = match finding.kind {
                FindingKind::UnprovenAccess { .. } => "UnprovenAccess",
                FindingKind::LambdaImplementationMismatch { .. } => "LambdaImplementationMismatch",
                _ => panic!("{finding}"),
            };
            (finding.location.method_name.clone(), kind)
        })
        .collect();
    assert_eq!(found, expected);
}

/// The findings of both check modes on a fixture, the one from `main` first.
fn check_both_ways(name: &str) -> [CheckReport; 2] {
    let fixture = workspace_root().join(format!("tests/fixtures/findings/{name}.java"));
    let (_dir, class_paths) = compile_java_sources(&[fixture], &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("failed to read .class"))
        .collect();
    [
        check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), name)
            .expect("a finding, not a failure"),
        check_program_bytes_with_stdlib(&binaries, stdlib_classes())
            .expect("a finding, not a failure"),
    ]
}

/// A native method of the program has no implementation, whether a call names it directly or can
/// dispatch to it. Each such call is a `NativeMethod` finding that names the method that would
/// run, with an entry point or without one.
#[test]
fn calls_to_native_methods_are_findings() {
    // Explanation example: `s()` reaches a `native` method with no implementation when called from `UnboundNatives.main`.
    let expected = [
        ("main", "UnboundNatives.hidden"),
        ("main", "UnboundNatives.m"),
        ("main", "UnboundNatives.s"),
        ("read", "UnboundNatives$NativeReader.read"),
        ("reference", "UnboundNatives.s"),
        ("use", "UnboundNatives$NativeDb.open"),
        ("viaSuper", "UnboundNatives$Base.inherited"),
    ];
    for report in check_both_ways("UnboundNatives") {
        let mut found: Vec<(&str, String)> = all_program_findings(&report)
            .into_iter()
            .map(|finding| {
                let FindingKind::NativeMethod { owner, name, .. } = &finding.kind else {
                    panic!("expected a native method: {finding}");
                };
                assert_eq!(
                    finding.kind.to_string(),
                    format!("no implementation for native method {owner}.{name}()I; JNI is not supported")
                );
                (
                    finding.location.method_name.as_str(),
                    format!("{owner}.{name}"),
                )
            })
            .collect();
        found.sort();
        assert_eq!(
            found,
            expected.map(|(method, native)| (method, native.to_owned())),
            "{:?}",
            report.scope
        );
    }
}

/// A native method that only the class library calls is the program's finding, and sits on the
/// method, with an entry point or without one.
#[test]
fn natives_that_the_library_calls_are_findings_on_the_method() {
    let expected = [
        "NativeCalledByLibrary$NativeName.toString()Ljava/lang/String;",
        "NativeCalledByLibrary$NativeTask.run()V",
    ]
    .map(|method| {
        (
            method.to_owned(),
            format!("no implementation for native method {method}; JNI is not supported"),
        )
    });
    for report in check_both_ways("NativeCalledByLibrary") {
        assert!(report.stdlib_issues.is_empty(), "{:?}", report.scope);
        let mut found: Vec<(String, String)> = all_program_findings(&report)
            .into_iter()
            .map(|finding| (finding.location.to_string(), finding.kind.to_string()))
            .collect();
        found.sort();
        assert_eq!(found, expected, "{:?}", report.scope);
    }
}

/// A subclass from outside the input can inherit the native method of an abstract class, so
/// without an entry point a call to it is a finding. From `main` no such object can exist.
#[test]
fn a_native_method_of_an_unextended_abstract_class_is_a_finding_without_an_entry_point() {
    let [reachable, whole] = check_both_ways("NativeInAbstractClass");
    assert_eq!(all_program_findings(&reachable), Vec::<&Finding>::new());
    let found: Vec<(&str, String)> = all_program_findings(&whole)
        .into_iter()
        .map(|finding| {
            (
                finding.location.method_name.as_str(),
                finding.kind.to_string(),
            )
        })
        .collect();
    assert_eq!(
        found,
        [(
            "use",
            "no implementation for native method NativeInAbstractClass$Handle.fd()I; JNI is not \
             supported"
                .to_owned()
        )]
    );
}

/// Declaring a native method is no finding, and neither is a call whose receiver rules the native
/// override out, or a call of a native method of the class library.
#[test]
fn native_methods_that_no_call_can_run_are_not_findings() {
    for report in check_both_ways("NativesNotCalled") {
        assert_eq!(
            all_program_findings(&report),
            Vec::<&Finding>::new(),
            "{:?}",
            report.scope
        );
        assert!(report.stdlib_issues.is_empty(), "{:?}", report.scope);
    }
}

/// A missing superclass of the JDK is reported as a class this library lacks, in the program's
/// own code. The JVM has that class, so the message does not say the JVM cannot load the
/// subclass. A superclass this library has is no finding.
#[test]
fn a_missing_jdk_superclass_is_reported_as_a_library_gap() {
    let window = "MissingJdkSuperclass$Window extends the JDK class java/awt/Frame, which this \
                  class library does not have, so MissingJdkSuperclass$Window and its subtypes \
                  cannot be compiled";
    let panel = "missing class javax/swing/JPanel, the superclass of MissingJdkSuperclass$Panel; \
                 neither the class path nor this class library has it";
    let [reachable, whole] = check_both_ways("MissingJdkSuperclass");
    let messages = |report: &CheckReport| -> std::collections::BTreeSet<String> {
        assert!(report.stdlib_issues.is_empty(), "{:?}", report.scope);
        all_program_findings(report)
            .into_iter()
            .map(|finding| {
                assert!(
                    !finding.location.class.ends_with("$Numbers"),
                    "AbstractList is in the library: {finding}"
                );
                finding.kind.to_string()
            })
            .collect()
    };
    assert_eq!(messages(&reachable), [window.to_owned()].into());
    assert_eq!(
        messages(&whole),
        [window.to_owned(), panel.to_owned()].into()
    );
}

/// With a `System.LoggerFinder` listed on the class path, the JVM's `System.getLogger` returns the
/// provider's logger, so a call is a finding, through a method reference too. A file that names
/// nothing leaves the JVM's own logger, and so does no file.
#[test]
fn get_logger_with_a_listed_logger_finder_is_a_finding() {
    // Explanation example: `System.getLogger("direct")` with a listed `LoggerFinder` produces this finding.
    let src_dir = TempDir::new().expect("temp dir");
    let source = src_dir.path().join("ListedFinder.java");
    fs::write(
        &source,
        "import java.util.function.Function;\n\n\
         public class ListedFinder {\n    \
             static void direct() {\n        System.getLogger(\"direct\");\n    }\n\n    \
             static void reference() {\n        \
                 Function<String, System.Logger> byName = System::getLogger;\n        \
                 byName.apply(\"reference\");\n    }\n\n    \
             static void unused() {\n        System.getLogger(\"unused\");\n    }\n\n    \
             public static void main(String[] args) {\n        direct();\n        reference();\n    \
             }\n}\n",
    )
    .expect("write source");
    let (classes, _) = compile_java_sources(&[source], &[]);
    let services = classes.path().join("META-INF/services");
    fs::create_dir_all(&services).expect("create the services folder");
    let service_file = services.join("java.lang.System$LoggerFinder");

    let brolgac = |args: &[&str]| -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .arg("--no-project")
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(classes.path())
            .args(args)
            .output()
            .expect("run brolgac")
    };
    // The program's methods with a finding, with each finding's type.
    let findings = |main: &[&str]| -> Vec<(String, String)> {
        let out = brolgac(&[&["--check", "--format=json"], main].concat());
        let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
        let mut found = Vec::new();
        for class in report["program_classes"].as_array().expect("classes") {
            for method in class["methods"].as_array().expect("methods") {
                for finding in method["findings"].as_array().expect("findings") {
                    found.push((
                        method["name"].as_str().expect("name").to_owned(),
                        finding["kind"]["type"].as_str().expect("type").to_owned(),
                    ));
                }
            }
        }
        found.sort();
        // Only a check with an entry class judges a build.
        let refused = !main.is_empty() && !found.is_empty();
        assert_eq!(
            out.status.code(),
            Some(if refused { 3 } else { 0 }),
            "{main:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        found
    };
    let listed = |methods: &[&str]| -> Vec<(String, String)> {
        methods
            .iter()
            .map(|m| ((*m).to_owned(), "ListedLoggerFinder".to_owned()))
            .collect()
    };
    let reachable = ["--main", "ListedFinder"];

    assert_eq!(findings(&reachable), listed(&[]), "no service file");
    fs::write(&service_file, "# nobody\n\n   \n").expect("write the service file");
    assert_eq!(
        findings(&reachable),
        listed(&[]),
        "only comments and blanks"
    );
    fs::write(&service_file, "two words\n").expect("write the service file");
    assert_eq!(
        findings(&reachable),
        listed(&["direct", "reference"]),
        "a malformed file"
    );
    fs::write(&service_file, "# a provider\nlogging.Finder\n").expect("write the service file");
    assert_eq!(findings(&reachable), listed(&["direct", "reference"]));
    assert_eq!(findings(&[]), listed(&["direct", "reference", "unused"]));

    let binary = src_dir.path().join("listed");
    let compile = brolgac(&[
        "--main",
        "ListedFinder",
        "-o",
        binary.to_str().expect("utf-8 path"),
    ]);
    assert_eq!(
        compile.status.code(),
        Some(3),
        "a build must stop at the finding: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
}

/// The class files of `LabelShape.java`, with `Shape.class` changed by `edit`.
fn label_shape_program(
    edit: impl Fn(&mut ristretto_classfile::ClassFile),
) -> (TempDir, Vec<Vec<u8>>) {
    let src_dir = TempDir::new().expect("temp dir");
    let source = src_dir.path().join("LabelShape.java");
    fs::write(
        &source,
        "enum Shape { A, B {} }\n\npublic class LabelShape {\n    static int pick(Object o) {\n        \
         return switch (o) {\n            case Shape.A -> 1;\n            default -> 0;\n        \
         };\n    }\n\n    public static void main(String[] args) {\n        \
         System.out.println(pick(Shape.A) + pick(\"x\"));\n    }\n}\n",
    )
    .expect("write source");
    let (dir, class_paths) = compile_java_sources(&[source], &[]);
    let binaries = class_paths
        .iter()
        .map(|p| {
            let bytes = fs::read(p).expect("failed to read .class");
            if p.file_name().and_then(|n| n.to_str()) != Some("Shape.class") {
                return bytes;
            }
            let mut class = ristretto_classfile::ClassFile::from_bytes(&bytes).expect("parses");
            edit(&mut class);
            let mut edited = Vec::new();
            class.to_bytes(&mut edited).expect("class file serializes");
            edited
        })
        .collect();
    (dir, binaries)
}

/// A label on an enum whose class files javac did not write, in a shape label matching does not
/// rely on, is a finding at the label in check mode and in a compile alike.
#[test]
fn enum_labels_on_other_enum_shapes_are_findings() {
    // Explanation example: a switch over `Shape.A` produces this finding when the supplied `Shape.A` field is no longer an enum constant.
    use brolga_frontend::{EnumLabelDefect, FindingKind};
    use ristretto_classfile::{
        ClassAccessFlags, ClassFile, FieldAccessFlags, MethodAccessFlags,
        attributes::{Attribute, Instruction},
    };

    fn method_named<'c>(
        class: &'c mut ClassFile,
        name: &str,
    ) -> &'c mut ristretto_classfile::Method {
        let cp = class.constant_pool.clone();
        class
            .methods
            .iter_mut()
            .find(|m| {
                cp.try_get_utf8(m.name_index)
                    .is_ok_and(|n| n.to_rust_string() == name)
            })
            .unwrap_or_else(|| panic!("Shape has no {name}"))
    }

    let not_enum = |class: &mut ClassFile| class.access_flags.remove(ClassAccessFlags::ENUM);
    let field_not_constant = |class: &mut ClassFile| {
        let cp = class.constant_pool.clone();
        class
            .fields
            .iter_mut()
            .find(|f| {
                cp.try_get_utf8(f.name_index)
                    .is_ok_and(|n| n.to_rust_string() == "A")
            })
            .expect("Shape has A")
            .access_flags
            .remove(FieldAccessFlags::ENUM);
    };
    let instance_values = |class: &mut ClassFile| {
        method_named(class, "values")
            .access_flags
            .remove(MethodAccessFlags::STATIC);
    };
    // javac's `<clinit>` stores A, then B, then the array, then returns; this stores the array
    // first, so a built table does not show that A is stored.
    let array_first = |class: &mut ClassFile| {
        let clinit = method_named(class, "<clinit>");
        let Some(Attribute::Code {
            code, attributes, ..
        }) = clinit
            .attributes
            .iter_mut()
            .find(|a| matches!(a, Attribute::Code { .. }))
        else {
            panic!("<clinit> has no code");
        };
        let n = code.len();
        assert!(matches!(code[n - 1], Instruction::Return), "{code:?}");
        assert!(
            matches!(code[n - 3], Instruction::Invokestatic(_)),
            "{code:?}"
        );
        let array_store: Vec<Instruction> = code.drain(n - 3..n - 1).collect();
        code.splice(0..0, array_store);
        attributes.clear();
    };
    /// Stores `Shape.A` back over itself before `<clinit>` returns, naming `owner` in the store.
    fn store_again(class: &mut ClassFile, owner: &str) {
        let mut reference = |owner: &str| {
            let class_index = class.constant_pool.add_class(owner).expect("class entry");
            class
                .constant_pool
                .add_field_ref(class_index, "A", "LShape;")
                .expect("field entry")
        };
        let (read, write) = (reference("Shape"), reference(owner));
        let clinit = method_named(class, "<clinit>");
        let Some(Attribute::Code {
            code, attributes, ..
        }) = clinit
            .attributes
            .iter_mut()
            .find(|a| matches!(a, Attribute::Code { .. }))
        else {
            panic!("<clinit> has no code");
        };
        let end = code.len() - 1;
        code.splice(
            end..end,
            [Instruction::Getstatic(read), Instruction::Putstatic(write)],
        );
        attributes.clear();
    }
    let stored_twice = |class: &mut ClassFile| store_again(class, "Shape");
    // The subclass declares no `A`, so this store resolves to the enum's own field.
    let stored_through_subclass = |class: &mut ClassFile| store_again(class, "Shape$1");
    type Edit = fn(&mut ClassFile);
    let cases: [(&str, Edit, EnumLabelDefect); 6] = [
        (
            "A stored twice",
            stored_twice,
            EnumLabelDefect::ConstantAfterArray,
        ),
        (
            "A stored again through a subclass",
            stored_through_subclass,
            EnumLabelDefect::ConstantAfterArray,
        ),
        ("not an enum", not_enum, EnumLabelDefect::NotEnum),
        (
            "A not an enum constant",
            field_not_constant,
            EnumLabelDefect::NotConstant,
        ),
        (
            "instance values()",
            instance_values,
            EnumLabelDefect::NoStaticValues,
        ),
        (
            "array stored first",
            array_first,
            EnumLabelDefect::ConstantAfterArray,
        ),
    ];
    for (what, edit, defect) in cases {
        let (dir, binaries) = label_shape_program(edit);
        let report =
            check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), "LabelShape")
                .expect("an unsupported label is a finding, not a failure");
        let findings = all_program_findings(&report);
        let expected = FindingKind::UnsupportedEnumLabel {
            class: "Shape".to_owned(),
            constant: "A".to_owned(),
            defect,
        };
        let finding = findings
            .iter()
            .find(|f| f.kind == expected)
            .unwrap_or_else(|| panic!("{what}: expected {expected:?} in {findings:?}"));
        assert_eq!(
            (
                finding.location.class.as_str(),
                finding.location.method_name.as_str()
            ),
            ("LabelShape", "pick"),
            "{what}: {finding}"
        );
        let compiled = compile_error(&dir, &with_stdlib(&binaries), "LabelShape");
        assert_eq!(
            compiled.finding().map(|f| &f.kind),
            Some(&expected),
            "{what}: a compile stops at the finding: {compiled:?}"
        );
    }
}

#[test]
fn unthrown_exception_findings_local_and_whole_program_match_jvm_oracle() {
    use std::collections::BTreeMap;

    let fixture = workspace_root().join("tests/fixtures/UnthrownFindingsCases.java");
    let (workdir, class_paths) = compile_java_sources(&[fixture], &[]);

    // 1. Run the fixture on the real JVM as the oracle for which methods throw.
    let jvm = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("UnthrownFindingsCases")
        .output()
        .expect("run UnthrownFindingsCases on JVM");
    assert!(
        jvm.status.success(),
        "JVM fixture failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&jvm.stdout),
        String::from_utf8_lossy(&jvm.stderr)
    );
    let jvm_out = String::from_utf8_lossy(&jvm.stdout);
    let mut jvm_probes: BTreeMap<String, String> = BTreeMap::new();
    for line in jvm_out.lines() {
        if let Some((name, outcome)) = line.split_once(':') {
            jvm_probes.insert(name.to_owned(), outcome.to_owned());
        }
    }
    assert_eq!(
        jvm_probes.get("actuallyThrowsChecked").map(String::as_str),
        Some("UnthrownFindingsCases$CustomChecked")
    );
    assert_eq!(
        jvm_probes.get("actuallyThrowsSubclass").map(String::as_str),
        Some("java/io/FileNotFoundException")
    );
    assert_eq!(
        jvm_probes
            .get("actuallyThrowsViaSuperCallee")
            .map(String::as_str),
        Some("UnthrownFindingsCases$CustomChecked")
    );
    assert_eq!(
        jvm_probes.get("localDeadPartialClause").map(String::as_str),
        Some("java/io/IOException")
    );
    assert_eq!(
        jvm_probes
            .get("localDeadExceptionWithUnchecked")
            .map(String::as_str),
        Some("java/lang/IllegalArgumentException")
    );
    assert_eq!(
        jvm_probes.get("ThrowingOverride.step").map(String::as_str),
        Some("UnthrownFindingsCases$CustomChecked")
    );
    assert_eq!(
        jvm_probes.get("ThrowingClone.clone").map(String::as_str),
        Some("java/lang/CloneNotSupportedException")
    );
    assert_eq!(
        jvm_probes.get("localDeadChecked").map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes.get("localDeadAfterCatch").map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes
            .get("localDeadByteArrayReadAllBytes")
            .map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes
            .get("wholeProgramDeadViaInterface")
            .map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes
            .get("wholeProgramDeadViaStdlibClose")
            .map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes
            .get("wholeProgramDeadViaByteArrayInputStreamClose")
            .map(String::as_str),
        Some("NONE")
    );
    assert_eq!(
        jvm_probes
            .get("wholeProgramDeadViaAbstractBase")
            .map(String::as_str),
        Some("NONE")
    );
    assert!(
        jvm_out.contains("reachableCatch=99"),
        "JVM must confirm reachableCatch ran its handler:\n{jvm_out}"
    );

    // 2. Plain `--check` omits the `exceptions` section entirely.
    let cli = env!("CARGO_BIN_EXE_brolgac");
    let run_cli = |extra: &[&str]| -> std::process::Output {
        Command::new(cli)
            .arg("--no-project")
            .arg("--check")
            .arg("--stdlib")
            .arg(stdlib_classes_dir())
            .arg("-cp")
            .arg(workdir.path())
            .arg("--main")
            .arg("UnthrownFindingsCases")
            .args(extra)
            .output()
            .expect("run brolgac")
    };

    let plain = run_cli(&["--format=json"]);
    assert!(plain.status.success());
    let plain_json: serde_json::Value =
        serde_json::from_slice(&plain.stdout).expect("valid plain JSON");
    assert!(
        plain_json.get("exceptions").is_none(),
        "plain --check must omit `exceptions`"
    );

    // 3. Local mode (`--check-exceptions immediate` and `--check-exceptions=immediate` produce identical JSON).
    let local_default = run_cli(&["--check-exceptions", "immediate", "--format=json"]);
    assert!(
        local_default.status.success(),
        "local --check-exceptions failed: {}",
        String::from_utf8_lossy(&local_default.stderr)
    );
    let local_explicit = run_cli(&["--check-exceptions=immediate", "--format=json"]);
    assert!(local_explicit.status.success());
    assert_eq!(local_default.stdout, local_explicit.stdout);

    let local_json: serde_json::Value =
        serde_json::from_slice(&local_default.stdout).expect("valid local JSON");
    assert_eq!(local_json["exceptions"]["status"], "analyzed");
    assert_eq!(local_json["exceptions"]["scope"], "local");

    let summarize = |val: &serde_json::Value| -> Vec<(String, String, String, String)> {
        val["exceptions"]["findings"]
            .as_array()
            .expect("findings array")
            .iter()
            .map(|f| {
                let kind_ty = f["kind"]["type"].as_str().unwrap().to_owned();
                let exc = f["kind"]
                    .get("exception")
                    .or_else(|| f["kind"].get("caught"))
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .to_owned();
                (
                    f["location"]["class"].as_str().unwrap().to_owned(),
                    f["location"]["method_name"].as_str().unwrap().to_owned(),
                    kind_ty,
                    exc,
                )
            })
            .collect()
    };

    let expected_local = vec![
        (
            "UnthrownFindingsCases".to_owned(),
            "localDeadAfterCatch".to_owned(),
            "local_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "localDeadByteArrayReadAllBytes".to_owned(),
            "local_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "localDeadChecked".to_owned(),
            "local_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "localDeadExceptionWithUnchecked".to_owned(),
            "local_unthrown_declared_exception".to_owned(),
            "java/lang/Exception".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "localDeadPartialClause".to_owned(),
            "local_unthrown_declared_exception".to_owned(),
            "UnthrownFindingsCases$OtherChecked".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "localUnreachableCatch".to_owned(),
            "local_unreachable_catch".to_owned(),
            "java/lang/NumberFormatException".to_owned(),
        ),
    ];
    assert_eq!(summarize(&local_json), expected_local);

    // Verify structured location details: every finding has a line; catches have bytecode_offset.
    for f in local_json["exceptions"]["findings"].as_array().unwrap() {
        assert!(f["location"]["line"].is_u64(), "missing line on {f}");
        if f["kind"]["type"] == "local_unreachable_catch" {
            assert!(
                f["location"]["bytecode_offset"].is_u64(),
                "catch finding must carry bytecode_offset: {f}"
            );
        } else {
            assert!(
                f["location"]["bytecode_offset"].is_null(),
                "declared-exception finding is method-level: {f}"
            );
        }
    }

    // 4. Whole-program mode adds closed-world findings as distinct kinds without duplicating local.
    let wp = run_cli(&["--check-exceptions=transitive", "--format=json"]);
    assert!(
        wp.status.success(),
        "transitive --check-exceptions failed: {}",
        String::from_utf8_lossy(&wp.stderr)
    );
    let wp_json: serde_json::Value =
        serde_json::from_slice(&wp.stdout).expect("valid whole-program JSON");
    assert_eq!(wp_json["exceptions"]["status"], "analyzed");
    assert_eq!(wp_json["exceptions"]["scope"], "whole_program");

    let mut expected_wp = expected_local;
    expected_wp.extend([
        (
            "UnthrownFindingsCases".to_owned(),
            "actuallyThrowsViaSuperCallee".to_owned(),
            "whole_program_unreachable_catch".to_owned(),
            "java/lang/Exception".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramDeadViaAbstractBase".to_owned(),
            "whole_program_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramDeadViaByteArrayInputStreamClose".to_owned(),
            "whole_program_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramDeadViaInterface".to_owned(),
            "whole_program_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramDeadViaStdlibClose".to_owned(),
            "whole_program_unthrown_declared_exception".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramUnreachableCheckedCatch".to_owned(),
            "whole_program_unreachable_catch".to_owned(),
            "java/io/IOException".to_owned(),
        ),
        (
            "UnthrownFindingsCases".to_owned(),
            "wholeProgramUnreachableUncheckedCatch".to_owned(),
            "whole_program_unreachable_catch".to_owned(),
            "java/lang/IllegalArgumentException".to_owned(),
        ),
    ]);
    expected_wp.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    assert_eq!(summarize(&wp_json), expected_wp);

    // Verify declaring_callees attribution on interface and stdlib whole-program findings.
    let wp_findings = wp_json["exceptions"]["findings"].as_array().unwrap();
    let iface_finding = wp_findings
        .iter()
        .find(|f| f["location"]["method_name"] == "wholeProgramDeadViaInterface")
        .unwrap();
    assert_eq!(
        iface_finding["kind"]["declaring_callees"][0]["class"],
        "UnthrownFindingsCases$Source"
    );
    assert_eq!(
        iface_finding["kind"]["declaring_callees"][0]["method"],
        "read"
    );
    let close_finding = wp_findings
        .iter()
        .find(|f| f["location"]["method_name"] == "wholeProgramDeadViaStdlibClose")
        .unwrap();
    let close_callees = close_finding["kind"]["declaring_callees"]
        .as_array()
        .expect("declaring_callees array");
    assert!(
        close_callees
            .iter()
            .any(|c| c["class"] == "java/io/InputStream" && c["method"] == "close"),
        "expected java/io/InputStream.close in declaring_callees: {close_callees:?}"
    );
    let bais_finding = wp_findings
        .iter()
        .find(|f| f["location"]["method_name"] == "wholeProgramDeadViaByteArrayInputStreamClose")
        .unwrap();
    let bais_callees = bais_finding["kind"]["declaring_callees"]
        .as_array()
        .expect("declaring_callees array");
    assert!(
        bais_callees
            .iter()
            .any(|c| c["class"] == "java/io/ByteArrayInputStream" && c["method"] == "close"),
        "expected java/io/ByteArrayInputStream.close in declaring_callees: {bais_callees:?}"
    );

    // 5. Text output renders cleanly and separates local from whole-program wording.
    let wp_text_out = run_cli(&["--check-exceptions=transitive", "--format=text"]);
    assert!(wp_text_out.status.success());
    let wp_text = String::from_utf8_lossy(&wp_text_out.stdout);
    assert!(wp_text.contains("Exception findings (local + whole-program): 13"));
    assert!(wp_text.contains("cannot be thrown (local)"));
    assert!(wp_text.contains("is never thrown in this build (whole-program"));
    assert!(wp_text.contains("cannot be reached (local)"));
    assert!(wp_text.contains("cannot be reached in this build (whole-program)"));

    // 6. Verify typed Rust API returns structured `ExceptionFindingKind` values directly.
    let program_binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).expect("read class"))
        .collect();
    let api_report = check_reachable_program_exceptions_with_stdlib(
        &program_binaries,
        stdlib_classes(),
        "UnthrownFindingsCases",
        ExceptionCheckScope::Local,
    )
    .expect("check_reachable_program_exceptions_with_stdlib");
    let Some(ExceptionFindingsSection::Analyzed(exc)) = api_report.exceptions else {
        panic!("expected Analyzed exception findings section");
    };
    assert_eq!(exc.findings.len(), 6);
    assert!(exc.findings.iter().any(|f| {
        f.location.method_name == "localDeadChecked"
            && matches!(
                &f.kind,
                ExceptionFindingKind::LocalUnthrownDeclaredException { exception }
                    if exception == "java/io/IOException"
            )
    }));
}

#[test]
fn unthrown_exception_findings_cli_errors_and_not_run() {
    let fixture = workspace_root().join("tests/fixtures/UnthrownFindingsCases.java");
    let (workdir, _) = compile_java_sources(&[fixture], &[]);
    let cli = env!("CARGO_BIN_EXE_brolgac");

    // `--check-exceptions` without `--main` exits with usage error status 2.
    let no_main = Command::new(cli)
        .arg("--no-project")
        .arg("--check")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg("-cp")
        .arg(workdir.path())
        .arg("--check-exceptions=immediate")
        .output()
        .expect("run without --main");
    assert_eq!(no_main.status.code(), Some(2));

    // An unknown `--check-exceptions` value exits with status 2 and names the option and the values.
    let bad_val = Command::new(cli)
        .arg("--no-project")
        .arg("--check")
        .arg("--main")
        .arg("UnthrownFindingsCases")
        .arg("--check-exceptions=bogus")
        .arg(workdir.path())
        .output()
        .expect("run bogus value");
    assert_eq!(bad_val.status.code(), Some(2));
    let message = String::from_utf8_lossy(&bad_val.stderr);
    assert!(
        message.contains("`--check-exceptions`") && message.contains("immediate or transitive"),
        "{message}"
    );

    // Combining `--check-exceptions` with `--throws-all` exits with status 2.
    let bad_combo = Command::new(cli)
        .arg("--no-project")
        .arg("--check")
        .arg("--main")
        .arg("UnthrownFindingsCases")
        .arg("--check-exceptions=immediate")
        .arg("--throws-all")
        .arg(workdir.path())
        .output()
        .expect("run bad combo");
    assert_eq!(bad_combo.status.code(), Some(2));

    // Program with unsupported constructs produces `exceptions.status == "not_run"`.
    let src = TempDir::new().expect("temp dir");
    let bad_java = src.path().join("UnsupportedExceptions.java");
    fs::write(
        &bad_java,
        "public class UnsupportedExceptions { \
         public static void main(String[] args) throws Exception { \
             Class.forName(\"java.lang.String\"); \
         } }",
    )
    .expect("write UnsupportedExceptions");
    let (bad_work, _) = compile_java_sources(&[bad_java], &[]);
    let unsup = Command::new(cli)
        .arg("--no-project")
        .arg("--check")
        .arg("--stdlib")
        .arg(stdlib_classes_dir())
        .arg("-cp")
        .arg(bad_work.path())
        .arg("--main")
        .arg("UnsupportedExceptions")
        .arg("--check-exceptions=immediate")
        .arg("--format=json")
        .output()
        .expect("run unsupported exceptions");
    assert_eq!(unsup.status.code(), Some(3));
    let unsup_json: serde_json::Value =
        serde_json::from_slice(&unsup.stdout).expect("valid not_run JSON");
    assert_eq!(unsup_json["exceptions"]["status"], "not_run");
    assert!(
        unsup_json["exceptions"]["unsupported_findings"]
            .as_u64()
            .unwrap()
            > 0
    );
}

/// Every option that takes a value gives the same report written `--key value` and `--key=value`.
/// The single-dash `-cp` and `-o` take `-o value` only. A new value option is covered by adding
/// its row.
#[test]
fn value_options_accept_both_separators() {
    let fixture = workspace_root().join("tests/fixtures/UnthrownFindingsCases.java");
    let (workdir, _) = compile_java_sources(&[fixture], &[]);
    let project = TempDir::new().expect("temp dir");
    let project_file = project.path().join("brolga.toml");
    fs::write(&project_file, "[program]\nmain = \"Overridden\"\n").expect("write project");
    let out_file = project.path().join("unused.bin");
    let stdlib = stdlib_classes_dir().display().to_string();
    let classes = workdir.path().display().to_string();
    let project_arg = project_file.display().to_string();
    let out_arg = out_file.display().to_string();

    // (option, value, whether `--option=value` is accepted).
    let table: &[(&str, &str, bool)] = &[
        ("--project", &project_arg, true),
        ("--main", "UnthrownFindingsCases", true),
        ("--stdlib", &stdlib, true),
        ("--classpath", &classes, true),
        ("--runtime", "/nonexistent/libbrolga_rt.a", true),
        ("--max-heap", "64m", true),
        ("--stack-size", "1m", true),
        ("--resources", "all", true),
        ("--format", "json", true),
        ("--opt-java", "off", true),
        ("--target-cpu", "baseline", true),
        ("--check-exceptions", "immediate", true),
        ("-o", &out_arg, false),
    ];
    let cli = env!("CARGO_BIN_EXE_brolgac");
    let run = |joined: bool| {
        let mut command = Command::new(cli);
        command.arg("--check");
        for (key, value, has_joined_form) in table {
            if joined && *has_joined_form {
                command.arg(format!("{key}={value}"));
            } else {
                command.arg(key).arg(value);
            }
        }
        command.output().expect("run brolgac")
    };
    let separate = run(false);
    assert!(
        separate.status.success(),
        "`--key value` failed: {}",
        String::from_utf8_lossy(&separate.stderr)
    );
    let joined = run(true);
    assert!(
        joined.status.success(),
        "`--key=value` failed: {}",
        String::from_utf8_lossy(&joined.stderr)
    );
    assert_eq!(separate.stdout, joined.stdout);
    assert_eq!(separate.stderr, joined.stderr);
    let report: serde_json::Value = serde_json::from_slice(&joined.stdout).expect("JSON report");
    assert_eq!(report["exceptions"]["scope"], "local");
    assert!(
        !report["project_overrides"]
            .as_array()
            .expect("overrides")
            .is_empty(),
        "the command line overrides the project file's main"
    );
    assert!(!out_file.exists(), "--check writes no binary");
}

/// A folder that may hold `brolga.toml` but cannot be searched stops the build, naming the folder
/// and the OS error, and does not fall back to default settings.
#[test]
fn a_project_folder_that_cannot_be_searched_stops_the_build() {
    use std::os::unix::fs::PermissionsExt;

    let root = TempDir::new().expect("failed to create temp dir");
    let project = root.path().join("project");
    let sub = project.join("sub");
    fs::create_dir_all(&sub).expect("failed to create the project folders");
    fs::write(
        project.join("brolga.toml"),
        "[program]\nmax-heap = \"1k\"\n",
    )
    .expect("failed to write the project file");
    // The build starts inside `sub`, then the folder above loses its search permission, as when
    // a folder is locked while a build runs in it. Exit 77 means the user ignores permissions.
    let script = "cd \"$1\" && chmod 000 .. && { [ -e ../brolga.toml ] && exit 77; \
                  exec \"$0\" -cp . --main M -o /dev/null; }";
    let out = Command::new("sh")
        .arg("-c")
        .arg(script)
        .arg(env!("CARGO_BIN_EXE_brolgac"))
        .arg(&sub)
        .output()
        .expect("run brolgac");
    fs::set_permissions(&project, fs::Permissions::from_mode(0o755))
        .expect("failed to restore the folder");
    if out.status.code() == Some(77) {
        return;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    // macOS cannot name the folder either.
    let named = [&*sub.to_string_lossy(), "the current folder"].map(|folder| {
        format!("brolgac: cannot search {folder} for brolga.toml: Permission denied")
    });
    assert!(named.iter().any(|line| stderr.contains(line)), "{stderr}");
}

/// A bad value, a missing or repeated option and the removed spellings each exit with status 2 and
/// name the option.
#[test]
fn bad_option_values_name_the_option() {
    let cli = env!("CARGO_BIN_EXE_brolgac");
    let cases: &[(&[&str], &str)] = &[
        (&["--exceptions"], "unknown option `--exceptions`"),
        (
            &["--exceptions=local"],
            "unknown option `--exceptions=local`",
        ),
        (
            &["--exceptions=whole-program"],
            "unknown option `--exceptions=whole-program`",
        ),
        (
            &["--check-exceptions"],
            "`--check-exceptions` needs a value (expected immediate or transitive)",
        ),
        (
            &["--check-exceptions", "--check"],
            "`--check-exceptions` needs a value (expected immediate or transitive)",
        ),
        (
            &["--check-exceptions=local"],
            "unsupported value `local` for `--check-exceptions` (expected immediate or transitive)",
        ),
        (
            &["--check-exceptions="],
            "`--check-exceptions` needs a value that is not empty",
        ),
        (&["--check", "--main"], "`--main` needs a value"),
        (&["--check", "-o"], "`-o` needs a value"),
        (&["--main="], "`--main` needs a value that is not empty"),
        (&["--main", ""], "`--main` needs a value that is not empty"),
        (
            &["--main", "--check"],
            "`--main` needs a value, but the next argument `--check`",
        ),
        (
            &["-o", "-x"],
            "`-o` needs a value, but the next argument `-x`",
        ),
        (&["--run=1"], "`--run` takes no value"),
        (&["--main=A", "--", "x"], "arguments after `--` need --run"),
        (&["--"], "arguments after `--` need --run"),
        (
            &["--main=A", "--main", "B"],
            "`--main` is given more than once",
        ),
        (&["-o", "a", "-o", "b"], "`-o` is given more than once"),
        (
            &["--format=json", "--format=text"],
            "`--format` is given more than once",
        ),
        (
            &["--throws=a", "--throws", "b"],
            "`--throws` is given more than once",
        ),
    ];
    for (args, message) in cases {
        let out = Command::new(cli)
            .arg("--no-project")
            .args(*args)
            .output()
            .expect("run brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains(message),
            "{args:?}: expected `{message}` in\n{stderr}"
        );
    }
}

/// Not valid UTF-8 as a command line argument, and as a file name.
fn non_utf8_name() -> std::ffi::OsString {
    use std::os::unix::ffi::OsStringExt;
    std::ffi::OsString::from_vec(b"cp-\xFF-dir".to_vec())
}

/// A text argument that is not valid UTF-8 exits with status 2 and a message naming the option,
/// and an option name that is not valid UTF-8 is an unknown option. Neither panics.
#[test]
fn a_non_utf8_text_argument_is_a_usage_error() {
    let cli = env!("CARGO_BIN_EXE_brolgac");
    let bad = non_utf8_name();
    let mut joined = std::ffi::OsString::from("--main=");
    joined.push(&bad);
    let mut unknown = std::ffi::OsString::from("--");
    unknown.push(&bad);
    let cases: Vec<(Vec<std::ffi::OsString>, &str)> = vec![
        (
            vec!["--main".into(), bad.clone()],
            "`--main` needs a UTF-8 value, not `cp-\u{FFFD}-dir`",
        ),
        (
            vec![joined],
            "`--main` needs a UTF-8 value, not `cp-\u{FFFD}-dir`",
        ),
        (
            vec!["--max-heap".into(), bad.clone()],
            "`--max-heap` needs a UTF-8 value",
        ),
        (vec![unknown], "unknown option `--cp-\u{FFFD}-dir`"),
        (
            vec!["--format".into(), bad.clone()],
            "unsupported value `cp-\u{FFFD}-dir` for `--format`",
        ),
    ];
    for (args, message) in cases {
        let out = Command::new(cli)
            .arg("--no-project")
            .args(&args)
            .output()
            .expect("run brolgac");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains(message),
            "{args:?}: expected `{message}` in\n{stderr}"
        );
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
    }
}

/// An option that takes a path, and a class folder given as an input, accept a name that is not
/// valid UTF-8.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "Linux only: APFS refuses a file name that is not UTF-8"
)]
fn a_non_utf8_path_argument_is_used_as_a_path() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let source = src_dir.path().join("Main.java");
    fs::write(
        &source,
        "public class Main {\n    public static void main(String[] a) {\n        \
         System.out.println(\"hi\");\n    }\n}\n",
    )
    .expect("failed to write source");
    let (workdir, class_paths) = compile_java_sources(&[source], &[]);
    let parent = TempDir::new().expect("failed to create temp dir");
    let folder = parent.path().join(non_utf8_name());
    fs::create_dir(&folder).expect("a folder named with a byte that is not UTF-8");
    for class in &class_paths {
        fs::copy(
            class,
            folder.join(class.file_name().expect("a class file name")),
        )
        .expect("failed to copy a class file");
    }
    drop(workdir);

    let cli = env!("CARGO_BIN_EXE_brolgac");
    let stdlib = stdlib_classes_dir();
    let check = |class_path_option: &str| {
        let mut command = Command::new(cli);
        command.args(["--no-project", "--check", "--main", "Main", "--stdlib"]);
        command.arg(stdlib);
        if class_path_option == "-cp" {
            command.arg("-cp").arg(&folder);
        } else {
            let mut joined = std::ffi::OsString::from("--classpath=");
            joined.push(&folder);
            command.arg(joined);
        }
        command.output().expect("run brolgac --check")
    };
    for option in ["-cp", "--classpath"] {
        let out = check(option);
        assert!(
            out.status.success(),
            "{option}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // A path option names a file that does not exist: the failure is about the file, not usage.
    let out = Command::new(cli)
        .arg("--settings")
        .arg(folder.join("missing"))
        .output()
        .expect("run brolgac --settings");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// `--builtin-calls` reads lines from standard input; bytes that are not UTF-8 are a usage error.
#[test]
fn builtin_calls_refuses_non_utf8_input_without_panicking() {
    use std::io::Write;
    let mut child = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .arg("--builtin-calls")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("run brolgac --builtin-calls");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(b"java/lang/String length \xFF static\n")
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait for brolgac");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("cannot read standard input"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// A development build has no notices for built programs: `--notices` fails, naming where a
/// release keeps them, and prints nothing that could be taken for them.
#[test]
fn notices_in_a_development_build_names_the_release_file() {
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .arg("--notices")
        .output()
        .expect("run brolgac --notices");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(out.stdout.is_empty(), "{stderr}");
    assert!(
        stderr.contains("share/doc/brolgac/PROGRAM-NOTICES"),
        "{stderr}"
    );
}

/// `--notices` takes no other argument.
#[test]
fn notices_refuses_another_argument() {
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .args(["--notices", "Main.class"])
        .output()
        .expect("run brolgac --notices");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.contains("--notices takes no other argument"),
        "{stderr}"
    );
}

/// Every non-synthetic public or protected method and constructor in the compiled standard
/// library (`jstdlib/` and `classlib/`) that also exists in the build JDK must declare the exact
/// same checked exceptions in its `Exceptions` attribute. A library method missing a JDK checked
/// exception would make `--check --check-exceptions=immediate` emit a false finding on code compiled against
/// the JDK's signature.
#[test]
fn stdlib_declared_checked_exceptions_match_build_jdk() {
    let checker_src = r#"
import java.io.IOException;
import java.lang.classfile.Attributes;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.MethodModel;
import java.lang.classfile.attribute.ExceptionsAttribute;
import java.lang.classfile.constantpool.ClassEntry;
import java.lang.reflect.AccessFlag;
import java.net.URI;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.stream.Stream;

public class CheckStdlibThrows {
    private static final Map<String, Path> jdkClasses = new HashMap<>();
    private static final Map<String, String> superCache = new HashMap<>();

    private static void indexJdk(FileSystem jrt) throws IOException {
        Path modules = jrt.getPath("/modules");
        try (Stream<Path> mods = Files.list(modules)) {
            for (Path mod : mods.toList()) {
                try (Stream<Path> walk = Files.walk(mod)) {
                    walk.filter(p -> p.toString().endsWith(".class"))
                        .forEach(p -> {
                            String rel = mod.relativize(p).toString();
                            if (!rel.equals("module-info.class")) {
                                String internal = rel.substring(0, rel.length() - ".class".length());
                                jdkClasses.putIfAbsent(internal, p);
                            }
                        });
                }
            }
        }
    }

    private static boolean isChecked(ClassFile cf, String internal) throws IOException {
        String cur = internal;
        Set<String> seen = new HashSet<>();
        while (cur != null && seen.add(cur)) {
            if (cur.equals("java/lang/RuntimeException") || cur.equals("java/lang/Error")) {
                return false;
            }
            if (cur.equals("java/lang/Throwable")) {
                return true;
            }
            if (!superCache.containsKey(cur)) {
                Path p = jdkClasses.get(cur);
                if (p == null) {
                    superCache.put(cur, null);
                } else {
                    ClassModel m = cf.parse(Files.readAllBytes(p));
                    String sup = m.superclass().map(ClassEntry::asInternalName).orElse(null);
                    superCache.put(cur, sup);
                }
            }
            cur = superCache.get(cur);
        }
        return false;
    }

    private static Map<String, Set<String>> publicProtectedThrows(ClassFile cf, byte[] bytes)
            throws IOException {
        ClassModel cm = cf.parse(bytes);
        Map<String, Set<String>> out = new TreeMap<>();
        for (MethodModel mm : cm.methods()) {
            var flags = mm.flags();
            if (!flags.has(AccessFlag.PUBLIC) && !flags.has(AccessFlag.PROTECTED)) {
                continue;
            }
            if (flags.has(AccessFlag.SYNTHETIC) || flags.has(AccessFlag.BRIDGE)) {
                continue;
            }
            String key = mm.methodName().stringValue() + mm.methodType().stringValue();
            Set<String> excs = new TreeSet<>();
            var attr = mm.findAttribute(Attributes.exceptions());
            if (attr.isPresent()) {
                for (ClassEntry ce : ((ExceptionsAttribute) attr.get()).exceptions()) {
                    String name = ce.asInternalName();
                    if (isChecked(cf, name)) {
                        excs.add(name);
                    }
                }
            }
            out.put(key, excs);
        }
        return out;
    }

    private static boolean isAnonymousClass(String internal) {
        int idx = internal.lastIndexOf('$');
        if (idx < 0 || idx + 1 >= internal.length()) {
            return false;
        }
        for (int i = idx + 1; i < internal.length(); i++) {
            char c = internal.charAt(i);
            if (c < '0' || c > '9') {
                return false;
            }
        }
        return true;
    }

    public static void main(String[] args) throws Exception {
        Path stdlibDir = Path.of(args[0]);
        FileSystem jrt = FileSystems.getFileSystem(URI.create("jrt:/"));
        indexJdk(jrt);
        ClassFile cf = ClassFile.of();

        List<Path> libFiles;
        try (Stream<Path> walk = Files.walk(stdlibDir)) {
            libFiles = walk.filter(p -> p.toString().endsWith(".class")).sorted().toList();
        }

        int matchedClasses = 0;
        int matchedMethods = 0;
        List<String> mismatches = new ArrayList<>();

        for (Path p : libFiles) {
            String rel = stdlibDir.relativize(p).toString();
            String internal = rel.substring(0, rel.length() - ".class".length());
            if (internal.startsWith("brolga/internal/") || isAnonymousClass(internal)) {
                continue;
            }
            Path jdkPath = jdkClasses.get(internal);
            if (jdkPath == null) {
                continue;
            }
            byte[] libBytes = Files.readAllBytes(p);
            ClassModel libCm = cf.parse(libBytes);
            if (libCm.flags().has(AccessFlag.SYNTHETIC)) {
                continue;
            }
            matchedClasses++;
            Map<String, Set<String>> libM = publicProtectedThrows(cf, libBytes);
            Map<String, Set<String>> jdkM = publicProtectedThrows(cf, Files.readAllBytes(jdkPath));
            for (var e : libM.entrySet()) {
                Set<String> jdkExcs = jdkM.get(e.getKey());
                if (jdkExcs == null) {
                    continue;
                }
                matchedMethods++;
                Set<String> libExcs = e.getValue();
                if (!libExcs.equals(jdkExcs)) {
                    mismatches.add(
                        internal + "." + e.getKey() + " lib=" + libExcs + " jdk=" + jdkExcs
                    );
                }
            }
        }
        Collections.sort(mismatches);
        System.out.println("matched_classes=" + matchedClasses);
        System.out.println("matched_methods=" + matchedMethods);
        for (String m : mismatches) {
            System.out.println("MISMATCH " + m);
        }
        if (!mismatches.isEmpty()) {
            System.exit(1);
        }
    }
}
"#;

    let src_dir = TempDir::new().expect("temp dir");
    let java_file = src_dir.path().join("CheckStdlibThrows.java");
    fs::write(&java_file, checker_src).expect("write CheckStdlibThrows.java");
    let (workdir, _) = compile_java_sources(&[java_file], &[]);

    let out = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("CheckStdlibThrows")
        .arg(stdlib_classes_dir())
        .output()
        .expect("run CheckStdlibThrows");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "stdlib checked Exceptions differ from build JDK:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let matched_classes: usize = stdout
        .lines()
        .find_map(|l| l.strip_prefix("matched_classes="))
        .expect("matched_classes line")
        .parse()
        .expect("usize");
    let matched_methods: usize = stdout
        .lines()
        .find_map(|l| l.strip_prefix("matched_methods="))
        .expect("matched_methods line")
        .parse()
        .expect("usize");
    assert!(
        matched_classes >= 300 && matched_methods >= 3000,
        "unexpectedly small stdlib comparison: {matched_classes} classes, {matched_methods} methods"
    );
}

/// A program compiled against the JDK sees each java.time class's shape: class or interface,
/// final or abstract where it could subclass or instantiate it, and its public supertypes. A
/// difference fails the call that meets it, for example `invokeinterface` on a type that is a
/// class here. This compares every java.time class with the build JDK's. The differences listed in
/// `KNOWN` are kept on purpose; a new one, or a listed one that no longer occurs, fails the test.
#[test]
fn stdlib_java_time_shapes_match_build_jdk() {
    const KNOWN: &[&str] = &[
        // Instant.toString prints through these two from java.time, outside their package.
        "java/time/format/DateTimeFormatterBuilder$InstantPrinterParser: public here, but the JDK has no public class of that name",
        "java/time/format/DateTimePrintContext: public here, but the JDK has no public class of that name",
        // InstantPrinterParser's public parse method takes it.
        "java/time/format/DateTimeParseContext: public here, but the JDK has no public class of that name",
    ];
    let checker_src = r#"
import java.io.IOException;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassModel;
import java.lang.classfile.constantpool.ClassEntry;
import java.lang.reflect.AccessFlag;
import java.net.URI;
import java.nio.file.FileSystem;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Stream;

// Compares the shape of each library class under a package prefix with the build JDK's class of
// the same name, as far as a program compiled against the JDK can see it.
//
// A difference that a library superclass outside the prefix causes is printed as INHERITED and
// does not fail, because it belongs to that superclass. Every other difference fails unless it is
// passed as a known difference, word for word; a known difference that no longer occurs fails too.
//
// args: <stdlib classes dir> <package prefix, e.g. java/time/> [known difference ...]
public class CheckStdlibShapes {
    private static final ClassFile CF = ClassFile.of();
    private static final Map<String, Path> jdkClasses = new HashMap<>();
    private static final Map<String, ClassModel> jdkCache = new HashMap<>();
    private static final Map<String, ClassModel> libCache = new HashMap<>();
    private static Path libDir;

    private static void indexJdk(FileSystem jrt) throws IOException {
        try (Stream<Path> mods = Files.list(jrt.getPath("/modules"))) {
            for (Path mod : mods.toList()) {
                try (Stream<Path> walk = Files.walk(mod)) {
                    walk.filter(p -> p.toString().endsWith(".class")).forEach(p -> {
                        String rel = mod.relativize(p).toString();
                        if (!rel.equals("module-info.class")) {
                            jdkClasses.putIfAbsent(rel.substring(0, rel.length() - 6), p);
                        }
                    });
                }
            }
        }
    }

    private static ClassModel jdk(String internal) throws IOException {
        if (!jdkCache.containsKey(internal)) {
            Path p = jdkClasses.get(internal);
            jdkCache.put(internal, p == null ? null : CF.parse(Files.readAllBytes(p)));
        }
        return jdkCache.get(internal);
    }

    // The library's class, or the JDK's when the library has none: a supertype the library does
    // not define resolves to the JDK's class at run time.
    private static ClassModel lib(String internal) throws IOException {
        if (!libCache.containsKey(internal)) {
            Path p = libDir.resolve(internal + ".class");
            libCache.put(internal, Files.exists(p) ? CF.parse(Files.readAllBytes(p)) : jdk(internal));
        }
        return libCache.get(internal);
    }

    private static boolean jdkPublic(String internal) throws IOException {
        ClassModel m = jdk(internal);
        return m != null && m.flags().has(AccessFlag.PUBLIC);
    }

    private static Set<String> supertypes(ClassModel start, boolean library) throws IOException {
        Set<String> out = new TreeSet<>();
        List<ClassModel> work = new ArrayList<>(List.of(start));
        while (!work.isEmpty()) {
            ClassModel m = work.remove(work.size() - 1);
            List<String> direct = new ArrayList<>();
            m.superclass().ifPresent(s -> direct.add(s.asInternalName()));
            for (ClassEntry i : m.interfaces()) {
                direct.add(i.asInternalName());
            }
            for (String s : direct) {
                if (out.add(s)) {
                    ClassModel next = library ? lib(s) : jdk(s);
                    if (next == null) {
                        throw new IllegalStateException("cannot resolve supertype " + s);
                    }
                    work.add(next);
                }
            }
        }
        return out;
    }

    private static String kind(ClassModel m) {
        var f = m.flags();
        if (f.has(AccessFlag.ANNOTATION)) {
            return "annotation";
        }
        if (f.has(AccessFlag.INTERFACE)) {
            return "interface";
        }
        return f.has(AccessFlag.ENUM) ? "enum" : "class";
    }

    private static boolean isAnonymous(String internal) {
        int idx = internal.lastIndexOf('$');
        return idx >= 0 && idx + 1 < internal.length()
            && internal.substring(idx + 1).chars().allMatch(Character::isDigit);
    }

    public static void main(String[] args) throws Exception {
        libDir = Path.of(args[0]);
        String prefix = args[1];
        Set<String> known = new TreeSet<>(List.of(args).subList(2, args.length));
        indexJdk(FileSystems.getFileSystem(URI.create("jrt:/")));

        List<Path> files;
        try (Stream<Path> walk = Files.walk(libDir.resolve(prefix))) {
            files = walk.filter(p -> p.toString().endsWith(".class")).sorted().toList();
        }
        int compared = 0;
        List<String> problems = new ArrayList<>();
        Set<String> inherited = new TreeSet<>();
        for (Path p : files) {
            String rel = libDir.relativize(p).toString();
            String name = rel.substring(0, rel.length() - 6);
            ClassModel ours = lib(name);
            if (isAnonymous(name) || ours.flags().has(AccessFlag.SYNTHETIC)) {
                continue;
            }
            boolean oursPublic = ours.flags().has(AccessFlag.PUBLIC);
            if (!jdkPublic(name)) {
                if (oursPublic) {
                    problems.add(name + ": public here, but the JDK has no public class of that name");
                }
                continue;
            }
            compared++;
            ClassModel theirs = jdk(name);
            if (!oursPublic) {
                problems.add(name + ": public in the JDK, not public here");
            }
            if (!kind(ours).equals(kind(theirs))) {
                problems.add(name + ": " + kind(ours) + " here, " + kind(theirs) + " in the JDK");
                continue;
            }
            // Final and abstract matter only when a program can subclass or instantiate the JDK's
            // class, which takes a public or protected constructor.
            boolean constructible = theirs.methods().stream().anyMatch(mm ->
                mm.methodName().equalsString("<init>")
                    && (mm.flags().has(AccessFlag.PUBLIC) || mm.flags().has(AccessFlag.PROTECTED)));
            if (constructible && ours.flags().has(AccessFlag.FINAL) && !theirs.flags().has(AccessFlag.FINAL)) {
                problems.add(name + ": final here, not final in the JDK");
            }
            if (constructible && kind(ours).equals("class") && ours.flags().has(AccessFlag.ABSTRACT)
                    && !theirs.flags().has(AccessFlag.ABSTRACT)) {
                problems.add(name + ": abstract here, not abstract in the JDK");
            }
            Set<String> mine = supertypes(ours, true);
            for (String s : supertypes(theirs, false)) {
                if (!jdkPublic(s) || mine.contains(s)) {
                    continue;
                }
                String culprit = outsideSuperclassLacking(ours, prefix, s);
                if (culprit != null) {
                    inherited.add(culprit + " lacks the JDK's supertype " + s);
                } else {
                    problems.add(name + ": lacks the JDK's supertype " + s);
                }
            }
        }
        List<String> failures = new ArrayList<>();
        for (String m : problems) {
            if (!known.remove(m)) {
                failures.add("MISMATCH " + m);
            }
        }
        known.forEach(k -> failures.add("STALE known difference no longer occurs: " + k));
        System.out.println("compared_classes=" + compared);
        inherited.forEach(m -> System.out.println("INHERITED " + m));
        failures.forEach(System.out::println);
        System.exit(failures.isEmpty() ? 0 : 1);
    }

    // The nearest library superclass outside the prefix that lacks supertype s while the JDK's
    // class of that name has it, or null.
    private static String outsideSuperclassLacking(ClassModel ours, String prefix, String s)
            throws IOException {
        ClassModel m = ours;
        while (m.superclass().isPresent()) {
            String sup = m.superclass().get().asInternalName();
            ClassModel theirs = jdk(sup);
            if (!sup.startsWith(prefix) && theirs != null && supertypes(theirs, false).contains(s)
                    && !supertypes(lib(sup), true).contains(s)) {
                return sup;
            }
            m = lib(sup);
        }
        return null;
    }
}
"#;

    let src_dir = TempDir::new().expect("temp dir");
    let java_file = src_dir.path().join("CheckStdlibShapes.java");
    fs::write(&java_file, checker_src).expect("write CheckStdlibShapes.java");
    let (workdir, _) = compile_java_sources(&[java_file], &[]);

    let out = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("CheckStdlibShapes")
        .arg(stdlib_classes_dir())
        .arg("java/time/")
        .args(KNOWN)
        .output()
        .expect("run CheckStdlibShapes");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "java.time class shapes differ from the build JDK:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let compared: usize = stdout
        .lines()
        .find_map(|l| l.strip_prefix("compared_classes="))
        .expect("compared_classes line")
        .parse()
        .expect("usize");
    assert!(
        compared >= 60,
        "unexpectedly small java.time comparison: {compared} classes"
    );
}

/// No library type leaves abstract what the JDK implements: a program that relies on the JDK's
/// body, by inheriting a default or by creating the class, is refused.
#[test]
fn library_types_are_no_more_abstract_than_the_jdk() {
    let out = oracle::java()
        .arg(workspace_root().join("tests/hierarchy/AbstractMembers.java"))
        .arg(stdlib_classes_dir())
        .output()
        .expect("failed to run java");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("class names are UTF-8");
    let mut lines: Vec<&str> = stdout.lines().collect();
    let compared = lines.pop().and_then(|l| l.strip_prefix("compared "));
    assert!(
        compared.and_then(|n| n.parse::<usize>().ok()) > Some(400),
        "the comparison is partial: {stdout}"
    );

    // Classes that are abstract here on purpose, with the methods that makes abstract.
    for class in [
        "java/time/format/DateTimeTextProvider",
        "java/time/zone/ZoneRules",
    ] {
        let before = lines.len();
        lines.retain(|line| line.split(' ').nth(1) != Some(class));
        assert!(
            lines.len() < before,
            "{class} is no longer abstract; remove it"
        );
    }
    assert!(lines.is_empty(), "{lines:#?}");
}

/// The classes of `source`, whose entry class is `Main`, with `edit` applied to the class
/// `edited`. `javac` cannot write such a program, and the JVM must refuse it with `error`.
fn hand_made_program(
    source: &str,
    edited: &str,
    error: &str,
    edit: &dyn Fn(&mut ristretto_classfile::ClassFile),
) -> Vec<Vec<u8>> {
    let (java, program) = edited_program(source, edited, edit);
    let stderr = String::from_utf8_lossy(&java.stderr);
    assert!(
        !java.status.success() && stderr.contains(error),
        "the JVM refuses the class with {error}: {stderr}"
    );
    program
}

/// As `hand_made_program`, for an edit the JVM accepts: the program still runs there.
fn linked_hand_made_program(
    source: &str,
    edited: &str,
    edit: &dyn Fn(&mut ristretto_classfile::ClassFile),
) -> Vec<Vec<u8>> {
    let (java, program) = edited_program(source, edited, edit);
    assert!(
        java.status.success(),
        "the JVM runs the class: {}",
        String::from_utf8_lossy(&java.stderr)
    );
    program
}

/// Compiles `source`, edits the class `edited`, and runs `Main` on the JVM.
fn edited_program(
    source: &str,
    edited: &str,
    edit: &dyn Fn(&mut ristretto_classfile::ClassFile),
) -> (std::process::Output, Vec<Vec<u8>>) {
    let src_dir = TempDir::new().expect("temp dir");
    let path = src_dir.path().join("Main.java");
    fs::write(&path, source).expect("write source");
    let (workdir, class_paths) = compile_java_sources(&[path], &[]);
    let class_path = class_paths
        .iter()
        .find(|p| p.file_stem().is_some_and(|s| s == edited))
        .expect("compiled class");
    let original = fs::read(class_path).expect("read class");
    let mut class = ristretto_classfile::ClassFile::from_bytes(&original).expect("parse");
    edit(&mut class);
    let mut patched = Vec::new();
    class.to_bytes(&mut patched).expect("serialize");
    fs::write(class_path, patched).expect("write class");

    let java = oracle::java()
        .arg("-cp")
        .arg(workdir.path())
        .arg("Main")
        .output()
        .expect("failed to run java");

    let program = class_paths
        .iter()
        .map(|p| fs::read(p).expect("read class"))
        .collect();
    (java, program)
}

/// The UTF-8 constant at `index`.
fn utf8_of(pool: &ristretto_classfile::ConstantPool<'_>, index: u16) -> String {
    pool.try_get_utf8(index).expect("a name").to_rust_string()
}

/// The bootstrap methods of a class that has some.
fn bootstrap_methods_mut<'a>(
    class: &'a mut ristretto_classfile::ClassFile<'_>,
) -> &'a mut Vec<ristretto_classfile::attributes::BootstrapMethod> {
    class
        .attributes
        .iter_mut()
        .find_map(|a| match a {
            ristretto_classfile::attributes::Attribute::BootstrapMethods { methods, .. } => {
                Some(methods)
            }
            _ => None,
        })
        .expect("a class with bootstrap methods")
}

/// A refused instruction is a finding of its method, in check mode and in a compile.
fn assert_site_refused(program: &[Vec<u8>], kind: &FindingKind) {
    let whole =
        check_program_bytes_with_stdlib(program, stdlib_classes()).expect("check mode reports");
    let reached = check_reachable_program_bytes_with_stdlib(program, stdlib_classes(), "Main")
        .expect("check mode reports");
    for report in [&whole, &reached] {
        let findings = all_program_findings(report);
        assert!(findings.iter().any(|f| f.kind == *kind), "{findings:#?}");
    }
    let tmp = TempDir::new().expect("temp dir");
    let err = compile_error(&tmp, &with_stdlib(program), "Main");
    assert_eq!(err.finding().map(|f| &f.kind), Some(kind), "{err}");
}

/// A refused class stops check mode and a compile before any method is read.
fn assert_class_refused(program: &[Vec<u8>], class: &str, kind: &FindingKind) {
    let tmp = TempDir::new().expect("temp dir");
    let errors = [
        check_program_bytes_with_stdlib(program, stdlib_classes()).expect_err("refused"),
        check_reachable_program_bytes_with_stdlib(program, stdlib_classes(), "Main")
            .expect_err("refused"),
        compile_error(&tmp, &with_stdlib(program), "Main"),
    ];
    for err in errors {
        let finding = err.finding().unwrap_or_else(|| panic!("no finding: {err}"));
        assert_eq!(
            (&finding.kind, finding.location.class.as_str()),
            (kind, class)
        );
    }
}

#[test]
fn a_bootstrap_method_with_too_few_arguments_is_a_finding() {
    let concat = "public class Main { public static void main(String[] args) { \
                  System.out.println(\"n=\" + args.length); } }";
    let record = "public class Main { record R(int x) {} \
                  public static void main(String[] args) { \
                  System.out.println(new R(args.length)); } }";
    let cases = [
        (
            concat,
            "Main",
            "StringConcatFactory",
            "makeConcatWithConstants",
            1,
            0,
        ),
        (record, "Main$R", "ObjectMethods", "bootstrap", 2, 0),
        (record, "Main$R", "ObjectMethods", "bootstrap", 2, 1),
    ];
    for (source, edited, factory, name, expected, found) in cases {
        let program = hand_made_program(source, edited, "BootstrapMethodError", &|class| {
            for bootstrap in bootstrap_methods_mut(class) {
                bootstrap.arguments.truncate(found);
            }
        });
        let package = if factory == "ObjectMethods" {
            "java/lang/runtime"
        } else {
            "java/lang/invoke"
        };
        assert_site_refused(
            &program,
            &FindingKind::MissingBootstrapArguments {
                owner: format!("{package}/{factory}"),
                name: name.to_owned(),
                expected,
                found,
            },
        );
    }
}

#[test]
fn a_concat_recipe_that_disagrees_with_its_arguments_is_a_finding() {
    let source = "public class Main { public static void main(String[] args) { \
                  System.out.println(\"n=\" + args.length); } }";
    // `\u{1}` takes the site's next argument, `\u{2}` the bootstrap's next constant.
    let cases = [
        ("n=\u{1}\u{1}", ConcatPart::Argument, 2, 1),
        ("n=", ConcatPart::Argument, 0, 1),
        ("n=\u{1}\u{2}", ConcatPart::Constant, 1, 0),
    ];
    for (recipe, part, tags, supplied) in cases {
        let program = hand_made_program(source, "Main", "BootstrapMethodError", &|class| {
            let recipe = class.constant_pool.add_string(recipe).expect("add");
            for bootstrap in bootstrap_methods_mut(class) {
                bootstrap.arguments[0] = recipe;
            }
        });
        assert_site_refused(
            &program,
            &FindingKind::ConcatRecipeMismatch {
                part,
                tags,
                supplied,
            },
        );
    }
}

/// A call site of 100 `long`s and an `int` takes 201 slots. The JVM fails to link it, and `javac`
/// would have split the concatenation in two. 100 `long`s alone are the 200 slots it accepts.
#[test]
fn a_concat_call_site_over_the_slot_limit_is_a_finding() {
    use ristretto_classfile::attributes::{Attribute, Instruction};

    let source = "public class Main { public static void main(String[] args) { \
                  System.out.println(\"n=\" + args.length); } }";
    let program = hand_made_program(source, "Main", "BootstrapMethodError", &|class| {
        let longs = 100;
        let descriptor = format!("({}I)Ljava/lang/String;", "J".repeat(longs));
        let recipe = class
            .constant_pool
            .add_string("\u{1}".repeat(longs + 1))
            .expect("add");
        let bootstrap = bootstrap_methods_mut(class);
        bootstrap[0].arguments[0] = recipe;
        let site = class
            .constant_pool
            .add_invoke_dynamic(0, "makeConcatWithConstants", &descriptor)
            .expect("add");
        let main = class
            .methods
            .iter_mut()
            .find(|m| utf8_of(&class.constant_pool, m.name_index) == "main")
            .expect("main");
        let Some(Attribute::Code {
            max_stack, code, ..
        }) = main
            .attributes
            .iter_mut()
            .find(|a| matches!(a, Attribute::Code { .. }))
        else {
            panic!("main has no code");
        };
        *max_stack = 210;
        let at = code
            .iter()
            .position(|i| matches!(i, Instruction::Invokedynamic(_)))
            .expect("the concatenation site");
        let mut pushes = vec![Instruction::Lconst_0; longs];
        pushes.push(Instruction::Iconst_1);
        code.splice(
            at - 2..=at,
            pushes.into_iter().chain([Instruction::Invokedynamic(site)]),
        );
    });
    assert_site_refused(&program, &FindingKind::ConcatTooManySlots { slots: 201 });
}

/// The method is abstract, so only the table entry of the class that leaves it unimplemented
/// reads its descriptor.
#[test]
fn a_method_descriptor_that_does_not_parse_is_a_finding() {
    let source = "public class Main { interface I { void m(); } \
                  static final class C implements I { public void m() {} } \
                  public static void main(String[] args) { I i = new C(); i.m(); } }";
    for descriptor in ["(Q)V", "()", "V"] {
        let program = hand_made_program(source, "Main$I", "ClassFormatError", &|class| {
            let bad = class.constant_pool.add_utf8(descriptor).expect("add");
            class.methods[0].descriptor_index = bad;
        });
        assert_class_refused(
            &program,
            "Main$I",
            &FindingKind::MalformedDescriptor {
                descriptor: descriptor.to_owned(),
            },
        );
    }
}

#[test]
fn a_malformed_array_class_name_is_a_finding() {
    use ristretto_classfile::Constant;
    let source = "public class Main { public static void main(String[] args) { \
                  Object o = args; System.out.println(((String[]) o).length); } }";
    for name in ["[Ljava/lang/String", "[II", "["] {
        let program = hand_made_program(source, "Main", "ClassFormatError", &|class| {
            let cp = &mut class.constant_pool;
            let entry = (1..u16::try_from(cp.len()).expect("pool size"))
                .find(|&i| {
                    cp.try_get_class(i)
                        .is_ok_and(|n| n.to_rust_string() == "[Ljava/lang/String;")
                })
                .expect("the cast's class");
            let bad = cp.add_utf8(name).expect("add");
            cp.set(entry, Constant::Class(bad)).expect("replace");
        });
        assert_class_refused(
            &program,
            "Main",
            &FindingKind::MalformedDescriptor {
                descriptor: name.to_owned(),
            },
        );
    }
}

/// A record beside a class with a field of the same name further in, for forged
/// `ObjectMethods` sites. `R`'s one bootstrap method serves its three generated methods.
const RECORD_PROGRAM: &str = "public class Main { \
    static final class Other { Object padding; String text; int n; } \
    record R(String text, int n) { static int count; } \
    public static void main(String[] args) { \
        R r = new R(\"real\", 1); \
        System.out.println(r); \
        System.out.println(r.hashCode()); \
        System.out.println(r.equals(new R(\"real\", 1))); \
        System.out.println(new Other()); \
    } }";

fn forged_record(
    error: Option<&str>,
    edit: &dyn Fn(&mut ristretto_classfile::ClassFile),
) -> Vec<Vec<u8>> {
    match error {
        Some(error) => hand_made_program(RECORD_PROGRAM, "Main$R", error, edit),
        None => linked_hand_made_program(RECORD_PROGRAM, "Main$R", edit),
    }
}

fn assert_mismatch(program: &[Vec<u8>], site: BootstrapMismatch) {
    assert_site_refused(program, &FindingKind::BootstrapSiteMismatch { site });
}

/// A `getfield` handle on `owner.name`.
fn add_getter(
    class: &mut ristretto_classfile::ClassFile,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> u16 {
    let pool = &mut class.constant_pool;
    let owner = pool.add_class(owner).expect("add");
    let field = pool.add_field_ref(owner, name, descriptor).expect("add");
    pool.add_method_handle(ristretto_classfile::ReferenceKind::GetField, field)
        .expect("add")
}

/// Points the `invokedynamic` named `name` at a new constant with `bootstrap` and `descriptor`.
fn retarget_site(
    class: &mut ristretto_classfile::ClassFile,
    method: &str,
    bootstrap: u16,
    name: &str,
    descriptor: &str,
) {
    use ristretto_classfile::attributes::{Attribute, Instruction};

    let site = class
        .constant_pool
        .add_invoke_dynamic(bootstrap, name, descriptor)
        .expect("add");
    let method = class
        .methods
        .iter_mut()
        .find(|m| utf8_of(&class.constant_pool, m.name_index) == method)
        .expect("the method");
    let Some(Attribute::Code {
        code, attributes, ..
    }) = method
        .attributes
        .iter_mut()
        .find(|a| matches!(a, Attribute::Code { .. }))
    else {
        panic!("the method has code");
    };
    // The debug tables hold byte offsets, which a longer call would move. The methods edited
    // here have no branches, so no stack map is among them.
    attributes.clear();
    // The site itself, or the placeholder call that stands for it in straight-line code.
    let call = code
        .iter_mut()
        .find(|i| {
            matches!(
                i,
                Instruction::Invokedynamic(_) | Instruction::Invokestatic(_)
            )
        })
        .expect("a call");
    *call = Instruction::Invokedynamic(site);
}

#[test]
fn an_object_methods_site_that_names_another_class_is_a_finding() {
    let program = forged_record(Some("BootstrapMethodError"), &|class| {
        let other = class.constant_pool.add_class("Main$Other").expect("add");
        bootstrap_methods_mut(class)[0].arguments[0] = other;
    });
    assert_mismatch(
        &program,
        BootstrapMismatch::RecordClass {
            class: "Main$Other".to_owned(),
        },
    );
}

/// `ObjectMethods` itself links these, and `javac` writes none of them.
#[test]
fn an_object_methods_site_in_a_class_that_is_no_record_is_a_finding() {
    use ristretto_classfile::{ClassAccessFlags, attributes::Attribute};

    use ristretto_classfile::attributes::Instruction;

    let edits: [&dyn Fn(&mut ristretto_classfile::ClassFile); 3] = [
        &|class| {
            class
                .attributes
                .retain(|a| !matches!(a, Attribute::Record { .. }));
        },
        &|class| class.access_flags.remove(ClassAccessFlags::FINAL),
        // A direct subclass of `Object`, whose constructor calls `Object`'s.
        &|class| {
            let pool = &mut class.constant_pool;
            let object = pool.add_class("java/lang/Object").expect("add");
            let init = pool.add_method_ref(object, "<init>", "()V").expect("add");
            class.super_class = object;
            for method in &mut class.methods {
                for attribute in &mut method.attributes {
                    if let Attribute::Code { code, .. } = attribute {
                        for instruction in code {
                            if matches!(instruction, Instruction::Invokespecial(_)) {
                                *instruction = Instruction::Invokespecial(init);
                            }
                        }
                    }
                }
            }
        },
    ];
    for edit in edits {
        assert_mismatch(
            &forged_record(None, edit),
            BootstrapMismatch::NotARecord {
                class: "Main$R".to_owned(),
            },
        );
    }
}

#[test]
fn an_object_methods_handle_with_another_descriptor_is_a_finding() {
    let descriptor = "(Ljava/lang/Object;)V";
    let program = forged_record(Some("NoSuchMethodError"), &|class| {
        let pool = &mut class.constant_pool;
        let owner = pool
            .add_class("java/lang/runtime/ObjectMethods")
            .expect("add");
        let method = pool
            .add_method_ref(owner, "bootstrap", descriptor)
            .expect("add");
        let handle = pool
            .add_method_handle(ristretto_classfile::ReferenceKind::InvokeStatic, method)
            .expect("add");
        bootstrap_methods_mut(class)[0].bootstrap_method_ref = handle;
    });
    assert_mismatch(
        &program,
        BootstrapMismatch::BootstrapHandle {
            handle_kind: MethodHandleKind::InvokeStatic,
            descriptor: descriptor.to_owned(),
        },
    );
}

#[test]
fn an_object_methods_call_site_with_another_descriptor_is_a_finding() {
    let cases = [
        ("toString", "(Ljava/lang/Object;)Ljava/lang/String;"),
        ("hashCode", "(Ljava/lang/Object;)I"),
        ("equals", "(Ljava/lang/Object;Ljava/lang/Object;)Z"),
    ];
    for (name, descriptor) in cases {
        let program = forged_record(Some("BootstrapMethodError"), &|class| {
            retarget_site(class, name, 0, name, descriptor);
        });
        assert_mismatch(
            &program,
            BootstrapMismatch::RecordCallSite {
                method_name: name.to_owned(),
                descriptor: descriptor.to_owned(),
            },
        );
    }
}

#[test]
fn an_object_methods_site_for_another_method_is_a_finding() {
    let program = forged_record(Some("BootstrapMethodError"), &|class| {
        retarget_site(class, "hashCode", 0, "compareTo", "(LMain$R;)I");
    });
    assert_site_refused(
        &program,
        &FindingKind::UnsupportedObjectMethodsTarget {
            method_name: "compareTo".to_owned(),
        },
    );
}

/// Arguments are the record class, the name list `text;n` and a getter for each component.
#[test]
fn an_object_methods_name_list_or_getter_count_off_the_components_is_a_finding() {
    let count = |names, getters| BootstrapMismatch::RecordComponentCount {
        components: 2,
        names,
        getters,
    };
    let fewer_names = forged_record(Some("BootstrapMethodError"), &|class| {
        let names = class.constant_pool.add_string("text").expect("add");
        bootstrap_methods_mut(class)[0].arguments[1] = names;
    });
    assert_mismatch(&fewer_names, count(1, 2));

    let fewer_getters = forged_record(Some("BootstrapMethodError"), &|class| {
        bootstrap_methods_mut(class)[0].arguments.truncate(3);
    });
    assert_mismatch(&fewer_getters, count(2, 1));

    let more_getters = forged_record(Some("BootstrapMethodError"), &|class| {
        let arguments = &mut bootstrap_methods_mut(class)[0].arguments;
        arguments.push(arguments[2]);
    });
    assert_mismatch(&more_getters, count(2, 3));
}

#[test]
fn an_object_methods_getter_off_its_component_is_a_finding() {
    let getter =
        |index, owner: &str, name: &str, descriptor: &str| BootstrapMismatch::RecordGetter {
            index,
            owner: owner.to_owned(),
            name: name.to_owned(),
            descriptor: descriptor.to_owned(),
        };

    let foreign = forged_record(Some("BootstrapMethodError"), &|class| {
        let handle = add_getter(class, "Main$Other", "text", "Ljava/lang/String;");
        bootstrap_methods_mut(class)[0].arguments[2] = handle;
    });
    assert_mismatch(
        &foreign,
        getter(0, "Main$Other", "text", "Ljava/lang/String;"),
    );

    let undeclared = forged_record(Some("NoSuchFieldError"), &|class| {
        let handle = add_getter(class, "Main$R", "absent", "I");
        bootstrap_methods_mut(class)[0].arguments[3] = handle;
    });
    assert_mismatch(&undeclared, getter(1, "Main$R", "absent", "I"));

    // `count` has the type of the component `n` and is static.
    let of_static = forged_record(Some("IllegalAccessError"), &|class| {
        let handle = add_getter(class, "Main$R", "count", "I");
        bootstrap_methods_mut(class)[0].arguments[3] = handle;
    });
    assert_mismatch(&of_static, getter(1, "Main$R", "count", "I"));

    // `ObjectMethods` links the getters in either order. Each must have its component's type.
    let swapped = forged_record(None, &|class| {
        bootstrap_methods_mut(class)[0].arguments.swap(2, 3);
    });
    assert_mismatch(&swapped, getter(0, "Main$R", "n", "I"));
}

/// The factory returns a `String`, so a site typed as another class would give the program a
/// string it takes for that class.
#[test]
fn a_concat_call_site_that_cannot_return_a_string_is_a_finding() {
    let source = "public class Main { \
        static final class Box { long pad; Object held; } \
        static Box make(String s) { return box(s); } \
        static Box box(String s) { return null; } \
        static String join(String s) { return \"<\" + s + \">\"; } \
        public static void main(String[] args) { \
            System.out.println(join(\"x\")); \
            System.out.println(make(\"abc\").held); \
        } }";
    let descriptor = "(Ljava/lang/String;)LMain$Box;";
    let program = hand_made_program(source, "Main", "StringConcatException", &|class| {
        retarget_site(class, "make", 0, "makeConcatWithConstants", descriptor);
    });
    assert_mismatch(
        &program,
        BootstrapMismatch::ConcatCallSite {
            descriptor: descriptor.to_owned(),
        },
    );
}

/// The factory links a site that returns a supertype of `String`. JDK 25 fails to generate one
/// with a single argument, so these take two.
#[test]
fn a_concat_call_site_that_returns_a_supertype_of_string_builds() {
    for supertype in [
        "java/lang/Object",
        "java/lang/CharSequence",
        "java/lang/Comparable",
        "java/io/Serializable",
    ] {
        let class = supertype.replace('/', ".");
        let source = format!(
            "public class Main {{ \
             static {class} make(String s, int n) {{ return box(s, n); }} \
             static {class} box(String s, int n) {{ return null; }} \
             static String join(String s, int n) {{ return \"<\" + s + n + \">\"; }} \
             public static void main(String[] args) {{ \
                 System.out.println(join(\"x\", 1)); \
                 System.out.println(make(\"abc\", 2)); \
             }} }}"
        );
        let program = linked_hand_made_program(&source, "Main", &|class| {
            let descriptor = format!("(Ljava/lang/String;I)L{supertype};");
            retarget_site(class, "make", 0, "makeConcatWithConstants", &descriptor);
        });
        let report = check_reachable_program_bytes_with_stdlib(&program, stdlib_classes(), "Main")
            .expect("check mode reports");
        assert_eq!(all_program_findings(&report), Vec::<&Finding>::new());
    }
}

/// The switch bootstraps return an `int` from a selector and a restart index. A site typed to
/// return a reference would give the program that `int` as a pointer.
#[test]
fn a_switch_call_site_of_another_shape_is_a_finding() {
    let source = "public class Main { \
        static String make(Object o) { return name(o, 0); } \
        static String name(Object o, int at) { return null; } \
        static int pick(Object o) { \
            return switch (o) { case Integer i -> 1; default -> 0; }; } \
        public static void main(String[] args) { \
            System.out.println(pick(\"a\")); \
            System.out.println(make(\"a\")); \
        } }";
    let descriptor = "(Ljava/lang/Object;I)Ljava/lang/String;";
    let program = hand_made_program(source, "Main", "BootstrapMethodError", &|class| {
        retarget_site(class, "make", 0, "typeSwitch", descriptor);
    });
    assert_mismatch(
        &program,
        BootstrapMismatch::SwitchCallSite {
            method_name: "typeSwitch".to_owned(),
            descriptor: descriptor.to_owned(),
        },
    );
}

/// An `enumSwitch` selector must also be a class.
#[test]
fn an_enum_switch_call_site_of_another_shape_is_a_finding() {
    let source = "public class Main { \
        enum E { A, B } \
        static String text(E e) { return toText(e, 0); } \
        static String toText(E e, int at) { return null; } \
        static int number(int x) { return toNumber(x, 0); } \
        static int toNumber(int x, int at) { return 0; } \
        static int pick(E e) { \
            return switch (e) { case A -> 1; case null, default -> 0; }; } \
        public static void main(String[] args) { \
            System.out.println(pick(E.A)); \
            System.out.println(text(E.A)); \
            System.out.println(number(1)); \
        } }";
    let cases = [
        ("text", "(LMain$E;I)Ljava/lang/String;"),
        ("number", "(II)I"),
    ];
    for (method, descriptor) in cases {
        let program = hand_made_program(source, "Main", "BootstrapMethodError", &|class| {
            retarget_site(class, method, 0, "enumSwitch", descriptor);
        });
        assert_mismatch(
            &program,
            BootstrapMismatch::SwitchCallSite {
                method_name: "enumSwitch".to_owned(),
                descriptor: descriptor.to_owned(),
            },
        );
    }
}

/// The JVM links a primitive selector with any label and boxes the value to test it. The
/// lifter would test a `String` or class label against the value as an object reference.
/// `javac` writes a primitive selector only with preview features.
#[test]
fn a_switch_label_a_primitive_selector_cannot_be_tested_against_is_a_finding() {
    enum Label {
        Text,
        Class,
        Int,
    }
    let cases = [
        ("int", "I", Label::Text),
        ("int", "I", Label::Class),
        ("long", "J", Label::Int),
        ("boolean", "Z", Label::Int),
    ];
    for (primitive, selector, label) in cases {
        let source = format!(
            "public class Main {{ \
             static int make({primitive} x) {{ return name(x, 0); }} \
             static int name({primitive} x, int at) {{ return 0; }} \
             static int pick(Object o) {{ \
                 return switch (o) {{ case Integer i -> 1; default -> 0; }}; }} \
             public static void main(String[] args) {{ \
                 System.out.println(pick(\"a\")); \
                 System.out.println(make(({primitive}) {value})); \
             }} }}",
            value = if primitive == "boolean" { "true" } else { "5" },
        );
        let program = linked_hand_made_program(&source, "Main", &|class| {
            let argument = match label {
                Label::Text => class.constant_pool.add_string("x"),
                Label::Class => class.constant_pool.add_class("java/lang/Integer"),
                Label::Int => class.constant_pool.add_integer(1),
            }
            .expect("add");
            let bootstraps = bootstrap_methods_mut(class);
            let mut own = bootstraps[0].clone();
            own.arguments = vec![argument];
            bootstraps.push(own);
            let own = u16::try_from(bootstraps.len() - 1).expect("few bootstrap methods");
            retarget_site(class, "make", own, "typeSwitch", &format!("({selector}I)I"));
        });
        assert_mismatch(
            &program,
            BootstrapMismatch::SwitchLabel {
                label: 0,
                selector: selector.to_owned(),
            },
        );
    }
}

/// Locking the lifter cannot pair is a finding: an exit with no entry, and a return with the
/// lock held. Check mode names each method's fault, and a normal compile stops on one of them.
/// `javac`'s synchronized block in the caller gives none.
#[test]
fn unstructured_locking_is_a_finding() {
    use brolga_frontend::locking::LockingFault;
    use ristretto_classfile::attributes::Instruction::{
        Aload_0, Monitorenter, Monitorexit, Return,
    };
    let tmp = TempDir::new().expect("temp dir");
    let user = tmp.path().join("LockUser.java");
    fs::write(
        &user,
        "public class LockUser {\n    public static void main(String[] args) {\n        Object o = new Object();\n        synchronized (o) {\n            Locks.exitOnly(o);\n        }\n        Locks.enterOnly(o);\n    }\n}\n",
    )
    .unwrap();
    let locks = tmp.path().join("Locks.java");
    fs::write(
        &locks,
        "public class Locks {\n    public static void exitOnly(Object o) {}\n    public static void enterOnly(Object o) {}\n}\n",
    )
    .unwrap();
    let (dir, paths) = compile_java_sources(&[user, locks], &[]);
    fs::write(
        dir.path().join("Locks.class"),
        object_methods_class(
            "Locks",
            vec![
                ("exitOnly", vec![Aload_0, Monitorexit, Return]),
                ("enterOnly", vec![Aload_0, Monitorenter, Return]),
            ],
        ),
    )
    .unwrap();
    let bins: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();

    let report = check_program_bytes(&bins).expect("check succeeds");
    let mut faults: Vec<(String, LockingFault)> = Vec::new();
    for class in &report.program_classes {
        for method in &class.methods {
            for finding in &method.findings {
                match finding.kind {
                    FindingKind::UnstructuredLocking { fault } => {
                        faults.push((format!("{}.{}", class.class, method.name), fault));
                    }
                    ref other => panic!("unexpected finding {other:?}"),
                }
            }
        }
    }
    faults.sort();
    assert_eq!(
        faults,
        [
            ("Locks.enterOnly".to_owned(), LockingFault::ReturnWhileHeld),
            ("Locks.exitOnly".to_owned(), LockingFault::ExitWithoutLock),
        ]
    );

    let error = compile_error(&tmp, &bins, "LockUser");
    assert!(
        matches!(
            error.finding().map(|f| &f.kind),
            Some(FindingKind::UnstructuredLocking { .. })
        ),
        "{error}"
    );
}

/// A call through an interface the build lacks is that unresolved interface method, in check mode
/// and in a compile with the optimizer on or off. The receiver check before the call never
/// reports it, and no layout exists to test it against. An interface that is present, with a
/// superinterface or an implementer missing, is a finding about the missing class.
#[test]
fn a_call_through_a_missing_interface_is_a_finding() {
    let dir = TempDir::new().expect("temp dir");
    let sources = [
        ("Gone", "public interface Gone { void f(); }"),
        (
            "Declared",
            "public class Declared { static void run(Gone g) { g.f(); }\n\
             public static void main(String[] a) { run(null); } }",
        ),
        (
            "Twice",
            "public class Twice { static void run(Gone g) { g.f(); g.f(); }\n\
             public static void main(String[] a) { run(null); } }",
        ),
        (
            "Returned",
            "public class Returned { static Gone make() { return null; }\n\
             public static void main(String[] a) { make().f(); } }",
        ),
        (
            "Bound",
            "public class Bound { static Gone held;\n\
             public static void main(String[] a) { Runnable r = held::f; r.run(); } }",
        ),
        (
            "Key",
            "public class Key implements javax.security.auth.Destroyable {}",
        ),
        (
            "Implementer",
            "public class Implementer { public static void main(String[] a) {\n\
             javax.security.auth.Destroyable d = new Key(); d.isDestroyed(); } }",
        ),
        (
            "Sub",
            "public interface Sub extends javax.security.auth.Destroyable {}",
        ),
        (
            "SubReference",
            "public class SubReference { public static void main(String[] a) {\n\
             java.util.function.Consumer<Sub> c = Sub::isDestroyed; c.accept(null); } }",
        ),
        (
            "Special",
            "public interface Special extends javax.security.auth.Destroyable {\n\
             default void up() { javax.security.auth.Destroyable.super.isDestroyed(); } }",
        ),
        (
            "SpecialImpl",
            "public class SpecialImpl implements Special {\n\
             public static void main(String[] a) { new SpecialImpl().up(); } }",
        ),
        (
            "Unloadable",
            "public interface Unloadable extends Gone { void own(); }",
        ),
        (
            "MissingSuper",
            "public class MissingSuper { static void run(Unloadable u) { u.own(); }\n\
             public static void main(String[] a) { run(null); } }",
        ),
        ("Present", "public interface Present { void f(); }"),
        (
            "Lost",
            "public class Lost implements Present { public void f() {} }",
        ),
        (
            "MissingImplementer",
            "public class MissingImplementer { public static void main(String[] a) {\n\
             Present p = new Lost(); p.f(); } }",
        ),
    ];
    let paths: Vec<PathBuf> = sources
        .iter()
        .map(|(name, source)| {
            let path = dir.path().join(format!("{name}.java"));
            fs::write(&path, source).expect("write source");
            path
        })
        .collect();
    let (_classes, class_paths) = compile_java_sources(&paths, &[]);
    let binaries: Vec<Vec<u8>> = class_paths
        .iter()
        .filter(|p| {
            p.file_stem()
                .is_none_or(|stem| stem != "Gone" && stem != "Lost")
        })
        .map(|p| fs::read(p).expect("read .class"))
        .collect();

    // Each entry class, the class it lacks, and the method called through it if the finding is
    // that method.
    let destroyable = "javax/security/auth/Destroyable";
    let cases = [
        ("Declared", "Gone", Some("f")),
        ("Twice", "Gone", Some("f")),
        ("Returned", "Gone", Some("f")),
        ("Bound", "Gone", Some("f")),
        ("Implementer", destroyable, Some("isDestroyed")),
        ("SubReference", destroyable, Some("isDestroyed")),
        ("SpecialImpl", destroyable, Some("isDestroyed")),
        ("MissingSuper", "Gone", None),
        ("MissingImplementer", "Lost", None),
    ];
    for (entry, missing, method) in cases {
        let report = check_reachable_program_bytes_with_stdlib(&binaries, stdlib_classes(), entry)
            .expect("a missing interface is a finding, not a failure");
        let checked = all_program_findings(&report);
        for (build, config) in [
            ("unoptimized", brolgac::OptConfig::disabled()),
            ("optimized", brolgac::OptConfig::all_enabled()),
        ] {
            let error = brolgac::compile_program_to_executable_with_opts(
                &with_stdlib(&binaries),
                entry,
                &dir.path().join("no-runtime.a"),
                &dir.path().join(entry),
                config,
            )
            .err()
            .unwrap_or_else(|| panic!("compiling {entry} must fail"));
            let finding = error
                .finding()
                .unwrap_or_else(|| panic!("{entry} {build}: expected a finding, got {error:?}"));
            assert_eq!(
                finding.kind.missing_class(),
                Some(missing),
                "{entry} {build}: {finding}"
            );
            if let Some(method) = method {
                assert!(
                    matches!(
                        &finding.kind,
                        FindingKind::UnresolvedMethod { owner, name, .. }
                            if owner == missing && name == method
                    ),
                    "{entry} {build}: {finding}"
                );
            }
            // The kind only, since an inlined call is located in its caller.
            assert!(
                checked.iter().any(|f| f.kind == finding.kind),
                "{entry} {build}: {finding} is not in {checked:#?}"
            );
        }
    }
}

/// `--check --main` and `--run` exit 3 exactly when the build would be refused. A check does so
/// whatever else it was asked to report, in text and JSON. A program that runs keeps its status.
#[test]
fn check_and_run_exit_3_exactly_when_the_build_would_be_refused() {
    let src_dir = TempDir::new().expect("failed to create temp dir");
    let sources = [
        (
            "Connects",
            "public class Connects { public static void main(String[] args) throws Exception { \
             new java.net.DatagramSocket().close(); } }",
        ),
        (
            "Clean",
            "public class Clean { public static void main(String[] args) { \
             System.out.println(1); } }",
        ),
        (
            "Native",
            "public class Native { static native int answer(); \
             public static void main(String[] args) { System.out.println(answer()); } }",
        ),
        (
            "Exits",
            "public class Exits { public static void main(String[] args) { \
             System.out.println(\"ran\"); System.exit(Integer.parseInt(args[0])); } }",
        ),
    ]
    .map(|(name, text)| {
        let path = src_dir.path().join(format!("{name}.java"));
        fs::write(&path, text).expect("write source");
        path
    });
    let gaps = workspace_root().join("tests/fixtures/gaps/UnreachableGaps.java");
    let (workdir, _) = compile_java_sources(&[&sources[..], &[gaps]].concat(), &[]);
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_brolgac"))
            .current_dir(workdir.path())
            .args(["--no-project", "-cp", ".", "--stdlib"])
            .arg(stdlib_classes_dir())
            .args(args)
            .output()
            .expect("run brolgac")
    };
    let expect = |args: &[&str], status: i32| {
        let out = run(args);
        assert_eq!(
            out.status.code(),
            Some(status),
            "{args:?}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    let findings = |args: &[&str], status: i32| {
        let json = expect(&[args, &["--format=json"]].concat(), status);
        let report: serde_json::Value = serde_json::from_slice(&json).expect("JSON report");
        let count = |key: &str| report["summary"][key].as_u64().expect("a finding count");
        count("program_findings") + count("stdlib_findings")
    };
    // No runtime is given, so a build that is not refused stops at the link with status 1.
    let build = |main: &str, status: i32| {
        expect(
            &["--main", main, "-o", "out", "--runtime", "no-runtime.a"],
            status,
        );
    };

    // A refused program does not run, and standard error says what was refused.
    for main in ["Connects", "Native"] {
        build(main, 3);
        let out = run(&["--main", main, "--run"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(3), "{main}: {stderr}");
        let expected = match main {
            "Connects" => "error[UnresolvedClass:MissingFromLibrary]",
            "Native" => "error[NativeMethod]",
            _ => unreachable!("the loop only includes refused programs"),
        };
        assert!(stderr.contains(expected), "{main}: {stderr}");
        assert!(out.stdout.is_empty(), "{main}: {out:?}");
    }
    for main in ["Clean", "UnreachableGaps"] {
        build(main, 1);
        expect(&["--main", main, "--run"], 0);
    }
    build("Exits", 1);
    for status in [1, 3, 7] {
        let out = run(&["--main", "Exits", "--run", "--", &status.to_string()]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(status), "{stderr}");
        assert_eq!(out.stdout, b"ran\n", "{stderr}");
        assert!(!stderr.contains("unsupported construct"), "{stderr}");
    }

    let refused = ["--main", "Connects", "--check"];
    assert!(findings(&refused, 3) > 0);
    for extra in [
        &[][..],
        &["--perf"],
        &["--check-exceptions=immediate"],
        &["--check-exceptions=transitive"],
        &["--why=java.net.DatagramSocket"],
        &["--throws-all"],
        &["--throws=Connects.main"],
    ] {
        expect(&[&refused[..], extra].concat(), 3);
    }

    for main in ["Clean", "UnreachableGaps"] {
        assert_eq!(findings(&["--main", main, "--check"], 0), 0);
        expect(&["--main", main, "--check"], 0);
    }
    expect(&["--main", "Clean", "--check", "--throws=Clean.absent"], 1);

    // Without an entry class there is no program to build, so the check only lists.
    assert!(findings(&["--check"], 0) > 0);
    expect(&["--check"], 0);

    // A jar's `Main-Class` is an entry class.
    let jar = Command::new("jar")
        .current_dir(workdir.path())
        .args(["--create", "--file", "app.jar", "--main-class", "Connects"])
        .arg("Connects.class")
        .output()
        .expect("run jar");
    assert!(jar.status.success(), "{jar:?}");
    let out = Command::new(env!("CARGO_BIN_EXE_brolgac"))
        .current_dir(workdir.path())
        .args(["--no-project", "--check", "-cp", "app.jar", "--stdlib"])
        .arg(stdlib_classes_dir())
        .output()
        .expect("run brolgac");
    assert_eq!(out.status.code(), Some(3), "{out:?}");
}

#[test]
fn resource_listing_reuses_the_checked_program_without_changing_its_report() {
    let source_dir = TempDir::new().unwrap();
    let source = source_dir.path().join("ResourceApp.java");
    fs::write(
        &source,
        r#"
public class ResourceApp {
    public static void main(String[] args) {
        System.out.println(ResourceApp.class.getResourceAsStream("/data.txt"));
        System.out.println(ResourceApp.class.getResourceAsStream(args[0]));
        Gone.away();
    }
}
class Gone { static void away() {} }
"#,
    )
    .unwrap();
    let (classes, paths) = compile_java_sources(&[source], &[]);
    fs::write(classes.path().join("data.txt"), "data").unwrap();
    fs::write(classes.path().join(".hidden"), "hidden").unwrap();
    for missing in [false, true] {
        let binaries: Vec<Vec<u8>> = paths
            .iter()
            .filter(|path| !missing || path.file_name().unwrap() != "Gone.class")
            .map(|path| fs::read(path).unwrap())
            .collect();
        let provider = brolgac::classpath::Classpath::load(&[classes.path().to_path_buf()]);
        for selection in [
            brolgac::ResourceSelection::Referenced,
            brolgac::ResourceSelection::All,
        ] {
            let resources = brolgac::Resources {
                provider: &provider,
                selection,
            };
            let mut expected = check_reachable_program_bytes_with_stdlib(
                &binaries,
                stdlib_classes(),
                "ResourceApp",
            )
            .unwrap();
            expected.resources = Some(
                brolgac::plan_resources(&binaries, stdlib_classes(), "ResourceApp", resources)
                    .unwrap(),
            );
            let actual = brolgac::check_reachable_program_with_sections(
                &binaries,
                Default::default(),
                stdlib_classes(),
                "ResourceApp",
                brolgac::CheckSections {
                    resources: Some(resources),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(actual.format_text(), expected.format_text());
            assert_eq!(actual.format_json(), expected.format_json());
        }
    }
}
