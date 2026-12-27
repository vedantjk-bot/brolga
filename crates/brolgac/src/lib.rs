//! Multi-level Java compiler: `java` dialect -> `jrt` dialect -> Cranelift native code.

pub mod agents;
pub mod builtins;
pub mod bundles;
pub mod check;
pub mod class_init;
pub mod classpath;
pub mod codegen;
pub mod execution;
pub mod explain;
mod host;
pub mod install;
#[cfg(feature = "test-jit-cache")]
pub mod jit_cache;
pub mod jrt_dialect;
pub mod layout;
pub mod lowering;
mod no_switch;
pub mod opt;
mod output;
pub mod perf;
mod platform;
pub mod program_facts;
pub mod project;
pub mod reach;
pub mod resources;
pub mod services;
mod shutdown;
mod signatures;
pub mod stack_check;
pub mod stdlib;
mod sync_methods;
mod tasks;
pub mod throws;
mod uncalled;
pub mod unloadable;
pub mod unthrown;
mod upcalls;
pub mod why;

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

use brolga_frontend::{
    FrontendError, IndexedLibrary, KnownFacts, LiftedProgram, ProgramMetadata, is_library_class,
    java_dialect::JavaConstClassOp,
    lift_class_bytes, lift_program_bytes, lift_program_bytes_for_check_with_stdlib,
    lift_program_with_library,
    spliterator_streams::{
        SPLITERATOR, SPLITERATOR_DESCRIPTOR, STREAM, STREAM_DESCRIPTOR, spliterator_stream_symbol,
    },
};
use cranelift_module::FuncId;
use pliron::{
    builtin::{
        op_interfaces::{OneRegionInterface, SingleBlockRegionInterface},
        ops::{FuncOp, ModuleOp},
    },
    context::Context,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    printable::Printable,
};
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::{
    check::{
        BuildOutcome, BuildReport, CHECK_JSON_SCHEMA_VERSION, CheckOutputFormat, CheckReport,
        CheckScope, CheckSections, CheckSummary, ClassGroup, ClassReport, MethodReport,
        MissingClassMember, MissingClassReport, MissingMemberKind, RankedGap, check_program_bytes,
        check_program_bytes_with_stdlib, check_reachable_program_bytes_with_stdlib,
        check_reachable_program_exceptions_with_stdlib,
        check_reachable_program_performance_with_stdlib,
        check_reachable_program_with_options_with_stdlib, check_reachable_program_with_sections,
    },
    codegen::{TargetCpu, codegen_was_verified, watch_codegen_verification},
    lowering::{Assertions, Limits, ProgramSettings},
    opt::{
        OptConfig, OptStats, ProofChecks, Symbols, VerifyCodegen, VerifyIr,
        field_facts::FieldPremise,
    },
    perf::{PerfFinding, PerfKind, PerformanceReport, PerformanceSection},
    resources::{
        EmbeddedResource, ResourceError, ResourceListing, ResourcePlan, ResourceProvider,
        ResourceSelection, Resources,
    },
    throws::{
        AnalysisScope, CallDispatchKind, ImplicitCheckKind, MethodRef, MethodThrowsReport,
        RuntimeErrorPolicy, SourceSite, THROWS_JSON_SCHEMA_VERSION, ThrowReason, ThrownException,
        ThrowsQuery, ThrowsQueryError, ThrowsQueryReport, ThrowsQueryResult, ThrowsQueryScope,
        ThrowsStats,
    },
    unthrown::{
        ExceptionCheckScope, ExceptionFinding, ExceptionFindingKind, ExceptionFindingsReport,
        ExceptionFindingsSection,
    },
};
use crate::{
    codegen::{JitEmission, JitModule, ObjectTarget, emit_object_file, jit_execute_module},
    execution::JavaThreads,
    host::{Current, Host, ObjectFile},
    layout::{Layouts, ProgramLayout},
    lowering::{Uncalled, lower_java_to_jrt},
    opt::{OpProvenance, Planted, decisions::DecisionLog, optimize_java_module},
    output::Staging,
    reach::Reachability,
};

#[derive(Debug, Error)]
pub enum CompilerError {
    #[error("frontend error: {0}")]
    Frontend(#[from] FrontendError),
    /// What the program uses that cannot be compiled, in the order the reachable check lists
    /// it. Never empty.
    #[error("unsupported construct: {}", .0[0])]
    Unsupported(Vec<brolga_frontend::Finding>),
    #[error("IR verification error: {0}")]
    Verification(String),
    #[error(
        "standard library class java/lang/String is missing. Pass --stdlib <dir> with the \
         compiled brolgac standard library."
    )]
    MissingStandardLibrary,
    #[error("the generic signatures of the program's classes take more than 2 GB")]
    SignatureTableTooLarge,
    #[error("code generation error: {0}")]
    Codegen(String),
    #[error(transparent)]
    ClassPath(#[from] ResourceError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("linker failed: {0}")]
    Linker(String),
    #[error(
        "cannot make a folder for the linker's output under {}: {source}. Set TMPDIR to a \
         folder brolgac can write",
        under.display()
    )]
    LinkFolder {
        under: PathBuf,
        source: std::io::Error,
    },
    #[error("cannot write the output {}: {source}", path.display())]
    Output {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl CompilerError {
    /// The first finding that stopped compilation, when the program used something unsupported.
    pub fn finding(&self) -> Option<&brolga_frontend::Finding> {
        self.findings().first()
    }

    /// Every finding that stopped compilation.
    pub fn findings(&self) -> &[brolga_frontend::Finding] {
        match self {
            CompilerError::Unsupported(findings) => findings,
            CompilerError::Frontend(FrontendError::Unsupported(finding)) => {
                std::slice::from_ref(finding)
            }
            _ => &[],
        }
    }
}

/// Printed IR snapshots and optimization telemetry captured at each compilation stage. The IR
/// is printed only when `OptConfig::keep_ir_text` asks for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileArtifacts {
    /// Warnings about declarations in classes the program can instantiate.
    #[serde(skip)]
    pub warnings: Vec<brolga_frontend::Finding>,
    java_ir_before_opt: Option<String>,
    java_ir: Option<String>,
    jrt_ir: Option<String>,
    pub opt_stats: OptStats,
    pub phase_times: PhaseTimes,
    /// What the binary embeds from the class path.
    pub resources: ResourcePlan,
    /// The answers to `--why` and `--size-drivers`, when `OptConfig::why` asks.
    #[serde(skip)]
    pub why: why::WhyReport,
}

impl CompileArtifacts {
    /// The `java` dialect program after pruning, before optimization.
    pub fn java_ir_before_opt(&self) -> &str {
        kept_ir(&self.java_ir_before_opt)
    }

    /// The optimized `java` dialect program.
    pub fn java_ir(&self) -> &str {
        kept_ir(&self.java_ir)
    }

    /// The lowered `jrt` dialect program.
    pub fn jrt_ir(&self) -> &str {
        kept_ir(&self.jrt_ir)
    }
}

fn kept_ir(text: &Option<String>) -> &str {
    text.as_deref()
        .expect("the IR text is kept only when OptConfig::keep_ir_text is set")
}

/// Prints `module` when `keep` is set.
fn ir_text(ctx: &Context, module: ModuleOp, keep: bool, times: &mut PhaseTimes) -> Option<String> {
    keep.then(|| {
        times.time(Phase::PrintIr, || {
            format!("{}", module.get_operation().disp(ctx))
        })
    })
}

/// A stage of compilation, for the time breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    /// Parsing class files and lifting bytecode to the `java` dialect.
    Lift,
    /// Reachability analysis and pruning.
    Reach,
    Optimize,
    /// Printing the IR snapshots in `CompileArtifacts`.
    PrintIr,
    /// Lowering `java` to `jrt`.
    Lower,
    /// Cranelift code generation and writing the object file.
    Codegen,
    Link,
}

impl Phase {
    pub const ALL: [Phase; 7] = [
        Phase::Lift,
        Phase::Reach,
        Phase::Optimize,
        Phase::PrintIr,
        Phase::Lower,
        Phase::Codegen,
        Phase::Link,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Phase::Lift => "lift",
            Phase::Reach => "reach",
            Phase::Optimize => "optimize",
            Phase::PrintIr => "print-ir",
            Phase::Lower => "lower",
            Phase::Codegen => "codegen",
            Phase::Link => "link",
        }
    }
}

/// Wall time spent in each stage of one compilation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhaseTimes {
    entries: Vec<(Phase, Duration)>,
}

impl PhaseTimes {
    fn time<T>(&mut self, phase: Phase, body: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = body();
        self.entries.push((phase, start.elapsed()));
        result
    }

    /// The total time spent in `phase`, which may have run more than once.
    pub fn total(&self, phase: Phase) -> Duration {
        self.entries
            .iter()
            .filter(|(p, _)| *p == phase)
            .map(|(_, d)| *d)
            .sum()
    }
}

/// Compiles a single Java `.class` binary to a native executable linked against `runtime_lib`.
pub fn compile_class_to_executable(
    class_bytes: &[u8],
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<CompileArtifacts, CompilerError> {
    compile_class_to_executable_with_opts(
        class_bytes,
        runtime_lib,
        output_exe,
        OptConfig::default(),
    )
}

/// Compiles a single Java `.class` binary with explicit optimization settings.
pub fn compile_class_to_executable_with_opts(
    class_bytes: &[u8],
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
) -> Result<CompileArtifacts, CompilerError> {
    compile_class_to_executable_with_record(class_bytes, runtime_lib, output_exe, opt_config, &[])
}

/// Compiles a single Java `.class` binary that carries `settings_record` (see
/// `project::Project::record`).
pub fn compile_class_to_executable_with_record(
    class_bytes: &[u8],
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings_record: &[u8],
) -> Result<CompileArtifacts, CompilerError> {
    compile_class_to_executable_retaining(
        class_bytes,
        runtime_lib,
        output_exe,
        opt_config,
        settings_record,
    )
    .map(|(artifacts, _)| artifacts)
}

/// [`compile_class_to_executable_with_record`], handing back what the compile left allocated.
pub fn compile_class_to_executable_retaining<'c>(
    class_bytes: &'c [u8],
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings_record: &[u8],
) -> Result<(CompileArtifacts, Retained<'c>), CompilerError> {
    let mut ctx = Context::new();
    let mut times = PhaseTimes::default();
    let lifted = times.time(Phase::Lift, || lift_class_bytes(&mut ctx, class_bytes))?;
    let (artifacts, leftovers) = compile_lifted_to_executable(
        &mut ctx,
        lifted,
        LinkPaths {
            runtime_lib,
            output_exe,
        },
        &opt_config,
        ProgramSettings::default(),
        Contents {
            settings_record,
            ..Contents::default()
        },
        times,
    )?;
    Ok((
        artifacts,
        Retained {
            _ctx: ctx,
            _leftovers: leftovers,
        },
    ))
}

/// Compiles a multi-class Java program to a native executable linked against `runtime_lib`.
pub fn compile_program_to_executable(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
) -> Result<CompileArtifacts, CompilerError> {
    compile_program_to_executable_with_opts(
        class_binaries,
        entry_class,
        runtime_lib,
        output_exe,
        OptConfig::default(),
    )
}

/// Compiles a multi-class Java program with explicit optimization settings.
pub fn compile_program_to_executable_with_opts(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
) -> Result<CompileArtifacts, CompilerError> {
    compile_program_to_executable_with_options(
        class_binaries,
        entry_class,
        runtime_lib,
        output_exe,
        opt_config,
        ProgramSettings::default(),
    )
}

/// Compiles a multi-class Java program with explicit optimization and program settings.
pub fn compile_program_to_executable_with_options(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings: ProgramSettings,
) -> Result<CompileArtifacts, CompilerError> {
    compile_program_to_executable_with_resources(
        class_binaries,
        entry_class,
        runtime_lib,
        output_exe,
        opt_config,
        settings,
        None,
        &[],
    )
}

/// [`compile_program_to_executable_with_options`], embedding the class path resources that
/// `resources` selects and the settings record `settings_record` (see
/// `project::Project::record`; empty for none).
#[allow(
    clippy::too_many_arguments,
    reason = "Each argument is an independent setting of a compile."
)]
pub fn compile_program_to_executable_with_resources(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings: ProgramSettings,
    resources: Option<Resources<'_>>,
    settings_record: &[u8],
) -> Result<CompileArtifacts, CompilerError> {
    compile_program_to_executable_retaining(
        None,
        class_binaries,
        KnownFacts::default(),
        entry_class,
        runtime_lib,
        output_exe,
        opt_config,
        settings,
        resources,
        settings_record,
    )
    .map(|(artifacts, _)| artifacts)
}

/// [`compile_program_to_executable_with_resources`] after the classes of an indexed `library`,
/// handing back what the compile left allocated.
#[allow(
    clippy::too_many_arguments,
    reason = "Each argument is an independent setting of a compile."
)]
pub fn compile_program_to_executable_retaining<'c>(
    library: Option<IndexedLibrary<'c>>,
    class_binaries: &'c [Vec<u8>],
    known: KnownFacts,
    entry_class: &str,
    runtime_lib: &Path,
    output_exe: &Path,
    opt_config: OptConfig,
    settings: ProgramSettings,
    resources: Option<Resources<'_>>,
    settings_record: &[u8],
) -> Result<(CompileArtifacts, Retained<'c>), CompilerError> {
    let mut ctx = Context::new();
    let mut times = PhaseTimes::default();
    let lifted = times.time(Phase::Lift, || {
        lift_program_with_library(&mut ctx, library, class_binaries, known, entry_class)
    })?;
    let (artifacts, leftovers) = compile_lifted_to_executable(
        &mut ctx,
        lifted,
        LinkPaths {
            runtime_lib,
            output_exe,
        },
        &opt_config,
        settings,
        Contents {
            wrong_analysis: WrongAnalysis::default(),
            resources,
            settings_record,
        },
        times,
    )?;
    Ok((
        artifacts,
        Retained {
            _ctx: ctx,
            _leftovers: leftovers,
        },
    ))
}

/// What a compile leaves allocated once the executable is written: the IR context, the lifted
/// program and the class layout. Dropping it frees them; none of their destructors does
/// anything else.
pub struct Retained<'c> {
    _ctx: Context,
    _leftovers: Leftovers<'c>,
}

/// The lifted program and class layout, which stay allocated until the object file is written.
struct Leftovers<'c> {
    _lifted: LiftedProgram<'c>,
    _layout: ProgramLayout,
    /// What `--size-drivers` ranks once the link says which functions it kept.
    ranking: Option<PendingRanking>,
}

/// The recorded graph, the bytes of each compiled function, and how many references to rank.
struct PendingRanking {
    graph: why::ReachGraph,
    sizes: std::collections::BTreeMap<String, u64>,
    top: usize,
}

/// Compiles and executes a single Java `.class` binary in-process via `cranelift-jit`.
///
/// The program runs in this process, and its start raises the whole process's soft limit for open
/// files, which stays raised.
pub fn run_class_jit_with_opts(
    class_bytes: &[u8],
    opt_config: OptConfig,
    program_args: &[OsString],
) -> Result<(i32, CompileArtifacts), CompilerError> {
    let ctx = &mut Context::new();
    let lifted = lift_class_bytes(ctx, class_bytes)?;
    let contents = Contents {
        wrong_analysis: WrongAnalysis::default(),
        resources: None,
        settings_record: &[],
    };
    run_lifted_jit(
        ctx,
        lifted,
        &opt_config,
        ProgramSettings::default(),
        contents,
        program_args,
    )
}

/// Compiles and executes a multi-class Java program in-process via `cranelift-jit`.
///
/// The program runs in this process, and its start raises the whole process's soft limit for open
/// files, which stays raised.
pub fn run_program_jit_with_opts(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    opt_config: OptConfig,
) -> Result<(i32, CompileArtifacts), CompilerError> {
    run_program_jit_with_options(
        class_binaries,
        entry_class,
        opt_config,
        ProgramSettings::default(),
    )
}

/// Compiles and executes a multi-class Java program in-process with explicit program settings.
///
/// The program runs in this process, and its start raises the whole process's soft limit for open
/// files, which stays raised.
pub fn run_program_jit_with_options(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    opt_config: OptConfig,
    settings: ProgramSettings,
) -> Result<(i32, CompileArtifacts), CompilerError> {
    run_program_jit_with_resources(
        None,
        class_binaries,
        KnownFacts::default(),
        entry_class,
        opt_config,
        settings,
        None,
        &[],
    )
}

/// [`run_program_jit_with_options`] after the classes of an indexed `library`, with the class
/// path resources that `resources` selects. `program_args` is what `main` receives.
///
/// The program runs in this process, and its start raises the whole process's soft limit for open
/// files, which stays raised.
#[allow(
    clippy::too_many_arguments,
    reason = "each is a separate input of one build"
)]
pub fn run_program_jit_with_resources<'c>(
    library: Option<IndexedLibrary<'c>>,
    class_binaries: &'c [Vec<u8>],
    known: KnownFacts,
    entry_class: &str,
    opt_config: OptConfig,
    settings: ProgramSettings,
    resources: Option<Resources<'_>>,
    program_args: &[OsString],
) -> Result<(i32, CompileArtifacts), CompilerError> {
    let ctx = &mut Context::new();
    let lifted = lift_program_with_library(ctx, library, class_binaries, known, entry_class)?;
    let contents = Contents {
        wrong_analysis: WrongAnalysis::default(),
        resources,
        settings_record: &[],
    };
    run_lifted_jit(ctx, lifted, &opt_config, settings, contents, program_args)
}

/// A lifted program pruned to what can execute from its entry point, then optimized.
struct Prepared<'a> {
    layout: ProgramLayout,
    reach: Reachability,
    java_ir_before_opt: Option<String>,
    opt_stats: OptStats,
    resources: Vec<EmbeddedResource>,
    resource_plan: ResourcePlan,
    uncalled: Uncalled<'a>,
}

/// Finds what can execute from the entry point, lifting each method body as the analysis
/// reaches it, and stops with everything reachable that cannot be compiled. That is decided
/// before the optimizer runs, so what the optimizer removes does not change it. Array types are
/// laid out after the analysis, from the reachable code, and table entries of classes that are
/// never instantiated stop naming removed methods. `wrong_analysis` breaks the result before
/// pruning, for tests.
fn prune_to_reachable(
    ctx: &mut Context,
    lifted: &mut LiftedProgram,
    proof_checks: ProofChecks,
    wrong_analysis: WrongAnalysis<'_>,
    record_edges: bool,
    platform: &dyn platform::Platform,
) -> Result<(ProgramLayout, Reachability), CompilerError> {
    opt::domtree::clear_cache();
    lowering::bind_runtime_natives(&mut lifted.metadata);
    let mut layout = ProgramLayout::build_classes(&lifted.metadata);
    let mut reach = reach::analyze(ctx, lifted, &layout, platform, record_edges)?;
    lifted.finish_lifting(ctx)?;
    let mut findings: Vec<_> = lowering::reached_failures(lifted, Some(&reach.methods))
        .map(|failure| failure.finding.clone())
        .collect();
    findings.extend(reach.findings.iter().cloned());
    for symbol in wrong_analysis.removed_methods {
        assert!(
            reach.methods.remove(*symbol),
            "`{symbol}` is not reachable, so removing it tests nothing"
        );
    }
    for class in wrong_analysis.uninstantiated_classes {
        assert!(
            reach.instantiated.remove(*class),
            "`{class}` is not instantiated, so removing it tests nothing"
        );
    }
    reach.unchecked_tables = wrong_analysis.unchecked_tables;
    reach::prune(ctx, lifted, &reach);
    findings.extend(lowering::gaps::find(
        ctx,
        lifted,
        layout.view(&lifted.metadata),
        &reach.methods,
    ));
    if !findings.is_empty() {
        return Err(CompilerError::Unsupported(check::in_listing_order(
            findings,
            lifted.library_classes(),
        )));
    }
    let wrapped = sync_methods::wrap(
        ctx,
        lifted.module,
        &lifted.metadata,
        &reach,
        &mut lifted.op_locations,
        wrong_analysis.keep_unreached_sync_handlers,
    );
    opt::check_exception::verify_funcs_after(
        ctx,
        &wrapped,
        opt::check_exception::Pass::SyncMethods,
    )?;
    reach.class_init = class_init::plan(ctx, lifted.module, &lifted.metadata, &reach);
    for &(field, name, class) in wrong_analysis.singleton_fields {
        reach.class_init.singletons.assume(field, name, class);
    }
    for class in wrong_analysis.ready_classes {
        reach.class_init.assume_ready(class);
    }
    class_init::elide_guards(ctx, lifted, &mut reach.class_init, proof_checks);
    let mut array_types = layout::array_types_in(ctx, lifted.module);
    let signature_table = signatures::asked(|symbol| reach.methods.contains(symbol)).then(|| {
        signatures::plan(
            &lifted.metadata,
            class_object_classes(ctx, lifted, &reach, &array_types),
        )
    });
    let signature_table = signature_table.transpose()?;
    if let Some(table) = &signature_table {
        array_types.extend(table.array_types());
    }
    layout.add_array_types(&lifted.metadata, &array_types);
    layout.retarget_uninstantiated(
        &reach.instantiated,
        &reach.methods,
        &reach.dispatched_natives,
    );
    lay_out_emitted_classes(&layout, lifted, &reach);
    if let Some(table) = signature_table {
        for name in table.classes.keys() {
            layout.view(&lifted.metadata).class(name);
        }
        layout.signature_table = Some(table);
    }
    verify_spliterator_streams(layout.view(&lifted.metadata), &lifted.metadata, &reach);
    Ok((layout, reach))
}

/// Panics unless the dispatch tables send each instantiated collection's stream through its
/// `spliterator()` exactly when that entry names a method of the program.
fn verify_spliterator_streams(layouts: Layouts, metadata: &ProgramMetadata, reach: &Reachability) {
    let program: FxHashSet<&str> = metadata
        .classes
        .iter()
        .filter(|class| !is_library_class(&class.name))
        .flat_map(|class| &class.methods)
        .filter(|m| {
            m.is_virtual() && m.name == SPLITERATOR && m.descriptor == SPLITERATOR_DESCRIPTOR
        })
        .map(|m| m.symbol.as_str())
        .collect();
    let routed = spliterator_stream_symbol();
    for name in &reach.instantiated {
        // The slots a call through `Collection` dispatches by.
        let slot = |method, descriptor| {
            layouts.method_vtable_slot(name, "java/util/Collection", method, descriptor)
        };
        let (Some(stream), Some(spliterator), Some(class)) = (
            slot(STREAM, STREAM_DESCRIPTOR),
            slot(SPLITERATOR, SPLITERATOR_DESCRIPTOR),
            layouts.class(name),
        ) else {
            continue;
        };
        if class.is_abstract {
            continue;
        }
        let symbol = |slot: usize| class.vtable[slot].impl_symbol.as_deref();
        assert_eq!(
            symbol(spliterator).is_some_and(|s| program.contains(s)),
            symbol(stream) == Some(routed.as_str()),
            "{name} streams from the wrong source"
        );
    }
}

/// The classes that codegen reads tables of without lowering naming them: every instantiated or
/// initialized class, the owner of every compiled method, and the classes the runtime creates.
fn emitted_classes<'a>(
    lifted: &'a LiftedProgram,
    reach: &'a Reachability,
) -> impl Iterator<Item = &'a str> {
    let owners = reach
        .methods
        .iter()
        .filter_map(|symbol| lifted.func_methods.get(symbol))
        .map(|method| method.class.as_str());
    let runtime = layout::RUNTIME_CLASSES.iter().map(|&(class, _)| class);
    reach
        .instantiated
        .iter()
        .chain(&reach.initialized)
        .map(String::as_str)
        .chain(owners)
        .chain(runtime)
}

/// Lays out [`emitted_classes`]. Lowering lays out any other class it names, and codegen emits
/// metadata for the classes laid out.
fn lay_out_emitted_classes(layout: &ProgramLayout, lifted: &LiftedProgram, reach: &Reachability) {
    let layouts = layout.view(&lifted.metadata);
    for class in emitted_classes(lifted, reach) {
        layouts.class(class);
    }
}

/// The classes and array types that a `Class` object can stand for, short of those reached
/// through another's supertypes or signature: [`emitted_classes`], class literals, and array
/// types with their elements.
fn class_object_classes(
    ctx: &Context,
    lifted: &LiftedProgram,
    reach: &Reachability,
    array_types: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut classes: BTreeSet<String> = emitted_classes(lifted, reach)
        .map(str::to_owned)
        .chain(array_types.iter().cloned())
        .collect();
    for op in lifted.module.get_body(ctx, 0).deref(ctx).iter(ctx) {
        let Some(func) = Operation::get_op::<FuncOp>(op, ctx) else {
            continue;
        };
        for block in func.get_region(ctx).deref(ctx).iter(ctx) {
            classes.extend(block.deref(ctx).iter(ctx).filter_map(|op| {
                Operation::get_op::<JavaConstClassOp>(op, ctx).map(|c| c.class_name(ctx))
            }));
        }
    }
    classes
}

/// What the binary holds besides the code reachable from the entry point.
#[derive(Default)]
struct Contents<'a> {
    /// Analysis results to break, to test what happens when the analysis is wrong.
    wrong_analysis: WrongAnalysis<'a>,
    /// Class path resources to embed, if the program has any.
    resources: Option<Resources<'a>>,
    /// The project settings record the binary carries, or empty for none.
    settings_record: &'a [u8],
}

/// Prunes the program to what can execute from the entry point and optimizes what is left.
fn prepare<'a>(
    ctx: &mut Context,
    lifted: &mut LiftedProgram,
    opt_config: &OptConfig,
    contents: Contents<'a>,
    times: &mut PhaseTimes,
    platform: &dyn platform::Platform,
) -> Result<Prepared<'a>, CompilerError> {
    let Contents {
        wrong_analysis,
        resources,
        settings_record: _,
    } = contents;
    let uncalled = if opt_config.opt_java && opt_config.drop_uncalled {
        Uncalled::LeaveOut {
            also: wrong_analysis.left_out,
        }
    } else {
        assert!(
            wrong_analysis.left_out.is_empty(),
            "a test leaves functions out only of a build that leaves uncalled ones out"
        );
        Uncalled::Lower
    };
    let (layout, reach) = times.time(Phase::Reach, || {
        prune_to_reachable(
            ctx,
            lifted,
            opt_config.proof_checks,
            wrong_analysis,
            opt_config.why.is_some(),
            platform,
        )
    })?;
    // Constants are read before optimization moves them between methods.
    let (embedded, resource_plan) = match resources {
        None => Default::default(),
        Some(resources) => {
            let plan = resources::plan(resources, &resources::lookups(ctx, lifted));
            (resources::read(resources, &plan)?, plan)
        }
    };
    let java_ir_before_opt = ir_text(ctx, lifted.module, opt_config.keep_ir_text, times);
    let hidden_reach;
    let opt_reach = if wrong_analysis.hidden_from_cha.is_empty() {
        &reach
    } else {
        let mut hidden = reach.clone();
        for class in wrong_analysis.hidden_from_cha {
            assert!(
                hidden.instantiated.remove(*class),
                "`{class}` is not instantiated, so hiding it tests nothing"
            );
        }
        hidden_reach = hidden;
        &hidden_reach
    };
    let mut provenance = OpProvenance {
        locations: &mut lifted.op_locations,
        methods: &mut lifted.op_methods,
        func_methods: &lifted.func_methods,
        frames: &mut lifted.op_frames,
    };
    mark_nonnull_returns(ctx, lifted.module, wrong_analysis.nonnull_returns);
    // Only the proof check reads the fact, so only a build with one computes it.
    if reach.java_threads == JavaThreads::Cooperative
        && opt_config.proof_checks == ProofChecks::Trap
    {
        times.time(Phase::Optimize, || {
            no_switch::mark(
                ctx,
                lifted.module,
                &lifted.metadata,
                &lifted.func_methods,
                &layout,
                &reach,
            );
        });
    }
    mark_cannot_switch(ctx, lifted.module, wrong_analysis.cannot_switch);
    lifted.metadata.nullness.native_nonnull_returns.extend(
        wrong_analysis
            .trusted_as_native
            .iter()
            .map(|s| (*s).to_owned()),
    );
    let opt_stats = times.time(Phase::Optimize, || {
        optimize_java_module(
            ctx,
            lifted.module,
            &lifted.metadata,
            opt_reach,
            &mut provenance,
            opt_config,
            &mut DecisionLog::off(),
            Planted {
                ignored_premises: wrong_analysis.ignored_field_premises,
                poll_effect_free: wrong_analysis.poll_effect_free,
                unpolled_entries: wrong_analysis.unpolled_entries,
                unpolled_adapters: wrong_analysis.unpolled_adapters,
                exact_fields: wrong_analysis.exact_fields,
                guards_erased_by_order: wrong_analysis.guards_erased_by_order,
                loop_writes_ignored: wrong_analysis.loop_writes_ignored,
                loop_bounds_widened: wrong_analysis.loop_bounds_widened,
                field_writes_unwatched: wrong_analysis.field_writes_unwatched,
                params_assumed_borrowed: wrong_analysis.params_assumed_borrowed,
            },
        )
    })?;
    mark_checks_proven(
        ctx,
        lifted.module,
        wrong_analysis.checks_proven_in,
        &mut provenance,
    );
    Ok(Prepared {
        layout,
        reach,
        java_ir_before_opt,
        opt_stats,
        resources: embedded,
        resource_plan,
        uncalled,
    })
}

/// What a compile of `program_binaries` over the library classes `stdlib_binaries` from
/// `entry_class` would embed from `resources`, without compiling it or reading any resource.
/// `--check` reports this. The program is assembled as the check assembles it, so a generated
/// class replaces the library class of its name. A reachable method that failed to lift does not
/// stop the plan, since the check report already lists it.
pub fn plan_resources(
    program_binaries: &[Vec<u8>],
    stdlib_binaries: &[Vec<u8>],
    entry_class: &str,
    resources: Resources<'_>,
) -> Result<ResourcePlan, CompilerError> {
    let ctx = &mut Context::new();
    let mut lifted = lift_program_bytes_for_check_with_stdlib(
        ctx,
        program_binaries,
        KnownFacts::default(),
        stdlib_binaries,
        Some(entry_class),
    )?;
    lowering::bind_runtime_natives(&mut lifted.metadata);
    let layout = ProgramLayout::build_classes(&lifted.metadata);
    let reach = reach::analyze(ctx, &mut lifted, &layout, platform::host(), false)?;
    lifted.finish_lifting(ctx)?;
    reach::prune(ctx, &lifted, &reach);
    Ok(resources::plan(
        resources,
        &resources::lookups(ctx, &lifted),
    ))
}

/// The slow sites of a program that compiles, from the optimization a normal compile runs.
pub(crate) fn performance_sites(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
) -> Result<Vec<perf::RawSite>, CompilerError> {
    let ctx = &mut Context::new();
    optimize_logged(ctx, class_binaries, entry_class, &OptConfig::all_enabled())
        .map(|(sites, _, _)| sites)
}

/// Computes local (or local + whole-program) exception findings for a program that compiles.
pub(crate) fn exception_findings_report(
    class_binaries: &[Vec<u8>],
    entry_class: &str,
    scope: ExceptionCheckScope,
    is_library: impl Fn(&str) -> bool,
) -> Result<ExceptionFindingsReport, CompilerError> {
    let ctx = &mut Context::new();
    let mut lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
    let (layout, reach) = prune_to_reachable(
        ctx,
        &mut lifted,
        ProofChecks::Trust,
        WrongAnalysis::default(),
        false,
        platform::host(),
    )?;
    let snapshot = unthrown::LocalSnapshot::build(ctx, &lifted);
    let throws_analysis = if scope == ExceptionCheckScope::WholeProgram {
        let mut log = DecisionLog::off();
        let mut provenance = OpProvenance {
            locations: &mut lifted.op_locations,
            methods: &mut lifted.op_methods,
            func_methods: &lifted.func_methods,
            frames: &mut lifted.op_frames,
        };
        optimize_java_module(
            ctx,
            lifted.module,
            &lifted.metadata,
            &reach,
            &mut provenance,
            &OptConfig::all_enabled(),
            &mut log,
            Planted::default(),
        )?;
        Some(throws::analyze(ctx, &lifted, &layout, &reach))
    } else {
        None
    };
    Ok(unthrown::analyze_findings(
        &snapshot,
        throws_analysis.as_ref(),
        &lifted.metadata,
        entry_class,
        scope,
        is_library,
    ))
}

/// Answers a `--check --throws` or `--throws-all` query on the post-optimizer IR of a reachable
/// program. Returns a structured `UnsupportedProgram` report when the program does not check clean.
pub fn check_throws_with_stdlib(
    program_binaries: &[Vec<u8>],
    known: KnownFacts,
    stdlib_binaries: &[Vec<u8>],
    entry_class: &str,
    query: &ThrowsQuery,
    unloadable: &unloadable::Unloadable,
) -> Result<(ThrowsQueryReport, Option<ThrowsStats>), CompilerError> {
    let check_report = check_reachable_program_with_options_with_stdlib(
        program_binaries,
        known,
        stdlib_binaries,
        entry_class,
        false,
        None,
        None,
    )?;
    let unsupported = check_report.finding_count();
    if check_report.refuses_build() {
        let why = unloadable.behind(&check_report);
        return Ok((
            ThrowsQueryReport::unsupported_program(entry_class, unsupported, why),
            None,
        ));
    }
    let program_classes: rustc_hash::FxHashSet<&str> = check_report
        .program_classes
        .iter()
        .map(|c| c.class.as_str())
        .collect();
    let mut binaries = stdlib_binaries.to_vec();
    binaries.extend_from_slice(program_binaries);

    let ctx = &mut Context::new();
    let mut lifted = lift_program_bytes(ctx, &binaries, entry_class)?;
    let (layout, reach) = prune_to_reachable(
        ctx,
        &mut lifted,
        ProofChecks::Trust,
        WrongAnalysis::default(),
        false,
        platform::host(),
    )?;
    let mut log = DecisionLog::off();
    let mut provenance = OpProvenance {
        locations: &mut lifted.op_locations,
        methods: &mut lifted.op_methods,
        func_methods: &lifted.func_methods,
        frames: &mut lifted.op_frames,
    };
    optimize_java_module(
        ctx,
        lifted.module,
        &lifted.metadata,
        &reach,
        &mut provenance,
        &OptConfig::all_enabled(),
        &mut log,
        Planted::default(),
    )?;
    let analysis = throws::analyze(ctx, &lifted, &layout, &reach);
    let report = analysis.answer_query(entry_class, query, |cls| !program_classes.contains(cls));
    Ok((report, Some(analysis.stats)))
}

/// Optimizes a program with every decision logged, and returns the slow sites, the log and the
/// optimized program.
fn optimize_logged<'c>(
    ctx: &mut Context,
    class_binaries: &'c [Vec<u8>],
    entry_class: &str,
    opt_config: &OptConfig,
) -> Result<(Vec<perf::RawSite>, DecisionLog, LiftedProgram<'c>), CompilerError> {
    let mut lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
    let (_, reach) = prune_to_reachable(
        ctx,
        &mut lifted,
        ProofChecks::Trust,
        WrongAnalysis::default(),
        false,
        platform::host(),
    )?;
    let mut sites = perf::written_features(ctx, &lifted);
    let mut log = DecisionLog::on();
    let mut provenance = OpProvenance {
        locations: &mut lifted.op_locations,
        methods: &mut lifted.op_methods,
        func_methods: &lifted.func_methods,
        frames: &mut lifted.op_frames,
    };
    optimize_java_module(
        ctx,
        lifted.module,
        &lifted.metadata,
        &reach,
        &mut provenance,
        opt_config,
        &mut log,
        Planted::default(),
    )?;
    sites.extend(perf::final_findings(ctx, &lifted, &log));
    Ok((sites, log, lifted))
}

fn run_lifted_jit(
    ctx: &mut Context,
    lifted: LiftedProgram,
    opt_config: &OptConfig,
    settings: ProgramSettings,
    contents: Contents<'_>,
    program_args: &[OsString],
) -> Result<(i32, CompileArtifacts), CompilerError> {
    run_lifted_jit_with(
        ctx,
        lifted,
        opt_config,
        settings,
        contents,
        program_args,
        |emission, module, _| emission.emit_into(module),
    )
}

/// Optimizes, lowers and runs `lifted` in memory. `emit` puts the definitions into the JIT
/// module, and sees the artifacts before the program runs. `program_args` is what `main`
/// receives.
pub(crate) fn run_lifted_jit_with(
    ctx: &mut Context,
    mut lifted: LiftedProgram,
    opt_config: &OptConfig,
    settings: ProgramSettings,
    contents: Contents<'_>,
    program_args: &[OsString],
    emit: impl FnOnce(
        JitEmission<'_>,
        &mut JitModule,
        &CompileArtifacts,
    ) -> Result<FuncId, CompilerError>,
) -> Result<(i32, CompileArtifacts), CompilerError> {
    let mut times = PhaseTimes::default();
    let prepared = prepare(
        ctx,
        &mut lifted,
        opt_config,
        contents,
        &mut times,
        platform::host(),
    )?;
    let java_ir = ir_text(ctx, lifted.module, opt_config.keep_ir_text, &mut times);
    let lowered = lower_java_to_jrt(
        ctx,
        &lifted,
        prepared.layout,
        &prepared.reach,
        settings,
        prepared.uncalled,
    )?;
    let mut opt_stats = prepared.opt_stats;
    if opt_config.opt_java {
        (opt_stats.class_switches, opt_stats.selects) =
            opt::run_jrt_passes(ctx, lowered.module, opt_config.verify_ir)?;
    }
    let jrt_ir = ir_text(ctx, lowered.module, opt_config.keep_ir_text, &mut times);
    let artifacts = CompileArtifacts {
        warnings: lifted.finalizer_warnings(&prepared.reach.instantiated),
        java_ir_before_opt: prepared.java_ir_before_opt,
        java_ir,
        jrt_ir,
        opt_stats,
        phase_times: times,
        resources: prepared.resource_plan,
        why: why::WhyReport::default(),
    };

    let emission = JitEmission {
        ctx,
        jrt_module: lowered.module,
        layout: &lowered.layout,
        continuations: lowered.continuations,
        stack_checks: &lowered.stack_checks,
        frames: lowered.frames,
        resources: &prepared.resources,
        proof_checks: opt_config.proof_checks,
        verify_codegen: opt_config.verify_codegen,
        jobs: opt_config.jobs,
        metadata: &lifted.metadata,
    };
    let exit_code = jit_execute_module(emission, program_args, |emission, module| {
        emit(emission, module, &artifacts)
    })?;
    Ok((exit_code, artifacts))
}

/// Where the link reads the runtime library and writes the executable.
struct LinkPaths<'a> {
    runtime_lib: &'a Path,
    output_exe: &'a Path,
}

fn compile_lifted_to_executable<'c>(
    ctx: &mut Context,
    lifted: LiftedProgram<'c>,
    paths: LinkPaths<'_>,
    opt_config: &OptConfig,
    settings: ProgramSettings,
    contents: Contents<'_>,
    times: PhaseTimes,
) -> Result<(CompileArtifacts, Leftovers<'c>), CompilerError> {
    let object = Current::object_file()?;
    let (mut artifacts, mut leftovers) = compile_lifted_to_object(
        ctx,
        lifted,
        ObjectOutput {
            path: object.path(),
            target: ObjectTarget::host,
            platform: platform::host(),
        },
        opt_config,
        settings,
        contents,
        times,
    )?;
    let ranking = leftovers.ranking.take();
    let dropped = artifacts.phase_times.time(Phase::Link, || {
        link(
            object.path(),
            paths.runtime_lib,
            paths.output_exe,
            opt_config.symbols,
            ranking.as_ref().map(|r| &r.sizes),
        )
        .map_err(|e| object.explain(e))
    })?;
    if let Some(PendingRanking {
        graph,
        mut sizes,
        top,
    }) = ranking
    {
        // The link dropped these functions, so they are not in the binary.
        for symbol in &dropped {
            sizes.remove(symbol);
        }
        artifacts.why.size_drivers = Some(why::rank(
            &graph,
            &sizes,
            text_bytes(paths.output_exe)?,
            top,
            brolga_frontend::is_library_class,
        ));
    }
    Ok((artifacts, leftovers))
}

/// The size of the code section of the executable at `path`. Every executable the link writes
/// has one.
fn text_bytes(path: &Path) -> Result<u64, CompilerError> {
    use object::{Object, ObjectSection};
    let bytes = std::fs::read(path)?;
    let binary = object::File::parse(bytes.as_slice())
        .map_err(|e| CompilerError::Codegen(format!("reading {}: {e}", path.display())))?;
    let section = platform::host().code_section();
    Ok(binary
        .section_by_name(section)
        .unwrap_or_else(|| panic!("{} has no {section} section", path.display()))
        .size())
}

/// Where an object file goes, and which machine and system it is for.
struct ObjectOutput<'a> {
    path: &'a Path,
    target: fn(TargetCpu, VerifyCodegen) -> Result<ObjectTarget, CompilerError>,
    /// The system `target` builds for.
    platform: &'static dyn platform::Platform,
}

/// Compiles a lifted program to the object file `object`, which `link_executable` links.
fn compile_lifted_to_object<'c>(
    ctx: &mut Context,
    mut lifted: LiftedProgram<'c>,
    object: ObjectOutput<'_>,
    opt_config: &OptConfig,
    settings: ProgramSettings,
    contents: Contents<'_>,
    mut times: PhaseTimes,
) -> Result<(CompileArtifacts, Leftovers<'c>), CompilerError> {
    let settings_record = contents.settings_record;
    let mut prepared = prepare(
        ctx,
        &mut lifted,
        opt_config,
        contents,
        &mut times,
        object.platform,
    )?;
    let java_ir = ir_text(ctx, lifted.module, opt_config.keep_ir_text, &mut times);
    let lowered = times.time(Phase::Lower, || {
        lower_java_to_jrt(
            ctx,
            &lifted,
            prepared.layout,
            &prepared.reach,
            settings,
            prepared.uncalled,
        )
    })?;
    let mut opt_stats = prepared.opt_stats;
    if opt_config.opt_java {
        (opt_stats.class_switches, opt_stats.selects) = times.time(Phase::Optimize, || {
            opt::run_jrt_passes(ctx, lowered.module, opt_config.verify_ir)
        })?;
    }
    let jrt_ir = ir_text(ctx, lowered.module, opt_config.keep_ir_text, &mut times);

    let mut code_sizes = opt_config
        .why
        .as_ref()
        .and_then(|w| w.ranked)
        .map(|_| std::collections::BTreeMap::new());
    times.time(Phase::Codegen, || {
        emit_object_file(
            ctx,
            lowered.module,
            &lowered.layout,
            lowered.continuations,
            &lowered.stack_checks,
            lowered.frames,
            &prepared.resources,
            settings_record,
            opt_config.proof_checks,
            (object.target)(opt_config.target_cpu, opt_config.verify_codegen)?,
            opt_config.jobs,
            &lifted.metadata,
            object.path,
            code_sizes.as_mut(),
        )
    })?;

    // The chain is answered now; the ranking once the link has dropped what it drops.
    let mut ranking = None;
    let why = match &opt_config.why {
        Some(request) => {
            let graph = prepared
                .reach
                .graph
                .take()
                .expect("reachability records its edges when OptConfig::why asks");
            let report = why::WhyReport {
                why: request.target.as_deref().map(|target| {
                    why::chain(
                        &graph,
                        &request.names,
                        target,
                        lifted.metadata.classes.iter().map(|c| c.name.as_str()),
                    )
                }),
                size_drivers: None,
            };
            if let (Some(top), Some(sizes)) = (request.ranked, code_sizes) {
                ranking = Some(PendingRanking { graph, sizes, top });
            }
            report
        }
        None => why::WhyReport::default(),
    };
    let artifacts = CompileArtifacts {
        warnings: lifted.finalizer_warnings(&prepared.reach.instantiated),
        java_ir_before_opt: prepared.java_ir_before_opt,
        java_ir,
        jrt_ir,
        opt_stats,
        phase_times: times,
        resources: prepared.resource_plan,
        why,
    };
    let leftovers = Leftovers {
        _lifted: lifted,
        _layout: lowered.layout,
        ranking,
    };
    Ok((artifacts, leftovers))
}

/// Analysis results that a test breaks, as a wrong analysis would: reachable methods that
/// reachability drops, instantiated classes it treats as never instantiated, functions whose
/// every null, bounds and array store check the optimizer marks as proven, and instantiated
/// classes devirtualization does not see. It can also break the synchronized-method wrapper's
/// output, to show the verification after it catches that.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WrongAnalysis<'a> {
    pub removed_methods: &'a [&'a str],
    pub uninstantiated_classes: &'a [&'a str],
    pub checks_proven_in: &'a [&'a str],
    /// Instantiated classes that devirtualization alone treats as never instantiated, so it
    /// picks a target their objects do not select.
    pub hidden_from_cha: &'a [&'a str],
    /// Functions marked as proven non-null-returning before optimization, whether or not they
    /// are.
    pub nonnull_returns: &'a [&'a str],
    /// Java methods the null-check pass trusts as it trusts a listed native, so a call's result
    /// counts as non-null while the method itself is neither proven nor checked.
    pub trusted_as_native: &'a [&'a str],
    /// Static fields, by the symbol of their global and their name, that the optimizer treats as
    /// singleton fields holding an object of the given class, whether or not they are.
    pub singleton_fields: &'a [(&'a str, &'a str, &'a str)],
    /// Fields, by owner, name and descriptor, that the optimizer treats as holding only objects
    /// of the given class, whether or not they do.
    pub exact_fields: &'a [(&'a str, &'a str, &'a str, &'a str)],
    /// Functions in which guard erasure after inlining takes a guard in an earlier block for a
    /// dominating one, so a guard that only one branch leads to stands for the code after the
    /// branches.
    pub guards_erased_by_order: &'a [&'a str],
    /// Functions in which load elimination takes a loop to write nothing, so it keeps a value
    /// loaded before the loop across a write inside it.
    pub loop_writes_ignored: &'a [&'a str],
    /// Functions in which the tests before a versioned loop allow one element past each array.
    pub loop_bounds_widened: &'a [&'a str],
    /// Functions whose field writes the constant field facts overlook.
    pub field_writes_unwatched: &'a [&'a str],
    /// Functions whose parameters frame allocation takes as never kept.
    pub params_assumed_borrowed: &'a [&'a str],
    /// Lazy classes whose initialization guards the compiler erases everywhere, as a wrong
    /// readiness fact would.
    pub ready_classes: &'a [&'a str],
    /// Premises the field and parameter facts do not check, so they hold facts that can be
    /// wrong.
    pub ignored_field_premises: &'a [opt::field_facts::FieldPremise],
    /// Functions marked as unable to switch tasks, whether or not they are.
    pub cannot_switch: &'a [&'a str],
    /// Load elimination treats a signal poll as an op that runs nothing, so it forwards a field
    /// read across one.
    pub poll_effect_free: bool,
    /// The placement of polls leaves out the poll where library code enters inlined program
    /// code.
    pub unpolled_entries: bool,
    /// The placement of polls leaves out the poll at the head of each adapter a program created
    /// for a lambda or method reference.
    pub unpolled_adapters: bool,
    /// The synchronized-method wrapper keeps every exit handler, including ones nothing
    /// reaches, which leaves a block the entry cannot reach.
    pub keep_unreached_sync_handlers: bool,
    /// Functions that are not compiled although something refers to them.
    pub left_out: &'a [&'a str],
    /// The compiler does not check that every call through a dispatch table finds a method, so
    /// the program meets the entry of a removed one.
    pub unchecked_tables: bool,
}

/// Marks the functions named `symbols` as proven non-null-returning, as a wrong null-check pass
/// would.
fn mark_nonnull_returns(ctx: &Context, module: ModuleOp, symbols: &[&str]) {
    use pliron::{
        builtin::{
            op_interfaces::{SingleBlockRegionInterface, SymbolOpInterface},
            ops::FuncOp,
        },
        linked_list::ContainsLinkedList,
        operation::Operation,
    };

    let funcs: Vec<FuncOp> = module
        .get_body(ctx, 0)
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<FuncOp>(op, ctx))
        .filter(|f| symbols.contains(&f.get_symbol_name(ctx).to_string().as_str()))
        .collect();
    assert_eq!(funcs.len(), symbols.len(), "every function to break exists");
    for func in funcs {
        opt::null_check::mark_returns_nonnull(ctx, func);
    }
}

/// Marks the functions named `symbols` as unable to switch tasks, as a wrong analysis would.
fn mark_cannot_switch(ctx: &Context, module: ModuleOp, symbols: &[&str]) {
    if symbols.is_empty() {
        return;
    }
    let funcs = class_init::functions_by_symbol(ctx, module);
    for &symbol in symbols {
        let &func = funcs
            .get(symbol)
            .unwrap_or_else(|| panic!("`{symbol}`, a function to break, does not exist"));
        no_switch::mark_cannot_switch(ctx, func);
    }
}

/// Marks every null, bounds, array store, cast, and `instanceof` check in the functions named
/// `symbols` as proven, as a wrong optimizer would.
fn mark_checks_proven(
    ctx: &mut Context,
    module: ModuleOp,
    symbols: &[&str],
    provenance: &mut opt::OpProvenance<'_>,
) {
    use brolga_frontend::java_dialect::{
        JavaArrayGetOp, JavaArrayLengthOp, JavaArraySetOp, JavaCastProofCheckOp, JavaCheckCastOp,
        JavaConstIntOp, JavaGetFieldOp, JavaInstanceOfFoldCheckOp, JavaInstanceOfOp,
        JavaInvokeInterfaceOp, JavaInvokeSpecialOp, JavaInvokeVirtualOp, JavaNullCheckOp,
        JavaPutFieldOp, JavaUpcastOp,
    };
    use pliron::{
        builtin::{
            op_interfaces::{
                OneRegionInterface, OneResultInterface, SingleBlockRegionInterface,
                SymbolOpInterface,
            },
            ops::FuncOp,
        },
        linked_list::ContainsLinkedList,
        op::Op,
        operation::Operation,
        r#type::Typed,
    };

    let funcs: Vec<FuncOp> = module
        .get_body(ctx, 0)
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<FuncOp>(op, ctx))
        .filter(|f| symbols.contains(&f.get_symbol_name(ctx).to_string().as_str()))
        .collect();
    assert_eq!(funcs.len(), symbols.len(), "every function to break exists");
    for func in funcs {
        let mut dropped_exception_check = false;
        let ops: Vec<_> = func
            .get_region(ctx)
            .deref(ctx)
            .iter(ctx)
            .flat_map(|bb| bb.deref(ctx).iter(ctx).collect::<Vec<_>>())
            .collect();
        for op in ops {
            if let Some(get) = Operation::get_op::<JavaArrayGetOp>(op, ctx) {
                get.set_inbounds(ctx, true);
                get.set_nonnull(ctx, true);
            } else if let Some(set) = Operation::get_op::<JavaArraySetOp>(op, ctx) {
                set.set_inbounds(ctx, true);
                set.set_nonnull(ctx, true);
                set.set_store_safe(ctx, true);
            } else if let Some(len) = Operation::get_op::<JavaArrayLengthOp>(op, ctx) {
                len.set_nonnull(ctx, true);
            } else if let Some(get) = Operation::get_op::<JavaGetFieldOp>(op, ctx) {
                get.set_nonnull(ctx, true);
            } else if let Some(put) = Operation::get_op::<JavaPutFieldOp>(op, ctx) {
                put.set_nonnull(ctx, true);
            } else if let Some(check) = Operation::get_op::<JavaNullCheckOp>(op, ctx) {
                check.set_nonnull(ctx, true);
            } else if let Some(call) = Operation::get_op::<JavaInvokeVirtualOp>(op, ctx) {
                call.set_nonnull(ctx, true);
            } else if let Some(call) = Operation::get_op::<JavaInvokeInterfaceOp>(op, ctx) {
                call.set_nonnull(ctx, true);
            } else if let Some(call) = Operation::get_op::<JavaInvokeSpecialOp>(op, ctx) {
                if call.checks_receiver_null(ctx) {
                    call.set_receiver_proven_nonnull(ctx);
                }
            } else if let Some(cast) = Operation::get_op::<JavaCheckCastOp>(op, ctx) {
                let obj = op.deref(ctx).get_operand(0);
                let target = cast.target(ctx);
                let res = cast.get_result(ctx);
                let res_ty = res.get_type(ctx);
                let check = JavaCastProofCheckOp::new(ctx, obj, target);
                check.get_operation().insert_before(ctx, op);
                provenance.replace(op, check.get_operation());
                let replacement = if obj.get_type(ctx) == res_ty {
                    obj
                } else {
                    let up = JavaUpcastOp::new(ctx, obj, res_ty);
                    up.get_operation().insert_before(ctx, op);
                    up.get_result(ctx)
                };
                res.replace_all_uses_with(ctx, &replacement);
                if opt::check_exception::drop_covering_check(ctx, op) {
                    dropped_exception_check = true;
                }
                Operation::erase(op, ctx);
            } else if let Some(io) = Operation::get_op::<JavaInstanceOfOp>(op, ctx) {
                let obj = op.deref(ctx).get_operand(0);
                let target = io.target(ctx);
                let check = JavaInstanceOfFoldCheckOp::new(ctx, obj, target, 1);
                check.get_operation().insert_before(ctx, op);
                provenance.replace(op, check.get_operation());
                let k = JavaConstIntOp::new(ctx, 1);
                k.get_operation().insert_before(ctx, op);
                io.get_result(ctx)
                    .replace_all_uses_with(ctx, &k.get_result(ctx));
                Operation::erase(op, ctx);
            }
        }
        if dropped_exception_check {
            opt::check_exception::erase_unreachable_blocks(ctx, func);
        }
    }
}

/// Hooks for tests that check what happens when reachability analysis is wrong.
#[doc(hidden)]
pub mod testing {
    use std::path::Path;

    use crate::ProofChecks;
    use brolga_frontend::{LiftedProgram, lift_program_bytes};
    use pliron::context::Context;

    use std::collections::{BTreeMap, BTreeSet};

    use brolga_frontend::java_dialect::JavaInitClassOp;
    use pliron::{
        builtin::op_interfaces::OneRegionInterface, linked_list::ContainsLinkedList,
        operation::Operation,
    };

    pub use crate::WrongAnalysis;
    use crate::{
        CompileArtifacts, CompilerError, Contents, DecisionLog, ObjectOutput, OptConfig, Phase,
        PhaseTimes, ProgramSettings, codegen::ObjectTarget, compile_lifted_to_object,
        layout::ProgramLayout, reach::Reachability,
    };

    /// [`compile_program_to_object`] for macOS on Apple silicon, with the settings record
    /// `settings_record`. Nothing here can link the object. Off an arm64 machine this works only
    /// in the tests' build, which alone has the code generator.
    pub fn compile_program_to_apple_object(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        obj_path: &Path,
        opt_config: OptConfig,
        settings_record: &[u8],
    ) -> Result<CompileArtifacts, CompilerError> {
        let ctx = &mut Context::new();
        let mut times = PhaseTimes::default();
        let lifted = times.time(Phase::Lift, || {
            lift_program_bytes(ctx, class_binaries, entry_class)
        })?;
        compile_lifted_to_object(
            ctx,
            lifted,
            ObjectOutput {
                path: obj_path,
                target: ObjectTarget::apple_silicon,
                platform: &crate::platform::MacOs,
            },
            &opt_config,
            ProgramSettings::default(),
            Contents {
                settings_record,
                ..Contents::default()
            },
            times,
        )
        .map(|(artifacts, _)| artifacts)
    }

    /// Compiles a multi-class Java program to the object file `obj_path`, which
    /// [`crate::link_executable`] links. A test harness uses it to link one compile against
    /// several runtimes.
    pub fn compile_program_to_object(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        obj_path: &Path,
        opt_config: OptConfig,
        settings: ProgramSettings,
    ) -> Result<CompileArtifacts, CompilerError> {
        let ctx = &mut Context::new();
        let mut times = PhaseTimes::default();
        let lifted = times.time(Phase::Lift, || {
            lift_program_bytes(ctx, class_binaries, entry_class)
        })?;
        compile_lifted_to_object(
            ctx,
            lifted,
            ObjectOutput {
                path: obj_path,
                target: ObjectTarget::host,
                platform: crate::platform::host(),
            },
            &opt_config,
            settings,
            Contents::default(),
            times,
        )
        .map(|(artifacts, _)| artifacts)
    }

    /// What class initialization planning decided for a program, as the compiler sees it after
    /// guard elision.
    #[derive(Debug)]
    pub struct ClassInitOutcome {
        /// The guards left in the program, by class.
        pub guards: BTreeMap<String, usize>,
        /// The guards left in each function, by function symbol and class.
        pub function_guards: BTreeMap<String, BTreeMap<String, usize>>,
        /// The classes whose initializers run before `main`.
        pub pure: BTreeSet<String>,
        /// The classes reachable code initializes.
        pub initialized: BTreeSet<String>,
        /// The classes initialized at first use, through a guard.
        pub lazy: BTreeSet<String>,
    }

    /// Plans class initialization for `class_binaries` with the analysis broken as
    /// `wrong_analysis` says, and reports the outcome.
    pub fn class_init_outcome(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        wrong_analysis: WrongAnalysis<'_>,
    ) -> Result<ClassInitOutcome, CompilerError> {
        let ctx = &mut Context::new();
        let mut lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
        let (_, reach) = super::prune_to_reachable(
            ctx,
            &mut lifted,
            ProofChecks::Trust,
            wrong_analysis,
            false,
            crate::platform::host(),
        )?;
        let mut guards = BTreeMap::new();
        let mut function_guards: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
        for (symbol, func) in crate::class_init::functions_by_symbol(ctx, lifted.module) {
            for bb in func.get_region(ctx).deref(ctx).iter(ctx) {
                for op in bb.deref(ctx).iter(ctx) {
                    if let Some(guard) = Operation::get_op::<JavaInitClassOp>(op, ctx) {
                        let class = guard.class_name(ctx);
                        *guards.entry(class.clone()).or_insert(0) += 1;
                        let in_function = function_guards.entry(symbol.clone()).or_default();
                        *in_function.entry(class).or_insert(0) += 1;
                    }
                }
            }
        }
        Ok(ClassInitOutcome {
            pure: reach.class_init.pure_classes().cloned().collect(),
            initialized: reach.initialized.iter().cloned().collect(),
            lazy: reach.class_init.lazy.iter().cloned().collect(),
            guards,
            function_guards,
        })
    }

    /// Whether each compiled function of a program with threads is proved unable to switch
    /// tasks, by symbol.
    pub fn cannot_switch(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
    ) -> Result<BTreeMap<String, bool>, CompilerError> {
        let ctx = &mut Context::new();
        let (lifted, layout, reach) = reachable_with_threads(ctx, class_binaries, entry_class)?;
        crate::no_switch::mark(
            ctx,
            lifted.module,
            &lifted.metadata,
            &lifted.func_methods,
            &layout,
            &reach,
        );
        Ok(crate::class_init::functions_by_symbol(ctx, lifted.module)
            .into_iter()
            .map(|(symbol, func)| (symbol, crate::no_switch::cannot_switch(ctx, func)))
            .collect())
    }

    /// The calls that can switch tasks in each compiled method of a program with threads, by the
    /// method's class and name, each named by what it calls. The overloads of a name share an
    /// entry, and a lambda body has its own.
    pub fn switching_calls(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
    ) -> Result<BTreeMap<(String, String), Vec<String>>, CompilerError> {
        let ctx = &mut Context::new();
        let (lifted, layout, reach) = reachable_with_threads(ctx, class_binaries, entry_class)?;
        let calls = crate::no_switch::switching_calls(
            ctx,
            lifted.module,
            &lifted.metadata,
            &lifted.func_methods,
            &layout,
            &reach,
        );
        let mut by_method: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for (symbol, calls) in calls {
            if let Some(method) = lifted.func_methods.get(&symbol) {
                let key = (method.class.clone(), method.name.clone());
                by_method.entry(key).or_default().extend(calls);
            }
        }
        by_method.values_mut().for_each(|calls| calls.sort());
        Ok(by_method)
    }

    /// The program pruned to what it reaches, which must be able to start a thread.
    fn reachable_with_threads<'c>(
        ctx: &mut Context,
        class_binaries: &'c [Vec<u8>],
        entry_class: &str,
    ) -> Result<(LiftedProgram<'c>, ProgramLayout, Reachability), CompilerError> {
        let mut lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
        let (layout, reach) = super::prune_to_reachable(
            ctx,
            &mut lifted,
            ProofChecks::Trap,
            WrongAnalysis::default(),
            false,
            crate::platform::host(),
        )?;
        assert_eq!(
            reach.java_threads,
            crate::execution::JavaThreads::Cooperative,
            "the fact is computed only for a program with threads"
        );
        Ok((lifted, layout, reach))
    }

    /// The optimizer's decisions for a program under `opt_config`, sorted: one line per entry
    /// of its decision log, then the performance findings the log gives. An op is named by the
    /// method it was moved into, if any, and its bytecode site, since arena indices differ from
    /// one compile to the next.
    pub fn optimizer_decisions(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        opt_config: &OptConfig,
    ) -> Result<Vec<String>, CompilerError> {
        use pliron::{context::Ptr, operation::Operation};

        let ctx = &mut Context::new();
        let (sites, log, lifted) =
            super::optimize_logged(ctx, class_binaries, entry_class, opt_config)?;
        let at = |op: &Ptr<Operation>| {
            let method = lifted.op_methods.get(op).map_or("-".to_owned(), |m| {
                format!("{}.{}{}", m.class, m.name, m.descriptor)
            });
            format!("{method} {:?}", lifted.op_locations.get(op))
        };
        let mut lines = Vec::new();
        lines.extend(
            log.devirt
                .iter()
                .map(|(op, d)| format!("devirt {} {d:?}", at(op))),
        );
        lines.extend(
            log.inline
                .iter()
                .map(|(op, d)| format!("inline {} {d:?}", at(op))),
        );
        lines.extend(
            log.escape
                .iter()
                .map(|(op, r)| format!("escape {} {:?} at {}", at(op), r.use_kind, at(&r.at))),
        );
        lines.extend(
            log.out_of_slots
                .iter()
                .map(|op| format!("out_of_slots {}", at(op))),
        );
        lines.extend(
            log.dispatch_checks_dropped
                .iter()
                .map(|(op, class)| format!("dispatch_check_dropped {} with {class}", at(op))),
        );
        lines.extend(
            log.bounds
                .iter()
                .map(|(op, d)| format!("bounds {} {d:?}", at(op))),
        );
        lines.extend(
            log.store
                .iter()
                .map(|(op, d)| format!("store {} {d:?}", at(op))),
        );
        lines.extend(
            log.cast
                .iter()
                .map(|(op, d)| format!("cast {} {d:?}", at(op))),
        );
        lines.extend(
            log.load
                .iter()
                .map(|(op, r)| format!("load {} {:?} at {}", at(op), r.killer, at(&r.at))),
        );
        lines.extend(sites.iter().map(|site| format!("finding {site:?}")));
        lines.extend(
            log.nonnull_fields
                .iter()
                .map(|f| format!("nonnull_field {f}")),
        );
        lines.extend(
            log.nonnull_statics
                .iter()
                .map(|f| format!("nonnull_static {f}")),
        );
        lines.extend(
            log.nonnull_params
                .iter()
                .map(|(f, i)| format!("nonnull_param {f} {i}")),
        );
        let returns = nonnull_return_lines(ctx, &lifted, &log);
        lines.extend(returns.proven.iter().map(|f| format!("nonnull_return {f}")));
        lines.extend(
            returns
                .unproven
                .iter()
                .map(|(f, at)| format!("unproven_return {f} at {at}")),
        );
        lines.sort();
        Ok(lines)
    }

    /// The field and parameter facts the null-check pass derived, as `DecisionLog` holds them.
    #[derive(Debug, Default)]
    pub struct FieldFactOutcome {
        pub fields: BTreeSet<String>,
        pub statics: BTreeSet<String>,
        pub params: BTreeSet<(String, usize)>,
    }

    /// Optimizes a program with the decision log on and reports the field and parameter facts.
    pub fn field_fact_outcome(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        opt_config: &OptConfig,
    ) -> Result<FieldFactOutcome, CompilerError> {
        let ctx = &mut Context::new();
        let (_, log, _) = super::optimize_logged(ctx, class_binaries, entry_class, opt_config)?;
        Ok(FieldFactOutcome {
            fields: log.nonnull_fields,
            statics: log.nonnull_statics,
            params: log.nonnull_params,
        })
    }

    /// What the null-check pass concluded about the functions that return a reference.
    #[derive(Debug, Default)]
    pub struct NonnullReturnOutcome {
        /// Functions proven never to return null.
        pub proven: BTreeSet<String>,
        /// The other functions, each with the bytecode site of its first return whose value the
        /// pass could not show non-null in its last run.
        pub unproven: BTreeMap<String, String>,
    }

    /// Optimizes a program with the decision log on and reports which functions the null-check
    /// pass proved non-null-returning.
    pub fn nonnull_return_outcome(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        opt_config: &OptConfig,
    ) -> Result<NonnullReturnOutcome, CompilerError> {
        let ctx = &mut Context::new();
        let (_, log, lifted) =
            super::optimize_logged(ctx, class_binaries, entry_class, opt_config)?;
        Ok(nonnull_return_lines(ctx, &lifted, &log))
    }

    fn nonnull_return_lines(
        ctx: &Context,
        lifted: &LiftedProgram,
        log: &DecisionLog,
    ) -> NonnullReturnOutcome {
        use pliron::builtin::{
            op_interfaces::{SingleBlockRegionInterface, SymbolOpInterface},
            ops::FuncOp,
        };

        let proven = lifted
            .module
            .get_body(ctx, 0)
            .deref(ctx)
            .iter(ctx)
            .filter_map(|op| Operation::get_op::<FuncOp>(op, ctx))
            .filter(|&f| crate::opt::null_check::returns_nonnull(ctx, f))
            .map(|f| f.get_symbol_name(ctx).to_string())
            .collect();
        let unproven = log
            .unproven_returns
            .iter()
            .map(|(f, ret)| {
                let at = lifted
                    .op_locations
                    .get(ret)
                    .map_or("an unknown site".to_owned(), |site| format!("{site:?}"));
                (f.clone(), at)
            })
            .collect();
        NonnullReturnOutcome { proven, unproven }
    }

    /// The polls of each function of a program after optimization, by the function's symbol.
    /// Each poll is its frame chain from the innermost frame out, each frame as
    /// `class.method:line`, joined by ` < `. A program that cannot register a hook has none.
    pub fn poll_frames(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        opt_config: &OptConfig,
    ) -> Result<BTreeMap<String, Vec<String>>, CompilerError> {
        use brolga_frontend::java_dialect::JavaPollSignalOp;
        use pliron::{linked_list::ContainsLinkedList, operation::Operation};

        let ctx = &mut Context::new();
        let (_, _, lifted) = super::optimize_logged(ctx, class_binaries, entry_class, opt_config)?;
        let chains = &lifted.op_frames.chains;
        let mut found = BTreeMap::new();
        for (symbol, func) in crate::class_init::functions_by_symbol(ctx, lifted.module) {
            let mut polls = Vec::new();
            for bb in func.get_region(ctx).deref(ctx).iter(ctx) {
                for op in bb.deref(ctx).iter(ctx) {
                    if !Operation::is_op::<JavaPollSignalOp>(op, ctx) {
                        continue;
                    }
                    let frames: Vec<_> = chains
                        .frames(lifted.op_frames.polls[&op])
                        .map(|frame| {
                            let method = chains.method(frame.method);
                            let line = frame.line.map_or("-".to_owned(), |l| l.to_string());
                            format!("{}.{}:{line}", method.class, method.name)
                        })
                        .collect();
                    polls.push(frames.join(" < "));
                }
            }
            if !polls.is_empty() {
                found.insert(symbol, polls);
            }
        }
        Ok(found)
    }

    /// Compiles a program as `compile_program_to_executable_with_opts` does, but breaks the
    /// analysis result as `wrong_analysis` says.
    pub fn compile_program_removing(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        runtime_lib: &Path,
        output_exe: &Path,
        opt_config: OptConfig,
        wrong_analysis: WrongAnalysis<'_>,
    ) -> Result<CompileArtifacts, CompilerError> {
        let ctx = &mut Context::new();
        let lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
        super::compile_lifted_to_executable(
            ctx,
            lifted,
            super::LinkPaths {
                runtime_lib,
                output_exe,
            },
            &opt_config,
            crate::ProgramSettings::default(),
            super::Contents {
                wrong_analysis,
                resources: None,
                settings_record: &[],
            },
            PhaseTimes::default(),
        )
        .map(|(artifacts, _)| artifacts)
    }

    /// Runs `class_binaries` in-process via `cranelift-jit`, with the analysis broken as
    /// `wrong_analysis` says.
    pub fn run_program_jit_removing(
        class_binaries: &[Vec<u8>],
        entry_class: &str,
        opt_config: OptConfig,
        wrong_analysis: WrongAnalysis<'_>,
    ) -> Result<(i32, CompileArtifacts), CompilerError> {
        let ctx = &mut Context::new();
        let lifted = lift_program_bytes(ctx, class_binaries, entry_class)?;
        let contents = super::Contents {
            wrong_analysis,
            resources: None,
            settings_record: &[],
        };
        super::run_lifted_jit(
            ctx,
            lifted,
            &opt_config,
            crate::ProgramSettings::default(),
            contents,
            &[],
        )
    }
}

/// Links a Cranelift-emitted object file with `libbrolga_rt.a` using the system C linker driver.
/// The link drops runtime and program code that nothing reachable references, and keeps the
/// settings record.
///
/// `output_exe` changes only when the link succeeds.
pub fn link_executable(
    object_path: &Path,
    runtime_lib: &Path,
    output_exe: &Path,
    symbols: Symbols,
) -> Result<(), CompilerError> {
    link(object_path, runtime_lib, output_exe, symbols, None).map(|_| ())
}

/// [`link_executable`], which given the program's `functions`, keyed by symbol, also returns
/// those the link dropped.
fn link(
    object_path: &Path,
    runtime_lib: &Path,
    output_exe: &Path,
    symbols: Symbols,
    functions: Option<&BTreeMap<String, u64>>,
) -> Result<Vec<String>, CompilerError> {
    let platform = platform::host();
    let staging = Staging::new()?;
    let linked = staging.executable();
    let object_path = match functions {
        Some(_) => platform.listable_object(object_path, &staging.object())?,
        None => object_path.to_owned(),
    };
    let listing = staging.listing();
    let output = Command::new("cc")
        .args(platform.link_arguments(&platform::Link {
            object: &object_path,
            runtime: runtime_lib,
            output: &linked,
            symbols,
            listing: functions.map(|_| listing.as_path()),
            address_sanitizer: std::env::var("JRT_LINK_ASAN").ok().as_deref() == Some("1"),
        }))
        .output()
        .map_err(|e| {
            CompilerError::Linker(format!(
                "cannot run the C compiler `cc`: {e}. brolgac links with it; {}",
                platform.missing_linker()
            ))
        })?;

    let printed = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(CompilerError::Linker(
            platform.explain_link_failure(&printed),
        ));
    }
    let dropped = match functions {
        Some(functions) => platform.dropped_functions(functions, &printed, &listing)?,
        None => Vec::new(),
    };
    output::install(&linked, output_exe).map_err(|source| CompilerError::Output {
        path: output_exe.to_owned(),
        source,
    })?;
    Ok(dropped)
}
