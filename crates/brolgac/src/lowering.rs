//! Progressive lowering from the high-level `java` dialect to the runtime-layout `jrt` dialect.

pub(crate) mod calls;
mod class_words;
pub(crate) mod gaps;
mod ops;

use crate::opt::null_check::CallTargets;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;

use brolga_frontend::{
    BytecodeSite, ChainId, ClassOrigin, Finding, FindingKind, Frame, FrameChains, LiftFailure,
    LiftedProgram, MessageId, MethodId, MethodIdx, ProgramMetadata, ResolvedField,
    is_library_class,
    java_dialect::{
        JavaArrayGetOp, JavaArrayLengthOp, JavaArraySetOp, JavaClassDeclOp, JavaGetFieldOp,
        JavaInvokeInterfaceOp, JavaInvokeSpecialOp, JavaInvokeVirtualOp, JavaPollSignalOp,
        JavaProgramEntryOp, JavaPutFieldOp, JavaRefType, JavaStaticFieldOp, JavaThrowOp,
        NATIVE_MEMORY,
    },
    mangle_class_meta_symbol, mangle_method_symbol,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        op_interfaces::{
            OneRegionInterface, OneResultInterface, SingleBlockRegionInterface, SymbolOpInterface,
        },
        ops::{FuncOp, ModuleOp},
        type_interfaces::FunctionTypeInterface,
        types::{FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    identifier::Identifier,
    linked_list::ContainsLinkedList,
    op::{Op, op_cast, verify_op},
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use self::{
    calls::{CallTarget, SymbolSet, Unreached},
    class_words::class_words,
    ops::{LowerCx, LowerToJrt, class_word_type},
};
use crate::{
    CompilerError,
    execution::{CLASS_INIT, ClassInit, JavaThreads},
    jrt_dialect::{
        JrtCallOp, JrtCallRuntimeOp, JrtCatchExceptionOp, JrtCheckExceptionOp,
        JrtClassInitRecordOp, JrtClearExceptionOp, JrtConstI32Op, JrtConstI64Op, JrtGlobalAddrOp,
        JrtGlobalOp, JrtInitClassOp, JrtMainArgsOp, JrtNonnullParamCheckOp, JrtPtrType,
        JrtRegisterGlobalRootOp, JrtRemovedMethodOp, JrtReturnOp, JrtUncalledMethodOp,
    },
    layout::{ClassLayout, Layouts, ProgramLayout, UNINSTANTIATED_DISPATCH, unused_native_symbol},
    reach::Reachability,
    shutdown,
    stack_check::{self, StackChecks},
    uncalled,
};

/// Result of lowering a `java` dialect program into the `jrt` dialect.
pub struct LoweredProgram {
    pub module: ModuleOp,
    pub layout: ProgramLayout,
    /// Every `jrt` op that continues the lowering of the same `java` op as the op before it. A
    /// throwing op's exception check comes after its continuations, not always right after it.
    pub continuations: FxHashSet<Ptr<Operation>>,
    /// The functions that check the stack limit (empty in check mode).
    pub stack_checks: StackChecks,
    pub frames: JrtFrames,
}

/// The frame chain of every `jrt` op, which stack traces report for the calls it makes.
#[derive(Debug, Default)]
pub struct JrtFrames {
    pub chains: FrameChains,
    pub op_chains: FxHashMap<Ptr<Operation>, ChainId>,
    /// For each op that may find a null reference, the chain of the call that reports it, which
    /// carries the exception's message.
    pub null_chains: FxHashMap<Ptr<Operation>, ChainId>,
    /// Functions lowered from a Java method of their own. Every call they make has a chain.
    pub java_funcs: FxHashSet<String>,
    pub source_files: FxHashMap<String, String>,
    /// The class and method a trace names for a function that is the Java body of a built-in
    /// class's method, keyed by the function's symbol.
    pub helper_methods: FxHashMap<String, (String, String)>,
    /// `System.Logger` and every class and interface that is one.
    pub logger_classes: FxHashSet<String>,
}

/// Whether `assert` statements in the program's own classes run, as with `java -ea`. The
/// standard library's assertions never run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Assertions {
    #[default]
    Disabled,
    Enabled,
}

/// The maximum heap and stack size compiled into the program. The environment overrides both
/// when the program runs (`brolga_rt::limits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Limits {
    /// The maximum heap in bytes; `None` leaves only the machine's memory.
    pub max_heap: Option<usize>,
    /// The stack size in bytes; `None` is the JVM's default.
    pub stack_size: Option<usize>,
}

/// What the program runs with that `java` takes as options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ProgramSettings {
    pub assertions: Assertions,
    pub limits: Limits,
}

/// What lowering does with a function that nothing names ([`crate::uncalled`]).
#[derive(Debug, Clone, Copy)]
pub enum Uncalled<'a> {
    /// Lowers it like any other.
    Lower,
    /// Leaves it out, and with it each of `also` although something names it. Only a test
    /// fills `also`, to break the analysis.
    LeaveOut { also: &'a [&'a str] },
}

enum LowerMode<'a> {
    Compile(&'a Reachability, ProgramSettings, Uncalled<'a>),
    /// Check mode over every lifted method, or only over what `Some` reachability keeps.
    Check(Option<&'a Reachability>),
}

/// Lowers a verified `java` dialect program, already pruned to `reach`, into a verified `jrt`
/// dialect module, synthesizing the C-ABI `main(argc, argv) -> i32` startup wrapper. Dispatch
/// table entries and enum `values()` registrations that name removed methods get entries that
/// report the method and abort. `uncalled` says whether a function nothing names is lowered.
pub fn lower_java_to_jrt(
    ctx: &mut Context,
    program: &LiftedProgram,
    layout: ProgramLayout,
    reach: &Reachability,
    settings: ProgramSettings,
    uncalled: Uncalled<'_>,
) -> Result<LoweredProgram, CompilerError> {
    let mode = LowerMode::Compile(reach, settings, uncalled);
    let (lowered, findings) = lower_java_to_jrt_impl(ctx, program, layout, mode)?;
    assert!(
        findings.is_empty(),
        "fail-fast lowering must return Err rather than accumulating findings"
    );
    Ok(lowered)
}

/// Runs the real `java` -> `jrt` lowering pass in check mode, continuing past per-op findings
/// and synthesizing no C-ABI `main` wrapper. With `scope`, the module is already pruned to it.
pub fn lower_java_to_jrt_for_check(
    ctx: &mut Context,
    program: &LiftedProgram,
    layout: ProgramLayout,
    scope: Option<&Reachability>,
) -> Result<Vec<Finding>, CompilerError> {
    let (_lowered, findings) =
        lower_java_to_jrt_impl(ctx, program, layout, LowerMode::Check(scope))?;
    Ok(findings)
}

/// The methods that failed to lift, and with `reached`, those of them that can execute.
pub(crate) fn reached_failures<'a>(
    program: &'a LiftedProgram,
    reached: Option<&'a FxHashSet<String>>,
) -> impl Iterator<Item = &'a LiftFailure> {
    program
        .lift_failures
        .iter()
        .filter(move |f| reached.is_none_or(|reached| reached.contains(&f.symbol)))
}

/// The symbols of `top_ops`: the functions, the static fields, and the static fields that hold
/// references.
fn declared_symbols(
    ctx: &Context,
    top_ops: &[Ptr<Operation>],
) -> (FxHashSet<String>, FxHashSet<String>, Vec<String>) {
    let mut defined_funcs: FxHashSet<String> = FxHashSet::default();
    let mut defined_globals: FxHashSet<String> = FxHashSet::default();
    let mut ptr_globals: Vec<String> = Vec::new();

    for &op_ptr in top_ops {
        if let Some(field) = Operation::get_op::<JavaStaticFieldOp>(op_ptr, ctx) {
            let sym = field.symbol(ctx);
            if field.field_type(ctx).deref(ctx).is::<JavaRefType>() {
                ptr_globals.push(sym.clone());
            }
            defined_globals.insert(sym);
        } else if let Some(func) = Operation::get_op::<FuncOp>(op_ptr, ctx) {
            defined_funcs.insert(func.get_symbol_name(ctx).to_string());
        }
    }
    (defined_funcs, defined_globals, ptr_globals)
}

fn lower_java_to_jrt_impl(
    ctx: &mut Context,
    program: &LiftedProgram,
    mut layout: ProgramLayout,
    mode: LowerMode<'_>,
) -> Result<(LoweredProgram, Vec<Finding>), CompilerError> {
    let fail_fast = matches!(mode, LowerMode::Compile(..));
    let scope = match mode {
        LowerMode::Compile(reach, ..) => Some(reach),
        LowerMode::Check(scope) => scope,
    };
    let java_threads = scope.map_or(JavaThreads::One, |reach| reach.java_threads);
    let java_module = program.module;
    let metadata = &program.metadata;

    let mod_name = java_module.get_symbol_name(ctx);
    let jrt_module = ModuleOp::new(ctx, mod_name);
    let top_ops: Vec<_> = java_module.get_body(ctx, 0).deref(ctx).iter(ctx).collect();

    let (mut defined_funcs, defined_globals, ptr_globals) = declared_symbols(ctx, &top_ops);
    let mut continuations: FxHashSet<Ptr<Operation>> = FxHashSet::default();

    if !fail_fast {
        let reached = scope.map(|reach| &reach.methods);
        defined_funcs.extend(reached_failures(program, reached).map(|f| f.symbol.clone()));
    }
    let no_removed = FxHashSet::default();
    let unreached = scope.map(|reach| Unreached {
        concrete: program.concrete_methods(),
        reached: &reach.methods,
    });
    let removed_funcs: &dyn SymbolSet = match &unreached {
        Some(unreached) => unreached,
        None => &no_removed,
    };
    // Check mode reports what every reached method holds, so it leaves nothing out.
    let mut left_out = BTreeSet::new();
    let mut stand_ins: FxHashSet<String> = FxHashSet::default();
    if let LowerMode::Compile(reach, _, uncalled) = mode {
        for entry in removed_method_entries(ctx, metadata, &layout, &defined_funcs) {
            defined_funcs.insert(entry.symbol(ctx));
            stand_ins.insert(entry.symbol(ctx));
            jrt_module.append_operation(ctx, entry.get_operation(), 0);
        }
        if let Uncalled::LeaveOut { also } = uncalled {
            left_out = uncalled::find(
                ctx,
                java_module,
                metadata,
                layout.view(metadata),
                &defined_funcs,
                &reach.class_init,
            );
            for &symbol in also {
                assert!(
                    defined_funcs.contains(symbol) && left_out.insert(symbol.to_owned()),
                    "`{symbol}` is not a function that would be compiled, so leaving it out \
                     tests nothing"
                );
            }
            layout.leave_uncompiled(&left_out);
            for symbol in &left_out {
                let marker = JrtUncalledMethodOp::new(ctx, symbol.as_str());
                jrt_module.append_operation(ctx, marker.get_operation(), 0);
            }
        }
    }

    let mut frames = JrtFrames {
        chains: program.op_frames.chains.clone(),
        source_files: program.op_frames.source_files.clone(),
        helper_methods: helper_methods(metadata),
        logger_classes: metadata
            .classes
            .iter()
            .filter(|c| metadata.is_subtype(&c.name, SYSTEM_LOGGER))
            .map(|c| c.name.clone())
            .collect(),
        ..JrtFrames::default()
    };
    let mut findings = Vec::new();
    let mut call_graph: FxHashMap<String, Vec<CallTarget>> = FxHashMap::default();
    let mut check_calls: Vec<CallTarget> = Vec::new();
    let mut check_symbols: FxHashSet<String> = if fail_fast {
        FxHashSet::default()
    } else {
        defined_globals.clone()
    };
    let mut call_targets = CallTargets::default();
    // Check mode emits no code, so it needs no class to test inline.
    let implementers = match mode {
        LowerMode::Compile(reach, ..) => {
            implementer_classes(layout.view(metadata), &reach.instantiated)
        }
        LowerMode::Check(_) => InterfaceClasses::default(),
    };
    for op_ptr in top_ops {
        if Operation::get_op::<JavaClassDeclOp>(op_ptr, ctx).is_some() {
            continue;
        } else if let Some(field) = Operation::get_op::<JavaStaticFieldOp>(op_ptr, ctx) {
            let sym = field.symbol(ctx);
            let lowered_ty = lower_type(ctx, field.field_type(ctx));
            let init = field.init_bits(ctx);
            let global = JrtGlobalOp::new(ctx, sym, lowered_ty, init);
            if let Some(units) = field.init_string(ctx) {
                global.set_init_string(ctx, units);
            }
            jrt_module.append_operation(ctx, global.get_operation(), 0);
        } else if let Some(java_func) = Operation::get_op::<FuncOp>(op_ptr, ctx) {
            let sym_str = java_func.get_symbol_name(ctx).to_string();
            if left_out.contains(&sym_str) {
                continue;
            }
            let current_method = program
                .func_methods
                .get(&sym_str)
                .unwrap_or_else(|| panic!("lifted FuncOp `{sym_str}` missing from func_methods"));
            let synthesized = program.op_frames.synthesized.contains(&sym_str);
            let adapter = program.op_frames.adapters.contains_key(&sym_str);
            if !synthesized {
                frames.java_funcs.insert(sym_str.clone());
            }
            let calls = if fail_fast {
                call_graph.entry(sym_str.clone()).or_default()
            } else {
                check_calls.clear();
                &mut check_calls
            };
            let jrt_func = lower_function(
                ctx,
                java_func,
                current_method,
                &program.op_locations,
                &program.op_methods,
                FrameSources {
                    callers: &program.op_frames.callers,
                    synthesized,
                    adapter,
                    chains: &mut frames.chains,
                    op_chains: &mut frames.op_chains,
                    null_chains: &mut frames.null_chains,
                    null_messages: &program.op_frames.null_messages,
                    borrowed: &program.op_frames.borrowed,
                    polls: &program.op_frames.polls,
                },
                metadata,
                layout.view(metadata),
                &defined_funcs,
                removed_funcs,
                &defined_globals,
                fail_fast,
                java_threads,
                &mut findings,
                &mut continuations,
                calls,
                &mut call_targets,
                &implementers,
            )?;
            if fail_fast {
                jrt_module.append_operation(ctx, jrt_func.get_operation(), 0);
            } else {
                if !check_symbols.insert(sym_str.clone()) {
                    return Err(CompilerError::Verification(format!(
                        "Multiple definitions of Symbol {sym_str}"
                    )));
                }
                verify_op(&jrt_func, ctx)
                    .map_err(|e| CompilerError::Verification(e.to_string()))?;
                // Check mode discards both modules after verifying them, so erase each function
                // once lowered to keep the arenas from holding both copies at once.
                Operation::erase(jrt_func.get_operation(), ctx);
                Operation::erase(java_func.get_operation(), ctx);
                continuations.clear();
            }
        } else {
            let opid = Operation::get_opid(op_ptr, ctx).to_string();
            panic!("unexpected module-level java op: {opid}");
        }
    }

    if let LowerMode::Compile(reach, settings, _) = mode {
        // The entry wrapper needs String even when the Java program ignores its arguments.
        if metadata.get(CLS_STRING).is_none() {
            return Err(CompilerError::MissingStandardLibrary);
        }
        // Synthesize C-ABI `main() -> i32`:
        // 1. Register reference-typed static globals with the GC, and `System`'s stream fields
        //    with the runtime. Enable assertions when the program was compiled with them.
        // 2. Run the `<clinit>` of every pure class (see `class_init`), then arm the heap and
        //    stack limits.
        // 3. Initialize `System`, then the runtime's own classes, then the entry class. Running
        //    out of heap or stack here ends the process with a message, as the JVM does when its
        //    limits are too small to start.
        // 4. Call the entry class's `main` with a `String[]` built from `argc` and `argv`.
        // An exception that escapes step 2, 3 or 4 goes to `System`'s handler, which prints it
        // through `System.err`, and `main` returns 1.
        // A program that can register shutdown hooks runs them before `main` returns.
        let i32_ty = IntegerType::get(ctx, 32, Signedness::Signed);
        let ptr_ty = JrtPtrType::get(ctx);
        let c_main_ty =
            FunctionType::get(ctx, vec![i32_ty.into(), ptr_ty.into()], vec![i32_ty.into()]);
        let c_main = FuncOp::new(ctx, make_ident("main"), c_main_ty);
        jrt_module.append_operation(ctx, c_main.get_operation(), 0);
        let entry_bb = c_main.get_entry_block(ctx);
        let region = c_main.get_region(ctx);

        for global_sym in ptr_globals {
            let reg = JrtRegisterGlobalRootOp::new(ctx, global_sym);
            reg.get_operation().insert_at_back(entry_bb, ctx);
        }
        register_system_streams(ctx, metadata, &defined_globals, entry_bb);
        if settings.assertions == Assertions::Enabled {
            let enable = JrtCallRuntimeOp::new(ctx, "jrt_enable_assertions", vec![], None);
            enable.get_operation().insert_at_back(entry_bb, ctx);
        }

        // The runtime runs the hooks, and the tasks that are still ready, once `main` returns.
        let ends_in_runtime = reach.methods.contains(shutdown::RUNNER_SYMBOL.as_str())
            || reach.methods.contains(crate::tasks::RUNNER_SYMBOL.as_str());
        // In a program with tasks, `main` ends its `Thread` first. That cannot fail in a way the
        // program sees, so whatever it leaves pending is dropped before the runtime takes over.
        let main_ended = Some(crate::tasks::MAIN_ENDED_SYMBOL.clone())
            .filter(|ended| reach.methods.contains(ended));
        // Ends `bb` by returning `status` from `main`.
        let return_status = move |ctx: &mut Context, bb: Ptr<BasicBlock>, status: i32| {
            if let Some(ended) = &main_ended {
                JrtCallOp::new(ctx, ended.clone(), vec![], None)
                    .get_operation()
                    .insert_at_back(bb, ctx);
                JrtClearExceptionOp::new(ctx)
                    .get_operation()
                    .insert_at_back(bb, ctx);
            }
            let constant = JrtConstI32Op::new(ctx, status);
            constant.get_operation().insert_at_back(bb, ctx);
            let mut value = constant.get_result(ctx);
            if ends_in_runtime {
                let call = JrtCallRuntimeOp::new(
                    ctx,
                    "jrt_main_returned",
                    vec![value],
                    Some(i32_ty.into()),
                );
                call.get_operation().insert_at_back(bb, ctx);
                value = call.get_operation().deref(ctx).get_result(0);
            }
            let ret = JrtReturnOp::new(ctx, Some(value));
            ret.get_operation().insert_at_back(bb, ctx);
        };

        let uncaught = Some(mangle_method_symbol(
            CLS_SYSTEM,
            UNCAUGHT_HANDLER,
            "(Ljava/lang/Throwable;)V",
        ))
        .filter(|handler| reach.methods.contains(handler))
        .map(|handler| {
            let bb = BasicBlock::new(
                ctx,
                Some(
                    "uncaught"
                        .try_into()
                        .expect("`uncaught` is a valid identifier"),
                ),
                vec![],
            );
            bb.insert_at_back(region, ctx);
            let exc = JrtCatchExceptionOp::new(ctx);
            exc.get_operation().insert_at_back(bb, ctx);
            let clear = JrtClearExceptionOp::new(ctx);
            clear.get_operation().insert_at_back(bb, ctx);
            let call = JrtCallOp::new(ctx, handler, vec![exc.get_result(ctx)], None);
            call.get_operation().insert_at_back(bb, ctx);
            return_status(ctx, bb, 1);
            bb
        });
        // Ends `bb` with a check for a pending exception, and returns the block to continue in.
        let check_uncaught = |ctx: &mut Context, bb: Ptr<BasicBlock>| match uncaught {
            Some(uncaught_bb) => {
                let next = BasicBlock::new(ctx, None, vec![]);
                next.insert_at_back(region, ctx);
                let check = JrtCheckExceptionOp::new(ctx, next, uncaught_bb);
                check.get_operation().insert_at_back(bb, ctx);
                next
            }
            None => {
                let check =
                    JrtCallRuntimeOp::new(ctx, "jrt_check_uncaught_exception", vec![], None);
                check.get_operation().insert_at_back(bb, ctx);
                bb
            }
        };

        let argc = entry_bb.deref(ctx).get_argument(0);
        let argv = entry_bb.deref(ctx).get_argument(1);
        let mut bb = entry_bb;
        match CLASS_INIT {
            ClassInit::FirstUse => {}
        }
        let plan = &reach.class_init;
        for clinit in &plan.pure_clinits {
            let call_clinit = JrtCallOp::new(ctx, clinit.clone(), vec![], None);
            call_clinit.get_operation().insert_at_back(bb, ctx);
            bb = check_uncaught(ctx, bb);
        }
        let limits = settings.limits;
        let size_arg = |ctx: &mut Context, bytes: usize| {
            let value = i64::try_from(bytes).expect("a size fits in i64");
            let op = JrtConstI64Op::new(ctx, value);
            op.get_operation().insert_at_back(bb, ctx);
            op.get_result(ctx)
        };
        let max_heap = size_arg(ctx, limits.max_heap.unwrap_or(0));
        // 0 says no size was set, so the runtime can tell it from the default.
        let stack_size = size_arg(ctx, limits.stack_size.unwrap_or(0));
        let arm = JrtCallRuntimeOp::new(ctx, "jrt_arm_limits", vec![max_heap, stack_size], None);
        arm.get_operation().insert_at_back(bb, ctx);
        if reach.calls_c {
            let room = JrtCallRuntimeOp::new(ctx, ARM_C_STACK, vec![], None);
            room.get_operation().insert_at_back(bb, ctx);
        }
        // A limit hit while the runtime's root classes initialize ends startup with the JVM's
        // diagnostic. The entry class is the program's own: its failure is uncaught like any
        // other.
        // When `System` itself fails, the runtime reports it natively.
        for class in &plan.startup {
            let guard = JrtInitClassOp::new(ctx, class.clone());
            guard.get_operation().insert_at_back(bb, ctx);
            let startup_check =
                JrtCallRuntimeOp::new(ctx, "jrt_check_startup_exception", vec![], None);
            startup_check.get_operation().insert_at_back(bb, ctx);
            if class == CLS_SYSTEM {
                let system_check =
                    JrtCallRuntimeOp::new(ctx, "jrt_check_system_initialized", vec![], None);
                system_check.get_operation().insert_at_back(bb, ctx);
            } else {
                bb = check_uncaught(ctx, bb);
            }
        }
        let entry_class = &metadata.entry_class;
        if plan.is_lazy(entry_class) {
            let guard = JrtInitClassOp::new(ctx, entry_class.clone());
            guard.get_operation().insert_at_back(bb, ctx);
            bb = check_uncaught(ctx, bb);
        }
        for class in &plan.lazy {
            let info = metadata.get(class).expect("a lazy class has metadata");
            let predecessors = metadata
                .init_predecessors(class)
                .into_iter()
                .filter(|p| {
                    assert!(
                        plan.is_lazy(p) || plan.is_pure(p) || !metadata.needs_init(p),
                        "{class} is initialized after {p}, which nothing initializes"
                    );
                    plan.is_lazy(p)
                })
                .map(str::to_owned)
                .collect();
            let record = JrtClassInitRecordOp::new(
                ctx,
                class.clone(),
                info.clinit_symbol.clone(),
                predecessors,
                metadata.initializer_is_unobservable(class),
            );
            jrt_module.append_operation(ctx, record.get_operation(), 0);
        }

        let string_array = mangle_class_meta_symbol("[Ljava/lang/String;");
        let main_args = JrtMainArgsOp::new(ctx, string_array, argc, argv);
        main_args.get_operation().insert_at_back(bb, ctx);
        let call_main = JrtCallOp::new(
            ctx,
            metadata.entry_symbol.clone(),
            vec![main_args.get_result(ctx)],
            None,
        );
        call_main.get_operation().insert_at_back(bb, ctx);
        bb = check_uncaught(ctx, bb);

        return_status(ctx, bb, 0);
    }

    let stack_checks = match mode {
        LowerMode::Compile(reach, ..) => stack_check::plan(
            &call_graph,
            metadata,
            layout.view(metadata),
            &reach.instantiated,
        ),
        LowerMode::Check(_) => StackChecks::default(),
    };
    if fail_fast {
        uncalled::verify(ctx, jrt_module, metadata, layout.view(metadata));
    }
    if let LowerMode::Compile(reach, ..) = mode
        && !reach.unchecked_tables
    {
        verify_table_calls(
            &call_graph,
            metadata,
            layout.view(metadata),
            reach,
            &stand_ins,
        );
    }
    // The Java functions' trees are not needed after lowering.
    crate::opt::domtree::clear_cache();
    verify_op(&jrt_module, ctx).map_err(|e| CompilerError::Verification(e.to_string()))?;
    Ok((
        LoweredProgram {
            module: jrt_module,
            layout,
            continuations,
            stack_checks,
            frames,
        },
        findings,
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "One function, the program-wide tables it is lowered against and the lists lowering appends to."
)]
fn lower_function(
    ctx: &mut Context,
    java_func: FuncOp,
    current_method: &MethodId,
    op_locations: &FxHashMap<Ptr<Operation>, BytecodeSite>,
    op_methods: &FxHashMap<Ptr<Operation>, MethodId>,
    frame_sources: FrameSources<'_>,
    metadata: &ProgramMetadata,
    layout: Layouts<'_>,
    defined_funcs: &FxHashSet<String>,
    removed_funcs: &dyn SymbolSet,
    defined_globals: &FxHashSet<String>,
    fail_fast: bool,
    java_threads: JavaThreads,
    findings: &mut Vec<Finding>,
    continuations: &mut FxHashSet<Ptr<Operation>>,
    calls: &mut Vec<CallTarget>,
    call_targets: &mut CallTargets,
    implementers: &InterfaceClasses,
) -> Result<FuncOp, CompilerError> {
    let FrameSources {
        callers,
        synthesized,
        adapter,
        chains,
        op_chains,
        null_chains,
        null_messages,
        borrowed,
        polls,
    } = frame_sources;
    let sym_name = java_func.get_symbol_name(ctx);
    let orig_fn_ty = java_func.get_type(ctx);
    let (orig_inputs, orig_results) = {
        let fn_ty_ref = orig_fn_ty.deref(ctx);
        let fn_ty = fn_ty_ref
            .downcast_ref::<FunctionType>()
            .expect("FuncOp type must be FunctionType");
        (fn_ty.arg_types(), fn_ty.res_types())
    };

    let lowered_inputs: Vec<TypeHandle> = orig_inputs
        .into_iter()
        .map(|t| lower_type(ctx, t))
        .collect();
    let lowered_results: Vec<TypeHandle> = orig_results
        .into_iter()
        .map(|t| lower_type(ctx, t))
        .collect();
    let jrt_fn_ty = FunctionType::get(ctx, lowered_inputs, lowered_results);
    let jrt_func = FuncOp::new(ctx, sym_name, jrt_fn_ty);
    if crate::opt::null_check::returns_nonnull(ctx, java_func) {
        crate::opt::null_check::mark_returns_nonnull(ctx, jrt_func);
    }
    if crate::no_switch::cannot_switch(ctx, java_func) {
        crate::no_switch::mark_cannot_switch(ctx, jrt_func);
    }
    let jrt_region = jrt_func.get_region(ctx);

    let dom = crate::opt::domtree::DomTree::build(ctx, java_func);
    let src_blocks: &[Ptr<BasicBlock>] = &dom.rpo;
    assert!(
        !src_blocks.is_empty(),
        "java FuncOp must have at least an entry block"
    );
    let class_words = class_words(ctx, &dom);

    let mut bb_map: FxHashMap<Ptr<BasicBlock>, Ptr<BasicBlock>> = FxHashMap::default();
    let mut value_map: FxHashMap<Value, Value> = FxHashMap::default();

    for (idx, &src_bb) in src_blocks.iter().enumerate() {
        let dst_bb = if idx == 0 {
            jrt_func.get_entry_block(ctx)
        } else {
            let args: Vec<Value> = src_bb.deref(ctx).arguments().collect();
            let arg_tys: Vec<TypeHandle> = args
                .into_iter()
                .map(|v| {
                    if class_words.args.contains(&v) {
                        class_word_type(ctx)
                    } else {
                        lower_type(ctx, v.get_type(ctx))
                    }
                })
                .collect();
            let bb = BasicBlock::new(ctx, None, arg_tys);
            bb.insert_at_back(jrt_region, ctx);
            bb
        };

        let src_args: Vec<Value> = src_bb.deref(ctx).arguments().collect();
        let dst_args: Vec<Value> = dst_bb.deref(ctx).arguments().collect();
        assert_eq!(src_args.len(), dst_args.len());
        for (s, d) in src_args.into_iter().zip(dst_args) {
            value_map.insert(s, d);
        }
        bb_map.insert(src_bb, dst_bb);
    }

    let entry_dst_bb = bb_map[&src_blocks[0]];
    let mut param_checks: Vec<(Value, String)> =
        crate::opt::field_facts::proven_params(ctx, java_func)
            .into_iter()
            .map(|param| {
                let arg = entry_dst_bb.deref(ctx).get_argument(param);
                (
                    arg,
                    format!("parameter {param} of {}", java_func.get_symbol_name(ctx)),
                )
            })
            .collect();
    let current_method_idx = chains.method_index(current_method);
    let mut cx = LowerCx {
        ctx,
        metadata,
        layout,
        defined_funcs,
        removed_funcs,
        defined_globals,
        current_method,
        op_locations,
        op_methods,
        fail_fast,
        findings,
        dst_bb: entry_dst_bb,
        bb_map,
        value_map,
        continuations,
        emitted: 0,
        calls,
        chain: None,
        null_chain: None,
        op_chains,
        null_chains,
        call_targets,
        implementers,
        java_threads,
        class_words,
    };

    let src_chains = chains_of_ops(
        cx.ctx,
        src_blocks,
        current_method_idx,
        op_locations,
        op_methods,
        callers,
        synthesized,
        chains,
    );
    // Check mode lowers code the optimizer never saw, so nothing placed polls in it.
    let polling = fail_fast && defined_funcs.contains(shutdown::RUNNER_SYMBOL.as_str());
    check_polls(
        cx.ctx,
        java_func,
        src_blocks,
        polls,
        chains,
        &src_chains,
        polling && (adapter || !synthesized) && !is_library_class(&current_method.class),
    );
    let first_chain = src_blocks
        .iter()
        .flat_map(|bb| bb.deref(cx.ctx).iter(cx.ctx).collect::<Vec<_>>())
        .find_map(|op| src_chains.get(&op).copied());
    for &src_bb in src_blocks {
        cx.dst_bb = cx.bb_map[&src_bb];
        let src_ops: Vec<_> = src_bb.deref(cx.ctx).iter(cx.ctx).collect();
        for src_op in src_ops.iter().copied() {
            let op_obj = Operation::get_op_dyn(src_op, cx.ctx);
            let Some(lowerer) = op_cast::<dyn LowerToJrt>(&*op_obj) else {
                let opid = Operation::get_opid(src_op, cx.ctx).to_string();
                panic!("unsupported java dialect op during lowering: {opid}");
            };
            if !param_checks.is_empty() {
                // A failed check calls the runtime, so it takes the frame chain of the
                // function's first op that has one.
                cx.chain = first_chain;
                for (arg, name) in param_checks.drain(..) {
                    let check = JrtNonnullParamCheckOp::new(cx.ctx, arg, name);
                    cx.emit(check);
                }
            }
            cx.emitted = 0;
            cx.chain = match polls.get(&src_op) {
                Some(&chain) => Some(chain),
                None => src_chains.get(&src_op).copied(),
            };
            // A place proven non-null reports nothing, so it stores no message.
            let reports = !proven_nonnull(cx.ctx, src_op) && !borrowed.contains(&src_op);
            cx.null_chain = src_chains
                .get(&src_op)
                .filter(|_| reports)
                .and_then(|&chain| {
                    let frame = *chains.get(chain);
                    let offset = cx.op_locations.get(&src_op)?.bytecode_offset;
                    let &message = null_messages.get(&(frame.method, offset))?;
                    Some(chains.intern(Frame {
                        message: Some(message),
                        ..frame
                    }))
                });
            // A build has already stopped at every gap, so only a check asks here.
            match (!cx.fail_fast)
                .then(|| lowerer.gap(cx.ctx, &cx.names()))
                .flatten()
            {
                Some(kind) => cx.report_gap(src_op, kind),
                None => lowerer.lower(&mut cx)?,
            }
        }
    }

    Ok(jrt_func)
}

/// Whether the optimizer proved non-null the reference that the call, field access, array access
/// or `athrow` of `op` dereferences. Some of these still run a runtime call that would check it.
fn proven_nonnull(ctx: &Context, op: Ptr<Operation>) -> bool {
    macro_rules! proven {
        ($($op_type:ty: $method:ident),+) => {
            $(if let Some(op) = Operation::get_op::<$op_type>(op, ctx) {
                return op.$method(ctx);
            })+
        };
    }
    proven!(
        JavaInvokeVirtualOp: is_nonnull,
        JavaInvokeInterfaceOp: is_nonnull,
        JavaInvokeSpecialOp: receiver_proven_nonnull,
        JavaGetFieldOp: is_nonnull,
        JavaPutFieldOp: is_nonnull,
        JavaArrayLengthOp: is_nonnull,
        JavaArrayGetOp: is_nonnull,
        JavaArraySetOp: is_nonnull,
        JavaThrowOp: is_nonnull
    );
    // A receiver that is `this` or under construction is never checked.
    false
}

/// The frame chain of each op of `blocks` that has a bytecode site, interned in block order.
/// `method` is the function's own method, for ops that were not inlined.
#[allow(
    clippy::too_many_arguments,
    reason = "One function's blocks and the provenance tables its chains are read from."
)]
pub(crate) fn chains_of_ops(
    ctx: &Context,
    blocks: &[Ptr<BasicBlock>],
    method: MethodIdx,
    op_locations: &FxHashMap<Ptr<Operation>, BytecodeSite>,
    op_methods: &FxHashMap<Ptr<Operation>, MethodId>,
    callers: &FxHashMap<Ptr<Operation>, ChainId>,
    synthesized: bool,
    chains: &mut FrameChains,
) -> FxHashMap<Ptr<Operation>, ChainId> {
    let mut found = FxHashMap::default();
    for &bb in blocks {
        for op in bb.deref(ctx).iter(ctx) {
            if synthesized && !op_methods.contains_key(&op) {
                continue;
            }
            if let Some(site) = op_locations.get(&op) {
                let method = op_methods
                    .get(&op)
                    .map_or(method, |m| chains.method_index(m));
                let chain = chains.intern(Frame {
                    method,
                    line: site.line,
                    caller: callers.get(&op).copied(),
                    message: None,
                });
                found.insert(op, chain);
            }
        }
    }
    found
}

/// Checks the polls of `func` against what the rest of the compiler assumed of them, failing the
/// compile when one is missing or misplaced. Each check reads a record made before the polls
/// were placed, not the ops that survived the optimizer.
///
/// - Every poll has a frame chain.
/// - A function proved unable to switch holds no poll, because a poll may switch.
/// - Where the inliner recorded that library code enters program code (`java.program_entry`), a
///   poll stands right before the record, so every cycle through that program code polls,
///   whatever is left of the code itself.
/// - With `program_function`, a program function or an adapter a program created, in a program
///   that polls, the function begins with a poll, for the calls into it that were not inlined.
fn check_polls(
    ctx: &Context,
    func: FuncOp,
    blocks: &[Ptr<BasicBlock>],
    polls: &FxHashMap<Ptr<Operation>, ChainId>,
    chains: &FrameChains,
    op_chains: &FxHashMap<Ptr<Operation>, ChainId>,
    program_function: bool,
) {
    let name = func.get_symbol_name(ctx);
    let mut held = 0;
    for bb in blocks {
        let mut previous = None;
        for op in bb.deref(ctx).iter(ctx) {
            if Operation::is_op::<JavaPollSignalOp>(op, ctx) {
                assert!(
                    polls.contains_key(&op),
                    "a poll in `{name}` has no frame chain"
                );
                held += 1;
            } else if Operation::is_op::<JavaProgramEntryOp>(op, ctx) {
                let polled =
                    previous.is_some_and(|prev| Operation::is_op::<JavaPollSignalOp>(prev, ctx));
                assert!(
                    polled,
                    "`{name}` enters program code `{}` from the library with no poll on the way",
                    entered(chains, op_chains, op)
                );
            }
            previous = Some(op);
        }
    }
    assert!(
        held == 0 || !crate::no_switch::cannot_switch(ctx, func),
        "`{name}` is proved unable to switch, and it polls"
    );
    if program_function {
        let head = blocks[0].deref(ctx).get_head();
        assert!(
            head.is_some_and(|op| Operation::is_op::<JavaPollSignalOp>(op, ctx)),
            "`{name}` is program code, or an adapter a program created, in a program that polls, and does not begin with a poll"
        );
    }
}

/// The method a program entry enters, as `class.name`.
fn entered(
    chains: &FrameChains,
    op_chains: &FxHashMap<Ptr<Operation>, ChainId>,
    entry: Ptr<Operation>,
) -> String {
    let method = chains.method(chains.get(op_chains[&entry]).method);
    format!("{}.{}", method.class, method.name)
}

/// The most id ranges a receiver check tests inline before it calls the runtime.
pub(crate) const MAX_INLINE_RANGE_TESTS: usize = 4;

/// For each interface id, the ranges of subtype ids that hold the instantiated classes which
/// implement the interface and no other instantiated class, in id order.
pub(crate) type InterfaceClasses = FxHashMap<u32, Vec<(u32, u32)>>;

/// Lists the instantiated classes in subtype id order, so each run of consecutive implementers
/// is one range. Every object's class is instantiated, so an id in a range names an implementer.
fn implementer_classes(layout: Layouts<'_>, instantiated: &FxHashSet<String>) -> InterfaceClasses {
    let mut classes: Vec<_> = instantiated
        .iter()
        .filter_map(|name| layout.class(name))
        .filter(|class| !class.is_interface)
        .collect();
    classes.sort_unstable_by_key(|class| class.subtype_interval().0);

    let mut found = InterfaceClasses::default();
    let mut previous = None;
    for class in classes {
        let id = class.subtype_interval().0;
        for table in &class.itables {
            let ranges = found.entry(table.interface_id).or_default();
            let continues = previous.is_some_and(|p: &ClassLayout| {
                p.itables
                    .iter()
                    .any(|t| t.interface_id == table.interface_id)
            });
            match ranges.last_mut() {
                Some((_, end)) if continues => *end = id,
                _ => ranges.push((id, id)),
            }
        }
        previous = Some(class);
    }
    found
}

/// Where `lower_function` reads and records frame chains.
struct FrameSources<'a> {
    callers: &'a FxHashMap<Ptr<Operation>, ChainId>,
    /// The function has no frame of its own.
    synthesized: bool,
    /// The function is an adapter's interface method (`OpFrames::adapters`).
    adapter: bool,
    chains: &'a mut FrameChains,
    op_chains: &'a mut FxHashMap<Ptr<Operation>, ChainId>,
    null_chains: &'a mut FxHashMap<Ptr<Operation>, ChainId>,
    null_messages: &'a FxHashMap<(MethodIdx, u32), MessageId>,
    borrowed: &'a FxHashSet<Ptr<Operation>>,
    /// The frame chain of each poll, which placement gave it.
    polls: &'a FxHashMap<Ptr<Operation>, ChainId>,
}

/// The class and method of every built-in class method whose body is a Java function, keyed by
/// that function's symbol, so a trace names the method a program called.
fn helper_methods(metadata: &ProgramMetadata) -> FxHashMap<String, (String, String)> {
    metadata
        .classes
        .iter()
        .filter(|c| c.origin != ClassOrigin::User)
        .flat_map(|c| {
            c.methods
                .iter()
                .filter(|m| !m.is_runtime && !m.is_abstract && !m.symbol.is_empty())
                .map(move |m| (m.symbol.clone(), (c.name.clone(), m.name.clone())))
        })
        .collect()
}

/// Panics unless each call through a table, by compiled code or by a runtime function, finds a
/// method in the table of every instantiated class it can dispatch on, and no stand-in. The
/// same goes for each enum's `values()` when a runtime function calls them.
fn verify_table_calls(
    call_graph: &FxHashMap<String, Vec<CallTarget>>,
    metadata: &ProgramMetadata,
    layouts: Layouts<'_>,
    reach: &Reachability,
    stand_ins: &FxHashSet<String>,
) {
    // The receiver types of the calls through each slot: of a vtable for `None`, else of the
    // itable of that interface id.
    let mut calls: FxHashMap<(Option<u32>, usize), BTreeSet<&str>> = FxHashMap::default();
    let mut runtime: FxHashSet<&str> = reach
        .dispatched_natives
        .iter()
        .map(String::as_str)
        .collect();
    for target in call_graph.values().flatten() {
        match target {
            CallTarget::VTable { receiver, slot } => {
                calls.entry((None, *slot)).or_default().insert(receiver);
            }
            CallTarget::ITable {
                interface,
                interface_id,
                slot,
            } => {
                let key = (Some(*interface_id), *slot);
                calls.entry(key).or_default().insert(interface);
            }
            CallTarget::Runtime(symbol) => {
                runtime.insert(symbol);
            }
            CallTarget::ExceptionInit(init) => {
                runtime.insert(init.runtime_sym);
            }
            _ => {}
        }
    }
    for callback in brolga_rt::VIRTUAL_CALLBACKS {
        if runtime.contains(callback.caller) {
            let key = (None, callback.slot);
            calls.entry(key).or_default().insert(callback.receiver);
        }
    }

    if let Some(caller) = brolga_rt::ENUM_VALUES_CALLERS
        .iter()
        .find(|caller| runtime.contains(**caller))
    {
        for class in &metadata.classes {
            let values =
                mangle_method_symbol(&class.name, "values", &format!("()[L{};", class.name));
            assert!(
                !stand_ins.contains(&values),
                "`{caller}` reaches `{values}`"
            );
        }
    }

    for class in &reach.instantiated {
        let Some(layout) = layouts.class(class) else {
            continue;
        };
        let vtable = layout
            .vtable
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| Some(((None, slot), entry.impl_symbol.as_deref()?)));
        let itables = layout.itables.iter().flat_map(|table| {
            let id = Some(table.interface_id);
            table
                .methods
                .iter()
                .enumerate()
                .filter_map(move |(slot, entry)| Some(((id, slot), entry.as_ref()?.0.as_str())))
        });
        for (key, symbol) in vtable.chain(itables) {
            if !stand_ins.contains(symbol) && symbol != UNINSTANTIATED_DISPATCH {
                continue;
            }
            for &receiver in calls.get(&key).into_iter().flatten() {
                let array = class == "java/lang/Object" && receiver.starts_with('[');
                assert!(
                    !(array || metadata.is_subtype(class, receiver)),
                    "a call on {receiver} reaches `{symbol}` in {class}'s table"
                );
            }
        }
    }
}

/// Declares every method that a dispatch table or an enum `values()` registration names but that
/// has no compiled function, because reachability analysis removed it. Codegen gives each one an
/// entry that reports the method by name before aborting.
pub(crate) fn removed_method_entries(
    ctx: &mut Context,
    metadata: &ProgramMetadata,
    layout: &ProgramLayout,
    defined_funcs: &FxHashSet<String>,
) -> Vec<JrtRemovedMethodOp> {
    let mut referenced: BTreeSet<&str> = BTreeSet::new();
    for cls in layout.laid_out() {
        for entry in &cls.vtable {
            if let Some(sym) = entry.impl_symbol.as_deref().filter(|_| !entry.is_runtime) {
                referenced.insert(sym);
            }
        }
        // Codegen leaves a removed method's slot empty in the table of the runtime's `Class`.
        let itables = cls
            .itables
            .iter()
            .filter(|_| cls.origin != ClassOrigin::BuiltinCore);
        for itable in itables {
            for (sym, is_runtime) in itable.methods.iter().flatten() {
                if !is_runtime {
                    referenced.insert(sym);
                }
            }
        }
    }
    let enum_values: Vec<String> = layout
        .laid_out()
        .filter(|c| c.is_enum)
        .map(|c| mangle_method_symbol(&c.class_name, "values", &format!("()[L{};", c.class_name)))
        .collect();

    let methods: FxHashMap<&str, (&str, &brolga_frontend::MethodInfo)> = metadata
        .classes
        .iter()
        .flat_map(|c| {
            c.methods
                .iter()
                .map(move |m| (m.symbol.as_str(), (c.name.as_str(), m)))
        })
        .collect();
    let enum_values: Vec<&str> = enum_values
        .iter()
        .map(String::as_str)
        .filter(|sym| methods.contains_key(sym))
        .collect();
    referenced.extend(enum_values);

    // A runtime function's stand-in is named after the first method that runs the function.
    let mut natives: FxHashMap<String, String> = FxHashMap::default();
    for class in &metadata.classes {
        for m in class.methods.iter().filter(|m| m.is_runtime) {
            natives
                .entry(unused_native_symbol(&m.symbol))
                .or_insert_with(|| format!("{}.{}{}", class.name, m.name, m.descriptor));
        }
    }

    // A stub no call reaches is named after the method its entry lacks.
    let stubs: FxHashMap<&str, String> = layout
        .laid_out()
        .flat_map(|c| &c.empty_slots)
        .map(|s| {
            (
                s.symbol.as_str(),
                format!("{}.{}{}", s.class, s.name, s.descriptor),
            )
        })
        .collect();

    referenced
        .into_iter()
        .filter(|sym| !defined_funcs.contains(*sym))
        .map(|sym| {
            let name = stubs.get(sym).or_else(|| natives.get(sym)).cloned();
            let name = name.unwrap_or_else(|| {
                let (class, method) = methods[sym];
                format!("{class}.{}{}", method.name, method.descriptor)
            });
            JrtRemovedMethodOp::new(ctx, sym, name)
        })
        .collect()
}

/// Returns true if `owner` has at least one runtime intrinsic in `INTRINSICS` that lowering
/// supports without requiring a class file.
fn is_intrinsic_runtime_owner(owner: &str) -> bool {
    INTRINSICS.iter().any(|entry| {
        entry.owner == Some(owner) && matches!(entry.target, IntrinsicTarget::Runtime(_))
    })
}

/// Returns the first missing class or interface name in `owner`'s hierarchy that is neither in
/// `metadata` nor backed by a runtime intrinsic, or `None` if all classes in the chain exist.
pub(super) fn find_missing_class(
    metadata: &ProgramMetadata,
    owner: &str,
    check_interfaces: bool,
) -> Option<String> {
    if owner.starts_with('[') || is_intrinsic_runtime_owner(owner) {
        return None;
    }
    let mut cur = Some(owner);
    let mut visited_ifaces: FxHashSet<&str> = FxHashSet::default();
    let mut iface_stack: Vec<&str> = Vec::new();
    while let Some(name) = cur {
        let Some(info) = metadata.get(name) else {
            return Some(name.to_owned());
        };
        if check_interfaces {
            for iface in &info.interfaces {
                iface_stack.push(iface.as_str());
            }
            while let Some(iface_name) = iface_stack.pop() {
                if !visited_ifaces.insert(iface_name) {
                    continue;
                }
                let Some(iface_info) = metadata.get(iface_name) else {
                    return Some(iface_name.to_owned());
                };
                for super_iface in &iface_info.interfaces {
                    iface_stack.push(super_iface.as_str());
                }
            }
        }
        cur = info.super_name.as_deref();
    }
    None
}

/// The instance field that `owner`'s reference to `name` resolves to.
fn instance_field<'a>(
    metadata: &'a ProgramMetadata,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Result<ResolvedField<'a>, FindingKind> {
    metadata
        .resolve_field(owner, name, descriptor)
        .filter(|r| !r.is_static)
        .ok_or_else(|| FindingKind::UnresolvedField {
            owner: owner.to_owned(),
            name: name.to_owned(),
            descriptor: descriptor.to_owned(),
            is_static: false,
            missing_class: find_missing_class(metadata, owner, false),
        })
}

fn resolve_field_layout(
    metadata: &ProgramMetadata,
    layout: Layouts<'_>,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Result<crate::layout::FieldLayout, FindingKind> {
    let resolved = instance_field(metadata, owner, name, descriptor)?;
    let declarer = &resolved.declarer.name;
    let class_layout = layout
        .class(owner)
        .unwrap_or_else(|| panic!("missing layout for resolved class: {owner}"));
    let field_layout = class_layout
        .fields
        .get(&(declarer.clone(), name.to_owned(), descriptor.to_owned()))
        .copied()
        .unwrap_or_else(|| {
            panic!("field {declarer}.{name}:{descriptor} missing from layout of {owner}")
        });
    Ok(field_layout)
}

/// Resolves a `getstatic` or `putstatic` reference to the global of the declaring class, so a
/// static read through a subclass or implementing class names the same storage.
/// The private static method of `System` that prints an exception that escaped `main` or a
/// class initializer. Reachability keeps it, and the C-ABI `main` calls it.
pub(crate) const UNCAUGHT_HANDLER: &str = "__jrtUncaught";

pub(crate) use brolga_rt::runtime_writes::SYSTEM_STREAM_FIELDS;

/// Passes the addresses of `System.in`, `System.out` and `System.err` to the runtime, which
/// stores into them for `setIn`, `setOut` and `setErr`. A program without `System` has none.
fn register_system_streams(
    ctx: &mut Context,
    metadata: &ProgramMetadata,
    defined_globals: &FxHashSet<String>,
    bb: Ptr<BasicBlock>,
) {
    if metadata.get(CLS_SYSTEM).is_none() {
        return;
    }
    let mut addrs = Vec::new();
    for (name, descriptor) in SYSTEM_STREAM_FIELDS {
        let sym =
            resolve_static_field_global(metadata, defined_globals, CLS_SYSTEM, name, descriptor)
                .unwrap_or_else(|_| panic!("the class library's System declares {name}"));
        let addr = JrtGlobalAddrOp::new(ctx, sym);
        addr.get_operation().insert_at_back(bb, ctx);
        addrs.push(addr.get_result(ctx));
    }
    let init = JrtCallRuntimeOp::new(ctx, "jrt_init_system_streams", addrs, None);
    init.get_operation().insert_at_back(bb, ctx);
}

fn resolve_static_field_global(
    metadata: &ProgramMetadata,
    defined_globals: &FxHashSet<String>,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Result<String, FindingKind> {
    metadata
        .resolve_field(owner, name, descriptor)
        .filter(|r| r.is_static)
        .map(|r| r.static_symbol())
        .filter(|sym| defined_globals.contains(sym))
        .ok_or_else(|| FindingKind::UnresolvedField {
            owner: owner.to_owned(),
            name: name.to_owned(),
            descriptor: descriptor.to_owned(),
            is_static: true,
            missing_class: find_missing_class(metadata, owner, false),
        })
}

fn lower_type(ctx: &Context, ty: TypeHandle) -> TypeHandle {
    if ty.deref(ctx).is::<JavaRefType>() {
        JrtPtrType::get(ctx).into()
    } else {
        ty
    }
}

fn first_result_type(ctx: &Context, op: Ptr<Operation>) -> Option<TypeHandle> {
    let op_ref = op.deref(ctx);
    if op_ref.get_num_results() > 0 {
        Some(op_ref.get_result(0).get_type(ctx))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum IntrinsicCallKind {
    Static,
    Special,
    Virtual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntrinsicTarget {
    /// Direct C-ABI runtime call receiving all call operands as-is.
    Runtime(&'static str),
    /// A load of the running task's `Thread`, `JRT_CURRENT_THREAD`, with no call.
    CurrentThread,
}

struct IntrinsicEntry {
    call_kind: IntrinsicCallKind,
    /// `None` matches any receiver class (e.g., `Object.getClass()`).
    owner: Option<&'static str>,
    name: &'static str,
    descriptor: &'static str,
    target: IntrinsicTarget,
}

pub(super) enum ResolvedIntrinsic {
    Runtime(&'static str),
    CurrentThread,
}

const CLS_OBJECT: &str = "java/lang/Object";
const CLS_STRING: &str = "java/lang/String";
const CLS_CLASS: &str = "java/lang/Class";
const THREAD_SLOT: &str = "brolga/internal/ThreadSlot";
const CLS_CHARACTER: &str = "java/lang/Character";
const CLS_UNICODE_BLOCK: &str = "java/lang/Character$UnicodeBlock";
const CLS_RUNTIME: &str = "java/lang/Runtime";
pub(crate) const CLS_REFERENCE: &str = "java/lang/ref/Reference";

/// The runtime functions that take a table after their Java arguments, and the symbol of each.
/// Naming the table where the call is keeps it, and the code it points to, out of every program
/// that does not make the call.
pub(crate) const RUNTIME_TABLE_ARGUMENTS: &[(&str, &str)] = &[
    ("jrt_reference_init", "JRT_REFERENCE_PATHS"),
    ("jrt_reflect_new_array", ARRAY_RECORDS_SYMBOL),
];

/// The table of the program's array records, which codegen emits.
pub(crate) const ARRAY_RECORDS_SYMBOL: &str = "jrt_array_records";
const REGEX_PROPERTIES: &str = "java/util/regex/RegexProperties";
const REGEX_PARSER: &str = "java/util/regex/RegexParser";
pub(crate) const CLS_SYSTEM: &str = "java/lang/System";
const CLS_JRT_SB: &str = "__jrt/StringBuilder";

/// Owner of the socket natives in `net.rs`, and of no other member.
const NATIVE_SOCKETS: &str = "brolga/internal/NativeSockets";
const NATIVE_NAMES: &str = "brolga/internal/NativeNames";

/// Owner of the file system natives in `fs.rs`.
const NATIVE_FILES: &str = "brolga/internal/NativeFiles";
/// The runtime function that names the encoding of file names, the environment and the host's
/// properties. A build is for the system it runs on.
const NAME_ENCODING: &str = if cfg!(target_os = "macos") {
    "jrt_name_encoding"
} else {
    "jrt_locale_encoding"
};
const LOCALE_SUPPORT: &str = "brolga/internal/LocaleSupport";
const CLASSES: &str = brolga_frontend::CLASS_NAMES_HELPER;

/// Owner of the terminal natives in `console.rs`.
const CONSOLE: &str = "java/io/Console";

/// Owner of the embedded-resource natives in `resources.rs`.
const RESOURCES: &str = "brolga/internal/Resources";
/// Owner of the signature natives in `signatures.rs` of the runtime.
const SIGNATURES: &str = brolga_frontend::SIGNATURES_HELPER;

/// The runtime function that keeps stack for C. `main` calls it in a program that calls C, which
/// is how code generation knows one.
pub(crate) const ARM_C_STACK: &str = "jrt_arm_native_stack";

/// Owner of the shared library natives in `native_libraries.rs`.
const NATIVE_LIBRARIES: &str = "brolga/internal/NativeLibraries";

/// Owner of the zone table natives in `zone_table.rs`.
const ZONE_TABLE: &str = "brolga/internal/ZoneTable";

/// Owner of the stack trace natives in `stack_trace.rs`.
const THROWABLES: &str = "brolga/internal/Throwables";

/// Owner of the walk natives in `stack_trace.rs`.
const STACK_WALKER: &str = "java/lang/StackWalker";

/// Owner of the natives that find a log record's source in `stack_trace.rs`.
const PLATFORM_LOGGER: &str = "brolga/internal/PlatformLogger";

/// The interface whose implementors a log record's source skips.
const SYSTEM_LOGGER: &str = "java/lang/System$Logger";

const fn static_rt(
    owner: &'static str,
    name: &'static str,
    descriptor: &'static str,
    symbol: &'static str,
) -> IntrinsicEntry {
    IntrinsicEntry {
        call_kind: IntrinsicCallKind::Static,
        owner: Some(owner),
        name,
        descriptor,
        target: IntrinsicTarget::Runtime(symbol),
    }
}

const fn special_rt(
    owner: &'static str,
    name: &'static str,
    descriptor: &'static str,
    symbol: &'static str,
) -> IntrinsicEntry {
    IntrinsicEntry {
        call_kind: IntrinsicCallKind::Special,
        owner: Some(owner),
        name,
        descriptor,
        target: IntrinsicTarget::Runtime(symbol),
    }
}

const fn virtual_rt(
    owner: Option<&'static str>,
    name: &'static str,
    descriptor: &'static str,
    symbol: &'static str,
) -> IntrinsicEntry {
    IntrinsicEntry {
        call_kind: IntrinsicCallKind::Virtual,
        owner,
        name,
        descriptor,
        target: IntrinsicTarget::Runtime(symbol),
    }
}

const INTRINSICS: &[IntrinsicEntry] = &[
    // Static runtime intrinsics
    static_rt(CLS_SYSTEM, "exit", "(I)V", "jrt_exit"),
    static_rt(CLS_SYSTEM, "gc", "()V", "jrt_gc_collect"),
    static_rt(NATIVE_MEMORY, "allocate", "(JZ)J", "jrt_native_allocate"),
    static_rt(NATIVE_MEMORY, "free", "(J)V", "jrt_native_free"),
    static_rt(NATIVE_MEMORY, "copy", "(JJJI)V", "jrt_native_copy"),
    static_rt(
        NATIVE_MEMORY,
        "copyFromArray",
        "(Ljava/lang/Object;IJIZ)V",
        "jrt_native_copy_from_array",
    ),
    static_rt(
        NATIVE_MEMORY,
        "copyToArray",
        "(JLjava/lang/Object;IIZ)V",
        "jrt_native_copy_to_array",
    ),
    static_rt(
        NATIVE_MEMORY,
        "primitiveElement",
        "(Ljava/lang/Object;)I",
        "jrt_native_primitive_element",
    ),
    static_rt(
        NATIVE_MEMORY,
        "arrayLength",
        "(Ljava/lang/Object;)I",
        "jrt_native_array_length",
    ),
    static_rt(NATIVE_MEMORY, "fill", "(JJB)V", "jrt_native_fill"),
    static_rt(NATIVE_MEMORY, "mismatch", "(JJJ)J", "jrt_native_mismatch"),
    static_rt(NATIVE_LIBRARIES, "open", "([B)J", "jrt_library_open"),
    static_rt(NATIVE_LIBRARIES, "close", "(J)V", "jrt_library_close"),
    static_rt(NATIVE_LIBRARIES, "find", "(J[B)J", "jrt_library_find"),
    static_rt(
        NATIVE_LIBRARIES,
        "findStandard",
        "([B)J",
        "jrt_library_find_standard",
    ),
    static_rt(
        NATIVE_LIBRARIES,
        "lastError",
        "([B)I",
        "jrt_library_last_error",
    ),
    static_rt(
        NATIVE_LIBRARIES,
        "canonical",
        "([B[B)I",
        "jrt_library_canonical",
    ),
    static_rt(
        NATIVE_LIBRARIES,
        "searchPath",
        "([B)I",
        "jrt_library_search_path",
    ),
    static_rt(NATIVE_LIBRARIES, "dylib", "()Z", "jrt_library_dylib"),
    static_rt(
        CLS_REFERENCE,
        "attach",
        "(Ljava/lang/ref/Reference;Ljava/lang/Object;)V",
        "jrt_reference_init",
    ),
    static_rt(
        CLS_REFERENCE,
        "load",
        "(Ljava/lang/ref/Reference;)Ljava/lang/Object;",
        "jrt_reference_get",
    ),
    static_rt(
        CLS_REFERENCE,
        "holds",
        "(Ljava/lang/ref/Reference;Ljava/lang/Object;)Z",
        "jrt_reference_refers_to",
    ),
    static_rt(
        CLS_REFERENCE,
        "erase",
        "(Ljava/lang/ref/Reference;)V",
        "jrt_reference_clear",
    ),
    static_rt(
        CLS_REFERENCE,
        "fence",
        "(Ljava/lang/Object;)V",
        "jrt_reachability_fence",
    ),
    static_rt(
        "java/lang/ref/ReferenceQueue",
        "takeCleared",
        "()Ljava/lang/ref/Reference;",
        "jrt_reference_take_pending",
    ),
    static_rt(CLS_RUNTIME, "heapMax", "()J", "jrt_max_memory"),
    static_rt(CLS_RUNTIME, "heapTotal", "()J", "jrt_total_memory"),
    static_rt(CLS_RUNTIME, "heapFree", "()J", "jrt_free_memory"),
    static_rt(CLS_RUNTIME, "processors", "()I", "jrt_available_processors"),
    static_rt(
        "brolga/internal/foreign/Upcalls",
        "open0",
        "(Ljava/lang/Object;Ljava/lang/String;)J",
        "jrt_upcall_open",
    ),
    static_rt(
        "brolga/internal/foreign/Upcalls",
        "close",
        "(J)V",
        "jrt_upcall_close",
    ),
    static_rt(shutdown::HOOKS_CLASS, "halt", "(I)V", "jrt_halt"),
    static_rt(
        shutdown::HOOKS_CLASS,
        "setCount",
        "(I)V",
        "jrt_set_shutdown_hook_count",
    ),
    static_rt(shutdown::HOOKS_CLASS, "begun", "()Z", "jrt_shutdown_begun"),
    static_rt(
        shutdown::HOOKS_CLASS,
        "mainReturned",
        "()Z",
        "jrt_shutdown_main_returned",
    ),
    static_rt(CLS_SYSTEM, "nanoTime", "()J", "jrt_nano_time"),
    static_rt(
        CLS_SYSTEM,
        "setIn",
        "(Ljava/io/InputStream;)V",
        "jrt_system_set_in",
    ),
    static_rt(
        CLS_SYSTEM,
        "setOut",
        "(Ljava/io/PrintStream;)V",
        "jrt_system_set_out",
    ),
    static_rt(
        CLS_SYSTEM,
        "setErr",
        "(Ljava/io/PrintStream;)V",
        "jrt_system_set_err",
    ),
    static_rt(CLS_SYSTEM, "writeBytes", "(I[BII)I", "jrt_fd_write"),
    static_rt(
        CLS_SYSTEM,
        "handlerFailed",
        "(Ljava/lang/Throwable;Ljava/lang/String;)V",
        "jrt_uncaught_handler_failed",
    ),
    static_rt(CLS_SYSTEM, "readBytes", "(I[BII)I", "jrt_fd_read"),
    static_rt(CLS_SYSTEM, "localeEncoding", "()I", "jrt_locale_encoding"),
    static_rt(CLS_SYSTEM, "hostEncoding", "()I", NAME_ENCODING),
    static_rt(
        CLS_SYSTEM,
        "environmentBlock",
        "([B)I",
        "jrt_system_environment",
    ),
    static_rt(
        CLS_SYSTEM,
        "hostPropertiesBlock",
        "([B)I",
        "jrt_system_host_properties",
    ),
    static_rt(
        LOCALE_SUPPORT,
        "caseLanguage",
        "(Ljava/lang/String;)V",
        "jrt_set_default_case_language",
    ),
    static_rt(
        LOCALE_SUPPORT,
        "defaultLocales",
        "([B)I",
        "jrt_default_locales",
    ),
    static_rt(
        CLASSES,
        "nameOfClassOf",
        "(Ljava/lang/Object;)Ljava/lang/String;",
        "jrt_object_simple_name",
    ),
    static_rt(
        CLASSES,
        "declaredSimpleName",
        "(Ljava/lang/Class;)Ljava/lang/String;",
        "jrt_class_declared_simple_name",
    ),
    static_rt(
        CLASSES,
        "declaredCanonicalName",
        "(Ljava/lang/Class;)Ljava/lang/String;",
        "jrt_class_declared_canonical_name",
    ),
    static_rt(
        CLASSES,
        "nesting",
        "(Ljava/lang/Class;)I",
        "jrt_class_nesting",
    ),
    static_rt(
        CLASSES,
        "outerFault",
        "(Ljava/lang/Class;Z)I",
        "jrt_class_outer_fault",
    ),
    static_rt(
        CLASSES,
        "outerFaultText",
        "(Ljava/lang/Class;Z)Ljava/lang/String;",
        "jrt_class_outer_fault_text",
    ),
    static_rt(
        CLASSES,
        "enclosing",
        "(Ljava/lang/Class;)Ljava/lang/Class;",
        "jrt_class_enclosing",
    ),
    static_rt(
        CLASSES,
        "interfaceCount",
        "(Ljava/lang/Class;)I",
        "jrt_class_interface_count",
    ),
    static_rt(
        CLASSES,
        "interfaceAt",
        "(Ljava/lang/Class;I)Ljava/lang/Class;",
        "jrt_class_interface",
    ),
    static_rt(
        "java/lang/reflect/Array",
        "newArray",
        "(Ljava/lang/Class;I)Ljava/lang/Object;",
        "jrt_reflect_new_array",
    ),
    static_rt(NATIVE_SOCKETS, "open", "(Z)J", "jrt_net_open"),
    static_rt(NATIVE_SOCKETS, "urgent", "(J[BZ)I", "jrt_net_urgent"),
    static_rt(NATIVE_SOCKETS, "shutdown", "(JZ)I", "jrt_net_shutdown"),
    static_rt(
        "brolga/internal/NativeInterfaces",
        "scope",
        "([BI)I",
        "jrt_interface_scope",
    ),
    static_rt(NATIVE_NAMES, "lookup", "([BZ)I", "jrt_names_lookup"),
    static_rt(NATIVE_NAMES, "reverse", "([BI)I", "jrt_names_reverse"),
    static_rt(NATIVE_NAMES, "answer", "([B)V", "jrt_names_answer"),
    static_rt(NATIVE_NAMES, "hostName", "([B)I", "jrt_names_host"),
    static_rt(NATIVE_NAMES, "errorText", "(I[B)I", "jrt_names_error"),
    static_rt(NATIVE_SOCKETS, "bind", "(J[BII)I", "jrt_net_bind"),
    static_rt(NATIVE_SOCKETS, "listen", "(JI)I", "jrt_net_listen"),
    static_rt(NATIVE_SOCKETS, "accept", "(JIZ[B[I)J", "jrt_net_accept"),
    static_rt(NATIVE_SOCKETS, "connect", "(J[BIIIZ)I", "jrt_net_connect"),
    static_rt(NATIVE_SOCKETS, "read", "(J[BIIIZ)I", "jrt_net_read"),
    static_rt(NATIVE_SOCKETS, "write", "(J[BIIZ)I", "jrt_net_write"),
    static_rt(NATIVE_SOCKETS, "available", "(J)I", "jrt_net_available"),
    static_rt(NATIVE_SOCKETS, "close", "(J)I", "jrt_net_close"),
    static_rt(NATIVE_SOCKETS, "name", "(JZ[B[I)I", "jrt_net_name"),
    static_rt(NATIVE_SOCKETS, "setOption", "(JII)I", "jrt_net_set_option"),
    static_rt(NATIVE_SOCKETS, "getOption", "(JI)J", "jrt_net_get_option"),
    static_rt(NATIVE_FILES, "open", "([BI)I", "jrt_fs_open"),
    static_rt(NATIVE_FILES, "read", "(I[BII)I", "jrt_fs_read"),
    static_rt(NATIVE_FILES, "write", "(I[BII)I", "jrt_fs_write"),
    static_rt(NATIVE_FILES, "close", "(I)I", "jrt_fs_close"),
    static_rt(NATIVE_FILES, "seek", "(IJI)J", "jrt_fs_seek"),
    static_rt(NATIVE_FILES, "waiting", "(I)I", "jrt_fd_available"),
    static_rt(NATIVE_FILES, "stat", "([BI[J)I", "jrt_fs_stat"),
    static_rt(NATIVE_FILES, "fstat", "(I[J)I", "jrt_fs_fstat"),
    static_rt(NATIVE_FILES, "usableSpace", "([B)J", "jrt_fs_usable_space"),
    static_rt(NATIVE_FILES, "store", "([B[B)I", "jrt_fs_store"),
    static_rt(
        NATIVE_FILES,
        "storedNames",
        "([B[B)I",
        "jrt_fs_stored_names",
    ),
    static_rt(NATIVE_FILES, "access", "([BI)I", "jrt_fs_access"),
    static_rt(NATIVE_FILES, "mkdir", "([B)I", "jrt_fs_mkdir"),
    static_rt(NATIVE_FILES, "remove", "([BI)I", "jrt_fs_remove"),
    static_rt(
        NATIVE_FILES,
        "registerDelete",
        "([B)V",
        "jrt_fs_register_delete",
    ),
    static_rt(NATIVE_FILES, "list", "([B[B)I", "jrt_fs_list"),
    static_rt(NATIVE_FILES, "countHeld", "([BI)I", "jrt_fs_count_held"),
    static_rt(
        NATIVE_FILES,
        "openDirectory",
        "([B)J",
        "jrt_fs_open_directory",
    ),
    static_rt(
        NATIVE_FILES,
        "nextDirectory",
        "(J[B)I",
        "jrt_fs_next_directory",
    ),
    static_rt(
        NATIVE_FILES,
        "closeDirectory",
        "(J)V",
        "jrt_fs_close_directory",
    ),
    static_rt(
        NATIVE_FILES,
        "openDirectoryAt",
        "(J[BI)J",
        "jrt_fs_open_directory_at",
    ),
    static_rt(NATIVE_FILES, "removeAt", "(J[BI)I", "jrt_fs_remove_at"),
    static_rt(NATIVE_FILES, "moveAt", "(J[BJ[B)I", "jrt_fs_move_at"),
    static_rt(
        NATIVE_FILES,
        "attributesAt",
        "(J[BI[J)I",
        "jrt_fs_attributes_at",
    ),
    static_rt(NATIVE_FILES, "chmodAt", "(J[BII)I", "jrt_fs_chmod_at"),
    static_rt(NATIVE_FILES, "chownAt", "(J[BIII)I", "jrt_fs_chown_at"),
    static_rt(
        NATIVE_FILES,
        "setTimesAt",
        "(J[BI[J)I",
        "jrt_fs_set_times_at",
    ),
    static_rt(NATIVE_FILES, "readlink", "([B[B)I", "jrt_fs_readlink"),
    static_rt(NATIVE_FILES, "realpath", "([B[B)I", "jrt_fs_realpath"),
    static_rt(NATIVE_FILES, "truncate", "(IJ)I", "jrt_fs_truncate"),
    static_rt(NATIVE_FILES, "strerror", "(I[B)I", "jrt_fs_strerror"),
    static_rt(NATIVE_FILES, "attributes", "([BI[J)I", "jrt_fs_attributes"),
    static_rt(NATIVE_FILES, "rename", "([B[BI)I", "jrt_fs_rename"),
    static_rt(NATIVE_FILES, "create", "([BI)I", "jrt_fs_create"),
    static_rt(NATIVE_FILES, "mkdirWithMode", "([BI)I", "jrt_fs_mkdir_mode"),
    static_rt(NATIVE_FILES, "symlink", "([B[B)I", "jrt_fs_symlink"),
    static_rt(NATIVE_FILES, "chmod", "([BII)I", "jrt_fs_chmod"),
    static_rt(NATIVE_FILES, "chown", "([BIII)I", "jrt_fs_chown"),
    static_rt(NATIVE_FILES, "setTimes", "([BI[J)I", "jrt_fs_set_times"),
    static_rt(NATIVE_FILES, "link", "([B[B)I", "jrt_fs_link"),
    static_rt(
        NATIVE_FILES,
        "principalName",
        "(II[B)I",
        "jrt_fs_principal_name",
    ),
    static_rt(
        NATIVE_FILES,
        "copyMetadata",
        "(II[JII)I",
        "jrt_fs_copy_metadata",
    ),
    static_rt(NATIVE_FILES, "lockFile", "(II)V", "jrt_fs_lock_file"),
    static_rt(
        NATIVE_FILES,
        "copyQuarantine",
        "(II)V",
        "jrt_fs_copy_quarantine",
    ),
    static_rt(
        NATIVE_FILES,
        "cloneNamesBoth",
        "([BJ)I",
        "jrt_fs_clone_names_both",
    ),
    static_rt(
        NATIVE_FILES,
        "createPrivate",
        "(I[BII[J)I",
        "jrt_fs_create_private",
    ),
    static_rt(
        NATIVE_FILES,
        "copyLinkOwner",
        "(I[B[J)I",
        "jrt_fs_copy_link_owner",
    ),
    static_rt(NATIVE_FILES, "randomBytes", "([B)V", "jrt_random_bytes"),
    static_rt(CONSOLE, "isTerminal0", "()I", "jrt_console_is_terminal"),
    static_rt(CONSOLE, "echoOff", "()I", "jrt_console_echo_off"),
    static_rt(CONSOLE, "echoRestore", "()V", "jrt_console_echo_restore"),
    static_rt(NATIVE_FILES, "localeEncoding", "()I", NAME_ENCODING),
    static_rt(RESOURCES, "find", "([B)I", "jrt_resource_find"),
    static_rt(
        SIGNATURES,
        "record",
        "(Ljava/lang/Class;)I",
        "jrt_signature_record",
    ),
    static_rt(SIGNATURES, "byteAt", "(I)I", "jrt_signature_byte"),
    static_rt(
        SIGNATURES,
        "classAt",
        "(I)Ljava/lang/Class;",
        "jrt_signature_class",
    ),
    static_rt(RESOURCES, "size", "(I)I", "jrt_resource_size"),
    static_rt(RESOURCES, "copy", "(I[B)V", "jrt_resource_copy"),
    static_rt(ZONE_TABLE, "size", "()I", "jrt_zone_table_size"),
    static_rt(ZONE_TABLE, "copy", "([B)V", "jrt_zone_table_copy"),
    static_rt(
        PLATFORM_LOGGER,
        "sourceFrame",
        "()J",
        "jrt_log_source_frame",
    ),
    static_rt(
        PLATFORM_LOGGER,
        "frameClass",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_class",
    ),
    static_rt(
        PLATFORM_LOGGER,
        "frameMethod",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_method",
    ),
    static_rt(STACK_WALKER, "open", "([J)Z", "jrt_stack_walk_open"),
    static_rt(STACK_WALKER, "next", "([J)I", "jrt_stack_walk_next"),
    static_rt(STACK_WALKER, "callerFrame", "()J", "jrt_stack_walk_caller"),
    static_rt(
        STACK_WALKER,
        "frameClassObject",
        "(J)Ljava/lang/Class;",
        "jrt_stack_walk_class",
    ),
    static_rt(
        STACK_WALKER,
        "frameDescriptor",
        "(J)Ljava/lang/String;",
        "jrt_stack_walk_descriptor",
    ),
    static_rt(
        STACK_WALKER,
        "frameClass",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_class",
    ),
    static_rt(
        STACK_WALKER,
        "frameMethod",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_method",
    ),
    static_rt(
        STACK_WALKER,
        "frameFile",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_file",
    ),
    static_rt(
        STACK_WALKER,
        "frameLine",
        "(J)I",
        "jrt_stack_trace_frame_line",
    ),
    static_rt(
        STACK_WALKER,
        "frameIsLibrary",
        "(J)Z",
        "jrt_stack_trace_frame_is_library",
    ),
    static_rt(
        THROWABLES,
        "frames",
        "(Ljava/lang/Throwable;)[J",
        "jrt_stack_trace_frames",
    ),
    static_rt(
        THROWABLES,
        "frameClass",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_class",
    ),
    static_rt(
        THROWABLES,
        "frameMethod",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_method",
    ),
    static_rt(
        THROWABLES,
        "frameFile",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_file",
    ),
    static_rt(
        THROWABLES,
        "frameLine",
        "(J)I",
        "jrt_stack_trace_frame_line",
    ),
    static_rt(
        THROWABLES,
        "frameIsLibrary",
        "(J)Z",
        "jrt_stack_trace_frame_is_library",
    ),
    static_rt(
        THROWABLES,
        "assignedTrace",
        "(Ljava/lang/Throwable;)[Ljava/lang/StackTraceElement;",
        "jrt_stack_trace_assigned",
    ),
    static_rt(
        THROWABLES,
        "assignTrace",
        "(Ljava/lang/Throwable;[Ljava/lang/StackTraceElement;)V",
        "jrt_stack_trace_assign",
    ),
    static_rt(
        THROWABLES,
        "writable",
        "(Ljava/lang/Throwable;)Z",
        "jrt_stack_trace_writable",
    ),
    static_rt(
        THROWABLES,
        "frameText",
        "(J)Ljava/lang/String;",
        "jrt_stack_trace_frame_text",
    ),
    static_rt(
        THROWABLES,
        "sameFrame",
        "(JJ)Z",
        "jrt_stack_trace_same_frame",
    ),
    static_rt(
        THROWABLES,
        "detailMessage",
        "(Ljava/lang/Throwable;)Ljava/lang/String;",
        "jrt_throwable_get_message",
    ),
    static_rt(
        THROWABLES,
        "shareTrace",
        "(Ljava/lang/Throwable;Ljava/lang/Throwable;)V",
        "jrt_stack_trace_share",
    ),
    static_rt(
        "brolga/internal/LogZone",
        "utcOffset",
        "(J)I",
        "jrt_local_utc_offset",
    ),
    static_rt(
        "java/util/DefaultZone",
        "utcOffset",
        "(J)I",
        "jrt_local_utc_offset",
    ),
    static_rt(
        "java/nio/file/CommonContentTypes",
        "onMacOS",
        "()I",
        "jrt_on_macos",
    ),
    static_rt("java/util/DefaultZone", "onMacOS", "()I", "jrt_on_macos"),
    static_rt("java/util/UUID", "randomBytes", "([B)V", "jrt_random_bytes"),
    static_rt(
        "java/security/SecureRandom",
        "randomBytes",
        "([B)V",
        "jrt_random_bytes",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "start",
        "(Ljava/lang/Thread;ZZ)J",
        "jrt_thread_start",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "startHook",
        "(Ljava/lang/Thread;ZZ)J",
        "jrt_hook_start",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "current",
        "()J",
        "jrt_task_current",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "liveThreadSlots",
        "()J",
        "jrt_live_thread_slots",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "liveThreadSlot",
        "(J)Ljava/lang/Thread;",
        "jrt_live_thread_slot",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "yieldNow",
        "()V",
        "jrt_task_yield",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "awaitQueue",
        "(Ljava/lang/Object;J)I",
        "jrt_reference_queue_wait",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "queueFilled",
        "(Ljava/lang/Object;)V",
        "jrt_reference_queue_filled",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "sleep",
        "(J)I",
        "jrt_task_sleep",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "join",
        "(JJ)I",
        "jrt_task_join",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "park",
        "(J)V",
        "jrt_task_park",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "unpark",
        "(J)V",
        "jrt_task_unpark",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "interrupt",
        "(J)V",
        "jrt_task_interrupt",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "isInterrupted",
        "(J)Z",
        "jrt_task_is_interrupted",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "takeInterrupt",
        "()Z",
        "jrt_task_take_interrupt",
    ),
    static_rt(
        crate::tasks::SCHEDULER_CLASS,
        "state",
        "(J)I",
        "jrt_task_state",
    ),
    IntrinsicEntry {
        call_kind: IntrinsicCallKind::Static,
        owner: Some(THREAD_SLOT),
        name: "get",
        descriptor: "()Ljava/lang/Thread;",
        target: IntrinsicTarget::CurrentThread,
    },
    static_rt(
        THREAD_SLOT,
        "set",
        "(Ljava/lang/Thread;)V",
        "jrt_set_current_thread",
    ),
    static_rt(
        crate::tasks::MONITORS_CLASS,
        "wait0",
        "(Ljava/lang/Object;J)I",
        "jrt_object_wait",
    ),
    static_rt(
        crate::tasks::MONITORS_CLASS,
        "join0",
        "(Ljava/lang/Object;J)I",
        "jrt_thread_join_wait",
    ),
    static_rt(
        crate::tasks::MONITORS_CLASS,
        "notify0",
        "(Ljava/lang/Object;)I",
        "jrt_object_notify",
    ),
    static_rt(
        crate::tasks::MONITORS_CLASS,
        "notifyAll0",
        "(Ljava/lang/Object;)I",
        "jrt_object_notify_all",
    ),
    static_rt(
        crate::tasks::MONITORS_CLASS,
        "holdsLock0",
        "(Ljava/lang/Object;)I",
        "jrt_holds_lock",
    ),
    static_rt(
        crate::tasks::TEST_HOOKS_CLASS,
        "yieldThenFill0",
        "([II)I",
        "jrt_task_yield_then_fill",
    ),
    static_rt(
        "java/lang/Math$RandomState",
        "randomBytes",
        "([B)V",
        "jrt_random_bytes",
    ),
    static_rt("java/lang/Thread", "pause", "(JI)V", "jrt_sleep"),
    static_rt(
        CLS_SYSTEM,
        "arraycopy",
        "(Ljava/lang/Object;ILjava/lang/Object;II)V",
        "jrt_system_arraycopy",
    ),
    static_rt(
        CLS_SYSTEM,
        "currentTimeMillis",
        "()J",
        "jrt_current_time_millis",
    ),
    static_rt(
        CLS_SYSTEM,
        "identityHashCode",
        "(Ljava/lang/Object;)I",
        "jrt_object_hash_code",
    ),
    static_rt(CLS_CHARACTER, "getType", "(I)I", "jrt_char_type"),
    static_rt(REGEX_PROPERTIES, "scriptOf", "(I)I", "jrt_char_script"),
    static_rt(REGEX_PROPERTIES, "blockOf", "(I)I", "jrt_char_block"),
    static_rt(CLS_UNICODE_BLOCK, "blockOf", "(I)I", "jrt_char_block"),
    static_rt(REGEX_PARSER, "decomposes", "(I)Z", "jrt_char_decomposes"),
    static_rt(
        REGEX_PROPERTIES,
        "scriptNamed",
        "(Ljava/lang/String;)I",
        "jrt_unicode_script_named",
    ),
    static_rt(
        REGEX_PROPERTIES,
        "blockNamed",
        "(Ljava/lang/String;)I",
        "jrt_unicode_block_named",
    ),
    static_rt(
        CLS_UNICODE_BLOCK,
        "blockNamed",
        "(Ljava/lang/String;)I",
        "jrt_unicode_block_named",
    ),
    static_rt(
        CLS_CHARACTER,
        "getDirectionality",
        "(I)B",
        "jrt_char_directionality",
    ),
    static_rt(
        CLS_CHARACTER,
        "getNumericValue",
        "(I)I",
        "jrt_char_numeric_value",
    ),
    static_rt(
        CLS_CHARACTER,
        "toLowerCase",
        "(I)I",
        "jrt_char_to_lower_case",
    ),
    static_rt(
        CLS_CHARACTER,
        "toUpperCase",
        "(I)I",
        "jrt_char_to_upper_case",
    ),
    static_rt(
        CLS_CHARACTER,
        "toTitleCase",
        "(I)I",
        "jrt_char_to_title_case",
    ),
    static_rt(CLS_CHARACTER, "isMirrored", "(I)Z", "jrt_char_is_mirrored"),
    static_rt(
        CLS_CHARACTER,
        "isUnicodeUpperCase",
        "(I)Z",
        "jrt_char_is_upper_case",
    ),
    static_rt(
        CLS_CHARACTER,
        "isUnicodeLowerCase",
        "(I)Z",
        "jrt_char_is_lower_case",
    ),
    static_rt(
        CLS_CHARACTER,
        "isAlphabetic",
        "(I)Z",
        "jrt_char_is_alphabetic",
    ),
    static_rt(
        CLS_CHARACTER,
        "isIdeographic",
        "(I)Z",
        "jrt_char_is_ideographic",
    ),
    static_rt(
        CLS_CHARACTER,
        "isOtherIdStart",
        "(I)Z",
        "jrt_char_is_other_id_start",
    ),
    static_rt(
        CLS_CHARACTER,
        "isOtherIdContinue",
        "(I)Z",
        "jrt_char_is_other_id_continue",
    ),
    static_rt(CLS_CHARACTER, "isEmoji", "(I)Z", "jrt_char_is_emoji"),
    static_rt(
        CLS_CHARACTER,
        "isEmojiPresentation",
        "(I)Z",
        "jrt_char_is_emoji_presentation",
    ),
    static_rt(
        CLS_CHARACTER,
        "isEmojiModifier",
        "(I)Z",
        "jrt_char_is_emoji_modifier",
    ),
    static_rt(
        CLS_CHARACTER,
        "isEmojiModifierBase",
        "(I)Z",
        "jrt_char_is_emoji_modifier_base",
    ),
    static_rt(
        CLS_CHARACTER,
        "isEmojiComponent",
        "(I)Z",
        "jrt_char_is_emoji_component",
    ),
    static_rt(
        CLS_CHARACTER,
        "isExtendedPictographic",
        "(I)Z",
        "jrt_char_is_extended_pictographic",
    ),
    static_rt(
        "java/util/Arrays",
        "newArray",
        "(Ljava/lang/Class;I)[Ljava/lang/Object;",
        "jrt_arrays_new_array",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([ZII)[Z",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([BII)[B",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([CII)[C",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([SII)[S",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([III)[I",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([JII)[J",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([FII)[F",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([DII)[D",
        "jrt_arrays_copy",
    ),
    static_rt(
        "java/util/Arrays",
        "copyElements",
        "([Ljava/lang/Object;II)[Ljava/lang/Object;",
        "jrt_arrays_copy",
    ),
    static_rt(
        CLS_STRING,
        "charsOf",
        "(Ljava/lang/String;)[C",
        "jrt_string_to_char_array",
    ),
    static_rt(
        CLS_STRING,
        "repeated",
        "(Ljava/lang/String;I)Ljava/lang/String;",
        "jrt_string_repeated",
    ),
    static_rt(
        CLS_STRING,
        "fromChars",
        "([CII)Ljava/lang/String;",
        "jrt_string_from_chars",
    ),
    static_rt(
        CLS_STRING,
        "copyChars",
        "(Ljava/lang/String;I[CII)V",
        "jrt_string_get_chars",
    ),
    static_rt(
        CLS_STRING,
        "lowerCaseFor",
        "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;",
        "jrt_string_to_lower_case_for",
    ),
    static_rt(
        CLS_STRING,
        "upperCaseFor",
        "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;",
        "jrt_string_to_upper_case_for",
    ),
    static_rt(
        CLS_STRING,
        "regionMatchesIgnoreCase",
        "(Ljava/lang/String;ILjava/lang/String;II)Z",
        "jrt_string_region_matches_ignore_case",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(I)Ljava/lang/String;",
        "jrt_string_value_of_i32",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(J)Ljava/lang/String;",
        "jrt_string_value_of_i64",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(F)Ljava/lang/String;",
        "jrt_string_value_of_f32",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(D)Ljava/lang/String;",
        "jrt_string_value_of_f64",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(Z)Ljava/lang/String;",
        "jrt_string_value_of_bool",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(C)Ljava/lang/String;",
        "jrt_string_value_of_char",
    ),
    static_rt(
        CLS_STRING,
        "valueOf",
        "(Ljava/lang/Object;)Ljava/lang/String;",
        "jrt_string_value_of_obj",
    ),
    static_rt(
        "java/lang/Float",
        "floatToIntBits",
        "(F)I",
        "jrt_float_to_int_bits",
    ),
    static_rt(
        "java/lang/Double",
        "doubleToLongBits",
        "(D)J",
        "jrt_double_to_long_bits",
    ),
    static_rt(
        "java/lang/Double",
        "doubleToRawLongBits",
        "(D)J",
        "jrt_double_to_raw_long_bits",
    ),
    static_rt(
        "java/lang/Double",
        "longBitsToDouble",
        "(J)D",
        "jrt_long_bits_to_double",
    ),
    static_rt(
        "java/lang/Float",
        "floatToRawIntBits",
        "(F)I",
        "jrt_float_to_raw_int_bits",
    ),
    static_rt(
        "java/lang/Float",
        "intBitsToFloat",
        "(I)F",
        "jrt_int_bits_to_float",
    ),
    static_rt(
        "java/lang/Double",
        "parseDouble",
        "(Ljava/lang/String;)D",
        "jrt_parse_double",
    ),
    static_rt(
        "java/lang/Float",
        "parseFloat",
        "(Ljava/lang/String;)F",
        "jrt_parse_float",
    ),
    static_rt("java/lang/Math", "sin", "(D)D", "jrt_math_sin"),
    static_rt("java/lang/Math", "cos", "(D)D", "jrt_math_cos"),
    static_rt("java/lang/Math", "tan", "(D)D", "jrt_math_tan"),
    static_rt("java/lang/Math", "asin", "(D)D", "jrt_math_asin"),
    static_rt("java/lang/Math", "acos", "(D)D", "jrt_math_acos"),
    static_rt("java/lang/Math", "atan", "(D)D", "jrt_math_atan"),
    static_rt("java/lang/Math", "exp", "(D)D", "jrt_math_exp"),
    static_rt("java/lang/Math", "log", "(D)D", "jrt_math_log"),
    static_rt("java/lang/Math", "log10", "(D)D", "jrt_math_log10"),
    static_rt("java/lang/Math", "sqrt", "(D)D", "jrt_math_sqrt"),
    static_rt("java/lang/Math", "cbrt", "(D)D", "jrt_math_cbrt"),
    static_rt("java/lang/Math", "ceil", "(D)D", "jrt_math_ceil"),
    static_rt("java/lang/Math", "floor", "(D)D", "jrt_math_floor"),
    static_rt("java/lang/Math", "rint", "(D)D", "jrt_math_rint"),
    static_rt("java/lang/Math", "sinh", "(D)D", "jrt_math_sinh"),
    static_rt("java/lang/Math", "cosh", "(D)D", "jrt_math_cosh"),
    static_rt("java/lang/Math", "tanh", "(D)D", "jrt_math_tanh"),
    static_rt("java/lang/Math", "expm1", "(D)D", "jrt_math_expm1"),
    static_rt("java/lang/Math", "log1p", "(D)D", "jrt_math_log1p"),
    static_rt(
        "java/lang/Math",
        "IEEEremainder",
        "(DD)D",
        "jrt_math_ieee_remainder",
    ),
    static_rt("java/lang/Math", "pow", "(DD)D", "jrt_math_pow"),
    static_rt("java/lang/Math", "atan2", "(DD)D", "jrt_math_atan2"),
    static_rt("java/lang/StrictMath", "sin", "(D)D", "jrt_strictmath_sin"),
    static_rt("java/lang/StrictMath", "cos", "(D)D", "jrt_strictmath_cos"),
    static_rt("java/lang/StrictMath", "tan", "(D)D", "jrt_strictmath_tan"),
    static_rt("java/lang/StrictMath", "log", "(D)D", "jrt_strictmath_log"),
    static_rt(
        "java/lang/StrictMath",
        "log10",
        "(D)D",
        "jrt_strictmath_log10",
    ),
    static_rt(
        "java/lang/StrictMath",
        "log1p",
        "(D)D",
        "jrt_strictmath_log1p",
    ),
    static_rt(
        "java/lang/StrictMath",
        "sinh",
        "(D)D",
        "jrt_strictmath_sinh",
    ),
    static_rt(
        "java/lang/StrictMath",
        "cosh",
        "(D)D",
        "jrt_strictmath_cosh",
    ),
    static_rt(
        "java/lang/StrictMath",
        "tanh",
        "(D)D",
        "jrt_strictmath_tanh",
    ),
    static_rt(
        "java/lang/StrictMath",
        "cbrt",
        "(D)D",
        "jrt_strictmath_cbrt",
    ),
    static_rt(
        "java/lang/StrictMath",
        "atan2",
        "(DD)D",
        "jrt_strictmath_atan2",
    ),
    static_rt(
        "java/lang/StrictMath",
        "hypot",
        "(DD)D",
        "jrt_strictmath_hypot",
    ),
    static_rt("java/lang/Math", "hypot", "(DD)D", "jrt_math_hypot"),
    static_rt(CLS_JRT_SB, "newBuilder", "()J", "jrt_sb_new"),
    static_rt(
        CLS_JRT_SB,
        "newBuilder",
        "(Ljava/lang/String;D)J",
        "jrt_sb_new_f64",
    ),
    static_rt(
        CLS_JRT_SB,
        "newBuilder",
        "(Ljava/lang/String;F)J",
        "jrt_sb_new_f32",
    ),
    static_rt(
        CLS_JRT_SB,
        "appendStr",
        "(JLjava/lang/String;)V",
        "jrt_sb_append_str",
    ),
    static_rt(CLS_JRT_SB, "appendInt", "(JI)V", "jrt_sb_append_i32"),
    static_rt(CLS_JRT_SB, "appendLong", "(JJ)V", "jrt_sb_append_i64"),
    static_rt(CLS_JRT_SB, "appendFloat", "(JF)V", "jrt_sb_append_f32"),
    static_rt(CLS_JRT_SB, "appendDouble", "(JD)V", "jrt_sb_append_f64"),
    static_rt(CLS_JRT_SB, "appendBool", "(JZ)V", "jrt_sb_append_bool"),
    static_rt(CLS_JRT_SB, "appendChar", "(JC)V", "jrt_sb_append_char"),
    static_rt(
        CLS_JRT_SB,
        "finish",
        "(J)Ljava/lang/String;",
        "jrt_sb_finish",
    ),
    // Invokespecial runtime intrinsics
    special_rt(
        CLS_OBJECT,
        "equals",
        "(Ljava/lang/Object;)Z",
        "jrt_object_equals",
    ),
    special_rt(CLS_OBJECT, "hashCode", "()I", "jrt_object_hash_code"),
    special_rt(
        CLS_OBJECT,
        "clone",
        "()Ljava/lang/Object;",
        "jrt_object_clone",
    ),
    special_rt(
        CLS_OBJECT,
        "toString",
        "()Ljava/lang/String;",
        "jrt_object_to_string",
    ),
    // Virtual runtime intrinsics receiving `this`
    virtual_rt(
        None,
        "getClass",
        "()Ljava/lang/Class;",
        "jrt_object_get_class",
    ),
    virtual_rt(
        Some(CLS_CLASS),
        "isInterface",
        "()Z",
        "jrt_class_is_interface",
    ),
    virtual_rt(
        Some(CLS_CLASS),
        "isAssignableFrom",
        "(Ljava/lang/Class;)Z",
        "jrt_class_is_assignable_from",
    ),
    virtual_rt(
        Some(CLS_CLASS),
        "getModifiers",
        "()I",
        "jrt_class_get_modifiers",
    ),
    static_rt(
        CLS_STRING,
        "searchCodePoint",
        "(Ljava/lang/String;III)I",
        "jrt_string_search_code_point",
    ),
    static_rt(
        CLS_STRING,
        "searchString",
        "(Ljava/lang/String;Ljava/lang/String;II)I",
        "jrt_string_search_string",
    ),
    static_rt(
        CLS_STRING,
        "encodeSingle",
        "(Ljava/lang/String;[BI)I",
        "jrt_string_encode_single",
    ),
    static_rt(
        CLS_STRING,
        "decodeSingle",
        "([BIII)Ljava/lang/String;",
        "jrt_string_decode_single",
    ),
    static_rt(
        "java/util/Arrays",
        "mismatchElements",
        "(Ljava/lang/Object;ILjava/lang/Object;II)I",
        "jrt_array_mismatch",
    ),
    static_rt(
        "java/util/Arrays",
        "fillElements",
        "(Ljava/lang/Object;IIJ)V",
        "jrt_array_fill",
    ),
    virtual_rt(Some(CLS_STRING), "charAt", "(I)C", "jrt_string_char_at"),
    virtual_rt(Some(CLS_STRING), "length", "()I", "jrt_string_length"),
    virtual_rt(Some(CLS_STRING), "isEmpty", "()Z", "jrt_string_is_empty"),
    virtual_rt(Some(CLS_STRING), "isBlank", "()Z", "jrt_string_is_blank"),
    virtual_rt(
        Some(CLS_STRING),
        "compareTo",
        "(Ljava/lang/String;)I",
        "jrt_string_compare_to",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "compareToIgnoreCase",
        "(Ljava/lang/String;)I",
        "jrt_string_compare_to_ignore_case",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "startsWith",
        "(Ljava/lang/String;)Z",
        "jrt_string_starts_with",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "endsWith",
        "(Ljava/lang/String;)Z",
        "jrt_string_ends_with",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "indexOf",
        "(I)I",
        "jrt_string_index_of_char",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "lastIndexOf",
        "(I)I",
        "jrt_string_last_index_of_char",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "indexOf",
        "(Ljava/lang/String;)I",
        "jrt_string_index_of_str",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "substring",
        "(II)Ljava/lang/String;",
        "jrt_string_substring_range",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "substring",
        "(I)Ljava/lang/String;",
        "jrt_string_substring_from",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "concat",
        "(Ljava/lang/String;)Ljava/lang/String;",
        "jrt_string_concat",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "replace",
        "(CC)Ljava/lang/String;",
        "jrt_string_replace_char",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "trim",
        "()Ljava/lang/String;",
        "jrt_string_trim",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "equals",
        "(Ljava/lang/Object;)Z",
        "jrt_string_equals",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "equalsIgnoreCase",
        "(Ljava/lang/String;)Z",
        "jrt_string_equals_ignore_case",
    ),
    virtual_rt(Some(CLS_STRING), "hashCode", "()I", "jrt_string_hash_code"),
    virtual_rt(
        Some(CLS_STRING),
        "toLowerCase",
        "()Ljava/lang/String;",
        "jrt_string_to_lower_case",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "toUpperCase",
        "()Ljava/lang/String;",
        "jrt_string_to_upper_case",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "intern",
        "()Ljava/lang/String;",
        "jrt_string_intern",
    ),
    virtual_rt(
        Some(CLS_STRING),
        "codePointAt",
        "(I)I",
        "jrt_string_code_point_at",
    ),
    static_rt(NATIVE_FILES, "holdSignals", "()V", "jrt_signals_hold"),
    static_rt(NATIVE_FILES, "releaseSignals", "()V", "jrt_signals_release"),
    static_rt(
        NATIVE_FILES,
        "descriptorAttributes",
        "(I[J)I",
        "jrt_fs_descriptor_attributes",
    ),
    static_rt(NATIVE_FILES, "openPath", "(I[B)I", "jrt_fs_open_path"),
    static_rt(NATIVE_FILES, "renameIn", "(I[BI[BI)I", "jrt_fs_rename_in"),
    static_rt(
        NATIVE_FILES,
        "attributesIn",
        "(I[B[J)I",
        "jrt_fs_attributes_in",
    ),
    static_rt(NATIVE_FILES, "removeIn", "(I[BI)I", "jrt_fs_remove_in"),
    static_rt(NATIVE_FILES, "openFolder", "([B)I", "jrt_fs_open_folder"),
    static_rt(NATIVE_FILES, "createIn", "(I[BI)I", "jrt_fs_create_file_in"),
    static_rt(NATIVE_FILES, "mkdirIn", "(I[BI)I", "jrt_fs_mkdir_in"),
    static_rt(NATIVE_FILES, "symlinkIn", "([BI[B)I", "jrt_fs_symlink_in"),
    static_rt(
        NATIVE_FILES,
        "openFolderIn",
        "(I[B)I",
        "jrt_fs_open_folder_in",
    ),
    static_rt(NATIVE_FILES, "countIn", "(I[B)I", "jrt_fs_count_in"),
    static_rt(NATIVE_FILES, "readlinkIn", "(I[B[B)I", "jrt_fs_readlink_in"),
    static_rt(
        NATIVE_FILES,
        "descriptorReadlink",
        "(I[B)I",
        "jrt_fs_descriptor_readlink",
    ),
];

fn lookup_intrinsic_target(
    call_kind: IntrinsicCallKind,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<IntrinsicTarget> {
    INTRINSICS.iter().find_map(|entry| {
        let owner_matches = entry.owner.is_none_or(|expected| expected == owner);
        (entry.call_kind == call_kind
            && owner_matches
            && entry.name == name
            && entry.descriptor == descriptor)
            .then_some(entry.target)
    })
}

pub(super) fn resolve_call_intrinsic(
    call_kind: IntrinsicCallKind,
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<ResolvedIntrinsic> {
    match lookup_intrinsic_target(call_kind, owner, name, descriptor)? {
        IntrinsicTarget::Runtime(sym) => Some(ResolvedIntrinsic::Runtime(sym)),
        IntrinsicTarget::CurrentThread => Some(ResolvedIntrinsic::CurrentThread),
    }
}

/// Points each `native` instance method that a runtime function implements at that function,
/// so its vtable and itable slots call the runtime directly.
pub(crate) fn bind_runtime_natives(metadata: &mut ProgramMetadata) {
    let owners: FxHashSet<&str> = INTRINSICS
        .iter()
        .filter(|e| e.call_kind == IntrinsicCallKind::Virtual)
        .filter_map(|e| e.owner)
        .collect();
    for class in &mut metadata.classes {
        if !owners.contains(class.name.as_str()) {
            continue;
        }
        for method in &mut class.methods {
            if method.is_static {
                continue;
            }
            if let Some(IntrinsicTarget::Runtime(sym)) = INTRINSICS
                .iter()
                .find(|e| {
                    e.call_kind == IntrinsicCallKind::Virtual
                        && e.owner == Some(class.name.as_str())
                        && e.name == method.name
                        && e.descriptor == method.descriptor
                })
                .map(|e| e.target)
            {
                method.symbol = sym.to_owned();
                method.is_runtime = true;
            }
        }
    }
}

pub(crate) fn resolve_static_runtime_intrinsic(
    owner: &str,
    name: &str,
    descriptor: &str,
) -> Option<&'static str> {
    match lookup_intrinsic_target(IntrinsicCallKind::Static, owner, name, descriptor) {
        Some(IntrinsicTarget::Runtime(sym)) => Some(sym),
        _ => None,
    }
}

fn make_ident(raw: &str) -> Identifier {
    raw.to_owned()
        .try_into()
        .expect("literal identifier must be valid")
}

#[cfg(test)]
mod tests {
    use super::*;
    use brolga_frontend::descriptor::{JvmType, parse_method_descriptor};
    use brolga_rt::RuntimeAbiType;

    /// The null-check pass trusts the native list without proof, so a direct call of each entry
    /// must reach the runtime. An `invokespecial` reaches it through `bind_runtime_natives`,
    /// because each entry is declared `native`, which a differential test checks.
    #[test]
    fn every_trusted_nonnull_return_runs_in_the_runtime() {
        for m in brolga_frontend::hierarchy::NATIVE_NONNULL_RETURNS {
            let kind = if m.is_static {
                IntrinsicCallKind::Static
            } else {
                IntrinsicCallKind::Virtual
            };
            assert!(
                resolve_call_intrinsic(kind, m.owner, m.name, m.descriptor).is_some(),
                "{}.{}{} is trusted to return non-null but a {kind:?} call of it runs Java code",
                m.owner,
                m.name,
                m.descriptor
            );
        }
    }

    fn jvm_type_to_runtime_abi(ty: &JvmType) -> RuntimeAbiType {
        match ty {
            JvmType::Boolean | JvmType::Byte | JvmType::Char | JvmType::Short | JvmType::Int => {
                RuntimeAbiType::I32
            }
            JvmType::Long => RuntimeAbiType::I64,
            JvmType::Float => RuntimeAbiType::F32,
            JvmType::Double => RuntimeAbiType::F64,
            JvmType::Reference(_) => RuntimeAbiType::Ptr,
        }
    }

    #[test]
    fn intrinsic_table_has_unique_keys_and_matches_runtime_abi() {
        let mut seen = FxHashSet::default();
        for entry in INTRINSICS {
            let key = (entry.call_kind, entry.owner, entry.name, entry.descriptor);
            assert!(seen.insert(key), "duplicate intrinsic entry: {key:?}");

            let sig = parse_method_descriptor(entry.descriptor)
                .unwrap_or_else(|e| panic!("invalid descriptor `{}`: {e}", entry.descriptor));

            match entry.target {
                IntrinsicTarget::CurrentThread => {
                    assert_eq!(entry.descriptor, "()Ljava/lang/Thread;");
                }
                IntrinsicTarget::Runtime(sym) => {
                    let spec = brolga_rt::lookup_runtime_fn(sym).unwrap_or_else(|| {
                        panic!("intrinsic runtime symbol `{sym}` missing from brolga-rt")
                    });
                    let mut expected_params = Vec::new();
                    let passes_receiver = matches!(
                        entry.call_kind,
                        IntrinsicCallKind::Special | IntrinsicCallKind::Virtual
                    );
                    if passes_receiver {
                        expected_params.push(RuntimeAbiType::Ptr);
                    }
                    expected_params.extend(sig.params.iter().map(jvm_type_to_runtime_abi));
                    if RUNTIME_TABLE_ARGUMENTS.iter().any(|&(f, _)| f == sym) {
                        expected_params.push(RuntimeAbiType::Ptr);
                    }
                    let expected_ret = sig.return_type.as_ref().map(jvm_type_to_runtime_abi);
                    assert_eq!(
                        spec.params,
                        expected_params.as_slice(),
                        "parameter ABI mismatch for intrinsic `{sym}` ({:?}.{:?}{})",
                        entry.owner,
                        entry.name,
                        entry.descriptor
                    );
                    assert_eq!(
                        spec.ret, expected_ret,
                        "return ABI mismatch for intrinsic `{sym}` ({:?}.{:?}{})",
                        entry.owner, entry.name, entry.descriptor
                    );
                }
            }
        }
    }

    #[test]
    fn builtin_and_intrinsic_owners_resolve_without_class_files() {
        let meta =
            brolga_frontend::hierarchy::build_program_metadata(Vec::new(), &[], None).unwrap();

        for info in &meta.classes {
            assert_eq!(
                find_missing_class(&meta, &info.name, info.is_interface),
                None,
                "built-in metadata class {} must resolve without class files",
                info.name
            );
        }

        for entry in INTRINSICS {
            if let Some(owner) = entry.owner {
                assert_eq!(
                    find_missing_class(&meta, owner, false),
                    None,
                    "INTRINSICS owner {owner} must resolve without class files"
                );
            }
        }

        assert_eq!(find_missing_class(&meta, "[I", false), None);
        assert_eq!(
            find_missing_class(&meta, "java/lang/reflect/Modifier", false),
            Some("java/lang/reflect/Modifier".to_owned())
        );
        assert_eq!(
            find_missing_class(&meta, "com/example/Missing", false),
            Some("com/example/Missing".to_owned())
        );
    }

    /// The runtime boundary is declared one way. Every `native` method in the standard library
    /// has a runtime intrinsic, and every runtime intrinsic on a standard library class names a
    /// `native` method, so no intrinsic silently replaces a Java body.
    #[test]
    fn stdlib_natives_match_runtime_intrinsics() {
        use brolga_frontend::java_dialect::NativeAccess;
        use ristretto_classfile::{ClassFile, MethodAccessFlags};
        use std::collections::BTreeSet;

        let out = tempfile::TempDir::new().expect("temp dir");
        let classes = crate::stdlib::compile(&crate::stdlib::workspace_root(), out.path())
            .unwrap_or_else(|e| panic!("{e}"));
        let mut stdlib_classes = BTreeSet::new();
        let mut natives = BTreeSet::new();
        for path in classes {
            let bytes = std::fs::read(&path).expect("read class file");
            let cf = ClassFile::from_bytes(&bytes).expect("parse class file");
            let cp = &cf.constant_pool;
            let class = cf.class_name().expect("class name").to_rust_string();
            for method in &cf.methods {
                let key = (
                    class.clone(),
                    cp.try_get_utf8(method.name_index)
                        .expect("name")
                        .to_rust_string(),
                    cp.try_get_utf8(method.descriptor_index)
                        .expect("descriptor")
                        .to_rust_string(),
                );
                if method.access_flags.contains(MethodAccessFlags::NATIVE) {
                    natives.insert(key);
                }
            }
            stdlib_classes.insert(class);
        }

        let runtime: BTreeSet<_> = INTRINSICS
            .iter()
            .filter_map(|e| {
                e.owner
                    .map(|o| (o.to_owned(), e.name.to_owned(), e.descriptor.to_owned()))
            })
            .collect();
        // A load or store outside the heap is an op, which the lifter makes of the call.
        let unbacked: Vec<_> = natives
            .difference(&runtime)
            .filter(|(class, name, descriptor)| {
                NativeAccess::for_call(class, name, descriptor).is_none()
            })
            .collect();
        assert!(
            unbacked.is_empty(),
            "native methods without a runtime intrinsic: {unbacked:?}"
        );
        let shadowing: Vec<_> = runtime
            .iter()
            .filter(|key| stdlib_classes.contains(&key.0) && !natives.contains(*key))
            .collect();
        assert!(
            shadowing.is_empty(),
            "runtime intrinsics on stdlib classes that are not native methods: {shadowing:?}"
        );
        assert!(
            natives.len() > 20,
            "expected the Math natives, got {natives:?}"
        );
    }
}
