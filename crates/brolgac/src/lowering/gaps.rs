//! What a program names that lowering cannot compile.
//!
//! Each op that names a class, a field or a method answers [`LowerToJrt::gap`], and resolves the
//! name the same way when it is lowered. The walk here asks every reached op before the optimizer
//! runs, so what the optimizer removes does not change what a build reports.

use brolga_frontend::{Finding, FindingKind, FindingLocation, LiftedProgram, ProgramMetadata};
use pliron::{
    builtin::{
        op_interfaces::{SingleBlockRegionInterface, SymbolOpInterface},
        ops::FuncOp,
    },
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    op::op_cast,
    operation::Operation,
};
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    calls::{CallableFuncs, Unreached},
    declared_symbols,
    ops::LowerToJrt,
    reached_failures,
};
use crate::{
    layout::{Layouts, ProgramLayout},
    opt::domtree::Cfg,
};

/// What an op may name.
pub(super) struct Names<'a> {
    pub metadata: &'a ProgramMetadata,
    pub layout: Layouts<'a>,
    pub funcs: CallableFuncs<'a>,
    pub globals: &'a FxHashSet<String>,
}

/// The finding for a class, or the element class of an array type, that the program lacks.
pub(super) fn missing_type(metadata: &ProgramMetadata, name: &str) -> Option<FindingKind> {
    let class = if name.starts_with('[') {
        ProgramLayout::innermost_class(name)?
    } else {
        name
    };
    metadata
        .get(class)
        .is_none()
        .then(|| FindingKind::UnresolvedClass {
            class: class.to_owned(),
        })
}

/// The finding `kind` at `op`, attributed to the method `op` came from.
pub(super) fn finding_at(
    kind: FindingKind,
    op: Ptr<Operation>,
    program_methods: &FxHashMap<Ptr<Operation>, brolga_frontend::MethodId>,
    locations: &FxHashMap<Ptr<Operation>, brolga_frontend::BytecodeSite>,
    enclosing: &brolga_frontend::MethodId,
) -> Finding {
    let site = locations.get(&op).copied();
    let method = program_methods.get(&op).unwrap_or(enclosing);
    Finding::unsupported(kind, FindingLocation::from_method_site(method, site))
}

/// Every gap in the program's functions, in the order lowering meets them.
pub(crate) fn find(
    ctx: &Context,
    program: &LiftedProgram,
    layout: Layouts<'_>,
    reached: &FxHashSet<String>,
) -> Vec<Finding> {
    let top_ops: Vec<_> = program
        .module
        .get_body(ctx, 0)
        .deref(ctx)
        .iter(ctx)
        .collect();
    let (mut defined_funcs, defined_globals, _) = declared_symbols(ctx, &top_ops);
    // A method that failed to lift is reported for that, and not again at each call to it.
    defined_funcs
        .extend(reached_failures(program, Some(reached)).map(|failure| failure.symbol.clone()));
    let unreached = Unreached {
        concrete: program.concrete_methods(),
        reached,
    };
    let names = Names {
        metadata: &program.metadata,
        layout,
        funcs: CallableFuncs {
            defined: &defined_funcs,
            removed: &unreached,
        },
        globals: &defined_globals,
    };
    let mut findings = Vec::new();
    for op_ptr in top_ops {
        let Some(func) = Operation::get_op::<FuncOp>(op_ptr, ctx) else {
            continue;
        };
        let symbol = func.get_symbol_name(ctx).to_string();
        let enclosing = program
            .func_methods
            .get(&symbol)
            .unwrap_or_else(|| panic!("lifted FuncOp `{symbol}` missing from func_methods"));
        for block in Cfg::of(ctx, func).rpo() {
            for op in block.deref(ctx).iter(ctx) {
                let op_obj = Operation::get_op_dyn(op, ctx);
                let Some(lowerer) = op_cast::<dyn LowerToJrt>(&*op_obj) else {
                    continue;
                };
                if let Some(kind) = lowerer.gap(ctx, &names) {
                    findings.push(finding_at(
                        kind,
                        op,
                        &program.op_methods,
                        &program.op_locations,
                        enclosing,
                    ));
                }
            }
        }
    }
    findings
}
