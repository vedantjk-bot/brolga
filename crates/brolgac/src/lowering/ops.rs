//! `LowerToJrt` op interface and per-op lowering implementations from `java` to `jrt`.

use crate::opt::field_facts::FieldKey;
use brolga_rt::gc::JrtObjectHeader;
use rustc_hash::{FxHashMap, FxHashSet};
use std::mem::{offset_of, size_of};

use brolga_frontend::{
    BytecodeSite, ChainId, Finding, FindingKind, MethodId, ProgramMetadata,
    java_dialect::{
        CheckedLocation, ElemKind, JavaArrayGetOp, JavaArrayLengthOp, JavaArraySetOp, JavaBinOp,
        JavaBrOp, JavaCCallOp, JavaCastProofCheckOp, JavaCatchExceptionOp, JavaCheckCastOp,
        JavaCheckExceptionOp, JavaCheckReceiverOp, JavaClearExceptionOp, JavaCmpPred, JavaCondBrOp,
        JavaConstClassOp, JavaConstDoubleOp, JavaConstFloatOp, JavaConstIntOp, JavaConstLongOp,
        JavaConstNullOp, JavaConstPrimitiveClassOp, JavaConstStringOp, JavaDispatchCheckOp,
        JavaEnumLabelOp, JavaFieldFactCheckOp, JavaFieldValueFactCheckOp, JavaGetFieldOp,
        JavaGetStaticOp, JavaICmpOp, JavaInitClassCheckOp, JavaInitClassOp,
        JavaInstanceOfFoldCheckOp, JavaInstanceOfOp, JavaInvokeInterfaceOp, JavaInvokeSpecialOp,
        JavaInvokeStaticOp, JavaInvokeVirtualOp, JavaLoadCheckOp, JavaLocalLoadOp,
        JavaLocalStoreOp, JavaMonitorEnterOp, JavaMonitorExitOp, JavaMultiNewArrayOp,
        JavaNativeLoadOp, JavaNativeStoreOp, JavaNewArrayOp, JavaNewOp, JavaNonnullFoldCheckOp,
        JavaNonnullReturnCheckOp, JavaNullCheckOp, JavaParamFactCheckOp, JavaPollSignalOp,
        JavaProgramEntryOp, JavaPutFieldOp, JavaPutStaticOp, JavaRefCmpOp, JavaRefType,
        JavaReturnOp, JavaSwitchOp, JavaThrowOp, JavaUnaryOp, JavaUnwindReturnOp, JavaUpcastOp,
        JavaViewLoadOp, JavaViewStoreOp,
    },
    mangle_method_symbol,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        op_interfaces::{BranchOpInterface, OneResultInterface},
        types::{FP32Type, FP64Type, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    derive::{op_interface, op_interface_impl},
    linked_list::LinkedList,
    op::Op,
    operation::Operation,
    r#type::{TypeHandle, Typed},
    value::Value,
};

use super::{
    InterfaceClasses, MAX_INLINE_RANGE_TESTS,
    calls::{
        CallTarget, CallableFuncs, InlineStringCall, SymbolSet, classify_interface,
        classify_special, classify_static, classify_virtual,
    },
    class_words::ClassWords,
    first_result_type,
    gaps::{Names, finding_at, missing_type},
    instance_field, lower_type, resolve_field_layout, resolve_static_field_global,
};
use crate::{
    CompilerError,
    execution::JavaThreads,
    jrt_dialect::{
        JrtAllocArrayOp, JrtAllocObjectOp, JrtArrayLengthOp, JrtArrayLoadOp, JrtArrayStoreOp,
        JrtBinOp, JrtBrOp, JrtCCallOp, JrtCallOp, JrtCallRuntimeOp, JrtCastProofCheckOp,
        JrtCatchExceptionOp, JrtCheckCastArrayOp, JrtCheckCastClassOp, JrtCheckCastInterfaceOp,
        JrtCheckExceptionOp, JrtCheckReceiverOp, JrtClassWordOp, JrtClearExceptionOp, JrtCondBrOp,
        JrtConstClassOp, JrtConstF32Op, JrtConstF64Op, JrtConstI32Op, JrtConstI64Op,
        JrtConstNullOp, JrtConstPrimitiveClassOp, JrtConstStringOp, JrtCurrentThreadOp,
        JrtDispatchCheckOp, JrtEnumLabelOp, JrtFieldFactCheckOp, JrtICmpOp, JrtITableCallOp,
        JrtInitClassCheckOp, JrtInitClassOp, JrtInstanceOfArrayOp, JrtInstanceOfClassOp,
        JrtInstanceOfFoldCheckOp, JrtInstanceOfInterfaceOp, JrtLoadCheckOp, JrtLoadFieldOp,
        JrtLoadGlobalOp, JrtLocalLoadOp, JrtLocalStoreOp, JrtMonitorEnterOp, JrtMonitorExitOp,
        JrtMultiNewArrayOp, JrtNativeLoadOp, JrtNativeStoreOp, JrtNonnullFieldCheckOp,
        JrtNonnullFoldCheckOp, JrtNonnullParamCheckOp, JrtNonnullResultCheckOp, JrtNullCheckOp,
        JrtPollSignalOp, JrtPtrCmpOp, JrtPtrType, JrtReturnOp, JrtStoreFieldOp, JrtStoreGlobalOp,
        JrtStringHashCodeOp, JrtSwitchOp, JrtThrowOp, JrtUnaryOp, JrtUnwindReturnOp,
        JrtVTableCallOp, JrtViewLoadOp, JrtViewStoreOp, TypeTestTarget,
    },
    layout::{ArrayMetaLayout, Layouts},
    opt::{
        null_check::{CallTargets, Callee, with_call},
        unwrap_upcast,
    },
};

/// Per-function lowering context passed to every `LowerToJrt` implementation.
pub(super) struct LowerCx<'a> {
    pub ctx: &'a mut Context,
    pub metadata: &'a ProgramMetadata,
    pub layout: Layouts<'a>,
    pub defined_funcs: &'a FxHashSet<String>,
    pub removed_funcs: &'a dyn SymbolSet,
    pub defined_globals: &'a FxHashSet<String>,
    pub current_method: &'a MethodId,
    pub op_locations: &'a FxHashMap<Ptr<Operation>, BytecodeSite>,
    pub op_methods: &'a FxHashMap<Ptr<Operation>, MethodId>,
    pub fail_fast: bool,
    pub findings: &'a mut Vec<Finding>,
    pub dst_bb: Ptr<BasicBlock>,
    pub bb_map: FxHashMap<Ptr<BasicBlock>, Ptr<BasicBlock>>,
    pub value_map: FxHashMap<Value, Value>,
    pub continuations: &'a mut FxHashSet<Ptr<Operation>>,
    /// How many ops the current `java` op has emitted so far.
    pub emitted: usize,
    /// Every call the function makes, for the stack check plan.
    pub calls: &'a mut Vec<CallTarget>,
    /// The frame chain of the current `java` op, which every op it emits takes.
    pub chain: Option<ChainId>,
    /// The chain of the current `java` op's report of a null reference, when it has a message.
    pub null_chain: Option<ChainId>,
    pub op_chains: &'a mut FxHashMap<Ptr<Operation>, ChainId>,
    pub null_chains: &'a mut FxHashMap<Ptr<Operation>, ChainId>,
    /// What each call signature runs, shared by every function lowering lowers.
    pub call_targets: &'a mut CallTargets,
    /// What a receiver check tests inline, by interface id.
    pub implementers: &'a InterfaceClasses,
    pub java_threads: JavaThreads,
    pub class_words: ClassWords,
}

impl<'a> LowerCx<'a> {
    /// The lifter refuses every method that names a class the JVM could not load. Such a class
    /// may have no subtype ids, and its layout and tables leave out what the missing or wrong
    /// supertype would give it.
    fn interface_meta(&self, interface: &str) -> String {
        self.layout
            .class(interface)
            .expect("an interface in a call or check has a class layout")
            .meta_symbol
            .clone()
    }

    /// Whether `check`, a check that its operand is not null, reads a class word. What a word
    /// stands for is never null, and a primitive type's word is zero.
    fn checks_class_word(&self, check: Ptr<Operation>) -> bool {
        self.class_words.holds(check.deref(self.ctx).get_operand(0))
    }

    /// Whether the op after `check` is an interface call on the same receiver that dispatches
    /// through the itable. Its lookup makes the check and throws the same error.
    fn itable_lookup_follows(&mut self, check: JavaCheckReceiverOp, interface: &str) -> bool {
        let op = check.get_operation();
        let Some(next) = op.deref(self.ctx).get_next() else {
            return false;
        };
        let Some(call) = Operation::get_op::<JavaInvokeInterfaceOp>(next, self.ctx) else {
            return false;
        };
        if next.deref(self.ctx).get_operand(0) != op.deref(self.ctx).get_operand(0)
            || call.owner(self.ctx) != interface
        {
            return false;
        }
        let (name, descriptor) = (call.name(self.ctx), call.descriptor(self.ctx));
        let target = classify_interface(
            self.metadata,
            self.layout,
            &self.callable_funcs(),
            interface,
            &name,
            &descriptor,
        );
        matches!(target, CallTarget::ITable { .. })
    }

    fn assert_loadable(&self, class: &str) {
        if let Some(failure) = self.metadata.load_failure_of(class) {
            panic!("a type test, allocation or call names {class}: {failure:?}");
        }
    }

    /// Appends `op` to the current block. Every op after the first that one `java` op emits is a
    /// continuation, so codegen can find the exception check that covers all of them.
    fn append(&mut self, op: Ptr<Operation>) {
        op.insert_at_back(self.dst_bb, self.ctx);
        if let Some(chain) = self.chain {
            self.op_chains.insert(op, chain);
        }
        if let Some(chain) = self.null_chain {
            self.null_chains.insert(op, chain);
        }
        if self.emitted > 0 {
            self.continuations.insert(op);
        }
        self.emitted += 1;
    }

    pub fn emit(&mut self, op: impl Op) {
        self.append(op.get_operation());
    }

    pub fn emit_and_bind(&mut self, src_res: Value, dst_op: impl OneResultInterface) {
        let dst_res = dst_op.get_result(self.ctx);
        self.append(dst_op.get_operation());
        self.value_map.insert(src_res, dst_res);
    }

    pub fn emit_call_result(&mut self, src_op: Ptr<Operation>, dst_op: impl Op, has_res: bool) {
        let dst_ptr = dst_op.get_operation();
        self.append(dst_ptr);
        if has_res {
            let orig_res = src_op.deref(self.ctx).get_result(0);
            let new_res = dst_ptr.deref(self.ctx).get_result(0);
            self.value_map.insert(orig_res, new_res);
        }
    }

    /// Lifting a method reports each type test of a type the program lacks, and a build stops
    /// there. A check goes on to lower the method.
    fn assert_absent_in_check(&self, target: &str) {
        assert!(
            self.metadata.absent_class(target).is_some(),
            "type test target {target} has no layout"
        );
        assert!(
            !self.fail_fast,
            "a build reached a type test of {target}, which the program lacks"
        );
    }

    pub fn names(&self) -> Names<'_> {
        Names {
            metadata: self.metadata,
            layout: self.layout,
            funcs: self.callable_funcs(),
            globals: self.defined_globals,
        }
    }

    fn array_layout(&self, descriptor: &str) -> &ArrayMetaLayout {
        self.layout
            .array(descriptor)
            .expect("an array type gap() found no gap in has a layout")
    }

    /// Records a gap in place of lowering `src_op`, with a stand-in for its result. Only `--check`
    /// lowers an op with a gap, because a build stops at the walk that comes first.
    pub fn report_gap(&mut self, src_op: Ptr<Operation>, kind: FindingKind) {
        assert!(!self.fail_fast, "a build lowers an op with a gap: {kind:?}");
        self.findings.push(finding_at(
            kind,
            src_op,
            self.op_methods,
            self.op_locations,
            self.current_method,
        ));
        self.emit_placeholder_result(src_op);
    }

    fn emit_placeholder_result(&mut self, src_op: Ptr<Operation>) {
        if src_op.deref(self.ctx).get_num_results() == 0 {
            return;
        }
        let orig_res = src_op.deref(self.ctx).get_result(0);
        let ty = lower_type(self.ctx, orig_res.get_type(self.ctx));
        let is_ptr = ty.deref(self.ctx).is::<JrtPtrType>();
        let int_width = ty
            .deref(self.ctx)
            .downcast_ref::<IntegerType>()
            .map(IntegerType::width);
        let is_f32 = ty.deref(self.ctx).is::<FP32Type>();
        let is_f64 = ty.deref(self.ctx).is::<FP64Type>();

        if is_ptr {
            let dummy = JrtConstNullOp::new(self.ctx);
            self.emit_and_bind(orig_res, dummy);
        } else if let Some(width) = int_width {
            match width {
                32 => {
                    let dummy = JrtConstI32Op::new(self.ctx, 0);
                    self.emit_and_bind(orig_res, dummy);
                }
                64 => {
                    let dummy = JrtConstI64Op::new(self.ctx, 0);
                    self.emit_and_bind(orig_res, dummy);
                }
                w => panic!("unexpected lowered integer width {w} for placeholder result"),
            }
        } else if is_f32 {
            let dummy = JrtConstF32Op::new(self.ctx, 0);
            self.emit_and_bind(orig_res, dummy);
        } else if is_f64 {
            let dummy = JrtConstF64Op::new(self.ctx, 0);
            self.emit_and_bind(orig_res, dummy);
        } else {
            panic!("unexpected lowered result type for placeholder result");
        }
    }

    pub fn operand<O: Op>(&self, op: &O, idx: usize) -> Value {
        let orig = op.get_operation().deref(self.ctx).get_operand(idx);
        *self
            .value_map
            .get(&orig)
            .expect("operand in verified java IR must be mapped before use")
    }

    pub fn operands<O: Op>(&self, op: &O) -> Vec<Value> {
        let orig: Vec<Value> = op.get_operation().deref(self.ctx).operands().collect();
        orig.into_iter()
            .map(|v| {
                *self
                    .value_map
                    .get(&v)
                    .expect("operand in verified java IR must be mapped before use")
            })
            .collect()
    }

    pub fn successor<O: Op>(&self, op: &O, idx: usize) -> Ptr<BasicBlock> {
        self.bb_map[&op.get_operation().deref(self.ctx).get_successor(idx)]
    }
}

/// `pliron` op interface implemented by every executable `java` dialect op for `jrt` lowering.
#[op_interface]
pub(super) trait LowerToJrt {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError>;

    /// Why lowering cannot compile this op, if it cannot. An op that can have a reason resolves
    /// what it names the same way in `lower`, which expects there to be none.
    fn gap(&self, _ctx: &Context, _names: &Names<'_>) -> Option<FindingKind> {
        None
    }

    fn verify(_op: &dyn Op, _ctx: &Context) -> pliron::result::Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

// --- Constants & Type Conversions ---

#[op_interface_impl]
impl LowerToJrt for JavaConstIntOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let val = self.value(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstI32Op::new(cx.ctx, val);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstLongOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let val = self.value(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstI64Op::new(cx.ctx, val);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstFloatOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let bits = self.bits(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstF32Op::new(cx.ctx, bits);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstDoubleOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let bits = self.bits(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstF64Op::new(cx.ctx, bits);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstNullOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstNullOp::new(cx.ctx);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstStringOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let units = self.units(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstStringOp::new(cx.ctx, units);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstClassOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let cls_name = self.class_name(cx.ctx);
        cx.assert_loadable(&cls_name);
        let meta_sym = if cls_name.starts_with('[') {
            cx.array_layout(&cls_name).meta_symbol.clone()
        } else {
            cx.layout
                .class(&cls_name)
                .expect("a class gap() found no gap in has a layout")
                .meta_symbol
                .clone()
        };
        let src_res = self.get_result(cx.ctx);
        if cx.class_words.ops.contains(&self.get_operation()) {
            let word = JrtClassWordOp::new(cx.ctx, Some(meta_sym));
            cx.emit_and_bind(src_res, word);
        } else {
            let lowered = JrtConstClassOp::new(cx.ctx, meta_sym);
            cx.emit_and_bind(src_res, lowered);
        }
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        missing_type(names.metadata, &self.class_name(ctx))
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaConstPrimitiveClassOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.class_words.ops.contains(&self.get_operation()) {
            let src_res = self.get_result(cx.ctx);
            let word = JrtClassWordOp::new(cx.ctx, None);
            cx.emit_and_bind(src_res, word);
            return Ok(());
        }
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtConstPrimitiveClassOp::new(cx.ctx, self.descriptor(cx.ctx));
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaUpcastOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let src_val = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        cx.value_map.insert(src_res, src_val);
        Ok(())
    }
}

// --- Locals ---

#[op_interface_impl]
impl LowerToJrt for JavaLocalLoadOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let slot = self.slot(cx.ctx);
        let lowered = JrtLocalLoadOp::new(cx.ctx, slot, ty);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaLocalStoreOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let val = cx.operand(self, 0);
        let slot = self.slot(cx.ctx);
        let lowered = JrtLocalStoreOp::new(cx.ctx, slot, val);
        cx.emit(lowered);
        Ok(())
    }
}

// --- Arithmetic & Comparisons ---

#[op_interface_impl]
impl LowerToJrt for JavaBinOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let lhs = cx.operand(self, 0);
        let rhs = cx.operand(self, 1);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let kind = self.kind(cx.ctx);
        let lowered = JrtBinOp::new(cx.ctx, kind, lhs, rhs, ty);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaUnaryOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let input = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let kind = self.kind(cx.ctx);
        let lowered = JrtUnaryOp::new(cx.ctx, kind, input, ty);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaViewLoadOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let array = cx.operand(self, 0);
        let index = cx.operand(self, 1);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let (kind, order) = (self.elem_kind(cx.ctx), self.order(cx.ctx));
        let lowered = JrtViewLoadOp::new(cx.ctx, kind, order, array, index, ty);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaViewStoreOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let array = cx.operand(self, 0);
        let index = cx.operand(self, 1);
        let value = cx.operand(self, 2);
        let (kind, order) = (self.elem_kind(cx.ctx), self.order(cx.ctx));
        let lowered = JrtViewStoreOp::new(cx.ctx, kind, order, array, index, value);
        cx.emit(lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaNativeLoadOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let address = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let kind = self.kind(cx.ctx);
        let lowered = JrtNativeLoadOp::new(cx.ctx, kind, address, ty);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaNativeStoreOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let address = cx.operand(self, 0);
        let value = cx.operand(self, 1);
        let kind = self.kind(cx.ctx);
        let lowered = JrtNativeStoreOp::new(cx.ctx, kind, address, value);
        cx.emit(lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCCallOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let signature = self.signature(cx.ctx);
        let src_op = self.get_operation();
        let count = src_op.deref(cx.ctx).get_num_operands();
        let operands = (0..count).map(|i| cx.operand(self, i)).collect();
        let result = signature.result.map(|_| {
            let ty = src_op.deref(cx.ctx).get_result(0).get_type(cx.ctx);
            lower_type(cx.ctx, ty)
        });
        let lowered = JrtCCallOp::new(cx.ctx, &signature, operands, result);
        cx.emit_call_result(src_op, lowered, result.is_some());
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaICmpOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let lhs = cx.operand(self, 0);
        let rhs = cx.operand(self, 1);
        let pred = self.pred(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let lowered = JrtICmpOp::new(cx.ctx, pred, lhs, rhs);
        cx.emit_and_bind(src_res, lowered);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaRefCmpOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let src = self.get_operation();
        let words = (0..2).all(|i| cx.class_words.holds(src.deref(cx.ctx).get_operand(i)));
        let lhs = cx.operand(self, 0);
        let rhs = cx.operand(self, 1);
        let pred = self.pred(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        if words {
            let lowered = JrtICmpOp::new(cx.ctx, pred, lhs, rhs);
            cx.emit_and_bind(src_res, lowered);
        } else {
            let lowered = JrtPtrCmpOp::new(cx.ctx, pred, lhs, rhs);
            cx.emit_and_bind(src_res, lowered);
        }
        Ok(())
    }
}

// --- Objects, Fields & Type Checks ---

#[op_interface_impl]
impl LowerToJrt for JavaInitClassOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let guard = JrtInitClassOp::new(cx.ctx, self.class_name(cx.ctx));
        cx.emit(guard);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaEnumLabelOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let class = self.class_name(cx.ctx);
        let name = self.name(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let sym = resolve_static_field_global(
            cx.metadata,
            cx.defined_globals,
            &class,
            &name,
            &self.descriptor(cx.ctx),
        )
        .expect("a field gap() found no gap in resolves");
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let label = JrtEnumLabelOp::new(cx.ctx, class, name, sym, ty);
        cx.emit_and_bind(src_res, label);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        resolve_static_field_global(
            names.metadata,
            names.globals,
            &self.class_name(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
        .err()
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaNewOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let class_name = self.class_name(cx.ctx);
        cx.assert_loadable(&class_name);
        let cls = cx
            .layout
            .class(&class_name)
            .expect("a class gap() found no gap in has a layout");
        let meta_sym = cls.meta_symbol.clone();
        let instance_size = cls.instance_size;
        let src_res = self.get_result(cx.ctx);
        let alloc = JrtAllocObjectOp::new(cx.ctx, meta_sym, instance_size);
        if self.in_frame(cx.ctx) {
            alloc.set_in_frame(cx.ctx);
        }
        cx.emit_and_bind(src_res, alloc);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        missing_type(names.metadata, &self.class_name(ctx))
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaGetFieldOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let owner = self.owner(cx.ctx);
        let name = self.name(cx.ctx);
        let descriptor = self.descriptor(cx.ctx);
        let nonnull = self.is_nonnull(cx.ctx);
        let field_layout = resolve_field_layout(cx.metadata, cx.layout, &owner, &name, &descriptor)
            .expect("a field gap() found no gap in resolves");
        let obj = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let load = JrtLoadFieldOp::new(cx.ctx, obj, field_layout.offset, field_layout.kind, ty);
        if nonnull {
            load.set_nonnull(cx.ctx, true);
        }
        let load_ptr = load.get_operation();
        cx.emit_and_bind(src_res, load);
        if self.is_value_nonnull(cx.ctx) {
            let key = FieldKey::resolve(cx.metadata, &owner, &name, &descriptor, false)
                .expect("a field with a fact resolves");
            let value = load_ptr.deref(cx.ctx).get_result(0);
            let check = JrtNonnullFieldCheckOp::new(cx.ctx, value, key.display_name());
            cx.emit(check);
        }
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        instance_field(
            names.metadata,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
        .err()
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaPutFieldOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let owner = self.owner(cx.ctx);
        let name = self.name(cx.ctx);
        let descriptor = self.descriptor(cx.ctx);
        let nonnull = self.is_nonnull(cx.ctx);
        let field_layout = resolve_field_layout(cx.metadata, cx.layout, &owner, &name, &descriptor)
            .expect("a field gap() found no gap in resolves");
        let obj = cx.operand(self, 0);
        let val = cx.operand(self, 1);
        let store = JrtStoreFieldOp::new(cx.ctx, obj, val, field_layout.offset, field_layout.kind);
        if nonnull {
            store.set_nonnull(cx.ctx, true);
        }
        cx.emit(store);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        instance_field(
            names.metadata,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
        .err()
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInstanceOfOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let target = self.target(cx.ctx);
        cx.assert_loadable(&target);
        let obj = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        if let Some(iface) = cx.layout.asked_interface(&target) {
            let check = JrtInstanceOfInterfaceOp::new(cx.ctx, obj, iface.interface_id);
            cx.emit_and_bind(src_res, check);
        } else if let Some(arr) = cx.layout.array(&target) {
            let check = JrtInstanceOfArrayOp::new(cx.ctx, obj, arr.meta_symbol.clone());
            cx.emit_and_bind(src_res, check);
        } else if let Some(cls) = cx.layout.class(&target) {
            let (low, high) = cls.subtype_interval();
            let check = JrtInstanceOfClassOp::new(cx.ctx, obj, low, high);
            cx.emit_and_bind(src_res, check);
        } else {
            cx.assert_absent_in_check(&target);
            let placeholder = JrtConstI32Op::new(cx.ctx, 0);
            cx.emit_and_bind(src_res, placeholder);
        }
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCheckReceiverOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let interface = self.interface(cx.ctx);
        cx.assert_loadable(&interface);
        if cx.itable_lookup_follows(*self, &interface) {
            return Ok(());
        }
        let obj = cx.operand(self, 0);
        let Some(iface) = cx.layout.asked_interface(&interface) else {
            // Lifting does not report this as it does a type test. The call after the check
            // names the same interface, and lowering that call reports it.
            assert!(
                cx.metadata.absent_class(&interface).is_some(),
                "receiver check of {interface} has no layout"
            );
            return Ok(());
        };
        let ranges = cx
            .implementers
            .get(&iface.interface_id)
            .filter(|ranges| ranges.len() <= MAX_INLINE_RANGE_TESTS)
            .map_or(&[][..], Vec::as_slice);
        let meta = cx.interface_meta(&interface);
        let check = JrtCheckReceiverOp::new(cx.ctx, obj, meta, self.rule(cx.ctx), ranges);
        cx.emit(check);
        Ok(())
    }
}
#[op_interface_impl]
impl LowerToJrt for JavaCheckCastOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let target = self.target(cx.ctx);
        cx.assert_loadable(&target);
        let obj = cx.operand(self, 0);
        let src_res = self.get_result(cx.ctx);
        if let Some(iface) = cx.layout.interfaces.get(&target) {
            let meta = cx
                .layout
                .class(&target)
                .expect("an interface with an interface layout has a class layout")
                .meta_symbol
                .clone();
            let check = JrtCheckCastInterfaceOp::new(cx.ctx, obj, iface.interface_id, meta);
            cx.emit_and_bind(src_res, check);
        } else if let Some(arr) = cx.layout.array(&target) {
            let check = JrtCheckCastArrayOp::new(cx.ctx, obj, arr.meta_symbol.clone());
            cx.emit_and_bind(src_res, check);
        } else if let Some(cls) = cx.layout.class(&target) {
            let (low, high) = cls.subtype_interval();
            let check = JrtCheckCastClassOp::new(cx.ctx, obj, low, high, cls.meta_symbol.clone());
            cx.emit_and_bind(src_res, check);
        } else {
            cx.assert_absent_in_check(&target);
            cx.value_map.insert(src_res, obj);
        }
        Ok(())
    }
}

// --- Arrays ---

#[op_interface_impl]
impl LowerToJrt for JavaNewArrayOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let len = cx.operand(self, 0);
        let kind = self.elem_kind(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let desc = src_res
            .get_type(cx.ctx)
            .deref(cx.ctx)
            .downcast_ref::<JavaRefType>()
            .expect("java.new_array yields a reference")
            .descriptor()
            .to_owned();
        cx.assert_loadable(&desc);
        let arr = cx.array_layout(&desc);
        let alloc = JrtAllocArrayOp::new(cx.ctx, arr.meta_symbol.clone(), len, kind.byte_size());
        cx.emit_and_bind(src_res, alloc);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        let ty = self.get_result(ctx).get_type(ctx);
        let ty = ty.deref(ctx);
        let array = ty
            .downcast_ref::<JavaRefType>()
            .expect("java.new_array yields a reference");
        missing_type(names.metadata, array.descriptor())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaMultiNewArrayOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let counts = cx.operands(self);
        let desc = self.descriptor(cx.ctx);
        cx.assert_loadable(&desc);
        let meta = cx.array_layout(&desc).meta_symbol.clone();
        let src_res = self.get_result(cx.ctx);
        let alloc = JrtMultiNewArrayOp::new(cx.ctx, meta, counts);
        cx.emit_and_bind(src_res, alloc);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        missing_type(names.metadata, &self.descriptor(ctx))
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaArrayLengthOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let arr = cx.operand(self, 0);
        let nonnull = self.is_nonnull(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let len = JrtArrayLengthOp::new(cx.ctx, arr);
        if nonnull {
            len.set_nonnull(cx.ctx, true);
        }
        cx.emit_and_bind(src_res, len);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaArrayGetOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let arr = cx.operand(self, 0);
        let idx = cx.operand(self, 1);
        let nonnull = self.is_nonnull(cx.ctx);
        let inbounds = self.is_inbounds(cx.ctx);
        let kind = self.elem_kind(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let load = JrtArrayLoadOp::new(cx.ctx, kind, arr, idx, ty);
        load.set_check_mode(cx.ctx, nonnull, inbounds);
        cx.emit_and_bind(src_res, load);
        Ok(())
    }
}

/// The element kind of the `bastore` `store`. One that could not name its array's kind
/// (`ByteOrBoolean`) takes it from the array value's type when that is `[Z` or `[B`, which the
/// verifier guarantees and which holds through the upcasts the lifter adds. A type of `Object`
/// leaves the run-time check.
fn known_byte_array_kind(ctx: &Context, kind: ElemKind, store: Ptr<Operation>) -> ElemKind {
    if kind != ElemKind::ByteOrBoolean {
        return kind;
    }
    let array = unwrap_upcast(ctx, store.deref(ctx).get_operand(0));
    let ty = array.get_type(ctx);
    match ty
        .deref(ctx)
        .downcast_ref::<JavaRefType>()
        .map(JavaRefType::descriptor)
    {
        Some("[Z") => ElemKind::Boolean,
        Some("[B") => ElemKind::Byte,
        _ => kind,
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaArraySetOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let arr = cx.operand(self, 0);
        let idx = cx.operand(self, 1);
        let val = cx.operand(self, 2);
        let nonnull = self.is_nonnull(cx.ctx);
        let inbounds = self.is_inbounds(cx.ctx);
        let kind = known_byte_array_kind(cx.ctx, self.elem_kind(cx.ctx), self.get_operation());
        let store = JrtArrayStoreOp::new(cx.ctx, kind, arr, idx, val);
        store.set_check_mode(cx.ctx, nonnull, inbounds);
        if kind == ElemKind::Ref && self.is_store_safe(cx.ctx) {
            store.clear_type_check(cx.ctx);
        }
        cx.emit(store);
        Ok(())
    }
}

// --- Static Fields ---

#[op_interface_impl]
impl LowerToJrt for JavaGetStaticOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let owner = self.owner(cx.ctx);
        let name = self.name(cx.ctx);
        let descriptor = self.descriptor(cx.ctx);
        let src_res = self.get_result(cx.ctx);
        let sym = resolve_static_field_global(
            cx.metadata,
            cx.defined_globals,
            &owner,
            &name,
            &descriptor,
        )
        .expect("a field gap() found no gap in resolves");
        let ty = lower_type(cx.ctx, src_res.get_type(cx.ctx));
        let nonnull = self.is_nonnull(cx.ctx);
        let load = JrtLoadGlobalOp::new(cx.ctx, sym.clone(), ty);
        let load_ptr = load.get_operation();
        cx.emit_and_bind(src_res, load);
        if nonnull {
            let value = load_ptr.deref(cx.ctx).get_result(0);
            let check = JrtNonnullFieldCheckOp::new(cx.ctx, value, sym);
            cx.emit(check);
        }
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        resolve_static_field_global(
            names.metadata,
            names.globals,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
        .err()
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaPutStaticOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let owner = self.owner(cx.ctx);
        let name = self.name(cx.ctx);
        let descriptor = self.descriptor(cx.ctx);
        let sym = resolve_static_field_global(
            cx.metadata,
            cx.defined_globals,
            &owner,
            &name,
            &descriptor,
        )
        .expect("a field gap() found no gap in resolves");
        let val = cx.operand(self, 0);
        let store = JrtStoreGlobalOp::new(cx.ctx, sym, val);
        cx.emit(store);
        Ok(())
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        resolve_static_field_global(
            names.metadata,
            names.globals,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
        .err()
    }
}

// --- Calls ---

impl LowerCx<'_> {
    fn callable_funcs(&self) -> CallableFuncs<'_> {
        CallableFuncs {
            defined: self.defined_funcs,
            removed: self.removed_funcs,
        }
    }

    /// Emits the lowered form of a call. `receiver_check` is whether a direct call must check
    /// its receiver for null, and `nonnull` is the call's proven-nonnull flag.
    fn emit_call(
        &mut self,
        src_op: Ptr<Operation>,
        target: CallTarget,
        receiver_check: bool,
        nonnull: bool,
    ) -> Result<(), CompilerError> {
        let args: Vec<Value> = src_op
            .deref(self.ctx)
            .operands()
            .collect::<Vec<_>>()
            .into_iter()
            .map(|v| self.value_map[&v])
            .collect();
        let res_ty = first_result_type(self.ctx, src_op).map(|t| lower_type(self.ctx, t));
        let has_res = res_ty.is_some();
        self.calls.push(target.clone());
        match target {
            CallTarget::Inline(inline) => self.emit_inline_call(src_op, inline, &args, nonnull),
            CallTarget::Erased => {
                // The call does nothing, but a receiver not known to be non-null still throws.
                if receiver_check {
                    let check = JrtNullCheckOp::new(self.ctx, args[0]);
                    self.emit(check);
                }
            }
            CallTarget::Runtime("jrt_concat") => {
                let source = Operation::get_op::<JavaInvokeStaticOp>(src_op, self.ctx)
                    .expect("concat is static");
                let call = crate::jrt_dialect::JrtConcatOp::new(
                    self.ctx,
                    source.descriptor(self.ctx),
                    args,
                );
                let call_ptr = call.get_operation();
                self.emit_call_result(src_op, call, true);
                let method = self
                    .native_nonnull_method(src_op)
                    .expect("a concatenation returns non-null");
                let result = call_ptr.deref(self.ctx).get_result(0);
                let check = JrtNonnullResultCheckOp::new(self.ctx, result, method);
                self.emit(check);
            }
            CallTarget::Runtime(sym) => {
                let call = JrtCallRuntimeOp::new(self.ctx, sym, args, res_ty);
                let call_ptr = call.get_operation();
                self.emit_call_result(src_op, call, has_res);
                if has_res && let Some(method) = self.native_nonnull_method(src_op) {
                    let result = call_ptr.deref(self.ctx).get_result(0);
                    let check = JrtNonnullResultCheckOp::new(self.ctx, result, method);
                    self.emit(check);
                }
            }
            CallTarget::CurrentThread => {
                let load = JrtCurrentThreadOp::new(self.ctx);
                self.emit_call_result(src_op, load, has_res);
            }
            CallTarget::ExceptionInit(init) => {
                let mut args = args;
                args.truncate(init.arg_count);
                let call = JrtCallRuntimeOp::new(self.ctx, init.runtime_sym, args, None);
                self.emit(call);
            }
            CallTarget::Direct(sym) => {
                let call = JrtCallOp::new(self.ctx, sym, args, res_ty);
                if receiver_check {
                    call.set_check_receiver_null(self.ctx, true);
                }
                self.emit_call_result(src_op, call, has_res);
            }
            CallTarget::VTable { slot, .. } => {
                let call = JrtVTableCallOp::new(self.ctx, slot, args, res_ty);
                if nonnull {
                    call.set_nonnull(self.ctx, true);
                }
                self.emit_call_result(src_op, call, has_res);
            }
            CallTarget::ITable {
                interface, slot, ..
            } => {
                let meta = self.interface_meta(&interface);
                let call = JrtITableCallOp::new(self.ctx, meta, slot, args, res_ty);
                if nonnull {
                    call.set_nonnull(self.ctx, true);
                }
                self.emit_call_result(src_op, call, has_res);
            }
            CallTarget::Unresolved(kind) => {
                panic!("lowering a call gap() found no gap in: {kind:?}")
            }
        }
        Ok(())
    }

    /// The mangled symbol of the method `src_op` calls, when it is a native method whose result
    /// the null-check pass trusts to be non-null.
    fn native_nonnull_method(&mut self, src_op: Ptr<Operation>) -> Option<String> {
        let (metadata, targets) = (self.metadata, &mut *self.call_targets);
        with_call(self.ctx, src_op, |owner, name, descriptor, kind| {
            matches!(
                targets.callee(metadata, owner, name, descriptor, kind),
                Callee::NonnullNative
            )
            .then(|| mangle_method_symbol(owner, name, descriptor))
        })
        .flatten()
    }

    fn emit_inline_call(
        &mut self,
        src_op: Ptr<Operation>,
        inline: InlineStringCall,
        args: &[Value],
        nonnull: bool,
    ) {
        let orig_res = src_op.deref(self.ctx).get_result(0);
        match inline {
            InlineStringCall::Length => {
                let len = JrtArrayLengthOp::new(self.ctx, args[0]);
                if nonnull {
                    len.set_nonnull(self.ctx, true);
                }
                self.emit_and_bind(orig_res, len);
            }
            InlineStringCall::IsEmpty => {
                let len = JrtArrayLengthOp::new(self.ctx, args[0]);
                if nonnull {
                    len.set_nonnull(self.ctx, true);
                }
                let len_val = len.get_result(self.ctx);
                self.emit(len);
                let zero = JrtConstI32Op::new(self.ctx, 0);
                let zero_val = zero.get_result(self.ctx);
                self.emit(zero);
                let cmp = JrtICmpOp::new(self.ctx, JavaCmpPred::Eq, len_val, zero_val);
                self.emit_and_bind(orig_res, cmp);
            }
            InlineStringCall::CharAt => {
                let ty = lower_type(self.ctx, orig_res.get_type(self.ctx));
                let load = JrtArrayLoadOp::new(self.ctx, ElemKind::Char, args[0], args[1], ty);
                load.set_check_mode(self.ctx, nonnull, false);
                load.set_reads_string_units(self.ctx);
                self.emit_and_bind(orig_res, load);
            }
            InlineStringCall::HashCode => {
                let hash = JrtStringHashCodeOp::new(self.ctx, args[0]);
                if nonnull {
                    hash.set_nonnull(self.ctx, true);
                }
                self.emit_and_bind(orig_res, hash);
            }
        }
    }
}

/// A `java` call op, which names the method it calls.
trait CallOp {
    fn target(&self, ctx: &Context, names: &Names<'_>) -> CallTarget;
}

impl CallOp for JavaInvokeStaticOp {
    fn target(&self, ctx: &Context, names: &Names<'_>) -> CallTarget {
        classify_static(
            names.metadata,
            &names.funcs,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInvokeStaticOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let target = self.target(cx.ctx, &cx.names());
        cx.emit_call(self.get_operation(), target, false, false)
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        self.target(ctx, names).into_gap()
    }
}

impl CallOp for JavaInvokeSpecialOp {
    fn target(&self, ctx: &Context, names: &Names<'_>) -> CallTarget {
        classify_special(
            names.metadata,
            &names.funcs,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInvokeSpecialOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let target = self.target(cx.ctx, &cx.names());
        let check_null = self.checks_receiver_null(cx.ctx);
        if self.receiver_proven_nonnull(cx.ctx) {
            let receiver = cx.operand(self, 0);
            let check = JrtNonnullFoldCheckOp::for_receiver(cx.ctx, receiver);
            cx.emit(check);
        }
        cx.emit_call(self.get_operation(), target, check_null, false)
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        self.target(ctx, names).into_gap()
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaDispatchCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let receiver = cx.operand(self, 0);
        let check = JrtDispatchCheckOp::new(cx.ctx, receiver, self.call(cx.ctx));
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaNonnullFoldCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.checks_class_word(self.get_operation()) {
            return Ok(());
        }
        let value = cx.operand(self, 0);
        let check = if self.checks_receiver(cx.ctx) {
            JrtNonnullFoldCheckOp::for_receiver(cx.ctx, value)
        } else {
            JrtNonnullFoldCheckOp::new(cx.ctx, value)
        };
        cx.emit(check);
        Ok(())
    }
}

fn lower_type_test_target(cx: &LowerCx<'_>, target: &str) -> TypeTestTarget {
    cx.assert_loadable(target);
    let layout = cx.layout;
    if let Some(iface) = layout.asked_interface(target) {
        TypeTestTarget::Interface {
            interface_id: iface.interface_id,
        }
    } else if let Some(arr) = layout.array(target) {
        TypeTestTarget::Array {
            meta: arr.meta_symbol.clone(),
        }
    } else {
        let cls = layout
            .class(target)
            .unwrap_or_else(|| panic!("type test target {target} has no layout"));
        let (euler_in, euler_out) = cls.subtype_interval();
        TypeTestTarget::Class {
            euler_in,
            euler_out,
        }
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCastProofCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let obj = cx.operand(self, 0);
        let target = lower_type_test_target(cx, &self.target(cx.ctx));
        let check = JrtCastProofCheckOp::new(cx.ctx, obj, target);
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInitClassCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let check = JrtInitClassCheckOp::new(cx.ctx, self.class_name(cx.ctx));
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInstanceOfFoldCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let obj = cx.operand(self, 0);
        let target = lower_type_test_target(cx, &self.target(cx.ctx));
        let expected = self.expected(cx.ctx);
        let check = JrtInstanceOfFoldCheckOp::new(cx.ctx, obj, target, expected);
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaParamFactCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.checks_class_word(self.get_operation()) {
            return Ok(());
        }
        let value = cx.operand(self, 0);
        let check = JrtNonnullParamCheckOp::new(cx.ctx, value, self.param(cx.ctx));
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaFieldFactCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let owner = self.owner(cx.ctx);
        let name = self.name(cx.ctx);
        let descriptor = self.descriptor(cx.ctx);
        let field_layout = resolve_field_layout(cx.metadata, cx.layout, &owner, &name, &descriptor)
            .expect("a field with a fact has a layout");
        let obj = cx.operand(self, 0);
        let key = FieldKey::resolve(cx.metadata, &owner, &name, &descriptor, false)
            .expect("a field with a fact resolves");
        let check = JrtFieldFactCheckOp::new(cx.ctx, obj, field_layout.offset, key.display_name());
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaFieldValueFactCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.checks_class_word(self.get_operation()) {
            return Ok(());
        }
        let value = cx.operand(self, 0);
        let check = JrtNonnullFieldCheckOp::new(cx.ctx, value, self.field(cx.ctx));
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaLoadCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let used = cx.operand(self, 0);
        let source = self.get_operation().deref(cx.ctx).get_operand(0);
        let ty = lower_type(cx.ctx, source.get_type(cx.ctx));
        // The load's operands were dereferenced where it stood, so it needs no check of them: a
        // wrong fact faults rather than throwing.
        let (load, what) = match self.location(cx.ctx) {
            CheckedLocation::Field {
                owner,
                name,
                descriptor,
            } => {
                let layout =
                    resolve_field_layout(cx.metadata, cx.layout, &owner, &name, &descriptor)
                        .expect("a field that was loaded has a layout");
                let obj = cx.operand(self, 1);
                let load = JrtLoadFieldOp::new(cx.ctx, obj, layout.offset, layout.kind, ty);
                load.set_nonnull(cx.ctx, true);
                let load_op = load.get_operation();
                cx.emit(load);
                (load_op, format!("field {owner}.{name}"))
            }
            CheckedLocation::Static {
                owner,
                name,
                descriptor,
            } => {
                let sym = resolve_static_field_global(
                    cx.metadata,
                    cx.defined_globals,
                    &owner,
                    &name,
                    &descriptor,
                )
                .expect("a static field that was loaded has a global");
                let load = JrtLoadGlobalOp::new(cx.ctx, sym, ty);
                let load_op = load.get_operation();
                cx.emit(load);
                (load_op, format!("static field {owner}.{name}"))
            }
            CheckedLocation::Element(kind) => {
                let array = cx.operand(self, 1);
                let index = cx.operand(self, 2);
                let load = JrtArrayLoadOp::new(cx.ctx, kind, array, index, ty);
                load.set_check_mode(cx.ctx, true, true);
                let load_op = load.get_operation();
                cx.emit(load);
                (load_op, "an array element".to_owned())
            }
        };
        let loaded = load.deref(cx.ctx).get_result(0);
        let check = JrtLoadCheckOp::new(cx.ctx, loaded, used, what);
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaNonnullReturnCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.checks_class_word(self.get_operation()) {
            return Ok(());
        }
        let value = cx.operand(self, 0);
        let check = JrtNonnullResultCheckOp::new(cx.ctx, value, self.method(cx.ctx));
        cx.emit(check);
        Ok(())
    }
}

impl CallOp for JavaInvokeVirtualOp {
    fn target(&self, ctx: &Context, names: &Names<'_>) -> CallTarget {
        classify_virtual(
            names.metadata,
            names.layout,
            &names.funcs,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInvokeVirtualOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.class_words.ops.contains(&self.get_operation()) {
            lower_class_word_call(cx, self.get_operation());
            return Ok(());
        }
        let owner = self.owner(cx.ctx);
        cx.assert_loadable(&owner);
        let target = self.target(cx.ctx, &cx.names());
        let nonnull = self.is_nonnull(cx.ctx);
        cx.emit_call(self.get_operation(), target, !nonnull, nonnull)
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        self.target(ctx, names).into_gap()
    }
}

impl CallOp for JavaInvokeInterfaceOp {
    fn target(&self, ctx: &Context, names: &Names<'_>) -> CallTarget {
        classify_interface(
            names.metadata,
            names.layout,
            &names.funcs,
            &self.owner(ctx),
            &self.name(ctx),
            &self.descriptor(ctx),
        )
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaInvokeInterfaceOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        if cx.class_words.ops.contains(&self.get_operation()) {
            lower_class_word_call(cx, self.get_operation());
            return Ok(());
        }
        let owner = self.owner(cx.ctx);
        cx.assert_loadable(&owner);
        let target = self.target(cx.ctx, &cx.names());
        let nonnull = self.is_nonnull(cx.ctx);
        cx.emit_call(self.get_operation(), target, !nonnull, nonnull)
    }

    fn gap(&self, ctx: &Context, names: &Names<'_>) -> Option<FindingKind> {
        self.target(ctx, names).into_gap()
    }
}

/// The type of a class word. It is an integer, so the collector does not treat a word as a heap
/// root.
pub(super) fn class_word_type(ctx: &mut Context) -> TypeHandle {
    IntegerType::get(ctx, 64, Signedness::Unsigned).into()
}

/// Lowers a `getClass()` call that yields a class word: a load of the receiver's header, which
/// throws as the call does when the receiver is null.
fn lower_class_word_call(cx: &mut LowerCx<'_>, call: Ptr<Operation>) {
    assert_eq!(
        size_of::<usize>(),
        size_of::<u64>(),
        "class metadata load needs 64-bit pointers"
    );
    let receiver = cx.value_map[&call.deref(cx.ctx).get_operand(0)];
    let result = call.deref(cx.ctx).get_result(0);
    let word_ty = class_word_type(cx.ctx);
    let load = JrtLoadFieldOp::new(
        cx.ctx,
        receiver,
        u32::try_from(offset_of!(JrtObjectHeader, class_meta))
            .expect("object header offset fits in u32"),
        ElemKind::Long,
        word_ty,
    );
    cx.emit_and_bind(result, load);
}

#[op_interface_impl]
impl LowerToJrt for JavaNullCheckOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let object = cx.operand(self, 0);
        let nonnull = self.is_nonnull(cx.ctx);
        let check = JrtNullCheckOp::new(cx.ctx, object);
        if nonnull {
            check.set_nonnull(cx.ctx, true);
        }
        cx.emit(check);
        Ok(())
    }
}

// --- Monitors ---

/// The lifter accepts only structured locking, so every exit releases a monitor its own thread
/// entered. Both instructions start with the null check JVMS §6.5 requires.
///
/// With one thread ([`JavaThreads::One`]) no monitor can be held by another, so the null check
/// is all, and `synchronized` methods need no code. With tasks, `enter` takes the lock and can
/// switch, and `exit` releases it.
fn lower_monitor(cx: &mut LowerCx<'_>, object: Value, enter: bool) {
    let check = JrtNullCheckOp::new(cx.ctx, object);
    cx.emit(check);
    match cx.java_threads {
        JavaThreads::One => {}
        JavaThreads::Cooperative if enter => {
            let op = JrtMonitorEnterOp::new(cx.ctx, object);
            cx.emit(op);
        }
        JavaThreads::Cooperative => {
            let op = JrtMonitorExitOp::new(cx.ctx, object);
            cx.emit(op);
        }
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaMonitorEnterOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let object = cx.operand(self, 0);
        lower_monitor(cx, object, true);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaMonitorExitOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let object = cx.operand(self, 0);
        lower_monitor(cx, object, false);
        Ok(())
    }
}

// --- Exceptions ---

#[op_interface_impl]
impl LowerToJrt for JavaThrowOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let exc = cx.operand(self, 0);
        let throw_op = JrtThrowOp::new(cx.ctx, exc);
        cx.emit(throw_op);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCatchExceptionOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let src_res = self.get_result(cx.ctx);
        let catch_op = JrtCatchExceptionOp::new(cx.ctx);
        cx.emit_and_bind(src_res, catch_op);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaClearExceptionOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let clear = JrtClearExceptionOp::new(cx.ctx);
        cx.emit(clear);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaPollSignalOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let poll = JrtPollSignalOp::new(cx.ctx);
        cx.emit(poll);
        Ok(())
    }
}

/// A program entry only marks where a poll must stand, which lowering checks before it lowers
/// anything. It runs nothing.
#[op_interface_impl]
impl LowerToJrt for JavaProgramEntryOp {
    fn lower(&self, _cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCheckExceptionOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let normal_bb = cx.successor(self, 0);
        let unwind_bb = cx.successor(self, 1);
        let check = JrtCheckExceptionOp::new(cx.ctx, normal_bb, unwind_bb);
        cx.emit(check);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaUnwindReturnOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let unwind = JrtUnwindReturnOp::new(cx.ctx);
        cx.emit(unwind);
        Ok(())
    }
}

// --- Control Flow ---

#[op_interface_impl]
impl LowerToJrt for JavaBrOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let target = cx.successor(self, 0);
        let args = cx.operands(self);
        let br = JrtBrOp::new(cx.ctx, target, args);
        cx.emit(br);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaCondBrOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let cond = cx.operand(self, 0);
        let true_bb = cx.successor(self, 0);
        let false_bb = cx.successor(self, 1);
        let true_args: Vec<Value> = self
            .successor_operands(cx.ctx, 0)
            .into_iter()
            .map(|v| cx.value_map[&v])
            .collect();
        let false_args: Vec<Value> = self
            .successor_operands(cx.ctx, 1)
            .into_iter()
            .map(|v| cx.value_map[&v])
            .collect();
        let br = JrtCondBrOp::new(cx.ctx, cond, true_bb, true_args, false_bb, false_args);
        cx.emit(br);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaSwitchOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let key = cx.operand(self, 0);
        let case_keys = self.case_keys(cx.ctx);
        let succs: Vec<Ptr<BasicBlock>> = self.get_operation().deref(cx.ctx).successors().collect();
        let default_bb = cx.bb_map[&succs[0]];
        let cases: Vec<(i32, Ptr<BasicBlock>)> = case_keys
            .into_iter()
            .zip(succs.into_iter().skip(1))
            .map(|(k, b)| (k, cx.bb_map[&b]))
            .collect();
        let stack_args: Vec<Value> = self
            .successor_operands(cx.ctx, 0)
            .into_iter()
            .map(|v| cx.value_map[&v])
            .collect();
        let sw = JrtSwitchOp::new(cx.ctx, key, default_bb, cases, stack_args);
        cx.emit(sw);
        Ok(())
    }
}

#[op_interface_impl]
impl LowerToJrt for JavaReturnOp {
    fn lower(&self, cx: &mut LowerCx<'_>) -> Result<(), CompilerError> {
        let val = if self.get_operation().deref(cx.ctx).get_num_operands() == 1 {
            Some(cx.operand(self, 0))
        } else {
            None
        };
        let ret = JrtReturnOp::new(cx.ctx, val);
        cx.emit(ret);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brolga_frontend::java_dialect::{JavaClassDeclOp, JavaStaticFieldOp};
    use pliron::op::op_impls_static;

    #[test]
    fn all_executable_java_ops_implement_lower_to_jrt() {
        assert!(op_impls_static::<JavaConstIntOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstLongOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstFloatOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstDoubleOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstNullOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstStringOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstClassOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaConstPrimitiveClassOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaUpcastOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaLocalLoadOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaLocalStoreOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaBinOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaUnaryOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNativeLoadOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNativeStoreOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaViewLoadOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaViewStoreOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCCallOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaICmpOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaRefCmpOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNewOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInitClassOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaEnumLabelOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaGetFieldOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaPutFieldOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInstanceOfOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCheckCastOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNewArrayOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaMultiNewArrayOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaArrayLengthOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNullCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaMonitorEnterOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaMonitorExitOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaDispatchCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNonnullFoldCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaNonnullReturnCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCastProofCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInstanceOfFoldCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInitClassCheckOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaArrayGetOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaArraySetOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaGetStaticOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaPutStaticOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInvokeStaticOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInvokeSpecialOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInvokeVirtualOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaInvokeInterfaceOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaThrowOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCatchExceptionOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaClearExceptionOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaPollSignalOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaProgramEntryOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCheckExceptionOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaUnwindReturnOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaBrOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaCondBrOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaSwitchOp, dyn LowerToJrt>());
        assert!(op_impls_static::<JavaReturnOp, dyn LowerToJrt>());

        assert!(!op_impls_static::<JavaClassDeclOp, dyn LowerToJrt>());
        assert!(!op_impls_static::<JavaStaticFieldOp, dyn LowerToJrt>());
    }
}
