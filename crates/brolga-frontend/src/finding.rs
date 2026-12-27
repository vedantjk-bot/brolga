//! Structured compiler findings produced by the frontend and lowering.

use std::fmt;

use ristretto_classfile::{
    Constant, ReferenceKind,
    attributes::{Attribute, Instruction},
};
use serde::Serialize;

use crate::{FrontendError, MAX_CLASS_FILE_MAJOR, java_release, locking::LockingFault, shown_name};

/// The packages of Java SE that are outside `java/` and `javax/`. Libraries add packages beside
/// these, such as `org/w3c/dom/svg`, so each is matched whole.
const SE_ORG_PACKAGES: &[&str] = &[
    "org/ietf/jgss",
    "org/w3c/dom",
    "org/w3c/dom/bootstrap",
    "org/w3c/dom/events",
    "org/w3c/dom/ls",
    "org/w3c/dom/ranges",
    "org/w3c/dom/traversal",
    "org/w3c/dom/views",
    "org/xml/sax",
    "org/xml/sax/ext",
    "org/xml/sax/helpers",
];

/// Returns true if a JVM internal class name belongs to the JDK: `java/`, `javax/`, `jdk/`, or
/// a Java SE package under `org/`.
pub fn is_jdk_class(class_name: &str) -> bool {
    class_name.starts_with("java/")
        || class_name.starts_with("javax/")
        || class_name.starts_with("jdk/")
        || class_name
            .rsplit_once('/')
            .is_some_and(|(package, _)| SE_ORG_PACKAGES.contains(&package))
}

/// Category telling the user who needs to act on a finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum FindingCategory {
    /// The compiler cannot compile this construct.
    Unsupported,
    /// Supported, and slow in any ahead-of-time compiler because information is hidden until run time.
    InherentlySlow,
    /// Supported, and slow only because this compiler lacks a known optimization.
    Unoptimized,
    /// An optimization exists and did not apply at this site.
    MissedHere,
    /// The build succeeds, and something in the input has no effect on the program.
    Ignored,
}

impl FindingCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "Unsupported",
            Self::InherentlySlow => "InherentlySlow",
            Self::Unoptimized => "Unoptimized",
            Self::MissedHere => "MissedHere",
            Self::Ignored => "Ignored",
        }
    }
}

impl fmt::Display for FindingCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// JVM invocation kind for an unresolved method call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
#[serde(rename_all = "lowercase")]
pub enum CallKind {
    Static,
    Special,
    Virtual,
    Interface,
}

impl CallKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Special => "special",
            Self::Virtual => "virtual",
            Self::Interface => "interface",
        }
    }
}

impl fmt::Display for CallKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Kind of constant pool entry rejected by `ldc` or bootstrap static arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
#[serde(tag = "kind")]
pub enum ConstantKind {
    MethodHandle,
    MethodType,
    Dynamic,
    Class,
    Module,
    Package,
    Other { tag: u8 },
}

impl ConstantKind {
    /// Classifies a constant pool entry from `ristretto_classfile`.
    pub fn from_constant(constant: Option<&Constant>) -> Self {
        match constant {
            Some(Constant::MethodHandle { .. }) => Self::MethodHandle,
            Some(Constant::MethodType(_)) => Self::MethodType,
            Some(Constant::Dynamic { .. }) => Self::Dynamic,
            Some(Constant::Class(_)) => Self::Class,
            Some(Constant::Module(_)) => Self::Module,
            Some(Constant::Package(_)) => Self::Package,
            Some(other) => Self::Other { tag: other.tag() },
            None => Self::Other { tag: 0 },
        }
    }

    pub const fn variant_name(self) -> &'static str {
        match self {
            Self::MethodHandle => "MethodHandle",
            Self::MethodType => "MethodType",
            Self::Dynamic => "Dynamic",
            Self::Class => "Class",
            Self::Module => "Module",
            Self::Package => "Package",
            Self::Other { .. } => "Other",
        }
    }
}

impl fmt::Display for ConstantKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other { tag } => write!(f, "Other(tag={tag})"),
            other => f.write_str(other.variant_name()),
        }
    }
}

/// How a `LambdaMetafactory` implementation handle disagrees with what it names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum ImplementationMismatch {
    /// The handle calls on a receiver and the method is static.
    MethodIsStatic,
    /// The handle calls a static method and the method is not.
    MethodIsInstance,
    /// The handle, or its constant pool entry, needs a class.
    OwnerIsInterface,
    /// The handle, or its constant pool entry, needs an interface.
    OwnerIsClass,
    /// A constructor handle names other than `<init>`, or another handle names an initializer.
    Name,
}

/// The part of a `LambdaMetafactory` call site that has the wrong number of parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum LambdaPart {
    /// Counted against the interface method's parameters.
    InstantiatedType,
    /// Counted against the interface method's parameters.
    Bridge,
    /// Counted against the captured values and the interface method's parameters, with the
    /// receiver counted as a parameter.
    Implementation,
}

/// JVM `CONSTANT_MethodHandle` reference kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum MethodHandleKind {
    GetField,
    GetStatic,
    PutField,
    PutStatic,
    InvokeVirtual,
    InvokeStatic,
    InvokeSpecial,
    NewInvokeSpecial,
    InvokeInterface,
}

impl MethodHandleKind {
    pub fn from_reference_kind(kind: &ReferenceKind) -> Self {
        match kind {
            ReferenceKind::GetField => Self::GetField,
            ReferenceKind::GetStatic => Self::GetStatic,
            ReferenceKind::PutField => Self::PutField,
            ReferenceKind::PutStatic => Self::PutStatic,
            ReferenceKind::InvokeVirtual => Self::InvokeVirtual,
            ReferenceKind::InvokeStatic => Self::InvokeStatic,
            ReferenceKind::InvokeSpecial => Self::InvokeSpecial,
            ReferenceKind::NewInvokeSpecial => Self::NewInvokeSpecial,
            ReferenceKind::InvokeInterface => Self::InvokeInterface,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GetField => "GetField",
            Self::GetStatic => "GetStatic",
            Self::PutField => "PutField",
            Self::PutStatic => "PutStatic",
            Self::InvokeVirtual => "InvokeVirtual",
            Self::InvokeStatic => "InvokeStatic",
            Self::InvokeSpecial => "InvokeSpecial",
            Self::NewInvokeSpecial => "NewInvokeSpecial",
            Self::InvokeInterface => "InvokeInterface",
        }
    }
}

impl fmt::Display for MethodHandleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured reason a construct produced a finding.
///
/// Two findings with equal `FindingKind` represent the same distinct gap for ranking.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
#[serde(tag = "type")]
pub enum FindingKind {
    /// A reachable class declares a finalizer that this compiler never invokes.
    FinalizerNeverRuns { class: String },
    /// A JVM bytecode instruction the lifter does not implement.
    UnsupportedInstruction { opcode: u8, mnemonic: String },
    /// A constant pool entry kind the lifter does not support in `ldc` or bootstrap arguments.
    UnsupportedConstant {
        #[serde(rename = "constant_kind")]
        kind: ConstantKind,
    },
    /// An `invokedynamic` or `Constant::Dynamic` bootstrap method the frontend does not implement.
    UnsupportedBootstrap {
        owner: String,
        name: String,
        descriptor: String,
    },
    /// A `java/lang/runtime/ObjectMethods.bootstrap` target method name other than
    /// `equals`, `hashCode`, or `toString`.
    UnsupportedObjectMethodsTarget { method_name: String },
    /// A `CONSTANT_MethodHandle` reference kind not supported in a `LambdaMetafactory` or
    /// `ObjectMethods` bootstrap argument.
    UnsupportedMethodHandleKind {
        #[serde(rename = "handle_kind")]
        kind: MethodHandleKind,
    },
    /// A `LambdaMetafactory` call site where a type of one part cannot stand for the type of
    /// another (`V` for a missing return value): the instantiated type against the interface
    /// method's or a bridge's, a captured value or argument against the implementation's
    /// parameter, or the implementation's return. The JVM rejects it when the call site links.
    UnadaptableLambdaType { from: String, to: String },
    /// A `LambdaMetafactory` call site whose result or marker type is not an interface. The JVM
    /// rejects it when the call site links.
    LambdaNonInterface { class: String },
    /// A `LambdaMetafactory` implementation handle of the wrong kind for what it names. The JVM
    /// rejects it when the call site links.
    LambdaImplementationMismatch {
        handle_kind: MethodHandleKind,
        owner: String,
        name: String,
        descriptor: String,
        mismatch: ImplementationMismatch,
    },
    /// A `LambdaMetafactory` call site whose method types disagree on the number of
    /// parameters. The JVM rejects it when the call site links.
    LambdaParameterCount {
        part: LambdaPart,
        expected: usize,
        found: usize,
    },
    /// A class or interface referenced directly without a member (`new`, `checkcast`, or class
    /// literal) that is neither in the input nor built into the compiler.
    UnresolvedClass { class: String },
    /// A method called on a class that has no implementation or runtime intrinsic.
    /// When `missing_class` is `Some`, that class (either `owner` or a missing ancestor in its
    /// hierarchy) is absent from the input and compiler built-ins.
    UnresolvedMethod {
        call_kind: CallKind,
        owner: String,
        name: String,
        descriptor: String,
        missing_class: Option<String>,
    },
    /// A call that runs, or can dispatch to, a `native` method outside the class library.
    /// There is no JNI, so nothing implements it. `owner` is the class that declares it.
    NativeMethod {
        owner: String,
        name: String,
        descriptor: String,
    },
    /// A field accessed on a class that is not declared on that class or its superclasses.
    /// When `missing_class` is `Some`, that class (either `owner` or a missing ancestor in its
    /// hierarchy) is absent from the input and compiler built-ins.
    UnresolvedField {
        owner: String,
        name: String,
        descriptor: String,
        is_static: bool,
        missing_class: Option<String>,
    },
    /// A built-in exception constructor descriptor not handled by the runtime.
    UnsupportedExceptionConstructor { owner: String, descriptor: String },
    /// `new String(...)` whose uninitialized reference is stored in a local before the
    /// constructor runs, which javac never emits. The compiler builds a string in one call to a
    /// factory, so the reference must stay on the operand stack.
    StringConstructionThroughLocal,
    /// A method's `monitorenter` and `monitorexit` are not structured: each lock is not followed
    /// from its local to a matching exit on every path.
    UnstructuredLocking { fault: LockingFault },
    /// An object used before its constructor runs, other than by passing it along the operand
    /// stack. `javac` never emits one. The verifier refuses a use other than the object's own
    /// constructor (JVMS 4.10.1.9), but accepts a local that holds the reference before the
    /// constructor runs (JVMS 4.10.1.2), and the compiler declines that one too, because the
    /// null-check pass relies on a field read never seeing an object its constructor has not
    /// run on.
    ObjectUsedBeforeConstructor { class: String },
    /// A class file defines a class the compiler supplies itself, such as `java/lang/Object`.
    RedefinesBuiltinClass { class: String },
    /// Two class files define the same class, such as a program's own `java/lang/String`
    /// beside the standard library's.
    DuplicateClass { class: String },
    /// A class is its own superclass or superinterface through a chain of class files. javac
    /// cannot write one; the JVM refuses it with `ClassCircularityError`.
    CircularHierarchy { class: String },
    /// The class path defines a class in a package only the standard library may use: `java/`,
    /// which the JVM refuses with `SecurityException`, or the compiler's runtime glue package.
    /// A trace would print such a class's frames as library frames.
    ReservedPackage { class: String },
    /// The class path holds a file for `class` that no JVM would load it from. A file the
    /// program does not need is not reported.
    UnusableClassFile {
        class: String,
        /// The file, as `dir/pkg/Name.class` or `jar!pkg/Name.class`.
        file: String,
        reason: UnusableReason,
    },
    /// A class of the program refers to `target`, a class in the compiler's runtime glue package.
    /// No JVM has that class, so the program would stop there with `NoClassDefFoundError`.
    ReservedPackageReference { class: String, target: String },
    /// A class of the program declares a method the standard library adds to a JDK type, which
    /// the program's method would override.
    ReservedMethodName { class: String, method: String },
    /// A class file javac wrote with `--enable-preview` (minor version 65535, JVMS 4.1). Preview
    /// features change what bytecode means, so the compiler refuses such a class rather than
    /// read it with the meaning of a release it was not written for.
    PreviewClassFile {
        class: String,
        major: u16,
        minor: u16,
    },
    /// A class file of a later release than the compiler reads
    /// ([`MAX_CLASS_FILE_MAJOR`](crate::MAX_CLASS_FILE_MAJOR)), which the JVM of that newest
    /// release refuses with `UnsupportedClassVersionError`.
    NewerClassFile {
        class: String,
        major: u16,
        minor: u16,
        /// The jar or folder on the class path that holds the class file, when it came from one.
        #[serde(skip_serializing_if = "Option::is_none", default)]
        source: Option<String>,
    },
    /// `ServiceLoader.load` with a service that is not a class literal. The compiler resolves
    /// services from the class path at compile time, so it must know the class.
    DynamicServiceLoad { descriptor: String },
    /// `Lookup.findStatic` or `findVirtual` whose class the bytecode does not name. The compiler
    /// resolves lookups at compile time, so a class only known at run time cannot be served.
    DynamicMethodLookup { method: String },
    /// A method reference to `MethodHandles.lookup`, `findStatic` or `findVirtual`, each of
    /// which the compiler answers where it is called.
    MethodLookupReference { method: String },
    /// A `provides` of a `module-info.class` on the class path, for a service the program can
    /// load, whose provider no `META-INF/services` file lists. `ServiceLoader` does not find it,
    /// on the class path of a JVM or in the built program, though a JVM running the module path
    /// would. `source` is the folder or jar holding the descriptor. Class files named as
    /// arguments are not on the class path, so their descriptors are not read.
    UnreadModuleProvides {
        source: String,
        module: String,
        service: String,
        provider: String,
        remedy: ProvidesRemedy,
    },
    /// `System.getLogger` while the class path lists a `System.LoggerFinder` provider. The JVM
    /// gets the logger from the provider, which the compiler cannot do.
    ListedLoggerFinder,
    /// A qualified enum label of a pattern `switch` whose class does not have the enum shape the
    /// compiler's label matching relies on (`EnumLabelDefect`).
    UnsupportedEnumLabel {
        class: String,
        constant: String,
        defect: EnumLabelDefect,
    },
    /// A reachable call can select no method to run on instances of `class`, and a superclass
    /// or superinterface from this class library takes part, so the JDK's library may provide a
    /// method this one lacks. `owner` is the class or interface whose method the call resolves
    /// to. When only program classes take part, the class path itself is inconsistent and the
    /// call throws the JVM's linkage error instead.
    MissingImplementation {
        class: String,
        owner: String,
        name: String,
        descriptor: String,
    },
    /// A `new` names `class`, a class library type that is abstract or an interface here. The
    /// program was compiled against a JDK whose `class` is concrete, which this library lacks.
    /// A program class that is abstract makes the `new` throw `InstantiationError` instead.
    AbstractLibraryClass { class: String },
    /// A reachable method of, or reference to, a class whose superclass is an interface, or
    /// whose superinterface is a class, directly or through a supertype. Such classes were
    /// compiled at different times, and the JVM refuses to load them (JVMS 5.3.5).
    WrongSupertype(WrongSupertype),
    /// A reachable method of, or reference to, a class with a supertype the program lacks,
    /// directly or through a supertype. The JVM throws `NoClassDefFoundError` when it loads
    /// such a class (JVMS 5.3.5). A missing interface of the JDK does not count, because the
    /// JDK has it and this class library does not. A missing superclass of the JDK counts,
    /// since a class cannot be laid out without it, though the JVM would load the class.
    MissingSupertype(MissingSupertype),
    /// A reachable method of, or reference to, a class whose superclass is `java/lang/Class`,
    /// which is final, or which names no superclass, or a subtype of such a class. javac writes
    /// neither, and the JVM refuses to load both.
    UnloadableSuperclass(UnloadableSuperclass),
    /// A use of a class or member that the class using it may not access (JVMS 5.4.4), which
    /// takes classes compiled apart. The JVM throws `IllegalAccessError` or `VerifyError`.
    UnprovenAccess {
        owner: String,
        /// The member's name and descriptor, both `None` when the class itself is used.
        name: Option<String>,
        descriptor: Option<String>,
        /// The class that declares `owner` as a supertype, which the JVM therefore cannot load.
        subtype: Option<String>,
    },
    /// An `ObjectMethods`, `StringConcatFactory` or `SwitchBootstraps` call site whose bootstrap
    /// data do not fit its descriptor or its class. The compiler expands these sites itself, and
    /// the verifier does not check the data, so it refuses the class. The JVM fails to link most
    /// of these sites when they first run.
    BootstrapSiteMismatch { site: BootstrapMismatch },
    /// A bootstrap method with fewer static arguments than its factory's required parameters.
    /// The JVM rejects the call site when it links.
    MissingBootstrapArguments {
        owner: String,
        name: String,
        expected: usize,
        found: usize,
    },
    /// A `makeConcatWithConstants` recipe whose tags of one part are more or fewer than what the
    /// call site supplies for them. The JVM rejects the call site when it links.
    ConcatRecipeMismatch {
        part: ConcatPart,
        tags: usize,
        supplied: usize,
    },
    /// A string concatenation call site whose descriptor takes more argument slots than
    /// `StringConcatFactory` accepts (`longs` and `double`s take two). The JVM fails to link the
    /// call site, and `javac` splits a longer concatenation into several call sites.
    ConcatTooManySlots { slots: usize },
    /// A method descriptor or array class name that is not well formed (JVMS 4.3, 4.4.1). The
    /// JVM refuses the class with `ClassFormatError`.
    MalformedDescriptor { descriptor: String },
}

/// What the user can do about a provider that only a module descriptor names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum ProvidesRemedy {
    /// A `META-INF/services` file that lists it makes `ServiceLoader` find it.
    ServiceFile,
    /// The class path cannot instantiate it, as with a class whose only way in is a
    /// `public static provider()` method.
    UnusableOnClassPath,
    /// The compiler does not support providers of the service, listed or not.
    UnsupportedService,
}

/// How a bootstrap site's data disagree.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
#[serde(tag = "mismatch")]
pub enum BootstrapMismatch {
    /// The `ObjectMethods.bootstrap` handle is not a static call with the method's descriptor.
    BootstrapHandle {
        handle_kind: MethodHandleKind,
        descriptor: String,
    },
    /// `ObjectMethods.bootstrap` names another class than the one that holds the call site.
    RecordClass { class: String },
    /// The class that holds an `ObjectMethods` call site is not a record.
    NotARecord { class: String },
    /// An `ObjectMethods` call site whose descriptor is not its method's for the record.
    RecordCallSite {
        method_name: String,
        descriptor: String,
    },
    /// The name list and the getter handles do not have one entry for each record component.
    RecordComponentCount {
        components: usize,
        names: usize,
        getters: usize,
    },
    /// A getter handle that does not read an instance field the record declares, with the type
    /// of its component. `index` counts the getters from 0.
    RecordGetter {
        index: usize,
        owner: String,
        name: String,
        descriptor: String,
    },
    /// A concatenation call site that does not return a type a `String` can be assigned to.
    ConcatCallSite { descriptor: String },
    /// A switch call site that does not take a selector and an `int` and return an `int`, or an
    /// `enumSwitch` one whose selector is not a class.
    SwitchCallSite {
        method_name: String,
        descriptor: String,
    },
    /// A label that a primitive selector cannot be tested against. `label` counts from 0.
    SwitchLabel { label: usize, selector: String },
}

impl fmt::Display for BootstrapMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BootstrapHandle {
                handle_kind,
                descriptor,
            } => write!(
                f,
                "the bootstrap handle is {handle_kind} {descriptor}, not ObjectMethods.bootstrap's"
            ),
            Self::RecordClass { class } => write!(
                f,
                "ObjectMethods.bootstrap names `{class}`, which does not hold the call site"
            ),
            Self::NotARecord { class } => {
                write!(
                    f,
                    "ObjectMethods call site in `{class}`, which is not a record"
                )
            }
            Self::RecordCallSite {
                method_name,
                descriptor,
            } => write!(
                f,
                "ObjectMethods `{method_name}` call site has descriptor {descriptor}"
            ),
            Self::RecordComponentCount {
                components,
                names,
                getters,
            } => write!(
                f,
                "ObjectMethods.bootstrap has {names} names and {getters} getters for a record of \
                 {components} components"
            ),
            Self::RecordGetter {
                index,
                owner,
                name,
                descriptor,
            } => write!(
                f,
                "ObjectMethods getter {index}, {owner}.{name}:{descriptor}, does not read that \
                 record component"
            ),
            Self::ConcatCallSite { descriptor } => write!(
                f,
                "concatenation call site {descriptor} does not return a type that takes a String"
            ),
            Self::SwitchCallSite {
                method_name,
                descriptor,
            } => write!(f, "{method_name} call site has descriptor {descriptor}"),
            Self::SwitchLabel { label, selector } => write!(
                f,
                "switch label {label} cannot be tested against a selector of type {selector}"
            ),
        }
    }
}

/// The most argument slots `StringConcatFactory` links one call site with.
pub const CONCAT_SLOT_LIMIT: usize = 200;

/// What a concat recipe's tag takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum ConcatPart {
    /// A dynamic argument of the call site.
    Argument,
    /// A static constant argument of the bootstrap method.
    Constant,
}

/// Why an enum label's class lacks the shape label matching relies on. A label reads its
/// constant's field once the enum's constant table, a clone of the array `values()` returns,
/// exists. That read sees the constant because javac stores every constant before the array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum EnumLabelDefect {
    /// The class is not an `ACC_ENUM` class extending `java/lang/Enum`.
    NotEnum,
    /// The label's field is not an `ACC_ENUM` static field the class declares.
    NotConstant,
    /// The class has no static `values()` returning an array of itself.
    NoStaticValues,
    /// `values()` does more than return a clone of one static array field of the class.
    ValuesNotClone,
    /// `<clinit>` does not store that array field exactly once.
    ArrayNotStoredOnce,
    /// `<clinit>` does not store every enum constant exactly once, on every path before it
    /// stores the array field.
    ConstantAfterArray,
    /// `values()` or `<clinit>` has a branch the compiler cannot resolve, or a subroutine.
    UnreadableCode,
}

impl fmt::Display for EnumLabelDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotEnum => "the class is not an enum",
            Self::NotConstant => "the field is not one of its enum constants",
            Self::NoStaticValues => "it has no static values() method",
            Self::ValuesNotClone => "its values() does not return a clone of its constants array",
            Self::ArrayNotStoredOnce => {
                "its static initializer does not store the constants array exactly once"
            }
            Self::ConstantAfterArray => {
                "its static initializer does not store every constant before the constants array"
            }
            Self::UnreadableCode => {
                "its values() or static initializer has a branch the compiler cannot read"
            }
        })
    }
}

/// The supertype of a class that is a class where an interface belongs, or the reverse.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub struct WrongSupertype {
    /// The class that declares the supertype.
    pub class: String,
    pub supertype: String,
    pub edge: SupertypeEdge,
}

/// A supertype of a class that the program lacks.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub struct MissingSupertype {
    /// The class that declares the supertype.
    pub class: String,
    pub supertype: String,
    pub edge: SupertypeEdge,
}

/// A superclass declaration that no class may have.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub struct UnloadableSuperclass {
    /// The class that declares it.
    pub class: String,
    /// `None` when the class file names no superclass.
    pub superclass: Option<String>,
}

/// Why the JVM could not load a class. The same reason holds for each of its subtypes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadFailure {
    WrongSupertype(WrongSupertype),
    MissingSupertype(MissingSupertype),
    UnloadableSuperclass(UnloadableSuperclass),
    InaccessibleSupertype { class: String, supertype: String },
}

impl From<LoadFailure> for FindingKind {
    fn from(failure: LoadFailure) -> Self {
        match failure {
            LoadFailure::WrongSupertype(found) => Self::WrongSupertype(found),
            LoadFailure::MissingSupertype(found) => Self::MissingSupertype(found),
            LoadFailure::UnloadableSuperclass(found) => Self::UnloadableSuperclass(found),
            LoadFailure::InaccessibleSupertype { class, supertype } => Self::UnprovenAccess {
                owner: supertype,
                name: None,
                descriptor: None,
                subtype: Some(class),
            },
        }
    }
}

/// Why a class path file cannot supply a class.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
#[serde(tag = "type")]
pub enum UnusableReason {
    /// The bytes are not a class file.
    Malformed { detail: String },
    /// The file or jar entry cannot be read.
    Unreadable { detail: String },
    /// The file declares another class than its path names, in folder, name or case.
    Misplaced { declares: String },
}

/// Where a class names a supertype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub enum SupertypeEdge {
    /// As its superclass.
    Superclass,
    /// In its list of interfaces.
    Superinterface,
}

impl FindingKind {
    pub fn unsupported_instruction(instr: &Instruction) -> Self {
        let formatted = instr.to_string();
        let mnemonic = formatted
            .split_whitespace()
            .next()
            .expect("Instruction Display must produce a non-empty mnemonic")
            .to_owned();
        Self::UnsupportedInstruction {
            opcode: instr.code(),
            mnemonic,
        }
    }

    /// Returns the missing class name if this finding is caused by an absent class (directly or
    /// as the owner/ancestor of an unresolved member).
    pub fn missing_class(&self) -> Option<&str> {
        match self {
            Self::UnresolvedClass { class } => Some(class.as_str()),
            Self::MissingSupertype(missing) => Some(missing.supertype.as_str()),
            Self::UnresolvedMethod { missing_class, .. }
            | Self::UnresolvedField { missing_class, .. } => missing_class.as_deref(),
            _ => None,
        }
    }
}

impl fmt::Display for FindingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FinalizerNeverRuns { class } => {
                write!(
                    f,
                    "{class} overrides finalize(), but its finalizer never runs"
                )
            }
            Self::UnsupportedInstruction { opcode, mnemonic } => {
                write!(f, "unsupported instruction `{mnemonic}` (0x{opcode:02x})")
            }
            Self::UnsupportedConstant { kind } => {
                write!(f, "unsupported constant pool entry ({kind})")
            }
            Self::UnsupportedBootstrap {
                owner,
                name,
                descriptor,
            } => {
                write!(f, "unsupported bootstrap method {owner}.{name}{descriptor}")
            }
            Self::UnsupportedObjectMethodsTarget { method_name } => {
                write!(
                    f,
                    "unsupported ObjectMethods.bootstrap target `{method_name}`"
                )
            }
            Self::UnsupportedMethodHandleKind { kind } => {
                write!(f, "unsupported method handle kind `{kind}`")
            }
            Self::UnadaptableLambdaType { from, to } => {
                write!(f, "lambda cannot adapt `{from}` to `{to}`")
            }
            Self::LambdaNonInterface { class } => {
                write!(f, "lambda implements `{class}`, which is not an interface")
            }
            Self::LambdaImplementationMismatch {
                handle_kind,
                owner,
                name,
                descriptor,
                mismatch,
            } => {
                let problem = match mismatch {
                    ImplementationMismatch::MethodIsStatic => "names a static method",
                    ImplementationMismatch::MethodIsInstance => "names an instance method",
                    ImplementationMismatch::OwnerIsInterface => "treats an interface as a class",
                    ImplementationMismatch::OwnerIsClass => "treats a class as an interface",
                    ImplementationMismatch::Name => "cannot take that name",
                };
                write!(
                    f,
                    "lambda {handle_kind} handle `{owner}.{name}{descriptor}` {problem}"
                )
            }
            Self::LambdaParameterCount {
                part,
                expected,
                found,
            } => {
                let part = match part {
                    LambdaPart::InstantiatedType => "instantiated type",
                    LambdaPart::Bridge => "bridge type",
                    LambdaPart::Implementation => "implementation",
                };
                write!(
                    f,
                    "lambda {part} parameter count is {found}, expected {expected}"
                )
            }
            Self::UnresolvedClass { class } => write!(f, "unresolved class {class}"),
            Self::UnresolvedMethod {
                call_kind,
                owner,
                name,
                descriptor,
                missing_class,
            } => {
                write!(
                    f,
                    "unresolved {call_kind} method {owner}.{name}{descriptor}"
                )?;
                match missing_class.as_deref() {
                    Some(cls) if cls == owner => write!(f, " (missing class)"),
                    Some(cls) => write!(f, " (missing class {cls})"),
                    None => Ok(()),
                }
            }
            Self::NativeMethod {
                owner,
                name,
                descriptor,
            } => write!(
                f,
                "no implementation for native method {owner}.{name}{descriptor}; JNI is not \
                 supported"
            ),
            Self::UnresolvedField {
                owner,
                name,
                descriptor,
                is_static,
                missing_class,
            } => {
                let kind = if *is_static { "static" } else { "instance" };
                write!(f, "unresolved {kind} field {owner}.{name}:{descriptor}")?;
                match missing_class.as_deref() {
                    Some(cls) if cls == owner => write!(f, " (missing class)"),
                    Some(cls) => write!(f, " (missing class {cls})"),
                    None => Ok(()),
                }
            }
            Self::StringConstructionThroughLocal => {
                write!(
                    f,
                    "new String is stored in a local before its constructor runs"
                )
            }
            Self::UnstructuredLocking { fault } => {
                write!(f, "unstructured locking: {}", fault.describe())
            }
            Self::ObjectUsedBeforeConstructor { class } => {
                write!(f, "a new {class} is used before its constructor runs")
            }
            Self::DuplicateClass { class } => write!(f, "two class files define {class}"),
            Self::BootstrapSiteMismatch { site } => site.fmt(f),
            Self::MissingBootstrapArguments {
                owner,
                name,
                expected,
                found,
            } => write!(
                f,
                "{owner}.{name} takes at least {expected} bootstrap arguments, found {found}"
            ),
            Self::ConcatRecipeMismatch {
                part,
                tags,
                supplied,
            } => {
                let part = match part {
                    ConcatPart::Argument => "arguments",
                    ConcatPart::Constant => "constants",
                };
                write!(
                    f,
                    "string concatenation recipe takes {tags} {part}, the call site supplies \
                     {supplied}"
                )
            }
            Self::ConcatTooManySlots { slots } => write!(
                f,
                "string concatenation call site takes {slots} argument slots, the most \
                 StringConcatFactory accepts is {}",
                CONCAT_SLOT_LIMIT
            ),
            Self::MalformedDescriptor { descriptor } => write!(
                f,
                "malformed descriptor `{descriptor}`, which the JVM refuses with ClassFormatError"
            ),
            Self::CircularHierarchy { class } => write!(
                f,
                "{class} is in a circular chain of superclasses or superinterfaces, which the \
                 JVM refuses with ClassCircularityError"
            ),
            Self::ReservedPackage { class } => write!(
                f,
                "the class path defines {class} in a package reserved for the standard library"
            ),
            Self::UnusableClassFile {
                class,
                file,
                reason,
            } => match reason {
                UnusableReason::Malformed { detail } => write!(
                    f,
                    "{class} cannot be loaded: {file} is not a readable class file: {detail}"
                ),
                UnusableReason::Unreadable { detail } => {
                    write!(
                        f,
                        "{class} cannot be loaded: {file} cannot be read: {detail}"
                    )
                }
                UnusableReason::Misplaced { declares } => write!(
                    f,
                    "{class} cannot be loaded: {file} declares {declares}, which is only loaded \
                     from {declares}.class below a class path entry"
                ),
            },
            Self::ReservedPackageReference { class, target } => write!(
                f,
                "{class} refers to {target}, a class in a package reserved for the standard \
                 library, which the JVM does not have"
            ),
            Self::ReservedMethodName { class, method } => write!(
                f,
                "{class} declares {method}, a name reserved for the standard library"
            ),
            Self::NewerClassFile {
                class,
                major,
                minor,
                source,
            } => {
                write!(
                    f,
                    "{class} has been compiled by a more recent version of the Java Runtime \
                     (class file version {major}.{minor}), this version of brolgac only \
                     recognizes class file versions up to {MAX_CLASS_FILE_MAJOR}.0; the newest \
                     release supported is Java {}, so compile it with `javac --release {0}` or \
                     use a jar built for that release",
                    java_release(MAX_CLASS_FILE_MAJOR)
                )?;
                match source {
                    Some(source) => write!(f, " (in {source})"),
                    None => Ok(()),
                }
            }
            Self::PreviewClassFile {
                class,
                major,
                minor,
            } => write!(
                f,
                "{class} is class file version {major}.{minor}, compiled with --enable-preview; \
                 preview features are not supported, so compile it without --enable-preview"
            ),
            Self::UnsupportedEnumLabel {
                class,
                constant,
                defect,
            } => write!(
                f,
                "switch label {class}.{constant} is unsupported: {defect}; the compiler matches \
                 enum labels of classes javac compiled"
            ),
            Self::MissingImplementation {
                class,
                owner,
                name,
                descriptor,
            } => write!(
                f,
                "{class} has no method to run for {owner}.{name}{descriptor}; the JDK's class \
                 library may provide one through a library supertype, and this one does not"
            ),
            Self::AbstractLibraryClass { class } => write!(
                f,
                "new {class}: this class library's {class} cannot be instantiated, and the JDK's \
                 could be when the program was compiled"
            ),
            Self::WrongSupertype(WrongSupertype {
                class,
                supertype,
                edge,
            }) => {
                match edge {
                    SupertypeEdge::Superclass => {
                        write!(f, "{class} has the interface {supertype} as its superclass")?
                    }
                    SupertypeEdge::Superinterface => {
                        write!(f, "{class} lists the class {supertype} as an interface")?
                    }
                }
                f.write_str(
                    ", so the JVM refuses to load it or its subtypes; recompile them against \
                     the same sources",
                )
            }
            Self::MissingSupertype(MissingSupertype {
                class,
                supertype,
                edge,
            }) => {
                let relation = match edge {
                    SupertypeEdge::Superclass => "superclass",
                    SupertypeEdge::Superinterface => "superinterface",
                };
                // A missing interface of the JDK is never a finding, so a JDK name here is a
                // superclass. Only `java/` names are certainly the JDK's: jars supply classes
                // under `javax/`.
                if supertype.starts_with("java/") {
                    write!(
                        f,
                        "{class} extends the JDK class {supertype}, which this class library \
                         does not have, so {class} and its subtypes cannot be compiled"
                    )
                } else if is_jdk_class(supertype) {
                    write!(
                        f,
                        "missing class {supertype}, the {relation} of {class}; neither the \
                         class path nor this class library has it"
                    )
                } else {
                    write!(
                        f,
                        "missing class {supertype}, the {relation} of {class}, so the JVM \
                         cannot load {class} or its subtypes"
                    )
                }
            }
            Self::UnloadableSuperclass(UnloadableSuperclass { class, superclass }) => {
                match superclass {
                    Some(superclass) => write!(
                        f,
                        "{class} has the final class {superclass} as its superclass"
                    )?,
                    None => write!(f, "{class} names no superclass")?,
                }
                f.write_str(", so the JVM refuses to load it or its subtypes")
            }
            Self::UnprovenAccess {
                owner,
                name,
                descriptor,
                subtype,
            } => {
                match subtype {
                    Some(subtype) => write!(f, "{subtype} may not access its supertype ")?,
                    None => f.write_str("this class may not access ")?,
                }
                f.write_str(owner)?;
                if let (Some(name), Some(descriptor)) = (name, descriptor) {
                    // A method's descriptor opens with its parameter list. A field's does not.
                    let separator = if descriptor.starts_with('(') { "" } else { ":" };
                    write!(f, ".{name}{separator}{descriptor}")?;
                }
                f.write_str(", which was changed after its user was compiled")
            }
            Self::DynamicServiceLoad { descriptor } => write!(
                f,
                "ServiceLoader.load{descriptor} with a service that is not a class literal; \
                 providers are resolved at compile time, so pass a class literal such as \
                 Greeter.class"
            ),
            Self::MethodLookupReference { method } => write!(
                f,
                "a method reference to {method}, which the compiler answers only where it is \
                 called; call it in a lambda"
            ),
            Self::DynamicMethodLookup { method } => write!(
                f,
                "Lookup.{method} with a class that the program does not name; pass a class literal \
                 such as Greeter.class, or take it as a parameter of a private or static method \
                 whose every call passes a class literal"
            ),
            Self::UnreadModuleProvides {
                source,
                module,
                service,
                provider,
                remedy,
            } => {
                let service = service.replace('/', ".");
                let provider = provider.replace('/', ".");
                write!(
                    f,
                    "{source}: module {module} provides {service} with {provider}, but the \
                     class path ignores module descriptors"
                )?;
                match remedy {
                    ProvidesRemedy::ServiceFile => write!(
                        f,
                        ", so ServiceLoader will not find it; list {provider} in \
                         META-INF/services/{service}"
                    ),
                    ProvidesRemedy::UnusableOnClassPath => write!(
                        f,
                        " and cannot use this provider at all, because ServiceLoader there \
                         needs a public class that implements {service} and has a public \
                         no-argument constructor"
                    ),
                    ProvidesRemedy::UnsupportedService => write!(
                        f,
                        ", so the provider is not used; {service} providers are not supported"
                    ),
                }
            }
            Self::ListedLoggerFinder => write!(
                f,
                "System.getLogger with a System.LoggerFinder provider listed in \
                 META-INF/services/java.lang.System$LoggerFinder; the JVM would log through \
                 the provider, which is not supported, so remove it from the class path"
            ),
            Self::RedefinesBuiltinClass { class } => {
                write!(
                    f,
                    "class file redefines {class}, which the compiler supplies"
                )
            }
            Self::UnsupportedExceptionConstructor { owner, descriptor } => {
                write!(
                    f,
                    "unsupported exception constructor {owner}.<init>{descriptor}"
                )
            }
        }
    }
}

/// Identifies a concrete JVM method within a class.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct MethodId {
    pub class: String,
    pub name: String,
    pub descriptor: String,
}

/// Bytecode offset and optional source line for an instruction or lifted IR operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BytecodeSite {
    pub bytecode_offset: u32,
    pub line: Option<u32>,
}

/// Class, method, bytecode offset, and optional source line of a finding.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub struct FindingLocation {
    pub class: String,
    pub method_name: String,
    pub method_descriptor: String,
    pub bytecode_offset: Option<u32>,
    pub line: Option<u32>,
}

impl FindingLocation {
    pub fn from_method_site(method: &MethodId, site: Option<BytecodeSite>) -> Self {
        Self {
            class: method.class.clone(),
            method_name: shown_name(&method.class, &method.name).to_owned(),
            method_descriptor: method.descriptor.clone(),
            bytecode_offset: site.map(|s| s.bytecode_offset),
            line: site.and_then(|s| s.line),
        }
    }
}

impl fmt::Display for FindingLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.method_name.is_empty() {
            write!(f, "{}", self.class)?;
        } else {
            write!(
                f,
                "{}.{}{}",
                self.class, self.method_name, self.method_descriptor
            )?;
        }
        match (self.bytecode_offset, self.line) {
            (Some(pc), Some(line)) => write!(f, " (pc={pc}, line {line})"),
            (Some(pc), None) => write!(f, " (pc={pc})"),
            (None, Some(line)) => write!(f, " (line {line})"),
            (None, None) => Ok(()),
        }
    }
}

/// A single structured compiler finding.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(test, derive(serde::Deserialize))]
pub struct Finding {
    pub category: FindingCategory,
    pub kind: FindingKind,
    pub location: FindingLocation,
}

/// The JSON form carries `message`, the kind as text prints it, beside the structured fields, so
/// a tool can show a finding without parsing the kind.
impl Serialize for Finding {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        // Naming every field makes a new one a compile error here until it is written out.
        let Self {
            category,
            kind,
            location,
        } = self;
        let mut finding = serializer.serialize_struct("Finding", 4)?;
        finding.serialize_field("category", category)?;
        finding.serialize_field("kind", kind)?;
        finding.serialize_field("message", &kind.to_string())?;
        finding.serialize_field("location", location)?;
        finding.end()
    }
}

impl Finding {
    pub fn ignored(kind: FindingKind, location: FindingLocation) -> Self {
        Self {
            category: FindingCategory::Ignored,
            kind,
            location,
        }
    }

    pub fn unsupported(kind: FindingKind, location: FindingLocation) -> Self {
        Self {
            category: FindingCategory::Unsupported,
            kind,
            location,
        }
    }
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.location, self.kind)
    }
}

/// Summary of one concrete method encountered during frontend lifting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedMethodInfo {
    pub name: String,
    pub descriptor: String,
    pub symbol: String,
    /// True when lifting aborted on a frontend finding so the rest of the method could not be
    /// lifted or lowered.
    pub partially_analyzed: bool,
}

/// Summary of one input class encountered during frontend lifting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedClassInfo {
    pub name: String,
    pub methods: Vec<CheckedMethodInfo>,
}

/// Positions in one method's code array. `ristretto_classfile` gives branch operands, exception
/// ranges and line numbers as byte offsets, and the lifter numbers instructions by index.
pub struct CodeOffsets {
    /// The byte offset of each instruction, then the length of the code.
    starts: Vec<u32>,
}

impl CodeOffsets {
    pub fn new(code: &[Instruction]) -> Self {
        let mut starts = Vec::with_capacity(code.len() + 1);
        let mut end = 0;
        for (start, instruction) in Instruction::with_offsets(code) {
            starts.push(u32::try_from(start).expect("a code array is shorter than 64 KiB"));
            end = start + instruction.byte_len(start);
        }
        starts.push(u32::try_from(end).expect("a code array is shorter than 64 KiB"));
        Self { starts }
    }

    /// The byte offset of instruction `index`.
    pub fn byte_offset(&self, index: usize) -> u32 {
        self.starts[index]
    }

    /// The index of the instruction that starts at byte `offset`. The end of the code maps to the
    /// instruction count.
    pub fn index_at(&self, offset: i64) -> Result<usize, FrontendError> {
        u32::try_from(offset)
            .ok()
            .and_then(|offset| self.starts.binary_search(&offset).ok())
            .ok_or(FrontendError::CodeOffset(offset))
    }

    /// The index of the instruction that a branch at instruction `index` reaches with the byte
    /// displacement `displacement`.
    pub fn branch_target(&self, index: usize, displacement: i32) -> Result<usize, FrontendError> {
        self.index_at(i64::from(self.starts[index]) + i64::from(displacement))
    }
}

/// Extracts a sorted `(instruction_index, source_line)` table from `Code` and method attributes.
pub fn extract_line_table(
    code_attrs: &[Attribute],
    method_attrs: &[Attribute],
    offsets: &CodeOffsets,
) -> Result<Vec<(usize, u32)>, FrontendError> {
    let mut table = Vec::new();
    for attr in code_attrs.iter().chain(method_attrs.iter()) {
        if let Attribute::LineNumberTable { line_numbers, .. } = attr {
            for entry in line_numbers {
                let index = offsets.index_at(i64::from(entry.start_pc))?;
                table.push((index, u32::from(entry.line_number)));
            }
        }
    }
    table.sort_by_key(|&(start_pc, _)| start_pc);
    Ok(table)
}

/// Looks up the source line covering logical instruction index `pc`.
pub fn lookup_source_line(line_table: &[(usize, u32)], pc: usize) -> Option<u32> {
    let idx = line_table.partition_point(|&(start_pc, _)| start_pc <= pc);
    idx.checked_sub(1).map(|i| line_table[i].1)
}

#[cfg(test)]
mod tests {
    use ristretto_classfile::attributes::{LineNumber, LookupSwitch, TableSwitch};

    use super::*;

    #[test]
    fn code_offsets_map_byte_offsets_to_indices() {
        let code = vec![
            Instruction::Iload_0,       // offset 0, len 1
            Instruction::Bipush(10),    // offset 1, len 2
            Instruction::If_icmplt(25), // offset 3, len 3
            Instruction::Tableswitch(Box::new(TableSwitch {
                default: 22,
                low: 0,
                high: 1,
                offsets: vec![22, -3],
            })), // offset 6, opcode@6, pad 1 byte to 8, 12 + 8 = 20 -> total 22, next@28
            Instruction::Iconst_1,      // offset 28, len 1
            Instruction::Lookupswitch(Box::new(LookupSwitch {
                default: 19,
                pairs: [(1, 19)].into_iter().collect(),
            })), // offset 29, opcode@29, pad 2 bytes to 32, 8 + 8 = 16 -> total 19, next@48
            Instruction::Ireturn,       // offset 48, len 1
        ];
        let offsets = CodeOffsets::new(&code);
        let starts: Vec<u32> = (0..code.len()).map(|i| offsets.byte_offset(i)).collect();
        assert_eq!(starts, vec![0, 1, 3, 6, 28, 29, 48]);
        assert_eq!(offsets.index_at(49).unwrap(), code.len());
        assert_eq!(offsets.branch_target(2, 25).unwrap(), 4);
        assert!(matches!(
            offsets.branch_target(2, 5),
            Err(FrontendError::CodeOffset(8))
        ));
        assert_eq!(offsets.branch_target(3, 22).unwrap(), 4);
        assert_eq!(offsets.branch_target(3, -3).unwrap(), 2);
        assert_eq!(offsets.branch_target(5, 19).unwrap(), 6);
        assert!(matches!(
            offsets.index_at(2),
            Err(FrontendError::CodeOffset(2))
        ));
        assert!(matches!(
            offsets.branch_target(1, -2),
            Err(FrontendError::CodeOffset(-1))
        ));
    }

    #[test]
    fn line_table_lookup_returns_latest_covering_entry() {
        let attrs = vec![Attribute::LineNumberTable {
            name_index: 1,
            line_numbers: vec![
                LineNumber {
                    start_pc: 4,
                    line_number: 20,
                },
                LineNumber {
                    start_pc: 0,
                    line_number: 10,
                },
                LineNumber {
                    start_pc: 4,
                    line_number: 22,
                },
            ],
        }];
        let code = vec![Instruction::Nop; 10];
        let table = extract_line_table(&attrs, &[], &CodeOffsets::new(&code)).unwrap();
        assert_eq!(lookup_source_line(&table, 0), Some(10));
        assert_eq!(lookup_source_line(&table, 3), Some(10));
        assert_eq!(lookup_source_line(&table, 4), Some(22));
        assert_eq!(lookup_source_line(&table, 9), Some(22));
        assert_eq!(lookup_source_line(&[], 0), None);
    }

    #[test]
    fn unsupported_instruction_strips_operands_and_records_opcode() {
        let kind = FindingKind::unsupported_instruction(&Instruction::Multianewarray(42, 3));
        assert_eq!(
            kind,
            FindingKind::UnsupportedInstruction {
                opcode: 0xc5,
                mnemonic: "multianewarray".to_owned(),
            }
        );
        assert_eq!(
            kind.to_string(),
            "unsupported instruction `multianewarray` (0xc5)"
        );
    }

    #[test]
    fn finding_display_includes_location_and_kind() {
        let finding = Finding::unsupported(
            FindingKind::UnresolvedClass {
                class: "com/example/Missing".to_owned(),
            },
            FindingLocation {
                class: "com/example/App".to_owned(),
                method_name: "run".to_owned(),
                method_descriptor: "()V".to_owned(),
                bytecode_offset: Some(12),
                line: Some(34),
            },
        );
        assert_eq!(
            finding.to_string(),
            "com/example/App.run()V (pc=12, line 34): unresolved class com/example/Missing"
        );

        let math_abs = FindingKind::UnresolvedMethod {
            call_kind: CallKind::Static,
            owner: "java/lang/Math".to_owned(),
            name: "abs".to_owned(),
            descriptor: "(I)I".to_owned(),
            missing_class: Some("java/lang/Math".to_owned()),
        };
        assert_eq!(math_abs.missing_class(), Some("java/lang/Math"));
        assert_eq!(
            math_abs.to_string(),
            "unresolved static method java/lang/Math.abs(I)I (missing class)"
        );

        let inherited = FindingKind::UnresolvedField {
            owner: "app/Sub".to_owned(),
            name: "x".to_owned(),
            descriptor: "I".to_owned(),
            is_static: false,
            missing_class: Some("ext/MissingBase".to_owned()),
        };
        assert_eq!(inherited.missing_class(), Some("ext/MissingBase"));
        assert_eq!(
            inherited.to_string(),
            "unresolved instance field app/Sub.x:I (missing class ext/MissingBase)"
        );
    }

    /// The variant names serde gives a type, read from the error for a name it lacks, so the
    /// list comes from the type and grows with it.
    fn variant_names<T: serde::de::DeserializeOwned + fmt::Debug>(unknown: &str) -> Vec<String> {
        let error = serde_json::from_str::<T>(unknown).expect_err("no variant is named `?`");
        let text = error.to_string();
        let (_, expected) = text
            .split_once("expected one of ")
            .unwrap_or_else(|| panic!("serde lists the variants: {text}"));
        expected
            .split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_owned)
            .collect()
    }

    /// One finding of every kind.
    fn one_of_each_kind() -> Vec<FindingKind> {
        let s = |text: &str| text.to_owned();
        vec![
            FindingKind::FinalizerNeverRuns { class: s("app/C") },
            FindingKind::UnsupportedInstruction {
                opcode: 0xa8,
                mnemonic: s("jsr"),
            },
            FindingKind::UnsupportedConstant {
                kind: ConstantKind::Other { tag: 3 },
            },
            FindingKind::UnsupportedBootstrap {
                owner: s("app/Boot"),
                name: s("bsm"),
                descriptor: s("()V"),
            },
            FindingKind::UnsupportedObjectMethodsTarget {
                method_name: s("compare"),
            },
            FindingKind::UnsupportedMethodHandleKind {
                kind: MethodHandleKind::PutField,
            },
            FindingKind::UnadaptableLambdaType {
                from: s("I"),
                to: s("Ljava/lang/String;"),
            },
            FindingKind::LambdaNonInterface { class: s("app/C") },
            FindingKind::LambdaImplementationMismatch {
                handle_kind: MethodHandleKind::InvokeStatic,
                owner: s("app/C"),
                name: s("m"),
                descriptor: s("()V"),
                mismatch: ImplementationMismatch::MethodIsInstance,
            },
            FindingKind::LambdaParameterCount {
                part: LambdaPart::Bridge,
                expected: 1,
                found: 2,
            },
            FindingKind::UnresolvedClass {
                class: s("ext/Gone"),
            },
            FindingKind::UnresolvedMethod {
                call_kind: CallKind::Interface,
                owner: s("ext/Api"),
                name: s("go"),
                descriptor: s("()V"),
                missing_class: Some(s("ext/Api")),
            },
            FindingKind::NativeMethod {
                owner: s("app/C"),
                name: s("n"),
                descriptor: s("()I"),
            },
            FindingKind::UnresolvedField {
                owner: s("app/C"),
                name: s("f"),
                descriptor: s("J"),
                is_static: true,
                missing_class: None,
            },
            FindingKind::UnsupportedExceptionConstructor {
                owner: s("java/lang/Error"),
                descriptor: s("(I)V"),
            },
            FindingKind::StringConstructionThroughLocal,
            FindingKind::UnstructuredLocking {
                fault: LockingFault::ExitOutOfOrder,
            },
            FindingKind::ObjectUsedBeforeConstructor { class: s("app/C") },
            FindingKind::RedefinesBuiltinClass {
                class: s("java/lang/Object"),
            },
            FindingKind::DuplicateClass {
                class: s("java/lang/String"),
            },
            FindingKind::CircularHierarchy { class: s("app/C") },
            FindingKind::ReservedPackage {
                class: s("java/foo/A"),
            },
            FindingKind::UnusableClassFile {
                class: s("app/C"),
                file: s("cp/app/C.class"),
                reason: UnusableReason::Malformed {
                    detail: s("Unexpected end of input"),
                },
            },
            FindingKind::ReservedPackageReference {
                class: s("app/C"),
                target: s("brolga/internal/WaitQueue"),
            },
            FindingKind::ReservedMethodName {
                class: s("app/C"),
                method: s("brolgaHook"),
            },
            FindingKind::PreviewClassFile {
                class: s("app/C"),
                major: 69,
                minor: 65535,
            },
            FindingKind::NewerClassFile {
                class: s("app/C"),
                major: 70,
                minor: 0,
                source: Some(s("lib/new.jar")),
            },
            FindingKind::DynamicMethodLookup {
                method: s("findStatic"),
            },
            FindingKind::MethodLookupReference {
                method: s("Lookup.findStatic"),
            },
            FindingKind::DynamicServiceLoad {
                descriptor: s("(Ljava/lang/Class;)Ljava/util/ServiceLoader;"),
            },
            FindingKind::UnreadModuleProvides {
                source: s("lib.jar"),
                module: s("lib"),
                service: s("app/Service"),
                provider: s("lib/Impl"),
                remedy: ProvidesRemedy::ServiceFile,
            },
            FindingKind::ListedLoggerFinder,
            FindingKind::UnsupportedEnumLabel {
                class: s("app/E"),
                constant: s("A"),
                defect: EnumLabelDefect::ValuesNotClone,
            },
            FindingKind::MissingImplementation {
                class: s("app/C"),
                owner: s("java/util/List"),
                name: s("reversed"),
                descriptor: s("()Ljava/util/List;"),
            },
            FindingKind::AbstractLibraryClass {
                class: s("java/util/AbstractList"),
            },
            FindingKind::WrongSupertype(WrongSupertype {
                class: s("app/C"),
                supertype: s("app/I"),
                edge: SupertypeEdge::Superclass,
            }),
            FindingKind::MissingSupertype(MissingSupertype {
                class: s("app/C"),
                supertype: s("ext/Base"),
                edge: SupertypeEdge::Superinterface,
            }),
            FindingKind::UnloadableSuperclass(UnloadableSuperclass {
                class: s("app/C"),
                superclass: None,
            }),
            FindingKind::UnprovenAccess {
                owner: s("lib/C"),
                name: Some(s("f")),
                descriptor: Some(s("I")),
                subtype: None,
            },
            FindingKind::BootstrapSiteMismatch {
                site: BootstrapMismatch::SwitchLabel {
                    label: 1,
                    selector: s("I"),
                },
            },
            FindingKind::MissingBootstrapArguments {
                owner: s("java/lang/invoke/LambdaMetafactory"),
                name: s("metafactory"),
                expected: 3,
                found: 1,
            },
            FindingKind::ConcatRecipeMismatch {
                part: ConcatPart::Constant,
                tags: 2,
                supplied: 1,
            },
            FindingKind::ConcatTooManySlots { slots: 201 },
            FindingKind::MalformedDescriptor {
                descriptor: s("(I"),
            },
        ]
    }

    /// Every kind of finding has a JSON form that names its kind, carries the text a build
    /// prints for it, and keeps every field: it reads back as the same finding. Adding a kind
    /// without an example here fails, because the list of kinds comes from the type.
    #[test]
    fn every_finding_kind_and_category_has_its_json_form() {
        let kinds = one_of_each_kind();
        let mut covered: Vec<String> = kinds
            .iter()
            .map(|kind| {
                let json = serde_json::to_value(kind).expect("a kind serializes");
                json["type"]
                    .as_str()
                    .expect("a kind names its type")
                    .to_owned()
            })
            .collect();
        covered.sort();
        let mut all = variant_names::<FindingKind>(r#"{"type": "?"}"#);
        all.sort();
        assert_eq!(
            covered, all,
            "one_of_each_kind lacks a kind, or has one twice"
        );

        let categories = variant_names::<FindingCategory>(r#""?""#);
        assert_eq!(categories.len(), 5, "{categories:?}");
        for (index, kind) in kinds.into_iter().enumerate() {
            let category: FindingCategory =
                serde_json::from_value(serde_json::json!(categories[index % categories.len()]))
                    .expect("a category name reads back");
            let finding = Finding {
                category,
                kind,
                location: FindingLocation {
                    class: "app/C".to_owned(),
                    method_name: "run".to_owned(),
                    method_descriptor: "()V".to_owned(),
                    bytecode_offset: Some(7),
                    line: (index % 2 == 0).then_some(12),
                },
            };
            let json = serde_json::to_value(&finding).expect("a finding serializes");
            assert_eq!(json["category"], category.as_str());
            assert_eq!(json["message"], finding.kind.to_string());
            assert_eq!(json["location"]["class"], "app/C");
            assert_eq!(json["location"]["method_name"], "run");
            assert_eq!(json["location"]["method_descriptor"], "()V");
            assert_eq!(json["location"]["bytecode_offset"], 7);
            assert_eq!(
                json["location"]["line"],
                serde_json::json!(finding.location.line)
            );
            let back: Finding = serde_json::from_value(json).expect("the JSON reads back");
            assert_eq!(back, finding);
        }
    }

    #[test]
    fn jdk_package_classification_matches_jdk_packages_only() {
        assert!(is_jdk_class("java/lang/Math"));
        assert!(is_jdk_class("javax/crypto/Mac"));
        assert!(is_jdk_class("jdk/internal/misc/Unsafe"));
        assert!(is_jdk_class("org/w3c/dom/Node"));
        assert!(is_jdk_class("org/w3c/dom/events/EventListener"));
        assert!(is_jdk_class("org/xml/sax/helpers/DefaultHandler"));
        assert!(is_jdk_class("org/ietf/jgss/GSSName"));
        assert!(!is_jdk_class("org/w3c/dom/svg/SVGDocument"));
        assert!(!is_jdk_class("org/xml/Other"));
        assert!(!is_jdk_class("com/fasterxml/jackson/databind/ObjectMapper"));
        assert!(!is_jdk_class("MissingDep"));
        assert!(!is_jdk_class("javafx/scene/Node"));
    }
}
