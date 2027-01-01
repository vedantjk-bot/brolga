//! Non-moving mark-sweep garbage collector with Cranelift stack-map root scanning,
//! Euler-tour subtype intervals, compressed interface tables, and GC-rooted pending exceptions.

mod heap_limit;
mod references;
mod reserve;
mod stack_refs;

pub(crate) use heap_limit::use_default_heap_max;

pub(crate) fn minimum_heap() -> usize {
    heap_limit::minimum()
}
pub(crate) fn heap_over_limit() -> bool {
    heap_limit::over_limit()
}

pub use stack_refs::{JRT_STACK_CHECK, JRT_TASK_STACK_CHECK, StackCheck, jrt_arm_stack_check};

pub use references::{
    JRT_REFERENCE_PATHS, REFERENCE_QUEUE_OFFSET, REFERENCE_REFERENT_OFFSET, ReferencePaths,
    SOFT_REFERENCE_USED_OFFSET, jrt_reachability_fence, jrt_reference_clear, jrt_reference_get,
    jrt_reference_init, jrt_reference_refers_to, jrt_reference_take_pending,
};

use crate::{class_init::ClassInitRecord, platform::has_own_mapping};
use std::{
    alloc::{Layout, alloc, alloc_zeroed, dealloc},
    cell::UnsafeCell,
    collections::HashMap,
    mem::{MaybeUninit, offset_of},
    ptr, slice,
    sync::{
        OnceLock,
        atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering},
    },
};

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    any(target_os = "linux", target_os = "macos"),
    not(any(jrt_frame_pointers, doc, doctest, miri))
))]
compile_error!(
    "brolga-rt requires `-C force-frame-pointers=yes` (run cargo from the brolgac workspace root so `.cargo/config.toml` applies)"
);

/// High bit of a nonarray record's `elem_size`; low bits hold its signature record.
pub const CLASS_SOFT_REFERENCE: u32 = 1 << 31;
pub const CLASS_FLAG_ARRAY: u32 = 1;
pub const CLASS_FLAG_REF_ARRAY: u32 = 2;
pub const CLASS_FLAG_STRING: u32 = 4;
pub const CLASS_FLAG_INTERFACE: u32 = 8;
/// A primitive type's record, which only a `Class` object such as `int.class` refers to.
pub const CLASS_FLAG_PRIMITIVE: u32 = 16;
/// Set, only in a binary built with proof checks, on a class reachability analysis counted as
/// never instantiated; allocating one aborts.
pub const CLASS_FLAG_UNCOUNTED: u32 = 32;
/// Set on a record whose name data holds its declared names after the binary name, which the
/// compiler emits only for a program that reports simple or canonical names.
pub const CLASS_FLAG_DECLARED_NAMES: u32 = 64;
/// The record of `boolean[]`, whose stores keep only the low bit of the `int` they store.
pub const CLASS_FLAG_BOOLEAN_ARRAY: u32 = 128;
/// Where `flags` holds the length of a nested class's simple name, plus one, in a program that
/// carries no declared names (`class_names::tail_flags`): the eight bits from here, 0 for none.
pub const CLASS_SIMPLE_TAIL_SHIFT: u32 = 8;
/// A class's `Class.getModifiers()` value is `flags >> CLASS_MODIFIERS_SHIFT`. Array and
/// primitive records leave these bits clear; their modifiers follow from the other flags.
pub const CLASS_MODIFIERS_SHIFT: u32 = 16;

/// One entry of a class's itable. The compiler places each interface at a slot number that no
/// other interface of the same class shares, so generated code reads one entry where the
/// runtime scans. Slots between entries hold [`ITABLE_HOLE`] and null methods.
#[repr(C)]
pub struct ITableEntry {
    pub interface_id: u32,
    pub _pad: u32,
    pub methods: *const *const (),
    /// The first method, also held at `methods[0]`, or null when that slot is empty.
    pub first_method: *const (),
}

// SAFETY: ITableEntry arrays are immutable read-only tables emitted with static lifetime.
unsafe impl Sync for ITableEntry {}

/// The interface id of an empty itable slot. Interface ids count up from 0 and stay below it.
pub const ITABLE_HOLE: u32 = u32::MAX - 1;

/// An `[euler_in, euler_out]` pair that holds no id, for a record that no subtype test accepts.
pub const EMPTY_EULER_INTERVAL: (u32, u32) = (1, 0);

/// Runtime metadata emitted per class and array type by `brolgac` (96 bytes, 8-byte aligned).
/// Field layout and offsets are part of the ABI contract with `brolgac/src/codegen.rs`.
///
/// Every array type has its own record. A record that is not an array uses `component_meta` for
/// its [`ClassRelations`]. A reference array's `component_meta` is its element
/// class, and `[elem_euler_in, elem_euler_out]` is that class's Euler interval, which a stored
/// element's `euler_in` must fall in to pass the inline store check. The interval is
/// `[u32::MAX, u32::MAX]`, which no class matches, when the element class is an interface.
#[repr(C)]
pub struct ClassMeta {
    pub name_ptr: *const u8,              // offset 0
    pub name_len: usize,                  // offset 8
    pub instance_size: u32,               // offset 16
    pub flags: u32,                       // offset 20
    pub elem_size: u32,                   // offset 24
    pub ref_field_count: u32,             // offset 28
    pub ref_offsets: *const u32,          // offset 32
    pub super_meta: *const ClassMeta,     // offset 40
    pub vtable_len: u32,                  // offset 48
    pub itable_len: u32,                  // offset 52
    pub vtable: *const *const (),         // offset 56
    pub itable: *const ITableEntry,       // offset 64
    pub euler_in: u32,                    // offset 72
    pub euler_out: u32,                   // offset 76
    pub component_meta: *const ClassMeta, // offset 80
    pub elem_euler_in: u32,               // offset 88
    pub elem_euler_out: u32,              // offset 92
}

// SAFETY: ClassMeta records are immutable read-only descriptors with static lifetime.
unsafe impl Sync for ClassMeta {}

/// The declaration facts a class's `Class` object reports, in a program that asks for them. The
/// record of a class that is not an array points to one with `component_meta`, or holds null
/// when there is nothing to say. `interface_count` pointers to the records of the direct
/// superinterfaces, in declaration order, follow the fields.
#[repr(C)]
pub struct ClassRelations {
    /// The immediately enclosing class, or null.
    pub enclosing: *const ClassMeta,
    /// One of the `NESTING_` values.
    pub nesting: u32,
    pub interface_count: u32,
    /// Why a JVM cannot load the immediately enclosing class, or null.
    pub enclosing_fault: *const LoadFault,
    /// The same for the first class of the chain that `getCanonicalName` walks, or null.
    pub canonical_fault: *const LoadFault,
}

/// Why a class a record names cannot be loaded. `len` bytes of UTF-8 follow the fields: the
/// missing class's internal name, or the message of the other error.
#[repr(C)]
pub struct LoadFault {
    /// One of the `FAULT_` values.
    pub kind: u32,
    pub len: u32,
}

/// No fault.
pub const FAULT_NONE: u32 = 0;
/// A class is missing: `NoClassDefFoundError`.
pub const FAULT_MISSING: u32 = 1;
/// A supertype is of the wrong kind: `IncompatibleClassChangeError`.
pub const FAULT_INCOMPATIBLE: u32 = 2;
/// A supertype may not be accessed: `IllegalAccessError`.
pub const FAULT_ACCESS: u32 = 3;

pub const NESTING_TOP_LEVEL: u32 = 0;
pub const NESTING_MEMBER: u32 = 1;
pub const NESTING_LOCAL: u32 = 2;
pub const NESTING_ANONYMOUS: u32 = 3;

/// Common 8-byte header at offset 0 of every heap-allocated Java object.
#[repr(C)]
pub struct JrtObjectHeader {
    pub class_meta: *const ClassMeta,
}

/// Common 16-byte header at offset 0 of every heap-allocated Java array.
#[repr(C)]
pub struct JrtArrayHeader {
    pub class_meta: *const ClassMeta,
    pub length: i32,
    pub _pad: u32,
}

/// Inline UTF-16 `java.lang.String` heap layout (16-byte header + `len` `u16` code units).
#[repr(C)]
pub struct JrtStringHeader {
    pub class_meta: *const ClassMeta,
    pub length: i32,
    /// `hashCode()` of the units, or 0 while it has not been computed (or is 0).
    pub hash: i32,
}

/// Runtime `java.lang.Class` heap layout.
#[repr(C)]
pub struct JrtClassHeader {
    pub class_meta: *const ClassMeta,
    pub target_meta: *const ClassMeta,
    /// For an enum class, the array its `values()` returned to the first lookup of its constants
    /// that succeeded, by `getEnumConstants()` or a switch label; null before that and for every
    /// other class. The collector traces it through `CLASS_CLASS_META`'s reference offsets.
    pub enum_constants: *mut JrtObjectHeader,
    /// For an enum class, whether a lookup of its constants ran `values()` before the constants
    /// array was assigned. Once the enum's initializer has failed, later lookups then find no
    /// constants instead of failing initialization again, as on the JVM.
    pub enum_constants_unassigned: bool,
}

/// Byte offset from an array object pointer to element 0.
pub const ARRAY_PAYLOAD_OFFSET: usize = std::mem::size_of::<JrtArrayHeader>();
/// Byte offset from a `java.lang.String` pointer to its inline UTF-16 code units.
pub const STRING_PAYLOAD_OFFSET: usize = std::mem::size_of::<JrtStringHeader>();
/// Byte offset of a `java.lang.String`'s stored hash, which generated code loads.
pub const STRING_HASH_OFFSET: usize = std::mem::offset_of!(JrtStringHeader, hash);
/// Byte offset of `Throwable.detailMessage` from the object header.
pub const THROWABLE_DETAIL_MSG_OFFSET: usize = std::mem::size_of::<JrtObjectHeader>();
/// Byte offset of `Throwable.cause` from the object header.
pub const THROWABLE_CAUSE_OFFSET: usize =
    THROWABLE_DETAIL_MSG_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of `Throwable.suppressedExceptions`, a `Throwable[]` or null when none.
pub const THROWABLE_SUPPRESSED_OFFSET: usize =
    THROWABLE_CAUSE_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of the `int` that is nonzero when the constructor disabled suppression.
pub const THROWABLE_SUPPRESSION_DISABLED_OFFSET: usize =
    THROWABLE_SUPPRESSED_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of `Throwable.backtrace`, a `long[]` of the return addresses captured by the last
/// `fillInStackTrace()`, or null when none was captured.
pub const THROWABLE_BACKTRACE_OFFSET: usize =
    THROWABLE_SUPPRESSION_DISABLED_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of `Throwable.stackTrace`, the `StackTraceElement[]` built from the backtrace or
/// given to `setStackTrace`, or null when not built yet.
pub const THROWABLE_STACK_TRACE_OFFSET: usize =
    THROWABLE_BACKTRACE_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of the `int` that is nonzero when the constructor made the stack trace
/// unwritable. A throwable the runtime allocates is zeroed, so it is writable.
pub const THROWABLE_STACK_TRACE_DISABLED_OFFSET: usize =
    THROWABLE_STACK_TRACE_OFFSET + std::mem::size_of::<*mut JrtObjectHeader>();
/// Byte offset of the `int` that is nonzero once the cause is set, by a constructor that takes
/// a cause or by `initCause`. `initCause` then throws `IllegalStateException`.
pub const THROWABLE_CAUSE_SET_OFFSET: usize =
    THROWABLE_STACK_TRACE_DISABLED_OFFSET + std::mem::size_of::<i32>();

/// Shadow-stack frame used by Rust runtime helpers that allocate while holding raw object pointers.
#[repr(C)]
pub struct GcRootFrame {
    pub prev: *mut GcRootFrame,
    pub count: u32,
    pub _pad: u32,
    pub slots: *mut *mut JrtObjectHeader,
}

/// Handle to the GC root slots pinned on the stack by [`with_gc_roots`].
pub struct GcRootSlots<'a> {
    slots_ptr: *mut *mut JrtObjectHeader,
    len: usize,
    _marker: std::marker::PhantomData<&'a mut [*mut JrtObjectHeader]>,
}

impl GcRootSlots<'_> {
    /// Updates root slot `index` so the GC keeps `obj` alive across subsequent allocations.
    pub fn set(&mut self, index: usize, obj: *mut JrtObjectHeader) {
        assert!(
            index < self.len,
            "GC root slot index {index} out of bounds for frame of length {}",
            self.len
        );
        // SAFETY: `slots_ptr` points to a pinned `UnsafeCell` array of `self.len` slots alive
        // for the full duration of `with_gc_roots`.
        unsafe {
            *self.slots_ptr.add(index) = obj;
        }
    }
}

/// Pins `N` GC root slots on the stack, pushes a [`GcRootFrame`], runs `f`, and pops the frame
/// automatically on return or unwind.
pub fn with_gc_roots<const N: usize, R>(
    initial: [*mut JrtObjectHeader; N],
    f: impl FnOnce(&mut GcRootSlots<'_>) -> R,
) -> R {
    struct PopOnDrop(*mut GcRootFrame);
    impl Drop for PopOnDrop {
        fn drop(&mut self) {
            // SAFETY: `self.0` is the active top frame pushed below and still pinned on this stack.
            unsafe { jrt_gc_pop_frame(self.0) };
        }
    }

    let slots = UnsafeCell::new(initial);
    let slots_ptr = slots.get().cast::<*mut JrtObjectHeader>();
    let mut frame = GcRootFrame {
        prev: ptr::null_mut(),
        count: u32::try_from(N).expect("GC root frame slot count fits in u32"),
        _pad: 0,
        slots: slots_ptr,
    };
    let frame_ptr: *mut GcRootFrame = &raw mut frame;
    // SAFETY: `frame` and `slots` remain pinned on this stack frame until `_pop` drops.
    unsafe { jrt_gc_push_frame(frame_ptr) };
    let _pop = PopOnDrop(frame_ptr);

    let mut handle = GcRootSlots {
        slots_ptr,
        len: N,
        _marker: std::marker::PhantomData,
    };
    f(&mut handle)
}

/// One call's roots, relative to its function and stack pointer (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SafepointEntry {
    pub code_offset: u32,
    pub frame_span: u32,
    pub offsets_start: u32,
    pub offsets_len: u32,
}

/// One function address and its contiguous range of calls (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SafepointFunction {
    pub func_addr: *const u8,
    pub calls_start: u32,
    pub calls_len: u32,
}

/// The compiler's immutable stack maps, borrowed until `reset_runtime` (48 bytes).
#[repr(C)]
pub struct SafepointTable {
    pub functions: *const SafepointFunction,
    pub functions_len: usize,
    pub calls: *const SafepointEntry,
    pub calls_len: usize,
    pub offsets: *const u32,
    pub offsets_len: usize,
}

/// Hidden 8-byte GC prefix placed immediately before every heap object payload, slab or large.
///
/// Generated code writes a slab object's header as the single word `slab_header_word`, which
/// leaves `word` zero. Field layout and offsets are part of the ABI contract with
/// `brolgac/src/codegen.rs`.
#[repr(C, align(8))]
pub struct GcHeader {
    pub state: u8,
    /// Slab, ordinary large or reserve large, so large backing keeps its owner through sweep.
    pub kind: u8,
    /// A slab object's header plus aligned payload, which the sweep adds to `bytes_live`;
    /// `SIZE_POISONED` on a slot a stress sweep poisoned. 0 on a large object, whose size is in
    /// its `LargePrefix`.
    pub size: u16,
    /// The object's lock and identity hash, encoded as `sched::LockWord` describes. 0 for an
    /// unlocked object nobody has hashed. A collector that moves objects must move this word with
    /// the object.
    pub word: u32,
}

/// `GcHeader::size` of a slab slot a stress sweep poisoned.
const SIZE_POISONED: u16 = u16::MAX;

/// A slab object, in a size-class slot.
pub const HEAP_KIND_SLAB: u8 = 0;
/// A large object, with a `LargePrefix` before its header.
pub const HEAP_KIND_LARGE: u8 = 1;
const HEAP_KIND_RESERVE_LARGE: u8 = 2;

/// A slab slot on a free list. The link sits in the payload's second word, so the first word,
/// an object's `class_meta`, stays poisoned in stress mode and a stale reference still faults
/// on dispatch.
#[repr(C)]
pub struct FreeSlot {
    pub header: GcHeader,
    poisoned_class_meta: usize,
    pub next: *mut FreeSlot,
}

// Every size class holds a free slot's header, its poisoned `class_meta` word and its link.
const _: () = {
    let mut i = 0;
    while i < NUM_SIZE_CLASSES {
        assert!(size_of::<FreeSlot>() <= SIZE_CLASSES[i]);
        i += 1;
    }
};

/// Bookkeeping in front of a large object's `GcHeader`. Only `large_prefix` reaches it, and only
/// from a header whose kind identifies ordinary or reserve large backing.
#[repr(C)]
struct LargePrefix {
    next: *mut LargePrefix,
    /// The whole block: prefix, header and aligned payload.
    size: usize,
}

const LARGE_PREFIX_SIZE: usize = size_of::<LargePrefix>();
const _: () = assert!(LARGE_PREFIX_SIZE.is_multiple_of(GC_ALIGN));

/// Bit position of `GcHeader::size` in the header read as one little-endian word.
pub const GC_HEADER_SIZE_SHIFT: u32 = (offset_of!(GcHeader, size) * 8) as u32;

#[cfg(not(target_endian = "little"))]
compile_error!("slab_header_word assumes a little-endian target");

/// A fresh slab object's header as one word: unmarked, slab kind, `total_size` bytes.
pub const fn slab_header_word(total_size: usize) -> u64 {
    assert!(total_size <= SIZE_CLASSES[NUM_SIZE_CLASSES - 1]);
    (SLOT_UNMARKED as u64)
        | ((HEAP_KIND_SLAB as u64) << (offset_of!(GcHeader, kind) * 8))
        | ((total_size as u64) << GC_HEADER_SIZE_SHIFT)
}

// Generated code builds a run-time-sized header by shifting `total_size` alone.
const _: () = assert!(slab_header_word(0) == 0);

/// Writes a fresh slab object's header.
///
/// # Safety
/// `hdr` is valid for an 8-byte aligned write.
unsafe fn write_slab_header(hdr: *mut GcHeader, total_size: usize) {
    // SAFETY: The caller guarantees `hdr` is writable; `GcHeader` is one aligned word.
    unsafe { hdr.cast::<u64>().write(slab_header_word(total_size)) };
}

/// Allocated and not reached by the current mark phase.
pub const SLOT_UNMARKED: u8 = 0;
/// Allocated and reached by the current mark phase.
const SLOT_MARKED: u8 = 1;
/// A slab slot on a free list. The value matches the poison byte so a swept header reads as
/// poison in a crash dump.
const SLOT_FREE: u8 = GC_POISON_BYTE;

/// One `SLAB_SIZE` block carved into equal slots of a single size class.
#[derive(Clone, Copy)]
struct Slab {
    base: *mut u8,
    class_idx: u8,
    /// Slots exposed by refill; its caller initializes the reserved first header.
    carved: usize,
    reserved: bool,
}

impl Slab {
    fn class(&self) -> usize {
        usize::from(self.class_idx)
    }
}

fn slab_layout() -> Layout {
    Layout::from_size_align(SLAB_SIZE, GC_ALIGN).expect("valid GC slab layout")
}

/// Empty slabs use their own storage as a pool node; no collection allocates metadata.
#[repr(C)]
struct EmptySlab {
    next: *mut EmptySlab,
    retired: usize,
    class_idx: usize,
}

// The other slots keep the chain that the sweep built.
const _: () = assert!(std::mem::size_of::<EmptySlab>() <= SIZE_CLASSES[0]);

// Different slab offsets keep page-sized slots from competing for the same cache sets.
const SLAB_PADDING: usize = 4096;
const SLAB_MAPPING_SIZE: usize = SLAB_SIZE + SLAB_PADDING;

pub(crate) const SLAB_REGION_SIZE: usize = 1024 * 1024;
const SLABS_PER_REGION: usize = SLAB_REGION_SIZE / SLAB_MAPPING_SIZE;
const REGION_FULL: usize = (1 << SLABS_PER_REGION) - 1;

#[repr(C)]
struct SlabRegion {
    next: *mut SlabRegion,
    prev: *mut SlabRegion,
    spare_next: *mut SlabRegion,
    spare_prev: *mut SlabRegion,
    used: usize,
}

const _: () = assert!(std::mem::size_of::<SlabRegion>() <= 64 - GC_ALIGN);

/// A huge page of the hardware, which holds two regions.
#[cfg(all(target_os = "linux", not(miri)))]
const HUGE_PAGE: usize = 2 * SLAB_REGION_SIZE;

/// The regions a heap holds before it asks for huge pages. A huge page is resident as a whole
/// after one access, so a small heap would pay for memory that it never uses.
#[cfg(all(target_os = "linux", not(miri)))]
const REGIONS_BEFORE_HUGE: usize = 4;

struct SlabRegions {
    head: *mut SlabRegion,
    spare: *mut SlabRegion,
    count: usize,
    /// The second half of the last huge page, or null once it is a region.
    half: *mut u8,
}

impl SlabRegions {
    const fn new() -> Self {
        Self {
            head: ptr::null_mut(),
            spare: ptr::null_mut(),
            count: 0,
            half: ptr::null_mut(),
        }
    }

    /// Memory for one more region, from a huge page once the heap has grown. Null when the
    /// system refuses.
    #[cfg(not(miri))]
    fn map_region(&mut self) -> *mut u8 {
        #[cfg(target_os = "linux")]
        {
            if !self.half.is_null() {
                return std::mem::replace(&mut self.half, ptr::null_mut());
            }
            if self.count >= REGIONS_BEFORE_HUGE {
                let page = map_huge_page();
                if !page.is_null() {
                    // SAFETY: The page holds two regions.
                    self.half = unsafe { page.add(SLAB_REGION_SIZE) };
                    return page;
                }
            }
        }
        system_map(SLAB_REGION_SIZE)
    }

    // SAFETY: Callers pass a linked region owned exclusively by this allocator.
    unsafe fn unlink_spare(&mut self, region: *mut SlabRegion) {
        // SAFETY: The region and its non-null neighbors are owned list nodes.
        unsafe {
            if (*region).spare_prev.is_null() {
                self.spare = (*region).spare_next;
            } else {
                (*(*region).spare_prev).spare_next = (*region).spare_next;
            }
            if !(*region).spare_next.is_null() {
                (*(*region).spare_next).spare_prev = (*region).spare_prev;
            }
        }
    }
}

fn allocate_slab(regions: &mut SlabRegions, index: usize) -> *mut u8 {
    if regions.spare.is_null() {
        #[cfg(miri)]
        // SAFETY: This nonzero layout substitutes for anonymous mappings under Miri.
        let mapping = unsafe { system_alloc(region_layout(), false) };
        #[cfg(not(miri))]
        let mapping = regions.map_region();
        if mapping.is_null() {
            return mapping;
        }
        let region = mapping.cast::<SlabRegion>();
        // SAFETY: The mapping has space for the header, before the first slab's prefix.
        unsafe {
            region.write(SlabRegion {
                next: regions.head,
                prev: ptr::null_mut(),
                spare_next: ptr::null_mut(),
                spare_prev: ptr::null_mut(),
                used: 0,
            });
            if !regions.head.is_null() {
                (*regions.head).prev = region;
            }
        }
        regions.count += 1;
        regions.head = region;
        regions.spare = region;
    }
    let region = regions.spare;
    // SAFETY: The spare list contains only owned regions with an unused slab position.
    let position = unsafe { (!(*region).used & REGION_FULL).trailing_zeros() as usize };
    // SAFETY: This position is unused; the bitmask is bounded by SLABS_PER_REGION.
    unsafe {
        (*region).used |= 1 << position;
        if (*region).used == REGION_FULL {
            regions.unlink_spare(region);
        }
    }
    let colors = SLAB_PADDING / 64;
    let start = ((&raw const JRT_GC_ALLOC).addr() / 64 + colors / 2) % colors;
    let offset = ((index % colors + start) % colors + 1) * 64;
    // SAFETY: Each padded position fits in the region; the offset leaves SLAB_SIZE bytes.
    let base = unsafe {
        region
            .cast::<u8>()
            .add(position * SLAB_MAPPING_SIZE + offset)
    };
    // SAFETY: The aligned prefix is outside the slots and beyond the region header.
    unsafe { base.cast::<*mut SlabRegion>().sub(1).write(region) };
    base
}

#[cfg(miri)]
fn region_layout() -> Layout {
    Layout::from_size_align(SLAB_REGION_SIZE, GC_ALIGN).expect("valid region layout")
}

/// Returns false when the OS refuses, leaving the slab owned by the caller.
///
/// # Safety
/// `base` is an unused slab owned by `regions`.
unsafe fn release_slab(regions: &mut SlabRegions, base: *mut u8) -> bool {
    #[cfg(test)]
    {
        TEST_SLAB_RELEASE_CALLS.set(TEST_SLAB_RELEASE_CALLS.get() + 1);
        if TEST_REFUSE_SLAB_RELEASE.get() {
            return false;
        }
    }
    // SAFETY: Allocation initialized this prefix, outside carving and pooling storage.
    let region = unsafe { base.cast::<*mut SlabRegion>().sub(1).read() };
    let position = (base.addr() - region.addr()) / SLAB_MAPPING_SIZE;
    // SAFETY: The prefix names the owned region and position containing this slab.
    unsafe {
        let used = (*region).used;
        assert_ne!(used & (1 << position), 0, "released slab is owned");
        if used == 1 << position {
            let (next, prev) = ((*region).next, (*region).prev);
            let (spare_next, spare_prev) = ((*region).spare_next, (*region).spare_prev);
            if !release_region(region) {
                return false;
            }
            regions.count -= 1;
            if prev.is_null() {
                regions.head = next;
            } else {
                (*prev).next = next;
            }
            if !next.is_null() {
                (*next).prev = prev;
            }
            if spare_prev.is_null() {
                regions.spare = spare_next;
            } else {
                (*spare_prev).spare_next = spare_next;
            }
            if !spare_next.is_null() {
                (*spare_next).spare_prev = spare_prev;
            }
        } else {
            if used == REGION_FULL {
                (*region).spare_next = regions.spare;
                (*region).spare_prev = ptr::null_mut();
                if !regions.spare.is_null() {
                    (*regions.spare).spare_prev = region;
                }
                regions.spare = region;
            }
            (*region).used &= !(1 << position);
        }
    }
    true
}

/// # Safety
/// The region is owned and no object or list node in it will be read after success.
unsafe fn release_region(region: *mut SlabRegion) -> bool {
    #[cfg(miri)]
    // SAFETY: This is the original allocation with its original layout.
    unsafe {
        system_dealloc(region.cast(), region_layout())
    };
    #[cfg(not(miri))]
    {
        // SAFETY: Only the complete original mapping is released, never a subrange.
        if unsafe { libc::munmap(region.cast(), SLAB_REGION_SIZE) } != 0 {
            return false;
        }
        #[cfg(test)]
        test_grant_release(SLAB_REGION_SIZE);
    }
    true
}

impl Drop for SlabRegions {
    fn drop(&mut self) {
        let mut region = self.head;
        while !region.is_null() {
            // SAFETY: Read the successor before releasing this complete owned region.
            unsafe {
                let next = (*region).next;
                release_region(region);
                region = next;
            }
        }
        if !self.half.is_null() {
            // SAFETY: The half was mapped as part of a huge page and never became a region.
            unsafe { release_region(self.half.cast()) };
        }
    }
}

/// Slab-sized blocks cut from one mapping made when the limits are armed, which only reserve
/// scopes use. When the allocator refuses a reserve scope after a collection, a slab refill
/// takes a block as its slab, and a large object unmaps a block and asks again. So building an
/// error never depends on what the program left the allocator. The mapping's pages cost nothing
/// until a block is used.
///
/// The cushion is not refilled, because a refill would take the last memory a collection freed
/// from the runtime's own buffers. A block taken as a slab remains in the heap, so
/// later errors reuse its slots as earlier ones die. Only large objects use blocks up.
struct Cushion {
    /// The mapping the blocks were cut from; null before the limits are armed.
    region: *mut u8,
    region_len: usize,
    /// Blocks not yet used.
    blocks: Vec<*mut u8>,
    /// Bit `i` is set once block `i` is unmapped for a large object. The system may map
    /// something else into its place, so the cushion no longer owns that range.
    given_back: u32,
}

const _: () = assert!(CUSHION_BLOCKS <= u32::BITS as usize);

impl Cushion {
    const fn new() -> Self {
        Self {
            region: ptr::null_mut(),
            region_len: 0,
            blocks: Vec::new(),
            given_back: 0,
        }
    }

    fn block_count(&self) -> usize {
        self.region_len / SLAB_SIZE
    }

    /// Whether block `i` is still mapped by the cushion. Miri never unmaps one early.
    fn owns_block(&self, i: usize) -> bool {
        cfg!(miri) || self.given_back & (1 << i) == 0
    }

    /// Whether the slab at `base` was cut from the cushion, so it goes back with the mapping.
    fn holds(&self, base: *mut u8) -> bool {
        let offset = base.addr().wrapping_sub(self.region.addr());
        offset < self.region_len && self.owns_block(offset / SLAB_SIZE)
    }

    /// Unmaps `block`, a whole unused block, so a large object can have its address space.
    fn give_back(&mut self, block: *mut u8) {
        #[cfg(test)]
        if TEST_REFUSE_SLAB_RELEASE.get() {
            return;
        }
        let i = (block.addr() - self.region.addr()) / SLAB_SIZE;
        // Miri cannot unmap part of a mapping, so there the block stays mapped until the drop.
        if !cfg!(miri) {
            // SAFETY: `block` is a whole block of the mapping, and nothing uses it.
            let unmapped = unsafe { libc::munmap(block.cast(), SLAB_SIZE) };
            if unmapped != 0 {
                // Keep ownership in the mapping; the caller can try the remaining blocks.
                return;
            }
        }
        self.given_back |= 1 << i;
        #[cfg(test)]
        test_grant_release(SLAB_SIZE);
    }
}

impl Drop for Cushion {
    /// Unmaps each run of blocks the cushion still owns: the whole mapping in one call unless
    /// blocks were given back.
    fn drop(&mut self) {
        let count = self.block_count();
        let mut i = 0;
        while i < count {
            if !self.owns_block(i) {
                i += 1;
                continue;
            }
            let first = i;
            while i < count && self.owns_block(i) {
                i += 1;
            }
            // SAFETY: Blocks `first..i` lie in the mapping and the cushion still owns them.
            // Their slabs and blocks are no longer used.
            let unmapped = unsafe {
                libc::munmap(
                    self.region.add(first * SLAB_SIZE).cast(),
                    (i - first) * SLAB_SIZE,
                )
            };
            #[cfg(all(test, not(miri)))]
            if unmapped == 0 {
                test_grant_release((i - first) * SLAB_SIZE);
            }
            // A refused unmap at teardown leaks this run, without touching anybody else's memory.
            let _ = unmapped;
        }
        #[cfg(all(test, miri))]
        test_grant_release((count - self.given_back.count_ones() as usize) * SLAB_SIZE);
    }
}

/// Maps `len` bytes of fresh anonymous memory, which costs nothing until it is touched. Null
/// when the system refuses.
fn system_map(len: usize) -> *mut u8 {
    #[cfg(test)]
    {
        let (cap, held) = TEST_SYSTEM_GRANT.get();
        if held + len > cap {
            return ptr::null_mut();
        }
    }
    // SAFETY: A private anonymous mapping at an address the kernel picks overlaps nothing.
    let region = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if region == libc::MAP_FAILED {
        return ptr::null_mut();
    }
    #[cfg(test)]
    TEST_SYSTEM_GRANT.set({
        let (cap, held) = TEST_SYSTEM_GRANT.get();
        (cap, held + len)
    });
    region.cast()
}

/// Maps one aligned huge page and asks the system to back it as such. Without huge pages it is
/// ordinary memory. Null when the system refuses the mapping.
#[cfg(all(target_os = "linux", not(miri)))]
fn map_huge_page() -> *mut u8 {
    let len = 2 * HUGE_PAGE;
    let mapping = system_map(len);
    if mapping.is_null() {
        return mapping;
    }
    let before = mapping.align_offset(HUGE_PAGE);
    let after = len - before - HUGE_PAGE;
    // SAFETY: An aligned huge page lies within twice its size, and nothing uses the rest.
    unsafe {
        let page = mapping.add(before);
        for (start, len) in [(mapping, before), (page.add(HUGE_PAGE), after)] {
            if len != 0 && libc::munmap(start.cast(), len) == 0 {
                #[cfg(test)]
                test_grant_release(len);
            }
        }
        ask_for_huge_pages(page, HUGE_PAGE);
        page
    }
}

/// Asks the system to back the aligned huge pages in a block as such. A system without them
/// refuses, and the memory works all the same.
#[cfg(all(target_os = "linux", not(miri)))]
fn ask_for_huge_pages(block: *mut u8, len: usize) {
    let before = block.align_offset(HUGE_PAGE);
    let whole = len.saturating_sub(before) / HUGE_PAGE * HUGE_PAGE;
    if whole != 0 {
        // SAFETY: The range lies in the block, and the advice changes how the system backs it,
        // never what it holds.
        unsafe { libc::madvise(block.add(before).cast(), whole, libc::MADV_HUGEPAGE) };
    }
}

#[cfg(test)]
fn test_grant_release(len: usize) {
    TEST_SYSTEM_GRANT.set({
        let (cap, held) = TEST_SYSTEM_GRANT.get();
        (cap, held - len)
    });
}

/// One block for each size class, because a block stays with the class that took it, and spares
/// for large objects.
const CUSHION_BLOCKS: usize = NUM_SIZE_CLASSES + 6;

#[cfg(test)]
thread_local! {
    static TEST_MARK_RESCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_SLAB_RELEASE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_REFUSE_SLAB_RELEASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The most bytes the system allocator grants this thread's heap, and the bytes it holds,
    /// so tests can make it refuse.
    static TEST_SYSTEM_GRANT: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((usize::MAX, 0)) };
}

/// Memory for the heap from the system: a slab or a large object. Null when it refuses.
///
/// # Safety
/// `layout` has a non-zero size.
unsafe fn system_alloc(layout: Layout, zeroed: bool) -> *mut u8 {
    if has_own_mapping(layout.size()) {
        return system_map(layout.size());
    }
    #[cfg(test)]
    {
        let (cap, held) = TEST_SYSTEM_GRANT.get();
        if held + layout.size() > cap {
            return ptr::null_mut();
        }
    }
    // SAFETY: The caller guarantees a non-zero size.
    let block = unsafe {
        if zeroed {
            alloc_zeroed(layout)
        } else {
            alloc(layout)
        }
    };
    #[cfg(all(target_os = "linux", not(miri)))]
    if !block.is_null() && layout.size() >= HUGE_PAGE {
        ask_for_huge_pages(block, layout.size());
    }
    #[cfg(test)]
    if !block.is_null() {
        TEST_SYSTEM_GRANT.set({
            let (cap, held) = TEST_SYSTEM_GRANT.get();
            (cap, held + layout.size())
        });
    }
    block
}

/// Returns memory from `system_alloc` to where it came from.
///
/// # Safety
/// `block` came from `system_alloc` with `layout` and is not used again.
unsafe fn system_dealloc(block: *mut u8, layout: Layout) {
    if has_own_mapping(layout.size()) {
        // SAFETY: `system_alloc` mapped a block of this size, and the caller is done with it.
        unsafe { crate::platform::unmap_block(block.cast(), layout.size()) };
    } else {
        // SAFETY: The caller guarantees `block` was allocated with `layout`.
        unsafe { dealloc(block, layout) };
    }
    #[cfg(test)]
    test_grant_release(layout.size());
}

pub const GC_HEADER_SIZE: usize = std::mem::size_of::<GcHeader>();
const _: () = assert!(GC_HEADER_SIZE.is_multiple_of(GC_ALIGN));

/// Where an object's lock and hash word sits, relative to the object pointer. Compiled code's
/// inline `monitorenter` and `monitorexit` read and write it there.
pub const GC_HEADER_WORD_OFFSET: i32 = offset_of!(GcHeader, word) as i32 - GC_HEADER_SIZE as i32;
pub const GC_ALIGN: usize = 8;
const INITIAL_GC_THRESHOLD: usize = 1024 * 1024;
const SLAB_SIZE: usize = 64 * 1024;
const CARVE_BYTES: usize = 16 * 1024;
const NO_PARTIAL_SLAB: usize = usize::MAX;
/// Empty slabs that a collection leaves in the pool however few are in use.
const FEWEST_SPARES: usize = 16;
pub const NUM_SIZE_CLASSES: usize = SIZE_CLASSES.len();
const GC_POISON_BYTE: u8 = 0xDE;
pub const SIZE_CLASSES: [usize; 18] = [
    24, 32, 40, 48, 56, 64, 80, 96, 128, 136, 192, 256, 272, 512, 520, 1024, 2048, 4096,
];

const _: () = assert!(SIZE_CLASSES[NUM_SIZE_CLASSES - 1] < SIZE_POISONED as usize);

/// Rounds an object payload byte size up to `GC_ALIGN`.
#[inline]
pub const fn align_gc_payload(payload_size: usize) -> usize {
    (payload_size + (GC_ALIGN - 1)) & !(GC_ALIGN - 1)
}

pub(crate) fn read_gc_stress_env() -> usize {
    static ENV_STRESS: OnceLock<usize> = OnceLock::new();
    *ENV_STRESS
        .get_or_init(|| stress_interval_from(crate::privilege::own_variable("JRT_GC_STRESS")))
}

/// The collection interval a `JRT_GC_STRESS` value asks for, 0 for none.
fn stress_interval_from(raw: Option<std::ffi::OsString>) -> usize {
    let Some(raw) = raw else {
        return 0;
    };
    let text = raw
        .to_str()
        .unwrap_or_else(|| panic!("failed to read JRT_GC_STRESS: {raw:?} is not UTF-8"));
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "0" {
        0
    } else {
        trimmed.parse::<usize>().unwrap_or_else(|_| {
            panic!("invalid JRT_GC_STRESS={trimmed:?}: expected a non-negative integer")
        })
    }
}

/// Maximum total byte size (including `GcHeader` and `JrtArrayHeader`) handled by the inline
/// array allocation fast path. Covers slab classes up to 1024 bytes; larger arrays call
/// `jrt_alloc_array` so `ptr::write_bytes` zeroes multi-kilobyte payloads.
pub const INLINE_ARRAY_MAX_TOTAL_SIZE: usize = 1024;
pub const SIZE_CLASS_TABLE_LEN: usize = INLINE_ARRAY_MAX_TOTAL_SIZE / GC_ALIGN + 1;

/// The smallest size class that holds `total_size`, or `NUM_SIZE_CLASSES` when none does. Every
/// size-class lookup, in the runtime and through `JRT_SIZE_CLASS_TABLE` in generated code, comes
/// from this.
const fn search_size_class(total_size: usize) -> usize {
    let mut cls = 0;
    while cls < NUM_SIZE_CLASSES && total_size > SIZE_CLASSES[cls] {
        cls += 1;
    }
    cls
}

const fn build_size_class_table() -> [u8; SIZE_CLASS_TABLE_LEN] {
    let mut table = [0u8; SIZE_CLASS_TABLE_LEN];
    let mut i = 0;
    while i < SIZE_CLASS_TABLE_LEN {
        let cls = search_size_class(i * GC_ALIGN);
        assert!(
            cls < NUM_SIZE_CLASSES,
            "INLINE_ARRAY_MAX_TOTAL_SIZE must fit inside SIZE_CLASSES"
        );
        table[i] = cls as u8;
        i += 1;
    }
    table
}

/// Exported read-only lookup table mapping `total_size / GC_ALIGN` (for 8-byte aligned sizes up
/// to `INLINE_ARRAY_MAX_TOTAL_SIZE`) to the corresponding slab size-class index in `SIZE_CLASSES`.
#[unsafe(no_mangle)]
pub static JRT_SIZE_CLASS_TABLE: [u8; SIZE_CLASS_TABLE_LEN] = build_size_class_table();

/// Returns the smallest slab size class that holds `total_size` bytes (including `GcHeader`), or
/// `None` for large allocations that bypass slabs.
#[inline]
pub fn size_class_for(total_size: usize) -> Option<usize> {
    if total_size <= INLINE_ARRAY_MAX_TOTAL_SIZE {
        return Some(usize::from(
            JRT_SIZE_CLASS_TABLE[total_size.div_ceil(GC_ALIGN)],
        ));
    }
    let cls = search_size_class(total_size);
    (cls < NUM_SIZE_CLASSES).then_some(cls)
}

/// Exported fast-path allocator state read and updated directly by generated code.
///
/// Field layout and offsets are part of the ABI contract with `brolgac/src/codegen.rs`.
#[repr(C)]
pub struct GcFastAllocState {
    pub free_lists: [AtomicPtr<FreeSlot>; NUM_SIZE_CLASSES],
    pub bytes_live: AtomicUsize,
    /// Allocation threshold for the inline fast path, or `0` to force all allocations through the
    /// runtime (before `JRT_GC_STRESS` is initialized or whenever stress mode is active).
    pub fast_threshold: AtomicUsize,
}

impl GcFastAllocState {
    const fn new_const() -> Self {
        Self {
            free_lists: [const { AtomicPtr::new(ptr::null_mut()) }; NUM_SIZE_CLASSES],
            bytes_live: AtomicUsize::new(0),
            fast_threshold: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        for slot in &self.free_lists {
            slot.store(ptr::null_mut(), Ordering::Relaxed);
        }
        self.bytes_live.store(0, Ordering::Relaxed);
        self.fast_threshold.store(0, Ordering::Relaxed);
    }
}

/// The link name of `JRT_GC_ALLOC`. Generated code writes slab headers itself, so the name carries
/// a version of the runtime layouts, and a program built for one layout does not link against a
/// runtime of another. Change it with `GcHeader`, `GcFastAllocState` or `SIZE_CLASSES`, whose
/// indices are in generated code too, or `ITableEntry`, which generated code reads.
macro_rules! gc_alloc_symbol {
    () => {
        "JRT_GC_ALLOC_V5"
    };
}
pub const GC_ALLOC_SYMBOL: &str = gc_alloc_symbol!();

/// Exported fast-path GC allocator state accessed directly by generated code and `brolga-rt`.
#[unsafe(export_name = gc_alloc_symbol!())]
pub static JRT_GC_ALLOC: GcFastAllocState = GcFastAllocState::new_const();

/// Exported pending-exception slot polled directly by generated code (`load` + branch).
#[unsafe(no_mangle)]
pub static JRT_PENDING_EXCEPTION: AtomicPtr<JrtObjectHeader> = AtomicPtr::new(ptr::null_mut());

/// The lowest stack pointer at which a function that checks may start; 0 when no limit is armed.
/// Compiled prologues and the runtime's calls into Java compare against it.
#[unsafe(no_mangle)]
pub static JRT_STACK_LIMIT: AtomicUsize = AtomicUsize::new(0);

/// `ClassMeta` records of the classes whose objects the runtime creates itself. The compiler
/// emits one as data, laid out by this definition, and registers it at startup. A null entry
/// names a class the program does not contain.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RuntimeClassMetas {
    pub npe: *const ClassMeta,
    pub aioobe: *const ClassMeta,
    pub cce: *const ClassMeta,
    pub ae: *const ClassMeta,
    pub nase: *const ClassMeta,
    pub iae: *const ClassMeta,
    pub ise: *const ClassMeta,
    pub ase: *const ClassMeta,
    /// `Throwable[]`, which `Throwable.getSuppressed()` returns.
    pub throwable_array: *const ClassMeta,
    /// `CloneNotSupportedException`, which `Object.clone()` throws.
    pub cnse: *const ClassMeta,
    /// The `Cloneable` interface, whose record holds its interface id in `euler_in`.
    pub cloneable: *const ClassMeta,
    /// `String`. Every string the runtime allocates carries this record.
    pub string: *const ClassMeta,
    /// `StringIndexOutOfBoundsException`, which string indexing throws.
    pub sioobe: *const ClassMeta,
    /// `NumberFormatException`, which number parsing throws.
    pub nfe: *const ClassMeta,
    /// `OutOfMemoryError`, which a failed allocation throws.
    pub oom: *const ClassMeta,
    /// `StackOverflowError`, which a call past the stack limit throws.
    pub soe: *const ClassMeta,
    /// `long[]`, which holds a throwable's captured return addresses.
    pub long_array: *const ClassMeta,
    /// `char[]`, which `String.toCharArray()` returns.
    pub char_array: *const ClassMeta,
    /// `IncompatibleClassChangeError`, which a receiver that lacks an interface throws.
    pub icce: *const ClassMeta,
    /// `IllegalAccessError`, which `invokespecial` in an interface throws for such a receiver.
    pub illegal_access: *const ClassMeta,
}

impl RuntimeClassMetas {
    pub const fn new_const() -> Self {
        Self {
            npe: ptr::null(),
            aioobe: ptr::null(),
            cce: ptr::null(),
            ae: ptr::null(),
            nase: ptr::null(),
            iae: ptr::null(),
            ise: ptr::null(),
            ase: ptr::null(),
            throwable_array: ptr::null(),
            cnse: ptr::null(),
            cloneable: ptr::null(),
            string: ptr::null(),
            sioobe: ptr::null(),
            nfe: ptr::null(),
            oom: ptr::null(),
            soe: ptr::null(),
            long_array: ptr::null(),
            char_array: ptr::null(),
            icce: ptr::null(),
            illegal_access: ptr::null(),
        }
    }
}

/// An entry of the intern table.
struct Interned {
    string: *mut JrtObjectHeader,
    /// Whether the entry is a root. A literal's string is one, because generated code keeps it in
    /// a pointer global. A string that `String.intern` made is not, and its entry goes when the
    /// program no longer reaches the string.
    pinned: bool,
}

pub(crate) struct GcState {
    large_head: *mut LargePrefix,
    large_bytes: usize,
    table_bytes: usize,
    transient_bytes: usize,
    table_reservation: Option<heap_limit::TableReservation>,
    intern_capacity: usize,
    /// Bytes of the intern table's keys.
    intern_text_bytes: usize,
    /// What was given back to the C library since its last trim, which it may still hold.
    freed_bytes: usize,
    cgroup_unread: bool,
    cgroup_retry_at: usize,
    cgroup_wait: usize,
    slabs: Vec<Slab>,
    regions: SlabRegions,
    /// Descriptor index of a slab with an uncarved tail, or NO_PARTIAL_SLAB.
    partial_slabs: [usize; NUM_SIZE_CLASSES],
    empty_slabs: *mut EmptySlab,
    empty_count: usize,
    top_frame: *mut GcRootFrame,
    pub(crate) stack_top_fp: usize,
    process_heap: bool,
    /// Where stack traces end instead of at `stack_top_fp`, or 0. The collector walks past it.
    pub(crate) trace_top_fp: usize,
    safepoint_functions: std::borrow::Cow<'static, [SafepointFunction]>,
    safepoints: &'static [SafepointEntry],
    safepoint_offsets: &'static [u32],
    global_roots: Vec<*mut *mut JrtObjectHeader>,
    /// Interned strings, keyed by their UTF-16 code units.
    interned_strings: Option<HashMap<Vec<u16>, Interned>>,
    class_objects: Option<HashMap<usize, *mut JrtObjectHeader>>,
    /// How many entries `class_objects` has room promised for.
    class_object_slots: usize,
    enum_values: Option<HashMap<usize, EnumValues>>,
    exception_metas: RuntimeClassMetas,
    gc_threshold: usize,
    /// The most bytes any collection has found live. The threshold is twice this, so a
    /// collection taken while the live set dips does not set a low threshold that brings the
    /// next one early.
    peak_live: usize,
    collections: usize,
    /// The bytes the last collection left live.
    live_after: usize,
    stress_interval: Option<usize>,
    stress_allocs: usize,
    /// Every allocation goes through [`alloc_slow`], which counts it for a build with proof
    /// checks of `@NoAllocation`.
    watching_allocations: bool,
    /// The running stack's count, which a task switch saves and restores.
    allocations: u64,
    /// What a stress collection checks first, in a program built with proof checks.
    stack_check: Option<&'static StackCheck>,
    /// Maximum ordinary backing, included reserve and sampled tables; `usize::MAX` for none.
    heap_max: usize,
    /// Open reserve scopes. Allocation may use private backing and grow it after collection;
    /// `JRT_STACK_LIMIT` holds `stack_floor`.
    reserve_depth: usize,
    /// The armed stack limit, which `JRT_STACK_LIMIT` holds outside reserve scopes.
    stack_limit: usize,
    /// The stack limit inside a reserve scope.
    stack_floor: usize,
    cushion: Cushion,
    reserve: reserve::Storage,
    /// The mark worklist retained between unlimited collections. Finite collections bound its
    /// growth, allow a small floor near the maximum and release it after collection.
    /// Refused growth rescans marked objects instead (see [`Worklist`]).
    mark_stack: Vec<*mut JrtObjectHeader>,
    references: references::References,
    #[cfg(test)]
    counts: &'static HeapCounts,
}

impl GcState {
    const fn new_const() -> Self {
        Self {
            large_head: ptr::null_mut(),
            large_bytes: 0,
            table_bytes: 0,
            transient_bytes: 0,
            table_reservation: None,
            intern_capacity: 0,
            intern_text_bytes: 0,
            freed_bytes: 0,
            cgroup_unread: false,
            cgroup_retry_at: 0,
            cgroup_wait: 0,
            slabs: Vec::new(),
            regions: SlabRegions::new(),
            partial_slabs: [NO_PARTIAL_SLAB; NUM_SIZE_CLASSES],
            empty_slabs: ptr::null_mut(),
            empty_count: 0,
            top_frame: ptr::null_mut(),
            stack_top_fp: 0,
            process_heap: false,
            trace_top_fp: 0,
            safepoint_functions: std::borrow::Cow::Borrowed(&[]),
            safepoints: &[],
            safepoint_offsets: &[],
            global_roots: Vec::new(),
            interned_strings: None,
            class_objects: None,
            class_object_slots: 0,
            enum_values: None,
            exception_metas: RuntimeClassMetas::new_const(),
            gc_threshold: INITIAL_GC_THRESHOLD,
            peak_live: 0,
            collections: 0,
            live_after: 0,
            stress_interval: None,
            stress_allocs: 0,
            watching_allocations: false,
            allocations: 0,
            stack_check: None,
            heap_max: usize::MAX,
            reserve_depth: 0,
            stack_limit: 0,
            stack_floor: 0,
            cushion: Cushion::new(),
            reserve: reserve::Storage::new(),
            mark_stack: Vec::new(),
            references: references::References::new(),
            #[cfg(test)]
            counts: &UNWATCHED_HEAPS,
        }
    }

    /// Publishes `gc_threshold` for the inline allocation fast path when stress mode is known to
    /// be off, and keeps it `0` otherwise so every allocation enters `alloc_raw`.
    fn sync_fast_threshold(&self) {
        let fast = if matches!(self.stress_interval, Some(0)) && !self.watching_allocations {
            self.gc_threshold
        } else {
            0
        };
        JRT_GC_ALLOC.fast_threshold.store(fast, Ordering::Relaxed);
    }
}

/// The slabs and large objects a heap has taken from the system allocator and given back. A
/// test that counts them gives its heap a `HeapCounts` of its own, because other threads free
/// their heaps as they exit, which is after they have released `TEST_LOCK`.
#[cfg(test)]
struct HeapCounts {
    slabs_allocated: AtomicUsize,
    slabs_freed: AtomicUsize,
    large_allocated: AtomicUsize,
    large_freed: AtomicUsize,
    heap_trims: AtomicUsize,
}

#[cfg(test)]
impl HeapCounts {
    const fn new() -> Self {
        Self {
            slabs_allocated: AtomicUsize::new(0),
            slabs_freed: AtomicUsize::new(0),
            large_allocated: AtomicUsize::new(0),
            large_freed: AtomicUsize::new(0),
            heap_trims: AtomicUsize::new(0),
        }
    }
}

/// Shared by every heap no test is counting.
#[cfg(test)]
static UNWATCHED_HEAPS: HeapCounts = HeapCounts::new();

// A dying thread frees only the slabs and large objects it owns and never writes to
// `JRT_GC_ALLOC` or `JRT_PENDING_EXCEPTION`. Those statics are process-wide, and TLS
// destructors run after a thread has released any lock, so touching them here races with
// another thread using the runtime. Callers clear process-wide state via `reset_runtime`
// under their own lock before allocating.
impl Drop for GcState {
    fn drop(&mut self) {
        let mut curr = self.large_head;
        while !curr.is_null() {
            // SAFETY: Every node on `self.large_head` is a block `system_alloc` returned with
            // `GC_ALIGN` and `(*curr).size` bytes.
            unsafe {
                let next = (*curr).next;
                system_dealloc(curr as *mut u8, large_layout((*curr).size));
                curr = next;
            }
            #[cfg(test)]
            self.counts.large_freed.fetch_add(1, Ordering::Relaxed);
        }
        self.large_head = ptr::null_mut();
        reserve::release_storage(self);
        // The region owner frees active and pooled ordinary slabs with one call per region.
        #[cfg(test)]
        self.counts.slabs_freed.fetch_add(
            self.empty_count + self.slabs.iter().filter(|s| !s.base.is_null()).count(),
            Ordering::Relaxed,
        );
    }
}

#[inline(always)]
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn current_frame_pointer() -> usize {
    let fp: usize;
    // SAFETY: Reading `rbp` has no memory or side effects and returns the active frame pointer.
    unsafe {
        std::arch::asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    fp
}

#[inline(always)]
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(crate) fn current_frame_pointer() -> usize {
    let fp: usize;
    // SAFETY: Reading `x29` has no memory or side effects and returns the active frame pointer.
    unsafe {
        std::arch::asm!("mov {}, x29", out(reg) fp, options(nomem, nostack, preserves_flags));
    }
    fp
}

#[inline(always)]
#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
pub(crate) fn current_frame_pointer() -> usize {
    0
}

/// Keeps the process heap until the OS reclaims it. Resets still drop the whole state,
/// and sanitizer builds retain thread teardown so leaked allocations stay visible.
struct ThreadHeap(std::mem::ManuallyDrop<UnsafeCell<GcState>>);

impl ThreadHeap {
    fn get(&self) -> *mut GcState {
        self.0.get()
    }
}

impl Drop for ThreadHeap {
    fn drop(&mut self) {
        // SAFETY: TLS destruction has exclusive access to its heap.
        if cfg!(jrt_asan) || !unsafe { &*self.get() }.process_heap {
            // SAFETY: The wrapped state has not been dropped. ManuallyDrop prevents a second drop.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.0) };
        }
    }
}

thread_local! {
    static GC: ThreadHeap = const { ThreadHeap(std::mem::ManuallyDrop::new(UnsafeCell::new(GcState::new_const()))) };
}

/// Sets the stress interval for this thread's heap: 0 turns stress off whatever the environment
/// says, and `n > 0` collects every `n` allocations and poisons swept slots.
#[cfg(test)]
pub(crate) fn set_stress_interval(interval: usize) {
    with_gc(|state| {
        state.stress_interval = Some(interval);
        state.stress_allocs = 0;
        state.sync_fast_threshold();
    });
}

/// The number of entries in the intern table.
#[cfg(test)]
pub(crate) fn interned_string_count() -> usize {
    with_gc(|state| state.interned_strings.as_ref().map_or(0, HashMap::len))
}

/// Adds an unpinned entry for `string` to the intern table, whatever state `string` is in.
#[cfg(test)]
pub(crate) fn intern_unpinned_entry(units: &[u16], string: *mut JrtObjectHeader) {
    with_gc(|state| {
        state
            .interned_strings
            .get_or_insert_with(HashMap::new)
            .insert(
                units.to_vec(),
                Interned {
                    string,
                    pinned: false,
                },
            );
    });
}

#[cfg(debug_assertions)]
thread_local! {
    /// Whether a `with_gc` closure is running. Allocation and collection run inside one, so it is
    /// also their no-switch scope: a task switch asserts it is clear.
    static GC_BORROWED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn with_gc<R>(f: impl FnOnce(&mut GcState) -> R) -> R {
    #[cfg(debug_assertions)]
    let _borrow = {
        struct Release;
        impl Drop for Release {
            fn drop(&mut self) {
                GC_BORROWED.set(false);
            }
        }
        assert!(
            !GC_BORROWED.replace(true),
            "the GC state is borrowed once at a time"
        );
        Release
    };
    GC.with(|cell| {
        // SAFETY: Single-threaded mutator access within this thread-local GC state, which the
        // debug check above shows is not borrowed already.
        let state = unsafe { &mut *cell.get() };
        f(state)
    })
}

/// Whether the GC state is borrowed, which no task switch may be inside. Always false in
/// release builds, which do not track it.
pub(crate) fn gc_borrowed() -> bool {
    #[cfg(debug_assertions)]
    return GC_BORROWED.get();
    #[cfg(not(debug_assertions))]
    false
}

unsafe fn payload_to_header(obj: *mut JrtObjectHeader) -> *mut GcHeader {
    // SAFETY: Caller guarantees `obj` is a payload pointer returned by `alloc_raw`.
    unsafe { (obj as *mut u8).sub(GC_HEADER_SIZE) as *mut GcHeader }
}

unsafe fn header_to_payload(hdr: *mut GcHeader) -> *mut JrtObjectHeader {
    // SAFETY: Caller guarantees `hdr` is a `GcHeader` allocation of at least `GC_HEADER_SIZE`.
    unsafe { (hdr as *mut u8).add(GC_HEADER_SIZE) as *mut JrtObjectHeader }
}

/// Identity hash codes are 30 bits, positive and nonzero, because they share the header word with
/// the lock. They count up from 1 in the order they are first asked for and wrap from
/// `IDENTITY_HASH_MAX` to 1, so nothing but that order reaches them, and no address, ASLR offset
/// or clock does. Objects hashed in allocation order land in neighbouring buckets of a hash table,
/// as they sit in memory.
const IDENTITY_HASH_MAX: u32 = crate::sched::HASH_LIMIT - 1;
static LAST_IDENTITY_HASH: AtomicU32 = AtomicU32::new(0);

pub(crate) fn next_identity_hash() -> u32 {
    let last = LAST_IDENTITY_HASH.load(Ordering::Relaxed);
    let hash = if last == IDENTITY_HASH_MAX {
        1
    } else {
        last + 1
    };
    LAST_IDENTITY_HASH.store(hash, Ordering::Relaxed);
    hash
}

/// The header word of `obj`, which holds its lock and identity hash.
///
/// # Safety
/// `obj` must be a live heap object, and nothing else may use its header word while the
/// reference lives.
pub(crate) unsafe fn header_word<'a>(obj: *mut JrtObjectHeader) -> &'a mut u32 {
    // SAFETY: A live heap object has its `GcHeader` immediately before it.
    unsafe { &mut (*payload_to_header(obj)).word }
}

/// `System.identityHashCode`: 0 for null, otherwise the number stored in the object's `GcHeader`,
/// taken from the sequence on the first request. It stays the same for the object's life,
/// whatever the collector does to its address.
///
/// # Safety
/// If non-null, `obj` must be a live heap object.
#[inline]
pub unsafe fn identity_hash(obj: *const JrtObjectHeader) -> i32 {
    if obj.is_null() {
        return 0;
    }
    // SAFETY: A live heap object has its `GcHeader` immediately before it.
    unsafe {
        let word = &mut (*payload_to_header(obj.cast_mut())).word;
        let hash = match crate::sched::unlocked_hash(word, next_identity_hash) {
            Some(hash) => hash,
            None => {
                let tasks = crate::tasks::cooperative()
                    .expect("only a program that starts tasks writes a lock word");
                (tasks.identity_hash)(obj, word)
            }
        };
        // A hash has 30 bits, so it is positive as an `i32`.
        hash as i32
    }
}

/// The `LargePrefix` in front of a large object's header.
///
/// # Safety
/// `hdr` is the header of an allocated object.
unsafe fn large_prefix(hdr: *mut GcHeader) -> *mut LargePrefix {
    // SAFETY: The caller guarantees `hdr` is an object's header.
    let kind = unsafe { (*hdr).kind };
    assert!(
        matches!(kind, HEAP_KIND_LARGE | HEAP_KIND_RESERVE_LARGE),
        "header is not a large object's"
    );
    // SAFETY: A large object's header follows its prefix in the same block.
    unsafe { (hdr as *mut u8).sub(LARGE_PREFIX_SIZE) as *mut LargePrefix }
}

/// The header of the large object `prefix` belongs to.
///
/// # Safety
/// `prefix` is on `GcState::large_head`.
unsafe fn large_header(prefix: *mut LargePrefix) -> *mut GcHeader {
    // SAFETY: The header follows the prefix in the same block.
    unsafe { (prefix as *mut u8).add(LARGE_PREFIX_SIZE) as *mut GcHeader }
}

fn large_layout(block_size: usize) -> Layout {
    Layout::from_size_align(block_size, GC_ALIGN).expect("valid large object layout")
}

#[cold]
#[inline(never)]
/// Supplies free slots of `class_idx`, or returns null when the system allocator
/// has no slab to give.
///
/// The slab list also keeps room for every cushion block, so a reserve scope that carves one
/// never needs the allocator for the list.
fn refill_size_class(state: &mut GcState, class_idx: usize) -> *mut GcHeader {
    let partial = state.partial_slabs[class_idx];
    if partial != NO_PARTIAL_SLAB {
        assert_eq!(state.slabs[partial].class(), class_idx);
        return extend_slab(state, partial);
    }
    if !state.empty_slabs.is_null() {
        let empty = state.empty_slabs;
        // SAFETY: The pool owns this unused slab. Removing it precedes carving its slots.
        state.empty_slabs = unsafe { (*empty).next };
        state.empty_count -= 1;
        // Removing an active slab never reduces the vector's capacity, so reuse needs no reserve.
        // SAFETY: Pool metadata remains intact until carving starts.
        let previous_class = unsafe { (*empty).class_idx };
        let result = if previous_class == class_idx {
            reuse_slab(state, empty.cast(), class_idx)
        } else {
            carve_slab(state, empty.cast(), class_idx)
        };
        #[cfg(test)]
        state.counts.slabs_allocated.fetch_sub(1, Ordering::Relaxed);
        return result;
    }
    let slab = if state.heap_max == usize::MAX {
        let slab = allocate_slab(&mut state.regions, state.slabs.len());
        if slab.is_null() {
            return ptr::null_mut();
        }
        let needed = state.slabs.len() + 1 + state.cushion.blocks.len();
        if !reserve_slab_list(&mut state.slabs, needed) {
            // SAFETY: The newly acquired slab is unused; its region owner retains it on refusal.
            unsafe { release_slab(&mut state.regions, slab) };
            return ptr::null_mut();
        }
        slab
    } else {
        let slab = heap_limit::acquire_slab(state);
        if slab.is_null() {
            return ptr::null_mut();
        }
        slab
    };
    carve_slab(state, slab, class_idx)
}

/// Makes the slab list hold `needed` slabs, or says the allocator refused. The list grows to a
/// power of two or twice the cushion, whichever is larger, so a small program's first refill is its only
/// growth, whether or not the cushion is armed yet.
#[inline(always)]
fn reserve_slab_list(slabs: &mut Vec<Slab>, needed: usize) -> bool {
    needed <= slabs.capacity()
        || slabs
            .try_reserve_exact(slab_list_capacity(needed) - slabs.len())
            .is_ok()
}

fn slab_list_capacity(needed: usize) -> usize {
    needed.next_power_of_two().max(2 * CUSHION_BLOCKS)
}

/// Carves a fresh, pooled or cushion block into a slab of `class_idx`.
/// Returns its first slot and puts the rest on the free list. The slab list must have room for
/// one more slab.
fn carve_slab(state: &mut GcState, slab: *mut u8, class_idx: usize) -> *mut GcHeader {
    add_slab(state, slab, class_idx, 0);
    extend_slab(state, state.slabs.len() - 1)
}

fn add_slab(state: &mut GcState, base: *mut u8, class_idx: usize, carved: usize) {
    assert!(
        state.slabs.len() < state.slabs.capacity(),
        "the slab list has room for the new slab"
    );
    let index = state.slabs.len();
    state.slabs.push(Slab {
        base,
        class_idx: u8::try_from(class_idx).expect("the size class fits in a byte"),
        carved,
        reserved: false,
    });
    if carved < SLAB_SIZE / SIZE_CLASSES[class_idx] {
        state.partial_slabs[class_idx] = index;
    }
    #[cfg(test)]
    state.counts.slabs_allocated.fetch_add(1, Ordering::Relaxed);
}

/// Keeps the sweep's free chain when a pooled slab, whose slots are all carved, serves its old
/// class.
fn reuse_slab(state: &mut GcState, slab: *mut u8, class_idx: usize) -> *mut GcHeader {
    let carved = SLAB_SIZE / SIZE_CLASSES[class_idx];
    add_slab(state, slab, class_idx, carved);
    let head = JRT_GC_ALLOC.free_lists[class_idx].load(Ordering::Relaxed);
    let slot_size = SIZE_CLASSES[class_idx];
    // SAFETY: Sweep linked every slot except the first, which holds the pool node. A slab has at
    // least two.
    let head = unsafe {
        (*slab.add((carved - 1) * slot_size).cast::<FreeSlot>()).next = head;
        slab.add(slot_size).cast()
    };
    JRT_GC_ALLOC.free_lists[class_idx].store(head, Ordering::Relaxed);
    slab.cast()
}

/// Prepares the next bounded run, leaving its first slot to the caller. No tail byte is read.
fn extend_slab(state: &mut GcState, index: usize) -> *mut GcHeader {
    let slab = &mut state.slabs[index];
    let class = slab.class();
    let slot_size = SIZE_CLASSES[class];
    let start = slab.carved;
    let end = (start + (CARVE_BYTES / slot_size).max(1)).min(SLAB_SIZE / slot_size);
    assert!(start < end, "a partial slab has uncarved slots");
    let mut head = JRT_GC_ALLOC.free_lists[class].load(Ordering::Relaxed);
    for i in (start + 1..end).rev() {
        // SAFETY: This whole aligned slot is inside the owned slab's uncarved tail.
        let block = unsafe { slab.base.add(i * slot_size).cast::<FreeSlot>() };
        // SAFETY: The slot is unallocated and large enough for the free header and link.
        unsafe {
            (*block).next = head;
            (*block).header = GcHeader {
                state: SLOT_FREE,
                kind: HEAP_KIND_SLAB,
                size: 0,
                word: 0,
            };
        }
        head = block;
    }
    slab.carved = end;
    if end == SLAB_SIZE / slot_size {
        state.partial_slabs[class] = NO_PARTIAL_SLAB;
    }
    JRT_GC_ALLOC.free_lists[class].store(head, Ordering::Relaxed);
    // SAFETY: The first slot of the new run is wholly inside this owned slab.
    unsafe { slab.base.add(start * slot_size).cast() }
}

/// Allocates as generated code's inline path does when it can: a slab size class with a free slot,
/// under the threshold. `fast_threshold` is 0 in stress mode and until the first slow allocation has
/// read `JRT_GC_STRESS`, so those allocations always reach `alloc_slow` and its collection check.
///
/// Returns null, with the heap as the collection left it, when the allocation would pass the
/// maximum heap or the system allocator fails. The caller throws `OutOfMemoryError` after
/// releasing the GC state.
#[inline]
fn alloc_raw(state: &mut GcState, payload_size: usize, entry_fp: usize) -> *mut JrtObjectHeader {
    alloc_payload::<true>(state, payload_size, entry_fp)
}

/// As `alloc_raw`, but the payload holds whatever the memory held, for a caller that writes all
/// of it. A debug build fills it with the poison byte, so that a byte left unwritten shows.
///
/// The caller writes the whole aligned payload, the object's header included, before anything
/// that could collect and before the object can be reached.
#[inline]
fn alloc_unfilled(
    state: &mut GcState,
    payload_size: usize,
    entry_fp: usize,
) -> *mut JrtObjectHeader {
    let obj = alloc_payload::<false>(state, payload_size, entry_fp);
    poison_unfilled(obj, payload_size);
    obj
}

/// The allocation that cannot collect, and so needs neither roots nor the collector's state: a
/// free slot of a slab size class under the threshold. Null when there is none.
#[inline]
fn pop_free_slot<const ZEROED: bool>(payload_size: usize) -> *mut JrtObjectHeader {
    let aligned_payload = align_gc_payload(payload_size);
    let total_size = GC_HEADER_SIZE + aligned_payload;
    let bytes_live = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
    if bytes_live + total_size <= JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed)
        && let Some(class_idx) = size_class_for(total_size)
    {
        let hdr = JRT_GC_ALLOC.free_lists[class_idx].load(Ordering::Relaxed);
        if !hdr.is_null() {
            // SAFETY: Every node on `JRT_GC_ALLOC.free_lists[class_idx]` is an unallocated slot of
            // `SIZE_CLASSES[class_idx] >= total_size` bytes, so the header and the aligned payload
            // fit. Popping it leaves the list well formed. The header writes and the zeroing are
            // the ones `alloc_slow` makes, so the heap ends in the same state.
            unsafe {
                JRT_GC_ALLOC.free_lists[class_idx].store((*hdr).next, Ordering::Relaxed);
                let hdr = hdr as *mut GcHeader;
                write_slab_header(hdr, total_size);
                let payload = header_to_payload(hdr);
                if ZEROED {
                    ptr::write_bytes(payload as *mut u8, 0, aligned_payload);
                }
                JRT_GC_ALLOC
                    .bytes_live
                    .store(bytes_live + total_size, Ordering::Relaxed);
                return payload;
            }
        }
    }
    ptr::null_mut()
}

/// Fills an unfilled allocation with the poison byte in a debug build.
#[inline]
fn poison_unfilled(obj: *mut JrtObjectHeader, payload_size: usize) {
    if cfg!(debug_assertions) && !obj.is_null() {
        // SAFETY: A fresh allocation holds the aligned payload.
        unsafe {
            ptr::write_bytes(
                obj.cast::<u8>(),
                GC_POISON_BYTE,
                align_gc_payload(payload_size),
            );
        }
    }
}

/// The allocation behind `alloc_raw` and `alloc_unfilled`; `ZEROED` says whether the payload is
/// cleared.
#[inline]
fn alloc_payload<const ZEROED: bool>(
    state: &mut GcState,
    payload_size: usize,
    entry_fp: usize,
) -> *mut JrtObjectHeader {
    let obj = pop_free_slot::<ZEROED>(payload_size);
    if !obj.is_null() {
        return obj;
    }
    alloc_slow(state, payload_size, ZEROED, entry_fp)
}

#[inline(never)]
fn alloc_slow(
    state: &mut GcState,
    payload_size: usize,
    zeroed: bool,
    entry_fp: usize,
) -> *mut JrtObjectHeader {
    let aligned_payload = align_gc_payload(payload_size);
    let total_size = GC_HEADER_SIZE + aligned_payload;
    state.allocations = state.allocations.wrapping_add(1);

    let stress_interval = *state.stress_interval.get_or_insert_with(read_gc_stress_env);
    let stress_triggered = if stress_interval > 0 {
        state.stress_allocs += 1;
        if state.stress_allocs >= stress_interval {
            state.stress_allocs = 0;
            true
        } else {
            false
        }
    } else {
        false
    };

    let counted = counted_size(total_size);
    let bytes_live = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
    // Threshold and stress collections apply the ordinary soft budget.
    let mut collected = stress_triggered || bytes_live + counted > state.gc_threshold;
    if collected {
        collect_locked(state, entry_fp);
    }
    let in_reserve = state.reserve_depth > 0;

    // Each refusal halves the soft budget; the fourth clears everything before OOM.
    let clear = if zeroed { aligned_payload } else { 0 };
    let mut released_spares = false;
    let mut pressure = if state.references.clear_soft {
        references::PRESSURE_STEPS
    } else {
        0
    };
    let (hdr, placement) = loop {
        match place(state, total_size, clear) {
            Ok(placed) => break placed,
            // Private room that is free already needs no collection, or each error at a full heap
            // would cost one.
            Err(_) if in_reserve && reserve::has_room(state, total_size) => {
                break reserve::place(state, total_size, clear).expect("private room is free");
            }
            Err(_)
                if !collected
                    || (state.references.has_soft && pressure < references::PRESSURE_STEPS) =>
            {
                pressure += 1;
                if pressure == references::PRESSURE_STEPS
                    || !state.references.has_soft
                    || state.heap_max == usize::MAX
                {
                    pressure = references::PRESSURE_STEPS;
                    collect_clearing_soft_locked(state, entry_fp);
                } else {
                    state.references.pressure = pressure;
                    collect_locked(state, entry_fp);
                    state.references.pressure = 0;
                }
                collected = true;
            }
            Err(_) if !released_spares => {
                release_spares(state, size_class_for(total_size).is_some());
                released_spares = true;
            }
            Err(refused) if in_reserve => {
                if let Some(placed) = reserve::place(state, total_size, clear) {
                    break placed;
                }
                return system_allocator_failed(true, refused);
            }
            Err(refused) => return system_allocator_failed(in_reserve, refused),
        }
    };

    // SAFETY: `hdr` is a fresh, aligned, non-null allocation of at least `GC_HEADER_SIZE` bytes,
    // and a large object's block starts with room for its prefix.
    unsafe {
        match placement {
            Placement::Slab => write_slab_header(hdr, total_size),
            Placement::Large | Placement::ReserveLarge(_) => {
                hdr.write(GcHeader {
                    state: SLOT_UNMARKED,
                    kind: if matches!(placement, Placement::ReserveLarge(_)) {
                        HEAP_KIND_RESERVE_LARGE
                    } else {
                        HEAP_KIND_LARGE
                    },
                    size: 0,
                    word: 0,
                });
                let prefix = large_prefix(hdr);
                prefix.write(LargePrefix {
                    next: state.large_head,
                    size: match placement {
                        Placement::ReserveLarge(size) => size,
                        _ => counted,
                    },
                });
                state.large_head = prefix;
            }
        }
    }
    let live_after_gc = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
    JRT_GC_ALLOC.bytes_live.store(
        live_after_gc
            + match placement {
                Placement::ReserveLarge(size) => size,
                _ => counted,
            },
        Ordering::Relaxed,
    );
    state.sync_fast_threshold();

    // SAFETY: `hdr` points to the `GcHeader` prefix of the allocation just created.
    unsafe { header_to_payload(hdr) }
}

/// The bytes an allocation of `total_size` adds to `bytes_live`, and so the bytes the threshold
/// is checked against. A slab object counts its header and payload, a
/// large object its whole block, prefix included.
fn counted_size(total_size: usize) -> usize {
    match size_class_for(total_size) {
        Some(_) => total_size,
        None => LARGE_PREFIX_SIZE + total_size,
    }
}

/// Where `place` put an allocation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// A slot of a slab size class.
    Slab,
    /// A block of its own, which `alloc_slow` links into `GcState::large_head`.
    Large,
    /// Backing owned by reserve scopes, including its reusable capacity.
    ReserveLarge(usize),
}

/// Takes a free slot of `total_size`'s size class, carving a new slab when the class has none,
/// or a block of its own for a large object. Returns the layout the system allocator refused
/// otherwise. `clear` is the number of payload bytes to zero: all of the aligned payload, or 0
/// for an allocation the caller fills.
fn place(
    state: &mut GcState,
    total_size: usize,
    clear: usize,
) -> Result<(*mut GcHeader, Placement), Layout> {
    if let Some(class_idx) = size_class_for(total_size) {
        let block = JRT_GC_ALLOC.free_lists[class_idx].load(Ordering::Relaxed);
        let hdr = if !block.is_null() {
            // SAFETY: Every node on `JRT_GC_ALLOC.free_lists[class_idx]` is a valid unallocated
            // slab block.
            let next = unsafe { (*block).next };
            JRT_GC_ALLOC.free_lists[class_idx].store(next, Ordering::Relaxed);
            block as *mut GcHeader
        } else {
            let slab = refill_size_class(state, class_idx);
            if slab.is_null() {
                return Err(slab_layout());
            }
            slab
        };
        // SAFETY: `hdr` owns at least `GC_HEADER_SIZE + clear` bytes.
        unsafe {
            let payload = header_to_payload(hdr) as *mut u8;
            ptr::write_bytes(payload, 0, clear);
        }
        Ok((hdr, Placement::Slab))
    } else {
        let layout = large_layout(counted_size(total_size));
        // Small allocations reuse pooled slabs directly. A large one needs their
        // regions back before the next pressure pass takes more from a soft cache.
        if !state.may_acquire(layout.size()) && state.references.has_soft {
            release_empty_slabs(state, true);
        }
        if !state.may_acquire(layout.size()) {
            return Err(layout);
        }
        heap_limit::release_freed(state, layout.size());
        // SAFETY: The layout is non-zero.
        let raw = unsafe { system_alloc(layout, clear != 0) };
        if raw.is_null() {
            return Err(layout);
        }
        state.large_bytes += layout.size();
        #[cfg(test)]
        state.counts.large_allocated.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The block holds the prefix, then the header and payload.
        Ok((
            unsafe { raw.add(LARGE_PREFIX_SIZE) } as *mut GcHeader,
            Placement::Large,
        ))
    }
}

/// The system allocator refused after a collection. Outside a reserve scope the allocation
/// fails. Inside one the error itself cannot be built, even from the cushion, so the process
/// aborts. It prints the line std's allocation error hook starts with, and nothing after it,
/// because that hook goes on to print a backtrace of instruction pointers when `RUST_BACKTRACE`
/// asks for one.
#[cold]
fn system_allocator_failed(in_reserve: bool, layout: Layout) -> *mut JrtObjectHeader {
    if in_reserve {
        use std::io::Write;

        // A write that fails must not panic, and this one allocates nothing.
        let _ = writeln!(
            std::io::stderr(),
            "memory allocation of {} bytes failed",
            layout.size()
        );
        std::process::abort();
    }
    ptr::null_mut()
}

/// The fewest worklist entries a collection leaves allocated.
const MARK_STACK_KEPT: usize = 1024;

/// Maps the cushion's blocks, as many as the system gives, in one mapping, and makes sure that
/// memory running out can be reported. The limits call this when they are armed.
pub fn arm_cushion() {
    #[cfg(target_os = "macos")]
    crate::make_locks();
    with_gc(|state| {
        assert!(state.cushion.region.is_null(), "the limits are armed once");
        for count in (1..=CUSHION_BLOCKS).rev() {
            if !state.may_acquire(count * SLAB_SIZE) {
                continue;
            }
            let region = system_map(count * SLAB_SIZE);
            if region.is_null() {
                continue;
            }
            let blocks = (0..count)
                // SAFETY: Each block lies inside the `count * SLAB_SIZE` bytes just mapped.
                .map(|i| unsafe { region.add(i * SLAB_SIZE) })
                .collect();
            state.cushion = Cushion {
                region,
                region_len: count * SLAB_SIZE,
                blocks,
                given_back: 0,
            };
            // The slab list has room for every block from the start, so a block taken as a slab
            // never needs the allocator. Without that room no block could be used, so the
            // cushion is given up, which unmaps it.
            let needed = state.slabs.len() + state.empty_count + count;
            if !reserve_slab_list(&mut state.slabs, needed) {
                state.cushion = Cushion::new();
            }
            state.sample_tables();
            return;
        }
    });
}

/// Runs `f` with private reserve backing and the stack limit lowered to its floor: building
/// errors, their messages, `Class` objects and literals. Kept errors may grow past the maximum.
/// Scopes nest.
pub fn in_reserve<R>(f: impl FnOnce() -> R) -> R {
    with_gc(|state| {
        if state.reserve_depth == 0 {
            JRT_STACK_LIMIT.store(state.stack_floor, Ordering::Relaxed);
        }
        state.reserve_depth += 1;
    });
    let result = f();
    with_gc(|state| {
        state.reserve_depth -= 1;
        if state.reserve_depth == 0 {
            JRT_STACK_LIMIT.store(state.stack_limit, Ordering::Relaxed);
        }
    });
    result
}

/// The running stack's count of allocations. From the first call on, every allocation is
/// counted, those that compiled code would make inline included.
pub(crate) fn watch_allocations() -> u64 {
    with_gc(|state| {
        state.watching_allocations = true;
        state.sync_fast_threshold();
        state.allocations
    })
}

/// Runs `f` without charging its allocations to a marked method: made-once strings and the
/// runtime's construction of an implicit `VirtualMachineError`.
pub(crate) fn uncounted_allocations<R>(f: impl FnOnce() -> R) -> R {
    let before = with_gc(|state| state.allocations);
    let result = f();
    with_gc(|state| state.allocations = before);
    result
}

/// The collector's state that belongs to one stack. A task switch saves the outgoing stack's and
/// installs the incoming one's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StackState {
    pub(crate) top_frame: *mut GcRootFrame,
    pub(crate) stack_top_fp: usize,
    pub(crate) trace_top_fp: usize,
    pub(crate) stack_limit: usize,
    pub(crate) stack_floor: usize,
    /// The allocations made while this stack ran, counted once [`watch_allocations`] has run.
    pub(crate) allocations: u64,
}

impl StackState {
    /// A stack with no frames yet. Its first frame sets its top and limits.
    pub(crate) const FRESH: Self = Self {
        top_frame: ptr::null_mut(),
        stack_top_fp: 0,
        trace_top_fp: 0,
        stack_limit: 0,
        stack_floor: 0,
        allocations: 0,
    };
}

/// A root the scheduler gives the collector.
pub(crate) enum TaskRoot {
    /// A suspended task's stack, walked from the frame that called the switch.
    Stack {
        stack: StackState,
        suspended_fp: usize,
    },
    /// An object the scheduler holds, such as an unstarted task's `Runnable`.
    Object(*mut JrtObjectHeader),
}

/// Installs `next` as the running stack's state and returns the state it replaces. A switch
/// happens with no exception pending, outside reserve scopes, and outside any borrow of the GC
/// state, which allocation and collection hold throughout.
pub(crate) fn swap_stack_state(next: StackState) -> StackState {
    assert!(!gc_borrowed(), "no task switch inside a GC borrow");
    assert!(!in_callback(), "no task switch inside a callback from C");
    assert!(
        JRT_PENDING_EXCEPTION.load(Ordering::Relaxed).is_null(),
        "no task switch with an exception pending"
    );
    with_gc(|state| {
        assert_eq!(
            state.reserve_depth, 0,
            "no task switch inside a reserve scope"
        );
        let prev = StackState {
            top_frame: state.top_frame,
            stack_top_fp: state.stack_top_fp,
            trace_top_fp: state.trace_top_fp,
            stack_limit: state.stack_limit,
            stack_floor: state.stack_floor,
            allocations: state.allocations,
        };
        state.allocations = next.allocations;
        state.top_frame = next.top_frame;
        state.stack_top_fp = next.stack_top_fp;
        state.trace_top_fp = next.trace_top_fp;
        state.stack_limit = next.stack_limit;
        state.stack_floor = next.stack_floor;
        JRT_STACK_LIMIT.store(next.stack_limit, Ordering::Relaxed);
        publish_stack_top(next.stack_top_fp);
        prev
    })
}

/// Gives the running stack, which has no frames above `top_fp`, its top and its limits.
pub(crate) fn start_stack(top_fp: usize, limit: usize, floor: usize) {
    with_gc(|state| {
        assert!(
            state.top_frame.is_null() && state.stack_top_fp == 0,
            "a stack starts once"
        );
        state.stack_top_fp = top_fp;
    });
    publish_stack_top(top_fp);
    set_stack_limit(limit, floor);
}

/// Drops what the running task holds that only its own frames would release: open reserve
/// scopes and a pending exception. Its frames never run again.
pub(crate) fn abandon_running_frames() {
    JRT_PENDING_EXCEPTION.store(ptr::null_mut(), Ordering::Relaxed);
    with_gc(|state| state.reserve_depth = 0);
}

/// Ends stack traces at the frame `fp`, or at `main` for 0. Returns the earlier setting.
pub(crate) fn set_trace_top(fp: usize) -> usize {
    with_gc(|state| std::mem::replace(&mut state.trace_top_fp, fp))
}

/// Arms the limits again for code that runs above frames that will never resume, which ends any
/// reserve scope they opened.
pub(crate) fn restart_stack_limit(limit: usize, floor: usize) {
    with_gc(|state| state.reserve_depth = 0);
    set_stack_limit(limit, floor);
}

/// Arms the stack limit and the floor that reserve scopes lower it to.
pub fn set_stack_limit(limit: usize, floor: usize) {
    with_gc(|state| {
        assert_eq!(
            state.reserve_depth, 0,
            "limits are armed outside reserve scopes"
        );
        state.stack_limit = limit;
        state.stack_floor = floor;
        JRT_STACK_LIMIT.store(limit, Ordering::Relaxed);
    });
}

/// Whether the caller's frame is below the stack limit, so a call into Java must throw
/// `StackOverflowError` instead.
pub fn stack_exhausted() -> bool {
    current_frame_pointer() < JRT_STACK_LIMIT.load(Ordering::Relaxed)
}

/// Sets the maximum heap, `usize::MAX` for none.
pub fn set_heap_max(max: usize) {
    with_gc(|state| {
        state.cgroup_unread = false;
        state.cgroup_retry_at = 0;
        state.cgroup_wait = 0;
        state.heap_max = max;
        state.sample_tables();
        state.gc_threshold = state.gc_threshold.min(max);
        state.sync_fast_threshold();
    });
}

/// The maximum heap, `usize::MAX` when there is none.
pub fn heap_max() -> usize {
    with_gc(|state| {
        state.read_default_maximum();
        state.heap_max
    })
}

/// The heap as `Runtime`'s memory methods report it. `free <= total <= max` always holds.
#[derive(Debug, Clone, Copy)]
pub struct HeapMemory {
    /// The maximum heap, or [`physical_memory`] when there is none.
    pub max: usize,
    /// Owned backing plus sampled collector storage, bounded by the selected maximum.
    pub total: usize,
    /// Approximate object room in owned backing, excluding tables and the reserve. Garbage not
    /// yet collected counts as used.
    pub free: usize,
}

pub fn heap_memory() -> HeapMemory {
    with_gc(|state| {
        state.read_default_maximum();
        heap_limit::memory(state)
    })
}

/// The machine's physical memory in bytes, or `usize::MAX` when the system does not say. A
/// container's tighter limit is applied separately.
#[cfg(not(miri))]
fn system_physical_memory() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        // SAFETY: `sysconf` has no preconditions.
        let (pages, page_size) = unsafe {
            (
                libc::sysconf(libc::_SC_PHYS_PAGES),
                libc::sysconf(libc::_SC_PAGESIZE),
            )
        };
        // A failed call returns -1.
        match (usize::try_from(pages), usize::try_from(page_size)) {
            (Ok(pages), Ok(page_size)) => pages.saturating_mul(page_size),
            _ => usize::MAX,
        }
    })
}

/// Miri models no machine to ask.
#[cfg(miri)]
fn system_physical_memory() -> usize {
    usize::MAX
}

/// Physical memory, cached on the first request; a test can substitute a machine size.
pub fn physical_memory() -> usize {
    #[cfg(test)]
    if let Some(bytes) = TEST_PHYSICAL_MEMORY.get() {
        TEST_PHYSICAL_MEMORY_READS.set(TEST_PHYSICAL_MEMORY_READS.get() + 1);
        return bytes;
    }
    system_physical_memory()
}

#[cfg(test)]
thread_local! {
    static TEST_PHYSICAL_MEMORY: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static TEST_PHYSICAL_MEMORY_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A heap size as a Java `long`. A size past `Long.MAX_VALUE` gives `Long.MAX_VALUE`, which
/// `Runtime.maxMemory` documents as no limit.
fn java_size(bytes: usize) -> i64 {
    i64::try_from(bytes).unwrap_or(i64::MAX)
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_max_memory() -> i64 {
    let maximum = heap_max();
    java_size(if maximum == usize::MAX {
        physical_memory()
    } else {
        maximum
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_total_memory() -> i64 {
    java_size(with_gc(|state| {
        state.read_default_maximum();
        heap_limit::totals(state).1
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_free_memory() -> i64 {
    java_size(heap_memory().free)
}

/// Throws `OutOfMemoryError("Java heap space")` for an allocation that failed.
#[cold]
pub fn throw_out_of_memory() {
    throw_out_of_memory_with("Java heap space");
}

/// The longest array the JVM allocates, for every element type. A longer one is refused before
/// the heap is consulted.
pub const MAX_ARRAY_LENGTH: i32 = i32::MAX - 2;

/// Throws `OutOfMemoryError("Requested array size exceeds VM limit")` for an array longer than
/// `MAX_ARRAY_LENGTH`.
#[cold]
pub fn throw_array_size_limit() {
    throw_out_of_memory_with("Requested array size exceeds VM limit");
}

/// The longest string the runtime builds, in UTF-16 code units: a string's length is an `i32`.
pub const MAX_STRING_LENGTH: usize = i32::MAX as usize;

/// Throws `OutOfMemoryError("Overflow: String length out of range")` for a string longer than
/// `MAX_STRING_LENGTH`.
#[cold]
pub fn throw_string_length_overflow() {
    throw_out_of_memory_with("Overflow: String length out of range");
}

/// Clears soft targets before the runtime raises an `OutOfMemoryError` for something other
/// than a refused allocation on the managed heap, which has cleared them already.
pub(crate) fn clear_soft_before_oom() {
    let entry_fp = current_frame_pointer();
    with_gc(|state| {
        if state.references.has_soft {
            collect_clearing_soft_locked(state, entry_fp);
        }
    });
}

/// A collection that clears every softly reachable target.
fn collect_clearing_soft() {
    let entry_fp = current_frame_pointer();
    with_gc(|state| collect_clearing_soft_locked(state, entry_fp));
}

/// Throws `OutOfMemoryError("Java heap space")` where a refusal has just run a clearing
/// collection, and so runs no second one. `alloc_slow` returns null only after it has cleared
/// every soft reference it could.
#[cold]
pub(crate) fn throw_out_of_memory_after_clearing() {
    let meta = runtime_class_meta(|m| m.oom);
    crate::raise_vm_error(
        meta,
        "java.lang.OutOfMemoryError",
        Some(format_args!("Java heap space")),
    );
}

fn throw_out_of_memory_with(message: &str) {
    let meta = runtime_class_meta(|m| m.oom);
    crate::throw_vm_error(
        meta,
        "java.lang.OutOfMemoryError",
        Some(format_args!("{message}")),
    );
}

/// Visits the return address of every frame from `entry_fp` up to `stack_top_fp`, the top frame
/// of the stack: the C-ABI `main`'s, or a task's first frame. Each call passes the frame pointer
/// of the frame the address returns into. Every frame on the way keeps a frame pointer: Cranelift
/// preserves them, and `brolga-rt` refuses to build without `-C force-frame-pointers=yes`. Stops
/// early when `visit` returns false. Returns the frame pointer the walk stopped at, which is
/// `stack_top_fp` when the chain reached the top.
#[cfg(not(windows))]
pub(crate) fn walk_frames(
    stack_top_fp: usize,
    entry_fp: usize,
    mut visit: impl FnMut(usize, usize) -> bool,
) -> usize {
    if stack_top_fp == 0 || entry_fp == 0 {
        return 0;
    }
    let mut fp = entry_fp;
    while fp != 0 && fp < stack_top_fp {
        // SAFETY: `fp` points to an active frame below the stack's top frame, where `[fp]` holds
        // the caller's FP and `[fp + 8]` holds the caller's return address.
        let (caller_fp, ret_pc) = unsafe {
            let next_fp = *(fp as *const usize);
            let ret_addr = *((fp + 8) as *const usize);
            (next_fp, ret_addr)
        };
        if caller_fp <= fp || caller_fp > stack_top_fp {
            break;
        }
        if !visit(caller_fp, ret_pc) {
            break;
        }
        fp = caller_fp;
    }
    fp
}

/// The registers a walk starts from, read where this is expanded.
#[cfg(windows)]
macro_rules! frame_here {
    () => {{
        let (pc, sp, fp): (usize, usize, usize);
        // SAFETY: Reads three registers and touches no memory.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            std::arch::asm!(
                "lea {pc}, [rip]",
                "mov {sp}, rsp",
                "mov {fp}, rbp",
                pc = out(reg) pc,
                sp = out(reg) sp,
                fp = out(reg) fp,
                options(nomem, nostack, preserves_flags),
            );
            #[cfg(target_arch = "aarch64")]
            std::arch::asm!(
                "adr {pc}, .",
                "mov {sp}, sp",
                "mov {fp}, x29",
                pc = out(reg) pc,
                sp = out(reg) sp,
                fp = out(reg) fp,
                options(nomem, nostack, preserves_flags),
            );
        }
        libc::frames::Frame { pc, sp, fp }
    }};
}

/// [`walk_frames`] for Windows, where a frame of the runtime has no frame-pointer link to its
/// caller. Generated frames keep the link, so the walk follows it through them and steps over
/// each runtime frame by its unwind entry (`libc::frames`). Only generated frames are visited.
///
/// The walk of the running stack starts from this function's own frame, whatever frame
/// `entry_fp` names: the frames in between are the runtime's and hold no roots. The one other
/// start on the running stack is the generated frame that called C, when a callback from that C
/// runs ([`walk_segments`]): then the walk starts at that frame's caller. For a suspended stack
/// `entry_fp` is its context's `sp` (`tasks::suspended_frame`). The walk ends as on other
/// systems, at the frame whose frame pointer is `stack_top_fp`.
#[cfg(windows)]
#[inline(never)]
pub(crate) fn walk_frames(
    stack_top_fp: usize,
    entry_fp: usize,
    visit: impl FnMut(usize, usize) -> bool,
) -> usize {
    if stack_top_fp == 0 || entry_fp == 0 {
        return 0;
    }
    let frame = if called_c(entry_fp) {
        caller_of_generated(entry_fp)
    } else if libc::frames::on_running_stack(entry_fp) {
        frame_here!()
    } else {
        // An entry that is not on the running stack names a suspended context.
        crate::tasks::suspended_frame(entry_fp)
    };
    walk_from(stack_top_fp, frame, visit)
}

/// [`walk_frames`] from the caller of the generated frame whose frame pointer is `fp`.
#[cfg(not(windows))]
pub(crate) fn walk_frames_above(
    stack_top_fp: usize,
    fp: usize,
    visit: impl FnMut(usize, usize) -> bool,
) -> usize {
    walk_frames(stack_top_fp, fp, visit)
}

/// [`walk_frames`] from the caller of the generated frame whose frame pointer is `fp`. On
/// Windows a walk told only a frame pointer on the running stack starts from where it is, so
/// this start has a function of its own.
#[cfg(windows)]
pub(crate) fn walk_frames_above(
    stack_top_fp: usize,
    fp: usize,
    visit: impl FnMut(usize, usize) -> bool,
) -> usize {
    if stack_top_fp == 0 || fp == 0 {
        return 0;
    }
    walk_from(stack_top_fp, caller_of_generated(fp), visit)
}

/// The frame that called the generated frame whose frame pointer is `fp`.
#[cfg(windows)]
fn caller_of_generated(fp: usize) -> libc::frames::Frame {
    // SAFETY: A generated frame keeps its caller's frame pointer where its own points and its
    // return address in the word above, on x86-64 and on aarch64 alike.
    unsafe {
        libc::frames::Frame {
            pc: *((fp + 8) as *const usize),
            sp: fp + 16,
            fp: *(fp as *const usize),
        }
    }
}

/// Walks from `frame` up to the frame whose frame pointer is `stack_top_fp`, as
/// [`walk_frames`] does.
#[cfg(windows)]
fn walk_from(
    stack_top_fp: usize,
    mut frame: libc::frames::Frame,
    mut visit: impl FnMut(usize, usize) -> bool,
) -> usize {
    let mut last_fp = frame.fp;
    while frame.sp <= stack_top_fp && frame.pc != 0 {
        last_fp = frame.fp;
        if frame.fp == stack_top_fp {
            // A runtime frame can be the top, and then nothing above it is visited.
            if libc::frames::caller(frame).is_none() {
                visit(frame.fp, frame.pc);
            }
            return stack_top_fp;
        }
        match libc::frames::caller(frame) {
            Some(caller) => frame = caller,
            None => {
                if !visit(frame.fp, frame.pc) {
                    break;
                }
                frame = caller_of_generated(frame.fp);
            }
        }
    }
    last_fp
}

/// One stretch of C on the running stack, from the call to C that began it to the callback that
/// C made: the record a callback keeps in its own frame.
///
/// No walk follows a frame pointer out of a C frame. A walk goes from the callback's frames up to
/// `stub_fp`, the frame C entered by, and takes up again at `java_fp`, the Java frame that called
/// C.
pub(crate) struct CSegment {
    previous: AtomicPtr<CSegment>,
    stub_fp: usize,
    java_fp: usize,
    /// Where the call to C returns to in the frame `java_fp`.
    return_address: usize,
    /// Whether that call has a stack map, which the collector then must find.
    has_map: bool,
}

impl CSegment {
    pub(crate) fn new(
        stub_fp: usize,
        java_fp: usize,
        return_address: usize,
        has_map: bool,
    ) -> Self {
        Self {
            previous: AtomicPtr::new(ptr::null_mut()),
            stub_fp,
            java_fp,
            return_address,
            has_map,
        }
    }
}

/// The innermost segment of the running stack, or null outside every callback.
static C_SEGMENTS: AtomicPtr<CSegment> = AtomicPtr::new(ptr::null_mut());

/// Calls what it is given with each object that an open stub holds.
type StubRoots = fn(&mut dyn FnMut(*mut JrtObjectHeader));

/// The [`StubRoots`] of a program that makes stubs, or null.
static STUB_ROOTS: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());

pub(crate) fn set_stub_roots(roots: StubRoots) {
    STUB_ROOTS.store(roots as *mut (), Ordering::Relaxed);
}

/// Makes `segment` the innermost one and returns the one before it, which
/// [`unlink_c_segment`] takes.
///
/// C can call back from a signal handler while another callback of the same call to C is being
/// entered or left. No Java runs in that other callback, so a walk passes over its segment.
///
/// # Safety
/// `segment` must stay where it is until it is unlinked.
pub(crate) unsafe fn link_c_segment(segment: &CSegment) -> *mut CSegment {
    let previous = C_SEGMENTS.load(Ordering::Relaxed);
    // SAFETY: The head is null or a linked segment, which stays in its frame while linked.
    let below = match unsafe { previous.as_ref() } {
        Some(outer) if outer.java_fp == segment.java_fp => outer.previous.load(Ordering::Relaxed),
        _ => previous,
    };
    segment.previous.store(below, Ordering::Relaxed);
    // Linked after its fields are written, so a signal handler never reads half of one.
    C_SEGMENTS.store(ptr::from_ref(segment).cast_mut(), Ordering::Release);
    previous
}

pub(crate) fn unlink_c_segment(previous: *mut CSegment) {
    C_SEGMENTS.store(previous, Ordering::Release);
}

/// Whether `fp` is the frame of generated code that called the C of a callback that still runs.
#[cfg(windows)]
fn called_c(fp: usize) -> bool {
    let mut next = C_SEGMENTS.load(Ordering::Acquire);
    // SAFETY: A linked segment lives in the frame of a callback that has not returned.
    while let Some(segment) = unsafe { next.as_ref() } {
        if segment.java_fp == fp {
            return true;
        }
        next = segment.previous.load(Ordering::Relaxed);
    }
    false
}

/// Whether the running code is inside a callback from C, where no task switches.
pub(crate) fn in_callback() -> bool {
    !C_SEGMENTS.load(Ordering::Relaxed).is_null()
}

/// Where the call to C returns to under which the innermost callback runs. A signal handler may
/// ask.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) fn callback_return_address() -> Option<usize> {
    // SAFETY: The head is null or a linked segment, which stays in its frame while linked.
    unsafe { C_SEGMENTS.load(Ordering::Acquire).as_ref() }.map(|segment| segment.return_address)
}

/// The frame pointer of the running stack's top frame, for a signal handler. It is the next
/// stack's from a little before a switch, but C never runs then.
#[cfg(target_os = "macos")]
static STACK_TOP: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "macos")]
pub(crate) fn stack_top() -> usize {
    STACK_TOP.load(Ordering::Relaxed)
}

/// Lets a signal handler know the top of the stack that runs from here on.
fn publish_stack_top(_top_fp: usize) {
    #[cfg(target_os = "macos")]
    STACK_TOP.store(_top_fp, Ordering::Relaxed);
}

/// The limit of the running stack.
pub(crate) fn stack_limit() -> usize {
    JRT_STACK_LIMIT.load(Ordering::Relaxed)
}

/// Walks the running stack from `entry_fp` to `top`, going over each stretch of C: `run` walks
/// one run of frames, from its first frame to the frame it must end at, and `over` visits the
/// Java frame that called C. Either returns false to stop.
fn walk_segments(
    top: usize,
    entry_fp: usize,
    mut run: impl FnMut(usize, usize) -> bool,
    mut over: impl FnMut(&CSegment) -> bool,
) {
    let mut entry = entry_fp;
    let mut next = C_SEGMENTS.load(Ordering::Acquire);
    // SAFETY: A linked segment lives in the frame of a callback that has not returned.
    while let Some(segment) = unsafe { next.as_ref() }
        && segment.stub_fp < top
    {
        if !run(segment.stub_fp, entry) || !over(segment) {
            return;
        }
        entry = segment.java_fp;
        next = segment.previous.load(Ordering::Relaxed);
    }
    run(top, entry);
}

/// Visits the return address of every frame a stack trace shows, innermost first: from the
/// caller of this function to the C-ABI `main`, or to the frame [`set_trace_top`] named. Stops
/// early when `visit` returns false.
#[inline(never)]
pub(crate) fn for_each_return_address(visit: impl FnMut(usize) -> bool) {
    let entry_fp = current_frame_pointer();
    let top = with_gc(|state| trace_end(state.stack_top_fp, state.trace_top_fp));
    let visit = std::cell::RefCell::new((visit, true));
    let each = |ret_pc| {
        let (visit, go_on) = &mut *visit.borrow_mut();
        *go_on = visit(ret_pc);
        *go_on
    };
    walk_segments(
        top,
        entry_fp,
        |top, entry| {
            walk_frames(top, entry, |_, ret_pc| each(ret_pc));
            visit.borrow().1
        },
        |segment| each(segment.return_address),
    );
}

/// [`for_each_return_address`] for a suspended stack in the state `stack`, from the frame
/// pointer `suspended_fp` it was switched out with.
pub(crate) fn for_each_suspended_return_address(
    stack: StackState,
    suspended_fp: usize,
    mut visit: impl FnMut(usize) -> bool,
) {
    let top = trace_end(stack.stack_top_fp, stack.trace_top_fp);
    walk_frames(top, suspended_fp, |_, ret_pc| visit(ret_pc));
}

/// The frame a stack trace ends at: the one [`set_trace_top`] named, or the stack's top.
pub(crate) fn trace_end(stack_top_fp: usize, trace_top_fp: usize) -> usize {
    match trace_top_fp {
        0 => stack_top_fp,
        top => top,
    }
}

/// Marks the references Cranelift's stack maps record in the frames of one stack, from
/// `entry_fp` up to `stack_top_fp`. A stress collection asserts that the chain reaches the top,
/// so a broken chain cannot hide a frame's roots.
fn mark_frames(state: &GcState, stack_top_fp: usize, entry_fp: usize, worklist: &mut Worklist) {
    if state.safepoints.is_empty() {
        return;
    }
    let end = walk_frames(stack_top_fp, entry_fp, |caller_fp, ret_pc| {
        mark_frame(state, caller_fp, ret_pc, worklist);
        true
    });
    if state.stress_interval.unwrap_or(0) > 0 {
        // `assert!`, not `assert_eq!`, so the message names no address.
        assert!(
            end == stack_top_fp,
            "the frame chain from the entry frame ends at the stack's top"
        );
    }
}

/// The stack pointer of the frame `fp` at the call that returns to `ret_pc`, and where its stack
/// map says references lie above it.
#[inline(always)]
fn frame_roots(state: &GcState, fp: usize, ret_pc: usize) -> Option<(usize, &[u32])> {
    let entry = find_safepoint(&state.safepoint_functions, state.safepoints, ret_pc)?;
    let start = entry.offsets_start as usize;
    let end = start + (entry.offsets_len as usize);
    Some((
        fp - (entry.frame_span as usize),
        &state.safepoint_offsets[start..end],
    ))
}

fn find_safepoint<'a>(
    functions: &[SafepointFunction],
    calls: &'a [SafepointEntry],
    ret_pc: usize,
) -> Option<&'a SafepointEntry> {
    let index = functions
        .partition_point(|f| f.func_addr.addr() < ret_pc)
        .checked_sub(1)?;
    let function = &functions[index];
    let offset = u32::try_from(ret_pc - function.func_addr.addr()).ok()?;
    let start = function.calls_start as usize;
    let calls = &calls[start..start + function.calls_len as usize];
    let index = calls
        .binary_search_by_key(&offset, |call| call.code_offset)
        .ok()?;
    Some(&calls[index])
}

/// Marks the references of the frame `fp` at the call that returns to `ret_pc`, and returns
/// whether that call has a stack map.
fn mark_frame(state: &GcState, fp: usize, ret_pc: usize, worklist: &mut Worklist) -> bool {
    let Some((sp, offsets)) = frame_roots(state, fp, ret_pc) else {
        return false;
    };
    for &byte_off in offsets {
        let slot_addr = (sp + byte_off as usize) as *const *mut JrtObjectHeader;
        // SAFETY: Cranelift's stack map guarantees `sp + byte_off` holds a live GC reference
        // slot in the caller's active stack frame.
        let obj = unsafe { *slot_addr };
        mark_object(obj, worklist);
    }
    true
}

/// Marks the frames of the running stack from `entry_fp`, over each stretch of C. Where there is
/// one, every run of frames must end where it is meant to, and every call to C that has a stack
/// map must be found: a root lost here would be lost in silence.
fn mark_running_frames(state: &GcState, entry_fp: usize, worklist: &mut Worklist) {
    if !in_callback() {
        mark_frames(state, state.stack_top_fp, entry_fp, worklist);
        return;
    }
    let worklist = std::cell::RefCell::new(worklist);
    walk_segments(
        state.stack_top_fp,
        entry_fp,
        |top, entry| {
            let end = walk_frames(top, entry, |caller_fp, ret_pc| {
                mark_frame(state, caller_fp, ret_pc, &mut worklist.borrow_mut());
                true
            });
            assert!(
                end == top,
                "a run of frames ends where C was entered or called"
            );
            true
        },
        |segment| {
            let found = mark_frame(
                state,
                segment.java_fp,
                segment.return_address,
                &mut worklist.borrow_mut(),
            );
            assert!(found || !segment.has_map, "the call to C has its stack map");
            true
        },
    );
}

/// Marks the slots of one stack's shadow-root list, from `frame` down.
fn mark_shadow_roots(mut frame: *mut GcRootFrame, worklist: &mut Worklist) {
    while !frame.is_null() {
        // SAFETY: Active `GcRootFrame` nodes live on their stack until popped, and a suspended
        // stack keeps its frames.
        unsafe {
            let count = (*frame).count as usize;
            let slots = (*frame).slots;
            for i in 0..count {
                mark_object(*slots.add(i), worklist);
            }
            frame = (*frame).prev;
        }
    }
}

/// A dead object holds no lock: the marking roots every held object, and a task ends only with no
/// lock held. A dead object may still carry its hash.
fn assert_no_lock(word: u32) {
    assert!(
        !crate::sched::LockWord::is_lock(word),
        "the collector swept an object that holds a lock"
    );
}

/// One strong-only collection under memory demand, preserving the caller's collection mode.
fn collect_clearing_soft_locked(state: &mut GcState, entry_fp: usize) {
    let previous = state.references.clear_soft;
    state.references.clear_soft = true;
    collect_locked(state, entry_fp);
    state.references.clear_soft = previous;
}

fn collect_locked(state: &mut GcState, entry_fp: usize) {
    let _pause = crate::pauses::measure();
    state.read_default_maximum();
    if state.stress_interval.unwrap_or(0) > 0 {
        audit_string_hashes(state);
        if let Some(check) = state.stack_check {
            (check.run)(state, entry_fp, check.task_stacks);
        }
    }
    if state.collections == 0 {
        crate::stack_trace::decode_frame_table();
    }
    mark_and_sweep(state, entry_fp);
}

/// Marks and sweeps after the stress checks and the first frame-table decode have returned.
#[cfg_attr(jrt_asan, inline)]
#[cfg_attr(not(jrt_asan), inline(always))]
fn mark_and_sweep(state: &mut GcState, entry_fp: usize) {
    let capacity_limit = state.mark_capacity_limit();
    let mut worklist = Worklist {
        stack: std::mem::take(&mut state.mark_stack),
        capacity_limit,
        overflowed: false,
        thin_locked: 0,
    };

    // Mark active pending exception.
    mark_object(JRT_PENDING_EXCEPTION.load(Ordering::Relaxed), &mut worklist);

    // Mark the running stack's frames and shadow roots, then those of every suspended task, and
    // the objects the scheduler holds.
    mark_running_frames(state, entry_fp, &mut worklist);
    mark_shadow_roots(state.top_frame, &mut worklist);
    let stubs = STUB_ROOTS.load(Ordering::Relaxed);
    if !stubs.is_null() {
        // SAFETY: Only `set_stub_roots` stores here, a `StubRoots`.
        let stubs: StubRoots = unsafe { std::mem::transmute(stubs) };
        stubs(&mut |obj| mark_object(obj, &mut worklist));
    }
    if let Some(tasks) = crate::tasks::cooperative() {
        (tasks.roots)(&mut |root| match root {
            TaskRoot::Stack {
                stack,
                suspended_fp,
            } => {
                mark_frames(state, stack.stack_top_fp, suspended_fp, &mut worklist);
                mark_shadow_roots(stack.top_frame, &mut worklist);
            }
            TaskRoot::Object(obj) => mark_object(obj, &mut worklist),
        });
    }

    // Mark registered static field roots.
    for &global_slot in &state.global_roots {
        if !global_slot.is_null() {
            // SAFETY: A registered slot stays valid until `reset_runtime`, which clears the list.
            let obj = unsafe { *global_slot };
            mark_object(obj, &mut worklist);
        }
    }

    // Mark pinned interned strings.
    if let Some(interned_map) = &state.interned_strings {
        for entry in interned_map.values().filter(|entry| entry.pinned) {
            mark_object(entry.string, &mut worklist);
        }
    }

    // Mark cached `java.lang.Class` instances.
    if let Some(class_map) = &state.class_objects {
        for &cls_obj in class_map.values() {
            mark_object(cls_obj, &mut worklist);
        }
    }

    // Trace transitive object graph.
    let mut peak = worklist.stack.len();
    worklist.drain::<false>(&mut peak);

    // A held object stays live while its owner can still exit it, even where its code no longer
    // uses it: a loop that never leaves the block, or a poll that runs a hook. The task roots
    // name every object with a monitor record. A thin lock is known only by its header word, so
    // when marking reached fewer thin-locked objects than the tasks hold, the heap is searched
    // for the rest.
    let thin_locks = crate::tasks::cooperative().map_or(0, |tasks| (tasks.thin_locks)());
    assert!(
        worklist.thin_locked <= thin_locks,
        "every thin-locked word is counted by its owner"
    );
    if worklist.thin_locked < thin_locks {
        for_each_object(state, |slot| {
            // SAFETY: The walk gives only headers of carved slots and live large objects.
            unsafe {
                if (*slot).state == SLOT_UNMARKED && crate::sched::LockWord::is_lock((*slot).word) {
                    mark_object(header_to_payload(slot), &mut worklist);
                    worklist.drain::<false>(&mut peak);
                }
            }
        });
    }
    trace_overflowed::<false>(state, &mut worklist, &mut peak);

    if let Some(paths) = state.references.paths {
        (paths.process)(state, &mut worklist, &mut peak);
    }

    // An entry for a string nothing reaches goes before the sweep frees the string.
    if let Some(interned_map) = &mut state.interned_strings {
        state.intern_capacity = state.intern_capacity.max(interned_map.capacity());
        interned_map.retain(|key, entry| {
            if entry.pinned {
                return true;
            }
            // SAFETY: Every entry names an object not yet swept, because each collection removes
            // the entries of the objects it frees.
            match unsafe { (*payload_to_header(entry.string)).state } {
                SLOT_MARKED => true,
                SLOT_UNMARKED => {
                    state.intern_text_bytes -= heap_limit::key_bytes(key);
                    state.freed_bytes += heap_limit::key_bytes(key);
                    false
                }
                other => panic!("interned string has corrupted state {other:#x}"),
            }
        });
    }

    finish_mark_stack(state, &mut worklist, peak);

    let poison = state.stress_interval.unwrap_or(0) > 0;
    // One slab must remain with its class, so there can be nothing new to pool.
    let mut live_bytes = if state.slabs.len() <= 1 {
        sweep_slabs::<false>(state, poison)
    } else {
        sweep_slabs::<true>(state, poison)
    };
    trim_empty_slabs(state);

    live_bytes += sweep_large(state, poison);

    JRT_GC_ALLOC.bytes_live.store(live_bytes, Ordering::Relaxed);
    state.live_after = live_bytes;
    state.peak_live = state.peak_live.max(live_bytes);
    state.gc_threshold = (state.peak_live.saturating_mul(2))
        .max(INITIAL_GC_THRESHOLD)
        .min(state.heap_max);
    state.sync_fast_threshold();
    state.sample_tables();
    state.collections += 1;
}

#[inline(never)]
fn sweep_large(state: &mut GcState, poison: bool) -> usize {
    let mut live_bytes = 0;
    let mut prev: *mut LargePrefix = ptr::null_mut();
    let mut cur = state.large_head;
    while !cur.is_null() {
        // SAFETY: Every node on `state.large_head` is a block `system_alloc` returned with
        // `(*cur).size` bytes and `GC_ALIGN` alignment, not yet freed.
        unsafe {
            let next = (*cur).next;
            let hdr = large_header(cur);
            if (*hdr).state == SLOT_MARKED {
                (*hdr).state = SLOT_UNMARKED;
                live_bytes += (*cur).size;
                prev = cur;
            } else {
                assert_no_lock((*hdr).word);
                if prev.is_null() {
                    state.large_head = next;
                } else {
                    (*prev).next = next;
                }
                let size = (*cur).size;
                if poison {
                    let payload = header_to_payload(hdr) as *mut u8;
                    ptr::write_bytes(
                        payload,
                        GC_POISON_BYTE,
                        size - LARGE_PREFIX_SIZE - GC_HEADER_SIZE,
                    );
                }
                if (*hdr).kind == HEAP_KIND_RESERVE_LARGE {
                    (*hdr).state = SLOT_FREE;
                    (*cur).next = state.reserve.free_large;
                    state.reserve.free_large = cur;
                } else {
                    system_dealloc(cur as *mut u8, large_layout(size));
                    state.large_bytes -= size;
                    state.freed_bytes += heap_limit::kept_bytes(size);
                    #[cfg(test)]
                    state.counts.large_freed.fetch_add(1, Ordering::Relaxed);
                }
            }
            cur = next;
        }
    }

    live_bytes
}

#[inline(never)]
fn finish_mark_stack(state: &mut GcState, worklist: &mut Worklist, peak: usize) {
    let mut stack = std::mem::take(&mut worklist.stack);
    let kept = (2 * peak).max(MARK_STACK_KEPT);
    if !state.may_keep_mark_stack(stack.capacity().min(2 * kept)) {
        state.freed_bytes += heap_limit::kept_bytes(heap_limit::vector_bytes(&stack));
        return;
    }
    if stack.capacity() > 2 * kept {
        // Soft references can have made the stack much larger than the room it was checked for,
        // so a refused smaller one leaves none.
        let mut smaller = Vec::new();
        let _ = smaller.try_reserve_exact(kept);
        state.freed_bytes += heap_limit::kept_bytes(heap_limit::vector_bytes(&stack));
        stack = smaller;
    }
    state.mark_stack = stack;
}

#[inline(always)]
fn sweep_slabs<const POOL: bool>(state: &mut GcState, poison: bool) -> usize {
    let mut live_bytes = 0;
    // Sweep each slab slot by slot, rebuilding the free lists. Walking slabs and slots backwards
    // leaves every list in slab-then-address order, so later allocations fill the heap from the
    // front.
    for slot in &JRT_GC_ALLOC.free_lists {
        slot.store(ptr::null_mut(), Ordering::Relaxed);
    }
    state.reserve.heads.fill(ptr::null_mut());
    let mut empty_classes = [false; NUM_SIZE_CLASSES];
    let mut pooled = false;
    for slab in state.slabs.iter_mut().rev() {
        let slot_size = SIZE_CLASSES[slab.class()];
        let previous_head = if slab.reserved {
            state.reserve.heads[slab.class()]
        } else {
            JRT_GC_ALLOC.free_lists[slab.class()].load(Ordering::Relaxed)
        };
        let before = live_bytes;
        let mut free_head = previous_head;

        // Stepping a pointer down from the last slot keeps the loop to a subtraction per slot;
        // LLVM does not always strength-reduce `base + i * slot_size` here.
        let base = slab.base;
        // SAFETY: Only the initialized prefix of this owned slab is visited.
        let mut at = unsafe { base.add(slab.carved * slot_size) };
        while at != base {
            // SAFETY: Refill initialized each visited header; `at` is above `base` by a whole
            // number of slots, each at least `FreeSlot` bytes.
            unsafe {
                at = at.sub(slot_size);
                let slot = at as *mut GcHeader;
                match (*slot).state {
                    SLOT_MARKED => {
                        (*slot).state = SLOT_UNMARKED;
                        live_bytes += (*slot).size as usize;
                        continue;
                    }
                    SLOT_UNMARKED => {
                        assert_no_lock((*slot).word);
                        // The object died this cycle, so no free list links its slot yet, and
                        // the link written below lands after the poison.
                        if poison {
                            let payload = header_to_payload(slot) as *mut u8;
                            ptr::write_bytes(payload, GC_POISON_BYTE, slot_size - GC_HEADER_SIZE);
                            (*slot).size = SIZE_POISONED;
                        }
                        (*slot).state = SLOT_FREE;
                    }
                    SLOT_FREE => {}
                    other => panic!("GC slab slot has corrupted state {other:#x}"),
                }
                let free = at as *mut FreeSlot;
                (*free).next = free_head;
                free_head = free;
            }
        }
        if POOL && live_bytes == before && !slab.reserved {
            // Keep one empty slab per class on its list for small heaps and the inline path.
            if empty_classes[slab.class()] {
                // Only a class's newest slab has an uncarved tail, and the reverse walk kept it.
                assert_eq!(slab.carved, SLAB_SIZE / slot_size);
                // No published list contains this slab: its temporary chain ends at previous_head.
                let empty = base.cast::<EmptySlab>();
                // SAFETY: Sweep proved every slot dead. No object or slot is read again.
                unsafe {
                    empty.write(EmptySlab {
                        next: state.empty_slabs,
                        retired: state.collections,
                        class_idx: slab.class(),
                    });
                }
                state.empty_slabs = empty;
                state.empty_count += 1;
                slab.base = ptr::null_mut();
                pooled = true;
                continue;
            }
            empty_classes[slab.class()] = true;
        }
        if slab.reserved {
            state.reserve.heads[slab.class()] = free_head;
        } else {
            JRT_GC_ALLOC.free_lists[slab.class()].store(free_head, Ordering::Relaxed);
        }
    }
    if pooled {
        state.slabs.retain(|slab| !slab.base.is_null());
        index_partial_slabs(state);
    }
    live_bytes
}

/// Finds each class's slab with an uncarved tail again after the slab list has moved.
#[inline(never)]
fn index_partial_slabs(state: &mut GcState) {
    state.partial_slabs.fill(NO_PARTIAL_SLAB);
    for (index, slab) in state.slabs.iter().enumerate() {
        if !slab.reserved && slab.carved < SLAB_SIZE / SIZE_CLASSES[slab.class()] {
            state.partial_slabs[slab.class()] = index;
        }
    }
}

/// Keep recently emptied slabs for two collections. Older spares are bounded by the active
/// slab count (at least `FEWEST_SPARES`). A phase returning within the grace period reuses every spare.
fn trim_empty_slabs(state: &mut GcState) {
    release_empty_slabs(state, false);
}

/// Return unused backing and collector storage before the last allocation attempt.
fn release_spares(state: &mut GcState, extra_slab: bool) {
    release_empty_slabs(state, true);
    if state.heap_max != usize::MAX {
        heap_limit::release_cached_slabs(state);
        heap_limit::trim_tables(state, extra_slab);
        state.sample_tables();
    }
}

fn release_empty_slabs(state: &mut GcState, all: bool) {
    if state.empty_slabs.is_null() {
        return;
    }
    let keep = if all {
        0
    } else {
        state.slabs.len().max(FEWEST_SPARES)
    };
    if state.empty_count <= keep {
        return;
    }
    let mut link = &raw mut state.empty_slabs;
    // Newest first, so the first old node and everything after it are old enough to release.
    // SAFETY: `link` starts at the pool head and advances only through retained nodes.
    while !unsafe { *link }.is_null() && state.empty_count > keep {
        // SAFETY: `link` points to the head or a link of a retained owned pool node.
        let empty = unsafe { *link };
        // SAFETY: This node remains owned until release_slab succeeds below.
        let (next, retired) = unsafe { ((*empty).next, (*empty).retired) };
        if all || state.collections - retired >= 2 {
            // SAFETY: Pool nodes contain no live object, and no free list points into them.
            if unsafe { release_slab(&mut state.regions, empty.cast()) } {
                // SAFETY: `link` belongs to the preceding retained node or GcState.
                unsafe { *link = next };
                state.empty_count -= 1;
                #[cfg(test)]
                state.counts.slabs_freed.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            break;
        }
        // SAFETY: A recent node or a failed unmap is still owned and linked.
        link = unsafe { &raw mut (*empty).next };
    }
}

/// Traces what the pushes the allocator refused left out. Such a push leaves its object marked
/// but unqueued, so its children may be unmarked; a pass over the marked objects traces them. A
/// pass that overflows again has marked at least one object the one before had not, so there are
/// at most as many passes as live objects, and in practice one.
fn trace_overflowed<const SOFT: bool>(state: &GcState, worklist: &mut Worklist, peak: &mut usize) {
    while worklist.overflowed {
        #[cfg(test)]
        TEST_MARK_RESCANS.set(TEST_MARK_RESCANS.get() + 1);
        worklist.overflowed = false;
        for_each_marked_object(state, |obj| {
            // SAFETY: Marked objects are live GC objects with valid records.
            unsafe { worklist.trace_children::<SOFT>(obj) };
            worklist.drain::<SOFT>(peak);
        });
    }
}

/// The mark phase's worklist. It never asks the allocator for memory it cannot do without: a
/// push the allocator refuses leaves the object marked but unqueued and sets `overflowed`, and
/// the collector then finds that object again through [`for_each_marked_object`].
struct Worklist {
    stack: Vec<*mut JrtObjectHeader>,
    capacity_limit: usize,
    overflowed: bool,
    /// How many objects marked so far are held by a thin lock.
    thin_locked: u32,
}

impl Worklist {
    /// Pops and traces objects until the stack is empty, keeping `peak` at the most it held.
    #[inline(always)]
    fn drain<const SOFT: bool>(&mut self, peak: &mut usize) {
        while let Some(obj) = self.stack.pop() {
            // SAFETY: Every pointer on the stack is a live GC object that `mark_object` marked.
            unsafe { self.trace_children::<SOFT>(obj) };
            *peak = (*peak).max(self.stack.len());
        }
    }

    /// Makes room for one more entry and says whether the allocator gave it.
    #[cold]
    #[inline(never)]
    fn grow(&mut self) -> bool {
        if self.capacity_limit == usize::MAX {
            return self.stack.try_reserve(1).is_ok();
        }
        if self.stack.len() >= self.capacity_limit {
            return false;
        }
        let capacity = self
            .stack
            .capacity()
            .max(4)
            .saturating_mul(2)
            .min(self.capacity_limit);
        self.stack
            .try_reserve_exact(capacity - self.stack.len())
            .is_ok()
    }

    /// Marks the objects `obj`'s reference fields or elements hold.
    ///
    /// # Safety
    /// `obj` must be a live GC-allocated object whose `class_meta` describes its exact
    /// reference-field offsets or reference-array layout.
    #[inline(always)]
    unsafe fn trace_children<const SOFT: bool>(&mut self, obj: *mut JrtObjectHeader) {
        // SAFETY: Caller guarantees a live object with a valid record.
        unsafe {
            let meta = (*obj).class_meta;
            assert!(!meta.is_null(), "GC traced live object with null ClassMeta");
            let flags = (*meta).flags;
            if SOFT
                && flags & CLASS_FLAG_ARRAY == 0
                && (*meta).elem_size & CLASS_SOFT_REFERENCE != 0
            {
                mark_object(references::fields(obj).0, self);
            }
            if (flags & CLASS_FLAG_ARRAY) != 0 {
                if (flags & CLASS_FLAG_REF_ARRAY) != 0 {
                    let arr = obj as *const JrtArrayHeader;
                    let len = (*arr).length.max(0) as usize;
                    let elems =
                        (obj as *const u8).add(ARRAY_PAYLOAD_OFFSET) as *const *mut JrtObjectHeader;
                    for i in 0..len {
                        mark_object(*elems.add(i), self);
                    }
                }
            } else if (flags & CLASS_FLAG_STRING) == 0 {
                let count = (*meta).ref_field_count as usize;
                let offsets = (*meta).ref_offsets;
                for i in 0..count {
                    let byte_off = *offsets.add(i) as usize;
                    let field_ptr = (obj as *const u8).add(byte_off) as *const *mut JrtObjectHeader;
                    mark_object(*field_ptr, self);
                }
            }
        }
    }
}

/// Calls `visit` with every marked object in the slabs and the large-object list.
fn for_each_marked_object(state: &GcState, mut visit: impl FnMut(*mut JrtObjectHeader)) {
    for_each_object(state, |slot| {
        // SAFETY: The walk gives only headers of carved slots and live large objects.
        unsafe {
            if (*slot).state == SLOT_MARKED {
                visit(header_to_payload(slot));
            }
        }
    });
}

/// Visits the header of every slab slot, free or not, and of every large object.
fn for_each_object(state: &GcState, mut visit: impl FnMut(*mut GcHeader)) {
    for slab in &state.slabs {
        let slot_size = SIZE_CLASSES[slab.class()];
        for i in 0..slab.carved {
            // SAFETY: Refill initialized every header in this prefix.
            visit(unsafe { slab.base.add(i * slot_size) } as *mut GcHeader);
        }
    }
    let mut cur = state.large_head;
    while !cur.is_null() {
        // SAFETY: Every node on `large_head` is a live large-object block.
        unsafe {
            visit(large_header(cur));
            cur = (*cur).next;
        }
    }
}

#[inline(always)]
fn mark_object(obj: *mut JrtObjectHeader, worklist: &mut Worklist) {
    if obj.is_null() {
        return;
    }
    // SAFETY: Non-null heap references always point to payloads preceded by a valid `GcHeader`.
    // The stack has room for the write at `len`, because `len` is below its capacity or `grow`
    // made room.
    unsafe {
        let hdr = payload_to_header(obj);
        let state = (*hdr).state;
        assert!(
            state == SLOT_UNMARKED || state == SLOT_MARKED,
            "GC traced corrupted or swept object (state={state:#x})"
        );
        if state == SLOT_UNMARKED {
            (*hdr).state = SLOT_MARKED;
            worklist.thin_locked += u32::from(crate::sched::LockWord::is_thin((*hdr).word));
            let len = worklist.stack.len();
            if len == worklist.stack.capacity() && !worklist.grow() {
                worklist.overflowed = true;
                return;
            }
            // `Vec::push` would check the capacity a second time.
            worklist.stack.as_mut_ptr().add(len).write(obj);
            worklist.stack.set_len(len + 1);
        }
    }
}

pub fn set_runtime_class_metas(metas: RuntimeClassMetas) {
    with_gc(|state| {
        state.exception_metas = metas;
    });
}

pub fn runtime_class_meta<F: FnOnce(&RuntimeClassMetas) -> *const ClassMeta>(
    selector: F,
) -> *const ClassMeta {
    with_gc(|state| selector(&state.exception_metas))
}

pub fn set_pending_exception(exc: *mut JrtObjectHeader) {
    JRT_PENDING_EXCEPTION.store(exc, Ordering::Relaxed);
}

pub fn get_pending_exception() -> *mut JrtObjectHeader {
    JRT_PENDING_EXCEPTION.load(Ordering::Relaxed)
}

/// Pushes a caller-owned shadow-stack frame onto the thread-local GC root stack.
///
/// # Safety
/// `frame` must remain valid and pinned until matched by `jrt_gc_pop_frame`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_gc_push_frame(frame: *mut GcRootFrame) {
    with_gc(|state| {
        // SAFETY: Caller guarantees `frame` is a valid, exclusively mutable stack frame.
        unsafe {
            (*frame).prev = state.top_frame;
        }
        state.top_frame = frame;
    });
}

/// Pops the top shadow-stack frame from the thread-local GC root stack.
///
/// # Safety
/// `frame` must be the current top frame previously pushed by `jrt_gc_push_frame`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_gc_pop_frame(frame: *mut GcRootFrame) {
    with_gc(|state| {
        debug_assert_eq!(state.top_frame, frame, "unbalanced shadow-stack pop");
        // SAFETY: Caller guarantees `frame` is the live top frame on the root stack.
        state.top_frame = unsafe { (*frame).prev };
    });
}

/// Registers a static field's slot as a root until the next `reset_runtime`.
///
/// Registering a slot that can disappear, such as a local or boxed one, is a call the compiler
/// refuses:
///
/// ```compile_fail,E0133
/// let mut slot = std::ptr::null_mut();
/// brolga_rt::gc::jrt_gc_register_global_root(&mut slot);
/// ```
///
/// The same call inside `unsafe` compiles, so the failure above is the missing `unsafe` and not
/// a changed path or signature:
///
/// ```no_run
/// let mut slot = std::ptr::null_mut();
/// // SAFETY: The slot outlives the process's use of it, and holds null.
/// unsafe { brolga_rt::gc::jrt_gc_register_global_root(&mut slot) };
/// ```
///
/// # Safety
/// `slot` must stay valid for reads of a pointer until `reset_runtime`, and hold null or a
/// pointer to a live object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_gc_register_global_root(slot: *mut *mut JrtObjectHeader) {
    with_gc(|state| {
        state.global_roots.push(slot);
    });
}

/// Checks ranges in checked builds, then indexes functions by their final code addresses.
fn index_safepoints<'a>(
    functions: &'a [SafepointFunction],
    calls: &[SafepointEntry],
    offsets: &[u32],
    checks: bool,
) -> std::borrow::Cow<'a, [SafepointFunction]> {
    if cfg!(debug_assertions) || checks {
        let mut next_call = 0;
        let mut next_offset = 0;
        for function in functions {
            assert!(
                !function.func_addr.is_null(),
                "a stack map names a function"
            );
            assert_eq!(
                function.calls_start as usize, next_call,
                "stack map call ranges have no gaps"
            );
            assert!(function.calls_len > 0, "a stack map function has calls");
            next_call = next_call
                .checked_add(function.calls_len as usize)
                .expect("call range fits");
            let function_calls = &calls[function.calls_start as usize..next_call];
            let mut previous = 0;
            for call in function_calls {
                assert!(
                    call.code_offset > previous,
                    "stack map calls are strictly ordered"
                );
                previous = call.code_offset;
                assert_eq!(
                    call.offsets_start as usize, next_offset,
                    "stack map root ranges have no gaps"
                );
                next_offset = next_offset
                    .checked_add(call.offsets_len as usize)
                    .expect("root range fits");
                for &offset in &offsets[call.offsets_start as usize..next_offset] {
                    assert!(
                        offset as usize + size_of::<usize>() <= call.frame_span as usize,
                        "a stack map root fits in its frame"
                    );
                }
            }
        }
        assert_eq!(
            next_call,
            calls.len(),
            "every stack map call belongs to a function"
        );
        assert_eq!(
            next_offset,
            offsets.len(),
            "every root belongs to a stack map call"
        );
    }
    if functions
        .windows(2)
        .all(|pair| pair[0].func_addr.addr() < pair[1].func_addr.addr())
    {
        std::borrow::Cow::Borrowed(functions)
    } else {
        // Linkers and the JIT need not preserve emission order. Only this directory is copied.
        let mut sorted = functions.to_vec();
        sorted.sort_unstable_by_key(|f| f.func_addr.addr());
        assert!(
            sorted
                .windows(2)
                .all(|pair| pair[0].func_addr != pair[1].func_addr),
            "stack map functions have distinct addresses"
        );
        std::borrow::Cow::Owned(sorted)
    }
}

/// Registers immutable stack maps and records `c_main`'s frame pointer.
///
/// # Safety
/// A non-null `table` and all slices it describes must remain valid until `reset_runtime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_gc_init_stack_maps_v2(table: *const SafepointTable) {
    crate::pauses::arm();
    let checks = with_gc(|state| {
        state.process_heap = true;
        state.stack_check.is_some()
    });
    #[cfg(not(windows))]
    let init_fp = current_frame_pointer();
    #[cfg(not(windows))]
    let main_fp = if init_fp != 0 {
        // SAFETY: `init_fp` is this function's active frame pointer; its first word is the caller.
        unsafe { *(init_fp as *const usize) }
    } else {
        0
    };
    // This function's unwind entry leads to `c_main`'s frame.
    #[cfg(windows)]
    let main_fp = libc::frames::caller(frame_here!())
        .expect("a runtime function has an unwind entry")
        .fp;

    publish_stack_top(main_fp);
    if table.is_null() {
        with_gc(|state| state.stack_top_fp = main_fp);
        return;
    }
    // SAFETY: The caller supplies a descriptor and arrays valid until reset.
    let (functions, calls, offsets) = unsafe {
        let table = &*table;
        (
            slice::from_raw_parts(table.functions, table.functions_len),
            slice::from_raw_parts(table.calls, table.calls_len),
            slice::from_raw_parts(table.offsets, table.offsets_len),
        )
    };
    let functions = index_safepoints(functions, calls, offsets, checks);
    with_gc(|state| {
        state.stack_top_fp = main_fp;
        state.safepoint_functions = functions;
        state.safepoints = calls;
        state.safepoint_offsets = offsets;
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn jrt_gc_collect() {
    collect_now();
}

/// Runs a collection. A panic inside it unwinds to the caller, which `jrt_gc_collect` cannot
/// allow across its C ABI.
pub(crate) fn collect_now() {
    let entry_fp = current_frame_pointer();
    with_gc(|state| collect_locked(state, entry_fp));
}

/// Allocates a zero-initialized Java object described by `meta`.
///
/// # Safety
/// `meta` must point to a valid, static `ClassMeta` descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_alloc_object(meta: *const ClassMeta) -> *mut JrtObjectHeader {
    let _entry = crate::throw_guard::enter_runtime_entry!(jrt_alloc_object);
    let entry_fp = current_frame_pointer();
    assert!(
        !meta.is_null(),
        "jrt_alloc_object called with null ClassMeta"
    );
    // SAFETY: Caller guarantees `meta` is a valid `ClassMeta` pointer.
    unsafe { crate::proof_checks::check_counted(meta) };
    debug_assert!(
        // SAFETY: As above.
        unsafe { (*meta).flags } & CLASS_FLAG_STRING == 0,
        "a string is allocated by `write_string_header`'s callers, which clear its hash"
    );
    // SAFETY: Caller guarantees `meta` is a valid `ClassMeta` pointer.
    let size =
        unsafe { (*meta).instance_size as usize }.max(std::mem::size_of::<JrtObjectHeader>());
    let obj = with_gc(|state| alloc_raw(state, size, entry_fp));
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
        return obj;
    }
    // SAFETY: `obj` is a freshly allocated header of at least `size_of::<JrtObjectHeader>()`.
    unsafe {
        (*obj).class_meta = meta;
    }
    obj
}

/// Allocates a zero-initialized Java array described by `meta` with `length` elements.
///
/// # Safety
/// `meta` must point to a valid, static array `ClassMeta` descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_alloc_array(
    meta: *const ClassMeta,
    length: i32,
) -> *mut JrtObjectHeader {
    let _entry = crate::throw_guard::enter_runtime_entry!(jrt_alloc_array);
    let entry_fp = current_frame_pointer();
    assert!(
        !meta.is_null(),
        "jrt_alloc_array called with null ClassMeta"
    );
    if length < 0 {
        let nase_meta = runtime_class_meta(|m| m.nase);
        crate::throw_builtin_with_msg(
            nase_meta,
            "java.lang.NegativeArraySizeException",
            Some(format_args!("{length}")),
        );
        return ptr::null_mut();
    }
    if length > MAX_ARRAY_LENGTH {
        throw_array_size_limit();
        return ptr::null_mut();
    }
    // SAFETY: Caller guarantees `meta` is a valid `ClassMeta` pointer.
    let elem_size = unsafe { (*meta).elem_size as usize };
    let payload_size = 16usize
        .checked_add(
            (length as usize)
                .checked_mul(elem_size)
                .expect("array byte size overflow"),
        )
        .expect("array payload overflow");
    let obj = with_gc(|state| alloc_raw(state, payload_size, entry_fp));
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
        return obj;
    }
    // SAFETY: `obj` is freshly allocated with at least 16 header bytes.
    unsafe {
        let arr = obj as *mut JrtArrayHeader;
        (*arr).class_meta = meta;
        (*arr).length = length;
    }
    obj
}

/// A `String` record for runtime unit tests, which register it as generated code would.
#[cfg(test)]
pub(crate) static TEST_STRING_META: ClassMeta = ClassMeta {
    name_ptr: b"java/lang/String".as_ptr(),
    name_len: 16,
    instance_size: STRING_PAYLOAD_OFFSET as u32,
    flags: CLASS_FLAG_STRING,
    elem_size: 0,
    ref_field_count: 0,
    ref_offsets: ptr::null(),
    super_meta: ptr::null(),
    vtable_len: 0,
    itable_len: 0,
    vtable: ptr::null(),
    itable: ptr::null(),
    euler_in: 1,
    euler_out: 1,
    component_meta: ptr::null(),
    elem_euler_in: 0,
    elem_euler_out: 0,
};

/// The registered `String` record. Generated code registers it before any string exists.
fn string_meta(state: &GcState) -> *const ClassMeta {
    let meta = state.exception_metas.string;
    assert!(
        !meta.is_null(),
        "a string was allocated before String's record was registered"
    );
    meta
}

/// Zeroes the last word of the aligned payload of an unfilled string of `len` code units, so that
/// its padding is zero once the header and the units are written over the rest.
///
/// # Safety
/// `obj` must be an allocation of a string of `len` code units, none of it written yet.
unsafe fn clear_string_padding(obj: *mut JrtObjectHeader, len: usize) {
    let words = align_gc_payload(STRING_PAYLOAD_OFFSET + len * 2) / size_of::<u64>();
    // SAFETY: The aligned payload is that many 8-byte words, at least two.
    unsafe { obj.cast::<u64>().add(words - 1).write(0) };
}

/// Allocates a new array of the class `meta` with `length` elements: the elements of `src` from
/// `from` on, as many as there are up to `length`, and zeros after them. The array is filled
/// before anything can collect. Fails as `jrt_alloc_array` does.
///
/// # Safety
/// `src` must be a valid array with `0 <= from <= src.length`, and `meta` an array class record
/// with `src`'s element size whose elements can hold each of `src`'s. `length` is not negative.
pub(crate) unsafe fn alloc_array_copy(
    meta: *const ClassMeta,
    src: *mut JrtObjectHeader,
    from: i32,
    length: i32,
) -> *mut JrtObjectHeader {
    const { assert!(size_of::<JrtArrayHeader>() <= ARRAY_PAYLOAD_OFFSET) }
    assert!(length >= 0, "the caller refused a negative length");
    if length > MAX_ARRAY_LENGTH {
        throw_array_size_limit();
        return ptr::null_mut();
    }
    // SAFETY: The caller passes a valid record and a valid array.
    let (elem_size, src_len) = unsafe {
        (
            (*meta).elem_size as usize,
            (*src.cast::<JrtArrayHeader>()).length,
        )
    };
    assert!(0 <= from && from <= src_len);
    let entry_fp = current_frame_pointer();
    let payload_size = ARRAY_PAYLOAD_OFFSET + length as usize * elem_size;
    let mut obj = pop_free_slot::<false>(payload_size);
    if obj.is_null() {
        // `src` is rooted while the allocation may collect; the collector does not move it.
        obj = with_gc_roots([src], |_| {
            with_gc(|state| alloc_unfilled(state, payload_size, entry_fp))
        });
    } else {
        poison_unfilled(obj, payload_size);
    }
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
        return obj;
    }
    let copied = length.min(src_len - from) as usize * elem_size;
    // SAFETY: `obj` is unfilled with `payload_size` bytes, the header and the copy fit in them,
    // and the elements copied lie inside `src`. Nothing here can collect.
    unsafe {
        ptr::write_bytes(obj.cast::<u8>(), 0, ARRAY_PAYLOAD_OFFSET);
        let header = obj.cast::<JrtArrayHeader>();
        (*header).class_meta = meta;
        (*header).length = length;
        let skipped = from as usize * elem_size;
        let elements = src.cast::<u8>().add(ARRAY_PAYLOAD_OFFSET).add(skipped);
        let dst = obj.cast::<u8>().add(ARRAY_PAYLOAD_OFFSET);
        let end = align_gc_payload(payload_size) - ARRAY_PAYLOAD_OFFSET;
        // Neither call is made for nothing, which is most of what a short copy would cost.
        if copied != 0 {
            ptr::copy_nonoverlapping(elements, dst, copied);
        }
        if end != copied {
            ptr::write_bytes(dst.add(copied), 0, end - copied);
        }
    }
    obj
}

/// Allocates a new `java.lang.String` object from UTF-16 code units.
pub fn alloc_string_from_utf16(units: &[u16]) -> *mut JrtObjectHeader {
    if units.len() > MAX_STRING_LENGTH {
        throw_string_length_overflow();
        return ptr::null_mut();
    }
    let entry_fp = current_frame_pointer();
    let payload_size = 16 + units.len() * 2;
    let obj = with_gc(|state| {
        let meta = string_meta(state);
        let obj = alloc_unfilled(state, payload_size, entry_fp);
        if !obj.is_null() {
            // SAFETY: `obj` is freshly allocated with 16 header bytes followed by `units.len()`
            // `u16`s.
            unsafe { fill_string(obj, meta, units) };
        }
        obj
    });
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
    }
    obj
}

/// Allocates a `java.lang.String` of `len` code units, all of which `fill` writes. On failure `fill` is
/// not called, the result is null, and `OutOfMemoryError` is pending. A `len` over
/// `MAX_STRING_LENGTH` fails before any allocation.
///
/// # Safety
/// `fill` must write every unit it is given before it returns. They hold whatever the memory held.
pub unsafe fn alloc_string_with(
    len: usize,
    fill: impl FnOnce(&mut [MaybeUninit<u16>]),
) -> *mut JrtObjectHeader {
    if len > MAX_STRING_LENGTH {
        throw_string_length_overflow();
        return ptr::null_mut();
    }
    let entry_fp = current_frame_pointer();
    let obj = with_gc(|state| {
        let meta = string_meta(state);
        let obj = alloc_unfilled(state, 16 + len * 2, entry_fp);
        if !obj.is_null() {
            // SAFETY: `obj` is a fresh allocation of a 16-byte string header followed by `len`
            // code units, which `fill` writes below.
            unsafe {
                clear_string_padding(obj, len);
                write_string_header(obj, meta, len);
            }
        }
        obj
    });
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
        return obj;
    }
    // The string is reachable from nowhere else, so `fill` runs with it rooted: a callback that
    // collects must not free it.
    with_gc_roots([obj], |_| {
        // SAFETY: The payload after the header holds `len` code units and nothing else refers
        // to it. Collections do not move objects.
        fill(unsafe {
            slice::from_raw_parts_mut(
                (obj as *mut u8)
                    .add(STRING_PAYLOAD_OFFSET)
                    .cast::<MaybeUninit<u16>>(),
                len,
            )
        });
    });
    obj
}

/// Writes a string's header and code units into a fresh allocation, filling all of it.
///
/// # Safety
/// `obj` must be a fresh allocation of `16 + units.len() * 2` payload bytes.
unsafe fn fill_string(obj: *mut JrtObjectHeader, meta: *const ClassMeta, units: &[u16]) {
    // SAFETY: Caller guarantees the allocation holds the header and `units.len()` code units.
    unsafe {
        clear_string_padding(obj, units.len());
        write_string_header(obj, meta, units.len());
        let dst = (obj as *mut u8).add(STRING_PAYLOAD_OFFSET) as *mut u16;
        ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
    }
}

/// Writes the header of a string of `len` code units into a fresh allocation.
///
/// # Safety
/// `obj` must be a fresh allocation of at least 16 payload bytes.
unsafe fn write_string_header(obj: *mut JrtObjectHeader, meta: *const ClassMeta, len: usize) {
    // SAFETY: Caller guarantees the allocation holds the header.
    unsafe {
        crate::proof_checks::check_counted(meta);
        let hdr = obj as *mut JrtStringHeader;
        (*hdr).class_meta = meta;
        (*hdr).length = i32::try_from(len).expect("string length fits in i32");
        // Every string gets its header here, so none starts with a stale hash.
        (*hdr).hash = 0;
    }
}

/// `String.hashCode()` of `units`. Long texts go several units a step, so that the multiplications
/// within a step don't wait for each other.
pub(crate) fn string_hash(units: &[u16]) -> i32 {
    let (mut h, mut rest) = (0, units);
    if rest.len() >= 32 {
        (h, rest) = hash_steps::<16>(h, rest);
    }
    if rest.len() >= 4 {
        (h, rest) = hash_steps::<4>(h, rest);
    }
    rest.iter()
        .fold(h, |h, &u| h.wrapping_mul(31).wrapping_add(i32::from(u)))
}

/// Hashes the whole blocks of `N` units onto `h`, and returns the units left over.
#[inline(always)]
fn hash_steps<const N: usize>(mut h: i32, units: &[u16]) -> (i32, &[u16]) {
    // 31 to the powers N-1 down to 0.
    let powers: [i32; N] = const {
        let mut powers = [1_i32; N];
        let mut i = N - 1;
        while i > 0 {
            powers[i - 1] = powers[i].wrapping_mul(31);
            i -= 1;
        }
        powers
    };
    let (blocks, rest) = units.as_chunks::<N>();
    for block in blocks {
        let sum = block.iter().zip(&powers).fold(0_i32, |sum, (&u, &power)| {
            sum.wrapping_add(i32::from(u).wrapping_mul(power))
        });
        h = h.wrapping_mul(powers[0].wrapping_mul(31)).wrapping_add(sum);
    }
    (h, rest)
}

/// Computes every stored string hash again, and panics on one that is wrong.
fn audit_string_hashes(state: &GcState) {
    for_each_object(state, |slot| {
        // SAFETY: The walk gives only headers of carved slots and live large objects, and an
        // allocated one holds an object whose header is written before the next collection.
        unsafe {
            if !matches!((*slot).state, SLOT_UNMARKED | SLOT_MARKED) {
                return;
            }
            let obj = header_to_payload(slot);
            let meta = (*obj).class_meta;
            if meta.is_null() || (*meta).flags & CLASS_FLAG_STRING == 0 {
                return;
            }
            let stored = (*(obj as *const JrtStringHeader)).hash;
            if stored != 0 {
                let computed = string_hash(string_utf16_slice(obj));
                assert_eq!(stored, computed, "a string holds a wrong hash");
            }
        }
    });
}

/// Allocates a `java.lang.String` holding code units `begin..end` of a string or `char[]`.
///
/// # Safety
/// `src` must point to a valid string or `char[]` with `begin <= end <= length`.
pub unsafe fn alloc_substring(
    src: *mut JrtObjectHeader,
    begin: usize,
    end: usize,
) -> *mut JrtObjectHeader {
    const { assert!(STRING_PAYLOAD_OFFSET == ARRAY_PAYLOAD_OFFSET) }
    let len = end - begin;
    // SAFETY: Both source layouts have the same payload offset, and the fill reads only the
    // units the caller says `src` holds.
    unsafe {
        alloc_string_from(src, len, |obj, meta| {
            let units = src.cast::<u8>().add(STRING_PAYLOAD_OFFSET).cast::<u16>();
            fill_string(obj, meta, slice::from_raw_parts(units.add(begin), len));
        })
    }
}

/// Allocates a `java.lang.String` whose chars are the `len` bytes of a `byte[]` from `begin`.
///
/// # Safety
/// `src` must point to a valid `byte[]` with `begin + len <= length`.
pub unsafe fn alloc_widened(
    src: *mut JrtObjectHeader,
    begin: usize,
    len: usize,
) -> *mut JrtObjectHeader {
    // SAFETY: The fill reads the bytes the caller says `src` holds, and writes the header and the
    // `len` units of the fresh string.
    unsafe {
        alloc_string_from(src, len, |obj, meta| {
            clear_string_padding(obj, len);
            write_string_header(obj, meta, len);
            let bytes = src.cast::<u8>().add(ARRAY_PAYLOAD_OFFSET + begin);
            let units = obj
                .cast::<u8>()
                .add(STRING_PAYLOAD_OFFSET)
                .cast::<MaybeUninit<u16>>();
            crate::bulk::widen(
                slice::from_raw_parts(bytes, len),
                slice::from_raw_parts_mut(units, len),
            );
        })
    }
}

/// Allocates a string of `len` code units and has `fill` write it from `src`.
///
/// `src` is rooted while the allocation may collect, and the collector does not move objects,
/// so `fill` reads straight from it afterwards.
///
/// # Safety
/// `src` must point to a valid object, and `fill` must write the header, `len` units and what
/// zeros in the padding after them.
#[inline(always)]
unsafe fn alloc_string_from(
    src: *mut JrtObjectHeader,
    len: usize,
    fill: impl FnOnce(*mut JrtObjectHeader, *const ClassMeta),
) -> *mut JrtObjectHeader {
    let entry_fp = current_frame_pointer();
    let obj = with_gc(|state| {
        let meta = string_meta(state);
        let mut root = [src];
        let mut frame = GcRootFrame {
            prev: state.top_frame,
            count: 1,
            _pad: 0,
            slots: root.as_mut_ptr(),
        };
        state.top_frame = &raw mut frame;
        let size = STRING_PAYLOAD_OFFSET + len * size_of::<u16>();
        let obj = alloc_unfilled(state, size, entry_fp);
        state.top_frame = frame.prev;
        if !obj.is_null() {
            fill(obj, meta);
        }
        obj
    });
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
    }
    obj
}

/// Makes room in the intern table for `count` more strings.
pub fn reserve_interned_strings(count: usize) {
    with_gc(|state| {
        state
            .interned_strings
            .get_or_insert_with(HashMap::new)
            .reserve(count);
    });
}

/// The classes the runtime defines itself, beside the program's: `Object`, `Class`, the nine
/// primitives, and room to spare.
const RUNTIME_DEFINED_CLASSES: usize = 32;

/// Makes room for a `Class` object of each of the program's `count` class records and the
/// runtime's own, so the table that caches them never grows, and a use of `getClass()` or
/// `X.class` can never fail for want of Rust memory.
pub fn reserve_class_objects(count: usize) {
    with_gc(|state| {
        state.class_object_slots = count + RUNTIME_DEFINED_CLASSES;
        state
            .class_objects
            .get_or_insert_with(HashMap::new)
            .reserve(state.class_object_slots);
    });
}

/// Makes and caches the `Class` object of a record built at run time, before anything can ask
/// for it, so that asking allocates nothing. Refused, with the cache as it was, when the table
/// cannot take another entry or the Java heap the object.
pub(crate) fn add_class_object(
    class_meta: *const ClassMeta,
    target_meta: *const ClassMeta,
) -> Result<(), Refused> {
    let entry_fp = current_frame_pointer();
    with_gc(|state| {
        let slots = state.class_object_slots + 1;
        let table = state.class_objects.get_or_insert_with(HashMap::new);
        // Room for this record and for every one not yet asked about.
        if table
            .try_reserve(slots.saturating_sub(table.len()).max(1))
            .is_err()
        {
            return Err(Refused::Host);
        }
        state.table_reservation = Some(heap_limit::TableReservation::ClassObject);
        let obj = alloc_raw(state, size_of::<JrtClassHeader>(), entry_fp);
        state.table_reservation = None;
        if obj.is_null() {
            return Err(Refused::Heap);
        }
        // SAFETY: `obj` was just allocated, zeroed, with `size_of::<JrtClassHeader>()` bytes.
        let header = unsafe { &mut *obj.cast::<JrtClassHeader>() };
        fill_class(header, class_meta, target_meta);
        state
            .class_objects
            .get_or_insert_with(HashMap::new)
            .insert(target_meta.addr(), obj);
        state.class_object_slots = slots;
        Ok(())
    })
}

/// What refused the memory an operation needed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Refused {
    /// The managed heap, after clearing soft references.
    Heap,
    /// The runtime's own memory outside it, or another limit.
    Host,
}

impl Refused {
    /// Throws the `OutOfMemoryError` for this refusal.
    #[cold]
    pub(crate) fn throw(self) {
        match self {
            Refused::Heap => throw_out_of_memory_after_clearing(),
            Refused::Host => throw_out_of_memory(),
        }
    }
}

/// Writes the fields of a new `Class` object.
fn fill_class(
    header: &mut JrtClassHeader,
    class_meta: *const ClassMeta,
    target_meta: *const ClassMeta,
) {
    header.class_meta = class_meta;
    header.target_meta = target_meta;
    header.enum_constants_unassigned = false;
}

/// Returns an interned `java.lang.String` for a UTF-8 constant pool literal, or null with
/// `OutOfMemoryError` pending when the units cannot be buffered or the string allocated.
pub fn intern_string_utf8(utf8: &str) -> *mut JrtObjectHeader {
    let mut units = Vec::new();
    if units
        .try_reserve_exact(utf8.encode_utf16().count())
        .is_err()
    {
        throw_out_of_memory();
        return ptr::null_mut();
    }
    units.extend(utf8.encode_utf16());
    let bytes = units.capacity() * size_of::<u16>();
    with_gc(|state| state.transient_bytes += bytes);
    let object = intern_string_utf16(&units);
    with_gc(|state| state.transient_bytes -= bytes);
    object
}

/// Returns the interned string with exactly the UTF-16 code units `units`, allocating it once.
///
/// Returns null with `OutOfMemoryError` pending, and the intern table unchanged, when the string
/// cannot be allocated or the table cannot take its entry.
pub fn intern_string_utf16(units: &[u16]) -> *mut JrtObjectHeader {
    let entry_fp = current_frame_pointer();
    let obj = with_gc(|state| {
        if let Some(map) = &mut state.interned_strings
            && let Some(existing) = map.get_mut(units)
        {
            // A literal needs its string for the whole run, even one `intern` made first.
            existing.pinned = true;
            return Ok(existing.string);
        }
        let meta = string_meta(state);
        // The entry's key and slot come first, so the insert below cannot fail.
        let table = state.interned_strings.get_or_insert_with(HashMap::new);
        let mut key = Vec::new();
        if key.try_reserve_exact(units.len()).is_err() || table.try_reserve(1).is_err() {
            return Err(Refused::Host);
        }
        key.extend_from_slice(units);
        let payload_size = 16 + units.len() * 2;
        let fast = pop_free_slot::<true>(payload_size);
        let obj = if fast.is_null() {
            let key_bytes = heap_limit::key_bytes(&key);
            state.transient_bytes += key_bytes;
            state.table_reservation = Some(heap_limit::TableReservation::Intern);
            let object = alloc_slow(state, payload_size, true, entry_fp);
            state.table_reservation = None;
            state.transient_bytes -= key_bytes;
            object
        } else {
            fast
        };
        if obj.is_null() {
            return Err(Refused::Heap);
        }
        // SAFETY: `obj` is freshly allocated with 16 header bytes followed by `units.len()` `u16`s.
        unsafe { fill_string(obj, meta, units) };
        state.intern_text_bytes += heap_limit::key_bytes(&key);
        state
            .interned_strings
            .as_mut()
            .expect("the table was made above")
            .insert(
                key,
                Interned {
                    string: obj,
                    pinned: true,
                },
            );
        Ok(obj)
    });
    obj.unwrap_or_else(|refused| {
        refused.throw();
        ptr::null_mut()
    })
}

/// Returns the interned string equal to `string`. When the table has none, `string` itself
/// becomes the interned one, as `String.intern` requires, and nothing is allocated on the Java
/// heap. If the table cannot take the entry even after collection, returns null with
/// `OutOfMemoryError` pending and no entry for this string.
///
/// # Safety
/// `string` must point to a valid `String`.
#[inline]
pub unsafe fn intern_string_object(string: *mut JrtObjectHeader) -> *mut JrtObjectHeader {
    // SAFETY: The caller supplies a live string. No borrow of its text spans a collection.
    let obj = with_gc(|state| unsafe { try_intern(state, string) });
    if !obj.is_null() {
        return obj;
    }
    // SAFETY: Nothing has collected since entry.
    unsafe { retry_intern(string) }
}

/// One attempt without a collection. The caller supplies a live string.
#[inline(always)]
unsafe fn try_intern(state: &mut GcState, string: *mut JrtObjectHeader) -> *mut JrtObjectHeader {
    // SAFETY: The receiver stays alive throughout this attempt.
    let units = unsafe { string_utf16_slice(string) };
    if let Some(table) = &state.interned_strings
        && let Some(existing) = table.get(units)
    {
        return existing.string;
    }
    let bytes = size_of_val(units);
    let table = state.interned_strings.get_or_insert_with(HashMap::new);
    if table.len() == table.capacity() && !state.reserve_intern_entry(bytes) {
        return ptr::null_mut();
    }
    if !state.may_acquire(bytes) {
        return ptr::null_mut();
    }
    if bytes >= SLAB_SIZE {
        heap_limit::release_freed(state, bytes);
    }
    let mut key = Vec::new();
    if key.try_reserve_exact(units.len()).is_err() {
        return ptr::null_mut();
    }
    key.extend_from_slice(units);
    state.intern_text_bytes += bytes;
    // Charge the copy now, even when many strings arrive between samples.
    if state.heap_max != usize::MAX {
        state.table_bytes += bytes;
    }
    let table = state.interned_strings.as_mut().expect("reserved above");
    table.insert(
        key,
        Interned {
            string,
            pinned: false,
        },
    );
    string
}

/// The live receiver may have no other root. Collection can prune entries and trimming
/// can replace the table, so retry the lookup and reservation together.
#[cold]
unsafe fn retry_intern(string: *mut JrtObjectHeader) -> *mut JrtObjectHeader {
    let entry_fp = current_frame_pointer();
    let obj = with_gc_roots([string], |_| {
        with_gc(|state| {
            collect_clearing_soft_locked(state, entry_fp);
            release_spares(state, false);
            // SAFETY: The shadow root spans the collection and the retry.
            unsafe { try_intern(state, string) }
        })
    });
    if obj.is_null() {
        throw_out_of_memory_after_clearing();
    }
    obj
}

/// Returns the canonical cached `java.lang.Class` object for `target_meta`.
pub fn get_or_alloc_class_object(
    class_meta: *const ClassMeta,
    target_meta: *const ClassMeta,
) -> *mut JrtObjectHeader {
    assert!(
        !target_meta.is_null(),
        "get_or_alloc_class_object called with null target ClassMeta"
    );
    let key = target_meta.addr();
    let entry_fp = current_frame_pointer();
    // One object per class: the total is bounded by the program, so it comes from the reserve.
    with_gc(|state| {
        state.reserve_depth += 1;
        if let Some(map) = &state.class_objects
            && let Some(&existing) = map.get(&key)
        {
            state.reserve_depth -= 1;
            return existing;
        }
        let obj = alloc_raw(state, std::mem::size_of::<JrtClassHeader>(), entry_fp);
        state.reserve_depth -= 1;
        // The table has room for every class record (`class_object_slots`), so this insert does
        // not allocate.
        // SAFETY: `obj` was just allocated, zeroed, with `size_of::<JrtClassHeader>()` bytes.
        let header = unsafe { &mut *obj.cast::<JrtClassHeader>() };
        fill_class(header, class_meta, target_meta);
        state
            .class_objects
            .get_or_insert_with(HashMap::new)
            .insert(key, obj);
        obj
    })
}

/// An enum's static `values()` method, and its initialization record, or null when the enum is
/// initialized before `main`.
#[derive(Clone, Copy)]
pub struct EnumValues {
    pub values_fn: *const (),
    pub record: *mut ClassInitRecord,
}

/// Registers an enum class's static `values()` function pointer for `Class.getEnumConstants()`.
pub fn register_enum_values(target_meta: *const ClassMeta, values: EnumValues) {
    if target_meta.is_null() || values.values_fn.is_null() {
        return;
    }
    let key = target_meta.addr();
    with_gc(|state| {
        state
            .enum_values
            .get_or_insert_with(HashMap::new)
            .insert(key, values);
    });
}

/// Looks up a previously registered enum `values()` function pointer for `target_meta`.
pub fn lookup_enum_values(target_meta: *const ClassMeta) -> Option<EnumValues> {
    if target_meta.is_null() {
        return None;
    }
    let key = target_meta.addr();
    with_gc(|state| state.enum_values.as_ref()?.get(&key).copied())
}

/// Returns the UTF-16 code unit slice of a non-null `JrtStringHeader`.
///
/// # Safety
/// `obj` must point to a valid, non-null `JrtStringHeader`.
pub unsafe fn string_utf16_slice<'a>(obj: *const JrtObjectHeader) -> &'a [u16] {
    // SAFETY: Caller guarantees `obj` points to a valid `JrtStringHeader` with `length` UTF-16 units.
    unsafe {
        let hdr = obj as *const JrtStringHeader;
        let len = (*hdr).length.max(0) as usize;
        let data = (obj as *const u8).add(16) as *const u16;
        slice::from_raw_parts(data, len)
    }
}

/// Resets the thread-local GC heap and metadata tables after an in-process JIT run completes.
///
/// Frees every object on the managed heap and clears all stack-map, global-root, interned-string,
/// and exception metadata pointers so the caller can safely drop the JIT module.
pub fn reset_runtime() {
    with_gc(|state| {
        JRT_PENDING_EXCEPTION.store(ptr::null_mut(), Ordering::Relaxed);
        JRT_STACK_LIMIT.store(0, Ordering::Relaxed);
        C_SEGMENTS.store(ptr::null_mut(), Ordering::Relaxed);
        STUB_ROOTS.store(ptr::null_mut(), Ordering::Relaxed);
        JRT_GC_ALLOC.reset();
        LAST_IDENTITY_HASH.store(0, Ordering::Relaxed);
        // Replacing `*state` invokes `GcState::drop`, freeing all slabs and large objects.
        *state = GcState::new_const();
    });
}

#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// Below the code, so that no line number in a panic message moves in a program without threads.
pub(crate) use references::{
    has_cleared_references, has_registered_references, heap_mark, rest_collection_pays, stressed,
};

/// The header word of an object in a compiled frame. It is marked for good, so tracing stops at
/// it, and every other byte of the header is 0.
pub const FRAME_HEADER_WORD: u64 = SLOT_MARKED as u64;

#[cfg(test)]
mod tests {
    use super::*;

    mod stack_map_lookup {
        use super::*;

        fn directory() -> [SafepointFunction; 2] {
            [
                SafepointFunction {
                    func_addr: ptr::without_provenance(0x1000),
                    calls_start: 0,
                    calls_len: 2,
                },
                SafepointFunction {
                    func_addr: ptr::without_provenance(0x2000),
                    calls_start: 2,
                    calls_len: 1,
                },
            ]
        }

        fn calls() -> [SafepointEntry; 3] {
            [10, 40, 20].map(|code_offset| SafepointEntry {
                code_offset,
                frame_span: 32,
                offsets_start: 0,
                offsets_len: 0,
            })
        }

        #[test]
        fn first_and_last_calls_are_found_exactly() {
            let functions = directory();
            let calls = calls();
            let indexed = index_safepoints(&functions, &calls, &[], true);
            assert!(matches!(indexed, std::borrow::Cow::Borrowed(_)));
            for (pc, offset) in [(0x100a, 10), (0x1028, 40), (0x2014, 20)] {
                assert_eq!(
                    find_safepoint(&indexed, &calls, pc).unwrap().code_offset,
                    offset
                );
            }
            for pc in [
                0,
                0xfff,
                0x1000,
                0x1009,
                0x100b,
                0x1027,
                0x1029,
                0x1800,
                0x2000,
                0x2015,
                usize::MAX,
            ] {
                assert!(
                    find_safepoint(&indexed, &calls, pc).is_none(),
                    "address {pc:x} has no map"
                );
            }
        }

        #[test]
        fn a_call_that_ends_a_function_returns_to_the_start_of_the_next() {
            let functions = directory();
            let mut calls = calls();
            calls[1].code_offset = 0x1000;
            let indexed = index_safepoints(&functions, &calls, &[], true);
            let found = find_safepoint(&indexed, &calls, 0x2000).unwrap();
            assert_eq!(found.code_offset, 0x1000);
        }

        #[test]
        fn reordered_functions_keep_their_calls() {
            let mut functions = directory();
            functions[0].func_addr = ptr::without_provenance(0x2000);
            functions[1].func_addr = ptr::without_provenance(0x1000);
            let calls = calls();
            let indexed = index_safepoints(&functions, &calls, &[], true);
            assert!(matches!(indexed, std::borrow::Cow::Owned(_)));
            assert_eq!(
                find_safepoint(&indexed, &calls, 0x1014)
                    .unwrap()
                    .code_offset,
                20
            );
            assert_eq!(
                find_safepoint(&indexed, &calls, 0x2028)
                    .unwrap()
                    .code_offset,
                40
            );
        }

        #[test]
        #[should_panic(expected = "stack map calls are strictly ordered")]
        fn unordered_calls_are_rejected() {
            let functions = directory();
            let mut calls = calls();
            calls.swap(0, 1);
            index_safepoints(&functions, &calls, &[], true);
        }

        #[test]
        #[should_panic(expected = "stack map call ranges have no gaps")]
        fn a_call_range_gap_is_rejected() {
            let mut functions = directory();
            functions[1].calls_start += 1;
            index_safepoints(&functions, &calls(), &[], true);
        }

        #[test]
        #[should_panic(expected = "stack map root ranges have no gaps")]
        fn a_root_range_gap_is_rejected() {
            let functions = directory();
            let mut calls = calls();
            calls[0].offsets_start = 1;
            index_safepoints(&functions, &calls, &[0], true);
        }

        #[test]
        #[should_panic(expected = "stack map functions have distinct addresses")]
        fn duplicate_function_addresses_are_rejected() {
            let mut functions = directory();
            functions[1].func_addr = functions[0].func_addr;
            index_safepoints(&functions, &calls(), &[], true);
        }

        #[cfg(not(debug_assertions))]
        #[test]
        fn unchecked_registration_only_indexes_the_directory() {
            let functions = directory();
            let mut calls = calls();
            calls[0].offsets_start = u32::MAX;
            let indexed = index_safepoints(&functions, &calls, &[], false);
            assert!(matches!(indexed, std::borrow::Cow::Borrowed(_)));
        }

        #[test]
        fn reset_discards_borrowed_stack_maps_before_the_module_is_freed() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for checks in [false, true] {
                crate::reset_runtime();
                if checks {
                    // SAFETY: This is one of the runtime's static check tables.
                    unsafe { jrt_arm_stack_check(ptr::from_ref(&JRT_STACK_CHECK)) };
                }
                let functions = vec![SafepointFunction {
                    func_addr: ptr::without_provenance(0x1000),
                    calls_start: 0,
                    calls_len: 1,
                }];
                let calls = vec![SafepointEntry {
                    code_offset: 10,
                    frame_span: 32,
                    offsets_start: 0,
                    offsets_len: 1,
                }];
                let offsets = vec![0];
                let table = SafepointTable {
                    functions: functions.as_ptr(),
                    functions_len: functions.len(),
                    calls: calls.as_ptr(),
                    calls_len: calls.len(),
                    offsets: offsets.as_ptr(),
                    offsets_len: offsets.len(),
                };
                // SAFETY: The descriptor and its arrays stay alive until reset completes.
                unsafe { jrt_gc_init_stack_maps_v2(&table) };
                with_gc(|state| {
                    assert!(matches!(
                        state.safepoint_functions,
                        std::borrow::Cow::Borrowed(_)
                    ));
                    assert_eq!(state.safepoint_functions.as_ptr(), functions.as_ptr());
                    assert_eq!(state.safepoints.as_ptr(), calls.as_ptr());
                    assert_eq!(state.safepoint_offsets.as_ptr(), offsets.as_ptr());
                    assert!(state.process_heap);
                });
                crate::reset_runtime();
                drop((functions, calls, offsets));
                with_gc(|state| {
                    assert!(state.safepoint_functions.is_empty());
                    assert!(state.safepoints.is_empty());
                    assert!(state.safepoint_offsets.is_empty());
                    assert!(state.stack_check.is_none());
                    assert!(!state.process_heap);
                });
            }
        }
    }

    mod slab_lifecycle {
        use super::*;
        /// Populate slabs without live objects or automatic collections. Initialize the first slot,
        /// which the refill normally leaves to its caller; every other slot is already free.
        fn empty_test_slabs(class: usize, count: usize) {
            with_gc(|state| {
                for _ in 0..count {
                    let header = refill_size_class(state, class);
                    assert!(!header.is_null());
                    let index = state.slabs.len() - 1;
                    while state.slabs[index].carved < SLAB_SIZE / SIZE_CLASSES[class] {
                        // SAFETY: Each refill returned an owned slot which this test leaves free.
                        unsafe { (*header).state = SLOT_FREE };
                        let next = extend_slab(state, index);
                        // SAFETY: Extension returned an owned slot which this test leaves free.
                        unsafe { (*next).state = SLOT_FREE };
                    }
                    // SAFETY: Refill returned the first slot of a fresh or recarved owned slab.
                    unsafe {
                        header.write(GcHeader {
                            state: SLOT_FREE,
                            kind: HEAP_KIND_SLAB,
                            size: 0,
                            word: 0,
                        });
                    }
                }
            });
        }

        #[test]
        fn every_lazy_step_initializes_only_whole_slots_of_every_class() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for (class, &size) in SIZE_CLASSES.iter().enumerate() {
                reset_runtime();
                set_stress_interval(0);
                with_gc(|s| {
                    s.gc_threshold = usize::MAX;
                    s.sync_fast_threshold();
                    let count = SLAB_SIZE / size;
                    for i in 0..=count {
                        let obj = alloc_raw(s, size - GC_HEADER_SIZE, 0);
                        assert!(!obj.is_null());
                        let slab = s.slabs.last().expect("allocation has a slab");
                        assert_eq!(slab.class(), class);
                        assert_eq!(
                            obj.addr(),
                            slab.base.addr() + (i % count) * size + GC_HEADER_SIZE
                        );
                        assert_eq!(
                            slab.carved,
                            ((i % count + 1).div_ceil((CARVE_BYTES / size).max(1))
                                * (CARVE_BYTES / size).max(1))
                            .min(count)
                        );
                        // SAFETY: This is the fresh requested payload, before any collection.
                        unsafe {
                            assert!(
                                slice::from_raw_parts(obj.cast::<u8>(), size - GC_HEADER_SIZE)
                                    .iter()
                                    .all(|&b| b == 0)
                            );
                            (*obj).class_meta = &raw const PLAIN_META;
                        }
                    }
                    assert_eq!(s.slabs.len(), 2);
                    collect_locked(s, 0);
                    assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
                });
            }
            reset_runtime();
        }

        #[test]
        fn a_partial_slab_collects_without_reading_its_uncarved_tail() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for (class, &size) in SIZE_CLASSES.iter().enumerate() {
                reset_runtime();
                set_stress_interval(0);
                with_gc_roots([ptr::null_mut()], |roots| {
                    let obj = with_gc(|s| alloc_raw(s, size - GC_HEADER_SIZE, 0));
                    roots.set(0, obj);
                    // SAFETY: The fresh payload holds a class word and no references.
                    unsafe { (*obj).class_meta = &raw const PLAIN_META };
                    with_gc(|s| {
                        let slab = s.slabs.last().expect("the object has a slab");
                        assert_eq!(slab.class(), class);
                        let bytes = slab.carved * size;
                        // SAFETY: Poison only the uncarved tail, which no heap walk may inspect.
                        unsafe { ptr::write_bytes(slab.base.add(bytes), 0xA5, SLAB_SIZE - bytes) };
                        let mut visited = 0;
                        for_each_object(s, |header| {
                            assert!(
                                (slab.base.addr()..slab.base.addr() + bytes)
                                    .contains(&header.addr())
                            );
                            visited += 1;
                        });
                        assert_eq!(visited, slab.carved);
                        audit_string_hashes(s);
                        collect_locked(s, 0);
                        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), size);
                        let old = s.slabs[0].carved;
                        let first = extend_slab(s, 0);
                        // SAFETY: The first new slot belongs to this test; no object occupies it.
                        unsafe { (*first).state = SLOT_FREE };
                        assert!(s.slabs[0].carved > old);
                        collect_locked(s, 0);
                    });
                    // SAFETY: The shadow root kept this object through both collections.
                    assert_eq!(unsafe { (*obj).class_meta }, &raw const PLAIN_META);
                });
            }
            reset_runtime();
        }

        #[test]
        fn a_pooled_slab_keeps_its_slots_only_for_the_same_class() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for (source, &source_size) in SIZE_CLASSES.iter().enumerate() {
                for (destination, &destination_size) in SIZE_CLASSES.iter().enumerate() {
                    // Miri takes minutes for a slab with many slots.
                    if cfg!(miri) && source_size < 1024 {
                        continue;
                    }
                    reset_runtime();
                    set_stress_interval(0);
                    with_gc(|s| {
                        empty_test_slab(s, source);
                        empty_test_slab(s, source);
                        collect_locked(s, 0);
                        assert_eq!((s.slabs.len(), s.empty_count), (1, 1));
                        let pooled = s.empty_slabs.cast::<u8>();
                        let result = refill_size_class(s, destination);
                        assert_eq!(result.cast::<u8>(), pooled);
                        let expected = if source == destination {
                            SLAB_SIZE / source_size
                        } else {
                            CARVE_BYTES / destination_size
                        };
                        assert_eq!(s.slabs[1].carved, expected);
                        // SAFETY: The test owns the reserved slot. Allocation must replace the
                        // pool node before a collector examines its header.
                        unsafe {
                            write_slab_header(result, destination_size);
                            (*header_to_payload(result)).class_meta = &raw const PLAIN_META;
                        }
                        collect_locked(s, 0);
                    });
                }
            }
            reset_runtime();
        }

        /// Starts a slab of `class` and leaves its first step's slots free.
        fn partial_test_slab(state: &mut GcState, class: usize) {
            let first = refill_size_class(state, class);
            // SAFETY: The test owns the reserved slot and leaves it free.
            unsafe { (*first).state = SLOT_FREE };
        }

        #[test]
        fn a_collection_that_moves_descriptors_leaves_each_tail_with_its_class() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for (class, &size) in SIZE_CLASSES.iter().enumerate() {
                if cfg!(miri) && size < 1024 {
                    continue;
                }
                reset_runtime();
                set_stress_interval(0);
                with_gc(|s| {
                    // The full slab goes to the pool, and the three partial ones move down.
                    empty_test_slab(s, class);
                    let classes = [0, 1, 2].map(|i| (class + i) % NUM_SIZE_CLASSES);
                    for class in classes {
                        partial_test_slab(s, class);
                    }
                    collect_locked(s, 0);
                    assert_eq!((s.slabs.len(), s.empty_count), (3, 1));
                    for class in classes {
                        let slab = s
                            .slabs
                            .iter()
                            .find(|slab| slab.class() == class)
                            .expect("each class keeps its slab");
                        let next = slab.base.wrapping_add(slab.carved * SIZE_CLASSES[class]);
                        assert_eq!(refill_size_class(s, class).cast::<u8>(), next);
                        // SAFETY: The test owns the reserved slot and leaves it free.
                        unsafe { (*next.cast::<GcHeader>()).state = SLOT_FREE };
                    }
                });
            }
            reset_runtime();
        }

        #[test]
        fn a_collection_that_pools_nothing_leaves_the_tail_in_use() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for (class, &size) in SIZE_CLASSES.iter().enumerate() {
                if cfg!(miri) && size < 1024 {
                    continue;
                }
                reset_runtime();
                set_stress_interval(0);
                with_gc(|s| {
                    partial_test_slab(s, class);
                    while s.slabs[0].carved < SLAB_SIZE / size {
                        collect_locked(s, 0);
                        partial_test_slab(s, class);
                        assert_eq!(s.slabs.len(), 1, "slots of {size} bytes");
                    }
                });
            }
            reset_runtime();
        }

        fn empty_test_slab(state: &mut GcState, class: usize) {
            let first = refill_size_class(state, class);
            // SAFETY: The test owns each reserved slot and leaves it free.
            unsafe { (*first).state = SLOT_FREE };
            let index = state.slabs.len() - 1;
            while state.slabs[index].carved < SLAB_SIZE / SIZE_CLASSES[class] {
                let first = extend_slab(state, index);
                // SAFETY: The test owns each reserved slot and leaves it free.
                unsafe { (*first).state = SLOT_FREE };
            }
        }

        // Cover every size-class pair, slot and byte, mixed ages, and more than sixteen active slabs.
        // Refuse region, metadata and release grants, with and without a reserve scope.
        #[test]
        fn poisoned_objects_recarve_every_slot_for_every_size_class() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for &source_size in &SIZE_CLASSES {
                for (destination, &destination_size) in SIZE_CLASSES.iter().enumerate() {
                    // Miri takes minutes for a slab with many slots.
                    if cfg!(miri) && source_size.min(destination_size) < 1024 {
                        continue;
                    }
                    reset_runtime();
                    set_stress_interval(0);
                    with_gc(|s| {
                        s.gc_threshold = usize::MAX;
                        JRT_GC_ALLOC
                            .fast_threshold
                            .store(usize::MAX, Ordering::Relaxed);
                        let count = 3 * (SLAB_SIZE / source_size);
                        for _ in 0..count {
                            let object = alloc_raw(s, source_size - GC_HEADER_SIZE, 0);
                            assert!(!object.is_null());
                            // SAFETY: This fresh object has the requested payload, with no references.
                            unsafe {
                                ptr::write_bytes(
                                    object.cast::<u8>(),
                                    0xAB,
                                    source_size - GC_HEADER_SIZE,
                                );
                                (*object).class_meta = &raw const PLAIN_META;
                            }
                        }
                        s.stress_interval = Some(1);
                        collect_locked(s, 0);
                        assert_eq!(s.empty_count, 2);
                        let pooled = s.empty_slabs.cast::<u8>();
                        // SAFETY: Sweep poisoned dead slots, retaining the pool node at the start.
                        unsafe {
                            assert_eq!(
                                *pooled.add(
                                    (SLAB_SIZE / source_size - 1) * source_size + GC_HEADER_SIZE
                                ),
                                GC_POISON_BYTE
                            );
                        }
                        s.stress_interval = Some(0);
                        JRT_GC_ALLOC
                            .fast_threshold
                            .store(usize::MAX, Ordering::Relaxed);
                        let first = refill_size_class(s, destination);
                        assert_eq!(first.cast::<u8>(), pooled);
                        let slots = SLAB_SIZE / destination_size;
                        // SAFETY: Refill reserves this first slot; publish it before the rest.
                        unsafe {
                            (*first).state = SLOT_FREE;
                            (*first.cast::<FreeSlot>()).next =
                                JRT_GC_ALLOC.free_lists[destination].load(Ordering::Relaxed);
                        }
                        JRT_GC_ALLOC.free_lists[destination].store(first.cast(), Ordering::Relaxed);
                        for slot in 0..slots {
                            let object = alloc_raw(s, destination_size - GC_HEADER_SIZE, 0);
                            assert!(!object.is_null());
                            // SAFETY: The newly allocated payload covers this complete destination slot.
                            unsafe {
                                assert_eq!(
                                    object.cast::<u8>(),
                                    pooled.add(slot * destination_size + GC_HEADER_SIZE)
                                );
                                assert!(
                                    slice::from_raw_parts(
                                        object.cast::<u8>(),
                                        destination_size - GC_HEADER_SIZE
                                    )
                                    .iter()
                                    .all(|&b| b == 0)
                                );
                                (*object).class_meta = &raw const PLAIN_META;
                            }
                        }
                    });
                }
            }
            reset_runtime();
        }

        #[test]
        fn same_class_reuse_keeps_allocated_slots_out_of_its_tail() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(0, 3);
            jrt_gc_collect();
            with_gc(|s| {
                s.gc_threshold = usize::MAX;
                JRT_GC_ALLOC
                    .fast_threshold
                    .store(usize::MAX, Ordering::Relaxed);
                let mut live = Vec::new();
                for _ in 0..64 {
                    let object = alloc_raw(s, SIZE_CLASSES[0] - GC_HEADER_SIZE, 0);
                    assert!(!object.is_null());
                    // SAFETY: This fresh reference-free object has room for its class and marker.
                    unsafe {
                        (*object).class_meta = &raw const PLAIN_META;
                        object.cast::<u64>().add(1).write(0xABCD);
                    }
                    live.push(object);
                }
                let live_start = live.first().expect("the cache supplied live slots").addr();
                let live_end = live.last().expect("the cache supplied live slots").addr();
                for (slot, object) in live.iter().enumerate() {
                    assert_eq!(object.addr(), live_start + slot * SIZE_CLASSES[0]);
                }
                let first = refill_size_class(s, 0);
                // SAFETY: Refill reserves this first slot for its caller.
                unsafe {
                    write_slab_header(first, SIZE_CLASSES[0]);
                    (*header_to_payload(first)).class_meta = &raw const PLAIN_META;
                }
                let count = SLAB_SIZE / SIZE_CLASSES[0];
                for _ in 0..(count - 1 + count - live.len()) {
                    let object = pop_free_slot::<true>(SIZE_CLASSES[0] - GC_HEADER_SIZE);
                    assert!(!object.is_null());
                    assert!(
                        !(live_start..=live_end).contains(&object.addr()),
                        "a retained live slot is never free"
                    );
                    // SAFETY: The slot is fresh, and collection is disabled in this test.
                    unsafe {
                        (*object).class_meta = &raw const PLAIN_META;
                    }
                }
                assert!(pop_free_slot::<true>(SIZE_CLASSES[0] - GC_HEADER_SIZE).is_null());
                for object in live {
                    // SAFETY: No collection occurred, and every fresh slot excluded these objects.
                    unsafe {
                        assert_eq!(object.cast::<u64>().add(1).read(), 0xABCD);
                    }
                }
            });
            reset_runtime();
        }

        #[test]
        fn mixed_age_spares_obey_the_active_count_and_stop_after_one_refusal() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(size_class_for(4096).expect("a slab class"), 60);
            jrt_gc_collect();
            with_gc(|s| {
                // Keep more than sixteen active slabs alongside old and recent spares.
                for _ in 0..20 {
                    let class = size_class_for(1024).expect("a slab class");
                    let header = refill_size_class(s, class);
                    let index = s.slabs.len() - 1;
                    while s.slabs[index].carved < SLAB_SIZE / SIZE_CLASSES[class] {
                        // SAFETY: These test-owned slots remain unallocated.
                        unsafe {
                            (*header).state = SLOT_FREE;
                            (*extend_slab(s, index)).state = SLOT_FREE;
                        }
                    }
                    // SAFETY: Refill reserves this first slot for its caller.
                    unsafe {
                        (*header).state = SLOT_FREE;
                    }
                }
                assert_eq!(s.slabs.len(), 21);
                s.collections += 2;
                // SAFETY: The head is an owned spare, made recent among older successors.
                unsafe {
                    (*s.empty_slabs).retired = s.collections;
                }
                release_empty_slabs(s, false);
                assert_eq!(s.empty_count, 21, "old spares trim to the active count");
                // SAFETY: The recent head survived trimming.
                unsafe {
                    assert_eq!((*s.empty_slabs).retired, s.collections);
                }
                TEST_SLAB_RELEASE_CALLS.set(0);
                TEST_REFUSE_SLAB_RELEASE.set(true);
                release_empty_slabs(s, true);
                assert_eq!(TEST_SLAB_RELEASE_CALLS.get(), 1);
                assert_eq!(s.empty_count, 21);
                TEST_REFUSE_SLAB_RELEASE.set(false);
                release_empty_slabs(s, true);
                assert_eq!(s.empty_count, 0);
            });
            reset_runtime();
        }

        #[test]
        fn slab_list_refusal_returns_the_granted_region() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            with_gc(|s| {
                crate::rust_heap::refusing(|| assert!(refill_size_class(s, 0).is_null()));
                assert!(s.slabs.is_empty());
                assert!(s.regions.head.is_null());
            });
            assert_eq!(system_bytes_held(), 0);
            reset_runtime();
        }

        #[test]
        fn mapping_limit_allows_all_positions_and_reuses_a_released_position() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            TEST_SYSTEM_GRANT.set((SLAB_REGION_SIZE, 0));
            let mut regions = SlabRegions::new();
            let mut slabs = Vec::new();
            for index in 0..SLABS_PER_REGION {
                let slab = allocate_slab(&mut regions, index);
                assert!(!slab.is_null());
                slabs.push(slab);
            }
            assert!(allocate_slab(&mut regions, 0).is_null());
            let slab = slabs.pop().unwrap();
            // SAFETY: This unused position belongs to the region allocator.
            unsafe {
                assert!(release_slab(&mut regions, slab));
            }
            assert!(!allocate_slab(&mut regions, 0).is_null());
            assert_eq!(system_bytes_held(), SLAB_REGION_SIZE);
            drop(regions);
            assert_eq!(system_bytes_held(), 0);
            reset_runtime();
        }

        #[test]
        #[cfg(all(target_os = "linux", not(miri)))]
        fn a_grown_heap_takes_two_regions_at_a_time_and_gives_all_back() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            let held = system_bytes_held();
            let mut regions = SlabRegions::new();
            let mut slabs = Vec::new();
            let mut fill = |regions: &mut SlabRegions, count: usize| {
                while regions.count < count || !regions.spare.is_null() {
                    let slab = allocate_slab(regions, slabs.len());
                    assert!(!slab.is_null());
                    // SAFETY: The slab is this test's own, and all of it is writable.
                    unsafe {
                        slab.write(0xAB);
                        slab.add(SLAB_SIZE - 1).write(0xCD);
                    }
                    slabs.push(slab);
                }
            };
            fill(&mut regions, REGIONS_BEFORE_HUGE);
            assert!(regions.half.is_null());
            assert_eq!(system_bytes_held() - held, regions.count * SLAB_REGION_SIZE);

            fill(&mut regions, REGIONS_BEFORE_HUGE + 1);
            assert!(regions.head.addr().is_multiple_of(HUGE_PAGE));
            assert_eq!(regions.half.addr(), regions.head.addr() + SLAB_REGION_SIZE);
            let grown = (regions.count + 1) * SLAB_REGION_SIZE;
            assert_eq!(system_bytes_held() - held, grown);

            fill(&mut regions, REGIONS_BEFORE_HUGE + 2);
            assert!(regions.half.is_null());
            assert_eq!(system_bytes_held() - held, grown);

            // Room for one region is too little for a huge page and its alignment.
            TEST_SYSTEM_GRANT.set((system_bytes_held() + SLAB_REGION_SIZE, system_bytes_held()));
            fill(&mut regions, REGIONS_BEFORE_HUGE + 3);
            assert!(regions.half.is_null());
            TEST_SYSTEM_GRANT.set((usize::MAX, system_bytes_held()));

            fill(&mut regions, REGIONS_BEFORE_HUGE + 4);
            assert!(!regions.half.is_null());
            for slab in slabs.drain(..) {
                // SAFETY: Nothing reads the slab after this.
                unsafe { assert!(release_slab(&mut regions, slab)) };
            }
            assert_eq!(regions.count, 0);
            assert_eq!(system_bytes_held() - held, SLAB_REGION_SIZE);
            drop(regions);
            assert_eq!(system_bytes_held(), held);
            reset_runtime();
        }

        #[test]
        fn a_large_refused_allocation_releases_spares_before_using_the_cushion() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            for reserve in [false, true] {
                reset_runtime();
                set_stress_interval(0);
                empty_test_slabs(
                    size_class_for(4096).expect("a slab class"),
                    3 * SLABS_PER_REGION,
                );
                jrt_gc_collect();
                if reserve {
                    arm_cushion();
                }
                refuse_new_system_memory();
                let blocks = with_gc(|s| s.cushion.blocks.len());
                with_gc(|s| {
                    s.reserve_depth = usize::from(reserve);
                    let object = alloc_raw(s, SLAB_REGION_SIZE, 0);
                    assert!(!object.is_null());
                    // SAFETY: The fresh large object has room for its class word.
                    unsafe {
                        (*object).class_meta = &raw const PLAIN_META;
                    }
                    assert_eq!(s.empty_count, 0);
                    assert_eq!(s.cushion.blocks.len(), blocks);
                    s.reserve_depth = 0;
                });
                reset_runtime();
                assert_eq!(system_bytes_held(), 0);
            }
        }

        #[test]
        fn a_refused_mapping_is_served_by_a_slab_of_another_size_that_the_collection_empties() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(
                size_class_for(4096).expect("a slab class"),
                2 * SLABS_PER_REGION,
            );
            refuse_new_system_memory();
            let before = collections();
            with_gc(|s| {
                let object = alloc_raw(s, 1024 - GC_HEADER_SIZE, 0);
                assert!(!object.is_null());
                // SAFETY: The fresh object has room for its class word.
                unsafe {
                    (*object).class_meta = &raw const PLAIN_META;
                }
                assert_eq!(s.slabs.len(), 2);
                assert_eq!(s.empty_count, 2 * SLABS_PER_REGION - 2);
            });
            assert_eq!(collections(), before + 1);
            reset_runtime();
            assert_eq!(system_bytes_held(), 0);
        }

        #[test]
        fn a_late_cushion_keeps_room_for_every_pooled_slab_and_reserve_block() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(size_class_for(4096).expect("a slab class"), 32);
            jrt_gc_collect();
            assert_eq!(with_gc(|s| (s.slabs.len(), s.empty_count)), (1, 31));
            arm_cushion();
            refuse_new_system_memory();
            crate::rust_heap::refusing(|| {
                empty_test_slabs(size_class_for(1024).expect("a slab class"), 31);
                with_gc(|s| {
                    while let Some(block) = s.cushion.blocks.pop() {
                        let header =
                            reserve::carve(s, block, size_class_for(1024).expect("a slab class"));
                        // SAFETY: The first slot belongs to this owned cushion block.
                        unsafe { (*header).state = SLOT_FREE };
                    }
                    assert_eq!(s.slabs.len(), 32 + CUSHION_BLOCKS);
                });
            });
            reset_runtime();
            assert_eq!(system_bytes_held(), 0);
        }

        #[test]
        fn an_interrupted_sweep_drops_each_mapping_once() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(0, 4);
            with_gc(|s| {
                // SAFETY: The first slot is owned and initialized; corrupt its state to interrupt
                // sweep after later slabs have already transferred ownership to the pool.
                unsafe { (*s.slabs[0].base.cast::<GcHeader>()).state = 0xFE };
            });
            let interrupted = std::panic::catch_unwind(|| with_gc(|s| collect_locked(s, 0)));
            assert!(interrupted.is_err());
            assert_eq!(with_gc(|s| s.empty_count), 2);
            reset_runtime();
            assert_eq!(system_bytes_held(), 0);
        }

        #[test]
        fn every_slab_offset_keeps_its_mapping_prefix_and_full_slot_range() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            let held = system_bytes_held();
            let mut regions = SlabRegions::new();
            let mut seen = [false; SLAB_PADDING / 64];
            for index in 0..SLAB_PADDING / 64 {
                let base = allocate_slab(&mut regions, index);
                assert!(!base.is_null());
                assert!(base.addr().is_multiple_of(GC_ALIGN));
                // SAFETY: allocate_slab initialized the prefix and owns the whole slot range.
                unsafe {
                    let mapping = base.cast::<*mut u8>().sub(1).read();
                    let offset = usize::try_from(base.offset_from(mapping)).unwrap();
                    assert!(offset > 0 && offset <= SLAB_PADDING);
                    assert!(offset.is_multiple_of(64));
                    let color = offset / 64 - 1;
                    assert!(!seen[color]);
                    seen[color] = true;
                    base.write(0xAB);
                    base.add(SLAB_SIZE - 1).write(0xCD);
                    assert!(release_slab(&mut regions, base));
                }
            }
            assert!(seen.into_iter().all(|color| color));
            assert_eq!(system_bytes_held(), held);
            reset_runtime();
        }

        #[test]
        fn empty_slabs_change_class_without_system_memory() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(0, 3);
            jrt_gc_collect();
            assert_eq!(with_gc(|s| (s.slabs.len(), s.empty_count)), (1, 2));
            let base = with_gc(|s| s.empty_slabs.cast::<u8>());
            let held = system_bytes_held();
            refuse_new_system_memory();
            empty_test_slabs(NUM_SIZE_CLASSES - 1, 1);
            assert_eq!(system_bytes_held(), held);
            with_gc(|s| {
                assert_eq!(s.empty_count, 1);
                let slab = s.slabs.last().unwrap();
                assert_eq!(slab.base, base);
                assert_eq!(slab.class(), NUM_SIZE_CLASSES - 1);
            });
            // Recarved slots have initialized states and valid links at their new spacing.
            jrt_gc_collect();
            reset_runtime();
        }

        #[test]
        fn old_surplus_slabs_return_to_the_system_after_two_collections() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(0, 20);
            let held = system_bytes_held();
            jrt_gc_collect();
            assert_eq!(with_gc(|s| s.empty_count), 19);
            jrt_gc_collect();
            assert_eq!(
                system_bytes_held(),
                held,
                "one intervening collection keeps spares"
            );
            TEST_REFUSE_SLAB_RELEASE.set(true);
            jrt_gc_collect();
            assert_eq!(system_bytes_held(), held, "failed unmaps retain ownership");
            assert_eq!(with_gc(|s| s.empty_count), 19);
            TEST_REFUSE_SLAB_RELEASE.set(false);
            jrt_gc_collect();
            assert_eq!(with_gc(|s| s.empty_count), FEWEST_SPARES);
            assert_eq!(system_bytes_held(), held, "partial regions stay mapped");
            reset_runtime();
            assert_eq!(system_bytes_held(), 0);
        }

        #[test]
        fn alternating_size_classes_keep_their_slabs_across_collections() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            // Keep the same slabs, mappings and phase changes with less Miri borrow tracking.
            // Native and the all-class step/reuse tests retain coverage of minimum-size slots.
            let small_class = if cfg!(miri) {
                size_class_for(1024).expect("a slab class")
            } else {
                0
            };
            empty_test_slabs(small_class, 20);
            jrt_gc_collect();
            let held = system_bytes_held();
            refuse_new_system_memory();
            for turn in 0..8 {
                empty_test_slabs(
                    if turn % 2 == 0 {
                        NUM_SIZE_CLASSES - 1
                    } else {
                        small_class
                    },
                    18,
                );
                jrt_gc_collect();
                assert_eq!(system_bytes_held(), held, "swing neither maps nor unmaps");
                assert!(with_gc(|s| s.empty_count) >= 18);
            }
            reset_runtime();
        }

        #[test]
        fn a_refused_cushion_unmap_keeps_ownership() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            arm_cushion();
            let held = system_bytes_held();
            TEST_REFUSE_SLAB_RELEASE.set(true);
            with_gc(|s| {
                let block = s.cushion.blocks.pop().unwrap();
                s.cushion.give_back(block);
                assert!(s.cushion.holds(block));
                assert_eq!(s.cushion.given_back, 0);
            });
            TEST_REFUSE_SLAB_RELEASE.set(false);
            assert_eq!(system_bytes_held(), held);
            reset_runtime();
            assert_eq!(system_bytes_held(), 0);
        }

        #[test]
        fn a_live_slab_never_enters_the_empty_pool() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            empty_test_slabs(0, 3);
            with_gc_roots([ptr::null_mut()], |roots| {
                // SAFETY: Valid static metadata with an instance that fits size class 0.
                let object = unsafe { jrt_alloc_object(&PLAIN_META) };
                roots.set(0, object);
                jrt_gc_collect();
                assert_eq!(with_gc(|s| (s.slabs.len(), s.empty_count)), (2, 1));
                empty_test_slabs(size_class_for(4096).expect("a slab class"), 1);
                jrt_gc_collect();
                // SAFETY: The rooted object survives both collections and the pool's reuse.
                assert_eq!(unsafe { (*object).class_meta }, &raw const PLAIN_META);
                assert_eq!(
                    JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
                    GC_HEADER_SIZE + PLAIN_META.instance_size as usize
                );
            });
            reset_runtime();
        }

        #[test]
        fn cushion_slabs_are_never_pooled_or_released_by_sweep() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            set_stress_interval(0);
            arm_cushion();
            // Native covers the smallest slots; Miri bounds the fully carved input.
            let class = if cfg!(miri) {
                size_class_for(1024).expect("a slab class")
            } else {
                0
            };
            with_gc(|s| {
                for _ in 0..2 {
                    let block = s.cushion.blocks.pop().unwrap();
                    let header = reserve::carve(s, block, class);
                    // SAFETY: Carve returned an owned first slot; all remaining slots are free.
                    unsafe { (*header).state = SLOT_FREE };
                }
            });
            for _ in 0..4 {
                jrt_gc_collect();
                assert_eq!(with_gc(|s| (s.slabs.len(), s.empty_count)), (2, 0));
            }
            reset_runtime();
        }
    }

    #[test]
    fn a_string_hash_in_steps_equals_the_hash_one_unit_at_a_time() {
        let units: Vec<u16> = (0..5000_u32)
            .map(|i| (i.wrapping_mul(40_503) >> 3) as u16)
            .collect();
        for length in (0..200).chain([4095, 4096, 4999, 5000]) {
            let text = &units[..length];
            let one_at_a_time = text
                .iter()
                .fold(0_i32, |h, &u| h.wrapping_mul(31).wrapping_add(i32::from(u)));
            assert_eq!(string_hash(text), one_at_a_time, "length {length}");
        }
    }

    #[test]
    #[should_panic(expected = "a string holds a wrong hash")]
    fn a_collection_under_stress_finds_a_wrong_stored_hash() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|state| state.exception_metas.string = &raw const TEST_STRING_META);
        let string = alloc_string_from_utf16(&[u16::from(b'a')]);
        // SAFETY: `string` is a live string of one unit.
        unsafe { (*string.cast::<JrtStringHeader>()).hash = 1 };
        set_stress_interval(1);
        with_gc(|state| audit_string_hashes(state));
    }

    #[test]
    fn mark_sweep_reclaims_unreachable_and_keeps_rooted_objects() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        static REF_OFFSETS: [u32; 1] = [8];
        static NODE_META: ClassMeta = ClassMeta {
            name_ptr: b"Node".as_ptr(),
            name_len: 4,
            instance_size: 16,
            flags: 0,
            elem_size: 0,
            ref_field_count: 1,
            ref_offsets: REF_OFFSETS.as_ptr(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 2,
            euler_out: 2,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        with_gc_roots([ptr::null_mut()], |roots| {
            // SAFETY: `NODE_META` is a valid static `ClassMeta` descriptor.
            let root = unsafe { jrt_alloc_object(&NODE_META) };
            roots.set(0, root);
            // SAFETY: `NODE_META` is a valid static `ClassMeta` descriptor.
            let child = unsafe { jrt_alloc_object(&NODE_META) };
            // SAFETY: `root` has 16 bytes with a reference field at offset 8 per `NODE_META`.
            unsafe {
                *((root as *mut u8).add(8) as *mut *mut JrtObjectHeader) = child;
            }

            for _ in 0..2000 {
                // SAFETY: `NODE_META` is a valid static `ClassMeta` descriptor.
                let _garbage = unsafe { jrt_alloc_object(&NODE_META) };
            }
            jrt_gc_collect();

            let live_bytes = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
            let collections = with_gc(|s| s.collections);
            assert!(collections >= 1);
            assert_eq!(live_bytes, 2 * (GC_HEADER_SIZE + 16));
        });
        jrt_gc_collect();
        let after_pop = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
        assert_eq!(after_pop, 0);
        reset_runtime();
    }

    #[test]
    fn slab_reuse_large_objects_and_reset() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        static SMALL_META: ClassMeta = ClassMeta {
            name_ptr: b"Small".as_ptr(),
            name_len: 5,
            instance_size: 16,
            flags: 0,
            elem_size: 0,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 3,
            euler_out: 3,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        static INT_ARR_META: ClassMeta = ClassMeta {
            name_ptr: b"[I".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 4,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 4,
            euler_out: 4,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // First wave allocates a slab; GC returns blocks to the free list; second wave reuses it.
        for _ in 0..500 {
            // SAFETY: `SMALL_META` is a valid static `ClassMeta`.
            let _obj = unsafe { jrt_alloc_object(&SMALL_META) };
        }
        let slabs_after_first = with_gc(|s| s.slabs.len());
        assert_eq!(slabs_after_first, 1);

        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);

        for _ in 0..500 {
            // SAFETY: `SMALL_META` is a valid static `ClassMeta`.
            let _obj = unsafe { jrt_alloc_object(&SMALL_META) };
        }
        assert_eq!(
            with_gc(|s| s.slabs.len()),
            slabs_after_first,
            "reclaimed slab blocks must be reused without allocating a new slab"
        );

        // Large array (> 4096 bytes) bypasses slabs and is freed directly on GC.
        // SAFETY: `INT_ARR_META` is a valid static array `ClassMeta`.
        let large = unsafe { jrt_alloc_array(&INT_ARR_META, 2048) };
        assert!(!large.is_null());
        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);

        // `reset_runtime` frees all slabs and clears pending exception state.
        reset_runtime();
        assert_eq!(with_gc(|s| s.slabs.len()), 0);
        assert!(get_pending_exception().is_null());
    }

    #[test]
    fn traces_ref_arrays_global_roots_pending_exception_and_all_size_classes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();

        static LEAF_META: ClassMeta = ClassMeta {
            name_ptr: b"Leaf".as_ptr(),
            name_len: 4,
            instance_size: 16,
            flags: 0,
            elem_size: 0,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 5,
            euler_out: 5,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        static REF_ARR_META: ClassMeta = ClassMeta {
            name_ptr: b"[LLeaf;".as_ptr(),
            name_len: 7,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY | CLASS_FLAG_REF_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 6,
            euler_out: 6,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        static BYTE_ARR_META: ClassMeta = ClassMeta {
            name_ptr: b"[B".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 1,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 7,
            euler_out: 7,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // Exercise every slab size class plus a large allocation (> 4096 bytes).
        for &len in &[0, 8, 24, 50, 80, 140, 200, 400, 900, 3500, 5000] {
            // SAFETY: `BYTE_ARR_META` is a valid static array `ClassMeta`.
            let arr = unsafe { jrt_alloc_array(&BYTE_ARR_META, len) };
            assert!(!arr.is_null());
        }

        // Root a reference array via a global root slot and verify its element survives GC.
        let global_slot = UnsafeCell::new(ptr::null_mut::<JrtObjectHeader>());
        // SAFETY: `global_slot` outlives the registration, which `reset_runtime` ends before the test
        // returns.
        unsafe { jrt_gc_register_global_root(global_slot.get()) };

        // SAFETY: Valid static `ClassMeta` descriptors.
        let ref_arr = unsafe { jrt_alloc_array(&REF_ARR_META, 2) };
        // SAFETY: `global_slot` is uniquely owned by this test and mutated through `UnsafeCell`.
        unsafe {
            *global_slot.get() = ref_arr;
        }
        // SAFETY: Valid static `ClassMeta` descriptor.
        let elem = unsafe { jrt_alloc_object(&LEAF_META) };
        // SAFETY: `ref_arr` holds 2 pointer elements starting at offset 16.
        unsafe {
            *((ref_arr as *mut u8).add(16) as *mut *mut JrtObjectHeader) = elem;
        }

        // Root a pending exception and confirm it survives GC without any other root.
        // SAFETY: Valid static `ClassMeta` descriptor.
        let exc = unsafe { jrt_alloc_object(&LEAF_META) };
        set_pending_exception(exc);

        jrt_gc_collect();

        // Both `ref_arr`, `elem`, and `exc` must still be readable and accounted for.
        // SAFETY: `ref_arr` is rooted in `global_slot` and `elem` is traced through `ref_arr`.
        unsafe {
            assert_eq!(*global_slot.get(), ref_arr);
            let stored = *((ref_arr as *const u8).add(16) as *const *mut JrtObjectHeader);
            assert_eq!(stored, elem);
            assert_eq!((*stored).class_meta, &raw const LEAF_META);
            assert_eq!((*get_pending_exception()).class_meta, &raw const LEAF_META);
        }

        let live = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
        assert!(live > 0);
        reset_runtime();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
    }

    static BYTE_ARRAY_META: ClassMeta = ClassMeta {
        name_ptr: b"[B".as_ptr(),
        name_len: 2,
        instance_size: 0,
        flags: CLASS_FLAG_ARRAY,
        elem_size: 1,
        ref_field_count: 0,
        ref_offsets: ptr::null(),
        super_meta: ptr::null(),
        vtable_len: 0,
        itable_len: 0,
        vtable: ptr::null(),
        itable: ptr::null(),
        euler_in: 12,
        euler_out: 12,
        component_meta: ptr::null(),
        elem_euler_in: 0,
        elem_euler_out: 0,
    };

    /// A stress sweep frees dead slots of every size class. Every free list stays a chain of
    /// whole slots in slabs of its class, and every dead slot in an active slab is listed and
    /// poisoned except for the link, so poisoning never overwrote a link and no freed payload
    /// escaped it.
    #[test]
    fn stress_sweep_keeps_free_lists_linked_and_freed_payloads_poisoned() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        // A nonzero interval turns poisoning on; this one never collects by itself.
        with_gc(|s| {
            s.stress_interval = Some(1 << 30);
        });
        // A byte array of each length fills one size class's slot exactly.
        let lengths: Vec<i32> = SIZE_CLASSES
            .iter()
            .map(|&class| i32::try_from(class - GC_HEADER_SIZE - ARRAY_PAYLOAD_OFFSET).unwrap())
            .collect();
        // Miri interprets every byte check, so it runs fewer rounds.
        const ROUNDS: usize = if cfg!(miri) { 4 } else { 40 };
        const LIVE_BYTE: u8 = 0x5A;

        with_gc_roots([ptr::null_mut(); NUM_SIZE_CLASSES], |roots| {
            let mut dead = Vec::new();
            let mut live = Vec::new();
            for round in 0..ROUNDS {
                for (i, &len) in lengths.iter().enumerate() {
                    // SAFETY: `BYTE_ARRAY_META` is a valid static array `ClassMeta`.
                    let arr = unsafe { jrt_alloc_array(&BYTE_ARRAY_META, len) };
                    assert!(arr.addr().is_multiple_of(GC_ALIGN));
                    // SAFETY: `arr` is a live array; its `class_meta` is the payload's first word.
                    assert_eq!(unsafe { (*arr).class_meta }, &raw const BYTE_ARRAY_META);
                    if round == ROUNDS / 2 {
                        roots.set(i, arr);
                        // SAFETY: `arr` holds `len` bytes from `ARRAY_PAYLOAD_OFFSET`.
                        unsafe {
                            let elems = (arr as *mut u8).add(ARRAY_PAYLOAD_OFFSET);
                            ptr::write_bytes(elems, LIVE_BYTE, len as usize);
                        }
                        live.push((arr, len as usize));
                    } else {
                        dead.push((arr, i));
                    }
                }
            }
            jrt_gc_collect();

            let slabs: Vec<(usize, usize)> = with_gc(|s| {
                s.slabs
                    .iter()
                    .map(|slab| (slab.base.addr(), slab.class()))
                    .collect()
            });
            let pooled = with_gc(|s| {
                let mut bases = Vec::new();
                let mut at = s.empty_slabs;
                while !at.is_null() {
                    bases.push(at.addr());
                    // SAFETY: Pool nodes are owned slabs, linked until reused or released.
                    at = unsafe { (*at).next };
                }
                bases
            });
            let all_slots: usize = with_gc(|s| s.slabs.iter().map(|slab| slab.carved).sum());
            let link = offset_of!(FreeSlot, next) - GC_HEADER_SIZE;
            // Miri hashes slowly, so the slots are sorted and searched.
            let mut free = Vec::new();
            for (class, list) in JRT_GC_ALLOC.free_lists.iter().enumerate() {
                let slot_size = SIZE_CLASSES[class];
                let mut at = list.load(Ordering::Relaxed);
                while !at.is_null() {
                    assert!(free.len() < all_slots, "free list {class} has a cycle");
                    let addr = at.addr();
                    let &(base, _) = slabs
                        .iter()
                        .find(|&&(base, c)| c == class && (base..base + SLAB_SIZE).contains(&addr))
                        .unwrap_or_else(|| {
                            panic!("free slot {at:p} is in no slab of class {class}")
                        });
                    assert_eq!((addr - base) % slot_size, 0, "free slot {at:p} is mid-slot");
                    // SAFETY: `at` is a whole slot of a live slab, checked above.
                    unsafe {
                        assert_eq!((*at).header.state, SLOT_FREE);
                        if (*at).header.size == SIZE_POISONED {
                            let payload = slice::from_raw_parts(
                                at.cast::<u8>().add(GC_HEADER_SIZE),
                                slot_size - GC_HEADER_SIZE,
                            );
                            for (i, &b) in payload.iter().enumerate() {
                                if !(link..link + size_of::<usize>()).contains(&i) {
                                    assert_eq!(b, GC_POISON_BYTE, "byte {i} of freed slot {at:p}");
                                }
                            }
                        }
                        free.push(addr);
                        at = (*at).next;
                    }
                }
            }

            free.sort_unstable();
            let listed = free.len();
            free.dedup();
            assert_eq!(free.len(), listed, "a slot is on a free list twice");
            let live_addrs: std::collections::HashSet<usize> =
                live.iter().map(|&(arr, _)| arr.addr()).collect();
            for &(arr, class) in &dead {
                let addr = arr.addr();
                if live_addrs.contains(&addr) {
                    continue;
                }
                let header_addr = addr - GC_HEADER_SIZE;
                if pooled
                    .iter()
                    .any(|&base| (base..base + SLAB_SIZE).contains(&header_addr))
                {
                    assert!(
                        free.binary_search(&header_addr).is_err(),
                        "a pooled slab remains on a free list"
                    );
                    continue;
                }
                // SAFETY: `arr` was a slab object, so its slot starts a header before it.
                let slot = unsafe { payload_to_header(arr) };
                assert!(
                    free.binary_search(&slot.addr()).is_ok(),
                    "dead object {addr:#x} was not freed"
                );
                // SAFETY: `slot` is on a free list, so it is a whole slot of a live slab.
                let size = unsafe { (*slot).size };
                assert_eq!(
                    size, SIZE_POISONED,
                    "dead object {addr:#x} of class {class} unpoisoned"
                );
            }
            for &(arr, len) in &live {
                // SAFETY: `arr` is rooted, so it survived with `len` bytes of elements.
                unsafe {
                    assert_eq!((*arr).class_meta, &raw const BYTE_ARRAY_META);
                    let elems =
                        slice::from_raw_parts((arr as *const u8).add(ARRAY_PAYLOAD_OFFSET), len);
                    assert!(elems.iter().all(|&b| b == LIVE_BYTE));
                }
            }
        });
        reset_runtime();
    }

    /// The header's kind byte tells a slab object from a large one, so nothing reads in front of
    /// a header to decide. Payloads of both are 8-aligned with `class_meta` first.
    #[test]
    fn headers_alone_tell_slab_and_large_objects_apart() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        assert_eq!(offset_of!(JrtObjectHeader, class_meta), 0);
        with_gc_roots([ptr::null_mut(); 4], |roots| {
            for i in 0..4 {
                let (meta, kind) = if i % 2 == 0 {
                    (&PLAIN_META, HEAP_KIND_SLAB)
                } else {
                    (&LARGE_META, HEAP_KIND_LARGE)
                };
                // SAFETY: Both metas are valid static `ClassMeta`s.
                let obj = unsafe { jrt_alloc_object(meta) };
                roots.set(i, obj);
                assert!(obj.addr().is_multiple_of(GC_ALIGN));
                let total = GC_HEADER_SIZE + align_gc_payload(meta.instance_size as usize);
                // SAFETY: `obj` is a live object with its header before it.
                unsafe {
                    assert_eq!((*obj).class_meta, meta as *const ClassMeta);
                    let hdr = payload_to_header(obj);
                    assert_eq!((*hdr).kind, kind);
                    if kind == HEAP_KIND_LARGE {
                        assert_eq!((*hdr).size, 0);
                        assert_eq!((*large_prefix(hdr)).size, LARGE_PREFIX_SIZE + total);
                    } else {
                        assert_eq!((*hdr).size as usize, total);
                    }
                }
            }
        });
        reset_runtime();
    }

    #[test]
    #[should_panic(expected = "is not a large object's")]
    fn large_prefix_refuses_a_slab_header() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
        let obj = unsafe { jrt_alloc_object(&PLAIN_META) };
        // SAFETY: `obj` is a live slab object; `large_prefix` panics before reading the prefix.
        unsafe { large_prefix(payload_to_header(obj)) };
    }

    /// In stress mode a reference kept past its object's death reads a poisoned `class_meta`, so
    /// dispatch through it faults instead of running with another object's data. The test runs
    /// itself again as a child process that makes generated dispatch's two loads, `class_meta`
    /// from the object and the vtable pointer from the class, and requires the child to die from
    /// a memory fault. On aarch64, Linux ignores a pointer's top byte, and the poison still faults
    /// because the bytes below it are poison too.
    #[test]
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "aarch64"),
        target_os = "linux",
        not(miri)
    ))]
    fn a_stale_reference_faults_on_dispatch_in_stress_mode() {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "BROLGA_RT_STALE_DISPATCH_CHILD";
        const NAME: &str = "gc::tests::a_stale_reference_faults_on_dispatch_in_stress_mode";

        if std::env::var_os(CHILD).is_some() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_runtime();
            with_gc(|s| {
                s.stress_interval = Some(1);
            });
            // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
            let stale = unsafe { jrt_alloc_object(&PLAIN_META) };
            jrt_gc_collect();
            // The loads are plain loads, as generated code makes them, with no alignment check.
            let meta: usize;
            let vtable: usize;
            // SAFETY: None; `stale` is swept. This child exists to show the second load faults.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                std::arch::asm!(
                    "mov {meta}, [{obj} + {meta_off}]",
                    "mov {vtable}, [{meta} + {vtable_off}]",
                    obj = in(reg) stale,
                    meta = out(reg) meta,
                    vtable = out(reg) vtable,
                    meta_off = const offset_of!(JrtObjectHeader, class_meta),
                    vtable_off = const offset_of!(ClassMeta, vtable),
                    options(nostack, readonly),
                );
            }
            // SAFETY: None; `stale` is swept. This child exists to show the second load faults.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                std::arch::asm!(
                    "ldr {meta}, [{obj}, #{meta_off}]",
                    "ldr {vtable}, [{meta}, #{vtable_off}]",
                    obj = in(reg) stale,
                    meta = out(reg) meta,
                    vtable = out(reg) vtable,
                    meta_off = const offset_of!(JrtObjectHeader, class_meta),
                    vtable_off = const offset_of!(ClassMeta, vtable),
                    options(nostack, readonly),
                );
            }
            let vtable = format!("{meta:#x} -> {vtable:#x}");
            eprintln!("dispatch through a stale reference did not fault: {vtable}");
            std::process::exit(0);
        }

        let out = std::process::Command::new(std::env::current_exe().expect("test binary path"))
            .args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .output()
            .expect("run the child");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("did not fault"), "{stderr}");
        // AddressSanitizer reports the fault and exits instead of dying from the signal.
        let faulted = matches!(out.status.signal(), Some(11 | 7))
            || stderr.contains("AddressSanitizer: SEGV");
        assert!(faulted, "child ended with {:?}: {stderr}", out.status);
    }

    #[test]
    fn stress_mode_collects_and_poisons_swept_slots() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(1);
        });

        static BOX_META: ClassMeta = ClassMeta {
            name_ptr: b"Box".as_ptr(),
            name_len: 3,
            instance_size: 24,
            flags: 0,
            elem_size: 0,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 8,
            euler_out: 8,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // Allocate an unrooted object, write non-zero field data, then force a sweep under
        // stress=1 so the swept block lands on the slab free list with poisoned bytes.
        // SAFETY: `BOX_META` is a valid static `ClassMeta`.
        let first = unsafe { jrt_alloc_object(&BOX_META) };
        // SAFETY: `first` has 24 bytes of payload per `BOX_META`.
        unsafe {
            *((first as *mut u8).add(8) as *mut i64) = 0x1122_3344_5566_7788;
        }
        // SAFETY: `BOX_META` is a valid static `ClassMeta`.
        let second = unsafe { jrt_alloc_object(&BOX_META) };
        // SAFETY: `second` has 24 bytes of payload per `BOX_META`.
        unsafe {
            *((second as *mut u8).add(8) as *mut i64) = 0x5566_7788_1122_3344;
        }
        jrt_gc_collect();

        let collections = with_gc(|s| s.collections);
        let class_idx = size_class_for(GC_HEADER_SIZE + 24).expect("fits in slab");
        let swept_head = JRT_GC_ALLOC.free_lists[class_idx].load(Ordering::Relaxed);
        assert!(collections >= 3);
        assert!(!swept_head.is_null());

        // Inspect the freshly swept slot at the head of the free list: every payload byte is
        // poisoned except the free-list link, which the sweep wrote after poisoning.
        // SAFETY: `swept_head` is an unallocated slab slot owned by `GcState`.
        unsafe {
            assert_eq!((*swept_head).header.state, SLOT_FREE);
            assert_eq!((*swept_head).header.size, SIZE_POISONED);
            let slot_size = SIZE_CLASSES[class_idx];
            let payload = header_to_payload(swept_head as *mut GcHeader) as *const u8;
            let bytes = slice::from_raw_parts(payload, slot_size - GC_HEADER_SIZE);
            let link = offset_of!(FreeSlot, next) - GC_HEADER_SIZE;
            for (i, &b) in bytes.iter().enumerate() {
                if !(link..link + size_of::<usize>()).contains(&i) {
                    assert_eq!(b, GC_POISON_BYTE, "payload byte {i} of a swept slot");
                }
            }
            assert_eq!(
                *(payload as *const u64),
                u64::from_ne_bytes([GC_POISON_BYTE; 8]),
                "a swept object's class_meta word stays poisoned"
            );
        }

        // Re-allocating from the poisoned free list must hand back a cleanly zeroed object.
        // SAFETY: `BOX_META` is a valid static `ClassMeta`.
        let reused = unsafe { jrt_alloc_object(&BOX_META) };
        // SAFETY: `reused` has 24 bytes of payload initialized with `class_meta` + zeroes.
        unsafe {
            assert_eq!((*reused).class_meta, &raw const BOX_META);
            assert_eq!(*((reused as *const u8).add(8) as *const i64), 0);
            assert_eq!(*((reused as *const u8).add(16) as *const i64), 0);
        }

        reset_runtime();
    }

    /// A copy is handed memory that nothing cleared. Every byte of its aligned payload is
    /// written: the header, the elements copied, the zeros after them and the padding.
    #[test]
    fn an_array_copy_writes_every_byte_of_its_payload() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();

        static BYTES_META: ClassMeta = ClassMeta {
            name_ptr: b"[B".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 1,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 9,
            euler_out: 9,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // Slab slots and large objects, with and without padding.
        const CASES: [(i32, i32, i32); 7] = [
            (0, 0, 0),
            (3, 0, 3),
            (3, 1, 13),
            (200, 7, 100),
            (200, 200, 5),
            (6000, 1, 5999),
            (100, 0, 9001),
        ];
        // With a collection at every allocation, and with none, where a free slot is taken
        // without the collector's state.
        for (interval, (source, from, length)) in
            [1, 0].into_iter().flat_map(|i| CASES.map(|case| (i, case)))
        {
            set_stress_interval(interval);
            let mut slots = [ptr::null_mut::<JrtObjectHeader>()];
            with_gc_roots(slots, |_| {
                // SAFETY: `BYTES_META` is a valid static array record.
                slots[0] = unsafe { jrt_alloc_array(&BYTES_META, source) };
                // SAFETY: The array has `source` elements.
                unsafe {
                    let elements = slots[0].cast::<u8>().add(ARRAY_PAYLOAD_OFFSET);
                    ptr::write_bytes(elements, 0x5A, source as usize);
                }
                // SAFETY: `from` is within the source, and the class is the source's own.
                let copy = unsafe { alloc_array_copy(&BYTES_META, slots[0], from, length) };
                let size = align_gc_payload(ARRAY_PAYLOAD_OFFSET + length as usize);
                // SAFETY: The copy's aligned payload is `size` bytes.
                let payload = unsafe { slice::from_raw_parts(copy.cast::<u8>(), size) };
                let copied = length.min(source - from) as usize;
                let elements = &payload[ARRAY_PAYLOAD_OFFSET..];
                assert!(elements[..copied].iter().all(|&b| b == 0x5A), "{length}");
                assert!(elements[copied..].iter().all(|&b| b == 0), "{length}");
                // SAFETY: As above.
                let header = unsafe { &*copy.cast::<JrtArrayHeader>() };
                assert_eq!(header.length, length);
                assert_eq!(header.class_meta, &raw const BYTES_META);
                assert_eq!(payload[12..ARRAY_PAYLOAD_OFFSET], [0; 4]);
            });
        }
        reset_runtime();
    }

    pub(super) static PLAIN_META: ClassMeta = ClassMeta {
        name_ptr: b"Plain".as_ptr(),
        name_len: 5,
        instance_size: 16,
        flags: 0,
        elem_size: 0,
        ref_field_count: 0,
        ref_offsets: ptr::null(),
        super_meta: ptr::null(),
        vtable_len: 0,
        itable_len: 0,
        vtable: ptr::null(),
        itable: ptr::null(),
        euler_in: 9,
        euler_out: 9,
        component_meta: ptr::null(),
        elem_euler_in: 0,
        elem_euler_out: 0,
    };

    /// An object above the slab limit whose size alone sets the threshold above its floor.
    static LARGE_META: ClassMeta = ClassMeta {
        name_ptr: b"Large".as_ptr(),
        name_len: 5,
        instance_size: 600 * 1024,
        ..PLAIN_META
    };

    #[test]
    fn runtime_fast_path_reuses_a_swept_slot_as_the_slow_path_would() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(0);
        });
        let payload_size = align_gc_payload(PLAIN_META.instance_size as usize);
        let total_size = GC_HEADER_SIZE + payload_size;
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta` descriptor.
        let first = unsafe { jrt_alloc_object(&PLAIN_META) };
        // SAFETY: `first` has `payload_size` bytes of payload after its `class_meta`.
        unsafe { ptr::write_bytes((first as *mut u8).add(8), 0xAB, payload_size - 8) };
        jrt_gc_collect();
        let slabs = with_gc(|s| s.slabs.len());
        assert!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed) > 0);

        // The swept slot heads its free list, so the fast path hands it out again.
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta` descriptor.
        let second = unsafe { jrt_alloc_object(&PLAIN_META) };
        assert_eq!(second, first);
        assert_eq!(with_gc(|s| s.slabs.len()), slabs);
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), total_size);
        // SAFETY: `second` is a live slab object with a `GcHeader` before it.
        unsafe {
            let hdr = payload_to_header(second);
            assert_eq!((*hdr).size as usize, total_size);
            assert_eq!((*hdr).state, SLOT_UNMARKED);
            assert_eq!((*hdr).kind, HEAP_KIND_SLAB);
            assert_eq!((*second).class_meta, &raw const PLAIN_META);
            let payload =
                std::slice::from_raw_parts((second as *const u8).add(8), payload_size - 8);
            assert!(payload.iter().all(|&b| b == 0));
        }
        reset_runtime();
    }

    /// An identity hash stays with its object through collections, and a slot handed to a new
    /// object starts without one.
    #[test]
    fn an_identity_hash_lasts_as_long_as_its_object() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        set_stress_interval(0);
        // SAFETY: A null receiver is allowed.
        assert_eq!(unsafe { identity_hash(ptr::null()) }, 0);
        with_gc_roots([ptr::null_mut(); 2], |roots| {
            // SAFETY: Both are valid static `ClassMeta` descriptors, and each object is rooted
            // before the next allocation.
            let objects = unsafe {
                let small = jrt_alloc_object(&PLAIN_META);
                roots.set(0, small);
                let large = jrt_alloc_object(&LARGE_META);
                roots.set(1, large);
                [small, large]
            };
            // SAFETY: Both objects are rooted.
            let hashes = objects.map(|obj| unsafe { identity_hash(obj) });
            assert!(hashes.iter().all(|&hash| hash > 0));
            assert_ne!(hashes[0], hashes[1]);
            jrt_gc_collect();
            jrt_gc_collect();
            // SAFETY: Both objects are rooted.
            assert_eq!(objects.map(|obj| unsafe { identity_hash(obj) }), hashes);
        });
        jrt_gc_collect();

        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`, and `first` is hashed before
        // anything can collect it.
        let (first, first_hash) = unsafe {
            let first = jrt_alloc_object(&PLAIN_META);
            (first, identity_hash(first))
        };
        jrt_gc_collect();
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
        let second = unsafe { jrt_alloc_object(&PLAIN_META) };
        assert_eq!(second, first);
        // SAFETY: `second` is live, so its header precedes it.
        assert_eq!(unsafe { (*payload_to_header(second)).word }, 0);
        // SAFETY: `second` is live.
        assert_ne!(unsafe { identity_hash(second) }, first_hash);
        reset_runtime();
    }

    /// A dead object that still holds a lock means a lock outlived its object's last root.
    #[test]
    #[should_panic(expected = "the collector swept an object that holds a lock")]
    fn the_sweep_refuses_a_dead_object_that_holds_a_lock() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        set_stress_interval(0);
        // SAFETY: PLAIN_META is static, and the object is live until the collection.
        unsafe {
            let obj = jrt_alloc_object(&PLAIN_META);
            (*payload_to_header(obj)).word =
                crate::sched::LockWord::Thin { owner: 0, count: 1 }.encode();
        }
        collect_now();
    }

    #[test]
    fn identity_hashes_have_30_bits_skip_zero_and_wrap_to_one() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        set_stress_interval(0);
        // SAFETY: PLAIN_META is static. No collection occurs during three small allocations.
        unsafe {
            let first = jrt_alloc_object(&PLAIN_META);
            assert_eq!(identity_hash(first), 1);
            LAST_IDENTITY_HASH.store(IDENTITY_HASH_MAX - 1, Ordering::Relaxed);
            let last = jrt_alloc_object(&PLAIN_META);
            assert_eq!(identity_hash(last), (1 << 30) - 1);
            assert_eq!(identity_hash(ptr::null()), 0);
            assert_eq!(identity_hash(first), 1);
            let wrapped = jrt_alloc_object(&PLAIN_META);
            assert_ne!(wrapped, first);
            assert_eq!(identity_hash(wrapped), 1);
            assert_eq!(identity_hash(last), (1 << 30) - 1);
            assert_eq!((*payload_to_header(last)).word, u32::MAX);
            assert_eq!(identity_hash(first), 1);
            assert_eq!(next_identity_hash(), 2);
        }
        reset_runtime();
    }

    /// Neither a hash nor its low bits come from the address: moving every object by some slots
    /// leaves the sequence of hashes as it was.
    #[test]
    fn identity_hashes_do_not_depend_on_addresses() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hashed_after = |padding: usize| {
            reset_runtime();
            set_stress_interval(0);
            for _ in 0..padding {
                // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
                unsafe { jrt_alloc_object(&PLAIN_META) };
            }
            for expected in 1..=64 {
                // SAFETY: PLAIN_META is static and nothing collects before hashing.
                let hash = unsafe {
                    let obj = jrt_alloc_object(&PLAIN_META);
                    crate::jrt_object_hash_code(obj)
                };
                assert_eq!(hash, expected);
            }
        };
        hashed_after(0);
        hashed_after(7);
        reset_runtime();
    }

    /// From now on the system allocator refuses any memory beyond what this thread's heap holds.
    pub(super) fn refuse_new_system_memory() {
        let (_, held) = TEST_SYSTEM_GRANT.get();
        TEST_SYSTEM_GRANT.set((held, held));
    }

    fn system_bytes_held() -> usize {
        TEST_SYSTEM_GRANT.get().1
    }

    fn alloc_or_null(meta: &ClassMeta) -> *mut JrtObjectHeader {
        let size = meta.instance_size as usize;
        with_gc(|s| alloc_raw(s, size, current_frame_pointer()))
    }

    fn collections() -> usize {
        with_gc(|s| s.collections)
    }

    #[test]
    fn refused_slab_refill_collects_and_reuses_freed_slots() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        // Miri still fills all region positions. Larger slots bound its borrow-tracking cost;
        // the native test and the all-class step tests cover the minimum slot size.
        let payload = if cfg!(miri) {
            1024 - GC_HEADER_SIZE
        } else {
            PLAIN_META.instance_size as usize
        };
        let allocate = || with_gc(|s| alloc_raw(s, payload, current_frame_pointer()));
        let total = GC_HEADER_SIZE + align_gc_payload(payload);
        let class = size_class_for(total).expect("fits in a slab");
        with_gc(|s| {
            s.gc_threshold = usize::MAX;
        });
        for _ in 0..SLABS_PER_REGION * (SLAB_SIZE / SIZE_CLASSES[class]) {
            assert!(!allocate().is_null());
        }
        assert!(
            JRT_GC_ALLOC.free_lists[class]
                .load(Ordering::Relaxed)
                .is_null()
        );
        assert_eq!(with_gc(|s| s.slabs.len()), SLABS_PER_REGION);
        refuse_new_system_memory();

        let before = collections();
        assert!(!allocate().is_null());
        assert_eq!(collections(), before + 1);
        assert_eq!(
            with_gc(|s| (s.slabs.len(), s.empty_count)),
            (1, SLABS_PER_REGION - 1)
        );
        reset_runtime();
    }

    #[test]
    fn refused_large_object_collects_and_reuses_freed_memory() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        assert!(!alloc_or_null(&LARGE_META).is_null());
        refuse_new_system_memory();

        let before = collections();
        assert!(!alloc_or_null(&LARGE_META).is_null());
        assert_eq!(collections(), before + 1);
        reset_runtime();
    }

    /// The maximum heap is checked against the bytes a large object adds to `bytes_live`, its
    /// prefix included, so a large allocation never leaves the heap over the maximum.
    #[test]
    fn large_object_limit_check_counts_the_prefix() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        let total = GC_HEADER_SIZE + align_gc_payload(LARGE_META.instance_size as usize);
        assert!(
            size_class_for(total).is_none(),
            "LARGE_META must be a large object"
        );

        // Header and payload alone fit exactly; the whole block does not.
        set_heap_max(total);
        assert!(alloc_or_null(&LARGE_META).is_null());
        assert!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed) <= total);

        set_heap_max(LARGE_PREFIX_SIZE + total);
        assert!(!alloc_or_null(&LARGE_META).is_null());
        assert_eq!(
            JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
            LARGE_PREFIX_SIZE + total
        );
        reset_runtime();
    }

    #[test]
    fn heap_memory_stays_ordered_and_follows_allocation() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        let ordered = || {
            let m = heap_memory();
            assert!(m.free <= m.total && m.total <= m.max, "{m:?}");
            m
        };
        // With no maximum, the machine's memory bounds the heap.
        assert_eq!(ordered().max, physical_memory());
        assert!(physical_memory() > INITIAL_GC_THRESHOLD);
        let before = ordered().total;
        with_gc(|s| s.gc_threshold = usize::MAX);
        assert_eq!(ordered().total, before);
        with_gc(|s| s.gc_threshold = INITIAL_GC_THRESHOLD);

        let empty = ordered();
        assert_eq!(empty.free, empty.total);
        assert!(!alloc_or_null(&PLAIN_META).is_null());
        let after = ordered();
        let used = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
        assert!(used > 0);
        assert!(after.total - after.free >= used);

        // A maximum below the first collection threshold bounds the total too.
        set_heap_max(INITIAL_GC_THRESHOLD / 2);
        assert_eq!(ordered().total, INITIAL_GC_THRESHOLD / 2);

        reset_runtime();
        set_stress_interval(0);
        arm_cushion();
        let backing = with_gc(|s| s.backing_bytes());
        set_heap_max(backing + with_gc(|s| heap_limit::table_bytes(s)));
        in_reserve(|| assert!(!alloc_or_null(&PLAIN_META).is_null()));
        assert_eq!(with_gc(|s| s.backing_bytes()), backing);
        let after = ordered();
        assert_eq!(
            after.total,
            backing + with_gc(|s| heap_limit::table_bytes(s))
        );
        assert!(
            after.total < after.max,
            "pressure returned spare descriptor capacity"
        );
        reset_runtime();
    }

    fn cushion_blocks() -> usize {
        with_gc(|s| s.cushion.blocks.len())
    }

    #[test]
    fn refused_allocation_fails_after_one_collection_and_keeps_the_cushion() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        arm_cushion();
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS);
        refuse_new_system_memory();

        let before = collections();
        assert!(alloc_or_null(&PLAIN_META).is_null());
        assert!(alloc_or_null(&LARGE_META).is_null());
        assert_eq!(collections(), before + 2);
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS);
        reset_runtime();
    }

    /// A collection that gets nothing from the allocator still keeps every reachable object.
    /// The mark stack starts empty, so every push is refused and the rescan does all the
    /// tracing. The list's head is allocated last, so each node's successor lies at a lower
    /// address than the node, and a pass in address order marks one new node: the most passes
    /// the bound allows.
    #[test]
    fn a_collection_the_allocator_refuses_keeps_every_reachable_object() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        static NEXT_OFFSET: [u32; 1] = [8];
        static LIST_META: ClassMeta = ClassMeta {
            name_ptr: b"List".as_ptr(),
            name_len: 4,
            instance_size: 16,
            flags: 0,
            elem_size: 0,
            ref_field_count: 1,
            ref_offsets: NEXT_OFFSET.as_ptr(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 2,
            euler_out: 2,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        let count = if cfg!(miri) { 12 } else { 300 };
        let head = UnsafeCell::new(ptr::null_mut::<JrtObjectHeader>());
        // SAFETY: `head` outlives the registration, which `reset_runtime` ends before the test
        // returns.
        unsafe { jrt_gc_register_global_root(head.get()) };
        let mut nodes = Vec::new();
        for _ in 0..count {
            // SAFETY: `LIST_META` is a valid record whose one reference field is at offset 8.
            unsafe {
                let node = jrt_alloc_object(&LIST_META);
                *((node as *mut u8).add(8) as *mut *mut JrtObjectHeader) = *head.get();
                *head.get() = node;
                nodes.push(node);
            }
        }
        let garbage: Vec<_> = (0..8).map(|_| alloc_or_null(&PLAIN_META)).collect();
        assert_eq!(with_gc(|s| s.mark_stack.capacity()), 0);

        crate::rust_heap::refusing(jrt_gc_collect);

        assert_eq!(with_gc(|s| s.mark_stack.capacity()), 0);
        // SAFETY: Every pointer is a payload the heap handed out.
        let state = |obj| unsafe { (*payload_to_header(obj)).state };
        assert!(nodes.iter().all(|&n| state(n) == SLOT_UNMARKED));
        assert!(garbage.iter().all(|&g| state(g) == SLOT_FREE));
        reset_runtime();
    }

    /// A reserve scope can use a granted region position without asking the system allocator
    /// or spending a cushion block.
    #[test]
    fn a_reserve_uses_unused_region_positions_without_the_allocator() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        static MEDIUM_META: ClassMeta = ClassMeta {
            name_ptr: b"Medium".as_ptr(),
            name_len: 6,
            instance_size: 256,
            flags: 0,
            elem_size: 0,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 3,
            euler_out: 3,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        arm_cushion();
        assert!(!alloc_or_null(&PLAIN_META).is_null());
        let free = with_gc(|s| s.slabs.capacity() - s.slabs.len());
        assert!(free >= CUSHION_BLOCKS, "{free}");

        refuse_new_system_memory();
        let obj = crate::rust_heap::refusing(|| in_reserve(|| alloc_or_null(&MEDIUM_META)));
        assert!(!obj.is_null());
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS);
        reset_runtime();
    }

    #[test]
    fn reserve_scope_collects_then_draws_on_the_cushion() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        arm_cushion();
        refuse_new_system_memory();
        let held = system_bytes_held();

        // A slab size class takes a block as its slab, without the system allocator.
        let before = collections();
        let slabs = with_gc(|s| s.slabs.len());
        assert!(!in_reserve(|| alloc_or_null(&PLAIN_META)).is_null());
        assert_eq!(collections(), before + 1);
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS - 1);
        assert_eq!(with_gc(|s| s.slabs.len()), slabs + 1);
        assert_eq!(system_bytes_held(), held);

        // A large object gives blocks back to the system allocator until it fits.
        assert!(!in_reserve(|| alloc_or_null(&LARGE_META)).is_null());
        let given_back = LARGE_META.instance_size as usize / SLAB_SIZE + 1;
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS - 1 - given_back);

        reset_runtime();
    }

    #[test]
    fn the_cushion_serves_every_size_class_and_a_full_trace() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        arm_cushion();
        let full = with_gc(|s| s.backing_bytes() + heap_limit::table_bytes(s));
        set_heap_max(full);
        refuse_new_system_memory();
        let place = |total: usize| {
            let payload = total - GC_HEADER_SIZE;
            let object = in_reserve(|| with_gc(|s| alloc_raw(s, payload, current_frame_pointer())));
            assert!(!object.is_null());
            // SAFETY: The fresh object has room for its class word.
            unsafe { (*object).class_meta = &raw const PLAIN_META };
        };
        // Full carving of the smallest classes is expensive under Stacked Borrows.
        let classes = SIZE_CLASSES
            .into_iter()
            .filter(|&size| !cfg!(miri) || size >= 1024);
        let mut used = 0;
        for size in classes {
            place(size);
            used += 1;
        }
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS - used);
        // The array of a trace of 1,024 frames is the largest object of an error.
        place(8 * 1024 + 48);
        reset_runtime();
    }

    /// Generated code holds indices into the table, so a changed table needs another name.
    #[test]
    fn the_symbol_belongs_to_the_slot_sizes() {
        assert_eq!(GC_ALLOC_SYMBOL, "JRT_GC_ALLOC_V5");
        assert_eq!(
            SIZE_CLASSES,
            [
                24, 32, 40, 48, 56, 64, 80, 96, 128, 136, 192, 256, 272, 512, 520, 1024, 2048, 4096
            ]
        );
    }

    #[test]
    fn the_cushion_returns_every_byte_it_mapped() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        let held = system_bytes_held();
        arm_cushion();
        assert_eq!(system_bytes_held(), held + CUSHION_BLOCKS * SLAB_SIZE);
        refuse_new_system_memory();

        // One block becomes a slab, and a large object unmaps others.
        assert!(!in_reserve(|| alloc_or_null(&PLAIN_META)).is_null());
        assert!(!in_reserve(|| alloc_or_null(&LARGE_META)).is_null());
        reset_runtime();
        assert_eq!(system_bytes_held(), held);
    }

    // macOS has no `MAP_FIXED_NOREPLACE`, which this test maps into the hole with.
    #[cfg(target_os = "linux")]
    #[test]
    #[cfg_attr(miri, ignore = "Miri never unmaps a given-back block")]
    fn the_cushion_leaves_alone_what_is_mapped_where_it_gave_a_block_back() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        arm_cushion();

        // Another thread of the test process can map into a hole before this test does, so a
        // taken hole moves on to the next block. The drop must leave every given-back block alone.
        let (hole, mapped) = loop {
            let hole = with_gc(|s| {
                let block = s
                    .cushion
                    .blocks
                    .pop()
                    .expect("every given-back block was taken");
                s.cushion.give_back(block);
                block
            });
            // macOS has no flag for this. It takes the address as a wish, and maps elsewhere when
            // something is there.
            #[cfg(target_os = "linux")]
            let only_there = libc::MAP_FIXED_NOREPLACE;
            #[cfg(not(target_os = "linux"))]
            let only_there = 0;
            // SAFETY: Maps fresh memory where the block was, or elsewhere, and replaces nothing.
            let mapped = unsafe {
                libc::mmap(
                    hole.cast(),
                    SLAB_SIZE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | only_there,
                    -1,
                    0,
                )
            };
            if mapped == hole.cast() {
                break (hole, mapped);
            }
            if cfg!(not(target_os = "linux")) && mapped != libc::MAP_FAILED {
                // SAFETY: Unmaps the mapping just made, which nothing refers to.
                assert_eq!(unsafe { libc::munmap(mapped, SLAB_SIZE) }, 0);
                continue;
            }
            assert_eq!(
                crate::platform::last_errno(),
                libc::EEXIST,
                "only a mapping already in the hole stops this one"
            );
        };
        reset_runtime();
        // SAFETY: `hole` is the start of the mapping just made, which the drop must not touch.
        unsafe {
            hole.write_volatile(7);
            assert_eq!(hole.read_volatile(), 7);
            assert_eq!(libc::munmap(mapped, SLAB_SIZE), 0);
        }
    }

    #[test]
    fn the_cushion_takes_as_many_blocks_as_the_system_maps() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        let held = system_bytes_held();
        TEST_SYSTEM_GRANT.set((held + 3 * SLAB_SIZE + SLAB_SIZE / 2, held));
        arm_cushion();
        assert_eq!(cushion_blocks(), 3);
        reset_runtime();
        assert_eq!(system_bytes_held(), held);
    }

    #[test]
    fn mark_worklist_shrinks_to_what_the_last_collection_used() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        static WIDE_META: ClassMeta = ClassMeta {
            name_ptr: b"[LPlain;".as_ptr(),
            name_len: 8,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY | CLASS_FLAG_REF_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 10,
            euler_out: 10,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        let capacity = || with_gc(|s| s.mark_stack.capacity());

        // An array of distinct objects puts every element on the worklist at once. Just past
        // what a collection keeps, so the test stays quick under Miri.
        let len = 2 * MARK_STACK_KEPT + 1;
        let root = UnsafeCell::new(ptr::null_mut::<JrtObjectHeader>());
        // SAFETY: `root` outlives the registration, which `reset_runtime` ends before the test
        // returns.
        unsafe { jrt_gc_register_global_root(root.get()) };
        // SAFETY: `WIDE_META` is a valid reference array meta; `root` is owned by this test.
        unsafe {
            *root.get() = jrt_alloc_array(&WIDE_META, len as i32);
            for i in 0..len {
                let elem = jrt_alloc_object(&PLAIN_META);
                let elems = (*root.get() as *mut u8).add(ARRAY_PAYLOAD_OFFSET);
                *(elems as *mut *mut JrtObjectHeader).add(i) = elem;
            }
        }
        jrt_gc_collect();
        assert!(capacity() >= len, "{}", capacity());
        assert!(capacity() > 2 * MARK_STACK_KEPT);

        // SAFETY: As above.
        unsafe { *root.get() = ptr::null_mut() };
        jrt_gc_collect();
        assert!(capacity() <= 2 * MARK_STACK_KEPT, "{}", capacity());

        reset_runtime();
    }

    #[test]
    fn cushion_is_empty_until_the_limits_are_armed() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        jrt_gc_collect();
        assert_eq!(cushion_blocks(), 0);
        reset_runtime();
    }

    #[test]
    fn threshold_follows_the_peak_live_size() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(0);
        });
        // A large object counts its whole block, prefix included.
        let large_total = LARGE_PREFIX_SIZE
            + GC_HEADER_SIZE
            + align_gc_payload(LARGE_META.instance_size as usize);
        with_gc_roots([ptr::null_mut()], |roots| {
            // SAFETY: `LARGE_META` is a valid static `ClassMeta` descriptor.
            roots.set(0, unsafe { jrt_alloc_object(&LARGE_META) });
            jrt_gc_collect();
            assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), large_total);
            roots.set(0, ptr::null_mut());
        });
        let peak_threshold = 2 * large_total;
        assert!(peak_threshold > INITIAL_GC_THRESHOLD);
        assert_eq!(with_gc(|s| s.gc_threshold), peak_threshold);

        // The live set drops to nothing, and the threshold stays at twice the peak.
        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        assert_eq!(with_gc(|s| s.gc_threshold), peak_threshold);
        assert_eq!(
            JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed),
            peak_threshold
        );

        // `reset_runtime` forgets the peak.
        reset_runtime();
        assert_eq!(with_gc(|s| s.gc_threshold), INITIAL_GC_THRESHOLD);
    }

    #[test]
    fn slab_sweep_frees_interleaved_slots_and_reuses_them_in_address_order() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        // Collect only when asked, so the dropped objects stay allocated until the sweep below.
        with_gc(|s| {
            s.stress_interval = Some(0);
        });

        const COUNT: usize = 64;
        let slot_bytes = GC_HEADER_SIZE + 16;

        // Keep every even-numbered object and drop every odd-numbered one.
        with_gc_roots([ptr::null_mut(); COUNT / 2], |roots| {
            let mut dropped = Vec::with_capacity(COUNT / 2);
            for i in 0..COUNT {
                // SAFETY: `PLAIN_META` is a valid static `ClassMeta` descriptor.
                let obj = unsafe { jrt_alloc_object(&PLAIN_META) };
                if i % 2 == 0 {
                    roots.set(i / 2, obj);
                } else {
                    dropped.push(obj);
                }
            }
            assert!(
                dropped.is_sorted(),
                "a fresh slab hands out ascending slots"
            );

            jrt_gc_collect();
            assert_eq!(
                JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
                (COUNT / 2) * slot_bytes
            );

            // The freed slots come back lowest address first, before any untouched slot.
            for &expected in &dropped {
                // SAFETY: `PLAIN_META` is a valid static `ClassMeta` descriptor.
                let reused = unsafe { jrt_alloc_object(&PLAIN_META) };
                assert_eq!(reused, expected);
            }
            assert_eq!(with_gc(|s| s.slabs.len()), 1);
        });

        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        reset_runtime();
    }

    #[test]
    fn large_objects_are_swept_from_their_own_list() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        static LONG_ARR_META: ClassMeta = ClassMeta {
            name_ptr: b"[J".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 10,
            euler_out: 10,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        const LEN: i32 = 1000;
        let large_bytes =
            LARGE_PREFIX_SIZE + GC_HEADER_SIZE + ARRAY_PAYLOAD_OFFSET + 8 * LEN as usize;

        with_gc_roots([ptr::null_mut()], |roots| {
            // The kept array sits between two dropped ones on the large-object list.
            // SAFETY: `LONG_ARR_META` is a valid static array `ClassMeta`.
            let _first = unsafe { jrt_alloc_array(&LONG_ARR_META, LEN) };
            // SAFETY: `LONG_ARR_META` is a valid static array `ClassMeta`.
            let kept = unsafe { jrt_alloc_array(&LONG_ARR_META, LEN) };
            roots.set(0, kept);
            // SAFETY: `kept` holds `LEN` longs starting at `ARRAY_PAYLOAD_OFFSET`.
            let last_elem = unsafe {
                (kept as *mut u8).add(ARRAY_PAYLOAD_OFFSET + 8 * (LEN as usize - 1)) as *mut i64
            };
            // SAFETY: `last_elem` points at the final element of `kept`.
            unsafe { *last_elem = 0x0123_4567_89AB_CDEF };
            // SAFETY: `LONG_ARR_META` is a valid static array `ClassMeta`.
            let _third = unsafe { jrt_alloc_array(&LONG_ARR_META, LEN) };
            assert_eq!(with_gc(|s| s.slabs.len()), 0, "large objects bypass slabs");

            jrt_gc_collect();
            assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), large_bytes);
            // SAFETY: `kept` is rooted, so it survived the collection.
            unsafe {
                assert_eq!((*kept).class_meta, &raw const LONG_ARR_META);
                assert_eq!(*last_elem, 0x0123_4567_89AB_CDEF);
            }
        });

        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        assert!(with_gc(|s| s.large_head.is_null()));
        reset_runtime();
    }

    #[test]
    fn exported_fast_alloc_state_layout_reset_and_stress_gating() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();

        // Verify ABI layout assumptions relied on by generated fast-path code.
        assert_eq!(std::mem::size_of::<GcHeader>(), GC_HEADER_SIZE);
        assert_eq!(
            std::mem::size_of::<AtomicPtr<GcHeader>>(),
            std::mem::size_of::<*mut GcHeader>()
        );
        assert_eq!(
            std::mem::size_of::<AtomicUsize>(),
            std::mem::size_of::<usize>()
        );
        assert_eq!(GC_HEADER_SIZE, 8);
        assert_eq!(std::mem::offset_of!(GcHeader, state), 0);
        assert_eq!(std::mem::offset_of!(FreeSlot, next), 16);
        // The one-word header generated code stores is the struct the runtime reads.
        let word = slab_header_word(48);
        // SAFETY: `GcHeader` is one 8-byte word of plain integers, valid for any bit pattern.
        let hdr: GcHeader = unsafe { std::mem::transmute(word) };
        assert_eq!(
            (hdr.state, hdr.kind, hdr.size, hdr.word),
            (SLOT_UNMARKED, HEAP_KIND_SLAB, 48, 0)
        );
        assert_eq!(std::mem::offset_of!(GcFastAllocState, free_lists), 0);
        assert_eq!(
            std::mem::offset_of!(GcFastAllocState, bytes_live),
            NUM_SIZE_CLASSES * std::mem::size_of::<*mut GcHeader>()
        );
        assert_eq!(
            std::mem::offset_of!(GcFastAllocState, fast_threshold),
            (NUM_SIZE_CLASSES + 1) * std::mem::size_of::<*mut GcHeader>()
        );

        // After reset (and before any allocation initializes `stress_interval`), all free lists
        // are empty and `fast_threshold` is 0 so no inline fast-path allocation can bypass init.
        for slot in &JRT_GC_ALLOC.free_lists {
            assert!(slot.load(Ordering::Relaxed).is_null());
        }
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);

        // Calling `jrt_gc_collect()` before `stress_interval` is set must keep `fast_threshold` 0.
        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);

        // Under stress mode, `fast_threshold` stays 0 even after slabs populate free lists.
        with_gc(|s| {
            s.stress_interval = Some(1);
        });
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
        let _stressed = unsafe { jrt_alloc_object(&PLAIN_META) };
        let class_idx = size_class_for(GC_HEADER_SIZE + 16).expect("fits in slab");
        assert!(
            !JRT_GC_ALLOC.free_lists[class_idx]
                .load(Ordering::Relaxed)
                .is_null()
        );
        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);

        // After `reset_runtime()`, normal mode (`stress_interval = Some(0)`) publishes the GC
        // threshold on the first allocation and clears everything again on reset.
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(0);
        });
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
        let _first = unsafe { jrt_alloc_object(&PLAIN_META) };
        assert_eq!(
            JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed),
            INITIAL_GC_THRESHOLD
        );
        assert!(
            !JRT_GC_ALLOC.free_lists[class_idx]
                .load(Ordering::Relaxed)
                .is_null()
        );

        reset_runtime();
        for slot in &JRT_GC_ALLOC.free_lists {
            assert!(slot.load(Ordering::Relaxed).is_null());
        }
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn inline_fast_path_protocol_matches_sweep_and_accounting() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(0);
        });

        let payload_size = align_gc_payload(PLAIN_META.instance_size as usize);
        let total_size = GC_HEADER_SIZE + payload_size;
        let class_idx = size_class_for(total_size).expect("fits in slab");

        // Prime the slab via the runtime slow path (same as first allocation in generated code).
        // SAFETY: `PLAIN_META` is a valid static `ClassMeta`.
        let _primed = unsafe { jrt_alloc_object(&PLAIN_META) };
        assert_eq!(
            JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed),
            INITIAL_GC_THRESHOLD
        );

        // Execute the exact inline fast-path pop protocol directly against `JRT_GC_ALLOC`.
        with_gc_roots([ptr::null_mut()], |roots| {
            let live_before = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
            let new_live = live_before + total_size;
            assert!(new_live <= JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed));

            let slot = JRT_GC_ALLOC.free_lists[class_idx].load(Ordering::Relaxed);
            assert!(!slot.is_null());
            // SAFETY: `slot` is a valid unallocated slab slot on `JRT_GC_ALLOC.free_lists[class_idx]`.
            let obj = unsafe {
                let next = (*slot).next;
                JRT_GC_ALLOC.free_lists[class_idx].store(next, Ordering::Relaxed);
                JRT_GC_ALLOC.bytes_live.store(new_live, Ordering::Relaxed);
                let hdr = slot as *mut GcHeader;
                hdr.cast::<u64>().write(slab_header_word(total_size));
                let payload = header_to_payload(hdr);
                ptr::write_bytes(payload as *mut u8, 0, payload_size);
                (*payload).class_meta = &raw const PLAIN_META;
                payload
            };
            roots.set(0, obj);
            assert_eq!(
                JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
                2 * total_size
            );

            // GC must keep the rooted fast-path object, sweep the unrooted slow-path object,
            // and report exact live bytes.
            jrt_gc_collect();
            assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), total_size);
            // SAFETY: `obj` is rooted and survived collection.
            unsafe {
                assert_eq!((*obj).class_meta, &raw const PLAIN_META);
                assert_eq!(*((obj as *const u8).add(8) as *const i64), 0);
            }
        });

        jrt_gc_collect();
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        reset_runtime();
    }

    #[test]
    fn size_class_table_matches_size_class_for_every_aligned_size() {
        assert_eq!(
            JRT_SIZE_CLASS_TABLE.len(),
            INLINE_ARRAY_MAX_TOTAL_SIZE / GC_ALIGN + 1
        );
        for total_size in (0..=INLINE_ARRAY_MAX_TOTAL_SIZE).step_by(GC_ALIGN) {
            let expected = size_class_for(total_size).expect("within inline array bound");
            let actual = usize::from(JRT_SIZE_CLASS_TABLE[total_size / GC_ALIGN]);
            assert_eq!(actual, expected, "mismatch at total_size={total_size}");
            assert!(SIZE_CLASSES[actual] >= total_size);
            if actual > 0 {
                assert!(SIZE_CLASSES[actual - 1] < total_size);
            }
        }
    }

    #[test]
    fn thread_exit_frees_slabs_and_large_objects() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();

        static WORKER: HeapCounts = HeapCounts::new();

        static BIG_SLAB_META: ClassMeta = ClassMeta {
            name_ptr: b"[B".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 1,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 11,
            euler_out: 11,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // Run on a dedicated thread that exits without calling `reset_runtime()`.
        // Filling slab 1 completely (16 slots of 4096 B) and
        // spilling into slab 2 leaves slab 1 unreachable from `JRT_GC_ALLOC.free_lists`; the large
        // array is only linked from `GcState::large_head`.
        let (worker_bytes_live, worker_fast_threshold, worker_exc_addr) =
            std::thread::spawn(move || {
                with_gc(|s| {
                    s.counts = &WORKER;
                    s.stress_interval = Some(0);
                    s.process_heap = cfg!(jrt_asan);
                });
                let slots_per_slab = SLAB_SIZE / SIZE_CLASSES[NUM_SIZE_CLASSES - 1];
                for _ in 0..=slots_per_slab {
                    // SAFETY: `BIG_SLAB_META` is a valid static array `ClassMeta`.
                    let arr = unsafe { jrt_alloc_array(&BIG_SLAB_META, 4000) };
                    assert!(!arr.is_null());
                }
                // SAFETY: `BIG_SLAB_META` is a valid static array `ClassMeta`.
                let large = unsafe { jrt_alloc_array(&BIG_SLAB_META, 5000) };
                assert!(!large.is_null());
                set_pending_exception(large);
                assert_eq!(with_gc(|s| s.slabs.len()), 2);
                assert!(!with_gc(|s| s.large_head.is_null()));
                assert_eq!(WORKER.slabs_allocated.load(Ordering::Relaxed), 2);
                assert_eq!(WORKER.slabs_freed.load(Ordering::Relaxed), 0);
                assert_eq!(WORKER.large_allocated.load(Ordering::Relaxed), 1);
                assert_eq!(WORKER.large_freed.load(Ordering::Relaxed), 0);
                let bytes_live = JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed);
                let fast_threshold = JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed);
                assert!(bytes_live > 0);
                assert!(fast_threshold > 0);
                (bytes_live, fast_threshold, large.addr())
            })
            .join()
            .expect("worker thread must not panic");

        // Thread exit runs `GcState::drop`, freeing both slabs and the large object without
        // mutating process-wide `JRT_GC_ALLOC` or `JRT_PENDING_EXCEPTION`.
        assert_eq!(WORKER.slabs_allocated.load(Ordering::Relaxed), 2);
        assert_eq!(WORKER.slabs_freed.load(Ordering::Relaxed), 2);
        assert_eq!(WORKER.large_allocated.load(Ordering::Relaxed), 1);
        assert_eq!(WORKER.large_freed.load(Ordering::Relaxed), 1);
        assert_eq!(
            JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
            worker_bytes_live
        );
        assert_eq!(
            JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed),
            worker_fast_threshold
        );
        assert_eq!(get_pending_exception().addr(), worker_exc_addr);

        reset_runtime();
        for slot in &JRT_GC_ALLOC.free_lists {
            assert!(slot.load(Ordering::Relaxed).is_null());
        }
        assert_eq!(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed), 0);
        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);
        assert!(get_pending_exception().is_null());
    }

    #[test]
    fn multianewarray_keeps_partial_arrays_alive_under_stress() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| {
            s.stress_interval = Some(1);
        });

        static CUBE_META: ClassMeta = ClassMeta {
            name_ptr: b"[[[J".as_ptr(),
            name_len: 4,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY | CLASS_FLAG_REF_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 19,
            euler_out: 19,
            component_meta: &raw const OUTER_META,
            elem_euler_in: 20,
            elem_euler_out: 20,
        };
        static OUTER_META: ClassMeta = ClassMeta {
            name_ptr: b"[[J".as_ptr(),
            name_len: 3,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY | CLASS_FLAG_REF_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 20,
            euler_out: 20,
            component_meta: &raw const LONG_ARR_META,
            elem_euler_in: 21,
            elem_euler_out: 21,
        };
        static LONG_ARR_META: ClassMeta = ClassMeta {
            name_ptr: b"[J".as_ptr(),
            name_len: 2,
            instance_size: 0,
            flags: CLASS_FLAG_ARRAY,
            elem_size: 8,
            ref_field_count: 0,
            ref_offsets: ptr::null(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 21,
            euler_out: 21,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };

        // Every allocation collects, so the outer array and each finished row must stay
        // reachable while later rows are allocated, or their slots are swept and poisoned.
        let counts = [3i32, 2, 5];
        // SAFETY: Valid static metas and three readable counts.
        let cube = unsafe { crate::jrt_multianewarray(&CUBE_META, counts.as_ptr(), 3) };
        with_gc_roots([cube], |_| {
            jrt_gc_collect();
            let mut seen = std::collections::HashSet::new();
            // SAFETY: `cube` is a rooted `[[[J` of shape 3x2x5 built by `jrt_multianewarray`.
            unsafe {
                let read = |arr: *mut JrtObjectHeader, i: usize| {
                    *((arr as *const u8).add(ARRAY_PAYLOAD_OFFSET) as *const *mut JrtObjectHeader)
                        .add(i)
                };
                let header = |arr: *mut JrtObjectHeader| &*(arr as *const JrtArrayHeader);
                assert_eq!(header(cube).class_meta, &raw const CUBE_META);
                assert_eq!(header(cube).length, 3);
                for i in 0..3 {
                    let plane = read(cube, i);
                    assert_eq!(header(plane).class_meta, &raw const OUTER_META);
                    assert_eq!(header(plane).length, 2);
                    assert!(seen.insert(plane));
                    for j in 0..2 {
                        let row = read(plane, j);
                        assert_eq!(header(row).class_meta, &raw const LONG_ARR_META);
                        assert_eq!(header(row).length, 5);
                        assert!(seen.insert(row));
                        let payload = (row as *const u8).add(ARRAY_PAYLOAD_OFFSET) as *const i64;
                        assert!((0..5).all(|k| *payload.add(k) == 0));
                    }
                }
            }
        });

        // A negative count throws before any array is allocated, naming the first one.
        static NASE_REF_OFFSETS: [u32; 2] = [8, 16];
        // The superclass the runtime's write of `detailMessage` looks for.
        static NASE_THROWABLE_META: ClassMeta = ClassMeta {
            name_ptr: b"java/lang/Throwable".as_ptr(),
            name_len: 19,
            instance_size: (THROWABLE_CAUSE_SET_OFFSET + 8) as u32,
            flags: 0,
            elem_size: 0,
            ref_field_count: 2,
            ref_offsets: NASE_REF_OFFSETS.as_ptr(),
            super_meta: ptr::null(),
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 0,
            euler_out: 0,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        static NASE_META: ClassMeta = ClassMeta {
            name_ptr: b"java/lang/NegativeArraySizeException".as_ptr(),
            name_len: 36,
            instance_size: (THROWABLE_CAUSE_SET_OFFSET + 8) as u32,
            flags: 0,
            elem_size: 0,
            ref_field_count: 2,
            ref_offsets: NASE_REF_OFFSETS.as_ptr(),
            super_meta: &raw const NASE_THROWABLE_META,
            vtable_len: 0,
            itable_len: 0,
            vtable: ptr::null(),
            itable: ptr::null(),
            euler_in: 22,
            euler_out: 22,
            component_meta: ptr::null(),
            elem_euler_in: 0,
            elem_euler_out: 0,
        };
        set_runtime_class_metas(RuntimeClassMetas {
            nase: &raw const NASE_META,
            string: &raw const TEST_STRING_META,
            ..RuntimeClassMetas::new_const()
        });
        let before = with_gc(|s| s.collections);
        let bad = [2i32, -4, -1];
        // SAFETY: Valid static metas and three readable counts.
        let none = unsafe { crate::jrt_multianewarray(&CUBE_META, bad.as_ptr(), 3) };
        assert!(none.is_null());
        let exc = get_pending_exception();
        // SAFETY: The pending exception is a `NASE_META` object whose message is a `String`.
        unsafe {
            assert_eq!((*exc).class_meta, &raw const NASE_META);
            let msg = *((exc as *const u8).add(THROWABLE_DETAIL_MSG_OFFSET)
                as *const *mut JrtObjectHeader);
            assert_eq!(String::from_utf16_lossy(string_utf16_slice(msg)), "-4");
        }
        // Allocating the exception and its message collects twice; no array was allocated.
        assert_eq!(with_gc(|s| s.collections), before + 2);
        reset_runtime();
    }

    /// The first allocation of a heap with no slab yet, made in a reserve scope while the
    /// allocator refuses everything, takes a cushion block. The slab list has room for it
    /// because arming the cushion sized the list.
    #[test]
    fn a_first_reserve_allocation_takes_a_cushion_block_while_the_allocator_refuses() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The allocation runs on its own thread, so a retry that never ends fails the test
        // instead of hanging it.
        let (done, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            reset_runtime();
            with_gc(|s| s.stress_interval = Some(0));
            arm_cushion();
            refuse_new_system_memory();
            let obj = crate::rust_heap::refusing(|| in_reserve(|| alloc_or_null(&PLAIN_META)));
            let outcome = (!obj.is_null(), cushion_blocks());
            reset_runtime();
            let _ = done.send(outcome);
        });
        match result.recv_timeout(std::time::Duration::from_secs(60)) {
            Ok(outcome) => assert_eq!(outcome, (true, CUSHION_BLOCKS - 1)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // The thread is still retrying and writes the process-wide allocator state, so
                // the process ends here and no later test sees it.
                eprintln!("the first reserve allocation did not finish: aborting the test run");
                std::process::abort();
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the reserve allocation thread panicked")
            }
        }
    }

    /// Switching stress on for a heap that has been allocating normally publishes a zero
    /// threshold at once, so the next allocation enters the runtime and collects.
    #[test]
    fn a_stress_interval_set_on_a_warm_heap_collects_the_next_allocation() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        set_stress_interval(0);
        assert!(!alloc_or_null(&PLAIN_META).is_null());
        jrt_gc_collect();
        assert!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed) > 0);

        set_stress_interval(1);

        assert_eq!(JRT_GC_ALLOC.fast_threshold.load(Ordering::Relaxed), 0);
        let before = collections();
        assert!(!alloc_or_null(&PLAIN_META).is_null());
        assert_eq!(collections(), before + 1);
        reset_runtime();
    }

    /// A slab list the allocator will not grow leaves no room for the cushion's blocks, so
    /// arming gives the cushion up and unmaps it. Arming again once the allocator serves works.
    #[test]
    fn a_cushion_the_slab_list_cannot_take_is_given_up() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        with_gc(|s| s.stress_interval = Some(0));
        let held = system_bytes_held();

        // The block list is the one allocation arming makes before it sizes the slab list. On
        // macOS arming also makes the locks, once in a process, and those allocate.
        #[cfg(target_os = "macos")]
        crate::make_locks();
        crate::rust_heap::refusing_after(1, arm_cushion);

        assert_eq!(cushion_blocks(), 0);
        assert!(with_gc(|s| s.cushion.region.is_null()));
        assert_eq!(system_bytes_held(), held);
        arm_cushion();
        assert_eq!(cushion_blocks(), CUSHION_BLOCKS);
        reset_runtime();
    }

    #[test]
    fn size_class_for_picks_the_first_class_that_fits_any_byte_count() {
        for total_size in 0..=2 * SIZE_CLASSES[NUM_SIZE_CLASSES - 1] {
            let expected = SIZE_CLASSES.iter().position(|&class| class >= total_size);
            assert_eq!(size_class_for(total_size), expected, "{total_size} bytes");
        }
    }

    /// An allocation that fails inside a reserve scope aborts after one line, with no backtrace
    /// of instruction pointers, even when `RUST_BACKTRACE` asks for one and no panic hook is set.
    #[test]
    #[cfg_attr(miri, ignore = "starts a process")]
    fn a_reserve_scope_allocation_failure_prints_one_line_and_aborts() {
        use std::os::unix::process::ExitStatusExt;

        const CHILD: &str = "BROLGA_TEST_RESERVE_FAILURE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            system_allocator_failed(true, Layout::new::<u64>());
            std::process::exit(0);
        }
        let exe = std::env::current_exe().expect("the test binary has a path");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "gc::tests::a_reserve_scope_allocation_failure_prints_one_line_and_aborts",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("RUST_BACKTRACE", "full")
            .output()
            .expect("the test binary starts");
        assert_eq!(out.status.signal(), Some(libc::SIGABRT), "{out:?}");
        assert_eq!(
            String::from_utf8_lossy(&out.stderr),
            "memory allocation of 8 bytes failed\n"
        );
    }

    /// C's signal handler can call back while another callback of the same call to C is being
    /// entered or left, at any depth. The walk goes over that call once.
    #[test]
    fn a_callback_that_interrupts_an_entry_or_an_exit_is_walked_over_once() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        let runs = || {
            let (runs, calls) = (
                std::cell::RefCell::new(Vec::new()),
                std::cell::RefCell::new(Vec::new()),
            );
            walk_segments(
                1000,
                50,
                |top, entry| {
                    runs.borrow_mut().push((entry, top));
                    true
                },
                |segment| {
                    calls.borrow_mut().push(segment.return_address);
                    true
                },
            );
            (runs.into_inner(), calls.into_inner())
        };
        let lowest = CSegment::new(700, 900, 1, false);
        let interrupted = CSegment::new(400, 500, 2, false);
        let handler = CSegment::new(300, 500, 2, false);
        let second_handler = CSegment::new(200, 500, 2, false);
        // SAFETY: The segments outlive the walk and are unlinked below.
        let heads = [&lowest, &interrupted, &handler, &second_handler]
            .map(|segment| unsafe { link_c_segment(segment) });
        let once = (vec![(50, 200), (500, 700), (900, 1000)], vec![2, 1]);
        assert_eq!(runs(), once);
        unlink_c_segment(heads[3]);
        unlink_c_segment(heads[2]);
        assert_eq!(runs(), (vec![(50, 400), (500, 700), (900, 1000)], once.1));
        unlink_c_segment(heads[1]);
        unlink_c_segment(heads[0]);
        assert_eq!(runs(), (vec![(50, 1000)], vec![]));
    }
}
