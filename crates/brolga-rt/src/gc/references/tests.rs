use super::*;
use crate::rust_heap::refusing;

const fn meta(
    name: &'static str,
    size: u32,
    offsets: &'static [u32],
    super_meta: *const ClassMeta,
) -> ClassMeta {
    ClassMeta {
        name_ptr: name.as_ptr(),
        name_len: name.len(),
        instance_size: size,
        flags: 0,
        elem_size: 0,
        ref_field_count: offsets.len() as u32,
        ref_offsets: offsets.as_ptr(),
        super_meta,
        vtable_len: 0,
        itable_len: 0,
        vtable: ptr::null(),
        itable: ptr::null(),
        euler_in: 2,
        euler_out: 2,
        component_meta: ptr::null(),
        elem_euler_in: 0,
        elem_euler_out: 0,
    }
}

thread_local! {
    /// Objects that trials of soft referents have marked.
    pub(super) static WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `queue` alone is traced.
static REFERENCE: ClassMeta = meta("java/lang/ref/Reference", 24, &[16], ptr::null());
/// A subclass with a strong field of its own at offset 24.
static HOLDER: ClassMeta = meta("Holder", 32, &[16, 24], &raw const REFERENCE);
/// An object with one strong field at offset 8, which also stands for a queue.
static NODE: ClassMeta = meta("Node", 16, &[8], ptr::null());

static THROWABLE: ClassMeta = meta(
    "java/lang/Throwable",
    (THROWABLE_CAUSE_SET_OFFSET + 8) as u32,
    &[8, 16],
    ptr::null(),
);
static OOM: ClassMeta = meta(
    "java/lang/OutOfMemoryError",
    (THROWABLE_CAUSE_SET_OFFSET + 8) as u32,
    &[8, 16],
    &raw const THROWABLE,
);

/// A reset heap under the test lock, with stress mode as `interval` says.
struct Heap<'a>(#[allow(dead_code, reason = "held for its drop")] std::sync::MutexGuard<'a, ()>);

impl Heap<'_> {
    fn new(interval: usize) -> Self {
        let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_runtime();
        set_stress_interval(interval);
        TEST_PHYSICAL_MEMORY.set(None);
        TEST_PHYSICAL_MEMORY_READS.set(0);
        Heap(guard)
    }
}

impl Drop for Heap<'_> {
    fn drop(&mut self) {
        reset_runtime();
        TEST_PHYSICAL_MEMORY.set(None);
        TEST_PHYSICAL_MEMORY_READS.set(0);
    }
}

/// `N` global roots, which live as long as the heap does. The slots stay behind the one raw
/// pointer the collector reads them through.
struct Roots<const N: usize>(*mut [*mut JrtObjectHeader; N]);

impl<const N: usize> Roots<N> {
    fn new() -> Self {
        let slots = Box::into_raw(Box::new([ptr::null_mut(); N]));
        for i in 0..N {
            // SAFETY: The slots live until this value drops, after the last collection that
            // reads them.
            unsafe { jrt_gc_register_global_root(slots.cast::<*mut JrtObjectHeader>().add(i)) };
        }
        Roots(slots)
    }

    fn set(&self, i: usize, obj: *mut JrtObjectHeader) {
        // SAFETY: One thread touches the slots, and no reference to them is held.
        unsafe { (*self.0)[i] = obj };
    }

    fn get(&self, i: usize) -> *mut JrtObjectHeader {
        // SAFETY: As in `set`.
        unsafe { (*self.0)[i] }
    }
}

impl<const N: usize> Drop for Roots<N> {
    fn drop(&mut self) {
        // SAFETY: The box `new` took apart. Nothing collects between here and the heap's reset.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

fn alloc(meta: &ClassMeta) -> *mut JrtObjectHeader {
    // SAFETY: The test records are valid and static.
    unsafe { jrt_alloc_object(meta) }
}

/// Writes the traced field at `offset`.
fn store(obj: *mut JrtObjectHeader, offset: usize, value: *mut JrtObjectHeader) {
    // SAFETY: Each caller names a reference field of the object's record.
    unsafe {
        obj.cast::<u8>()
            .add(offset)
            .cast::<*mut JrtObjectHeader>()
            .write(value);
    }
}

fn init(reference: *mut JrtObjectHeader, referent: *mut JrtObjectHeader) {
    // SAFETY: A new `Reference`, a live referent and the static table.
    unsafe { jrt_reference_init(reference, referent, &JRT_REFERENCE_PATHS) };
}

fn get(reference: *mut JrtObjectHeader) -> *mut JrtObjectHeader {
    // SAFETY: A live `Reference`.
    unsafe { jrt_reference_get(reference) }
}

fn slot_state(obj: *mut JrtObjectHeader) -> u8 {
    // SAFETY: A payload of this heap, in a slab that stays.
    unsafe { (*payload_to_header(obj)).state }
}

fn lists() -> (usize, usize) {
    with_gc(|s| (s.references.registered.len(), s.references.pending.len()))
}

/// A registered reference with a new referent nothing else holds, and `queue` or none.
fn weak(meta: &ClassMeta, queue: *mut JrtObjectHeader) -> *mut JrtObjectHeader {
    with_gc_roots([queue, ptr::null_mut(), ptr::null_mut()], |roots| {
        let reference = alloc(meta);
        roots.set(1, reference);
        store(reference, REFERENCE_QUEUE_OFFSET, queue);
        let referent = alloc(&NODE);
        roots.set(2, referent);
        init(reference, referent);
        reference
    })
}

#[test]
fn a_cleared_reference_with_a_queue_is_pending_and_a_reachable_referent_is_kept() {
    let _heap = Heap::new(0);
    let roots = Roots::<5>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    let dead = weak(&REFERENCE, queue);
    roots.set(1, dead);
    let unqueued = weak(&REFERENCE, ptr::null_mut());
    roots.set(2, unqueued);
    let kept = weak(&REFERENCE, queue);
    roots.set(3, kept);
    let target = get(kept);
    roots.set(4, target);

    collect_now();

    assert!(get(dead).is_null() && get(unqueued).is_null());
    assert_eq!(get(kept), target);
    assert_eq!(lists(), (1, 1));
    assert_eq!(jrt_reference_take_pending(), dead);
    assert!(jrt_reference_take_pending().is_null());
}

#[test]
fn a_dead_or_cleared_reference_leaves_the_list_and_is_never_pending() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    weak(&REFERENCE, queue);
    let cleared = weak(&REFERENCE, queue);
    roots.set(1, cleared);
    // SAFETY: A live `Reference`.
    unsafe { jrt_reference_clear(cleared) };

    collect_now();

    assert_eq!(lists(), (0, 0));
}

/// Stress mode collects inside the registration, when neither object is in any stack map.
#[test]
fn a_collection_during_registration_frees_neither_object() {
    let _heap = Heap::new(0);
    let reference = alloc(&REFERENCE);
    let referent = alloc(&NODE);
    set_stress_interval(1);
    init(reference, referent);
    assert_eq!(slot_state(reference), SLOT_UNMARKED);
    assert_eq!(slot_state(referent), SLOT_UNMARKED);
    assert_eq!(get(reference), referent);
    let roots = Roots::<1>::new();
    roots.set(0, reference);
    // The registration took effect, so the next collection clears the reference.
    collect_now();
    assert!(get(reference).is_null());
    assert_eq!(slot_state(referent), SLOT_FREE);
}

#[test]
fn a_null_referent_is_not_registered() {
    let _heap = Heap::new(1);
    let roots = Roots::<1>::new();
    let reference = alloc(&REFERENCE);
    roots.set(0, reference);
    init(reference, ptr::null_mut());
    assert_eq!(lists(), (0, 0));
}

#[test]
fn a_registration_the_allocator_refuses_stores_nothing_and_throws() {
    let _heap = Heap::new(0);
    set_runtime_class_metas(RuntimeClassMetas {
        oom: &raw const OOM,
        string: &raw const TEST_STRING_META,
        ..RuntimeClassMetas::new_const()
    });
    // As a program's start does, so that the error itself can be made.
    arm_cushion();
    let roots = Roots::<2>::new();
    let reference = alloc(&REFERENCE);
    roots.set(0, reference);
    let referent = alloc(&NODE);
    roots.set(1, referent);
    let before = with_gc(|s| s.collections);

    refusing(|| init(reference, referent));

    assert!(!get_pending_exception().is_null());
    assert!(with_gc(|s| s.collections) > before);
    assert!(get(reference).is_null());
    assert_eq!(lists(), (0, 0));
}

/// Undrained entries and new registrations that all die need room for both.
/// The pending list has a place for every reference one collection could add.
fn assert_room() {
    with_gc(|s| {
        let lists = &s.references;
        assert!(lists.pending.capacity() >= lists.pending.len() + lists.registered.len());
    });
}

#[test]
fn a_collection_never_needs_room_for_the_pending_list() {
    let _heap = Heap::new(0);
    let n = if cfg!(miri) { 12 } else { 300 };
    let roots = Roots::<2>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    // A chain through the `Holder`s' own fields keeps the references.
    let add = |count: usize| {
        for _ in 0..count {
            let reference = weak(&HOLDER, queue);
            store(reference, 24, roots.get(1));
            roots.set(1, reference);
        }
    };
    add(n);
    assert_room();
    refusing(collect_now);
    assert_eq!(lists(), (0, n));
    add(n);
    assert_room();
    refusing(collect_now);
    assert_eq!(lists(), (0, 2 * n));

    // Draining and dropping lets the lists shrink, and the room still holds afterwards.
    while !jrt_reference_take_pending().is_null() {}
    roots.set(1, ptr::null_mut());
    collect_now();
    assert!(with_gc(|s| s.references.pending.capacity()) <= 4 * LIST_KEPT);
    add(n);
    assert_room();
    refusing(collect_now);
    assert_eq!(lists(), (0, n));
}

#[test]
fn a_pending_reference_nothing_can_poll_is_dropped() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    let reference = weak(&REFERENCE, queue);
    roots.set(1, reference);
    collect_now();
    assert_eq!(lists(), (0, 1));

    // The reference and its queue are both unreachable now.
    roots.set(0, ptr::null_mut());
    roots.set(1, ptr::null_mut());
    collect_now();

    assert_eq!(lists(), (0, 0));
    assert_eq!(slot_state(reference), SLOT_FREE);
    assert_eq!(slot_state(queue), SLOT_FREE);
}

/// A pending reference reachable only through its queue stays, with what it holds: here another
/// queue, which keeps a second pending reference, and the referent of a third reference, which
/// must therefore not be cleared. The second lies before the first in the list, so it takes a
/// second pass, and the refusing allocator makes each pass rescan.
#[test]
fn a_pending_reference_is_kept_for_its_queue_along_with_what_it_holds() {
    let _heap = Heap::new(0);
    let roots = Roots::<6>::new();
    let first_queue = alloc(&NODE);
    roots.set(0, first_queue);
    let second_queue = alloc(&NODE);
    roots.set(1, second_queue);
    let second = weak(&REFERENCE, second_queue);
    roots.set(2, second);
    let first = weak(&HOLDER, first_queue);
    roots.set(3, first);
    collect_now();
    assert_eq!(lists(), (0, 2));
    // Put `second` ahead of `first`, whichever order the collection gave them.
    with_gc(|s| s.references.pending = vec_with_room([second, first]));

    let third = weak(&REFERENCE, ptr::null_mut());
    roots.set(4, third);
    let held = get(third);
    roots.set(5, held);
    // `first` holds a pair: the third's referent and the second queue.
    let pair = alloc(&HOLDER);
    store(pair, 16, second_queue);
    store(pair, 24, held);
    store(first, 24, pair);
    roots.set(5, ptr::null_mut());
    // Only the first queue is a root now.
    for i in 1..4 {
        roots.set(i, ptr::null_mut());
    }
    with_gc(|s| s.mark_stack = Vec::new());

    refusing(collect_now);

    assert_eq!(lists(), (1, 2));
    assert_eq!(get(third), held);
    assert_eq!(slot_state(second_queue), SLOT_UNMARKED);
    assert_eq!(slot_state(second), SLOT_UNMARKED);
}

/// `entries` in a list with the room the registered references need.
fn vec_with_room<const N: usize>(entries: [*mut JrtObjectHeader; N]) -> Vec<*mut JrtObjectHeader> {
    let mut list = Vec::with_capacity(N + 8);
    list.extend_from_slice(&entries);
    list
}

#[test]
fn a_reset_forgets_the_table_and_both_lists() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    let cleared = weak(&REFERENCE, queue);
    roots.set(1, cleared);
    collect_now();
    weak(&REFERENCE, queue);
    assert_eq!(lists(), (1, 1));

    reset_runtime();

    assert_eq!(lists(), (0, 0));
    assert!(with_gc(|s| s.references.paths.is_none()));
    collect_now();
}

/// The referent is reached only once the rescan has traced what a refused push left out.
#[test]
fn processing_waits_for_the_rescan_of_refused_pushes() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    let holder = alloc(&NODE);
    roots.set(0, holder);
    let reference = weak(&REFERENCE, ptr::null_mut());
    roots.set(1, reference);
    let referent = get(reference);
    store(holder, 8, referent);
    with_gc(|s| s.mark_stack = Vec::new());

    refusing(collect_now);

    assert_eq!(get(reference), referent);
}

#[test]
fn both_reference_lists_reduce_the_room_for_backing() {
    for registered in [true, false] {
        let mut state = GcState::new_const();
        let list = if registered {
            &mut state.references.registered
        } else {
            &mut state.references.pending
        };
        list.reserve_exact(73);
        let bytes = list.capacity() * size_of::<*mut JrtObjectHeader>();
        state.heap_max = bytes + 4096;
        state.sample_tables();
        assert_eq!(state.table_bytes, bytes);
        assert!(state.may_acquire(4096));
        assert!(!state.may_acquire(4097));
    }
}

static SOFT: ClassMeta = ClassMeta {
    elem_size: CLASS_SOFT_REFERENCE,
    ..meta(
        "java/lang/ref/SoftReference",
        32,
        &[16],
        &raw const REFERENCE,
    )
};
static SOFT_HOLDER: ClassMeta = ClassMeta {
    elem_size: CLASS_SOFT_REFERENCE,
    ..meta("SoftHolder", 40, &[16, 32], &raw const SOFT)
};

/// "As long as the referent ... is strongly reachable ... the soft reference will not be cleared."
/// Below the policy's pressure point, soft reachability also keeps ordinary fields and other
/// soft references, even when registrations occur in reverse graph order.
#[test]
fn soft_closure_keeps_subclasses_nested_references_and_shared_weak_targets() {
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        let roots = Roots::<5>::new();
        let inner = weak(&SOFT_HOLDER, ptr::null_mut());
        roots.set(0, inner);
        let own = alloc(&NODE);
        store(inner, 32, own);
        let target = get(inner);
        roots.set(1, target);
        let weak_ref = alloc(&REFERENCE);
        roots.set(2, weak_ref);
        init(weak_ref, target);
        let outer = alloc(&SOFT);
        roots.set(3, outer);
        init(outer, inner);
        roots.set(0, ptr::null_mut());
        roots.set(1, ptr::null_mut());
        collect_now();
        assert_eq!(get(outer), inner);
        assert_eq!(get(inner), target);
        assert_eq!(get(weak_ref), target);
        assert_eq!(slot_state(own), SLOT_UNMARKED);
        roots.set(4, target);
        with_gc(|s| s.references.clear_soft = true);
        collect_now();
        assert!(get(outer).is_null());
        assert_eq!(slot_state(target), SLOT_UNMARKED);
        assert_eq!(get(weak_ref), target);
    }
}

/// What a softly held array holds lives as long as the array, elements of an inner array included.
#[test]
fn a_softly_held_array_keeps_its_elements() {
    static ARRAY: ClassMeta = ClassMeta {
        flags: CLASS_FLAG_ARRAY | CLASS_FLAG_REF_ARRAY,
        elem_size: 8,
        ..meta("[LNode;", 0, &[], ptr::null())
    };
    // SAFETY: The record is an array of references, and the length is small.
    let array = || unsafe { jrt_alloc_array(&raw const ARRAY, 3) }.cast::<JrtObjectHeader>();
    let element = |i: usize| ARRAY_PAYLOAD_OFFSET + 8 * i;
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        let roots = Roots::<3>::new();
        let outer = array();
        roots.set(0, outer);
        let first = alloc(&NODE);
        store(outer, element(0), first);
        let inner = array();
        store(outer, element(2), inner);
        let last = alloc(&NODE);
        store(inner, element(2), last);
        roots.set(1, alloc(&SOFT));
        init(roots.get(1), outer);
        roots.set(0, ptr::null_mut());
        collect_now();
        assert_eq!(get(roots.get(1)), outer);
        for kept in [outer, first, inner, last] {
            assert_ne!(slot_state(kept), SLOT_FREE);
        }
        with_gc(|s| s.references.clear_soft = true);
        collect_now();
        assert!(get(roots.get(1)).is_null());
    }
}

/// "All soft references to softly-reachable objects are guaranteed to have been cleared before
/// the virtual machine throws an OutOfMemoryError."
#[test]
fn system_refusal_clears_soft_targets_before_retry_and_before_oom() {
    for stress in [0, 1] {
        for threshold in [false, true] {
            let _heap = Heap::new(stress);
            let roots = Roots::<1>::new();
            let reference = weak(&SOFT, ptr::null_mut());
            roots.set(0, reference);
            collect_now();
            assert!(!get(reference).is_null());
            set_stress_interval(if threshold { stress } else { 0 });
            with_gc(|s| s.gc_threshold = if threshold { 0 } else { usize::MAX });
            // No free large allocation can satisfy this request while the allocator refuses.
            let result =
                refusing(|| with_gc(|s| alloc_slow(s, 1 << 20, true, current_frame_pointer())));
            assert!(result.is_null());
            assert!(get(reference).is_null());
        }
    }
}

/// "... clear atomically all soft references to that object and all soft references to any
/// other softly-reachable objects from which that object is reachable through a chain of
/// strong references."
#[test]
fn pressure_clears_all_reverse_strong_chains_but_keeps_strong_referents() {
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        let roots = Roots::<8>::new();
        let queue = alloc(&NODE);
        roots.set(0, queue);
        let first = weak(&SOFT, queue);
        roots.set(1, first);
        let shared = get(first);
        roots.set(2, shared);
        let holder = alloc(&NODE);
        roots.set(3, holder);
        store(holder, 8, shared);
        let second = alloc(&SOFT);
        roots.set(4, second);
        init(second, holder);
        let third = alloc(&SOFT);
        roots.set(5, third);
        init(third, shared);
        let strong = weak(&SOFT, ptr::null_mut());
        roots.set(6, strong);
        let target = get(strong);
        roots.set(7, target);
        roots.set(2, ptr::null_mut());
        roots.set(3, ptr::null_mut());
        // Force memory demand without allocating another object.
        with_gc(|s| {
            s.heap_max = 1;
            s.references.clear_soft = true;
        });
        collect_now();
        assert!(get(first).is_null());
        assert!(get(second).is_null());
        assert!(get(third).is_null());
        assert_eq!(get(strong), target);
        assert_eq!(jrt_reference_take_pending(), first);
    }
}

/// A softly reachable object "can be reached by traversing a soft reference" (package
/// documentation). A queue and the references awaiting it are such objects too.
#[test]
fn a_softly_held_queue_keeps_its_pending_references() {
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        let roots = Roots::<3>::new();
        let queue = alloc(&NODE);
        roots.set(0, queue);
        let pending = weak(&REFERENCE, queue);
        roots.set(1, pending);
        collect_now();
        let soft = alloc(&SOFT);
        roots.set(2, soft);
        init(soft, queue);
        roots.set(0, ptr::null_mut());
        roots.set(1, ptr::null_mut());
        collect_now();
        assert_eq!(get(soft), queue);
        assert_eq!(slot_state(pending), SLOT_UNMARKED);
        assert_eq!(lists().1, 1);
        // Without memory to follow it, the entry goes, and so does all that only it kept.
        with_gc(|s| s.mark_stack = Vec::new());
        refusing(collect_now);
        assert!(get(soft).is_null());
        assert_eq!(slot_state(pending), SLOT_FREE);
        assert_eq!(lists().1, 0);
    }
}

/// "As long as the referent ... is strongly reachable ... the soft reference will not be
/// cleared." A clearing pass still retains the strong target and runs just once.
#[test]
fn clearing_keeps_strong_soft_targets_in_one_collection() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    let soft = weak(&SOFT, ptr::null_mut());
    roots.set(0, soft);
    let target = get(soft);
    roots.set(1, target);
    with_gc(|s| {
        s.heap_max = 1;
        s.references.clear_soft = true;
    });
    let before = with_gc(|s| s.collections);
    collect_now();
    assert_eq!(get(soft), target);
    assert_eq!(with_gc(|s| s.collections), before + 1);
}

/// Weak reachability is "neither strongly nor softly reachable" (package documentation).
/// Traversing a weak link inside a soft referent must not strengthen its target.
#[test]
fn a_soft_to_weak_to_phantom_chain_does_not_retain_the_weak_target() {
    static PHANTOM: ClassMeta = meta(
        "java/lang/ref/PhantomReference",
        24,
        &[16],
        &raw const REFERENCE,
    );
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        let roots = Roots::<4>::new();
        let phantom = weak(&PHANTOM, ptr::null_mut());
        roots.set(0, phantom);
        let weak_ref = alloc(&REFERENCE);
        roots.set(1, weak_ref);
        init(weak_ref, phantom);
        let soft = alloc(&SOFT);
        roots.set(2, soft);
        init(soft, weak_ref);
        roots.set(0, ptr::null_mut());
        roots.set(1, ptr::null_mut());
        collect_now();
        assert_eq!(get(soft), weak_ref);
        assert!(get(weak_ref).is_null());
        assert_eq!(slot_state(phantom), SLOT_FREE);
    }
}

/// "All soft references ... cleared before ... an OutOfMemoryError." The array-size limit is
/// independent of available heap storage, and still takes the clearing path.
#[test]
fn an_array_size_error_clears_soft_targets_before_setting_the_exception() {
    for stress in [0, 1] {
        let _heap = Heap::new(stress);
        set_runtime_class_metas(RuntimeClassMetas {
            oom: &raw const OOM,
            string: &raw const TEST_STRING_META,
            ..RuntimeClassMetas::new_const()
        });
        arm_cushion();
        let roots = Roots::<1>::new();
        let soft = weak(&SOFT, ptr::null_mut());
        roots.set(0, soft);
        throw_array_size_limit();
        assert!(!get_pending_exception().is_null());
        assert!(get(soft).is_null());
    }
}

static BUFFER: ClassMeta = meta("Buffer", 8, &[], ptr::null());

fn buffer(bytes: usize) -> *mut JrtObjectHeader {
    let object = with_gc(|s| alloc_raw(s, bytes, 0));
    assert!(!object.is_null(), "the test buffer fits");
    // SAFETY: A fresh allocation has `bytes` payload bytes, with no reference fields.
    unsafe {
        (*object).class_meta = &raw const BUFFER;
        let data = slice::from_raw_parts_mut(object.cast::<u8>(), bytes);
        for offset in (size_of::<JrtObjectHeader>()..bytes).step_by(4096) {
            data[offset] = 90;
        }
    }
    object
}

/// "Soft references are most often used to implement memory-sensitive caches." Automatic
/// collections must bound a growing cache even when the system allocator never refuses.
#[test]
#[cfg_attr(miri, ignore = "touches 256 MiB for a cache measurement")]
fn physical_cache_growth() {
    measure_cache("growth", 0, 1024, 1, 64 << 20);
}

/// "Otherwise no constraints are placed upon the time at which a soft reference will be
/// cleared." A small reusable cache survives alongside a large strong working set.
#[test]
#[cfg_attr(miri, ignore = "touches 40 MiB for a cache measurement")]
fn physical_cache_reuse() {
    measure_cache("reuse", 32 << 20, 32, 20, 64 << 20);
}

/// "Soft references are most often used to implement memory-sensitive caches." A reusable
/// cache that fits the room under the declared maximum fills once.
#[test]
#[cfg_attr(miri, ignore = "touches 32 MiB for a cache measurement")]
fn physical_cache_maximum() {
    measure_cache("maximum", 0, 128, 20, 128 << 20);
}

fn measure_cache(name: &str, strong: usize, entries: usize, rounds: usize, maximum: usize) {
    const MIB: usize = 1 << 20;
    let _heap = Heap::new(0);
    TEST_PHYSICAL_MEMORY.set(Some(64 * MIB));
    set_heap_max(maximum);
    let roots = Roots::<1025>::new();
    if strong > 0 {
        roots.set(1024, buffer(strong));
    }
    let start = std::time::Instant::now();
    let mut misses = 0;
    let mut checksum = 0_u64;
    let mut largest = 0;
    for _ in 0..rounds {
        for index in 0..entries {
            let reference = roots.get(index);
            let target = if reference.is_null() {
                ptr::null_mut()
            } else {
                get(reference)
            };
            let target = if target.is_null() {
                misses += 1;
                roots.set(index, alloc(&SOFT));
                let reference = roots.get(index);
                let target = buffer(256 << 10);
                with_gc_roots([reference, target], |_| init(reference, target));
                target
            } else {
                target
            };
            // SAFETY: The target remains live without an intervening allocation.
            unsafe {
                for offset in (size_of::<JrtObjectHeader>()..256 << 10).step_by(4096) {
                    checksum += u64::from(*target.cast::<u8>().add(offset));
                }
            }
            largest = largest.max(JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed));
        }
        if name != "growth" {
            collect_now();
        }
    }
    println!(
        "physical_cache name={name} share=1/{SOFT_SHARE} misses={misses} checksum={checksum} largest={largest} after={} collections={} reads={} elapsed_ms={:.3}",
        with_gc(|s| s.live_after),
        with_gc(|s| s.collections),
        TEST_PHYSICAL_MEMORY_READS.get(),
        start.elapsed().as_secs_f64() * 1000.0,
    );
    assert_eq!(checksum, (entries * rounds * 64 * 90) as u64);
    if name == "growth" {
        assert!(largest <= maximum, "live bytes: {largest}");
        assert!((0..entries).any(|i| get(roots.get(i)).is_null()));
    } else {
        assert_eq!(misses, entries, "a reusable cache only fills once");
    }
    assert_eq!(TEST_PHYSICAL_MEMORY_READS.get(), 0);
}

const MIB: usize = 1 << 20;

fn collections() -> usize {
    with_gc(|s| s.collections)
}

/// Puts a soft reference to a new buffer of `bytes` in `roots` at `index`.
fn cache<const N: usize>(roots: &Roots<N>, index: usize, bytes: usize) {
    roots.set(index, alloc(&SOFT));
    let reference = roots.get(index);
    let target = buffer(bytes);
    with_gc_roots([reference, target], |_| init(reference, target));
}

/// A recency epoch separates uses; the budget keeps exactly the newest two entries.
#[test]
fn recent_entries_survive_and_shared_targets_count_once() {
    let _heap = Heap::new(0);
    let roots = Roots::<5>::new();
    for i in 0..4 {
        cache(&roots, i, 4096);
        collect_now();
    }
    get(roots.get(0));
    let target = get(roots.get(3));
    roots.set(4, alloc(&SOFT));
    init(roots.get(4), target);
    let strong = 5 * counted_size(GC_HEADER_SIZE + 32);
    let block = counted_size(GC_HEADER_SIZE + 4096);
    with_gc(|s| s.heap_max = strong + 2 * block * SOFT_SHARE);
    collect_now();
    assert!(!get(roots.get(0)).is_null());
    assert!(get(roots.get(1)).is_null());
    assert!(get(roots.get(2)).is_null());
    assert_eq!(get(roots.get(3)), target);
    assert_eq!(get(roots.get(4)), target);
    assert_eq!(with_gc(|s| s.references.soft_bytes), 2 * block);
}

#[test]
fn growing_strong_data_evicts_in_steps_without_emptying_the_cache() {
    let _heap = Heap::new(0);
    let roots = Roots::<9>::new();
    for i in 0..8 {
        cache(&roots, i, 4096);
        collect_now();
    }
    let block = counted_size(GC_HEADER_SIZE + 4096);
    let strong = 8 * counted_size(GC_HEADER_SIZE + 32);
    for keep in (1..=7).rev() {
        with_gc(|s| s.heap_max = usize::MAX);
        roots.set(8, buffer((8 - keep) * 8192));
        let baseline = strong + counted_size(GC_HEADER_SIZE + (8 - keep) * 8192);
        with_gc(|s| s.heap_max = baseline + keep * block * SOFT_SHARE);
        collect_now();
        assert_eq!(
            (0..8).filter(|&i| !get(roots.get(i)).is_null()).count(),
            keep
        );
    }
}

#[test]
fn an_oversized_closure_is_rolled_back_with_its_strong_children() {
    let _heap = Heap::new(0);
    let roots = Roots::<1>::new();
    let reference = weak(&SOFT, ptr::null_mut());
    roots.set(0, reference);
    let target = get(reference);
    let child = alloc(&NODE);
    store(target, 8, child);
    let strong = counted_size(GC_HEADER_SIZE + 32);
    with_gc(|s| s.heap_max = strong + counted_size(GC_HEADER_SIZE + 16) * SOFT_SHARE);
    refusing(collect_now);
    assert!(get(reference).is_null());
    assert_eq!(slot_state(target), SLOT_FREE);
    assert_eq!(slot_state(child), SLOT_FREE);
}

#[test]
fn unknown_maximum_keeps_soft_data_without_reading_physical_memory() {
    let _heap = Heap::new(0);
    TEST_PHYSICAL_MEMORY.set(Some(0));
    let roots = Roots::<1>::new();
    cache(&roots, 0, 4096);
    for _ in 0..3 {
        collect_now();
        assert!(!get(roots.get(0)).is_null());
    }
    assert_eq!(TEST_PHYSICAL_MEMORY_READS.get(), 0);
}

#[test]
fn pressure_is_local_and_get_refreshes_the_next_collection() {
    let _heap = Heap::new(0);
    let roots = Roots::<4>::new();
    for i in 0..4 {
        cache(&roots, i, 4096);
        collect_now();
    }
    get(roots.get(0));
    let strong = 4 * counted_size(GC_HEADER_SIZE + 32);
    let block = counted_size(GC_HEADER_SIZE + 4096);
    with_gc(|s| {
        s.heap_max = strong + 4 * block * SOFT_SHARE;
        s.references.pressure = 1;
    });
    collect_now();
    with_gc(|s| s.references.pressure = 0);
    assert!(!get(roots.get(0)).is_null());
    assert_eq!((0..4).filter(|&i| !get(roots.get(i)).is_null()).count(), 2);
}

fn take_error() {
    assert!(!get_pending_exception().is_null());
    crate::jrt_clear_exception();
}

/// What a program's start provides for errors the runtime raises.
fn prepare_errors() {
    set_runtime_class_metas(RuntimeClassMetas {
        oom: &raw const OOM,
        string: &raw const TEST_STRING_META,
        ..RuntimeClassMetas::new_const()
    });
    arm_cushion();
}

/// Keeps a soft reference whose referent only it holds, runs `raise`, and returns how many
/// collections that took and whether the referent was cleared.
fn raising(raise: impl FnOnce()) -> (usize, bool) {
    let roots = Roots::<1>::new();
    cache(&roots, 0, 64);
    collect_now();
    assert!(!get(roots.get(0)).is_null());
    let before = collections();
    raise();
    (collections() - before, get(roots.get(0)).is_null())
}

#[test]
fn intern_retries_after_collecting_a_softly_held_string() {
    let _heap = Heap::new(0);
    prepare_errors();
    let roots = Roots::<1>::new();
    let reference = alloc(&SOFT);
    roots.set(0, reference);
    let old = alloc_string_from_utf16(&vec![65; 1 << 15]);
    // SAFETY: The receiver was just allocated.
    assert_eq!(unsafe { intern_string_object(old) }, old);
    init(reference, old);
    let new = alloc_string_from_utf16(&vec![66; 1 << 15]);
    assert_eq!(get(reference), old);
    set_heap_max(with_gc(|s| s.backing_bytes() + heap_limit::table_bytes(s)));
    // SAFETY: The only pointer to the new receiver is the argument.
    assert_eq!(unsafe { intern_string_object(new) }, new);
    assert!(get(reference).is_null());
    assert_eq!(interned_string_count(), 1);
    assert!(!heap_over_limit());
    // SAFETY: No allocation since the call returned.
    assert_eq!(unsafe { string_utf16_slice(new) }, &[66; 1 << 15][..]);
}

static LARGE: ClassMeta = meta("Large", 1 << 20, &[], ptr::null());

/// "All soft references to softly-reachable objects are guaranteed to have been cleared before
/// the virtual machine throws an OutOfMemoryError." A refused allocation takes at most four
/// pressure collections; raising its error runs no further collection.
#[test]
fn a_refused_allocation_clears_within_four_pressure_steps() {
    for (over_threshold, expected) in [(false, 4), (true, 5)] {
        let _heap = Heap::new(0);
        prepare_errors();
        set_heap_max(64 * MIB);
        let ran = raising(|| {
            with_gc(|s| s.gc_threshold = if over_threshold { 0 } else { usize::MAX });
            // SAFETY: A static record.
            assert!(refusing(|| unsafe { jrt_alloc_object(&LARGE) }).is_null());
        });
        assert_eq!(ran, (expected, true), "over threshold: {over_threshold}");
        take_error();
    }
}

/// "All soft references ... cleared before ... an OutOfMemoryError." So it is for a string
/// the heap maximum refuses as it is interned.
#[test]
fn a_refused_interned_string_clears_within_four_pressure_steps() {
    let _heap = Heap::new(0);
    prepare_errors();
    let units = vec![0_u16; MIB];
    let ran = raising(|| {
        set_heap_max(MIB);
        with_gc(|s| s.gc_threshold = usize::MAX);
        assert!(intern_string_utf16(&units).is_null());
    });
    assert_eq!(ran, (4, true));
    take_error();
}

/// "All soft references ... cleared before ... an OutOfMemoryError." Limits and refusals that
/// no allocation on the managed heap met clear them as the error is raised.
#[test]
fn every_other_error_the_runtime_raises_clears_soft_targets_once() {
    static INTS: ClassMeta = ClassMeta {
        elem_size: 4,
        ..meta("[I", 16, &[], ptr::null())
    };
    let raises: [(&str, fn()); 7] = [
        ("array size", || {
            // SAFETY: A static array record.
            assert!(unsafe { jrt_alloc_array(&INTS, i32::MAX) }.is_null());
        }),
        ("string length", || {
            // SAFETY: A refused length calls `fill` not at all.
            let string = unsafe { alloc_string_with(MAX_STRING_LENGTH + 1, |_| unreachable!()) };
            assert!(string.is_null());
        }),
        ("the runtime's own buffer", || {
            assert!(refusing(|| intern_string_utf8("refused")).is_null());
        }),
        ("an interned string's table entry", || {
            assert!(refusing(|| intern_string_utf16(&[1, 2, 3])).is_null());
        }),
        ("a string builder's buffer", || {
            // The handle of a builder whose buffer was refused.
            assert!(crate::jrt_sb_finish(-1).is_null());
        }),
        (
            "a copy for standard output",
            crate::shutdown::refuse_hooked_copy,
        ),
        ("a limit of the machine", || {
            // What a thread that cannot be started raises.
            crate::throw_vm_error(&raw const OOM, "java.lang.OutOfMemoryError", None);
        }),
    ];
    for (name, raise) in raises {
        let _heap = Heap::new(0);
        prepare_errors();
        assert_eq!(raising(raise), (1, true), "{name}");
        take_error();
    }
}

/// Registers references whose referents stay, until the lists have no room for another.
fn fill_lists<const N: usize>(roots: &Roots<N>) {
    while with_gc(|s| s.references.registered.len() < s.references.registered.capacity()) {
        let index = with_gc(|s| s.references.registered.len());
        roots.set(2 * index, weak(&REFERENCE, ptr::null_mut()));
        roots.set(2 * index + 1, get(roots.get(2 * index)));
    }
}

/// "All soft references ... cleared before ... an OutOfMemoryError." A registration that finds
/// no room clears them, and succeeds where that makes the room. Where it does not, the error
/// follows without a second collection.
#[test]
fn a_refused_registration_runs_one_clearing_collection() {
    for soft_target_held in [false, true] {
        let _heap = Heap::new(0);
        prepare_errors();
        let roots = Roots::<16>::new();
        cache(&roots, 14, 64);
        if soft_target_held {
            roots.set(15, get(roots.get(14)));
        }
        fill_lists(&roots);
        roots.set(12, alloc(&REFERENCE));
        roots.set(13, alloc(&NODE));
        let before = collections();
        refusing(|| init(roots.get(12), roots.get(13)));
        assert_eq!(collections() - before, 1, "held: {soft_target_held}");
        if soft_target_held {
            assert!(get(roots.get(12)).is_null());
            take_error();
        } else {
            assert!(get(roots.get(14)).is_null());
            assert_eq!(get(roots.get(12)), roots.get(13));
            assert!(get_pending_exception().is_null());
        }
    }
}

/// "... before the virtual machine throws an OutOfMemoryError." One that the program throws,
/// and throws again at the end of each `finally` and `synchronized` block it leaves, is not
/// the virtual machine's.
#[test]
fn an_error_the_program_throws_runs_no_collection() {
    let _heap = Heap::new(0);
    prepare_errors();
    let roots = Roots::<1>::new();
    let ran = raising(|| {
        roots.set(0, alloc(&OOM));
        for _ in 0..100 {
            // SAFETY: A live, rooted `Throwable`.
            unsafe { crate::jrt_throw(roots.get(0)) };
            take_error();
        }
    });
    assert_eq!(ran, (0, false));
}

/// "... before the virtual machine throws an OutOfMemoryError." The stack walk's error is
/// thrown by the library for the runtime, which clears as it reports the refusal.
#[test]
fn a_stack_walk_without_memory_clears_soft_targets() {
    // One string, "A", then no methods, frames, messages, reports or functions.
    static STREAM: [u8; 8] = [1, 1, b'A', 0, 0, 0, 0, 0];
    static LONGS: ClassMeta = ClassMeta {
        elem_size: 8,
        ..meta("[J", 16, &[], ptr::null())
    };
    let table = crate::frame_format::FrameTable {
        stream: STREAM.as_ptr(),
        stream_len: STREAM.len(),
        funcs: ptr::NonNull::dangling().as_ptr(),
        funcs_len: 0,
    };
    for open in [false, true] {
        let _heap = Heap::new(0);
        prepare_errors();
        let roots = Roots::<2>::new();
        cache(&roots, 0, 64);
        collect_now();
        // SAFETY: A static array record.
        roots.set(1, unsafe { jrt_alloc_array(&LONGS, 16) });
        // Registered after the first collection, which would decode it.
        with_gc(|s| s.collections = 1);
        // SAFETY: The table is static, and the heap's reset ends its registration.
        unsafe { crate::stack_trace::jrt_init_frame_table(&table) };
        let before = collections();
        refusing(|| {
            if open {
                let buffer = roots.get(1);
                // SAFETY: A `long[]` of more than the header's elements.
                let opened = unsafe { crate::stack_trace::jrt_stack_walk_open(buffer) };
                assert_eq!(opened, 0);
            } else {
                assert_eq!(crate::stack_trace::jrt_stack_walk_caller(), -2);
            }
        });
        assert_eq!(collections() - before, 1, "open: {open}");
        assert!(get(roots.get(0)).is_null(), "open: {open}");
    }
}

mod model;

/// Request latency and eviction batches under a growing strong working set.
#[test]
#[cfg_attr(miri, ignore = "cache pressure measurement")]
fn soft_request_measurement() {
    let _heap = Heap::new(0);
    set_heap_max(64 * MIB);
    let roots = Roots::<130>::new();
    let mut times = Vec::new();
    let mut misses = 0;
    let mut checksum = 0_u64;
    let mut batches = Vec::new();
    let mut collection_misses = Vec::new();
    let mut previous_collection = collections();
    let mut previous_misses = 0;
    for round in 0..24 {
        if round % 4 == 0 {
            roots.set(128, ptr::null_mut());
            collect_now();
            roots.set(128, buffer((8 + round * 2) * MIB));
        }
        let before = misses;
        for request in 0..4096 {
            let start = std::time::Instant::now();
            // Most requests use a hot quarter of the cache.
            let index = if request % 8 == 0 {
                request / 8 % 128
            } else {
                request % 32
            };
            let reference = roots.get(index);
            if reference.is_null() || get(reference).is_null() {
                misses += 1;
                for work in 0..20000_u64 {
                    std::hint::black_box(work.wrapping_add(13).rotate_left(3));
                }
                roots.set(index, alloc(&SOFT));
                roots.set(129, buffer(256 << 10));
                init(roots.get(index), roots.get(129));
                roots.set(129, ptr::null_mut());
            }
            checksum = checksum.wrapping_add(index as u64);
            if request == 4095 {
                collect_now();
            }
            times.push(start.elapsed().as_nanos());
            let current = collections();
            if current != previous_collection {
                collection_misses.push((
                    previous_collection + 1,
                    current,
                    misses - previous_misses,
                ));
                previous_collection = current;
                previous_misses = misses;
            }
        }
        batches.push((
            round,
            misses - before,
            (0..128)
                .filter(|&i| !roots.get(i).is_null() && refers_to_null(roots.get(i)))
                .count(),
        ));
    }
    times.sort_unstable();
    println!(
        "requests median={} p99={} p999={} max={} misses={misses} checksum={checksum} batches={batches:?} collection_misses={collection_misses:?}",
        times[times.len() / 2],
        times[times.len() * 99 / 100],
        times[times.len() * 999 / 1000],
        times[times.len() - 1]
    );
}

#[test]
#[cfg_attr(miri, ignore = "100000 reference measurement")]
fn soft_many_measurement() {
    let _heap = Heap::new(0);
    let roots = Roots::<100000>::new();
    for i in 0..100000 {
        roots.set(i, weak(&SOFT, ptr::null_mut()));
    }
    let start = std::time::Instant::now();
    collect_now();
    println!("soft_many collection_ns={}", start.elapsed().as_nanos());
    let start = std::time::Instant::now();
    for _ in 0..10 {
        for i in 0..100000 {
            std::hint::black_box(get(roots.get(i)));
        }
    }
    println!("soft_many million_get_ns={}", start.elapsed().as_nanos());
}

fn refers_to_null(reference: *mut JrtObjectHeader) -> bool {
    // SAFETY: The benchmark supplies a rooted live reference.
    unsafe { jrt_reference_refers_to(reference, ptr::null_mut()) != 0 }
}

#[test]
#[cfg_attr(miri, ignore = "cache fill measurement")]
fn collections_while_a_cache_fills_a_heap_maximum() {
    const MIB: usize = 1 << 20;
    for (entry, garbage) in [
        (64_usize << 10, 0_usize),
        (64 << 10, 64 << 10),
        (64 << 10, 1 << 20),
        (64 << 10, 16 << 20),
        (1000, 1000),
        (1000, 100_000),
    ] {
        let _heap = Heap::new(0);
        set_heap_max(64 * MIB);
        let roots = Roots::<4>::new();
        let start = collections();
        let mut allocated = 0_usize;
        let mut entries = 0;
        let mut largest = 0;
        let mut fills = 0;
        // Three fills, or 2 GiB.
        while allocated < 2048 * MIB && fills < 3 {
            roots.set(1, alloc(&SOFT_HOLDER));
            store(roots.get(1), 32, roots.get(0));
            roots.set(0, roots.get(1));
            roots.set(2, buffer(entry));
            init(roots.get(1), roots.get(2));
            roots.set(2, ptr::null_mut());
            if roots.get(3).is_null() {
                // The first entry of this fill: when it is cleared, all were.
                roots.set(3, roots.get(1));
            }
            entries += 1;
            allocated += entry;
            let mut left = garbage;
            while left > 0 {
                buffer(1000);
                left = left.saturating_sub(1000);
                allocated += 1000;
            }
            largest = largest.max(with_gc(|s| s.live_after));
            if get(roots.get(3)).is_null() {
                fills += 1;
                roots.set(0, ptr::null_mut());
                roots.set(3, ptr::null_mut());
            }
        }
        println!(
            "review_fill entry={entry} garbage_per_entry={garbage} entries={entries} \
             allocated_mib={} collections={} largest_live_after_mib={:.1} fills={fills}",
            allocated / MIB,
            collections() - start,
            largest as f64 / MIB as f64,
        );
    }
}

/// The last ordinary collection left whole regions in the pool. A large object
/// can use that room without reducing the soft budget.
#[test]
fn empty_slabs_make_room_before_a_soft_cache_shrinks() {
    let _heap = Heap::new(0);
    let roots = Roots::<4>::new();
    set_heap_max(8 * MIB);
    for i in 0..3 {
        cache(&roots, i, MIB);
    }
    with_gc(|s| s.gc_threshold = usize::MAX);
    for _ in 0..3 * SLABS_PER_REGION * (SLAB_SIZE / 4096) {
        buffer(4000);
    }
    collect_now();
    assert!(with_gc(|s| s.empty_count >= SLABS_PER_REGION));
    let before = collections();
    roots.set(3, buffer(2 * MIB));
    assert_eq!(collections(), before);
    for i in 0..3 {
        assert!(!refers_to_null(roots.get(i)));
    }
    assert!(!heap_over_limit());
}

/// Fill three regions with cache entries in the 4096-byte size class. The
/// allocation needs some of their space, but not a strong-only collection.
#[test]
fn pressure_uses_slabs_emptied_by_the_previous_step() {
    let _heap = Heap::new(0);
    const ENTRIES: usize = 3 * SLABS_PER_REGION * (SLAB_SIZE / 4096);
    let roots = Roots::<ENTRIES>::new();
    set_heap_max(8 * MIB);
    with_gc(|s| s.gc_threshold = usize::MAX);
    for i in 0..ENTRIES {
        cache(&roots, i, 4000);
    }
    assert_eq!(with_gc(|s| s.empty_count), 0);
    let before = collections();
    buffer(4 * MIB);
    let left = (0..ENTRIES)
        .filter(|&i| !refers_to_null(roots.get(i)))
        .count();
    assert!((1..PRESSURE_STEPS as usize).contains(&(collections() - before)));
    assert!(left > 0 && left < ENTRIES);
    assert!(!heap_over_limit());
}

#[test]
fn a_get_after_a_successful_pressure_retry_is_used_by_the_next_collection() {
    let _heap = Heap::new(0);
    set_heap_max(64 * MIB);
    let roots = Roots::<5>::new();
    for i in 0..4 {
        cache(&roots, i, 4 * MIB);
        collect_now();
    }
    with_gc(|s| s.gc_threshold = usize::MAX);
    let before = collections();
    roots.set(4, buffer(48 * MIB));
    assert!(collections() > before);
    assert!(collections() - before <= PRESSURE_STEPS as usize);
    assert_eq!(with_gc(|s| s.references.pressure), 0);
    let survivor = (0..4).find(|&i| !refers_to_null(roots.get(i))).unwrap();
    let target = get(roots.get(survivor));
    roots.set(4, ptr::null_mut());
    let strong = 4 * counted_size(GC_HEADER_SIZE + 32);
    let block = counted_size(GC_HEADER_SIZE + 4 * MIB);
    with_gc(|s| s.heap_max = strong + block * SOFT_SHARE);
    collect_now();
    assert_eq!(get(roots.get(survivor)), target);
    assert_eq!((0..4).filter(|&i| !refers_to_null(roots.get(i))).count(), 1);
}

#[test]
fn an_oversized_recent_entry_does_not_discard_an_older_entry_that_fits() {
    let _heap = Heap::new(0);
    let roots = Roots::<2>::new();
    cache(&roots, 0, 4096);
    collect_now();
    cache(&roots, 1, 8192);
    let strong = 2 * counted_size(GC_HEADER_SIZE + 32);
    let block = counted_size(GC_HEADER_SIZE + 4096);
    with_gc(|s| s.heap_max = strong + block * SOFT_SHARE);
    collect_now();
    assert!(!refers_to_null(roots.get(0)));
    assert!(refers_to_null(roots.get(1)));
    assert_eq!(with_gc(|s| s.references.soft_bytes), block);
}

/// Entries that lead to the same data, too large to keep, walk it only a few times. What is left
/// then goes, so the time stays in proportion to the heap.
#[test]
fn entries_that_share_oversized_data_are_not_all_walked() {
    const ENTRIES: usize = 2_000;
    const CHAIN: usize = 2_000;
    let _heap = Heap::new(0);
    let roots = Roots::<{ ENTRIES + 2 }>::new();
    let mut head = buffer(1 << 20);
    for _ in 0..CHAIN {
        let next = with_gc_roots([head, head], |_| alloc(&NODE));
        store(next, 8, head);
        head = next;
        roots.set(ENTRIES, head);
    }
    // The oldest entry would fit, but it comes after all the others.
    cache(&roots, ENTRIES + 1, 64);
    collect_now();
    for i in 0..ENTRIES {
        roots.set(i, alloc(&SOFT));
        init(roots.get(i), head);
    }
    roots.set(ENTRIES, ptr::null_mut());
    let strong = ENTRIES * counted_size(GC_HEADER_SIZE + 32);
    with_gc(|s| s.heap_max = strong + (1 << 20));
    WALKED.set(0);
    collect_now();
    assert!((0..ENTRIES).all(|i| refers_to_null(roots.get(i))));
    assert!(refers_to_null(roots.get(ENTRIES + 1)));
    let chains = WALKED.get() / CHAIN;
    assert!((1..40).contains(&chains), "walked {chains} times");
}

/// References that wait for their queue cost nothing at each entry.
#[test]
fn waiting_references_are_not_looked_at_for_every_entry() {
    const EACH: usize = 1_000;
    let _heap = Heap::new(0);
    let roots = Roots::<{ 2 * EACH + 1 }>::new();
    let queue = alloc(&NODE);
    roots.set(2 * EACH, queue);
    for i in 0..EACH {
        roots.set(i, weak(&REFERENCE, queue));
    }
    collect_now();
    assert_eq!(lists().1, EACH);
    for i in EACH..2 * EACH {
        cache(&roots, i, 64);
    }
    WALKED.set(0);
    collect_now();
    assert!((EACH..2 * EACH).all(|i| !refers_to_null(roots.get(i))));
    assert_eq!(lists().1, EACH);
    assert!(WALKED.get() <= 2 * EACH, "{} objects", WALKED.get());
}

/// An entry that doesn't fit gives back only its own marks, not those of strong data or of an
/// entry that was kept before it.
#[test]
fn an_entry_that_does_not_fit_leaves_shared_objects_marked() {
    let _heap = Heap::new(0);
    let roots = Roots::<6>::new();
    let strong_child = alloc(&NODE);
    roots.set(0, strong_child);
    // Each older entry reaches a shared object first and then a buffer that is too large.
    for i in [1, 2] {
        roots.set(i, alloc(&SOFT));
        roots.set(5, alloc(&SOFT_HOLDER));
        store(roots.get(5), 32, buffer(1 << 16));
        init(roots.get(i), roots.get(5));
    }
    roots.set(5, ptr::null_mut());
    collect_now();
    let newer = weak(&SOFT, ptr::null_mut());
    roots.set(3, newer);
    let kept = get(newer);
    let shared = alloc(&NODE);
    store(kept, 8, shared);
    // SAFETY: A live reference holds its referent at this offset.
    let [first, second] = [1, 2].map(|i| unsafe { fields(roots.get(i)).0 });
    store(first, 16, strong_child);
    store(second, 16, shared);
    let node = counted_size(GC_HEADER_SIZE + 16);
    let strong = 3 * counted_size(GC_HEADER_SIZE + 32) + node;
    with_gc(|s| s.heap_max = strong + (1 << 14) * SOFT_SHARE);
    collect_now();
    assert_eq!(get(newer), kept);
    assert!(refers_to_null(roots.get(1)) && refers_to_null(roots.get(2)));
    assert_eq!(slot_state(shared), SLOT_UNMARKED);
    assert_eq!(slot_state(strong_child), SLOT_UNMARKED);
    assert_eq!(slot_state(first), SLOT_FREE);
    assert_eq!(slot_state(second), SLOT_FREE);
}

/// Without a maximum, an entry whose log can't grow goes, a small one stays, and many such
/// entries together walk no more than the heap holds.
#[test]
fn entries_whose_log_cannot_grow_are_rolled_back_and_not_all_walked() {
    const ENTRIES: usize = 4_000;
    const ROOM: usize = 64;
    let _heap = Heap::new(0);
    let roots = Roots::<{ ENTRIES + 2 }>::new();
    let mut head = ptr::null_mut();
    for _ in 0..4 * ROOM {
        let next = alloc(&NODE);
        store(next, 8, head);
        head = next;
        roots.set(ENTRIES, head);
    }
    for i in 0..ENTRIES {
        roots.set(i, alloc(&SOFT));
        init(roots.get(i), head);
    }
    roots.set(ENTRIES, ptr::null_mut());
    collect_now();
    cache(&roots, ENTRIES + 1, 64);
    let backing = with_gc(|s| {
        s.heap_max = usize::MAX;
        s.mark_stack = Vec::with_capacity(ROOM);
        s.backing_bytes()
    });
    WALKED.set(0);
    refusing(collect_now);
    assert!((0..ENTRIES).all(|i| refers_to_null(roots.get(i))));
    assert!(!refers_to_null(roots.get(ENTRIES + 1)));
    assert_eq!(slot_state(head), SLOT_FREE);
    let walked = WALKED.get() * counted_size(GC_HEADER_SIZE + 16);
    assert!(WALKED.get() >= ROOM, "no entry was walked");
    assert!(walked <= 2 * backing, "walked {walked} bytes of {backing}");
}

/// What a waiting reference holds softly goes when only a soft reference keeps its queue.
#[test]
fn a_soft_reference_held_by_a_waiting_one_is_cleared() {
    let _heap = Heap::new(0);
    let roots = Roots::<3>::new();
    let queue = alloc(&NODE);
    roots.set(0, queue);
    let waiting = weak(&SOFT_HOLDER, queue);
    roots.set(1, waiting);
    with_gc(|s| s.references.clear_soft = true);
    collect_now();
    assert_eq!(lists().1, 1);
    with_gc(|s| s.references.clear_soft = false);
    let inner = weak(&SOFT, ptr::null_mut());
    store(waiting, 32, inner);
    roots.set(2, alloc(&SOFT));
    init(roots.get(2), queue);
    roots.set(0, ptr::null_mut());
    roots.set(1, ptr::null_mut());
    collect_now();
    assert_eq!(get(roots.get(2)), queue);
    assert_eq!(slot_state(waiting), SLOT_UNMARKED);
    assert_eq!(slot_state(inner), SLOT_UNMARKED);
    assert!(refers_to_null(inner));
}

/// The log of a large entry isn't kept when no smaller stack can be had in its place.
#[test]
fn a_large_log_does_not_outlive_a_collection_without_memory() {
    let _heap = Heap::new(0);
    collect_now();
    with_gc(|s| {
        s.heap_max = 64 << 20;
        s.mark_stack = Vec::with_capacity((4 << 20) / 8);
    });
    refusing(collect_now);
    assert_eq!(with_gc(|s| s.mark_stack.capacity()), 0);
}
