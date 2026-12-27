//! Tasks: Java threads that the one OS thread runs in turn, each on a stack of its own.
//!
//! The scheduler's state machine (`sched`) decides which task runs; this module gives each task a
//! stack and switches between them. A switch saves the callee-saved registers and the
//! floating-point settings on the outgoing stack, swaps the stack pointer, and swaps the
//! collector's per-stack state (`gc::StackState`) and the debug build's runtime-entry stack. The
//! collector walks every suspended stack from the frame that called the switch up to the stack's
//! top.
//!
//! Java `main` runs on the OS thread's own stack, as task `main`. That stack is also where the
//! process ends: a task whose scheduling decision is to exit switches to it, and `exit` runs
//! there, so no destructor ever frees a stack that is running. After `main` returns, the OS stack
//! keeps scheduling until the process ends. The state lives in a static, which nothing destroys
//! at exit.
//!
//! A program that can start a task registers the task runner at startup, which installs
//! [`cooperative`]. From then on `exit`, `halt`, signals and the end of `main` go through the
//! scheduler. Every program that can register a shutdown hook is such a program. A program that cannot start one never links this module.
//!
//! Each task but `main` and the hooks' task runs a started `Thread`, which its record holds from
//! the start. In a program that can start tasks, the hooks' task starts each shutdown hook's
//! `Thread` as a task of its own and ends.

use std::{
    cell::UnsafeCell,
    io::Write,
    mem::MaybeUninit,
    ptr,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    gc::{self, JrtObjectHeader, StackState, TaskRoot},
    limits, poller, proof_checks,
    sched::{
        Clock, HookId, IdsExhausted, InitKey, InitStart, Nanos, Next, NotOwner, ObjRef, Outcome,
        Scheduler, ShutdownCause, Stop, TaskRef, Timeout, WaitFor, Waiting, Wake, tag_of,
    },
    shutdown::{self, TransferStep, Wait},
    stack_trace,
    throw_guard::{self, TaskEntries},
};

use crate::{poller::Direction, sched::IoWait};

// The thin word's limit and count position, which compiled code's inline monitor paths use.
pub use crate::sched::{THIN_COUNT_SHIFT, THIN_MAX};

/// Finished stacks kept for reuse. Past this many, a finished task's stack is unmapped.
const POOL_CAP: usize = 16;

/// The bytes above a task's first frame that its entry path uses: the preset registers, the
/// trampoline's call and `task_main`'s own frame. The limit lies the requested size below that
/// frame, so the mapping holds this much more.
const TOP_SLACK: usize = 16 * 1024;

/// What the runtime does differently in a program that can start tasks. The fields are the
/// paths that change; [`cooperative`] gives them once the task runner is registered.
///
/// The fields keep their declared order, so replacing one moves no other.
#[repr(C)]
pub struct Cooperative {
    pub(crate) roots: fn(&mut dyn FnMut(TaskRoot)),
    pub(crate) exit: fn(i32) -> !,
    pub(crate) halt: fn(i32) -> !,
    /// Waits in a program that can register a hook, and may let other tasks run.
    pub(crate) hook_wait: Option<fn(Wait)>,
    pub(crate) main_returned: fn(i32) -> i32,
    /// `System.identityHashCode` of the object `obj`, whose header word is a lock.
    pub(crate) identity_hash: fn(*const JrtObjectHeader, &mut u32) -> u32,
    /// No path. It keeps the place of the fields after it.
    reserved: usize,
    pub(crate) set_current_thread: fn(*mut JrtObjectHeader),
    /// Begins the initialization of the class whose record is at the address, as
    /// `Scheduler::init_begin` does, and returns once the running task may test its state again.
    pub(crate) init_begin: fn(usize) -> InitStart,
    /// Ends it, waking every task that waits for it.
    pub(crate) init_end: fn(usize),
    /// How many objects the tasks hold by thin locks, which the collector must keep.
    pub(crate) thin_locks: fn() -> u32,
    /// Begins the shutdown for a signal in a program that can register a hook, without
    /// switching tasks.
    pub(crate) hook_begin: Option<fn(i32)>,
    /// Counts the transfers on each descriptor in a program that can register a hook, so that
    /// a close waits for them.
    pub(crate) hook_transfer: Option<fn(TransferStep) -> bool>,
}

/// The task paths. Only a program that can start a task names this table, when it registers the
/// task runner, so in any other program the linker drops it and the code it points to. The
/// runtime never names it, because the optimizer would then turn every call through
/// [`cooperative`] into a direct call and keep that code in every program.
#[unsafe(no_mangle)]
pub static JRT_TASK_PATHS: Cooperative = Cooperative {
    roots: for_each_root,
    exit,
    halt,
    hook_wait: None,
    main_returned,
    identity_hash,
    reserved: 0,
    set_current_thread,
    init_begin,
    init_end,
    thin_locks,
    hook_begin: None,
    hook_transfer: None,
};

static COOPERATIVE: AtomicPtr<Cooperative> = AtomicPtr::new(ptr::null_mut());

/// The task paths, in a program that registered the task runner.
pub(crate) fn cooperative() -> Option<&'static Cooperative> {
    // SAFETY: The pointer is null or one of the two static tables, which live as long as the
    // program.
    unsafe { COOPERATIVE.load(Ordering::Relaxed).as_ref() }
}

struct Global(UnsafeCell<Option<Tasks>>);

// SAFETY: One OS thread at a time runs Java code and the runtime ("process-wide runtime state"
// in AGENTS.md); tests serialize on `TEST_LOCK` or `JIT_EXEC_LOCK`.
unsafe impl Sync for Global {}

static TASKS: Global = Global(UnsafeCell::new(None));

/// Set while a `with_tasks` closure runs. No closure switches, so it is clear at every switch.
static BORROWED: AtomicBool = AtomicBool::new(false);

/// The running task's thin word for a lock held once. Compiled code's inline `monitorenter`
/// stores it into an unlocked word, its inline `monitorexit` clears a word equal to it, and both
/// tell a re-entered lock of this task by the word's distance from it.
#[unsafe(no_mangle)]
pub static JRT_MONITOR_TAG: AtomicU32 = AtomicU32::new(tag_of(0));

/// How many objects the running task holds by a thin lock. Compiled code's inline paths add and
/// subtract 1; the scheduler keeps the count of a task that is not running.
#[unsafe(no_mangle)]
pub static JRT_THIN_LOCKS: AtomicU32 = AtomicU32::new(0);

/// The running task's `Thread`, which compiled code loads: null in the OS stack's and a task's
/// context before the thread first asks, in the hooks' task, and once a task has ended.
///
/// It copies the running context's slot ([`Tasks::thread_slot`]), which the collector roots, so
/// it is not a root itself. Whatever changes the running context or its slot writes it:
/// [`set_current_thread`], [`Tasks::prepare_switch`], [`end_task`] and [`reset`].
#[unsafe(no_mangle)]
pub static JRT_CURRENT_THREAD: AtomicPtr<JrtObjectHeader> = AtomicPtr::new(ptr::null_mut());

/// The status a deadlock report ends the process with.
const DEADLOCK_STATUS: i32 = 1;

fn with_tasks<R>(f: impl FnOnce(&mut Tasks) -> R) -> R {
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            BORROWED.store(false, Ordering::Relaxed);
        }
    }
    // A load and a store, not a swap: one thread runs the runtime, and a swap is a locked
    // instruction on every switch.
    assert!(
        !BORROWED.load(Ordering::Relaxed),
        "the scheduler is borrowed once at a time"
    );
    BORROWED.store(true, Ordering::Relaxed);
    let _release = Release;
    // SAFETY: One thread runs the runtime (see `Global`), and the flag shows no other borrow is
    // live.
    let tasks = unsafe { (*TASKS.0.get()).as_mut() }
        .expect("a program that starts tasks registers the task runner");
    // The running task changes only inside a closure, so moving its lock state in and out here
    // gives every decision the count compiled code kept, and every switch the next task's.
    tasks
        .sched
        .load_thin_locks(JRT_THIN_LOCKS.load(Ordering::Relaxed));
    let result = f(&mut *tasks);
    match tasks.sched.running_locks() {
        Some((tag, count)) => {
            JRT_MONITOR_TAG.store(tag, Ordering::Relaxed);
            JRT_THIN_LOCKS.store(count, Ordering::Relaxed);
        }
        None => JRT_THIN_LOCKS.store(0, Ordering::Relaxed),
    }
    result
}

fn identity_hash(obj: *const JrtObjectHeader, word: &mut u32) -> u32 {
    with_tasks(|tasks| {
        tasks
            .sched
            .identity_hash(ObjRef(obj as usize), word, gc::next_identity_hash)
    })
}

fn set_current_thread(thread: *mut JrtObjectHeader) {
    with_tasks(|t| *t.thread_slot() = thread);
    JRT_CURRENT_THREAD.store(thread, Ordering::Relaxed);
}

fn thin_locks() -> u32 {
    with_tasks(|t| t.sched.thin_locks())
}

fn init_begin(record: usize) -> InitStart {
    let (start, blocked) = with_tasks(|t| {
        let start = t.sched.init_begin(InitKey(record));
        (start, (start == InitStart::Blocked).then(|| t.decide()))
    });
    if let Some(to) = blocked {
        assert_eq!(
            block_on(to),
            Wake::InitEnded,
            "a class's waiter wakes only when its initialization ends"
        );
    }
    start
}

fn init_end(record: usize) {
    with_tasks(|t| t.sched.init_end(InitKey(record)));
}

/// The OS thread's slot and every task record slot, including empty ones.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_live_thread_slots() -> i64 {
    if cooperative().is_none() {
        return 0;
    }
    with_tasks(|tasks| {
        i64::try_from(tasks.records.len() + 1).expect("task slots fit in a Java long")
    })
}

/// The Java thread held by a task slot, or null for an internal or empty slot.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_live_thread_slot(slot: i64) -> *mut JrtObjectHeader {
    if cooperative().is_none() {
        return ptr::null_mut();
    }
    let index = usize::try_from(slot).expect("Java queries a nonnegative task slot");
    with_tasks(|tasks| {
        if index == 0 {
            return tasks.os.thread;
        }
        tasks
            .records
            .get(index - 1)
            .and_then(Option::as_ref)
            .map_or(ptr::null_mut(), |record| record.thread)
    })
}

/// Sets the running task's `Thread`. Only a program that keeps one for each task calls it.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_set_current_thread(thread: *mut JrtObjectHeader) {
    let paths = cooperative().expect("only a program with tasks keeps a thread for each task");
    (paths.set_current_thread)(thread);
}

pub(crate) struct Monotonic;

impl Clock for Monotonic {
    fn now(&self) -> Nanos {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // The read fails for no argument that this one gives.
        let read = crate::waits::clock(&mut now);
        assert_eq!(read, 0);
        let secs = u64::try_from(now.tv_sec).expect("the monotonic clock is not negative");
        let nanos = u64::try_from(now.tv_nsec).expect("nanoseconds are not negative");
        secs.saturating_mul(1_000_000_000).saturating_add(nanos)
    }
}

fn page_size() -> usize {
    // SAFETY: `sysconf` has no preconditions.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .expect("the page size is positive")
}

/// Address space a start leaves for the heap: one region of slabs, and the tables beside it.
const HEAP_ROOM: usize = 2 * gc::SLAB_REGION_SIZE;

/// A task's stack: one mapping whose lowest page is a guard.
///
/// One guard page is enough only because of the floor margin ([`Shape`]). Cranelift emits no
/// stack probes, and task stacks usually lie next to each other, so a frame larger than a page
/// that started near the guard could skip it and write into the neighbouring stack with no fault.
/// The floor margin holds the deepest stack below a check that passed, and `RUNTIME_STACK`
/// below that, so no frame starts that close. A frame that can run below the margin needs probes
/// or more guard pages.
struct Stack {
    base: *mut u8,
    len: usize,
    page: usize,
}

impl Stack {
    /// Maps `len` bytes, guard included. `None` when the system refuses the mapping or the
    /// guard.
    fn map(len: usize, page: usize) -> Option<Stack> {
        // SAFETY: An anonymous private mapping with no address hint has no preconditions.
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | crate::platform::TASK_MAP_FLAGS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return None;
        }
        #[cfg(test)]
        tests::MAPPED.fetch_add(1, Ordering::Relaxed);
        let stack = Stack {
            base: base.cast(),
            len,
            page,
        };
        #[cfg(jrt_asan)]
        // SAFETY: The range is this mapping's usable part, unregistered when it is unmapped.
        unsafe {
            asan::__lsan_register_root_region(
                ptr::with_exposed_provenance(stack.low()),
                stack.top() - stack.low(),
            );
        }
        // SAFETY: The first page lies inside the mapping just made.
        let guarded = unsafe { libc::mprotect(base, page, libc::PROT_NONE) };
        // Dropping `stack` unmaps it.
        (guarded == 0).then_some(stack)
    }

    /// Maps a new task's stack. Under an address-space limit it also needs [`HEAP_ROOM`] left
    /// over, or a program that catches the refusal could not make the objects to report it.
    fn map_beside_heap(len: usize, page: usize) -> Option<Stack> {
        let stack = Stack::map(len, page)?;
        if crate::limits::address_space_limited() {
            // SAFETY: An anonymous private mapping with no address hint has no preconditions.
            let room = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    HEAP_ROOM,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if room == libc::MAP_FAILED {
                return None;
            }
            // SAFETY: The range is the mapping just made, which nothing uses.
            assert_eq!(unsafe { libc::munmap(room, HEAP_ROOM) }, 0);
        }
        Some(stack)
    }

    /// The lowest usable address, just above the guard page.
    fn low(&self) -> usize {
        self.base.addr() + self.page
    }

    fn top(&self) -> usize {
        self.base.addr() + self.len
    }

    /// Clears what frames that never returned left in the sanitizer's view of the stack, before
    /// another task uses it or it is unmapped.
    fn forget_frames(&self) {
        #[cfg(jrt_asan)]
        // SAFETY: The range is this mapping's usable part, which no running frame uses.
        unsafe {
            asan::__asan_unpoison_memory_region(
                ptr::with_exposed_provenance(self.low()),
                self.top() - self.low(),
            );
        }
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        self.forget_frames();
        #[cfg(jrt_asan)]
        // SAFETY: `map` registered this range.
        unsafe {
            asan::__lsan_unregister_root_region(
                ptr::with_exposed_provenance(self.low()),
                self.top() - self.low(),
            );
        }
        // SAFETY: `base` and `len` describe a mapping `map` made, which no task runs on.
        let unmapped = unsafe { libc::munmap(self.base.cast(), self.len) };
        assert_eq!(unmapped, 0);
    }
}

/// The sizes every task stack shares, fixed by the armed stack size and the program's largest
/// checked frame.
#[derive(Clone, Copy, Debug)]
struct Shape {
    /// Java's depth: the limit lies this far below a task's first frame, as `main`'s does.
    size: usize,
    /// The floor lies this far above the guard. It holds the deepest stack below a check that
    /// passed, and `RUNTIME_STACK` below that.
    floor_margin: usize,
    /// The limit lies at least this far above the guard: the floor margin, and the room reserve
    /// scopes use above the floor.
    limit_margin: usize,
    /// The whole mapping, guard included.
    map_len: usize,
}

impl Shape {
    /// `None` when the sizes overflow.
    fn new(size: usize, below_check: usize, page: usize) -> Option<Shape> {
        let floor_margin = below_check
            .checked_add(limits::RUNTIME_STACK)?
            .max(limits::MIN_STACK_FLOOR)
            .max(limits::STACK_RESERVE / 4)
            .checked_next_multiple_of(16)?;
        let limit_margin =
            floor_margin.checked_add(limits::STACK_RESERVE - limits::STACK_RESERVE / 4)?;
        let usable = TOP_SLACK
            .checked_add(size)?
            .checked_add(limit_margin)?
            .checked_next_multiple_of(page)?;
        Some(Shape {
            size,
            floor_margin,
            limit_margin,
            map_len: usable.checked_add(page)?,
        })
    }
}

/// Where a context runs: the OS thread's stack, or a task's. `Ended` is a task that has ended and
/// is switching away for good. Its id is free once the scheduler has ended it, so the switch can
/// go to a new task with the same id, such as the hooks' task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ctx {
    Os,
    Task(u32),
    Ended,
}

#[derive(Clone, Copy)]
enum Body {
    /// Runs `Thread.__jrtRun(thread)` for the task's `Thread`.
    Thread,
    /// Runs the shutdown hooks.
    Hooks,
    #[cfg(test)]
    Test(fn()),
}

/// What a context keeps while it is suspended.
struct Saved {
    /// The stack pointer it resumes at. Its callee-saved registers lie above it.
    sp: usize,
    gc: StackState,
    entries: TaskEntries,
    #[cfg(jrt_asan)]
    fake_stack: *mut std::ffi::c_void,
}

impl Saved {
    const FRESH: Saved = Saved {
        sp: 0,
        gc: StackState::FRESH,
        entries: TaskEntries::NONE,
        #[cfg(jrt_asan)]
        fake_stack: ptr::null_mut(),
    };
}

struct Record {
    task: TaskRef,
    stack: Stack,
    saved: Saved,
    /// Whether it has run, so its stack has frames.
    started: bool,
    body: Body,
    /// Its limit, set when it starts.
    limit: usize,
    /// Its `Thread`: the one it runs, or for the hooks' task the hook that is running.
    thread: *mut JrtObjectHeader,
}

struct Os {
    saved: Saved,
    /// The task the OS stack runs until `main` ends.
    main: Option<TaskRef>,
    /// `main`'s `Thread`, made when it first asks for one.
    thread: *mut JrtObjectHeader,
    /// The OS stack's extent, as the sanitizer reported it when the first task arrived.
    #[cfg(jrt_asan)]
    bounds: (usize, usize),
}

struct Tasks {
    sched: Scheduler<Monotonic>,
    /// Each started task that has not ended, by id. Boxed, so a suspended task's saved state
    /// keeps its address while other tasks start and end.
    records: Vec<Option<Box<Record>>>,
    os: Os,
    current: Ctx,
    pool: Vec<Stack>,
    /// Stacks kept for the shutdown dispatcher and the registered hooks only.
    hook_stacks: Vec<Stack>,
    /// The stack of the task that ended last, which the next context to run puts away, because
    /// no task can free the stack it runs on.
    dead: Option<Stack>,
    runner: unsafe extern "C" fn(*mut JrtObjectHeader),
    thread_fields: ThreadFields,
    /// The deepest stack compiled code uses below a stack check that passed.
    below_check: usize,
    shape: Option<Shape>,
    page: usize,
    /// The status the process ends with, once decided.
    ending: Option<i32>,
    /// [`gc::heap_mark`] as the last collection a `ReferenceQueue.remove` made left it.
    collect_mark: (usize, usize),
    /// Where a departing task's stack pointer goes, since nothing resumes it.
    graveyard_sp: usize,
    /// Whether the context that just arrived came from the OS stack.
    #[cfg(jrt_asan)]
    arrived_from_os: bool,
    high_water: Option<high_water::Watch>,
    /// The floating-point settings the process started with, as `switch_stacks` saves them.
    /// Every new task starts with them, whatever the thread that started it has set.
    start_fp_control: usize,
}

/// Records the method a new task runs and the program's deepest stack below a passing check,
/// and makes this a program whose `exit`, `halt`, signals and end go through `paths`. The
/// synthesized `main` calls this first in a program that can start a task.
///
/// # Safety
/// `runner` must be the compiled `Thread.__jrtRun(Thread)`, and live as long as the program.
/// `paths` must be [`JRT_TASK_PATHS`], and `name_offset` and `tid_offset` the offsets of
/// `Thread.name` and `Thread.tid` in the program's layout.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_set_task_runner(
    runner: *const (),
    below_check: usize,
    paths: *const Cooperative,
    name_offset: usize,
    tid_offset: usize,
) {
    // SAFETY: The caller passes the compiled `Thread.__jrtRun(Thread)`.
    let runner = unsafe {
        std::mem::transmute::<*const (), unsafe extern "C" fn(*mut JrtObjectHeader)>(runner)
    };
    let sched = Scheduler::new(Monotonic);
    let main = sched.main();
    let tasks = Tasks {
        sched,
        records: Vec::new(),
        os: Os {
            saved: Saved::FRESH,
            main: Some(main),
            thread: ptr::null_mut(),
            #[cfg(jrt_asan)]
            bounds: (0, 0),
        },
        current: Ctx::Os,
        pool: Vec::new(),
        hook_stacks: Vec::new(),
        dead: None,
        runner,
        thread_fields: ThreadFields {
            name: name_offset,
            tid: tid_offset,
        },
        below_check,
        shape: None,
        page: page_size(),
        ending: None,
        collect_mark: (0, 0),
        graveyard_sp: 0,
        #[cfg(jrt_asan)]
        arrived_from_os: false,
        high_water: high_water::Watch::from_env(),
        start_fp_control: fp_control(),
    };
    // SAFETY: Startup runs before any task, on the one thread that runs the runtime.
    let slot = unsafe { &mut *TASKS.0.get() };
    assert!(slot.is_none(), "the task runner is registered once");
    *slot = Some(tasks);
    COOPERATIVE.store(paths.cast_mut(), Ordering::Relaxed);
}

/// Starts a task that runs `thread`, at the tail of the ready queue, and returns its handle
/// ([`TaskRef::handle`]). The task is a daemon when `daemon` is 1, and starts with its interrupt
/// status set when `interrupted` is 1. The caller keeps running. Throws `OutOfMemoryError` when
/// the system refuses the task a stack or every task id is in use, before anything about the
/// task is published.
///
/// # Safety
/// `thread` must be a live, non-null `Thread` that has not started.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_thread_start(
    thread: *mut JrtObjectHeader,
    daemon: i32,
    interrupted: i32,
) -> i64 {
    let _entry = crate::throw_guard::enter_runtime_entry!(jrt_thread_start);
    assert!(!thread.is_null(), "Thread.start passes itself");
    let started =
        with_tasks(|t| t.start(Body::Thread, thread, daemon != 0, interrupted != 0, false));
    start_result(started)
}

/// `Scheduler.startHook`: starts the shutdown hook `thread` as a task that the end of the process
/// waits for. The hooks' task calls it once the shutdown has begun. Ends the process when the
/// task cannot start, as the JVM fails to start a hook's thread.
///
/// # Safety
/// `thread` must point to a live, unstarted `Thread`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_hook_start(
    thread: *mut JrtObjectHeader,
    daemon: i32,
    interrupted: i32,
) -> i64 {
    assert!(!thread.is_null(), "a hook is a Thread");
    with_tasks(|t| t.start(Body::Thread, thread, daemon != 0, interrupted != 0, true))
        .unwrap_or_else(|| fail_hooks("a hook's thread cannot get a stack or an id"))
        .handle()
}

/// Keeps one stack for the dispatcher and one for each registered hook while address space is
/// limited. A refusal leaves registration alone; the usual start path retries at shutdown.
pub(crate) fn reserve_hook_stacks(count: usize) {
    if cooperative().is_none() {
        return;
    }
    with_tasks(|tasks| {
        if count == 0 {
            tasks.hook_stacks.clear();
            return;
        }
        let wanted = count + 1;
        tasks.hook_stacks.truncate(wanted);
        let Some(shape) = tasks.shape() else {
            return;
        };
        while tasks.hook_stacks.len() < wanted {
            if tasks.hook_stacks.try_reserve(1).is_err() {
                break;
            }
            let Some(stack) = Stack::map(shape.map_len, tasks.page) else {
                break;
            };
            tasks.hook_stacks.push(stack);
        }
    });
}

/// The handle of a started task, or the JVM's error when the start failed.
fn start_result(started: Option<TaskRef>) -> i64 {
    match started {
        Some(task) => task.handle(),
        None => {
            let oom = gc::runtime_class_meta(|m| m.oom);
            crate::throw_vm_error(
                oom,
                "java.lang.OutOfMemoryError",
                Some(format_args!(
                    "unable to create native thread: possibly out of memory or process/resource \
                     limits reached"
                )),
            );
            0
        }
    }
}

/// The running task's handle ([`TaskRef::handle`]).
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_current() -> i64 {
    with_tasks(|t| t.sched.running().handle())
}

/// What a `sleep` or `join` reports.
pub const TASK_DONE: i32 = 0;
/// A timed `join` ran out of time.
pub const TASK_TIMED_OUT: i32 = 1;
/// The call ended by an interrupt, which it cleared: `InterruptedException`.
pub const TASK_INTERRUPTED: i32 = 2;

/// `Thread.sleep` for `nanos` nanoseconds: returns [`TASK_DONE`] when the time has passed, or
/// [`TASK_INTERRUPTED`] when the running task is or becomes interrupted first.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_sleep(nanos: i64) -> i32 {
    let nanos = u64::try_from(nanos).expect("Thread.sleep rejects a negative time");
    // A callback from C keeps the thread, so the whole program sleeps.
    if gc::in_callback() {
        if with_tasks(|t| t.sched.take_interrupt()) {
            return TASK_INTERRUPTED;
        }
        std::thread::sleep(Duration::from_nanos(nanos));
        return TASK_DONE;
    }
    let blocked = with_tasks(|t| {
        let deadline = t.sched.deadline_after(nanos);
        match t.sched.sleep(deadline) {
            Outcome::Done(wake) => Ok(wake),
            Outcome::Blocked => Err(t.decide()),
        }
    });
    let wake = blocked.unwrap_or_else(block_on);
    match wake {
        Wake::TimedOut => TASK_DONE,
        Wake::Interrupted => TASK_INTERRUPTED,
        other => panic!("a sleep ends by its time or an interrupt, not {other:?}"),
    }
}

/// `LockSupport.park` for at most `nanos` nanoseconds, or with no time limit when `nanos` is 0.
/// Returns at once when the running task holds a permit, which it takes, or is interrupted, whose
/// status it keeps.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_park(nanos: i64) {
    let nanos = u64::try_from(nanos).expect("LockSupport never parks for a negative time");
    // In a callback from C nothing can end a timed park early, so it lets its time pass here.
    if gc::in_callback() && nanos != 0 {
        let outcome = with_tasks(|t| t.sched.park(Timeout::At(t.sched.deadline_after(0))));
        match outcome {
            Outcome::Done(Wake::TimedOut) => std::thread::sleep(Duration::from_nanos(nanos)),
            Outcome::Done(Wake::Unparked | Wake::Interrupted) => {}
            other => panic!("a park whose time is up returns at once, not {other:?}"),
        }
        return;
    }
    let blocked = with_tasks(|t| {
        let timeout = match nanos {
            0 => Timeout::Never,
            nanos => Timeout::At(t.sched.deadline_after(nanos)),
        };
        match t.sched.park(timeout) {
            Outcome::Done(wake) => Ok(wake),
            Outcome::Blocked => Err(t.decide()),
        }
    });
    match blocked.unwrap_or_else(block_on) {
        Wake::Unparked | Wake::TimedOut | Wake::Interrupted => {}
        other => panic!("a park ends by a permit, its time or an interrupt, not {other:?}"),
    }
}

/// `LockSupport.unpark` of the live task `handle`: ends its park, or gives it a permit.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_unpark(handle: i64) {
    with_tasks(|t| t.sched.unpark(TaskRef::from_handle(handle)));
}

/// `join` of the task `handle`: waits until it ends, or `nanos` nanoseconds when `nanos` is
/// positive. A task that has ended returns [`TASK_DONE`] at once, even when the running task is
/// interrupted.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_join(handle: i64, nanos: i64) -> i32 {
    let target = TaskRef::from_handle(handle);
    // In a callback from C the target cannot run, so a timed join runs out.
    if gc::in_callback()
        && let Ok(nanos @ 1..) = u64::try_from(nanos)
        && with_tasks(|t| t.sched.thread_state(target).is_some())
    {
        if with_tasks(|t| t.sched.take_interrupt()) {
            return TASK_INTERRUPTED;
        }
        std::thread::sleep(Duration::from_nanos(nanos));
        return TASK_TIMED_OUT;
    }
    let blocked = with_tasks(|t| {
        let timeout = match u64::try_from(nanos) {
            Ok(nanos) if nanos > 0 => Timeout::At(t.sched.deadline_after(nanos)),
            _ => Timeout::Never,
        };
        match t.sched.join(target, timeout) {
            Outcome::Done(wake) => Ok(wake),
            Outcome::Blocked => Err(t.decide()),
        }
    });
    match blocked.unwrap_or_else(block_on) {
        Wake::Joined => TASK_DONE,
        Wake::TimedOut => TASK_TIMED_OUT,
        Wake::Interrupted => TASK_INTERRUPTED,
        other => panic!("a join ends by the end, its time or an interrupt, not {other:?}"),
    }
}

/// `Thread.interrupt` of the live task `handle`: sets its status and ends its `sleep`, `join`,
/// `park` or `wait`. Does nothing to a task that has ended.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_interrupt(handle: i64) {
    with_tasks(|t| t.sched.interrupt(TaskRef::from_handle(handle)));
}

/// The interrupt status of the task `handle`: 1 when set. A task that has ended reports 0.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_is_interrupted(handle: i64) -> i32 {
    with_tasks(|t| i32::from(t.sched.is_interrupted(TaskRef::from_handle(handle))))
}

/// `Thread.interrupted`: returns the running task's status, 1 when set, and clears it.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_take_interrupt() -> i32 {
    with_tasks(|t| i32::from(t.sched.take_interrupt()))
}

/// `Thread.getState` of the task `handle`, as the ordinal of `Thread.State`: `TERMINATED` once
/// it has ended.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_state(handle: i64) -> i32 {
    /// The ordinal of `Thread.State.TERMINATED`.
    const TERMINATED: i32 = 5;
    with_tasks(|t| {
        t.sched
            .thread_state(TaskRef::from_handle(handle))
            .map_or(TERMINATED, |state| state as i32)
    })
}

/// What `ReferenceQueue.remove` reports: the waiter looks at its queue again.
pub const QUEUE_WOKEN: i32 = 0;
/// The time `remove` was given has passed.
pub const QUEUE_TIMED_OUT: i32 = 1;
/// The wait ended by an interrupt, which it cleared: `InterruptedException`.
pub const QUEUE_INTERRUPTED: i32 = 2;

/// Waits for something to be added to the `ReferenceQueue` `queue`, or for references the
/// collector has cleared, for `nanos` nanoseconds or with no time limit when `nanos` is 0.
///
/// # Safety
/// `queue` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_reference_queue_wait(queue: *mut JrtObjectHeader, nanos: i64) -> i32 {
    let nanos = u64::try_from(nanos).expect("ReferenceQueue rejects a negative time");
    gc::with_gc_roots([queue], |_| {
        if gc::in_callback() {
            return queue_wait_in_callback(nanos);
        }
        // Stress mode collects here, between the caller's look at the queue and its wait.
        if gc::stressed() {
            let fresh = with_tasks(|t| t.collect_mark == gc::heap_mark());
            gc::collect_now();
            if fresh {
                with_tasks(|t| t.collect_mark = gc::heap_mark());
            }
        }
        let blocked = with_tasks(|t| {
            let timeout = match nanos {
                0 => Timeout::Never,
                nanos => Timeout::At(t.sched.deadline_after(nanos)),
            };
            match t.sched.queue_wait(ObjRef(queue as usize), timeout) {
                Outcome::Done(wake) => Ok(wake),
                Outcome::Blocked => Err(t.decide()),
            }
        });
        match blocked.unwrap_or_else(block_on) {
            Wake::Notified => QUEUE_WOKEN,
            Wake::Collect => {
                gc::collect_now();
                with_tasks(|t| t.collect_mark = gc::heap_mark());
                QUEUE_WOKEN
            }
            Wake::TimedOut => QUEUE_TIMED_OUT,
            Wake::Interrupted => QUEUE_INTERRUPTED,
            other => panic!("a queue wait does not end by {other:?}"),
        }
    })
}

/// [`jrt_reference_queue_wait`] in a callback from C, where no other task runs, so only the
/// collector can fill the queue. A wait it does not end lets its time pass.
fn queue_wait_in_callback(nanos: u64) -> i32 {
    if with_tasks(|t| t.sched.take_interrupt()) {
        return QUEUE_INTERRUPTED;
    }
    if gc::has_registered_references() {
        gc::collect_now();
    }
    if gc::has_cleared_references() {
        return QUEUE_WOKEN;
    }
    if nanos == 0 {
        crate::upcalls::cannot_switch();
    }
    std::thread::sleep(Duration::from_nanos(nanos));
    QUEUE_TIMED_OUT
}

/// Wakes the tasks waiting on `queue`, to which a reference has just been added.
///
/// # Safety
/// `queue` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_reference_queue_filled(queue: *mut JrtObjectHeader) {
    if cooperative().is_none() {
        return;
    }
    with_tasks(|t| {
        if t.sched.has_queue_waiters() {
            t.sched.queue_filled(ObjRef(queue as usize));
        }
    });
}

/// Moves the running task to the tail of the ready queue and runs the head. Returns at once
/// when no other task is ready.
#[unsafe(no_mangle)]
pub extern "C" fn jrt_task_yield() {
    // A program that cannot start a task has nothing else to run, and a callback from C keeps
    // the thread.
    if cooperative().is_none() || gc::in_callback() {
        return;
    }
    let to = with_tasks(|t| {
        t.serve_queue_waiters();
        t.sched.yield_now().then(|| t.decide())
    });
    if let Some(to) = to
        && let Some(status) = transfer(to)
    {
        std::process::exit(status);
    }
}

/// How many started tasks have not ended, `main` and the hooks' tasks aside.
#[cfg(test)]
fn jrt_task_live() -> i32 {
    if cooperative().is_none() {
        return 0;
    }
    with_tasks(|t| {
        let live = t
            .records
            .iter()
            .flatten()
            .filter(|r| !matches!(r.body, Body::Hooks) && !t.sched.is_hook(r.task))
            .count();
        i32::try_from(live).expect("fewer than 2^31 tasks are live")
    })
}

/// Yields, then stores `value` into every element of the `int[]` `array` and returns their
/// sum. Compiled code passes `array` as its last use, so no stack map holds it while other
/// tasks run and collect: this entry roots it across the switch, as every entry that can park
/// must root the heap arguments it uses afterwards.
///
/// # Safety
/// `array` must be a live, non-null `int[]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_task_yield_then_fill(array: *mut JrtObjectHeader, value: i32) -> i32 {
    assert!(
        !array.is_null(),
        "TestHooks.yieldThenFill checks its argument"
    );
    gc::with_gc_roots([array], |_| jrt_task_yield());
    // SAFETY: The caller passes a live `int[]`, which the root kept alive across the switch.
    let elems = unsafe {
        let len = (*array.cast::<gc::JrtArrayHeader>()).length;
        let data = array
            .cast::<u8>()
            .add(gc::ARRAY_PAYLOAD_OFFSET)
            .cast::<i32>();
        std::slice::from_raw_parts_mut(
            data,
            usize::try_from(len).expect("a length is not negative"),
        )
    };
    elems.fill(value);
    elems.iter().fold(0i32, |sum, &e| sum.wrapping_add(e))
}

/// What a monitor entry reports. The caller throws the exception it names, so the exception
/// carries an ordinary Java stack trace.
pub const MONITOR_DONE: i32 = 0;
/// The running task does not hold the monitor: `IllegalMonitorStateException`.
pub const MONITOR_NOT_OWNER: i32 = 1;
/// `wait` ended by an interrupt, which it cleared: `InterruptedException`.
pub const MONITOR_INTERRUPTED: i32 = 2;

/// Blocks until the running task holds the monitor of `obj`. Compiled code calls it when its
/// inline path finds the word neither unlocked nor this task's thin word below [`THIN_MAX`]: a
/// contended, inflated or hashed lock, or a count about to inflate.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_monitor_enter(obj: *mut JrtObjectHeader) {
    // Other tasks run and collect while this one waits, so it roots the object it names.
    gc::with_gc_roots([obj], |_| {
        let blocked = with_tasks(|t| {
            // SAFETY: The caller passes a live object, whose word only the scheduler uses here.
            let word = unsafe { gc::header_word(obj) };
            match t.sched.monitor_enter(ObjRef(obj as usize), word) {
                Outcome::Done(wake) => {
                    assert_eq!(wake, Wake::Granted);
                    None
                }
                Outcome::Blocked => Some(t.decide()),
            }
        });
        if let Some(to) = blocked {
            assert_eq!(
                block_on(to),
                Wake::Granted,
                "an entrant leaves its queue only holding the monitor"
            );
        }
    });
}

/// Exits the monitor of `obj` once, handing it to the longest entrant when that is the last
/// level. Compiled code calls it when its inline path finds a word other than its own task's
/// thin word. Never switches. The lifter accepts only structured locking, so every exit
/// follows its own task's entry on the same object.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_monitor_exit(obj: *mut JrtObjectHeader) {
    with_tasks(|t| {
        // SAFETY: The caller passes a live object, whose word only the scheduler uses here.
        let word = unsafe { gc::header_word(obj) };
        t.sched
            .monitor_exit(ObjRef(obj as usize), word)
            .expect("structured locking exits only a monitor its task holds");
    });
}

/// `Object.wait`: releases every level of the monitor of `obj` and waits for a notification,
/// an interrupt, or `millis` milliseconds when `millis` is positive. Returns holding the monitor
/// again at the same count.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_object_wait(obj: *mut JrtObjectHeader, millis: i64) -> i32 {
    // SAFETY: The caller passes a live, non-null object.
    unsafe { wait_on(obj, millis, WaitFor::Notification) }
}

/// The wait of a `Thread.join` on the monitor of `thread`, the thread it joins. It behaves as
/// [`jrt_object_wait`] does, and the deadlock report prints it as a join.
///
/// # Safety
/// `thread` must be a live, non-null `Thread`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_thread_join_wait(thread: *mut JrtObjectHeader, millis: i64) -> i32 {
    // SAFETY: The caller passes a live, non-null object.
    unsafe { wait_on(thread, millis, WaitFor::ThreadEnd) }
}

/// # Safety
/// `obj` must be a live, non-null object.
unsafe fn wait_on(obj: *mut JrtObjectHeader, millis: i64, purpose: WaitFor) -> i32 {
    let millis = u64::try_from(millis).expect("Object.wait rejects a negative timeout");
    // In a callback from C nothing can notify, so a timed wait lets its time pass with the
    // monitor held, and returns as a wait may, without a notification.
    if gc::in_callback() && millis != 0 {
        // SAFETY: The caller passes a live object.
        let word = unsafe { *gc::header_word(obj) };
        if !with_tasks(|t| t.sched.holds_lock(ObjRef(obj as usize), word)) {
            return MONITOR_NOT_OWNER;
        }
        if with_tasks(|t| t.sched.take_interrupt()) {
            return MONITOR_INTERRUPTED;
        }
        std::thread::sleep(Duration::from_millis(millis));
        return MONITOR_DONE;
    }
    gc::with_gc_roots([obj], |_| {
        let waited = with_tasks(|t| {
            let timeout = if millis == 0 {
                Timeout::Never
            } else {
                Timeout::At(
                    Monotonic
                        .now()
                        .saturating_add(millis.saturating_mul(1_000_000)),
                )
            };
            // SAFETY: The caller passes a live object, whose word only the scheduler uses here.
            let word = unsafe { gc::header_word(obj) };
            t.sched
                .wait(ObjRef(obj as usize), word, timeout, purpose)
                .map(|outcome| match outcome {
                    Outcome::Done(wake) => Err(wake),
                    Outcome::Blocked => Ok(t.decide()),
                })
        });
        let wake = match waited {
            Err(NotOwner) => return MONITOR_NOT_OWNER,
            Ok(Err(wake)) => wake,
            Ok(Ok(to)) => block_on(to),
        };
        match wake {
            Wake::Notified | Wake::TimedOut => MONITOR_DONE,
            Wake::Interrupted => MONITOR_INTERRUPTED,
            other => {
                panic!("a wait ends by a notification, a timeout or an interrupt, not {other:?}")
            }
        }
    })
}

/// `Object.notify`: moves the longest waiter on `obj`, if any, to its entry queue.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_object_notify(obj: *mut JrtObjectHeader) -> i32 {
    // SAFETY: The caller passes a live object.
    let word = unsafe { *gc::header_word(obj) };
    with_tasks(|t| monitor_result(t.sched.notify(ObjRef(obj as usize), word)))
}

/// `Object.notifyAll`: moves every waiter on `obj` to its entry queue, in the order they waited.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_object_notify_all(obj: *mut JrtObjectHeader) -> i32 {
    // SAFETY: The caller passes a live object.
    let word = unsafe { *gc::header_word(obj) };
    with_tasks(|t| monitor_result(t.sched.notify_all(ObjRef(obj as usize), word)))
}

/// `Thread.holdsLock`: 1 when the running task holds the monitor of `obj`, else 0.
///
/// # Safety
/// `obj` must be a live, non-null object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jrt_holds_lock(obj: *mut JrtObjectHeader) -> i32 {
    // SAFETY: The caller passes a live object.
    let word = unsafe { *gc::header_word(obj) };
    with_tasks(|t| i32::from(t.sched.holds_lock(ObjRef(obj as usize), word)))
}

fn monitor_result(result: Result<(), NotOwner>) -> i32 {
    match result {
        Ok(()) => MONITOR_DONE,
        Err(NotOwner) => MONITOR_NOT_OWNER,
    }
}

/// Switches away from the running task, which has blocked, and returns why it woke once it runs
/// again.
fn block_on(to: Ctx) -> Wake {
    if let Some(status) = transfer(to) {
        std::process::exit(status);
    }
    with_tasks(|t| t.sched.take_wake())
}

/// Where the program's `Thread` keeps its name and its id, from the compiler's layout.
#[derive(Clone, Copy)]
struct ThreadFields {
    name: usize,
    tid: usize,
}

/// Every live task waits, and none can wake another. The JVM hangs here; this prints what each
/// task waits for and where, naming each thread as a thread dump does. The caller then ends the
/// process with [`DEADLOCK_STATUS`] and runs no hook, unless a hook is registered and the
/// shutdown has not begun, when it waits for a signal. No Java runs while every task waits, so
/// it reads each name from the `Thread` itself.
fn report_deadlock(t: &Tasks, waits: &[(TaskRef, Waiting)]) {
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "Deadlock: no runnable threads");
    for &(task, waiting) in waits {
        let who = t.describe(task);
        let class = |obj: ObjRef| {
            let obj = obj.0 as *const JrtObjectHeader;
            // SAFETY: A task waiting on a monitor keeps its object reachable, and every object
            // carries its class's static `ClassMeta`.
            unsafe { crate::BinaryName::of((*obj).class_meta) }
        };
        let _ = match waiting {
            Waiting::Enter { obj, holder } => writeln!(
                err,
                "  {who} blocked entering monitor of {} (held by {})",
                class(obj),
                t.describe(holder)
            ),
            Waiting::Wait(obj) => {
                writeln!(err, "  {who} waiting in Object.wait on {}", class(obj))
            }
            Waiting::Join(target) => {
                writeln!(err, "  {who} waiting to join {}", t.describe(target))
            }
            Waiting::JoinMonitor(thread) => {
                let thread = thread.0 as *const JrtObjectHeader;
                // SAFETY: The task waiting on the monitor keeps the `Thread` reachable.
                let joined = unsafe { t.describe_thread(thread) };
                writeln!(err, "  {who} waiting to join {joined}")
            }
            Waiting::Park => writeln!(err, "  {who} parked"),
            Waiting::Queue => writeln!(err, "  {who} waiting in ReferenceQueue.remove"),
            Waiting::Sleep => {
                unreachable!("a sleep holds a live timer, so the scheduler idles until it")
            }
            Waiting::ClassInit(key) => {
                let record = key.0 as *const crate::class_init::ClassInitRecord;
                // SAFETY: The key is the address of a compiler-emitted record, which lives as
                // long as the program, and its `meta` is a static `ClassMeta`.
                let name = unsafe { crate::BinaryName::of((*record).meta) };
                writeln!(err, "  {who} waiting for class initialization of {name}")
            }
            Waiting::Stopped(Stop::Exit | Stop::Signal) => {
                writeln!(err, "  {who} terminated (exit or signal)")
            }
            Waiting::Stopped(Stop::Halt) => {
                unreachable!("a halt ends the process before anything else is scheduled")
            }
            Waiting::Io => unreachable!("a task that waits for I/O keeps a deadlock unreported"),
        };
        if let Some(frame) = t.waiting_frame(task) {
            let _ = writeln!(err, "      at {frame}");
        }
    }
}

/// How a shutdown begins.
#[derive(Clone, Copy)]
enum Begin {
    /// The last non-daemon task ended.
    Natural,
    /// A signal begins the shutdown and no task stops: a poll or a wait found it, it was pending
    /// when `main` ended, or it arrived while every task waited.
    Unpolled(i32),
    /// The running task calls `System.exit` and stops for good.
    Exit(i32),
    /// A signal came and no hook is left: the running task stops, and the process ends.
    Signal(i32),
    /// The running task calls `Runtime.halt` and stops for good.
    Halt(i32),
}

impl Tasks {
    fn shape(&mut self) -> Option<Shape> {
        if self.shape.is_none() {
            self.shape = Shape::new(limits::armed_stack_size(), self.below_check, self.page);
        }
        self.shape
    }

    /// Gives a new task a stack and starts it, or returns `None` with nothing published.
    /// Starts a task that runs `body` with `thread`, as a shutdown hook's when `hook` is set.
    fn start(
        &mut self,
        body: Body,
        thread: *mut JrtObjectHeader,
        daemon: bool,
        interrupted: bool,
        hook: bool,
    ) -> Option<TaskRef> {
        let shape = self.shape()?;
        let stack =
            match (if hook { self.hook_stacks.pop() } else { None }).or_else(|| self.pool.pop()) {
                Some(stack) => stack,
                // A hook has to run, however little room is left.
                None if hook => Stack::map(shape.map_len, self.page)?,
                None => Stack::map_beside_heap(shape.map_len, self.page)?,
            };
        let spawned = if hook {
            self.sched.start_hook_thread(daemon)
        } else {
            self.sched.spawn(daemon)
        };
        let Ok(task) = spawned else {
            self.pool.push(stack);
            return None;
        };
        if interrupted {
            self.sched.interrupt_unstarted(task);
        }
        self.attach(task, stack, body, thread);
        Some(task)
    }

    /// Records the task the scheduler just spawned, with its stack, what it runs and its
    /// `Thread`.
    fn attach(&mut self, task: TaskRef, stack: Stack, body: Body, thread: *mut JrtObjectHeader) {
        let sp = preset(&stack, task.id(), self.start_fp_control);
        let index = usize::try_from(task.id()).expect("a task id fits in usize");
        if self.records.len() <= index {
            self.records.resize_with(index + 1, || None);
        }
        assert!(
            self.records[index].is_none(),
            "a live task's id is not reused"
        );
        self.records[index] = Some(Box::new(Record {
            task,
            stack,
            saved: Saved { sp, ..Saved::FRESH },
            started: false,
            body,
            limit: 0,
            thread,
        }));
    }

    /// The `Thread` of the live task `task`, or null when it has none: `main` before it asks for
    /// one, and the task that starts the hooks.
    fn thread_of(&self, task: TaskRef) -> *mut JrtObjectHeader {
        if task == self.sched.main() {
            return self.os.thread;
        }
        let index = usize::try_from(task.id()).expect("a task id fits in usize");
        self.records[index]
            .as_ref()
            .expect("a live task has a record")
            .thread
    }

    /// `task` as the deadlock report names it.
    fn describe(&self, task: TaskRef) -> String {
        let thread = self.thread_of(task);
        if thread.is_null() {
            return if task == self.sched.main() {
                "\"main\" #1".to_owned()
            } else {
                "the task that starts the shutdown hooks".to_owned()
            };
        }
        // SAFETY: A live task's record roots its `Thread`.
        unsafe { self.describe_thread(thread) }
    }

    /// The `Thread` `thread` as a thread dump names it: `"name" #id`, or `#id` when its name is
    /// empty.
    ///
    /// # Safety
    /// `thread` must point to a live `Thread`.
    unsafe fn describe_thread(&self, thread: *const JrtObjectHeader) -> String {
        // SAFETY: The caller passes a live `Thread`, whose layout the compiler gave at
        // registration: a `String` name, never null, and a `long` id.
        let (name, tid) = unsafe {
            let base = thread.cast::<u8>();
            let name = *base
                .add(self.thread_fields.name)
                .cast::<*mut JrtObjectHeader>();
            let tid = *base.add(self.thread_fields.tid).cast::<i64>();
            (gc::string_utf16_slice(name), tid)
        };
        if name.is_empty() {
            format!("#{tid}")
        } else {
            format!("\"{}\" #{tid}", String::from_utf16_lossy(name))
        }
    }

    /// Where the blocked task `task` waits, from the frames of its stack.
    fn waiting_frame(&self, task: TaskRef) -> Option<String> {
        let ctx = self.ctx_of(task);
        stack_trace::waiting_frame(|visit| {
            // The context that blocked last has not been switched out: its frames lie below
            // this one, and its saved stack pointer is from an earlier switch.
            if ctx == self.current {
                gc::for_each_return_address(visit);
                return;
            }
            let saved = match ctx {
                Ctx::Os => &self.os.saved,
                Ctx::Task(id) => {
                    let index = usize::try_from(id).expect("a task id fits in usize");
                    &self.records[index]
                        .as_ref()
                        .expect("a blocked task has a record")
                        .saved
                }
                Ctx::Ended => panic!("an ended task waits for nothing"),
            };
            let suspended_fp = suspended_frame_pointer(saved.sp, saved.gc.stack_top_fp);
            gc::for_each_suspended_return_address(saved.gc, suspended_fp, visit);
        })
    }

    fn thread_slot(&mut self) -> &mut *mut JrtObjectHeader {
        match self.current {
            Ctx::Os => &mut self.os.thread,
            Ctx::Task(id) => &mut self.record(id).thread,
            Ctx::Ended => panic!("an ended task has no thread"),
        }
    }

    fn record(&mut self, id: u32) -> &mut Record {
        let index = usize::try_from(id).expect("a task id fits in usize");
        self.records[index]
            .as_deref_mut()
            .expect("a running or suspended task has a record")
    }

    fn ctx_of(&self, task: TaskRef) -> Ctx {
        if self.os.main == Some(task) {
            Ctx::Os
        } else {
            Ctx::Task(task.id())
        }
    }

    /// Tells the scheduler, before it picks a task, what the collector holds for the tasks that
    /// wait in `ReferenceQueue.remove`. Cleared references not yet in their queues wake them all.
    /// This is a state and not an event, so it is seen whenever the collection that left them ran.
    fn serve_queue_waiters(&mut self) {
        if !self.sched.has_queue_waiters() {
            return;
        }
        if gc::has_cleared_references() {
            self.sched.wake_queue_waiters();
        } else {
            let allocated = self.collect_mark != gc::heap_mark();
            self.sched.set_collectable(
                gc::has_registered_references(),
                allocated,
                gc::rest_collection_pays(),
            );
        }
    }

    /// What runs next, once the running task has yielded, stopped or ended.
    fn decide(&mut self) -> Ctx {
        proof_checks::check_may_switch();
        // A callback from C keeps the thread. A task that blocked or stopped in one gets no help
        // from another, so unless the process ends here, its wait never does.
        if gc::in_callback() && !self.sched.ends_now() {
            crate::upcalls::cannot_switch();
        }
        loop {
            self.serve_queue_waiters();
            match self.sched.schedule() {
                Next::Run(task) => return self.ctx_of(task),
                Next::BeginShutdown => self.begin(Begin::Natural),
                Next::Exit(status) => {
                    claim_end();
                    if self.sched.shutdown_completed() {
                        shutdown::complete_deletions();
                    }
                    self.ending = Some(status);
                    return Ctx::Os;
                }
                Next::Poll => self.wait_for_io(Some(0)),
                Next::Idle(deadline) => {
                    if poller::hooks().is_some() {
                        self.wait_for_io(deadline);
                    } else if let Some(signal) = shutdown::idle_until(
                        deadline.expect("only I/O is waited for with no deadline"),
                        || Monotonic.now(),
                    ) {
                        self.begin(Begin::Unpolled(signal));
                    }
                }
                Next::Deadlock => {
                    let waits = self.sched.waits();
                    if waits
                        .iter()
                        .all(|(_, waiting)| matches!(waiting, Waiting::Stopped(_)))
                    {
                        // Only a task that called `exit` waits here, and every other task has
                        // ended or stopped. `Runtime.exit` documents that such a call blocks for
                        // good, and the hooks that have not started ran before it stopped.
                        loop {
                            // SAFETY: `pause` has no preconditions.
                            unsafe { libc::pause() };
                        }
                    }
                    report_deadlock(self, &waits);
                    if shutdown::begun() || shutdown::hook_count() == 0 {
                        self.ending = Some(DEADLOCK_STATUS);
                        return Ctx::Os;
                    }
                    // A hook is registered and no signal has come, so the signal can still end
                    // the wait: the JVM waits for it, and the hooks run at it.
                    let signal = shutdown::wait_unless_signalled(&mut [], || None)
                        .expect("a wait with no descriptor and no time limit ends with a signal");
                    self.begin(Begin::Unpolled(i32::from(signal)));
                }
            }
        }
    }

    /// Waits in the poller until `until`, readies the tasks whose I/O may have progressed, and
    /// begins the shutdown for a signal that is pending.
    fn wait_for_io(&mut self, until: Option<Nanos>) {
        let hooks = poller::hooks().expect("a task waits for I/O through the registered paths");
        if let Some(signal) = (hooks.wait)(until, &mut |task| self.sched.io_ready(task)) {
            self.begin(Begin::Unpolled(signal));
        }
    }

    /// Begins the shutdown, or stops the running task in one that has begun, and gives each
    /// hook task the scheduler starts a stack.
    fn begin(&mut self, how: Begin) {
        let started = match how {
            Begin::Halt(status) => {
                self.sched.halt(status);
                return;
            }
            Begin::Natural | Begin::Unpolled(_) | Begin::Exit(_) | Begin::Signal(_) => {
                shutdown::begin();
                if shutdown::hook_count() > 0 {
                    // Refused once the shutdown has begun, when the hooks are under way.
                    let _ = self.sched.add_hook(HookId(0));
                }
                match how {
                    Begin::Natural => self.sched.begin_shutdown(ShutdownCause::Natural),
                    Begin::Unpolled(signal) => {
                        self.sched.begin_shutdown(ShutdownCause::Signal(signal))
                    }
                    Begin::Exit(status) => self.sched.exit(status),
                    // The handler records a signal only before the shutdown begins, and
                    // `shutdown::begin` clears it, so this signal begins the shutdown.
                    Begin::Signal(signal) => Some(
                        self.sched
                            .signal(signal)
                            .expect("a polled signal begins the shutdown"),
                    ),
                    Begin::Halt(_) => unreachable!("handled above"),
                }
            }
        };
        for (_, task) in started.into_iter().flatten() {
            self.attach_hook_task(task);
        }
    }

    /// Gives the hooks' task the scheduler started a stack. Ends the process when it cannot, as
    /// the JVM fails to start a hook's thread.
    fn attach_hook_task(&mut self, task: Result<TaskRef, IdsExhausted>) {
        let Some(shape) = self.shape() else {
            fail_hooks("its stack size overflows");
        };
        let Ok(task) = task else {
            fail_hooks("every task id is in use");
        };
        let Some(stack) = self
            .hook_stacks
            .pop()
            .or_else(|| self.pool.pop())
            .or_else(|| Stack::map(shape.map_len, self.page))
        else {
            fail_hooks("the system refused its stack");
        };
        self.attach(task, stack, Body::Hooks, ptr::null_mut());
    }

    /// Puts away the stack of the task that ended last.
    fn reap(&mut self) {
        if let Some(stack) = self.dead.take() {
            if self.pool.len() < POOL_CAP {
                stack.forget_frames();
                self.pool.push(stack);
            } else {
                drop(stack);
            }
        }
    }

    fn saved(&mut self, ctx: Ctx) -> &mut Saved {
        match ctx {
            Ctx::Os => &mut self.os.saved,
            Ctx::Task(id) => &mut self.record(id).saved,
            Ctx::Ended => panic!("an ended task saves nothing"),
        }
    }

    /// Makes `to` the running context and returns what the switch routine needs. The outgoing
    /// context's state is saved in its record, or dropped when it has ended.
    fn prepare_switch(&mut self, to: Ctx) -> Switch {
        let from = self.current;
        assert_ne!(from, to, "a switch changes the running context");
        let departing = from == Ctx::Ended;
        let (incoming_gc, incoming_entries, load_sp) = {
            let saved = self.saved(to);
            (saved.gc, saved.entries, saved.sp)
        };
        let outgoing_gc = gc::swap_stack_state(incoming_gc);
        let outgoing_entries = throw_guard::swap_task_entries(incoming_entries);
        let save_sp = if departing {
            &raw mut self.graveyard_sp
        } else {
            let saved = self.saved(from);
            saved.gc = outgoing_gc;
            saved.entries = outgoing_entries;
            &raw mut saved.sp
        };
        #[cfg(jrt_asan)]
        let (fake_stack, to_bounds) = {
            self.arrived_from_os = from == Ctx::Os;
            let fake = if departing {
                ptr::null_mut()
            } else {
                &raw mut self.saved(from).fake_stack
            };
            let bounds = match to {
                Ctx::Ended => panic!("no switch goes to an ended task"),
                Ctx::Os => self.os.bounds,
                Ctx::Task(id) => {
                    let stack = &self.record(id).stack;
                    (stack.low(), stack.top() - stack.low())
                }
            };
            (fake, bounds)
        };
        self.current = to;
        JRT_CURRENT_THREAD.store(*self.thread_slot(), Ordering::Relaxed);
        Switch {
            save_sp,
            load_sp,
            #[cfg(jrt_asan)]
            fake_stack,
            #[cfg(jrt_asan)]
            to_bounds,
        }
    }

    /// Every suspended stack and every object the scheduler holds.
    fn roots(&self, visit: &mut dyn FnMut(TaskRoot)) {
        for obj in self.sched.monitor_objects() {
            visit(TaskRoot::Object(obj.0 as *mut JrtObjectHeader));
        }
        for record in self.records.iter().flatten() {
            if !record.thread.is_null() {
                visit(TaskRoot::Object(record.thread));
            }
            if record.started && self.current != Ctx::Task(record.task.id()) {
                let top = record.saved.gc.stack_top_fp;
                visit(TaskRoot::Stack {
                    stack: record.saved.gc,
                    suspended_fp: suspended_frame_pointer(record.saved.sp, top),
                });
            }
        }
        if !self.os.thread.is_null() {
            visit(TaskRoot::Object(self.os.thread));
        }
        if self.current != Ctx::Os {
            let top = self.os.saved.gc.stack_top_fp;
            visit(TaskRoot::Stack {
                stack: self.os.saved.gc,
                suspended_fp: suspended_frame_pointer(self.os.saved.sp, top),
            });
        }
    }
}

/// Ends the process when the shutdown hooks cannot get a task. The JVM would fail to start
/// their threads.
fn fail_hooks(why: &str) -> ! {
    crate::report(format_args!(
        "brolga: the shutdown hooks cannot run, because {why}"
    ));
    std::process::abort();
}

/// What the switch routine and the sanitizer need for one switch.
struct Switch {
    save_sp: *mut usize,
    load_sp: usize,
    /// Where the sanitizer keeps the outgoing context's fake stack; null when it departs for
    /// good.
    #[cfg(jrt_asan)]
    fake_stack: *mut *mut std::ffi::c_void,
    #[cfg(jrt_asan)]
    to_bounds: (usize, usize),
}

/// Switches to `to` and returns when this context runs again. Returns the status the process
/// ends with when this context is the OS stack resumed to end it; a task never resumes for
/// that. With `to` the running context, nothing switches: the process ends here, or the context
/// blocked and was the next to wake.
fn transfer(to: Ctx) -> Option<i32> {
    let switch = with_tasks(|t| {
        if t.current == to {
            return None;
        }
        // A callback from C never switches. The OS stack would only end the process, which this
        // stack can do as well.
        if gc::in_callback() {
            assert_eq!(
                to,
                Ctx::Os,
                "a callback leaves its stack only to end the process"
            );
            return Some(Err(t.ending.expect("and the scheduler has said how")));
        }
        Some(Ok(t.prepare_switch(to)))
    });
    if let Some(switch) = switch {
        let switch = switch.unwrap_or_else(|status| std::process::exit(status));
        // Read first: the sanitizer keeps `switch` on the fake stack, which it frees when a
        // context departs for good.
        let (save_sp, load_sp) = (switch.save_sp, switch.load_sp);
        #[cfg(jrt_asan)]
        // SAFETY: `fake_stack` is null or a slot in a live context's saved state, and the
        // bounds are those of the stack the routine resumes.
        unsafe {
            asan::__sanitizer_start_switch_fiber(
                switch.fake_stack,
                ptr::with_exposed_provenance(switch.to_bounds.0),
                switch.to_bounds.1,
            );
        }
        // SAFETY: `save_sp` is a slot in the static task state, which nothing changes before the
        // routine stores through it. `load_sp` is where `to` was suspended, or its preset first
        // frame.
        unsafe { switch_stacks(save_sp, load_sp) };
        #[cfg(jrt_asan)]
        // SAFETY: This context was suspended through `fake_stack`, a slot whose record is boxed,
        // so it has not moved.
        unsafe {
            asan::arrived(*switch.fake_stack);
        }
        with_tasks(Tasks::reap);
    }
    with_tasks(|t| if t.current == Ctx::Os { t.ending } else { None })
}

/// Runs a new task on its own stack, then ends it. The first switch to the task returns into
/// `task_entry`, which calls this with the task's id.
extern "C" fn task_main(id: usize) -> ! {
    #[cfg(jrt_asan)]
    // SAFETY: A task arrives here once, with no fake stack of its own yet.
    unsafe {
        asan::arrived(ptr::null_mut());
    }
    let id = u32::try_from(id).expect("a task id fits in u32");
    let fp = gc::current_frame_pointer();
    let (body, limit, floor) = with_tasks(|t| {
        t.reap();
        let shape = t.shape.expect("a started task has a shape");
        let watch = t.high_water;
        let record = t.record(id);
        let low = record.stack.low();
        let limit = fp - shape.size;
        assert!(
            limit >= low + shape.limit_margin,
            "the entry path fits the top of the stack"
        );
        record.started = true;
        record.limit = limit;
        if let Some(watch) = watch {
            watch.paint(low, limit);
        }
        (record.body, limit, low + shape.floor_margin)
    });
    gc::start_stack(fp, limit, floor);
    run_body(body);
    end_task()
}

/// Runs what a task was started for. A failure that escapes it, such as the handler's own
/// exception, ends here: the JVM drops what escapes a virtual thread's handler without a word.
fn run_body(body: Body) {
    {
        let _pause = throw_guard::pause_runtime_entry();
        // A new stack starts far above its limit.
        assert!(!limits::check_stack(), "a task starts above its limit");
        match body {
            Body::Thread => {
                let (runner, thread) = with_tasks(|t| (t.runner, *t.thread_slot()));
                // SAFETY: The registered runner is the compiled `Thread.__jrtRun(Thread)`, and
                // the task's record roots `thread` until the task ends.
                unsafe { runner(thread) };
            }
            Body::Hooks => shutdown::call_runner(),
            #[cfg(test)]
            Body::Test(f) => f(),
        }
    }
    gc::set_pending_exception(ptr::null_mut());
}

/// Ends the running task and switches away for good.
fn end_task() -> ! {
    let to = with_tasks(|t| {
        let Ctx::Task(id) = t.current else {
            panic!("only a task stack ends a task");
        };
        t.sched.terminate(false);
        let index = usize::try_from(id).expect("a task id fits in usize");
        let record = t.records[index]
            .take()
            .expect("a running task has a record");
        t.current = Ctx::Ended;
        JRT_CURRENT_THREAD.store(ptr::null_mut(), Ordering::Relaxed);
        while t.records.last().is_some_and(Option::is_none) {
            t.records.pop();
        }
        if t.records.capacity() > 64 && t.records.capacity() > 4 * t.records.len() {
            t.records.shrink_to(2 * t.records.len());
        }
        if let Some(watch) = &mut t.high_water {
            watch.measure(record.stack.low(), record.limit);
        }
        assert!(
            t.dead.is_none(),
            "an arriving context puts away the last stack"
        );
        t.dead = Some(record.stack);
        t.decide()
    });
    transfer(to);
    unreachable!("an ended task never runs again");
}

/// Stops the running context for good once `begin` has told the scheduler why, and ends the
/// process when the scheduler decides to. Only the OS stack runs again, to end the process.
fn stop(how: Begin) -> ! {
    gc::abandon_running_frames();
    proof_checks::forget_no_switch();
    let to = with_tasks(|t| {
        t.begin(how);
        t.decide()
    });
    let status = transfer(to).expect("a stopped task never runs again");
    std::process::exit(status);
}

/// `System.exit` in a program that can start tasks. The caller blocks for good however deep its
/// own stack is. A hook that calls it stops only itself, because every hook has a task of its
/// own.
fn exit(status: i32) -> ! {
    stop(Begin::Exit(status))
}

/// `Runtime.halt` in a program that can start tasks.
fn halt(status: i32) -> ! {
    stop(Begin::Halt(status))
}

/// Java `main` returned with `status`, 0 or 1 after an uncaught exception. Runs the other
/// tasks and the hooks until the scheduler ends the process, and returns its status.
fn main_returned(status: i32) -> i32 {
    assert!(
        status == 0 || status == 1,
        "main ends with 0, or 1 after an uncaught exception"
    );
    let signal = shutdown::pending_signal();
    let to = with_tasks(|t| {
        assert_eq!(t.current, Ctx::Os, "main returns on the OS stack");
        t.sched.terminate(status != 0);
        t.os.main = None;
        if let Some(signal) = signal {
            t.begin(Begin::Unpolled(signal));
        }
        t.decide()
    });
    transfer(to).expect("the OS stack resumes only to end the process")
}

/// Calls `visit` with each mapped task stack, as `[low, high)`.
pub(crate) fn for_each_stack(visit: &mut dyn FnMut(usize, usize)) {
    with_tasks(|t| {
        let records = t.records.iter().flatten().map(|record| &record.stack);
        for stack in records.chain(&t.pool).chain(&t.hook_stacks).chain(&t.dead) {
            visit(stack.low(), stack.top());
        }
    });
}

fn for_each_root(visit: &mut dyn FnMut(TaskRoot)) {
    with_tasks(|t| t.roots(visit));
}

/// Unmaps every task stack and forgets every task, between in-process runs. Only the OS stack is
/// in use.
pub(crate) fn reset() {
    COOPERATIVE.store(ptr::null_mut(), Ordering::Relaxed);
    IN_USE
        .lock()
        .expect("counting a transfer does not panic")
        .clear();
    JRT_MONITOR_TAG.store(tag_of(0), Ordering::Relaxed);
    JRT_THIN_LOCKS.store(0, Ordering::Relaxed);
    JRT_CURRENT_THREAD.store(ptr::null_mut(), Ordering::Relaxed);
    END_CLAIMED.store(false, Ordering::SeqCst);
    assert!(
        !BORROWED.load(Ordering::Relaxed),
        "no scheduler borrow is live"
    );
    poller::reset();
    // SAFETY: One thread runs the runtime, and no borrow is live.
    let tasks = unsafe { (*TASKS.0.get()).take() };
    if let Some(tasks) = tasks {
        assert_eq!(tasks.current, Ctx::Os, "a reset runs on the OS stack");
        drop(tasks);
    }
}

/// The frame pointer a suspended context saved, which `switch_stacks` pushed above `sp`; it must
/// lie between `sp` and the stack's top.
fn suspended_frame_pointer(sp: usize, top: usize) -> usize {
    let fp = saved_frame_pointer(sp);
    // The messages name no address, so a privileged program's caller cannot learn where its
    // stacks lie.
    assert!(sp < fp, "a suspended frame pointer lies above its sp");
    assert!(
        fp < top,
        "a suspended frame pointer lies below its stack's top"
    );
    fp
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod arch {
    use super::{Stack, task_main};

    /// Taken in this order by `switch_stacks`: the floating-point settings, r15, r14, r13, r12,
    /// rbx, rbp, then the return.
    const SAVED: usize = 8;

    /// The running context's floating-point settings as the word `switch_stacks` saves: MXCSR in
    /// the low half and the x87 control word above it.
    pub(super) fn fp_control() -> usize {
        let mut word = 0usize;
        // SAFETY: The two stores write six bytes of the eight of the local.
        unsafe {
            std::arch::asm!(
                "stmxcsr [{word}]",
                "fnstcw [{word} + 4]",
                word = in(reg) &raw mut word,
                options(nostack, preserves_flags),
            );
        }
        word
    }

    /// Lays out a new task's stack so that the first switch to it returns into `task_entry`
    /// with the task's id in `r12`, a zero frame pointer and the settings `fp_control`. Returns
    /// its `sp`.
    pub(super) fn preset(stack: &Stack, id: u32, fp_control: usize) -> usize {
        let top = stack.top() & !15;
        let entry = task_entry as extern "C" fn() as usize;
        let words: [usize; SAVED] = [fp_control, 0, 0, 0, id as usize, 0, 0, entry];
        let sp = top - size_of_val(&words);
        // SAFETY: The words lie at the top of a mapping no task runs on.
        unsafe { std::ptr::with_exposed_provenance_mut::<[usize; SAVED]>(sp).write(words) };
        sp
    }

    /// The `rbp` a suspended context pushed, the seventh word above its `sp`.
    pub(super) fn saved_frame_pointer(sp: usize) -> usize {
        // SAFETY: A suspended stack holds what `switch_stacks` pushed above `sp`.
        unsafe { std::ptr::with_exposed_provenance::<usize>(sp + 6 * 8).read() }
    }

    /// Saves the callee-saved registers on the running stack, stores its stack pointer through
    /// `save_sp`, and resumes the stack suspended at `load_sp`.
    ///
    /// The control bits of MXCSR and the x87 control word, which a call to C can change, are
    /// saved and restored with them, and loaded only when the two contexts differ. The status
    /// flags stay as they are: the C ABI lets any call change them. An x87 flag that is already
    /// set would trap at once under a word that unmasks it, so such a load clears the flags
    /// first.
    ///
    /// # Safety
    /// `load_sp` must be a suspended context's `sp` or a preset one, and `save_sp` writable.
    #[unsafe(naked)]
    pub(super) unsafe extern "C" fn switch_stacks(save_sp: *mut usize, load_sp: usize) {
        core::arch::naked_asm!(
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "sub rsp, 8",
            "stmxcsr [rsp]",
            "fnstcw [rsp + 4]",
            "mov eax, [rsp]",
            "movzx ecx, word ptr [rsp + 4]",
            "mov [rdi], rsp",
            "mov rsp, rsi",
            // MXCSR takes the incoming control bits and keeps its flags, bits 0 to 5.
            "mov edx, [rsp]",
            "xor edx, eax",
            "and edx, -64",
            "jz 2f",
            "xor eax, edx",
            "mov [rsp], eax",
            "ldmxcsr [rsp]",
            "2:",
            "cmp cx, [rsp + 4]",
            "je 4f",
            "mov cl, [rsp + 4]",
            "not cl",
            "test cl, 0x3f",
            "jz 3f",
            "fnclex",
            "3:",
            "fldcw [rsp + 4]",
            "4:",
            "add rsp, 8",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            "ret",
        )
    }

    /// Where a new task's first switch returns: calls `task_main` with the id `preset` left in
    /// `r12`, on an aligned stack.
    #[unsafe(naked)]
    extern "C" fn task_entry() {
        core::arch::naked_asm!(
            "mov rdi, r12",
            "and rsp, -16",
            "call {main}",
            "ud2",
            main = sym task_main,
        )
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod arch {
    use super::{Stack, task_main};

    /// The bytes `switch_stacks` saves: x19–x28, x29, x30, d8–d15 and FPCR, rounded up to the
    /// stack's alignment.
    const FRAME: usize = 176;

    /// The running context's floating-point settings, FPCR. The status flags are in FPSR.
    pub(super) fn fp_control() -> usize {
        let fpcr: usize;
        // SAFETY: Reading FPCR has no effect.
        unsafe {
            std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
        }
        fpcr
    }

    /// Lays out a new task's stack so that the first switch to it returns into `task_entry`
    /// with the task's id in `x19`, a zero frame pointer and the settings `fp_control`. Returns
    /// its `sp`.
    pub(super) fn preset(stack: &Stack, id: u32, fp_control: usize) -> usize {
        let top = stack.top() & !15;
        let sp = top - FRAME;
        let mut words = [0usize; FRAME / 8];
        words[0] = id as usize;
        // x29 at 80 stays 0; x30 at 88 is where `ret` goes.
        words[11] = task_entry as extern "C" fn() as usize;
        words[20] = fp_control;
        // SAFETY: The words lie at the top of a mapping no task runs on.
        unsafe { std::ptr::with_exposed_provenance_mut::<[usize; FRAME / 8]>(sp).write(words) };
        sp
    }

    /// The `x29` a suspended context stored, 80 bytes above its `sp`.
    pub(super) fn saved_frame_pointer(sp: usize) -> usize {
        // SAFETY: A suspended stack holds the registers `switch_stacks` stored above `sp`.
        unsafe { std::ptr::with_exposed_provenance::<usize>(sp + 80).read() }
    }

    /// Saves the callee-saved registers on the running stack, stores its stack pointer through
    /// `save_sp`, and resumes the stack suspended at `load_sp`.
    ///
    /// FPCR, which a call to C can change, is saved and restored with them, and written only when
    /// the two contexts differ. The status flags in FPSR stay as they are: the C ABI lets any
    /// call change them.
    ///
    /// # Safety
    /// `load_sp` must be a suspended context's `sp` or a preset one, and `save_sp` writable.
    #[unsafe(naked)]
    pub(super) unsafe extern "C" fn switch_stacks(save_sp: *mut usize, load_sp: usize) {
        core::arch::naked_asm!(
            "sub sp, sp, #176",
            "stp x19, x20, [sp, #0]",
            "stp x21, x22, [sp, #16]",
            "stp x23, x24, [sp, #32]",
            "stp x25, x26, [sp, #48]",
            "stp x27, x28, [sp, #64]",
            "stp x29, x30, [sp, #80]",
            "stp d8, d9, [sp, #96]",
            "stp d10, d11, [sp, #112]",
            "stp d12, d13, [sp, #128]",
            "stp d14, d15, [sp, #144]",
            "mrs x9, fpcr",
            "str x9, [sp, #160]",
            "mov x10, sp",
            "str x10, [x0]",
            "mov sp, x1",
            "ldr x10, [sp, #160]",
            "cmp x9, x10",
            "b.eq 2f",
            "msr fpcr, x10",
            "2:",
            "ldp x19, x20, [sp, #0]",
            "ldp x21, x22, [sp, #16]",
            "ldp x23, x24, [sp, #32]",
            "ldp x25, x26, [sp, #48]",
            "ldp x27, x28, [sp, #64]",
            "ldp x29, x30, [sp, #80]",
            "ldp d8, d9, [sp, #96]",
            "ldp d10, d11, [sp, #112]",
            "ldp d12, d13, [sp, #128]",
            "ldp d14, d15, [sp, #144]",
            "add sp, sp, #176",
            "ret",
        )
    }

    /// Where a new task's first switch returns: calls `task_main` with the id `preset` left in
    /// `x19`. The stack is aligned already.
    #[unsafe(naked)]
    extern "C" fn task_entry() {
        core::arch::naked_asm!(
            "mov x0, x19",
            "bl {main}",
            "brk #0",
            main = sym task_main,
        )
    }
}

#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
mod arch {
    use super::Stack;

    /// No switch saves them here.
    pub(super) fn fp_control() -> usize {
        0
    }

    pub(super) fn preset(_stack: &Stack, _id: u32, _fp_control: usize) -> usize {
        panic!("task stacks switch on x86-64 and aarch64 only")
    }

    pub(super) fn saved_frame_pointer(_sp: usize) -> usize {
        panic!("task stacks switch on x86-64 and aarch64 only")
    }

    pub(super) unsafe extern "C" fn switch_stacks(_save_sp: *mut usize, _load_sp: usize) {
        panic!("task stacks switch on x86-64 and aarch64 only")
    }
}

use arch::{fp_control, preset, saved_frame_pointer, switch_stacks};

/// AddressSanitizer's fiber interface, which tells it which stack is running, so its view of the
/// stack and its fake stacks follow each switch.
#[cfg(jrt_asan)]
mod asan {
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(super) fn __sanitizer_start_switch_fiber(
            fake_stack_save: *mut *mut c_void,
            bottom: *const c_void,
            size: usize,
        );
        fn __sanitizer_finish_switch_fiber(
            fake_stack_save: *mut c_void,
            bottom_old: *mut *const c_void,
            size_old: *mut usize,
        );
        pub(super) fn __asan_unpoison_memory_region(addr: *const c_void, size: usize);
        /// A suspended task's frames hold the only pointers to what it allocated, so the leak
        /// check at exit scans every task stack.
        pub(super) fn __lsan_register_root_region(p: *const c_void, size: usize);
        pub(super) fn __lsan_unregister_root_region(p: *const c_void, size: usize);
    }

    /// Tells the sanitizer the switch finished, and keeps the OS stack's extent when the switch
    /// came from it.
    ///
    /// # Safety
    /// `fake_stack` is what `__sanitizer_start_switch_fiber` saved when this context was
    /// suspended, or null on its first arrival.
    pub(super) unsafe fn arrived(fake_stack: *mut c_void) {
        let mut bottom: *const c_void = std::ptr::null();
        let mut size = 0;
        // SAFETY: Both out-pointers are live locals; the caller vouches for `fake_stack`.
        unsafe { __sanitizer_finish_switch_fiber(fake_stack, &mut bottom, &mut size) };
        super::with_tasks(|t| {
            if t.arrived_from_os {
                t.os.bounds = (bottom.addr(), size);
            }
        });
    }
}

/// The deepest a task's code ran below its limit, measured when `JRT_TASK_STACK_HIGH_WATER`
/// names a file, in test builds and in builds with `--cfg jrt_high_water`. Each task's stack is
/// filled with a pattern below its limit when it starts, and read back when it ends. At exit the
/// file gets the deepest any task reached, then the margin the limit keeps above the guard, then
/// the floor's.
mod high_water {
    const PATTERN: usize = 0x5a5a_5a5a_5a5a_5a5a;
    const VAR: &str = "JRT_TASK_STACK_HIGH_WATER";

    #[derive(Clone, Copy)]
    pub(super) struct Watch {
        deepest: usize,
    }

    impl Watch {
        pub(super) fn from_env() -> Option<Watch> {
            if !cfg!(any(debug_assertions, jrt_high_water))
                || cfg!(miri)
                || crate::privilege::own_variable(VAR).is_none()
            {
                return None;
            }
            // SAFETY: `report` is an `extern "C" fn()` that does not unwind.
            assert_eq!(unsafe { libc::atexit(report) }, 0);
            Some(Watch { deepest: 0 })
        }

        /// Fills `low..limit`, which no frame of the starting task uses yet.
        pub(super) fn paint(self, low: usize, limit: usize) {
            for addr in (low..limit).step_by(size_of::<usize>()) {
                // SAFETY: The range is the task's own stack below its limit, unused so far.
                unsafe {
                    std::ptr::with_exposed_provenance_mut::<usize>(addr).write_volatile(PATTERN)
                };
            }
        }

        /// Reads back a stack whose task has ended.
        pub(super) fn measure(&mut self, low: usize, limit: usize) {
            let mut lowest = low;
            while lowest < limit {
                // SAFETY: The range is the ended task's stack below its limit.
                let word =
                    unsafe { std::ptr::with_exposed_provenance::<usize>(lowest).read_volatile() };
                if word != PATTERN {
                    break;
                }
                lowest += size_of::<usize>();
            }
            self.deepest = self.deepest.max(limit - lowest);
        }
    }

    extern "C" fn report() {
        // A process that ran its program in memory has reset the tasks before it exits.
        if super::cooperative().is_none() {
            return;
        }
        let line = super::with_tasks(|t| {
            let shape = t.shape;
            let mut watch = t.high_water.expect("armed before exit");
            for record in t.records.iter().flatten().filter(|r| r.started) {
                watch.measure(record.stack.low(), record.limit);
            }
            shape.map(|s| format!("{} {} {}", watch.deepest, s.limit_margin, s.floor_margin))
        });
        if let (Some(line), Some(path)) = (line, crate::privilege::own_variable(VAR)) {
            std::fs::write(path, line).expect("the high-water file is writable");
        }
    }
}

// Only a program that can register a hook links the items below. They stand after every item
// that other programs link, so those programs' panic locations keep their lines.

/// The task paths of a program that can register a hook: [`JRT_TASK_PATHS`] with an `exit` and a
/// `halt` that act on a pending signal, a way to begin the shutdown for a signal, a way to wait
/// that lets the hooks run, and the transfers under way. The compiler names this table in place
/// of that one in such a program, so no other program links it.
#[unsafe(no_mangle)]
pub static JRT_HOOK_TASK_PATHS: Cooperative = Cooperative {
    roots: for_each_root,
    exit: hooked_exit,
    halt: hooked_halt,
    hook_wait: Some(hooked_wait),
    main_returned,
    identity_hash,
    reserved: 0,
    set_current_thread,
    init_begin,
    init_end,
    thin_locks,
    hook_begin: Some(begin_for_signal),
    hook_transfer: Some(count_transfer),
};

/// How long a task runs during the shutdown, in nanoseconds, before it lets the others run at
/// its next poll or wait.
const SLICE: u64 = 10_000_000;

/// When the running slice ends, as [`Monotonic`] reads the time. It is zero, so already past,
/// when the shutdown begins, and the first poll or wait after it lets the hooks run.
static SLICE_END: AtomicU64 = AtomicU64::new(0);

/// A compiled poll found the poll request set: a signal is pending, or the shutdown is under
/// way. A pending signal begins the shutdown, keeping the running task alive. After that the poll
/// returns at once until the running slice ends, and then lets the others run ([`give_way`]).
pub(crate) fn poll_signal() {
    // In a callback from C a signal waits for C to return.
    if gc::in_callback() {
        return;
    }
    let signal = shutdown::pending_signal();
    let now = Monotonic.now();
    if signal.is_none() && now < SLICE_END.load(Ordering::Relaxed) {
        return;
    }
    stack_trace::assert_polled_in_program_code();
    if let Some(signal) = signal {
        begin_for_signal(signal);
    }
    give_way(now);
}

/// Begins the shutdown for `signal`, which is pending, keeping the running task alive. When the
/// last hook was removed after the signal came, the shutdown has nothing to run: the task stops
/// here and the process ends with the signal's status.
fn begin_for_signal(signal: i32) {
    if shutdown::hook_count() == 0 {
        stop(Begin::Signal(signal));
    }
    with_tasks(|t| t.begin(Begin::Unpolled(signal)));
}

/// `System.exit` in a program that can register a hook. A pending signal came first, so it begins
/// the shutdown and the status is the signal's.
fn hooked_exit(status: i32) -> ! {
    if let Some(signal) = shutdown::pending_signal() {
        begin_for_signal(signal);
    }
    exit(status)
}

/// `Runtime.halt` in a program that can register a hook. A pending signal begins the shutdown,
/// and its ready hooks run first, as they would have on a JVM since the signal came. Hooks that
/// all end by then end the process with the signal's status. In a callback from C no hook can
/// run, so the halt is at once.
fn hooked_halt(status: i32) -> ! {
    if !gc::in_callback()
        && let Some(signal) = shutdown::pending_signal()
    {
        begin_for_signal(signal);
        // Without a deadline a hook could keep the halt from taking effect, so it is then at
        // once.
        if start_halt_deadline(status) {
            // The caller never runs again, so the hooks run as they do under an `exit`.
            gc::abandon_running_frames();
            proof_checks::forget_no_switch();
            hooks_go_first(ptr::null_mut());
        }
    }
    halt(status)
}

/// Set by the first of the scheduler and a halt's deadline to end the process.
static END_CLAIMED: AtomicBool = AtomicBool::new(false);

/// How much longer than [`HOOKS_GO_FIRST`] a halt's deadline waits, so that a halting task that
/// gets the thread back ends the process itself.
const HALT_HELD_GRACE: Nanos = 100_000_000;

/// The scheduler's claim on the end of the process. A halt's deadline that claimed it first is
/// about to end the process with its own status, so this waits for that.
fn claim_end() {
    if END_CLAIMED.swap(true, Ordering::SeqCst) {
        loop {
            // SAFETY: `pause` has no preconditions.
            unsafe { libc::pause() };
        }
    }
}

/// Starts a thread that ends the process with `status` if the scheduler has not ended it in time.
/// A hook can hold the thread that runs Java in a call that never returns, such as an open of a
/// FIFO. Returns false when the system refuses the thread.
fn start_halt_deadline(status: i32) -> bool {
    let status = usize::try_from(status.cast_unsigned()).expect("a u32 fits in usize");
    let mut all = MaybeUninit::<libc::sigset_t>::uninit();
    let mut before = MaybeUninit::<libc::sigset_t>::uninit();
    let mut thread: libc::pthread_t = 0;
    // SAFETY: Every pointer is to a live local. `sigfillset` initializes `all`, and
    // `pthread_sigmask` initializes `before`. The thread takes its argument as a number.
    let made = unsafe {
        assert_eq!(libc::sigfillset(all.as_mut_ptr()), 0);
        // The thread takes its maker's mask, so no handler ever runs on it.
        assert_eq!(
            libc::pthread_sigmask(libc::SIG_SETMASK, all.as_ptr(), before.as_mut_ptr()),
            0
        );
        let made = libc::pthread_create(
            &mut thread,
            ptr::null(),
            end_halt_when_due,
            ptr::without_provenance_mut(status),
        );
        assert_eq!(
            libc::pthread_sigmask(libc::SIG_SETMASK, before.as_ptr(), ptr::null_mut()),
            0
        );
        made
    };
    if made != 0 {
        return false;
    }
    // SAFETY: `thread` was just made, and nothing joins it.
    assert_eq!(unsafe { libc::pthread_detach(thread) }, 0);
    true
}

/// A halt deadline's whole life. It runs no Java and touches no heap.
extern "C" fn end_halt_when_due(status: *mut libc::c_void) -> *mut libc::c_void {
    thread::sleep(Duration::from_nanos(HOOKS_GO_FIRST + HALT_HELD_GRACE));
    if !END_CLAIMED.swap(true, Ordering::SeqCst) {
        let status = u32::try_from(status.addr()).expect("the argument is a status");
        // SAFETY: `_exit` has no preconditions.
        unsafe { libc::_exit(status.cast_signed()) };
    }
    ptr::null_mut()
}

/// Starts a new slice and runs the other ready tasks before the running one goes on: the ready
/// hooks first when the running task is not a hook ([`Scheduler::hooks_first`]).
///
/// A poll can stand after a handler reads the pending exception and before it clears it. The
/// pending exception is process-wide, so the task keeps it rooted on its own stack while the
/// others run, and puts it back.
fn give_way(now: Nanos) {
    rooted(ptr::null_mut(), || switch_slice(now));
}

/// Runs `switch`, which lets other tasks run, with `root` and the pending exception kept alive.
pub(crate) fn rooted<R>(root: *mut gc::JrtObjectHeader, switch: impl FnOnce() -> R) -> R {
    let pending = gc::get_pending_exception();
    gc::set_pending_exception(ptr::null_mut());
    let result = gc::with_gc_roots([root, pending], |_| switch());
    gc::set_pending_exception(pending);
    result
}

/// The running task, in a program that can start one.
pub(crate) fn current_task() -> TaskRef {
    with_tasks(|t| t.sched.running())
}

/// Parks the running task until its I/O may have progressed, its time comes, or, for a virtual
/// thread, it is interrupted. Returns which.
pub(crate) fn park_io(wait: IoWait, timeout: Timeout) -> Wake {
    with_tasks(|t| match t.sched.io_block(wait, timeout) {
        Outcome::Done(wake) => Ok(wake),
        Outcome::Blocked => Err(t.decide()),
    })
    .unwrap_or_else(block_on)
}

/// [`park_io`] in a callback from C, which keeps the thread: the whole program waits until `fd`
/// may have progressed in `direction`, or its time comes. A call that is `queued` waits for the
/// call of another task, which cannot run, so only its time ends that. A signal waits for C.
pub(crate) fn hold_for_io(
    fd: i32,
    direction: Direction,
    queued: bool,
    wait: IoWait,
    timeout: Timeout,
) -> Wake {
    if !queued
        && wait == IoWait::Virtual
        && with_tasks(|t| t.sched.is_interrupted(t.sched.running()))
    {
        return Wake::Interrupted;
    }
    if queued && timeout == Timeout::Never {
        crate::upcalls::cannot_switch();
    }
    // `poll` leaves out an entry with a negative descriptor.
    let mut poll = libc::pollfd {
        fd: if queued { -1 } else { fd },
        events: match direction {
            Direction::In => libc::POLLIN,
            Direction::Out => libc::POLLOUT,
        },
        revents: 0,
    };
    loop {
        let millis = match timeout {
            Timeout::Never => -1,
            Timeout::At(until) => {
                let left = until.saturating_sub(Monotonic.now());
                if left == 0 {
                    return Wake::TimedOut;
                }
                // Rounded up, so the wait does not end early.
                i32::try_from(left.div_ceil(1_000_000)).unwrap_or(i32::MAX)
            }
        };
        // SAFETY: One `pollfd`, a live local.
        match unsafe { libc::poll(&mut poll, 1, millis) } {
            0 => {}
            1.. => return Wake::Io,
            _ => assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EINTR),
                "poll on one entry succeeds"
            ),
        }
    }
}

/// Readies a task parked by [`park_io`].
pub(crate) fn io_ready(task: TaskRef) {
    with_tasks(|t| t.sched.io_ready(task));
}

/// Lets the others run when the running slice has ended, so that a task whose calls never wait
/// does not keep the only thread.
pub(crate) fn give_way_if_due() {
    let now = Monotonic.now();
    if now >= SLICE_END.load(Ordering::Relaxed) {
        give_way(now);
    }
}

fn switch_slice(now: Nanos) {
    with_tasks(|t| t.sched.hooks_first());
    yield_slice(now);
}

/// Yields. The next task and this task on its return each get a whole slice.
fn yield_slice(now: Nanos) {
    SLICE_END.store(now.saturating_add(SLICE), Ordering::Relaxed);
    jrt_task_yield();
    SLICE_END.store(Monotonic.now().saturating_add(SLICE), Ordering::Relaxed);
}

/// A descriptor with a transfer under way.
struct InUse {
    fd: i32,
    transfers: u32,
    /// Whether Java has closed it, so the last transfer to end closes the descriptor.
    closed: bool,
}

static IN_USE: Mutex<Vec<InUse>> = Mutex::new(Vec::new());

/// Counts a transfer, or a close that may wait for one ([`TransferStep`]).
fn count_transfer(step: TransferStep) -> bool {
    let mut in_use = IN_USE.lock().expect("counting a transfer does not panic");
    let at = |fd| in_use.iter().position(|u| u.fd == fd);
    match step {
        TransferStep::Begin(fd) => {
            match at(fd) {
                Some(i) => in_use[i].transfers += 1,
                None => in_use.push(InUse {
                    fd,
                    transfers: 1,
                    closed: false,
                }),
            }
            false
        }
        TransferStep::End(fd) => {
            let i = at(fd).expect("a transfer that ends has begun");
            in_use[i].transfers -= 1;
            in_use[i].transfers == 0 && in_use.swap_remove(i).closed
        }
        TransferStep::Close(fd) => at(fd).is_some_and(|i| {
            in_use[i].closed = true;
            true
        }),
    }
}

/// How long ready hooks run first before an open that can wait for good, or before a halt, in
/// nanoseconds. A hook can itself be waiting, without sleeping, for what the running task does
/// next, so the time has an end. A hook still running then, or asleep, stops for as long as the
/// open waits, or for good at the halt.
const HOOKS_GO_FIRST: Nanos = 1_000_000_000;

/// Lets the ready hooks and the tasks queued behind them run before the running task goes on,
/// until no hook is ready or [`HOOKS_GO_FIRST`] has passed. `root` is kept alive meanwhile.
fn hooks_go_first(root: *mut gc::JrtObjectHeader) {
    let end = Monotonic.now().saturating_add(HOOKS_GO_FIRST);
    rooted(root, || {
        loop {
            let now = Monotonic.now();
            if now >= end || !with_tasks(|t| t.sched.hooks_first()) {
                return;
            }
            yield_slice(now);
        }
    });
}

/// Whether a transfer on `fd` fails where it would have to wait.
fn does_not_block(fd: i32) -> bool {
    // SAFETY: `F_GETFL` only reads.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    flags >= 0 && flags & libc::O_NONBLOCK != 0
}

/// How a task waits in a program that can register a hook ([`Wait`]). A pending signal begins
/// the shutdown, and the task stays alive.
///
/// A wait on a descriptor also returns at once for one that does not block.
///
/// Before the shutdown a wait holds the only thread that runs Java until its descriptor is ready,
/// its time comes or a signal arrives. During it the waiting task lets the others run at each
/// slice end and whenever another task is ready, and otherwise waits at most one slice at a time,
/// so a hook that sleeps, or that another task wakes, runs while this one waits.
fn hooked_wait(wait: Wait) {
    if gc::in_callback() {
        return wait_in_callback(wait);
    }
    let (mut poll, until, root) = match wait {
        Wait::Open { path, root } => {
            if let Some(signal) = shutdown::pending_signal() {
                begin_for_signal(signal);
            }
            // The open may block every task, so the hooks and their threads run first, for a while.
            if shutdown::begun() && shutdown::open_can_wait(path) {
                hooks_go_first(root);
            }
            return;
        }
        Wait::Ready { fd, events, root } => (
            Some(crate::waits::Source {
                fd,
                events,
                revents: 0,
            }),
            None,
            root,
        ),
        Wait::Until(until) => (None, until, ptr::null_mut()),
        Wait::Hooks(ask) => return about_the_hooks(ask),
    };
    let mut ask_flags = true;
    let pending = gc::get_pending_exception();
    gc::set_pending_exception(ptr::null_mut());
    gc::with_gc_roots([root, pending], |_| {
        loop {
            if let Some(signal) = shutdown::pending_signal() {
                begin_for_signal(signal);
            }
            let under_way = shutdown::begun();
            let now = Monotonic.now();
            if under_way && now >= SLICE_END.load(Ordering::Relaxed) {
                switch_slice(now);
                continue;
            }
            let done = match &mut poll {
                Some(poll) => shutdown::ready_now(poll),
                None => until.is_some_and(|until| Instant::now() >= until),
            };
            if done {
                return;
            }
            // A descriptor that is not ready and does not block gives nothing to wait for, because
            // the caller's one attempt fails. The flags are asked once, so a switch during the wait
            // counts from the next call that finds it not ready.
            if let Some(poll) = &poll
                && std::mem::take(&mut ask_flags)
                && does_not_block(poll.fd)
            {
                return;
            }
            if under_way && with_tasks(|t| t.sched.others_ready()) {
                switch_slice(now);
                continue;
            }
            let slice = under_way.then_some(Duration::from_nanos(SLICE));
            let time_left = || {
                let left = until.map(|until| until.saturating_duration_since(Instant::now()));
                let left = match (left, slice) {
                    (Some(left), Some(slice)) => Some(left.min(slice)),
                    (left, slice) => left.or(slice),
                };
                left.map(|left| shutdown::sleep_left(left, Duration::ZERO))
            };
            let fds = match &mut poll {
                Some(poll) => std::slice::from_mut(poll),
                None => &mut [],
            };
            // A signal it returns is begun at the top of the loop.
            let _ = shutdown::wait_unless_signalled(fds, time_left);
        }
    });
    gc::set_pending_exception(pending);
}

/// [`hooked_wait`] in a callback from C, which keeps the thread: it blocks, or leaves the
/// caller to block, and a signal waits for C to return.
fn wait_in_callback(wait: Wait) {
    match wait {
        Wait::Open { .. } | Wait::Hooks(_) => {}
        // The caller's one attempt fails on a descriptor that is not ready and does not block.
        Wait::Ready { fd, .. } if does_not_block(fd) => {}
        Wait::Ready { fd, events, .. } => {
            let mut poll = libc::pollfd {
                fd,
                events,
                revents: 0,
            };
            // A failure is the caller's to find.
            // SAFETY: One `pollfd`, a live local.
            unsafe { libc::poll(&mut poll, 1, -1) };
        }
        Wait::Until(Some(until)) => {
            std::thread::sleep(until.saturating_duration_since(Instant::now()));
        }
        Wait::Until(None) => crate::upcalls::cannot_switch(),
    }
}

/// [`shutdown::Wait::Hooks`].
fn about_the_hooks(ask: shutdown::Hooks) {
    match ask {
        shutdown::Hooks::Awaiting(signal) => {
            *signal = with_tasks(|t| t.sched.signal_a_hook_awaits());
        }
        shutdown::Hooks::Turn => {
            let now = Monotonic.now();
            rooted(ptr::null_mut(), || switch_slice(now));
        }
    }
}

/// The lowest usable address of the running stack, in a program that calls C.
pub(crate) fn running_stack_low() -> usize {
    with_tasks(|t| match t.current {
        Ctx::Os => limits::native_stack_low(),
        Ctx::Task(id) => t.record(id).stack.low(),
        Ctx::Ended => panic!("an ended task calls no C"),
    })
}

/// The smallest guard below a task's stack in a program that calls C. A C function's frame may be
/// larger than a page, and task stacks lie next to each other.
const C_GUARD: usize = 64 * 1024;

/// Widens the guard of every task stack mapped from now on. The synthesized `main` of a program
/// that calls C and can start a task calls this after [`jrt_set_task_runner`].
#[unsafe(no_mangle)]
pub extern "C" fn jrt_native_task_guard() {
    with_tasks(|t| {
        assert!(t.shape.is_none(), "no task has started");
        t.page = t.page.max(C_GUARD);
    });
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::{gc::ClassMeta, sched::LockWord};

    /// Stacks mapped since the process started.
    pub(super) static MAPPED: AtomicUsize = AtomicUsize::new(0);

    /// What the test tasks record, in order.
    static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

    fn log(entry: impl Into<String>) {
        LOG.lock().expect("no test task panics").push(entry.into());
    }

    fn take_log() -> Vec<String> {
        std::mem::take(&mut *LOG.lock().expect("no test task panics"))
    }

    extern "C" fn no_runner(_: *mut JrtObjectHeader) {
        unreachable!("test tasks run Rust bodies");
    }

    /// Runs `f` with the task runner registered and a 256 KiB stack size armed, then resets. Its
    /// own frame is the OS stack's top, as the C-ABI `main`'s is in a program.
    #[inline(never)]
    fn with_runner(f: impl FnOnce()) {
        let _guard = gc::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::reset_runtime();
        take_log();
        // SAFETY: No tables: both lengths are 0.
        unsafe { gc::jrt_gc_init_stack_maps(ptr::null(), 0, ptr::null(), 0) };
        limits::jrt_arm_limits(0, 256 * 1024);
        // SAFETY: Test tasks never call the runner.
        unsafe { jrt_set_task_runner(no_runner as *const (), 0, &JRT_TASK_PATHS, 0, 0) };
        f();
        crate::reset_runtime();
        assert!(cooperative().is_none(), "a reset forgets the task runner");
    }

    fn spawn(body: fn()) {
        with_tasks(|t| t.start(Body::Test(body), ptr::null_mut(), true, false, false))
            .expect("the system gives a test task a stack");
    }

    fn yield_until_done() {
        while jrt_task_live() > 0 {
            jrt_task_yield();
        }
    }

    /// A `Thread` the slot can hold. Nothing collects, so nothing reads it.
    fn fake_thread(n: usize) -> *mut JrtObjectHeader {
        ptr::without_provenance_mut(n * 16)
    }

    fn loaded() -> *mut JrtObjectHeader {
        JRT_CURRENT_THREAD.load(Ordering::Relaxed)
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn the_current_thread_slot_follows_the_running_task() {
        fn body() {
            assert_eq!(loaded(), ptr::null_mut(), "a new task has not asked");
            jrt_set_current_thread(fake_thread(2));
            assert_eq!(loaded(), fake_thread(2));
            jrt_task_yield();
            assert_eq!(loaded(), fake_thread(2));
            log("body ran");
        }
        with_runner(|| {
            assert_eq!(loaded(), ptr::null_mut());
            jrt_set_current_thread(fake_thread(1));
            spawn(body);
            assert_eq!(loaded(), fake_thread(1), "a start does not switch");
            jrt_task_yield();
            assert_eq!(loaded(), fake_thread(1));
            yield_until_done();
            assert_eq!(loaded(), fake_thread(1), "after a task ended");
            assert_eq!(take_log(), ["body ran"]);
        });
        assert_eq!(loaded(), ptr::null_mut(), "a reset clears the slot");
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn tasks_run_in_fifo_order_and_main_runs_between_rounds() {
        with_runner(|| {
            spawn(|| {
                log("a1");
                jrt_task_yield();
                log("a2");
            });
            spawn(|| {
                log("b1");
                jrt_task_yield();
                log("b2");
                jrt_task_yield();
                log("b3");
            });
            log("m1");
            jrt_task_yield();
            log("m2");
            yield_until_done();
            log("m3");
            assert_eq!(take_log(), ["m1", "a1", "b1", "m2", "a2", "b2", "b3", "m3"]);
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_task_gets_exactly_the_requested_depth_and_its_frame_chain_ends_at_its_top() {
        with_runner(|| {
            spawn(|| {
                let fp = gc::current_frame_pointer();
                let limit = gc::JRT_STACK_LIMIT.load(Ordering::Relaxed);
                let top = with_tasks(|t| {
                    let Ctx::Task(id) = t.current else {
                        panic!("a task runs");
                    };
                    let shape = t.shape.expect("a started task has a shape");
                    assert!(t.record(id).limit == limit);
                    assert!(t.record(id).stack.low() + shape.limit_margin <= limit);
                    limit + shape.size
                });
                let end = gc::walk_frames(top, fp, |_, _| true);
                log(format!("depth {} chain {}", top - limit, end == top));
            });
            yield_until_done();
            assert_eq!(take_log(), [format!("depth {} chain true", 256 * 1024)]);
        });
    }

    static SMALL: ClassMeta = test_meta(b"Small", 16);
    static LARGE: ClassMeta = test_meta(b"Large", 8192);

    const fn test_meta(name: &'static [u8], instance_size: u32) -> ClassMeta {
        ClassMeta {
            name_ptr: name.as_ptr(),
            name_len: name.len(),
            instance_size,
            flags: 0,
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
        }
    }

    const MARK: u64 = 0x0123_4567_89ab_cdef;

    /// Allocates an object of `meta` and writes `MARK` into its first field.
    fn marked(meta: &'static ClassMeta) -> *mut JrtObjectHeader {
        // SAFETY: `meta` is a static descriptor.
        let obj = unsafe { gc::jrt_alloc_object(meta) };
        // SAFETY: Both test classes have at least 16 bytes, so offset 8 is inside the object.
        unsafe { obj.cast::<u8>().add(8).cast::<u64>().write(MARK) };
        obj
    }

    fn still_marked(obj: *mut JrtObjectHeader) -> bool {
        // SAFETY: As in `marked`.
        unsafe { obj.cast::<u8>().add(8).cast::<u64>().read() == MARK }
    }

    /// A task roots a slab object and a large object, then waits in the ready queue while the
    /// other task and `main` fill the heap and collect.
    fn suspended_roots_survive(stress: usize) {
        with_runner(|| {
            gc::set_stress_interval(stress);
            spawn(|| {
                let small = marked(&SMALL);
                let objs = gc::with_gc_roots([small], |_| [small, marked(&LARGE)]);
                // The collector does not move objects, so the rooted pointers stay valid.
                gc::with_gc_roots(objs, |_| {
                    for _ in 0..3 {
                        jrt_task_yield();
                    }
                    let kept = objs.iter().all(|&obj| still_marked(obj));
                    log(format!("kept {kept}"));
                });
            });
            spawn(|| {
                for _ in 0..3 {
                    for _ in 0..500 {
                        marked(&SMALL);
                    }
                    marked(&LARGE);
                    gc::jrt_gc_collect();
                    jrt_task_yield();
                }
            });
            for _ in 0..4 {
                marked(&LARGE);
                gc::jrt_gc_collect();
                jrt_task_yield();
            }
            yield_until_done();
            gc::jrt_gc_collect();
            assert_eq!(take_log(), ["kept true"]);
            assert_eq!(
                gc::JRT_GC_ALLOC.bytes_live.load(Ordering::Relaxed),
                0,
                "nothing the ended tasks rooted stays live"
            );
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_suspended_task_keeps_its_objects_through_a_plain_sweep() {
        suspended_roots_survive(0);
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_suspended_task_keeps_its_objects_through_a_stress_sweep() {
        suspended_roots_survive(1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    #[expect(
        clippy::redundant_closure,
        reason = "an `extern \"C\"` function does not coerce to `fn()`"
    )]
    fn finished_stacks_are_reused_up_to_the_pool_cap() {
        with_runner(|| {
            let many = POOL_CAP + 8;
            let before = MAPPED.load(Ordering::Relaxed);
            for _ in 0..many {
                spawn(|| jrt_task_yield());
            }
            yield_until_done();
            assert_eq!(MAPPED.load(Ordering::Relaxed) - before, many);
            // The last task's stack waits for the next arrival to put it away.
            assert_eq!(with_tasks(|t| t.pool.len()), POOL_CAP);

            for _ in 0..many {
                spawn(|| jrt_task_yield());
            }
            yield_until_done();
            assert_eq!(
                MAPPED.load(Ordering::Relaxed) - before,
                many + (many - POOL_CAP),
                "the pool gives each of its stacks to a new task"
            );
            assert!(with_tasks(|t| t.records.is_empty()));
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_reset_unmaps_the_stacks_of_suspended_tasks() {
        with_runner(|| {
            for _ in 0..3 {
                spawn(|| {
                    loop {
                        jrt_task_yield();
                    }
                });
            }
            jrt_task_yield();
            jrt_task_yield();
            assert_eq!(jrt_task_live(), 3);
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_switch_refuses_a_reserve_scope_a_pending_exception_and_a_scheduler_borrow() {
        with_runner(|| {
            let in_reserve = std::panic::catch_unwind(|| {
                gc::in_reserve(|| gc::swap_stack_state(StackState::FRESH))
            });
            assert!(in_reserve.is_err());
            gc::restart_stack_limit(0, 0);

            gc::set_pending_exception(ptr::NonNull::<JrtObjectHeader>::dangling().as_ptr());
            let pending = std::panic::catch_unwind(|| gc::swap_stack_state(StackState::FRESH));
            assert!(pending.is_err());
            gc::set_pending_exception(ptr::null_mut());

            spawn(|| {});
            let borrowed = std::panic::catch_unwind(|| with_tasks(|_| transfer(Ctx::Task(0))));
            assert!(borrowed.is_err());
            BORROWED.store(false, Ordering::Relaxed);
            yield_until_done();
        });
    }

    /// The object the test tasks of one test share; `main` keeps it rooted.
    static OBJ: AtomicPtr<JrtObjectHeader> = AtomicPtr::new(ptr::null_mut());

    fn obj() -> *mut JrtObjectHeader {
        OBJ.load(Ordering::Relaxed)
    }

    fn with_object(f: impl FnOnce(*mut JrtObjectHeader)) {
        let o = marked(&SMALL);
        OBJ.store(o, Ordering::Relaxed);
        gc::with_gc_roots([o], |_| f(o));
        OBJ.store(ptr::null_mut(), Ordering::Relaxed);
    }

    fn word(o: *mut JrtObjectHeader) -> LockWord {
        // SAFETY: Every test object is rooted while the test reads it.
        LockWord::decode(unsafe { *gc::header_word(o) })
    }

    fn enter(o: *mut JrtObjectHeader) {
        // SAFETY: As in `word`.
        unsafe { jrt_monitor_enter(o) }
    }

    fn exit(o: *mut JrtObjectHeader) {
        // SAFETY: As in `word`.
        unsafe { jrt_monitor_exit(o) }
    }

    fn hash(o: *mut JrtObjectHeader) -> u32 {
        // SAFETY: As in `word`.
        u32::try_from(unsafe { gc::identity_hash(o) }).expect("a hash is positive")
    }

    fn holds(o: *mut JrtObjectHeader) -> bool {
        // SAFETY: As in `word`.
        unsafe { jrt_holds_lock(o) == 1 }
    }

    /// What compiled code's inline `monitorenter` does to an unlocked word.
    fn inline_enter(o: *mut JrtObjectHeader) {
        // SAFETY: As in `word`.
        let word = unsafe { gc::header_word(o) };
        assert_eq!(*word, 0, "the inline path takes only an unlocked word");
        *word = JRT_MONITOR_TAG.load(Ordering::Relaxed);
        JRT_THIN_LOCKS.fetch_add(1, Ordering::Relaxed);
    }

    /// What compiled code's inline `monitorexit` does to its own thin word held once.
    fn inline_exit(o: *mut JrtObjectHeader) {
        // SAFETY: As in `word`.
        let word = unsafe { gc::header_word(o) };
        assert_eq!(*word, JRT_MONITOR_TAG.load(Ordering::Relaxed));
        *word = 0;
        JRT_THIN_LOCKS.fetch_sub(1, Ordering::Relaxed);
    }

    fn churn() {
        for _ in 0..200 {
            marked(&SMALL);
        }
        gc::jrt_gc_collect();
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_contended_monitor_goes_to_its_entrants_in_arrival_order() {
        with_runner(|| {
            with_object(|o| {
                enter(o);
                for name in ["a", "b"] {
                    log(name);
                    spawn(|| {
                        enter(obj());
                        log("got");
                        exit(obj());
                    });
                }
                jrt_task_yield();
                log("release");
                exit(o);
                yield_until_done();
                assert_eq!(take_log(), ["a", "b", "release", "got", "got"]);
                assert_eq!(word(o), LockWord::Unlocked);
            });
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_waiter_returns_holding_the_monitor_after_a_notify() {
        with_runner(|| {
            with_object(|o| {
                spawn(|| {
                    let o = obj();
                    enter(o);
                    enter(o);
                    log("wait");
                    // SAFETY: `o` is rooted by `main`.
                    assert_eq!(unsafe { jrt_object_wait(o, 0) }, MONITOR_DONE);
                    assert!(holds(o));
                    log("woke");
                    exit(o);
                    exit(o);
                });
                jrt_task_yield();
                assert!(!holds(o));
                // SAFETY: `o` is rooted.
                assert_eq!(unsafe { jrt_object_notify(o) }, MONITOR_NOT_OWNER);
                enter(o);
                // SAFETY: `o` is rooted.
                assert_eq!(unsafe { jrt_object_notify_all(o) }, MONITOR_DONE);
                log("notified");
                exit(o);
                yield_until_done();
                assert_eq!(take_log(), ["wait", "notified", "woke"]);
                assert_eq!(word(o), LockWord::Unlocked);
            });
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_timed_wait_with_nothing_else_to_run_idles_until_its_deadline() {
        with_runner(|| {
            with_object(|o| {
                enter(o);
                let start = std::time::Instant::now();
                // SAFETY: `o` is rooted.
                assert_eq!(unsafe { jrt_object_wait(o, 30) }, MONITOR_DONE);
                assert!(start.elapsed() >= std::time::Duration::from_millis(30));
                assert!(holds(o));
                exit(o);
                spawn(|| {
                    let o = obj();
                    enter(o);
                    // SAFETY: `o` is rooted by `main`.
                    assert_eq!(unsafe { jrt_object_wait(o, 20) }, MONITOR_DONE);
                    log("timed out");
                    exit(o);
                });
                yield_until_done();
                assert_eq!(take_log(), ["timed out"]);
            });
        });
    }

    /// A hash is assigned once and kept through a hashed object's lock, a hand-off and
    /// collections; a thin-locked object hashed inflates, and its exit writes the hash back.
    fn hashes_survive_locks_and_collections(stress: usize) {
        with_runner(|| {
            gc::set_stress_interval(stress);
            with_object(|o| {
                let h = hash(o);
                enter(o);
                assert!(matches!(word(o), LockWord::Inflated(_)));
                spawn(|| {
                    let o = obj();
                    enter(o);
                    log(format!("hash {}", hash(o)));
                    churn();
                    exit(o);
                });
                jrt_task_yield();
                churn();
                assert_eq!(hash(o), h);
                exit(o);
                yield_until_done();
                assert_eq!(take_log(), [format!("hash {h}")]);
                assert_eq!(word(o), LockWord::Hashed(h));
                churn();
                assert_eq!(hash(o), h);
            });
            let p = marked(&SMALL);
            gc::with_gc_roots([p], |_| {
                enter(p);
                assert!(matches!(word(p), LockWord::Thin { .. }));
                let h = hash(p);
                assert!(matches!(word(p), LockWord::Inflated(_)));
                churn();
                assert_eq!(hash(p), h);
                exit(p);
                assert_eq!(word(p), LockWord::Hashed(h));
                churn();
                assert_eq!(hash(p), h);
            });
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn hashes_survive_locks_and_a_plain_collection() {
        hashes_survive_locks_and_collections(0);
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn hashes_survive_locks_and_a_stress_collection() {
        hashes_survive_locks_and_collections(1);
    }

    /// A held object survives collections that find no other path to it: a thin lock the inline
    /// path took, and a large object whose hash inflated its lock. Marking reaches a second thin
    /// lock, which is rooted, so it finds one of the two the task holds and searches for the
    /// other.
    fn held_objects_survive_with_no_other_root(stress: usize) {
        with_runner(|| {
            gc::set_stress_interval(stress);
            with_object(|rooted| {
                inline_enter(rooted);
                let thin = marked(&SMALL);
                inline_enter(thin);
                let inflated = marked(&LARGE);
                enter(inflated);
                let h = hash(inflated);
                assert!(matches!(word(inflated), LockWord::Inflated(_)));
                churn();
                churn();
                for o in [rooted, thin, inflated] {
                    // SAFETY: Each object is held, so the collections kept it.
                    assert_eq!(unsafe { o.cast::<u8>().add(8).cast::<u64>().read() }, MARK);
                    assert!(holds(o));
                }
                assert!(matches!(word(thin), LockWord::Thin { .. }));
                exit(inflated);
                inline_exit(thin);
                inline_exit(rooted);
                assert_eq!(word(inflated), LockWord::Hashed(h));
                churn();
            });
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn held_objects_survive_a_plain_collection_with_no_other_root() {
        held_objects_survive_with_no_other_root(0);
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn held_objects_survive_a_stress_collection_with_no_other_root() {
        held_objects_survive_with_no_other_root(1);
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_thin_lock_the_inline_path_took_inflates_for_a_contender() {
        with_runner(|| {
            with_object(|o| {
                inline_enter(o);
                spawn(|| {
                    enter(obj());
                    log("got");
                    exit(obj());
                });
                jrt_task_yield();
                assert!(matches!(word(o), LockWord::Inflated(_)));
                assert_eq!(JRT_THIN_LOCKS.load(Ordering::Relaxed), 0);
                log("release");
                exit(o);
                yield_until_done();
                assert_eq!(take_log(), ["release", "got"]);
                assert_eq!(word(o), LockWord::Unlocked);
            });
        });
    }

    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn each_task_keeps_its_own_tag_and_thin_count_across_switches() {
        with_runner(|| {
            with_object(|o| {
                let p = marked(&SMALL);
                gc::with_gc_roots([p], |_| {
                    inline_enter(p);
                    let main_tag = JRT_MONITOR_TAG.load(Ordering::Relaxed);
                    spawn(|| {
                        inline_enter(obj());
                        assert_eq!(JRT_THIN_LOCKS.load(Ordering::Relaxed), 1);
                        jrt_task_yield();
                        assert_eq!(JRT_THIN_LOCKS.load(Ordering::Relaxed), 1);
                        assert!(holds(obj()));
                        inline_exit(obj());
                    });
                    jrt_task_yield();
                    assert_eq!(JRT_MONITOR_TAG.load(Ordering::Relaxed), main_tag);
                    assert_eq!(JRT_THIN_LOCKS.load(Ordering::Relaxed), 1);
                    assert!(holds(p));
                    assert!(!holds(o));
                    assert!(matches!(word(o), LockWord::Thin { .. }));
                    assert_ne!(word(o), word(p));
                    yield_until_done();
                    inline_exit(p);
                    assert_eq!(JRT_THIN_LOCKS.load(Ordering::Relaxed), 0);
                });
            });
        });
    }

    /// A poll that switches while an exception is pending puts back exactly that exception,
    /// which nothing else keeps alive, after another task threw and caught its own and the heap
    /// was swept.
    #[test]
    #[cfg_attr(miri, ignore = "inline assembly")]
    fn a_poll_puts_back_the_pending_exception_after_another_task_throws() {
        for stress in [0, 1] {
            with_runner(|| {
                gc::set_stress_interval(stress);
                spawn(|| {
                    let thrown = marked(&SMALL);
                    log(format!(
                        "pending at the switch {}",
                        gc::get_pending_exception().is_null()
                    ));
                    gc::set_pending_exception(thrown);
                    gc::set_pending_exception(ptr::null_mut());
                    for _ in 0..500 {
                        marked(&SMALL);
                    }
                    gc::jrt_gc_collect();
                });
                let pending = marked(&SMALL);
                gc::set_pending_exception(pending);
                poll_signal();
                let back = gc::get_pending_exception();
                gc::set_pending_exception(ptr::null_mut());
                assert!(back == pending, "the same exception comes back");
                assert!(still_marked(pending), "and it was kept alive");
                yield_until_done();
                assert_eq!(take_log(), ["pending at the switch true"]);
            });
        }
    }
}
