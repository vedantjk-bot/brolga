//! The cooperative scheduler's state machine: tasks, the ready queue, timers, wake
//! registrations, monitors, class-initialization waits and the shutdown transition.
//!
//! It switches no stacks. Every operation acts on the running task and either finishes at once
//! or blocks it. After a task blocks, yields or ends, the caller asks [`Scheduler::schedule`]
//! what to do next. A task that runs again after blocking reads why it woke with
//! [`Scheduler::take_wake`] before its next operation.
//!
//! # Wake protocol
//!
//! A blocked task waits for one or more causes: a timer, a notification, an interrupt, an
//! unpark, a joined task's end, a monitor grant, progress of an I/O operation, a reference for its
//! queue. The first cause commits. Committing removes the
//! task from every list it waits in and cancels its timer before the task becomes ready, so no
//! later cause can end the operation twice or end the next one.
//! - A list membership is removed at once.
//! - A timer entry stays in the heap, but it carries a registration sequence that is never
//!   reused, and the task forgets that sequence. The entry is stale and does nothing when it
//!   reaches the top.
//! - Outside references to a task carry its generation, which is never reused, so an interrupt,
//!   unpark or join aimed at a task that has ended does nothing to a later task with its id.
//!
//! A cause that arrives after the commit may still set the interrupt status. An unpark between a
//! park's commit and its return is spent with it, as on the JVM, where a park consumes the
//! permit as it returns; an unpark after the return leaves a permit.
//!
//! # I/O
//!
//! A task blocked in I/O stands for an operation that something outside the scheduler can still
//! end. While there is one, no deadlock is reported: the caller waits for it with no time limit
//! ([`Next::Idle`]). And while tasks are ready beside it, the caller is asked to poll
//! ([`Next::Poll`]) before the first of them runs and again once each has run. A wait that an
//! [`Next::Idle`] asked for counts as the poll before the tasks it readied.

#![forbid(unsafe_code)]

mod init;
mod list;
mod monitor;
mod queue;
mod shutdown;
mod slab;
mod timers;

#[cfg(test)]
mod check;
#[cfg(test)]
mod explore;
#[cfg(test)]
mod harness;

use std::{collections::BTreeMap, mem};

use list::{Link, List, ListId};
use monitor::Monitor;
use slab::Slab;
use timers::{Entry, Timers};

pub(crate) use init::{InitKey, InitStart};
pub(crate) use monitor::{HASH_LIMIT, LockWord, NotOwner, ObjRef, tag_of, unlocked_hash};
pub use monitor::{THIN_COUNT_SHIFT, THIN_MAX};
#[cfg(test)]
use shutdown::HookStart;
pub(crate) use shutdown::{HookId, ShutdownCause};

/// Monotonic time in nanoseconds.
pub(crate) type Nanos = u64;

/// Where the scheduler reads the time. It reads it only to test a deadline.
pub(crate) trait Clock {
    fn now(&self) -> Nanos;
}

/// Bits of a task id, the width of a thin lock's owner field.
pub(crate) const ID_BITS: u32 = 24;

/// A task, as code outside the scheduler names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(test, derive(Hash))]
pub(crate) struct TaskRef {
    id: u32,
    generation: u64,
}

impl TaskRef {
    /// The id a thin lock records. Another task may reuse it after this one ends.
    pub(crate) fn id(self) -> u32 {
        self.id
    }

    /// The task as one number for Java code to keep: the generation above the id's bits.
    pub(crate) fn handle(self) -> i64 {
        i64::try_from((self.generation << ID_BITS) | u64::from(self.id))
            .expect("fewer than 2^39 tasks start")
    }

    /// The task a [`TaskRef::handle`] names.
    pub(crate) fn from_handle(handle: i64) -> TaskRef {
        let handle = u64::try_from(handle).expect("a task handle is not negative");
        TaskRef {
            id: u32::try_from(handle & ((1 << ID_BITS) - 1)).expect("an id has 24 bits"),
            generation: handle >> ID_BITS,
        }
    }
}

/// What `Thread.getState` reports for a live task, by the ordinal of `Thread.State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum ThreadState {
    Runnable = 1,
    Blocked = 2,
    Waiting = 3,
    TimedWaiting = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Timeout {
    Never,
    At(Nanos),
}

/// Why a blocking operation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) enum Wake {
    /// `park` found or received a permit.
    Unparked,
    /// The task was interrupted. `sleep`, `join` and `wait` clear the status when the task reads
    /// this; `park` keeps it.
    Interrupted,
    /// The deadline passed. For `sleep`, this is the normal end.
    TimedOut,
    /// `notify` or `notifyAll` chose this waiter.
    Notified,
    /// The joined task has ended.
    Joined,
    /// The task now holds the monitor it contended for.
    Granted,
    /// Another task finished initializing the class; test its state again.
    InitEnded,
    /// The I/O operation may have made progress, or it is the task's turn to make one.
    Io,
    /// No task could run, so this waiter of a reference queue collects, which may fill a queue.
    Collect,
}

/// How a task waits for I/O, as `Thread` shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) enum IoWait {
    /// A platform thread is `RUNNABLE` and keeps waiting when it is interrupted.
    Platform,
    /// A virtual thread is `WAITING`, and an interrupt ends the wait and keeps the status set.
    Virtual,
    /// A call behind another of its kind: its thread is `WAITING`, and an interrupt does not end
    /// the wait.
    Queued,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(crate) enum Outcome {
    /// The operation ended without blocking.
    Done(Wake),
    /// The running task is blocked. The caller schedules another and, when this task runs
    /// again, reads its wake.
    Blocked,
}

/// What the scheduler does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(crate) enum Next {
    Run(TaskRef),
    /// A task waits for I/O beside ready ones. Poll for progress without waiting, then schedule
    /// again.
    Poll,
    /// No task is ready. Wait until this deadline, or for progress of an I/O operation where one
    /// is pending, then schedule again. There is no deadline only while one is pending. The
    /// wait collects the events that are there when it ends.
    Idle(Option<Nanos>),
    /// The last non-daemon task has ended. Begin the shutdown, then schedule again.
    BeginShutdown,
    /// End the process with this status.
    Exit(i32),
    /// Every live task waits for something that can no longer happen.
    Deadlock,
}

/// Every task id is in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdsExhausted;

/// What a blocked task waits for, for the deadlock report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Waiting {
    Park,
    /// In `ReferenceQueue.remove`.
    Queue,
    Sleep,
    /// A `join` that waits in the scheduler.
    Join(TaskRef),
    /// A `join` that waits on the monitor of the `Thread` it joins.
    JoinMonitor(ObjRef),
    Wait(ObjRef),
    /// `holder` is the monitor's owner.
    Enter {
        obj: ObjRef,
        holder: TaskRef,
    },
    ClassInit(InitKey),
    /// An I/O operation, which keeps [`Next::Deadlock`] from being reported.
    Io,
    Stopped(Stop),
}

/// Why a task is in a monitor's wait set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) enum WaitFor {
    /// `Object.wait`.
    Notification,
    /// A `Thread.join` that waits on the joined thread's monitor.
    ThreadEnd,
}

/// Why a task stopped for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
pub(crate) enum Stop {
    Exit,
    Signal,
    Halt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
enum State {
    Ready,
    /// In the ready queue, holding the monitor with this index by a grant it has not yet seen.
    Granted(u32),
    Running,
    Blocked(Block),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Hash))]
enum Block {
    Park,
    Sleep,
    Join(TaskRef),
    /// In the monitor's wait set, having released `saved` levels of it.
    Wait {
        monitor: u32,
        saved: u32,
        purpose: WaitFor,
    },
    /// In the monitor's entry queue. A grant installs `saved` levels and wakes with `cause`:
    /// `Granted` for an ordinary entry, the removal cause for a waiter taking the monitor back.
    Enter {
        monitor: u32,
        saved: u32,
        cause: Wake,
    },
    ClassInit(InitKey),
    Io(IoWait),
    /// In `ReferenceQueue.remove` on this queue.
    Queue(ObjRef),
    Stopped(Stop),
}

#[cfg_attr(test, derive(Clone, Hash))]
struct Task {
    generation: u64,
    daemon: bool,
    hook: bool,
    state: State,
    /// The sequence of the task's live timer registration.
    timer: Option<u64>,
    /// Why the last block ended, until the task reads it.
    wake: Option<Wake>,
    /// Reading the wake clears the interrupt status.
    clear_interrupt: bool,
    interrupted: bool,
    permit: bool,
    /// Reading the wake ends a park, which spends any permit given since the commit.
    ends_park: bool,
    /// The wake ends a `sleep` or `join` by its own cause, and an interrupt before the task
    /// reads it ends the call by interrupt instead, as on the JVM.
    interruptible_wake: bool,
    link: Link,
    joiners: List,
    /// Inflated monitors this task owns.
    owned_monitors: u32,
    /// Objects this task holds by a thin lock, whatever their counts.
    thin_locks: u32,
    owned_inits: u32,
}

#[cfg_attr(test, derive(Clone, Hash))]
pub(crate) struct Scheduler<C> {
    clock: C,
    tasks: Slab<Task>,
    next_generation: u64,
    running: Option<TaskRef>,
    main: TaskRef,
    ready: List,
    timers: Timers,
    monitors: Slab<Monitor>,
    inits: BTreeMap<InitKey, init::Entry>,
    non_daemons: usize,
    shutdown: shutdown::State,
    /// How many tasks are blocked in I/O.
    io_blocked: usize,
    /// While a task is blocked in I/O, how many ready tasks run before the next poll.
    round: usize,
    /// The last answer was [`Next::Idle`], so the caller's wait has since polled.
    slept: bool,
    queues: queue::Queues,
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "only the model's tests park, sleep, join or interrupt a task; no runtime entry does"
    )
)]
impl<C: Clock> Scheduler<C> {
    /// A scheduler whose running task is `main`.
    pub(crate) fn new(clock: C) -> Self {
        Self::with_id_bits(clock, ID_BITS)
    }

    /// A scheduler with `bits`-bit task ids, so tests can exhaust and reuse them.
    pub(crate) fn with_id_bits(clock: C, bits: u32) -> Self {
        assert!((1..=ID_BITS).contains(&bits), "task ids have 1 to 24 bits");
        let mut scheduler = Self {
            clock,
            tasks: Slab::new(1 << bits),
            next_generation: 0,
            running: None,
            main: TaskRef {
                id: 0,
                generation: 0,
            },
            ready: List::default(),
            timers: Timers::default(),
            monitors: Slab::new(monitor::INDEX_LIMIT),
            inits: BTreeMap::new(),
            non_daemons: 0,
            shutdown: shutdown::State::default(),
            io_blocked: 0,
            round: 0,
            slept: false,
            queues: queue::Queues::default(),
        };
        let main = scheduler
            .spawn(false)
            .expect("an empty table has room for main");
        assert_eq!(scheduler.schedule(), Next::Run(main));
        scheduler.main = main;
        scheduler
    }

    pub(crate) fn running(&self) -> TaskRef {
        self.running.expect("a task is running")
    }

    pub(crate) fn main(&self) -> TaskRef {
        self.main
    }

    /// Takes the running task's thin-lock count from compiled code, which keeps it outside the
    /// scheduler while the task runs. With no task running the count is 0.
    pub(crate) fn load_thin_locks(&mut self, count: u32) {
        match self.running {
            Some(task) => self.tasks[task.id].thin_locks = count,
            None => assert_eq!(count, 0, "no thin lock is held while no task runs"),
        }
    }

    /// How many objects the tasks hold by thin locks.
    pub(crate) fn thin_locks(&self) -> u32 {
        self.tasks.iter().map(|(_, task)| task.thin_locks).sum()
    }

    /// The objects with a monitor record: each is held, entered or waited on.
    pub(crate) fn monitor_objects(&self) -> impl Iterator<Item = ObjRef> + '_ {
        self.monitors.iter().map(|(_, monitor)| monitor.obj)
    }

    /// The running task's monitor tag and thin-lock count, which compiled code keeps while it
    /// runs. `None` while no task runs.
    pub(crate) fn running_locks(&self) -> Option<(u32, u32)> {
        self.running
            .map(|task| (tag_of(task.id), self.tasks[task.id].thin_locks))
    }

    pub(crate) fn is_alive(&self, task: TaskRef) -> bool {
        self.live_id(task).is_some()
    }

    pub(crate) fn deadline_after(&self, nanos: u64) -> Nanos {
        self.clock.now().saturating_add(nanos)
    }

    /// Starts a task at the tail of the ready queue. The caller keeps running.
    pub(crate) fn spawn(&mut self, daemon: bool) -> Result<TaskRef, IdsExhausted> {
        let generation = self.next_generation;
        let next_generation = generation
            .checked_add(1)
            .expect("task generations are never reused");
        let id = self
            .tasks
            .insert(Task {
                generation,
                daemon,
                hook: false,
                state: State::Ready,
                timer: None,
                wake: None,
                clear_interrupt: false,
                interrupted: false,
                permit: false,
                ends_park: false,
                interruptible_wake: false,
                link: Link::default(),
                joiners: List::default(),
                owned_monitors: 0,
                thin_locks: 0,
                owned_inits: 0,
            })
            .ok_or(IdsExhausted)?;
        self.next_generation = next_generation;
        if !daemon {
            self.non_daemons += 1;
        }
        self.ready.push_back(ListId::Ready, &mut self.tasks, id);
        Ok(TaskRef { id, generation })
    }

    /// Moves expired timers to the ready queue. Then, if another task is ready or blocked in
    /// I/O, which only a poll can end, puts the running task at the tail and returns true; the
    /// caller schedules. Otherwise the running task keeps running.
    pub(crate) fn yield_now(&mut self) -> bool {
        let id = self.me();
        self.fire_expired();
        if self.ready.is_empty() && self.io_blocked == 0 {
            return false;
        }
        self.tasks[id].state = State::Ready;
        self.ready.push_back(ListId::Ready, &mut self.tasks, id);
        self.running = None;
        true
    }

    /// `LockSupport.park`: consumes a permit, returns at once if interrupted, or blocks.
    pub(crate) fn park(&mut self, timeout: Timeout) -> Outcome {
        let id = self.me();
        let task = &mut self.tasks[id];
        if mem::take(&mut task.permit) {
            return Outcome::Done(Wake::Unparked);
        }
        if task.interrupted {
            return Outcome::Done(Wake::Interrupted);
        }
        if self.expired(timeout) {
            return Outcome::Done(Wake::TimedOut);
        }
        self.block(id, Block::Park, timeout)
    }

    /// Ends `task`'s park, or gives it a permit. Does nothing to a task that has ended.
    pub(crate) fn unpark(&mut self, task: TaskRef) {
        let Some(id) = self.live_id(task) else {
            return;
        };
        if self.tasks[id].state == State::Blocked(Block::Park) {
            self.commit(id, Wake::Unparked);
        } else {
            self.tasks[id].permit = true;
        }
    }

    /// `Thread.sleep` until `deadline`.
    pub(crate) fn sleep(&mut self, deadline: Nanos) -> Outcome {
        let id = self.me();
        if mem::take(&mut self.tasks[id].interrupted) {
            return Outcome::Done(Wake::Interrupted);
        }
        if self.expired(Timeout::At(deadline)) {
            return Outcome::Done(Wake::TimedOut);
        }
        self.block(id, Block::Sleep, Timeout::At(deadline))
    }

    /// Waits for `target` to end. A target that has ended returns at once, even when the
    /// running task is interrupted.
    pub(crate) fn join(&mut self, target: TaskRef, timeout: Timeout) -> Outcome {
        let id = self.me();
        let Some(target_id) = self.live_id(target) else {
            return Outcome::Done(Wake::Joined);
        };
        if mem::take(&mut self.tasks[id].interrupted) {
            return Outcome::Done(Wake::Interrupted);
        }
        if self.expired(timeout) {
            return Outcome::Done(Wake::TimedOut);
        }
        let mut joiners = self.tasks[target_id].joiners;
        joiners.push_back(ListId::Joiners(target_id), &mut self.tasks, id);
        self.tasks[target_id].joiners = joiners;
        self.block(id, Block::Join(target), timeout)
    }

    /// Sets `task`'s interrupt status and ends a `sleep`, `join`, `park` or `wait`, and a
    /// virtual thread's wait for I/O. A task contending for a monitor, waiting for a class, or
    /// stopped keeps waiting, as does a platform thread in I/O. A `sleep` or `join` that has
    /// woken but not yet returned ends by the interrupt instead.
    pub(crate) fn interrupt(&mut self, task: TaskRef) {
        let Some(id) = self.live_id(task) else {
            return;
        };
        let task = &mut self.tasks[id];
        task.interrupted = true;
        if mem::take(&mut task.interruptible_wake) {
            task.wake = Some(Wake::Interrupted);
            task.clear_interrupt = true;
            return;
        }
        if let State::Blocked(
            Block::Park
            | Block::Sleep
            | Block::Join(_)
            | Block::Wait { .. }
            | Block::Queue(_)
            | Block::Io(IoWait::Virtual),
        ) = task.state
        {
            self.commit(id, Wake::Interrupted);
        }
    }

    /// Blocks the running task until [`Scheduler::io_ready`] names it, or `timeout` passes. A
    /// virtual thread that is interrupted does not block, and keeps its status.
    pub(crate) fn io_block(&mut self, wait: IoWait, timeout: Timeout) -> Outcome {
        let id = self.me();
        if wait == IoWait::Virtual && self.tasks[id].interrupted {
            return Outcome::Done(Wake::Interrupted);
        }
        if self.expired(timeout) {
            return Outcome::Done(Wake::TimedOut);
        }
        self.io_blocked += 1;
        self.block(id, Block::Io(wait), timeout)
    }

    /// Ends `task`'s wait for I/O. Does nothing to a task that is not in one, which has woken
    /// already or ended.
    pub(crate) fn io_ready(&mut self, task: TaskRef) {
        if let Some(id) = self.live_id(task)
            && matches!(self.tasks[id].state, State::Blocked(Block::Io(_)))
        {
            self.commit(id, Wake::Io);
        }
    }

    /// What `Thread.getState` reports for `task`, or `None` once it has ended.
    pub(crate) fn thread_state(&self, task: TaskRef) -> Option<ThreadState> {
        let id = self.live_id(task)?;
        let task = &self.tasks[id];
        let timed = if task.timer.is_some() {
            ThreadState::TimedWaiting
        } else {
            ThreadState::Waiting
        };
        Some(match task.state {
            State::Ready | State::Granted(_) | State::Running => ThreadState::Runnable,
            State::Blocked(Block::Enter { .. }) => ThreadState::Blocked,
            // The JVM reports a thread that waits for another's class initialization as
            // runnable (probe `EndedToString`).
            State::Blocked(Block::ClassInit(_)) => ThreadState::Runnable,
            State::Blocked(Block::Sleep) => ThreadState::TimedWaiting,
            State::Blocked(Block::Park | Block::Join(_) | Block::Wait { .. } | Block::Queue(_)) => {
                timed
            }
            // As the JVM reports them (probe `Events`).
            State::Blocked(Block::Io(IoWait::Platform)) => ThreadState::Runnable,
            State::Blocked(Block::Io(IoWait::Virtual | IoWait::Queued)) => timed,
            State::Blocked(Block::Stopped(_)) => ThreadState::Waiting,
        })
    }

    /// Sets the interrupt status of `task`, which has not run yet, as its `Thread` had it before
    /// it started.
    pub(crate) fn interrupt_unstarted(&mut self, task: TaskRef) {
        let id = self
            .live_id(task)
            .expect("a task that just started is live");
        assert_eq!(self.tasks[id].state, State::Ready, "the task has not run");
        self.tasks[id].interrupted = true;
    }

    pub(crate) fn is_interrupted(&self, task: TaskRef) -> bool {
        self.live_id(task)
            .is_some_and(|id| self.tasks[id].interrupted)
    }

    /// `Thread.interrupted`: returns and clears the running task's status.
    pub(crate) fn take_interrupt(&mut self) -> bool {
        let id = self.me();
        mem::take(&mut self.tasks[id].interrupted)
    }

    /// Ends the running task and wakes its joiners in the order they joined.
    pub(crate) fn terminate(&mut self, uncaught: bool) {
        let me = self.running();
        let id = self.me();
        let task = &self.tasks[id];
        assert_eq!(
            task.owned_monitors + task.thin_locks,
            0,
            "a task that ends holds no lock"
        );
        assert_eq!(task.owned_inits, 0, "a task that ends initializes no class");
        while let Some(joiner) = self.tasks[id].joiners.head() {
            self.commit(joiner, Wake::Joined);
        }
        let task = self.tasks.remove(id);
        self.running = None;
        if me == self.main {
            self.shutdown.main_failed = uncaught;
        }
        if !task.daemon {
            self.non_daemons -= 1;
        }
        if task.hook {
            self.shutdown.hooks_running -= 1;
        }
    }

    /// Picks what happens next once the running task has blocked, yielded or ended.
    pub(crate) fn schedule(&mut self) -> Next {
        assert_eq!(
            self.running, None,
            "the running task blocks, yields or ends first"
        );
        if let Some(status) = self.shutdown.halted {
            return Next::Exit(status);
        }
        self.fire_expired();
        if let Some(status) = self.shutdown.finished() {
            return Next::Exit(status);
        }
        if self.shutdown.began.is_none() && self.non_daemons == 0 {
            return Next::BeginShutdown;
        }
        let slept = mem::take(&mut self.slept);
        if self.io_blocked == 0 {
            self.round = 0;
        } else if slept {
            // What the wait did not collect stays for the poll after this round.
            self.round = self.ready.len();
        } else if self.round == 0 && !self.ready.is_empty() {
            self.round = self.ready.len();
            return Next::Poll;
        }
        self.wake_to_collect();
        if let Some(id) = self.ready.pop_front(ListId::Ready, &mut self.tasks) {
            self.round = self.round.saturating_sub(1);
            let task = &mut self.tasks[id];
            if let State::Granted(monitor) = task.state {
                self.monitors[monitor].grant = false;
            }
            task.state = State::Running;
            let running = TaskRef {
                id,
                generation: task.generation,
            };
            self.running = Some(running);
            return Next::Run(running);
        }
        while let Some(&entry) = self.timers.peek() {
            if self.timer_is_live(&entry) {
                self.slept = true;
                return Next::Idle(Some(entry.deadline));
            }
            self.timers.pop();
        }
        if self.io_blocked > 0 {
            self.slept = true;
            Next::Idle(None)
        } else {
            Next::Deadlock
        }
    }

    /// Why the running task's last block ended. Reading an interrupt from `sleep`, `join` or
    /// `wait` clears the status.
    pub(crate) fn take_wake(&mut self) -> Wake {
        let id = self.running().id;
        let task = &mut self.tasks[id];
        let wake = task
            .wake
            .take()
            .expect("a task that resumes from a block has a wake");
        if mem::take(&mut task.clear_interrupt) {
            task.interrupted = false;
        }
        if mem::take(&mut task.ends_park) {
            task.permit = false;
        }
        task.interruptible_wake = false;
        wake
    }

    /// Every blocked task and what it waits for, in id order.
    pub(crate) fn waits(&self) -> Vec<(TaskRef, Waiting)> {
        self.tasks
            .iter()
            .filter_map(|(id, task)| {
                let State::Blocked(block) = task.state else {
                    return None;
                };
                let waiting = match block {
                    Block::Park => Waiting::Park,
                    Block::Sleep => Waiting::Sleep,
                    Block::Join(target) => Waiting::Join(target),
                    Block::Wait {
                        monitor, purpose, ..
                    } => {
                        let obj = self.monitors[monitor].obj;
                        match purpose {
                            WaitFor::Notification => Waiting::Wait(obj),
                            WaitFor::ThreadEnd => Waiting::JoinMonitor(obj),
                        }
                    }
                    Block::Enter { monitor, .. } => {
                        let record = &self.monitors[monitor];
                        Waiting::Enter {
                            obj: record.obj,
                            holder: record.owner.expect("an entrant waits for an owner"),
                        }
                    }
                    Block::ClassInit(key) => Waiting::ClassInit(key),
                    Block::Io(_) => Waiting::Io,
                    Block::Queue(_) => Waiting::Queue,
                    Block::Stopped(stop) => Waiting::Stopped(stop),
                };
                let task = TaskRef {
                    id,
                    generation: task.generation,
                };
                Some((task, waiting))
            })
            .collect()
    }

    /// The running task's id. It has read its last wake.
    fn me(&self) -> u32 {
        let id = self.running().id;
        assert_eq!(
            self.tasks[id].wake, None,
            "a task reads its wake before it acts"
        );
        id
    }

    fn live_id(&self, task: TaskRef) -> Option<u32> {
        self.tasks
            .get(task.id)
            .filter(|t| t.generation == task.generation)
            .map(|_| task.id)
    }

    fn task_ref(&self, id: u32) -> TaskRef {
        TaskRef {
            id,
            generation: self.tasks[id].generation,
        }
    }

    fn expired(&self, timeout: Timeout) -> bool {
        match timeout {
            Timeout::Never => false,
            Timeout::At(deadline) => deadline <= self.clock.now(),
        }
    }

    /// Blocks the running task `id`, which the caller has linked into the list its block
    /// names.
    fn block(&mut self, id: u32, block: Block, timeout: Timeout) -> Outcome {
        let task = self.task_ref(id);
        if let Timeout::At(deadline) = timeout {
            self.tasks[id].timer = Some(self.timers.register(task, deadline));
        }
        self.tasks[id].state = State::Blocked(block);
        self.running = None;
        Outcome::Blocked
    }

    /// Ends the block of task `id` with `cause`: unlinks it, cancels its timer, and makes it
    /// ready, or for a waiter, sends it to take the monitor back.
    fn commit(&mut self, id: u32, cause: Wake) {
        self.cancel_timer(id);
        let State::Blocked(block) = self.tasks[id].state else {
            panic!("task {id} commits a wake while not blocked");
        };
        if cause != Wake::Collect {
            // What this task does may let a collection clear more.
            self.queues.collected_at_rest = false;
        }
        let clears = cause == Wake::Interrupted;
        match block {
            Block::Park => {
                self.tasks[id].ends_park = true;
                self.make_ready(id, cause);
            }
            Block::Sleep => {
                self.tasks[id].clear_interrupt = clears;
                self.tasks[id].interruptible_wake = !clears;
                self.make_ready(id, cause);
            }
            Block::Join(target) => {
                let mut joiners = self.tasks[target.id].joiners;
                joiners.unlink(ListId::Joiners(target.id), &mut self.tasks, id);
                self.tasks[target.id].joiners = joiners;
                self.tasks[id].clear_interrupt = clears;
                self.tasks[id].interruptible_wake = !clears;
                self.make_ready(id, cause);
            }
            Block::Wait { monitor, saved, .. } => {
                let rec = &mut self.monitors[monitor];
                rec.waiters
                    .unlink(ListId::WaitSet(monitor), &mut self.tasks, id);
                self.contend(monitor, id, saved, cause);
            }
            Block::Io(_) => {
                self.io_blocked -= 1;
                self.make_ready(id, cause);
            }
            Block::Queue(_) => {
                self.queues
                    .waiters
                    .unlink(ListId::QueueWaiters, &mut self.tasks, id);
                self.tasks[id].clear_interrupt = clears;
                self.make_ready(id, cause);
            }
            Block::Enter { .. } | Block::ClassInit(_) | Block::Stopped(_) => {
                panic!("task {id}'s {block:?} ends only by a grant or a class's initialization")
            }
        }
    }

    fn make_ready(&mut self, id: u32, wake: Wake) {
        let task = &mut self.tasks[id];
        assert_eq!(
            task.timer, None,
            "a task's timer is cancelled before it is ready"
        );
        task.state = State::Ready;
        task.wake = Some(wake);
        self.ready.push_back(ListId::Ready, &mut self.tasks, id);
    }

    fn cancel_timer(&mut self, id: u32) {
        if self.tasks[id].timer.take().is_some() {
            let tasks = &self.tasks;
            self.timers.cancelled(|entry| timer_is_live(tasks, entry));
        }
    }

    fn timer_is_live(&self, entry: &Entry) -> bool {
        timer_is_live(&self.tasks, entry)
    }

    /// Ends the block of every task whose deadline has passed, in deadline order.
    fn fire_expired(&mut self) {
        if self.timers.is_empty() {
            return;
        }
        let now = self.clock.now();
        while let Some(&entry) = self.timers.peek()
            && entry.deadline <= now
        {
            self.timers.pop();
            if self.timer_is_live(&entry) {
                self.tasks[entry.task.id].timer = None;
                let tasks = &self.tasks;
                self.timers.fired(|entry| timer_is_live(tasks, entry));
                self.commit(entry.task.id, Wake::TimedOut);
            }
        }
    }
}

fn timer_is_live(tasks: &Slab<Task>, entry: &Entry) -> bool {
    tasks
        .get(entry.task.id)
        .is_some_and(|t| t.generation == entry.task.generation && t.timer == Some(entry.seq))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        Block, IdsExhausted, InitStart, ListId, LockWord, Nanos, Next, Outcome, ShutdownCause,
        State, TaskRef, Timeout, Waiting, Wake, harness::Harness,
    };
    use crate::sched::{HookId, ObjRef};

    #[test]
    fn yield_runs_ready_tasks_in_fifo_order_and_returns_when_none_is_ready() {
        let mut h = Harness::new();
        let main = h.me();
        assert!(!h.yield_now(), "nothing else is ready");
        let a = h.spawn();
        let b = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert!(h.yield_now());
        h.run(b);
        assert!(h.yield_now());
        h.run(main);
        assert!(h.yield_now());
        h.run(a);
    }

    #[test]
    fn expired_timers_join_the_ready_queue_in_deadline_order_before_the_yielding_task() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        let b = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.sleep(20), Outcome::Blocked);
        h.run(b);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        h.run(main);
        h.set_time(30);
        assert!(h.yield_now());
        h.resume(b, Wake::TimedOut);
        h.terminate();
        h.resume(a, Wake::TimedOut);
        h.terminate();
        h.run(main);
    }

    #[test]
    fn a_wait_counts_as_the_poll_before_the_tasks_it_readied() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert_eq!(
            h.io_block(super::IoWait::Platform, Timeout::Never),
            Outcome::Blocked
        );
        assert_eq!(h.next(), Next::Poll);
        h.run(a);
        assert_eq!(
            h.io_block(super::IoWait::Platform, Timeout::Never),
            Outcome::Blocked
        );
        assert_eq!(h.next(), Next::Idle(None));
        h.io_ready(a);
        h.resume(a, Wake::Io);
        // `main` is still in I/O, so the round ends with a poll.
        assert!(h.yield_now());
        assert_eq!(h.next(), Next::Poll);
        h.run(a);
        assert_eq!(
            h.io_block(super::IoWait::Platform, Timeout::Never),
            Outcome::Blocked
        );
        assert_eq!(h.next(), Next::Idle(None));
        h.io_ready(main);
        h.resume(main, Wake::Io);
    }

    #[test]
    fn an_idle_scheduler_waits_for_the_earliest_deadline() {
        let mut h = Harness::new();
        let main = h.me();
        assert_eq!(h.sleep(50), Outcome::Blocked);
        assert_eq!(h.next(), Next::Idle(Some(50)));
        h.set_time(49);
        assert_eq!(
            h.next(),
            Next::Idle(Some(50)),
            "a wait that returns early waits again"
        );
        h.set_time(50);
        h.resume(main, Wake::TimedOut);
        assert_eq!(
            h.sleep(50),
            Outcome::Done(Wake::TimedOut),
            "a past deadline returns at once"
        );
    }

    #[test]
    fn deadlines_saturate_instead_of_wrapping() {
        let mut h = Harness::new();
        h.set_time(10);
        assert_eq!(h.s.deadline_after(u64::MAX), u64::MAX);
        assert_eq!(h.s.deadline_after(5), 15);
    }

    #[test]
    fn park_consumes_one_permit_and_a_double_unpark_saturates() {
        let mut h = Harness::new();
        let main = h.me();
        h.unpark(main);
        h.unpark(main);
        assert_eq!(h.park(Timeout::Never), Outcome::Done(Wake::Unparked));
        assert_eq!(h.park(Timeout::At(100)), Outcome::Blocked);
        assert_eq!(h.next(), Next::Idle(Some(100)));
        h.set_time(100);
        h.resume(main, Wake::TimedOut);
    }

    #[test]
    fn park_with_an_interrupt_already_set_returns_at_once_and_keeps_it() {
        let mut h = Harness::new();
        let main = h.me();
        h.interrupt(main);
        assert_eq!(h.park(Timeout::Never), Outcome::Done(Wake::Interrupted));
        assert_eq!(h.park(Timeout::Never), Outcome::Done(Wake::Interrupted));
        assert!(h.op(|s, _| s.take_interrupt()));
        assert!(!h.s.is_interrupted(main));
    }

    #[test]
    fn interrupting_a_parked_task_wakes_it_and_keeps_the_status() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(a);
        h.interrupt(main);
        h.terminate();
        h.resume(main, Wake::Interrupted);
        assert!(h.s.is_interrupted(main));
    }

    #[test]
    fn unpark_gives_a_permit_but_never_ends_a_sleep_or_a_join() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.sleep(100), Outcome::Blocked);
        h.run(main);
        h.unpark(a);
        assert_eq!(h.join(a, Timeout::Never), Outcome::Blocked);
        h.unpark(main);
        assert_eq!(h.next(), Next::Idle(Some(100)));
        h.set_time(100);
        h.resume(a, Wake::TimedOut);
        assert_eq!(h.park(Timeout::Never), Outcome::Done(Wake::Unparked));
        h.terminate();
        h.resume(main, Wake::Joined);
        assert_eq!(h.park(Timeout::Never), Outcome::Done(Wake::Unparked));
    }

    #[test]
    fn an_interrupt_ends_sleep_and_join_and_reading_it_clears_the_status() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert_eq!(h.join(a, Timeout::Never), Outcome::Blocked);
        h.run(a);
        h.interrupt(main);
        h.interrupt(main);
        assert!(
            h.s.is_interrupted(main),
            "the status is set until main reads its wake"
        );
        assert!(h.yield_now());
        h.resume(main, Wake::Interrupted);
        assert!(!h.s.is_interrupted(main));
        assert_eq!(h.sleep(1_000), Outcome::Blocked);
        h.run(a);
        h.interrupt(main);
        assert!(h.yield_now());
        h.resume(main, Wake::Interrupted);
        assert!(!h.s.is_interrupted(main));
        h.interrupt(main);
        assert_eq!(h.sleep(1_000), Outcome::Done(Wake::Interrupted));
        assert!(
            !h.s.is_interrupted(main),
            "a sleep that throws at once clears the status"
        );
    }

    #[test]
    fn join_of_an_ended_task_returns_at_once_even_when_interrupted() {
        // Probe JoinDone (reports/coop-threads/probes3): the JVM returns normally with the
        // status still set, for virtual and platform targets, timed or not.
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        h.terminate();
        h.run(main);
        h.interrupt(main);
        assert_eq!(h.join(a, Timeout::Never), Outcome::Done(Wake::Joined));
        assert_eq!(h.join(a, Timeout::At(0)), Outcome::Done(Wake::Joined));
        assert!(h.s.is_interrupted(main));
    }

    #[test]
    fn simultaneous_joiners_wake_in_order_and_a_timed_one_leaves_first() {
        let mut h = Harness::new();
        let main = h.me();
        let t = h.spawn();
        let j1 = h.spawn();
        let j2 = h.spawn();
        let j3 = h.spawn();
        assert!(h.yield_now());
        h.run(t);
        assert!(h.yield_now());
        h.run(j1);
        assert_eq!(h.join(t, Timeout::Never), Outcome::Blocked);
        h.run(j2);
        assert_eq!(h.join(t, Timeout::At(50)), Outcome::Blocked);
        h.run(j3);
        assert_eq!(h.join(t, Timeout::Never), Outcome::Blocked);
        h.run(main);
        h.set_time(50);
        assert!(h.yield_now());
        h.run(t);
        h.terminate();
        h.resume(j2, Wake::TimedOut);
        h.terminate();
        h.run(main);
        assert!(h.yield_now());
        h.resume(j1, Wake::Joined);
        h.terminate();
        h.resume(j3, Wake::Joined);
        h.terminate();
        h.run(main);
    }

    #[test]
    fn self_join_waits_until_its_timeout_and_otherwise_deadlocks() {
        let mut h = Harness::new();
        let main = h.me();
        assert_eq!(h.join(main, Timeout::At(10)), Outcome::Blocked);
        assert_eq!(h.next(), Next::Idle(Some(10)));
        h.set_time(10);
        h.resume(main, Wake::TimedOut);
        assert_eq!(h.join(main, Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Deadlock);
        assert_eq!(h.s.waits(), [(main, Waiting::Join(main))]);
    }

    #[test]
    fn a_stale_timer_never_wakes_a_later_operation() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.park(Timeout::At(100)), Outcome::Blocked);
        h.run(main);
        h.unpark(a);
        assert!(h.yield_now());
        h.resume(a, Wake::Unparked);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(main);
        h.set_time(200);
        assert!(!h.yield_now(), "the stale timer readies nothing");
        assert_eq!(h.s.waits(), [(a, Waiting::Park)]);
    }

    #[test]
    fn a_stale_timer_never_hides_a_deadlock() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert_eq!(h.park(Timeout::At(1_000_000)), Outcome::Blocked);
        h.run(a);
        h.unpark(main);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.resume(main, Wake::Unparked);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Deadlock);
    }

    #[test]
    fn a_reused_id_is_out_of_reach_of_the_old_task_s_timer_and_references() {
        let mut h = Harness::with_id_bits(2);
        let main = h.me();
        let a = h.spawn();
        let b = h.spawn();
        let c = h.spawn();
        assert_eq!(h.op(|s, _| s.spawn(false)), Err(IdsExhausted));
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.park(Timeout::At(100)), Outcome::Blocked);
        h.run(b);
        h.unpark(a);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(c);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(main);
        assert!(h.yield_now());
        h.resume(a, Wake::Unparked);
        h.terminate();
        h.run(main);
        let e = h.spawn();
        assert_eq!(e.id(), a.id(), "the lowest free id is reused");
        assert_ne!(e, a);
        assert!(!h.s.is_alive(a));
        h.unpark(a);
        h.interrupt(a);
        assert!(!h.s.is_interrupted(e));
        assert_eq!(h.join(a, Timeout::Never), Outcome::Done(Wake::Joined));
        assert!(h.yield_now());
        h.run(e);
        assert_eq!(
            h.park(Timeout::Never),
            Outcome::Blocked,
            "no permit came from a's unpark"
        );
        h.run(main);
        h.set_time(100);
        assert!(!h.yield_now(), "a's stale timer readies nothing");
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Deadlock);
        assert_eq!(
            h.s.waits(),
            [
                (main, Waiting::Park),
                (e, Waiting::Park),
                (b, Waiting::Park),
                (c, Waiting::Park)
            ]
        );
    }

    #[test]
    fn deadlock_when_every_task_waits_and_the_report_names_each_wait() {
        let mut h = Harness::new();
        let main = h.me();
        let o = h.object();
        let a = h.spawn();
        let b = h.spawn();
        assert_eq!(h.enter(o), Outcome::Done(Wake::Granted));
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.enter(o), Outcome::Blocked);
        h.run(b);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(main);
        assert_eq!(h.join(a, Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Deadlock);
        assert_eq!(
            h.s.waits(),
            [
                (main, Waiting::Join(a)),
                (
                    a,
                    Waiting::Enter {
                        obj: ObjRef(o),
                        holder: main
                    }
                ),
                (b, Waiting::Park)
            ]
        );
    }

    #[test]
    #[cfg_attr(miri, ignore = "safe model checked natively and under ASan")]
    fn churn_keeps_the_tables_and_the_timer_heap_bounded() {
        let rounds = 20_000;
        let far = Timeout::At(u64::MAX);
        let mut h = Harness::new();
        let main = h.me();
        let o = h.object();
        for _ in 0..rounds {
            let t = h.spawn();
            assert!(h.yield_now());
            h.run(t);
            assert_eq!(h.park(far), Outcome::Blocked);
            h.run(main);
            h.unpark(t);
            assert!(h.yield_now());
            h.resume(t, Wake::Unparked);
            assert_eq!(h.enter(o), Outcome::Done(Wake::Granted));
            assert_eq!(h.wait(o, far), Ok(Outcome::Blocked));
            h.run(main);
            assert_eq!(h.enter(o), Outcome::Done(Wake::Granted));
            assert_eq!(h.notify(o), Ok(()));
            assert_eq!(h.exit(o), Ok(()));
            assert!(h.yield_now());
            h.resume(t, Wake::Notified);
            assert_eq!(h.exit(o), Ok(()));
            h.terminate();
            h.run(main);
        }
        assert_eq!(h.word(o), 0);
        assert_eq!(h.s.tasks.span(), 1);
        assert_eq!(h.s.monitors.span(), 0);
        assert!(h.s.timers.len() <= super::timers::STALE_SLACK);
    }

    /// One sleeper and 33 cancelled far parks leave 34 entries for one live registration, the
    /// most the bound allows. Firing the sleeper leaves no live registration, so the stale
    /// entries are dropped then too.
    #[test]
    #[cfg_attr(miri, ignore = "safe model checked natively and under ASan")]
    fn firing_a_timer_keeps_the_heap_within_its_bound() {
        let mut h = Harness::new();
        let main = h.me();
        let sleeper = h.spawn();
        let workers: Vec<_> = (0..33).map(|_| h.spawn()).collect();
        assert!(h.yield_now());
        h.run(sleeper);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        for &w in &workers {
            h.run(w);
            assert_eq!(h.park(Timeout::At(1000)), Outcome::Blocked);
        }
        h.run(main);
        for &w in &workers {
            h.unpark(w);
        }
        h.set_time(10);
        assert!(h.yield_now());
        assert_eq!(h.s.timers.len(), 0);
        for &w in &workers {
            h.resume(w, Wake::Unparked);
            h.terminate();
        }
        h.resume(sleeper, Wake::TimedOut);
        h.terminate();
        h.run(main);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Deadlock, "no stale entry wakes anyone");
    }

    /// Sleepers with one deadline fire in the order they slept, which is not the order of their
    /// ids, beside a later live timer and 33 stale entries.
    #[test]
    #[cfg_attr(miri, ignore = "safe model checked natively and under ASan")]
    fn equal_deadlines_fire_in_order_beside_stale_entries_and_a_later_timer() {
        let mut h = Harness::new();
        let main = h.me();
        let s1 = h.spawn();
        let s2 = h.spawn();
        let s3 = h.spawn();
        let late = h.spawn();
        let workers: Vec<_> = (0..33).map(|_| h.spawn()).collect();
        assert!(h.yield_now());
        h.run(s1);
        assert!(h.yield_now());
        h.run(s2);
        assert!(h.yield_now());
        h.run(s3);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        h.run(late);
        assert_eq!(h.sleep(50), Outcome::Blocked);
        for &w in &workers {
            h.run(w);
            assert_eq!(h.park(Timeout::At(1000)), Outcome::Blocked);
        }
        h.run(main);
        assert!(h.yield_now());
        h.run(s1);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        h.run(s2);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        h.run(main);
        for &w in &workers {
            h.unpark(w);
        }
        h.set_time(10);
        assert!(h.yield_now());
        for &w in &workers {
            h.resume(w, Wake::Unparked);
            h.terminate();
        }
        for s in [s3, s1, s2] {
            h.resume(s, Wake::TimedOut);
            h.terminate();
        }
        h.run(main);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        assert_eq!(h.next(), Next::Idle(Some(50)));
        h.set_time(50);
        h.resume(late, Wake::TimedOut);
        h.terminate();
        assert_eq!(h.next(), Next::Deadlock);
        assert_eq!(h.s.timers.len(), 0);
    }

    #[test]
    fn unparks_between_a_park_s_wake_and_its_return_leave_no_permit() {
        let mut h = Harness::new();
        let main = h.me();
        let a = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(main);
        h.unpark(a);
        h.unpark(a);
        assert!(h.yield_now());
        h.resume(a, Wake::Unparked);
        assert_eq!(
            h.park(Timeout::At(100)),
            Outcome::Blocked,
            "the second unpark came before the first park returned"
        );
        h.run(main);
        h.interrupt(a);
        h.unpark(a);
        assert!(h.yield_now());
        h.resume(a, Wake::Interrupted);
        assert!(h.op(|s, _| s.take_interrupt()));
        assert_eq!(
            h.park(Timeout::At(200)),
            Outcome::Blocked,
            "the unpark came before the interrupted park returned"
        );
        h.run(main);
        h.unpark(a);
        h.interrupt(a);
        assert!(h.yield_now());
        h.resume(a, Wake::Unparked);
        assert!(h.op(|s, _| s.take_interrupt()));
        assert_eq!(h.park(Timeout::At(300)), Outcome::Blocked);
        h.run(main);
        h.unpark(a);
        assert!(h.yield_now());
        h.resume(a, Wake::Unparked);
        h.unpark(a);
        assert_eq!(
            h.park(Timeout::Never),
            Outcome::Done(Wake::Unparked),
            "an unpark after the park returned leaves a permit"
        );
    }

    /// A joiner woken by its target's end and interrupted before it runs reads `Joined` with
    /// the status set, and runs once. The one-carrier JDK throws `InterruptedException` here
    /// instead; which to match is an open question for the `Thread` wrappers.
    #[test]
    fn an_interrupt_after_a_join_commits_ends_the_join_by_interrupt() {
        for timeout in [Timeout::Never, Timeout::At(1_000)] {
            let mut h = Harness::new();
            let main = h.me();
            let t = h.spawn();
            let w = h.spawn();
            assert!(h.yield_now());
            h.run(t);
            assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
            h.run(w);
            assert_eq!(h.join(t, timeout), Outcome::Blocked);
            h.run(main);
            h.unpark(t);
            assert!(h.yield_now());
            h.resume(t, Wake::Unparked);
            h.terminate();
            h.run(main);
            assert!(!h.s.is_alive(t));
            h.interrupt(w);
            h.interrupt(w);
            assert!(h.yield_now());
            h.resume(w, Wake::Interrupted);
            assert!(!h.s.is_interrupted(w), "reading the interrupt clears it");
            h.terminate();
            h.run(main);
            assert!(!h.yield_now(), "the joiner was queued once");
        }
    }

    #[test]
    fn an_interrupt_after_a_sleep_times_out_ends_the_sleep_by_interrupt() {
        let mut h = Harness::new();
        let main = h.me();
        let t = h.spawn();
        let u = h.spawn();
        assert!(h.yield_now());
        h.run(t);
        assert_eq!(h.sleep(10), Outcome::Blocked);
        h.run(u);
        h.set_time(10);
        assert!(h.yield_now(), "the sleep timed out, so t is ready");
        h.run(main);
        h.interrupt(t);
        assert!(h.yield_now());
        h.resume(t, Wake::Interrupted);
        assert!(!h.s.is_interrupted(t), "reading the interrupt clears it");
    }

    #[test]
    fn an_interrupt_after_a_park_or_wait_wakes_only_sets_the_status() {
        let mut h = Harness::new();
        let main = h.me();
        let t = h.spawn();
        assert!(h.yield_now());
        h.run(t);
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        h.run(main);
        h.unpark(t);
        h.interrupt(t);
        assert!(h.yield_now());
        h.resume(t, Wake::Unparked);
        assert!(h.s.is_interrupted(t), "park keeps the status");
    }

    #[test]
    #[should_panic(expected = "a task that ends holds no lock")]
    fn a_task_that_ends_holding_a_thin_lock_is_refused() {
        let mut h = Harness::with_id_bits(1);
        let o = h.object();
        let a = h.spawn();
        assert!(h.yield_now());
        h.run(a);
        assert_eq!(h.enter(o), Outcome::Done(Wake::Granted));
        h.terminate();
    }

    #[test]
    #[should_panic(expected = "task generations are never reused")]
    fn generations_are_never_reused() {
        let mut h = Harness::new();
        h.s.next_generation = u64::MAX;
        let _ = h.spawn();
    }

    #[test]
    #[should_panic(expected = "timer registrations are never reused")]
    fn timer_registrations_are_never_reused() {
        let mut h = Harness::new();
        h.s.timers.exhaust_for_test();
        let _ = h.sleep(10);
    }

    /// A deterministic generator for the random walk.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % u64::try_from(n).unwrap()).unwrap()
        }
    }

    /// What a blocked task was doing, so the walk can check it when it resumes.
    #[derive(Clone, Copy)]
    enum Pending {
        Enter(usize),
        /// Waiting on the object, held this many times, as the walk's wait with this ordinal.
        Wait(usize, u32, u64),
        Init,
        Park,
        Sleep,
        Join,
    }

    /// A wait the walk recorded.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct WaitInstance {
        task: TaskRef,
        obj: usize,
        /// How many times the task held `obj` when it waited.
        saved: u32,
        ordinal: u64,
        deadline: Option<Nanos>,
    }

    /// The walk's own account of each wait set, kept from the operations it makes and not read
    /// from the model: who waits on each object, in order, and the cause that ended each wait
    /// whose task has not resumed.
    #[derive(Default)]
    struct WaitHistory {
        waiting: BTreeMap<usize, Vec<WaitInstance>>,
        ended: BTreeMap<TaskRef, (WaitInstance, Wake)>,
        next_ordinal: u64,
    }

    impl WaitHistory {
        fn wait(&mut self, obj: usize, task: TaskRef, saved: u32, timeout: Timeout) -> u64 {
            let ordinal = self.next_ordinal;
            self.next_ordinal += 1;
            let deadline = match timeout {
                Timeout::Never => None,
                Timeout::At(deadline) => Some(deadline),
            };
            self.waiting.entry(obj).or_default().push(WaitInstance {
                task,
                obj,
                saved,
                ordinal,
                deadline,
            });
            ordinal
        }

        fn end(&mut self, instance: WaitInstance, cause: Wake) {
            assert!(
                self.ended
                    .insert(instance.task, (instance, cause))
                    .is_none(),
                "a task ends one wait at a time"
            );
        }

        /// `notify` or `notifyAll` on `obj` ends the longest waits, in order.
        fn notify(&mut self, obj: usize, all: bool) {
            let waiters = self.waiting.entry(obj).or_default();
            let count = if all {
                waiters.len()
            } else {
                waiters.len().min(1)
            };
            let chosen: Vec<WaitInstance> = waiters.drain(..count).collect();
            for instance in chosen {
                self.end(instance, Wake::Notified);
            }
        }

        /// An interrupt ends `task`'s wait if no other cause has.
        fn interrupt(&mut self, task: TaskRef) {
            for waiters in self.waiting.values_mut() {
                if let Some(at) = waiters.iter().position(|w| w.task == task) {
                    let instance = waiters.remove(at);
                    self.end(instance, Wake::Interrupted);
                    return;
                }
            }
        }

        /// The scheduler fires the timers due at `now` before it yields or schedules.
        fn expire(&mut self, now: Nanos) {
            let mut due = Vec::new();
            for waiters in self.waiting.values_mut() {
                waiters.retain(|w| {
                    let expired = w.deadline.is_some_and(|d| d <= now);
                    if expired {
                        due.push(*w);
                    }
                    !expired
                });
            }
            for instance in due {
                self.end(instance, Wake::TimedOut);
            }
        }
    }

    /// The record an object's word names, if it is inflated.
    fn record_of(h: &Harness, obj: usize) -> Option<u32> {
        match LockWord::decode(h.word(obj)) {
            LockWord::Inflated(index) => Some(index),
            LockWord::Unlocked | LockWord::Thin { .. } | LockWord::Hashed(_) => None,
        }
    }

    /// Compares the walk's account with the model. Each object's wait set holds the tasks the
    /// walk expects, in order. Each task whose wait has ended and which has not resumed is in
    /// that object's entry queue, or holds it by a grant, with its saved count and its cause.
    fn check_mirror(h: &Harness, history: &WaitHistory, objects: &[usize]) {
        for &obj in objects {
            let expected: Vec<TaskRef> = history
                .waiting
                .get(&obj)
                .into_iter()
                .flatten()
                .map(|w| w.task)
                .collect();
            let actual: Vec<TaskRef> = record_of(h, obj).map_or_else(Vec::new, |index| {
                h.s.monitors[index]
                    .waiters
                    .members(ListId::WaitSet(index), &h.s.tasks)
                    .into_iter()
                    .map(|id| h.s.task_ref(id))
                    .collect()
            });
            assert_eq!(actual, expected, "the wait set of object {obj}");
        }
        for (&task, &(instance, cause)) in &history.ended {
            let obj = instance.obj;
            let index = record_of(h, obj).unwrap_or_else(|| {
                panic!("object {obj} stays inflated until task {task:?} takes it back")
            });
            match h.s.tasks[task.id].state {
                State::Blocked(Block::Enter {
                    monitor,
                    saved,
                    cause: queued,
                }) => assert_eq!(
                    (monitor, saved, queued),
                    (index, instance.saved, cause),
                    "task {task:?} queues to take object {obj} back"
                ),
                State::Granted(monitor) => {
                    let rec = &h.s.monitors[index];
                    assert_eq!(
                        (monitor, rec.owner, rec.count, h.s.tasks[task.id].wake),
                        (index, Some(task), instance.saved, Some(cause)),
                        "task {task:?} took object {obj} back"
                    );
                }
                state => panic!("task {task:?}, whose wait ended with {cause:?}, is {state:?}"),
            }
        }
    }

    /// Main waits on M and then on N, a task owns M, and notify ends main's wait on N.
    fn mirror_fixture() -> (Harness, WaitHistory, Vec<usize>, TaskRef, TaskRef) {
        let mut h = Harness::new();
        let (m, n) = (h.object(), h.object());
        let main = h.me();
        let a = h.spawn();
        let b = h.spawn();
        let mut history = WaitHistory::default();
        assert!(h.yield_now());
        for (task, obj) in [(a, m), (b, m)] {
            h.run(task);
            assert_eq!(h.enter(obj), Outcome::Done(Wake::Granted));
            assert_eq!(h.wait(obj, Timeout::Never), Ok(Outcome::Blocked));
            history.wait(obj, task, 1, Timeout::Never);
        }
        h.run(main);
        assert_eq!(h.enter(m), Outcome::Done(Wake::Granted));
        assert_eq!(h.notify(m), Ok(()));
        history.notify(m, false);
        h.interrupt(a);
        history.interrupt(a);
        check_mirror(&h, &history, &[m, n]);
        (h, history, vec![m, n], a, b)
    }

    #[test]
    fn the_mirror_accepts_a_notified_waiter_interrupted_in_the_entry_queue() {
        let (mut h, history, objects, _, _) = mirror_fixture();
        assert_eq!(h.park(Timeout::Never), Outcome::Blocked);
        check_mirror(&h, &history, &objects);
    }

    #[test]
    #[should_panic(expected = "queues to take object")]
    fn the_mirror_rejects_a_rewritten_cause_on_a_queued_waiter() {
        let (mut h, history, objects, a, _) = mirror_fixture();
        let State::Blocked(Block::Enter { cause, .. }) = &mut h.s.tasks[a.id].state else {
            panic!("a queues for M");
        };
        *cause = Wake::Interrupted;
        check_mirror(&h, &history, &objects);
    }

    #[test]
    #[should_panic(expected = "the wait set of object")]
    fn the_mirror_rejects_a_waiter_on_the_wrong_object() {
        let (h, mut history, objects, _, b) = mirror_fixture();
        let (m, n) = (objects[0], objects[1]);
        let waiter = history.waiting.get_mut(&m).expect("b waits on M").remove(0);
        assert_eq!(waiter.task, b);
        history
            .waiting
            .entry(n)
            .or_default()
            .push(WaitInstance { obj: n, ..waiter });
        check_mirror(&h, &history, &objects);
    }

    #[test]
    #[cfg_attr(miri, ignore = "safe model checked natively and under ASan")]
    fn random_operations_keep_every_invariant() {
        let steps = 200_000;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut episodes = 0;
        let mut done = 0;
        while done < steps {
            done += random_episode(&mut rng, steps - done);
            episodes += 1;
        }
        assert!(episodes > 1, "the walk reaches the end of a program");
    }

    /// Runs one program of random operations until it ends or deadlocks. Returns its steps.
    fn random_episode(rng: &mut Rng, steps: usize) -> usize {
        const OBJECTS: usize = 3;
        let mut h = Harness::with_id_bits(3);
        let objects: Vec<usize> = (0..OBJECTS).map(|_| h.object()).collect();
        let mut tasks = vec![h.me()];
        let mut held: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        let mut inits: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        let mut pending = BTreeMap::new();
        let mut history = WaitHistory::default();
        let mut hooks = BTreeSet::new();
        for step in 0..steps {
            check_mirror(&h, &history, &objects);
            let Some(me) = h.s.running else {
                history.expire(h.now());
                match h.next() {
                    Next::Run(t) => {
                        let Some(was) = pending.remove(&t) else {
                            assert_eq!(h.s.tasks[t.id].wake, None, "a task that ran has no wake");
                            continue;
                        };
                        let interrupted = h.s.is_interrupted(t);
                        let wake = h.op(|s, _| s.take_wake());
                        match was {
                            Pending::Enter(o) => {
                                assert_eq!(wake, Wake::Granted);
                                held.entry(t).or_default().push(o);
                            }
                            Pending::Wait(o, count, ordinal) => {
                                let ended = history.ended.remove(&t);
                                assert_eq!(
                                    ended.map(|(w, cause)| (w.ordinal, cause)),
                                    Some((ordinal, wake)),
                                    "the wait's cause"
                                );
                                assert_eq!(depth(&h, o), count, "wait restores the count");
                                if wake == Wake::Interrupted {
                                    assert!(interrupted && !h.s.is_interrupted(t));
                                } else {
                                    assert_eq!(
                                        h.s.is_interrupted(t),
                                        interrupted,
                                        "a later interrupt survives another cause"
                                    );
                                }
                            }
                            Pending::Init => assert_eq!(wake, Wake::InitEnded),
                            Pending::Park => assert!(matches!(
                                wake,
                                Wake::Unparked | Wake::Interrupted | Wake::TimedOut
                            )),
                            Pending::Sleep => {
                                assert!(matches!(wake, Wake::Interrupted | Wake::TimedOut));
                            }
                            Pending::Join => assert!(matches!(
                                wake,
                                Wake::Joined | Wake::Interrupted | Wake::TimedOut
                            )),
                        }
                    }
                    Next::Idle(Some(deadline)) => h.set_time(deadline),
                    Next::Idle(None) | Next::Poll => panic!("no task is in I/O"),
                    Next::BeginShutdown => {
                        let started = h.begin_shutdown(ShutdownCause::Natural);
                        for (_, task) in started.expect("the coordinator begins it") {
                            tasks.extend(task);
                        }
                    }
                    Next::Exit(_) | Next::Deadlock => return step + 1,
                }
                continue;
            };
            let obj = objects[rng.below(OBJECTS)];
            let other = tasks[rng.below(tasks.len())];
            let timeout = match rng.below(6) {
                0 => Timeout::Never,
                _ => Timeout::At(h.now() + u64::try_from(rng.below(100)).unwrap()),
            };
            let mine = held.entry(me).or_default();
            match rng.below(32) {
                0..=3 => match h.enter(obj) {
                    Outcome::Done(Wake::Granted) => held.entry(me).or_default().push(obj),
                    Outcome::Blocked => {
                        pending.insert(me, Pending::Enter(obj));
                    }
                    outcome => panic!("enter gave {outcome:?}"),
                },
                4..=7 => match mine.pop() {
                    Some(top) => assert_eq!(h.exit(top), Ok(())),
                    None => assert!(h.exit(obj).is_err()),
                },
                8 | 9 => {
                    // Any object it holds, not only the innermost.
                    let chosen = (!mine.is_empty()).then(|| mine[rng.below(mine.len())]);
                    let o = chosen.unwrap_or(obj);
                    let interrupted = h.s.is_interrupted(me);
                    let count = held[&me].iter().filter(|&&x| x == o).count();
                    match h.wait(o, timeout) {
                        Err(_) => assert!(chosen.is_none()),
                        Ok(Outcome::Done(Wake::Interrupted)) => {
                            assert!(interrupted && !h.s.is_interrupted(me));
                        }
                        Ok(Outcome::Blocked) => {
                            assert!(!interrupted);
                            let count = u32::try_from(count).unwrap();
                            let ordinal = history.wait(o, me, count, timeout);
                            pending.insert(me, Pending::Wait(o, count, ordinal));
                        }
                        Ok(outcome) => panic!("wait gave {outcome:?}"),
                    }
                }
                10..=12 => {
                    let owns = held[&me].contains(&obj);
                    assert_eq!(h.notify(obj).is_ok(), owns);
                    assert_eq!(h.holds(obj), owns);
                    if owns {
                        history.notify(obj, false);
                    }
                }
                13 => {
                    let owns = held[&me].contains(&obj);
                    assert_eq!(h.notify_all(obj).is_ok(), owns);
                    if owns {
                        history.notify(obj, true);
                    }
                }
                14 => {
                    if h.park(timeout) == Outcome::Blocked {
                        pending.insert(me, Pending::Park);
                    }
                }
                15 => h.unpark(other),
                16 => {
                    h.interrupt(other);
                    if h.s.is_alive(other) {
                        history.interrupt(other);
                    }
                }
                17 => {
                    let deadline = h.now() + u64::try_from(rng.below(40)).unwrap();
                    if h.sleep(deadline) == Outcome::Blocked {
                        pending.insert(me, Pending::Sleep);
                    }
                }
                18 => {
                    if h.join(other, timeout) == Outcome::Blocked {
                        pending.insert(me, Pending::Join);
                    }
                }
                19 | 20 => {
                    history.expire(h.now());
                    let _ = h.yield_now();
                }
                21 | 22 => {
                    if let Ok(t) = h.op(|s, _| s.spawn(rng.0 & 1 == 0)) {
                        tasks.push(t);
                    }
                }
                23 => {
                    let mine = inits.entry(me).or_default();
                    if rng.below(2) == 0 && !mine.is_empty() {
                        let key = mine.pop().unwrap();
                        h.init_end(key);
                    } else {
                        let key = rng.below(2);
                        match h.init_begin(key) {
                            InitStart::Owner => inits.entry(me).or_default().push(key),
                            InitStart::Recursive => {}
                            InitStart::Blocked => {
                                pending.insert(me, Pending::Init);
                            }
                        }
                    }
                }
                24 => {
                    let hook = u64::try_from(rng.below(3)).unwrap();
                    if !hooks.contains(&hook) && h.op(|s, _| s.add_hook(HookId(hook))).is_ok() {
                        hooks.insert(hook);
                    }
                }
                25 => {
                    let hook = u64::try_from(rng.below(3)).unwrap();
                    if let Ok(removed) = h.op(|s, _| s.remove_hook(HookId(hook))) {
                        assert_eq!(removed, hooks.remove(&hook));
                    }
                }
                26 => {
                    let status = h.s.is_interrupted(me);
                    assert_eq!(h.op(|s, _| s.take_interrupt()), status);
                    assert!(!h.s.is_interrupted(me));
                }
                27 => match rng.below(64) {
                    0..=3 => {
                        for (_, task) in h.exit_process(3).into_iter().flatten() {
                            tasks.extend(task);
                        }
                    }
                    4 | 5 => {
                        if let Some(started) = h.op(|s, _| s.signal(15)) {
                            tasks.extend(started.into_iter().filter_map(|(_, task)| task.ok()));
                        }
                    }
                    6 => h.op(|s, _| s.halt(5)),
                    _ => {}
                },
                _ => {
                    let free = held[&me].is_empty() && inits.get(&me).is_none_or(Vec::is_empty);
                    if free {
                        h.op(|s, _| s.terminate(rng.0 & 2 == 0));
                    }
                }
            }
        }
        steps
    }

    /// How many times the running task holds `obj`.
    fn depth(h: &Harness, obj: usize) -> u32 {
        match LockWord::decode(h.word(obj)) {
            LockWord::Thin { owner, count } => {
                assert_eq!(owner, h.me().id());
                count
            }
            LockWord::Inflated(index) => {
                let rec = &h.s.monitors[index];
                assert_eq!(rec.owner, Some(h.me()));
                rec.count
            }
            LockWord::Unlocked | LockWord::Hashed(_) => panic!("the running task holds {obj}"),
        }
    }
}
