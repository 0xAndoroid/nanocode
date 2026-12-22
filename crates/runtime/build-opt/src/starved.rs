use std::{collections::BTreeMap, time::Duration};

/// One thread of a unit, of its own process or of a descendant's, as the scheduler accounts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Task {
    pub id: u32,
    /// The time it has spent on a CPU or waiting for one since it started. A wait is counted
    /// only once it ends, so this leaves out a wait that is still going on.
    pub active_ns: u64,
    /// It was off the run queue at some moment of the reading, and `active_ns` is no less than
    /// it was at that moment.
    pub parked: bool,
}

/// What the scheduler reports about a unit, read in this order: `cpu_before_ns`, the tasks,
/// `cpu_after_ns`. A task that the reading before did not list started after that reading began.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    /// At most the CPU time the whole unit had used, exited threads and processes included.
    pub cpu_before_ns: u64,
    pub tasks: Vec<Task>,
    /// At least that CPU time.
    pub cpu_after_ns: u64,
}

/// The time a unit was runnable with none of its tasks on a CPU, never overstated.
///
/// The scheduler counts time per task, so the waits of tasks that wait together cannot be added
/// up, and it reports a wait only once it ends. What it does give is a bound: while one task
/// waits, the unit is starved except when another of its tasks runs, so over any span that the
/// task starts with no wait left out, the unit starved for at least the growth of the task's
/// active time less the growth of the whole unit's CPU time. A task starts such a span when it
/// is born or read parked, on top of what the unit had starved by the reading before, and the
/// best span of any task read so far is the total. A wait is thus counted once however many
/// tasks share it, and not at all while another task runs. The bound is exact for a unit of one
/// thread; where tasks take turns between two readings it takes the least their counters allow.
#[derive(Debug, Default)]
pub struct Starved {
    ns: u64,
    born: i128,
    spans: BTreeMap<u32, i128>,
}

impl Starved {
    pub fn read(&mut self, reading: &Reading) -> Duration {
        let earlier = i128::from(self.ns);
        let before = i128::from(reading.cpu_before_ns);
        let after = i128::from(reading.cpu_after_ns);
        for task in &reading.tasks {
            let active = i128::from(task.active_ns);
            let span = self.spans.entry(task.id).or_insert(self.born);
            if task.parked {
                *span = (*span).max(earlier - active + before);
            }
            if let Ok(starved) = u64::try_from(*span + active - after) {
                self.ns = self.ns.max(starved);
            }
        }
        self.born = earlier + before;
        Duration::from_nanos(self.ns)
    }
}
