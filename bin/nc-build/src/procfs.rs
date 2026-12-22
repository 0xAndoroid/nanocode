use std::{collections::BTreeMap, fs};

use nanocode_build_opt::starved::{Reading, Task};

/// proc(5) counts CPU time in USER_HZ ticks: 100 a second on every architecture Rust targets.
const TICK_NS: u64 = 10_000_000;
/// /proc/<pid>/stat rounds each of utime, stime, cutime and cstime down to a tick.
const ROUNDED_TICKS: u64 = 4;
/// In /proc/<pid>/stat, utime, stime, cutime and cstime follow eleven fields after the name.
const FIELDS_BEFORE_CPU: usize = 11;

struct Process {
    pid: u32,
    parent: u32,
    /// CPU ticks at the last read: its threads', exited ones included, and those of the
    /// children it has waited for.
    cpu: u64,
    /// The waited-for children's part as the reading before this one began, and as this one did.
    reaped: [u64; 2],
    gone: bool,
}

/// A process and its descendants as Linux accounts them in /proc. Where /proc does not show
/// the process, as on other systems, every reading is empty.
pub struct Processes {
    /// The root first, and each process after its parent.
    listed: Vec<Process>,
    /// CPU ticks of processes that exited with no listed process having waited for them.
    lost: u64,
}

fn cpu(pid: u32) -> Option<(u64, u64)> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let mut ticks = stat
        .rsplit_once(')')?
        .1
        .split_ascii_whitespace()
        .skip(FIELDS_BEFORE_CPU)
        .map(str::parse::<u64>);
    let mut next = || ticks.next()?.ok();
    Some((next()? + next()?, next()? + next()?))
}

fn tids(pid: u32) -> Vec<u32> {
    fs::read_dir(format!("/proc/{pid}/task"))
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect()
}

fn task(pid: u32, id: u32) -> Option<(Task, Vec<u32>)> {
    let dir = format!("/proc/{pid}/task/{id}");
    // The state comes first: a task off the run queue has no wait going on, and the schedstat
    // read after it says no less than the task had then.
    let stat = fs::read_to_string(format!("{dir}/stat")).ok()?;
    let parked = !stat.rsplit_once(')')?.1.trim_start().starts_with('R');
    let schedstat = fs::read_to_string(format!("{dir}/schedstat")).ok()?;
    let mut ns = schedstat.split_ascii_whitespace().map(str::parse::<u64>);
    let active_ns = ns.next()?.ok()? + ns.next()?.ok()?;
    let children = fs::read_to_string(format!("{dir}/children")).ok()?;
    let children = children
        .split_ascii_whitespace()
        .filter_map(|pid| pid.parse().ok())
        .collect();
    let task = Task {
        id,
        active_ns,
        parked,
    };
    Some((task, children))
}

impl Processes {
    pub fn of(pid: u32) -> Self {
        Self {
            listed: vec![Process {
                pid,
                parent: 0,
                cpu: 0,
                reaped: [0, 0],
                gone: false,
            }],
            lost: 0,
        }
    }

    pub fn reading(&mut self) -> Reading {
        // Parents first: a child that is waited for during the pass is left out, never counted
        // twice, so the sum is at most the CPU time used as the pass began.
        let mut before = self.lost;
        for process in &mut self.listed {
            if let Some((own, reaped)) = cpu(process.pid) {
                process.reaped = [process.reaped[1], reaped];
                process.cpu = own + reaped;
                before += process.cpu;
            }
        }
        let mut tasks = Vec::new();
        let mut at = 0;
        while let Some(process) = self.listed.get(at) {
            let pid = process.pid;
            for id in tids(pid) {
                let Some((task, children)) = task(pid, id) else {
                    continue;
                };
                tasks.push(task);
                for child in children {
                    if self.listed.iter().all(|listed| listed.pid != child) {
                        self.listed.push(Process {
                            pid: child,
                            parent: pid,
                            cpu: 0,
                            reaped: [0, 0],
                            gone: false,
                        });
                    }
                }
            }
            at += 1;
        }
        // Children first: a child that is waited for during the pass is counted twice, never
        // left out, so the sum is at least the CPU time used as the pass ends. A process that
        // is gone leaves its time to the nearest listed ancestor; what that ancestor's
        // waited-for time has not grown by since before the process was last seen is lost
        // (its parent exited first, or does not wait for children) and stays in the sum.
        let mut after = 0;
        let mut owed: BTreeMap<u32, u64> = BTreeMap::new();
        for process in self.listed.iter_mut().rev() {
            let left = owed.remove(&process.pid).unwrap_or(0);
            if let Some((own, reaped)) = cpu(process.pid) {
                self.lost += left.saturating_sub(reaped.saturating_sub(process.reaped[0]));
                process.cpu = own + reaped;
                after += process.cpu + ROUNDED_TICKS;
            } else {
                *owed.entry(process.parent).or_default() += process.cpu + left;
                process.gone = true;
            }
        }
        self.lost += owed.values().sum::<u64>();
        self.listed.retain(|process| !process.gone);
        Reading {
            cpu_before_ns: before * TICK_NS,
            tasks,
            cpu_after_ns: (after + self.lost) * TICK_NS,
        }
    }
}
