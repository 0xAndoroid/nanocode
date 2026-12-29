use std::{any::Any, fmt::Debug, ops::Range, process::ExitCode};

use crate::{
    codexcompaction, compactionticket, compactiontrigger, forkboundary, forktransient,
    picompaction, pitools, piunlisted, preparedcompaction, promptpin, queuedprompt,
    refusal_fallback, reopenmodel, rewind, scenarios::Scenario, words_before_tools,
};

trait ErasedStats: Debug + Send + 'static {
    fn as_any(&self) -> &dyn Any;
    fn merge(&mut self, other: &dyn ErasedStats);
    fn clone_box(&self) -> Box<dyn ErasedStats>;
}

struct BoxedStats<S> {
    value: S,
    add: fn(&mut S, &S),
}

impl<S: Debug> Debug for BoxedStats<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(f)
    }
}

impl<S: Clone + Debug + Send + 'static> ErasedStats for BoxedStats<S> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn merge(&mut self, other: &dyn ErasedStats) {
        if let Some(other) = other.as_any().downcast_ref::<Self>() {
            (self.add)(&mut self.value, &other.value);
        }
    }

    fn clone_box(&self) -> Box<dyn ErasedStats> {
        Box::new(Self {
            value: self.value.clone(),
            add: self.add,
        })
    }
}

fn boxed<S: Clone + Debug + Send + 'static>(value: S, add: fn(&mut S, &S)) -> Box<dyn ErasedStats> {
    Box::new(BoxedStats { value, add })
}

#[derive(Default)]
pub(crate) struct Totals(Option<Box<dyn ErasedStats>>);

impl Totals {
    pub(crate) fn add(&mut self, other: &Self) {
        match (&mut self.0, &other.0) {
            (Some(dst), Some(src)) => dst.merge(src.as_ref()),
            (None, Some(src)) => self.0 = Some(src.clone_box()),
            (_, None) => {}
        }
    }

    fn record(&mut self, stats: Box<dyn ErasedStats>) {
        match &mut self.0 {
            Some(dst) => dst.merge(stats.as_ref()),
            None => self.0 = Some(stats),
        }
    }
}

type RunOutcome = Result<(u64, Box<dyn ErasedStats>), String>;

pub(crate) struct Entry {
    scenario: Scenario,
    name: &'static str,
    listed: bool,
    single_seed: bool,
    names: fn() -> String,
    parse: fn(&str) -> Option<Option<&'static str>>,
    run: fn(u64, Option<&str>) -> RunOutcome,
    default_stats: fn() -> Box<dyn ErasedStats>,
}

#[derive(Clone, Copy)]
pub(crate) struct Selected {
    entry: &'static Entry,
    mutation: Option<&'static str>,
}

impl Entry {
    pub(crate) const fn none(&'static self) -> Selected {
        Selected {
            entry: self,
            mutation: None,
        }
    }

    pub(crate) fn parse(&'static self, raw: &str) -> Option<Selected> {
        let mutation = (self.parse)(raw)?;
        Some(Selected {
            entry: self,
            mutation,
        })
    }
}

impl Selected {
    pub(crate) const fn is_experiment(self) -> bool {
        self.mutation.is_some()
    }

    pub(crate) const fn single_seed(self) -> bool {
        self.entry.single_seed
    }

    pub(crate) fn replay(self, seed: u64) -> String {
        let mut command = format!("nanocode-sim --scenario {} --seed {seed}", self.entry.name);
        if let Some(name) = self.mutation {
            command.push_str(" --mutation ");
            command.push_str(name);
        }
        command
    }

    pub(crate) fn judge(
        self,
        seed: u64,
        twice: bool,
        verbose: bool,
        totals: &mut Totals,
    ) -> Option<String> {
        let scenario = self.entry.name;
        let (digest, stats) = match (self.entry.run)(seed, self.mutation) {
            Ok(first) => first,
            Err(error) => return Some(format!("{scenario} :: {error}")),
        };
        if verbose {
            println!("seed {seed} digest {digest:016x} {scenario} stats={stats:?}");
        }
        totals.record(stats);
        if !twice {
            return None;
        }
        match (self.entry.run)(seed, self.mutation) {
            Ok((second, _)) if second == digest => None,
            Ok((second, _)) => Some(format!(
                "{scenario} :: nondeterminism: digest {digest:016x} then {second:016x}"
            )),
            Err(error) => Some(format!("{scenario} :: {error}")),
        }
    }

    pub(crate) fn report(
        self,
        seeds: &Range<u64>,
        passed: u64,
        failed: u64,
        twice: bool,
        totals: &Totals,
    ) -> ExitCode {
        let fallback;
        let stats: &dyn ErasedStats = match &totals.0 {
            Some(stats) => stats.as_ref(),
            None => {
                fallback = (self.entry.default_stats)();
                fallback.as_ref()
            }
        };
        let name = self.mutation.unwrap_or("none");
        println!(
            "RESULT seeds={}..{} scenario={} mutation={name} passed={passed} failed={failed} twice={twice} stats={stats:?}",
            seeds.start, seeds.end, self.entry.name
        );
        match self.mutation {
            None if failed == 0 => ExitCode::SUCCESS,
            None => ExitCode::FAILURE,
            Some(name) if failed > 0 => {
                println!("MUTATION {name} caught by {failed} seeds");
                ExitCode::SUCCESS
            }
            Some(name) => {
                println!("MUTATION {name} NOT caught");
                ExitCode::FAILURE
            }
        }
    }
}

macro_rules! fork_entry {
    (listed $scenario:ident, $name:literal, $single_seed:expr, $module:ident, $mutation:ident, $stats:ident) => {
        fork_entry!(
            @build $scenario, $name, true, $single_seed, $module, $stats, run_checks,
            || $module::$mutation::ALL.iter().map(|entry| entry.name()).collect::<Vec<_>>().join("|"),
            |raw| $module::$mutation::ALL.iter().copied().find(|entry| entry.name() == raw).map(|entry| Some(entry.name())),
            |mutation| match mutation {
                Some(raw) => $module::$mutation::ALL.iter().copied().find(|entry| entry.name() == raw).expect("validated mutation"),
                None => $module::$mutation::None,
            }
        )
    };
    (iter $scenario:ident, $name:literal, $module:ident, $mutation:ident, $stats:ident) => {
        fork_entry!(
            @build $scenario, $name, true, false, $module, $stats, run_checks,
            || $module::$mutation::all().map(|entry| entry.name()).collect::<Vec<_>>().join("|"),
            |raw| $module::$mutation::all().find(|entry| entry.name() == raw).map(|entry| Some(entry.name())),
            |mutation| match mutation {
                Some(raw) => $module::$mutation::all().find(|entry| entry.name() == raw).expect("validated mutation"),
                None => $module::$mutation::NONE,
            }
        )
    };
    (parsed $scenario:ident, $name:literal, $module:ident, $mutation:ident, $stats:ident) => {
        fork_entry!(
            @build $scenario, $name, false, false, $module, $stats, run_seed,
            String::new,
            |raw| {
                let parsed = $module::$mutation::parse(raw)?;
                Some((parsed != $module::$mutation::None).then(|| parsed.name()))
            },
            |mutation| match mutation {
                Some(raw) => $module::$mutation::parse(raw).expect("validated mutation"),
                None => $module::$mutation::None,
            }
        )
    };
    (@build $scenario:ident, $name:literal, $listed:expr, $single_seed:expr, $module:ident, $stats:ident, $run:ident, $names:expr, $parse:expr, $resolve:expr) => {
        Entry {
            scenario: Scenario::$scenario,
            name: $name,
            listed: $listed,
            single_seed: $single_seed,
            names: $names,
            parse: $parse,
            run: |seed, mutation| {
                let (digest, value) = $module::$run(seed, ($resolve)(mutation))?;
                Ok((digest, boxed(value, $module::$stats::add)))
            },
            default_stats: || boxed($module::$stats::default(), $module::$stats::add),
        }
    };
}

const TABLE: &[Entry] = &[
    fork_entry!(listed CodexCompaction, "codex_compaction", false, codexcompaction, CodexCompactionMutation, CodexCompactionStats),
    fork_entry!(listed QueuedPrompt, "queued_prompt", false, queuedprompt, QueuedPromptMutation, QueuedPromptStats),
    fork_entry!(listed CompactionTrigger, "compaction_trigger", false, compactiontrigger, CompactionTriggerMutation, CompactionTriggerStats),
    fork_entry!(iter CompactionTicket, "compaction_ticket", compactionticket, CompactionTicketMutation, CompactionTicketStats),
    fork_entry!(iter PreparedCompaction, "prepared_compaction", preparedcompaction, PreparedCompactionMutation, PreparedCompactionStats),
    fork_entry!(listed ReopenModel, "reopen_model", false, reopenmodel, ReopenModelMutation, ReopenModelStats),
    fork_entry!(listed ForkBoundary, "fork_boundary", false, forkboundary, ForkBoundaryMutation, ForkBoundaryStats),
    fork_entry!(listed PiCompaction, "pi_compaction", false, picompaction, PiCompactionMutation, PiCompactionStats),
    fork_entry!(listed PiHarnessTools, "pi_harness_tools", false, pitools, PiHarnessToolsMutation, PiHarnessToolsStats),
    fork_entry!(listed PromptPin, "prompt_pin", true, promptpin, PromptPinMutation, PromptPinStats),
    fork_entry!(listed PiUnlistedTools, "pi_unlisted_tools", false, piunlisted, PiUnlistedToolsMutation, PiUnlistedToolsStats),
    fork_entry!(listed ForkTransient, "fork_transient", true, forktransient, ForkTransientMutation, ForkTransientStats),
    fork_entry!(parsed RefusalFallback, "refusal_fallback", refusal_fallback, RefusalFallbackMutation, RefusalFallbackStats),
    fork_entry!(parsed Rewind, "rewind", rewind, RewindMutation, RewindStats),
    fork_entry!(parsed WordsBeforeTools, "words_before_tools", words_before_tools, WordsBeforeToolsMutation, WordsBeforeToolsStats),
];

pub(crate) fn find(scenario: Scenario) -> Option<&'static Entry> {
    TABLE.iter().find(|entry| entry.scenario == scenario)
}

pub(crate) fn mutations(mut add: impl FnMut(&str, String)) {
    for entry in TABLE {
        if entry.listed {
            add(entry.name, (entry.names)());
        }
    }
}
