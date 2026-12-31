mod admission;
mod before_tool;
mod lazy;
mod restart;
pub(crate) mod resume;
mod stubs;

use std::{
    collections::{HashMap, HashSet},
    io::Write as _,
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use nanocode_code_mode::{
    CodeModeToolset, ToolContext, ToolDefinition, ToolOutput, ToolOutputBody,
    code_mode::{CELL_JOURNAL_VERSION, CellJournal, CellJournals},
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeNotification, CodeModeObserver,
        CodeModeUpdate, HostFuture, NestedToolCall, OwnedToolContext,
    },
    remote::{
        CodeModeExecutors, ExecutorOptions, HandActivity, HandBrain, HandCore, HandHost, HandRoute,
        HandSession, RemoteClient, RemoteDelivery, RemoteFrame, RemoteLink, RemoteOperation,
    },
    sim::{Mutation as CodeModeMutation, mutate as mutate_code_mode, nested_overlap},
};
use nanocode_code_mode_engine::{
    CellTools, EmbeddedHost, Interrupt, RuntimeEvent, embedded_snapshot_loads,
    sim::{Mutation as EngineMutation, mutate as mutate_engine},
};
use nanocode_sync::mpsc;
use nanocode_tool_runtime::{Tools, runtime::ToolRuntime};
use serde_json::{Value, json};

use crate::{
    executor::Clock,
    rng::{FNV_OFFSET, Rng, fnv},
};

const CALLS_MIN: u64 = 1_000;
const CALLS_MAX: u64 = 30_000;
const BATCH_MAX: u64 = 500;
const PAD_MAX: u64 = 64;
const OBSERVER_YIELD_MS: u64 = 10;
const OBSERVER_SPINS_MAX: u64 = 100_000;
const OVERLAP_CALLS_MAX: u64 = 8;
const OVERLAP_TICKS: u64 = 8;
const OVERLAP_TICK_NS: u64 = 1_000_000;
const IDLE_SESSIONS: Range<u64> = 1..9;
const CATALOG_TOOLS: Range<u64> = 1..400;
const CATALOG_FIELDS: Range<u64> = 1..12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellCallsMutation {
    None,
    CrossResults,
    NestedEndsFirst,
    NestedStartsFirst,
    ImageNotInflated,
    TurnKeepsMetadata,
    HeldSkipsTools,
    UnsharedToolMetadata,
    FailureDropsDelivered,
    LostDispatchWarning,
    ClippedDispatchWarning,
    LoseCallbackAnswer,
    SkipCallbackRetire,
    ForceRemote10sYield,
    RestartClosesLink,
    CellsUngated,
    PythonTimeoutNoAdvice,
    PythonWithoutDescription,
    RedialFailsUnsent,
    RedialForgetsRuntime,
    DeadlineCountsOffline,
    SupersedeSkipsHold,
    SupersedeSkipsReset,
    StaleAdmissionDispatches,
    BeforeToolSkipped,
}

impl CellCallsMutation {
    const ALL: [Self; 25] = [
        Self::None,
        Self::CrossResults,
        Self::NestedEndsFirst,
        Self::NestedStartsFirst,
        Self::ImageNotInflated,
        Self::TurnKeepsMetadata,
        Self::HeldSkipsTools,
        Self::UnsharedToolMetadata,
        Self::FailureDropsDelivered,
        Self::LostDispatchWarning,
        Self::ClippedDispatchWarning,
        Self::LoseCallbackAnswer,
        Self::SkipCallbackRetire,
        Self::ForceRemote10sYield,
        Self::RestartClosesLink,
        Self::CellsUngated,
        Self::PythonTimeoutNoAdvice,
        Self::PythonWithoutDescription,
        Self::RedialFailsUnsent,
        Self::RedialForgetsRuntime,
        Self::DeadlineCountsOffline,
        Self::SupersedeSkipsHold,
        Self::SupersedeSkipsReset,
        Self::StaleAdmissionDispatches,
        Self::BeforeToolSkipped,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CrossResults => "cross_results",
            Self::NestedEndsFirst => "nested_ends_first",
            Self::NestedStartsFirst => "nested_starts_first",
            Self::ImageNotInflated => "image_not_inflated",
            Self::TurnKeepsMetadata => "turn_keeps_metadata",
            Self::HeldSkipsTools => "held_skips_tools",
            Self::UnsharedToolMetadata => "unshared_tool_metadata",
            Self::FailureDropsDelivered => "failure_drops_delivered",
            Self::LostDispatchWarning => "lost_dispatch_warning",
            Self::ClippedDispatchWarning => "clipped_dispatch_warning",
            Self::LoseCallbackAnswer => "lose_callback_answer",
            Self::SkipCallbackRetire => "skip_callback_retire",
            Self::ForceRemote10sYield => "force_remote_10s_yield",
            Self::RestartClosesLink => "restart_closes_link",
            Self::CellsUngated => "cells_ungated",
            Self::PythonWithoutDescription => "python_without_description",
            Self::PythonTimeoutNoAdvice => "python_timeout_no_advice",
            Self::RedialFailsUnsent => "redial_fails_unsent",
            Self::RedialForgetsRuntime => "redial_forgets_runtime",
            Self::DeadlineCountsOffline => "deadline_counts_offline",
            Self::SupersedeSkipsHold => "supersede_skips_hold",
            Self::SupersedeSkipsReset => "supersede_skips_reset",
            Self::StaleAdmissionDispatches => "stale_admission_dispatches",
            Self::BeforeToolSkipped => "before_tool_skipped",
        }
    }

    pub fn names() -> String {
        Self::ALL[1..]
            .iter()
            .map(|mutation| mutation.name())
            .collect::<Vec<_>>()
            .join("|")
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CellCallsStats {
    pub seeds: u64,
    pub calls: u64,
    pub batches: u64,
}

impl CellCallsStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.calls += other.calls;
        self.batches += other.batches;
    }
}

pub struct CellCallsOutcome {
    pub digest: u64,
    pub shape: String,
    pub stats: CellCallsStats,
    pub wrong: Option<String>,
}

fn block<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
        std::thread::yield_now();
    }
}

fn drive(
    host: &mut EmbeddedHost,
    calls: u64,
    pad: &str,
    mutation: CellCallsMutation,
    digest: &mut u64,
) -> Result<(), String> {
    let mut seen = vec![false; usize::try_from(calls).expect("a call count fits in usize")];
    let mut received = 0_u64;
    let mut previous = 0_u64;

    loop {
        match block(host.read_event()).map_err(|error| format!("read_event: {error}"))? {
            RuntimeEvent::ToolCall { id, input, .. } => {
                let index = input.get("i").and_then(Value::as_u64).ok_or_else(|| {
                    format!("cell_call_once: call {id} carries no index: {input}")
                })?;
                let slot = usize::try_from(index)
                    .ok()
                    .and_then(|index| seen.get_mut(index))
                    .ok_or_else(|| {
                        format!("cell_call_once: call {id} names index {index} of {calls}")
                    })?;
                if *slot {
                    return Err(format!(
                        "cell_call_once: index {index} reached the host twice (call {id}, {received} received)"
                    ));
                }
                *slot = true;
                received += 1;
                *digest = fnv(*digest, &index.to_le_bytes());

                let answer = if mutation == CellCallsMutation::CrossResults && received > 1 {
                    previous
                } else {
                    index
                };
                previous = index;
                let encoded = json!({ "i": answer, "p": pad }).to_string();
                host.send_tool_result(1, id, encoded, true)
                    .map_err(|error| format!("send_tool_result: {error}"))?;
            }
            RuntimeEvent::Done { stored, .. } => {
                if received != calls {
                    return Err(format!(
                        "cell_call_once: {received} of {calls} calls reached the host"
                    ));
                }

                let expected = json!([calls, calls * (calls - 1) / 2]);
                let reported = stored
                    .get("done")
                    .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
                if reported.as_ref() != Some(&expected) {
                    return Err(format!(
                        "cell_call_once: the cell reported {reported:?}, not {expected}"
                    ));
                }
                return Ok(());
            }
            RuntimeEvent::Error { message, .. } => {
                return Err(format!("cell failed after {received} calls: {message}"));
            }
            _ => {}
        }
    }
}

const fn code_mode_mutation(mutation: CellCallsMutation) -> CodeModeMutation {
    match mutation {
        CellCallsMutation::NestedEndsFirst => CodeModeMutation::NestedEndsFirst,
        CellCallsMutation::NestedStartsFirst => CodeModeMutation::NestedStartsFirst,
        CellCallsMutation::HeldSkipsTools => CodeModeMutation::HeldSkipsTools,
        CellCallsMutation::UnsharedToolMetadata => CodeModeMutation::UnsharedToolMetadata,
        CellCallsMutation::FailureDropsDelivered => CodeModeMutation::FailureDropsDelivered,
        CellCallsMutation::LostDispatchWarning => CodeModeMutation::LostDispatchWarning,
        CellCallsMutation::ClippedDispatchWarning => CodeModeMutation::ClippedDispatchWarning,
        CellCallsMutation::LoseCallbackAnswer => CodeModeMutation::LoseCallbackAnswer,
        CellCallsMutation::SkipCallbackRetire => CodeModeMutation::SkipCallbackRetire,
        CellCallsMutation::ForceRemote10sYield => CodeModeMutation::ForceRemote10sYield,
        CellCallsMutation::PythonWithoutDescription => CodeModeMutation::PythonWithoutDescription,
        CellCallsMutation::PythonTimeoutNoAdvice => CodeModeMutation::PythonTimeoutNoAdvice,
        CellCallsMutation::StaleAdmissionDispatches => CodeModeMutation::StaleAdmissionDispatches,
        _ => CodeModeMutation::None,
    }
}

fn cell_context(session: &str, call_id: &str) -> OwnedToolContext {
    OwnedToolContext {
        instruction_revision: None,
        model: String::new(),
        session_id: session.to_owned(),
        root_session_id: None,
        call_id: call_id.to_owned(),
        turn_id: None,
        history: Arc::default(),
        output_token_budget: nanocode_code_mode::contract::DEFAULT_TOOL_OUTPUT_TOKENS,
        host_context: None,
        tool_settings: Default::default(),
        cell_gate: None,
        deferred_output: false,
    }
}

fn spin<T>(
    future: &mut std::pin::Pin<&mut impl Future<Output = T>>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
) -> Option<T> {
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..OBSERVER_SPINS_MAX {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return Some(value);
        }
        spawned.extend(crate::host::spawned().into_iter().map(|(future, _)| future));
        spawned.retain_mut(|future| future.as_mut().poll(&mut cx).is_pending());
        if !clock.advance_to_next() {
            std::thread::yield_now();
        }
    }
    None
}

fn catalog(rng: &mut Rng, seed: u64, session: u64) -> Arc<[Value]> {
    let tools = rng.range(CATALOG_TOOLS.start, CATALOG_TOOLS.end);
    (0..tools)
        .map(|tool| {
            let name = format!("seed{seed}_s{session}_t{tool}");
            let properties = (0..rng.range(CATALOG_FIELDS.start, CATALOG_FIELDS.end))
                .map(|field| (format!("f{field}"), json!({ "type": "string" })))
                .collect::<serde_json::Map<_, _>>();
            json!({
                "kind": "function",
                "name": name,
                "tool_name": name,
                "input_schema": { "type": "object", "properties": properties },
            })
        })
        .collect()
}

fn held_journal(tools: Arc<[Value]>, index: u64, session: &str) -> CellJournal {
    CellJournal {
        version: CELL_JOURNAL_VERSION,
        cell_id: index,
        session_id: session.to_owned(),
        origin_call_id: format!("{session}-exec"),
        observer_call_id: None,
        observer_yield_ms: None,
        observer_since_ms: None,
        script: "print('held')".to_owned(),
        tools,
        stored: std::collections::BTreeMap::new(),
        started_at_ms: None,
        prelude: false,
        yield_time_ms: OBSERVER_YIELD_MS,
        max_output_tokens: None,
        content_returned: 0,
        entries: Vec::new(),
        calls: Vec::new(),
        finished: true,
        unloaded: false,
    }
}

fn held_journals(seed: u64, mutation: CellCallsMutation) -> Result<(), String> {
    mutate_code_mode(code_mode_mutation(mutation));
    let mut rng = Rng::derive(seed, "cell_calls_held_journals");
    let journals = CellJournals::new();
    let empty = journals.held_bytes();
    if empty != 0 {
        return Err(format!(
            "held_journals: an empty journal set reports {empty} held bytes"
        ));
    }
    let sessions = rng.range(IDLE_SESSIONS.start, IDLE_SESSIONS.end);
    let mut restored = Vec::new();
    let mut kept = 0;
    let mut tools = 0;
    for index in 0..sessions {
        let session = format!("cell-held-{seed}-{index}");
        let journal = held_journal(catalog(&mut rng, seed, index), index, &session);
        let whole = serde_json::to_vec(&journal)
            .map_err(|error| format!("held_journals: a journal does not serialize: {error}"))?;
        let catalog = serde_json::to_vec(&journal.tools)
            .map_err(|error| format!("held_journals: a catalog does not serialize: {error}"))?;
        kept += session.len() + whole.len();
        tools += catalog.len();
        restored.push((session, vec![journal]));
    }
    journals.restore_sessions(restored);
    let held = journals.held_bytes();
    if held != kept {
        return Err(format!(
            "held_journals: {sessions} restored journals of {kept} bytes ({tools} of them tool catalogs) report {held} held bytes"
        ));
    }
    Ok(())
}

struct Uncalled;

impl nanocode_tool_runtime::FunctionHandler for Uncalled {
    fn call<'a>(
        &'a self,
        name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        panic!("the idle registry check's cell calls no tool, yet it called {name}")
    }
}

fn registry_tool(name: &str, fields: u64) -> nanocode_tool_runtime::FunctionTool {
    let properties = (0..fields)
        .map(|field| (format!("f{field}"), json!({ "type": "string" })))
        .collect::<serde_json::Map<_, _>>();
    nanocode_tool_runtime::FunctionTool::new(
        name.to_owned(),
        format!("Tool {name}"),
        json!({ "type": "object", "properties": properties }),
        Arc::new(Uncalled),
    )
}

fn shared_registry(seed: u64, mutation: CellCallsMutation) -> Result<(), String> {
    mutate_code_mode(code_mode_mutation(mutation));
    let mut rng = Rng::derive(seed, "cell_calls_shared_registry");
    let fields = (0..rng.range(CATALOG_TOOLS.start, CATALOG_TOOLS.end))
        .map(|_| rng.range(CATALOG_FIELDS.start, CATALOG_FIELDS.end))
        .collect::<Vec<_>>();
    let runs = rng.range(IDLE_SESSIONS.start, IDLE_SESSIONS.end);
    let mut runtimes = Vec::new();
    for run in 0..runs {
        let mut builder = Tools::builder().without_defaults();
        for (tool, fields) in fields.iter().enumerate() {
            builder = builder.tool(registry_tool(
                &format!("seed{seed}_shared_t{tool}"),
                *fields,
            ));
        }
        builder = builder.tool(registry_tool(&format!("seed{seed}_shared_r{run}"), 1));
        let tools = builder.build().map_err(|error| format!("tools: {error}"))?;
        let runtime =
            ToolRuntime::new_with_tools(std::env::temp_dir(), Vec::new(), &tools, crate::context());
        runtimes.push(runtime);
    }
    let held = runtimes
        .iter()
        .map(ToolRuntime::nested_tool_metadata)
        .collect::<Vec<_>>();
    let offered = held.first().map_or(0, |metadata| metadata.len());
    if offered <= fields.len() || held.iter().any(|metadata| metadata.len() != offered) {
        return Err(format!(
            "shared_registry: {runs} runs over {} equal tools and one of their own offer {:?} nested tools",
            fields.len(),
            held.iter()
                .map(|metadata| metadata.len())
                .collect::<Vec<_>>()
        ));
    }
    let distinct = held
        .iter()
        .flat_map(|metadata| metadata.iter().map(Arc::as_ptr))
        .collect::<HashSet<_>>();
    let want = offered - 1 + held.len();
    if distinct.len() != want {
        let bytes = held
            .iter()
            .flat_map(|metadata| metadata.iter())
            .map(|tool| tool.to_string().len())
            .sum::<usize>();
        return Err(format!(
            "shared_metadata: {runs} live runs over {} equal tools hold {} distinct nested metadata entries ({bytes} bytes in all), want {want}: each run copies the tools it shares",
            offered - 1,
            distinct.len()
        ));
    }
    drop(runtimes);
    Ok(())
}

struct TimedBashToolset {
    sleep_ms: u64,
    started: Arc<AtomicU64>,
    finished: Arc<AtomicU64>,
}

impl CodeModeToolset for TimedBashToolset {
    fn nested_tool_metadata(&self) -> Vec<Value> {
        vec![json!({
            "kind": "function",
            "name": "Bash",
            "tool_name": "Bash",
            "description": "Timed Bash tool for remote yield DST"
        })]
    }

    fn returns_within(&self, name: &str, input: &Value) -> Option<Duration> {
        if name != "Bash" || input.get("run_in_background").and_then(Value::as_bool) == Some(true) {
            return None;
        }
        let ms = match input.get("timeout") {
            None => 120_000,
            Some(v) => v
                .as_u64()
                .or_else(|| {
                    v.as_f64()
                        .filter(|n| n.is_finite() && *n >= 0.0)
                        .map(|n| n.round() as u64)
                })
                .filter(|ms| *ms > 0)?
                .min(600_000),
        };
        Some(Duration::from_millis(ms))
    }

    fn execute_nested<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        self.started.fetch_add(1, Ordering::SeqCst);
        let sleep_ms = input
            .get("sleep_ms")
            .and_then(Value::as_u64)
            .unwrap_or(self.sleep_ms);
        let tag = name.to_owned();
        let finished = Arc::clone(&self.finished);
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(sleep_ms)).await;
            finished.fetch_add(1, Ordering::SeqCst);
            ToolOutput::text(format!("{tag}-done-{sleep_ms}ms"))
        })
    }
}

struct RemoteYieldSession {
    brain: HandBrain,
    tools: Arc<TimedBashToolset>,
}

impl HandSession for RemoteYieldSession {
    fn execute<'a>(
        &'a self,
        source: &'a str,
        context: OwnedToolContext,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            if source == "callback-pressure" {
                return restart::callbacks::pressure::cell(&self.brain, context, observer).await;
            }
            if source == "callback-probe" {
                return restart::callbacks::cell(&self.brain, context).await;
            }
            let body = source
                .strip_prefix("// @exec:")
                .and_then(|rest| rest.split_once('\n').map(|(_, tail)| tail))
                .unwrap_or(source);
            let input: Value = serde_json::from_str(body)
                .map_err(|error| CodeModeHostError::new(format!("bad payload: {error}")))?;
            if let Some(within) = self.tools.returns_within("Bash", &input) {
                observer.yield_extended(within);
            }
            let out = self
                .tools
                .execute_nested("Bash", input, context.as_context())
                .await;
            Ok(CodeModeExecution {
                cell: None,
                output: out.output,
                success: out.success,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
                provider_media: false,
            })
        })
    }

    fn wait<'a>(
        &'a self,
        _input: &'a str,
        _context: OwnedToolContext,
        _observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async { Err(CodeModeHostError::new("wait unsupported in python")) })
    }

    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: OwnedToolContext,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async { ToolOutput::text("unused") })
    }

    fn cancel<'a>(&'a self, _observer: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn cancel_turn<'a>(&'a self, _observer: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn detach_turn<'a>(
        &'a self,
        _observers: nanocode_code_mode::remote::DetachedObservers<'a>,
    ) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn begin_turn(&self) {}

    fn preempt(&self) -> HostFuture<'_, ()> {
        Box::pin(async {})
    }

    fn settle_preempt(&self) {}

    fn close(&self) -> HostFuture<'_, ()> {
        Box::pin(async {})
    }
}

struct RemoteYieldHandHost {
    brain: Arc<nanocode_sync::Slot<HandBrain>>,
    tools: Arc<TimedBashToolset>,
}

impl HandHost for RemoteYieldHandHost {
    fn definitions(&self) -> HostFuture<'_, Vec<ToolDefinition>> {
        Box::pin(async {
            vec![ToolDefinition::function(
                "Bash",
                "Timed Bash",
                json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout": { "type": "number" },
                        "sleep_ms": { "type": "number" }
                    }
                }),
            )]
        })
    }

    fn workspace(&self) -> Option<String> {
        None
    }

    fn selects_tools(&self) -> bool {
        false
    }

    fn open(
        &self,
        _session_id: &str,
        _excluded: Vec<String>,
        brain: HandBrain,
    ) -> Result<Arc<dyn HandSession>, CodeModeHostError> {
        self.brain.put(brain.clone());
        Ok(Arc::new(RemoteYieldSession {
            brain,
            tools: Arc::clone(&self.tools),
        }))
    }

    fn end_turn<'a>(
        &'a self,
        _session_id: &'a str,
        _turn_id: &'a str,
        _hook_event_name: &'a str,
    ) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn spawn(&self, task: HostFuture<'static, ()>) {
        nanocode_platform::spawn(task);
    }
}

struct InMemoryRemoteLink {
    limit: Option<usize>,
    executor: HandCore,
    connection: u64,
    from_hand: nanocode_sync::Slot<mpsc::UnboundedReceiver<String>>,
    blackhole: Arc<AtomicBool>,
    injected_pragma_seen: Arc<AtomicBool>,
    await_ms_seen: Arc<AtomicU64>,
    extend_yield_seen: Arc<AtomicBool>,
}

impl RemoteLink for InMemoryRemoteLink {
    fn max_frame_bytes(&self) -> Option<usize> {
        self.limit
    }

    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        _delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        for frame in frames {
            if self.limit.is_some()
                && let Err(issue) = restart::callbacks::pressure::wire(&frame)
            {
                return Box::pin(async move { Err(issue) });
            }
            if let RemoteFrame::Request {
                ref operation,
                extend_yield,
                ..
            } = frame
            {
                if extend_yield {
                    self.extend_yield_seen.store(true, Ordering::SeqCst);
                }
                match operation {
                    RemoteOperation::Execute { source, .. }
                        if source.starts_with("// @exec: {\"yield_time_ms\":10000}") =>
                    {
                        self.injected_pragma_seen.store(true, Ordering::SeqCst);
                    }
                    RemoteOperation::Wait { input, .. }
                        if input.contains("\"yield_time_ms\":10000") =>
                    {
                        self.injected_pragma_seen.store(true, Ordering::SeqCst);
                    }
                    _ => {}
                }
            }
            if !self.blackhole.load(Ordering::SeqCst) {
                self.executor.receive(self.connection, frame);
            }
        }
        Box::pin(async { Ok(()) })
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async {
            let mut rx = self
                .from_hand
                .take()
                .ok_or_else(|| CodeModeHostError::new("remote receive already taken"))?;
            let next = rx.recv().await;
            let _ = self.from_hand.put(rx);
            let Some(text) = next else {
                return Err(CodeModeHostError::new("remote link closed"));
            };
            let frame: RemoteFrame = serde_json::from_str(&text)
                .map_err(|error| CodeModeHostError::new(error.to_string()))?;
            if self.limit.is_some() {
                restart::callbacks::pressure::wire(&frame)?;
            }
            if let RemoteFrame::Update { ref update, .. } = frame
                && let Some(ms) = update.get("await_ms").and_then(Value::as_u64)
            {
                self.await_ms_seen.fetch_add(ms.max(1), Ordering::SeqCst);
            }
            Ok(vec![frame])
        })
    }

    fn close<'a>(&'a self, _reason: &'a str) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }
}

struct NullObserver;

impl CodeModeObserver for NullObserver {
    fn update(&mut self, _update: CodeModeUpdate<'_>) {}
}

fn spin_remote<T>(
    future: &mut (impl Future<Output = T> + Unpin),
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
    wait_for_start: Option<(&AtomicU64, u64)>,
    hold_after_finish: Option<(&AtomicU64, u64)>,
) -> Option<T> {
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..OBSERVER_SPINS_MAX {
        for _ in 0..8 {
            if let Poll::Ready(value) = std::pin::Pin::new(&mut *future).poll(&mut cx) {
                return Some(value);
            }
            spawned.extend(crate::host::spawned().into_iter().map(|(future, _)| future));
            spawned.retain_mut(|future| future.as_mut().poll(&mut cx).is_pending());
        }
        let waiting_start =
            wait_for_start.is_some_and(|(counter, target)| counter.load(Ordering::SeqCst) < target);
        let finishing = hold_after_finish
            .is_some_and(|(counter, target)| counter.load(Ordering::SeqCst) >= target);
        if waiting_start || finishing || !clock.advance_to_next() {
            std::thread::yield_now();
        }
    }
    None
}

fn remote_default_yield(
    seed: u64,
    verbose: bool,
    mutation: CellCallsMutation,
    clock: &Clock,
) -> Result<(), String> {
    mutate_code_mode(code_mode_mutation(mutation));
    let bash_ms = 45_000 + (seed % 5) * 1_000;
    let long_bash_ms = 180_000 + (seed % 3) * 1_000;
    let started = Arc::new(AtomicU64::new(0));
    let finished = Arc::new(AtomicU64::new(0));
    let tools = Arc::new(TimedBashToolset {
        sleep_ms: bash_ms,
        started: Arc::clone(&started),
        finished: Arc::clone(&finished),
    });
    let brain = Arc::default();
    let host = Arc::new(RemoteYieldHandHost {
        brain: Arc::clone(&brain),
        tools: Arc::clone(&tools),
    });
    let (executor, hand_driver) = HandCore::new(
        host,
        ExecutorOptions::default(),
        HandActivity::new(Vec::new()),
    );
    let (to_client, from_hand) = mpsc::unbounded_channel();
    let connection = executor.connect(to_client, 1_048_576);
    let connection_id = connection.id;
    let blackhole = Arc::new(AtomicBool::new(false));
    let injected_pragma_seen = Arc::new(AtomicBool::new(false));
    let await_ms_seen = Arc::new(AtomicU64::new(0));
    let extend_yield_seen = Arc::new(AtomicBool::new(false));
    let link = InMemoryRemoteLink {
        limit: None,
        executor,
        connection: connection_id,
        from_hand: nanocode_sync::Slot::new(Some(from_hand)),
        blackhole: Arc::clone(&blackhole),
        injected_pragma_seen: Arc::clone(&injected_pragma_seen),
        await_ms_seen: Arc::clone(&await_ms_seen),
        extend_yield_seen: Arc::clone(&extend_yield_seen),
    };
    let (client, client_driver) = RemoteClient::new(link, Some(Duration::from_secs(30)));
    let mut spawned: Vec<nanocode_platform::HostFuture> = vec![
        hand_driver,
        Box::pin(async move {
            let _ = client_driver.await;
        }),
    ];
    if matches!(
        mutation,
        CellCallsMutation::None
            | CellCallsMutation::LoseCallbackAnswer
            | CellCallsMutation::SkipCallbackRetire
    ) {
        restart::callbacks::pressure::run(&tools, clock, verbose)?;
        restart::callbacks::round_trip(&client, &brain, &mut spawned, clock)?;
        restart::callbacks::retire::run(clock, verbose)?;
        restart::callbacks::check()?;
    }
    let remote_host = client.into_host(Vec::new());
    let session = format!("remote-yield-{seed}");
    let _keep_connection = connection;

    let run_result = (|| -> Result<(), String> {
        let exec1 = {
            let mut obs = NullObserver;
            let payload = json!({ "command": "pytest", "sleep_ms": bash_ms }).to_string();
            let ctx = cell_context(&session, "call-fg-default");
            let mut f = remote_host.execute_with_updates(&payload, ctx.as_context(), &mut obs);
            spin_remote(
                &mut f,
                &mut spawned,
                clock,
                Some((&started, 1)),
                Some((&finished, 1)),
            )
            .ok_or_else(|| "fg default Bash did not settle".to_owned())?
            .map_err(|e| format!("fg default Bash failed: {e}"))?
        };
        if exec1.cell.as_ref().is_some_and(|c| c.running) || !exec1.success {
            return Err(format!(
                "fg default Bash yielded prematurely or failed: success={} cell={:?} output={:?}",
                exec1.success, exec1.cell, exec1.output
            ));
        }
        if injected_pragma_seen.load(Ordering::SeqCst) {
            return Err("RemoteClient injected yield_time_ms:10000 on default Execute".to_owned());
        }
        if !extend_yield_seen.load(Ordering::SeqCst) || await_ms_seen.load(Ordering::SeqCst) == 0 {
            return Err("Remote hand did not send await_ms yield extension".to_owned());
        }

        let exec2 = {
            let mut obs = NullObserver;
            let payload = json!({
                "command": "cargo test",
                "timeout": 240_000.0,
                "sleep_ms": long_bash_ms,
            })
            .to_string();
            let ctx = cell_context(&session, "call-fg-float");
            let mut f = remote_host.execute_with_updates(&payload, ctx.as_context(), &mut obs);
            spin_remote(
                &mut f,
                &mut spawned,
                clock,
                Some((&started, 2)),
                Some((&finished, 2)),
            )
            .ok_or_else(|| "fg float-timeout Bash did not settle".to_owned())?
            .map_err(|e| format!("fg float-timeout Bash failed: {e}"))?
        };
        if exec2.cell.as_ref().is_some_and(|c| c.running) || !exec2.success {
            return Err(format!(
                "fg float-timeout Bash yielded prematurely or failed: success={} cell={:?}",
                exec2.success, exec2.cell
            ));
        }

        blackhole.store(true, Ordering::SeqCst);
        let stalled = {
            let mut obs = NullObserver;
            let payload = json!({ "command": "stalled", "sleep_ms": 10 }).to_string();
            let ctx = cell_context(&session, "call-stalled");
            let mut f = remote_host.execute_with_updates(&payload, ctx.as_context(), &mut obs);
            spin_remote(&mut f, &mut spawned, clock, None, None)
                .ok_or_else(|| "stalled hand did not time out".to_owned())?
        };
        match stalled {
            Err(err)
                if err
                    .to_string()
                    .contains("remote operation deadline elapsed") =>
            {
                Ok(())
            }
            other => Err(format!(
                "stalled hand should fail with remote operation deadline elapsed, got {other:?}"
            )),
        }
    })();
    mutate_code_mode(CodeModeMutation::None);
    run_result
}

fn idle_registry(seed: u64, mutation: CellCallsMutation) -> Result<(), String> {
    nanocode_tool_runtime::sim::mutate(if mutation == CellCallsMutation::TurnKeepsMetadata {
        nanocode_tool_runtime::sim::Mutation::TurnKeepsMetadata
    } else {
        nanocode_tool_runtime::sim::Mutation::None
    });
    let mut rng = Rng::derive(seed, "cell_calls_idle_registry");
    let mut builder = Tools::builder().without_defaults();
    for tool in 0..rng.range(CATALOG_TOOLS.start, CATALOG_TOOLS.end) {
        let fields = rng.range(CATALOG_FIELDS.start, CATALOG_FIELDS.end);
        builder = builder.tool(registry_tool(
            &format!("seed{seed}_registry_t{tool}"),
            fields,
        ));
    }
    let tools = builder.build().map_err(|error| format!("tools: {error}"))?;
    let runtime =
        ToolRuntime::new_with_tools(std::env::temp_dir(), Vec::new(), &tools, crate::context());
    drop(runtime.nested_tool_metadata());
    if !runtime.holds_nested_metadata() {
        return Err("idle_registry: the turn's registry built no nested tool metadata".to_owned());
    }
    runtime.control().begin_turn();
    if runtime.holds_nested_metadata() {
        return Err(
            "registry_metadata: an idle session's registry keeps its nested tool metadata after the next turn began"
                .to_owned(),
        );
    }
    Ok(())
}

fn nested_call(start: u64, ticks: u64) -> NestedToolCall {
    NestedToolCall {
        call_id: String::new(),
        name: "t".to_owned(),
        input: Value::Null,
        output: ToolOutputBody::Text(String::new()),
        structured_result: Value::Null,
        success: true,
        started_after_ns: start * OVERLAP_TICK_NS,
        duration_ns: ticks * OVERLAP_TICK_NS,
        metadata: None,
        settled_after_script: false,
    }
}

fn nested_concurrency(seed: u64, mutation: CellCallsMutation) -> Result<(), String> {
    mutate_code_mode(code_mode_mutation(mutation));
    let mut rng = Rng::derive(seed, "cell_calls nested overlap");
    let count = rng.range(1, OVERLAP_CALLS_MAX);
    let spans: Vec<(u64, u64)> = (0..count)
        .map(|_| (rng.below(OVERLAP_TICKS), rng.below(OVERLAP_TICKS / 2)))
        .collect();
    let calls: Vec<NestedToolCall> = spans
        .iter()
        .map(|&(start, ticks)| nested_call(start, ticks))
        .collect();
    let running_at = |tick: u64| {
        spans
            .iter()
            .filter(|&&(start, ticks)| start <= tick && tick < start + ticks.max(1))
            .count()
    };
    let max_concurrent = spans
        .iter()
        .map(|&(start, _)| running_at(start))
        .max()
        .expect("a nested overlap check has at least one call");
    let busy_ticks = (0..OVERLAP_TICKS * 2)
        .filter(|&tick| {
            spans
                .iter()
                .any(|&(start, ticks)| start <= tick && tick < start + ticks)
        })
        .count();
    let expected = (
        u64::try_from(busy_ticks).expect("a tick count fits in u64") * OVERLAP_TICK_NS,
        u64::try_from(max_concurrent).expect("a call count fits in u64"),
    );
    let measured =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| nested_overlap(&calls)))
            .map_err(|_| format!("nested_overlap panicked on calls (start, ticks) {spans:?}"))?;
    if measured != expected {
        return Err(format!(
            "nested_overlap: calls (start, ticks) {spans:?} measured (busy_ns, max_concurrent) {measured:?}, expected {expected:?}"
        ));
    }
    Ok(())
}

const SEVERED_CALLS_MAX: u64 = 4;
const SEVERED_ERRORS: [&str; 2] = [
    "runner disconnected; the dispatched operation has an unknown outcome and was not retried",
    "remote operation deadline elapsed; outcome unknown; cancellation requested; no retry",
];

struct Severed {
    returned: Vec<NestedToolCall>,
    running: Vec<String>,
    printed: Option<String>,
    error: &'static str,
}

impl CodeModeHost for Severed {
    fn tool_definitions(
        &self,
        _session_id: &str,
    ) -> Result<Vec<nanocode_code_mode::ToolDefinition>, CodeModeHostError> {
        Ok(Vec::new())
    }

    fn execute<'a>(
        &'a self,
        _source: &'a str,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async { Err(CodeModeHostError::new(self.error)) })
    }

    fn execute_with_updates<'a>(
        &'a self,
        _source: &'a str,
        context: ToolContext<'a>,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            if let Some(printed) = &self.printed {
                observer.update(CodeModeUpdate::Notification(&CodeModeNotification::new(
                    context.call_id(),
                    printed.clone(),
                )));
            }
            for call in &self.returned {
                observer.update(CodeModeUpdate::NestedCallStarted {
                    call_id: &call.call_id,
                    name: &call.name,
                    input: &call.input,
                });
                observer.update(CodeModeUpdate::NestedCallCompleted(call));
            }
            for (index, name) in self.running.iter().enumerate() {
                observer.update(CodeModeUpdate::NestedCallStarted {
                    call_id: &format!("running-{index}"),
                    name,
                    input: &Value::Null,
                });
            }
            Err(CodeModeHostError::new(self.error))
        })
    }
}

#[derive(Default)]
pub(crate) struct DirectStatus {
    started: Vec<(String, String)>,
    completed: Vec<(String, String)>,
    invalid: bool,
}

impl CodeModeObserver for DirectStatus {
    fn update(&mut self, update: CodeModeUpdate<'_>) {
        match update {
            CodeModeUpdate::NestedCallStarted {
                call_id,
                name,
                input,
            } => {
                self.invalid |= !input.is_null();
                self.started.push((call_id.to_owned(), name.to_owned()));
            }
            CodeModeUpdate::NestedCallCompleted(call) => {
                self.invalid |= !call.success
                    || !call.input.is_null()
                    || call.metadata.is_some()
                    || !call.structured_result.is_null()
                    || !matches!(&call.output, ToolOutputBody::Text(text) if text.is_empty());
                self.completed
                    .push((call.call_id.clone(), call.name.clone()));
            }
            CodeModeUpdate::Notification(_) => (),
        }
    }
}

impl DirectStatus {
    pub(crate) fn check(
        &self,
        execution: &CodeModeExecution,
        expected: Option<(&str, &str)>,
    ) -> Result<(), String> {
        let expected = expected
            .into_iter()
            .map(|(id, name)| (id.to_owned(), name.to_owned()))
            .collect::<Vec<_>>();
        if self.invalid
            || !execution.nested_calls.is_empty()
            || self.started != expected
            || self.completed != expected
        {
            return Err(format!(
                "expected only live status for {expected:?}, got starts {:?}, completions {:?}, invalid={}, retained={}",
                self.started,
                self.completed,
                self.invalid,
                execution.nested_calls.len()
            ));
        }
        Ok(())
    }
}

struct Counted(u64);

impl CodeModeObserver for Counted {
    fn update(&mut self, _update: CodeModeUpdate<'_>) {
        self.0 += 1;
    }
}

fn severed_cell(seed: u64, mutation: CellCallsMutation) -> Result<(), String> {
    mutate_code_mode(code_mode_mutation(mutation));
    let mut rng = Rng::derive(seed, "cell_calls severed");
    let returned = (0..rng.below(SEVERED_CALLS_MAX))
        .map(|index| NestedToolCall {
            call_id: format!("returned-{index}"),
            name: format!("tool_{index}"),
            input: Value::Null,
            output: ToolOutputBody::Text(format!("DELIVERED-{seed}-{index}")),
            structured_result: Value::Null,
            success: rng.below(2) == 0,
            started_after_ns: 0,
            duration_ns: rng.below(OVERLAP_TICK_NS),
            metadata: None,
            settled_after_script: false,
        })
        .collect::<Vec<_>>();
    let running = (0..rng.below(SEVERED_CALLS_MAX))
        .map(|index| format!("pending_{index}"))
        .collect::<Vec<_>>();
    let printed = (rng.below(2) == 0).then(|| format!("PRINTED-{seed}"));
    let error = SEVERED_ERRORS[usize::try_from(rng.below(2)).expect("an index fits in usize")];
    let updates =
        u64::try_from(returned.len() * 2 + running.len() + usize::from(printed.is_some()))
            .expect("an update count fits in u64");
    let expected = returned
        .iter()
        .map(|call| match &call.output {
            ToolOutputBody::Text(text) => text.clone(),
            ToolOutputBody::Content(_) => String::new(),
        })
        .chain(running.iter().cloned())
        .chain(printed.iter().cloned())
        .collect::<Vec<_>>();
    let host: Arc<dyn CodeModeHost> = Arc::new(Severed {
        returned,
        running,
        printed,
        error,
    });
    let dispatch = seed.is_multiple_of(2);
    let context = cell_context(&format!("cell-severed-{seed}"), "severed-exec");
    let mut counted = Counted(0);
    let name: Arc<str> = Arc::from("severed");
    let executors = CodeModeExecutors::new();
    executors.insert(Arc::clone(&name), Arc::clone(&host));
    let execution = block(executors.execute_on(
        HandRoute {
            name,
            host: Some(host),
        },
        if dispatch {
            vec![Arc::new(registry_tool(
                nanocode_code_mode::MCP_DISPATCH_TOOL,
                0,
            ))]
        } else {
            Vec::new()
        },
        "print(1)",
        context.as_context(),
        Some(&mut counted),
    ));
    let ToolOutputBody::Text(text) = &execution.output else {
        return Err("severed_cell: a failed cell answered content instead of text".to_owned());
    };
    if execution.success
        || !text.contains(error)
        || text.starts_with("Tool outcome unknown") != dispatch
    {
        return Err(format!(
            "severed_cell: the cell lost to {error:?} answered success={} {text:?}",
            execution.success
        ));
    }
    if dispatch {
        crate::silent_failures::check_dispatch_cuts()?;
    }
    if counted.0 != updates {
        return Err(format!(
            "severed_cell: the observer saw {} of {updates} updates",
            counted.0
        ));
    }
    if let Some(missing) = expected.iter().find(|mark| !text.contains(mark.as_str())) {
        return Err(format!(
            "failed_cell_keeps_delivered: the cell lost to {error:?} dropped {missing:?}, which reached the brain before it: {text:?}"
        ));
    }
    Ok(())
}

fn simulate(seed: u64, mutation: CellCallsMutation, verbose: bool) -> CellCallsOutcome {
    let mut rng = Rng::derive(seed, "cell_calls");
    let calls = rng.range(CALLS_MIN, CALLS_MAX);
    let batch = rng.range(1, BATCH_MAX);
    let pad = "x".repeat(usize::try_from(rng.below(PAD_MAX)).expect("a pad fits in usize"));
    let shape = format!("calls={calls} batch={batch} pad={}", pad.len());

    let code = format!(
        "const n = {calls}, b = {batch}; let c = 0, s = 0; for (let i = 0; i < n; i += b) {{ const r = await Promise.all(Array.from({{ length: Math.min(b, n - i) }}, (_, j) => tools.t({{ i: i + j }}))); for (const v of r) {{ const o = typeof v === 'string' ? JSON.parse(v) : v; c += 1; s += o.i; }} }} store('done', [c, s]);"
    );
    let tools = CellTools::encode(&[json!({ "kind": "function", "name": "t", "tool_name": "t" })])
        .expect("the cell tool encodes");
    mutate_engine(if mutation == CellCallsMutation::ImageNotInflated {
        EngineMutation::ImageNotInflated
    } else {
        EngineMutation::None
    });
    let embedded = embedded_snapshot_loads()
        .map_err(|error| format!("the embedded Code Mode image does not load: {error}"));
    let overlapped = nested_concurrency(seed, mutation);
    let registry = idle_registry(seed, mutation);
    let shared = shared_registry(seed, mutation);
    let lazy = {
        let clock = Clock::new();
        crate::host::entered(seed, &clock, || {
            lazy::lazy_gate(seed, &clock, mutation == CellCallsMutation::CellsUngated)
        })
    };
    let before = {
        let clock = Clock::new();
        if mutation == CellCallsMutation::PythonWithoutDescription {
            mutate_code_mode(CodeModeMutation::PythonWithoutDescription);
        }
        let result = crate::host::entered(seed, &clock, || {
            before_tool::check(
                seed,
                &clock,
                mutation == CellCallsMutation::BeforeToolSkipped,
            )
        });
        mutate_code_mode(CodeModeMutation::None);
        result
    };
    let remote_restart = crate::host::entered(seed, &Clock::new(), || {
        restart::run(mutation == CellCallsMutation::RestartClosesLink)
    });
    let remote_yield = {
        let clock = Clock::new();
        crate::host::entered(seed, &clock, || {
            remote_default_yield(seed, verbose, mutation, &clock)
        })
    };
    crate::host::enter(seed, &Clock::new());
    let mut host = EmbeddedHost::spawn().expect("the embedded host starts");
    let mut digest = fnv(FNV_OFFSET, shape.as_bytes());

    let wrong = embedded
        .and(overlapped)
        .and(registry)
        .and(shared)
        .and(remote_yield)
        .and(remote_restart)
        .and(lazy)
        .and(before)
        .and_then(|()| held_journals(seed, mutation))
        .and_then(|()| severed_cell(seed, mutation))
        .and_then(|()| {
            host.start_cell(
                1,
                &code,
                HashMap::new(),
                Arc::new(tools),
                None,
                None,
                Interrupt::new(),
            )
            .map_err(|error| format!("start_cell: {error}"))
        })
        .and_then(|()| drive(&mut host, calls, &pad, mutation, &mut digest))
        .err();

    let wrong = if matches!(
        mutation,
        CellCallsMutation::None
            | CellCallsMutation::PythonTimeoutNoAdvice
            | CellCallsMutation::PythonWithoutDescription
    ) {
        let hand = resume::control(seed);
        let clock = Clock::new();
        mutate_code_mode(code_mode_mutation(mutation));
        let admission = crate::host::entered(seed, &clock, || admission::check(seed, &clock));
        mutate_code_mode(CodeModeMutation::None);
        let errors = [wrong, hand.err(), admission.err()]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        (!errors.is_empty()).then(|| errors.join(" | "))
    } else {
        wrong
    };
    CellCallsOutcome {
        digest,
        shape,
        stats: CellCallsStats {
            seeds: 1,
            calls,
            batches: calls.div_ceil(batch),
        },
        wrong,
    }
}

pub fn judge(
    seed: u64,
    mutation: CellCallsMutation,
    twice: bool,
    verbose: bool,
    totals: &mut CellCallsStats,
) -> Option<String> {
    if let Some(target) = resume::target(mutation) {
        totals.seeds += 1;
        for _ in 0..=u8::from(twice) {
            match resume::canary(seed, mutation, target) {
                Ok(None) => {}
                Ok(Some(message)) => return Some(message),
                Err(issue) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "FAIL seed={seed} {} not credited: {issue}",
                        mutation.name()
                    );
                    return None;
                }
            }
        }
        return None;
    }
    let first = simulate(seed, mutation, verbose);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {}", first.digest, first.shape);
    }
    if first.wrong.is_some() || !twice {
        return first
            .wrong
            .map(|message| format!("{} :: {message}", first.shape));
    }
    let second = simulate(seed, mutation, false);
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "{} :: nondeterminism: trace digest {:016x} then {:016x}",
            first.shape, first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: CellCallsMutation) -> String {
    let mut command = format!("nanocode-sim --scenario cell_calls --seed {seed}");
    if mutation != CellCallsMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: CellCallsMutation,
    totals: &CellCallsStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=cell_calls mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        CellCallsMutation::None if failed == 0 => ExitCode::SUCCESS,
        CellCallsMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
