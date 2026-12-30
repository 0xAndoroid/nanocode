use super::*;
use crate::simpython::SimPythonHost;
use nanocode::CodeModeExecutors;
use nanocode_agent_core::events::{AgentEventKind, AgentEvents};
use nanocode_code_mode::{
    MCP_DISPATCH_TOOL,
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, EmbeddedToolMode,
        HostFuture,
    },
    remote::ExecutorSelection,
};
use nanocode_http::layer::{BoxFuture, Error, Request, Response, Sender};
use nanocode_sync::Slot;
use nanocode_tool_host::{Tool, ToolContext, ToolDefinition, effects::EffectGate};

const PROBE: &str = "probe";
const STALL: &str = "stall";
const PRIMARY: &str = "primary";
const FALLBACK: &str = "fallback";
const THIRD: &str = "third";
const ISOLATED: &str = "isolated";
const DEFAULT_HAND: &str = "default";
const SELECTED_HAND: &str = "selected";
const UNKNOWN_MARKER: &str = "outcome is unknown";
const MCP_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNo4poGAAI0ASMIn8PeAAAAAElFTkSuQmCC";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryMode {
    Unrecorded,
    Unknown,
    Reply,
    ErrorMessage,
    ErrorRefused,
    ExplicitUnsent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scenario {
    UnsentExplicitKv,
    UnsentExplicitGateLog,
    UnknownNone,
    ErrorMessage,
    ErrorRefused,
    RecordedNestedCall,
    RepliedBeforeCrash,
    CompositeUnknownPrimary,
    CompositeFallbackReply,
    CompositeDisconnectedFallback,
    CompositeDisconnectedDefault,
    CompositeThirdExecutorUnsent,
    CompositeDetachedIsolatedHand,
    CompositeDetachedLoneDefault,
    CompositeRefusalWithUnrecordedRoutes,
    McpImage,
    RecoveredMcpImage,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EpochPhase {
    First,
    Second,
}

#[derive(Clone, Copy)]
struct HostMode {
    hang_before_execute: bool,
    gate_before_hang: bool,
    hang_after_reply: bool,
    recovery: RecoveryMode,
}

#[derive(Default)]
struct SharedState {
    model_calls: AtomicU64,
    bodies: Atom<Vec<Value>>,
    executes: AtomicU64,
    executed_ids: Atom<Vec<String>>,
    recovers: AtomicU64,
    recovered_ids: Atom<Vec<String>>,
    probe_runs: AtomicU64,
    probe_ids: Atom<Vec<String>>,
    stall_once: AtomicBool,
    reply: Slot<CodeModeExecution>,
}

struct ProbeHandler(Arc<SharedState>);

impl nanocode::FunctionHandler for ProbeHandler {
    fn call<'a>(
        &'a self,
        name: &'a str,
        _input: Value,
        context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        let call_id = context.call_id().to_owned();
        Box::pin(async move {
            if name == STALL {
                if self.0.stall_once.swap(false, Ordering::AcqRel) {
                    std::future::pending::<()>().await;
                }
                return Ok(json!({"ok": true}));
            }
            let runs = self.0.probe_runs.fetch_add(1, Ordering::AcqRel) + 1;
            self.0.probe_ids.update(|ids| ids.push(call_id.clone()));
            if name == MCP_DISPATCH_TOOL {
                return Ok(json!({"content": [{
                    "type": "input_image", "image_url": format!("data:image/png;base64,{MCP_PNG}"),
                    "detail": "auto",
                }]}));
            }
            Ok(json!({"call_id": call_id, "runs": runs}))
        })
    }
}

struct UnsentEffects;

impl nanocode_gates::Tools for UnsentEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }

    fn recover<'a>(
        &'a self,
        _tool: &'a str,
        _key: &'a Key,
    ) -> nanocode::HostFuture<'a, Result<Recovered, String>> {
        Box::pin(async { Ok(Recovered::NotDispatched) })
    }
}

struct SimCellHost {
    inner: SimPythonHost,
    shared: Arc<SharedState>,
    mode: HostMode,
}

impl SimCellHost {
    fn record_recover(&self, call_id: &str) {
        self.shared.recovers.fetch_add(1, Ordering::AcqRel);
        self.shared
            .recovered_ids
            .update(|ids| ids.push(call_id.to_owned()));
    }

    fn synthetic_recovery(&self) -> Option<Result<Option<CodeModeExecution>, CodeModeHostError>> {
        match self.mode.recovery {
            RecoveryMode::Unknown => None,
            RecoveryMode::Unrecorded => {
                Some(Err(CodeModeHostError::unrecorded("no record on this hand")))
            }
            RecoveryMode::Reply => Some(Ok(self.shared.reply.take())),
            RecoveryMode::ErrorMessage => {
                Some(Err(CodeModeHostError::new("hand restarted while cell ran")))
            }
            RecoveryMode::ErrorRefused => Some(Err(CodeModeHostError::refused(
                "cell request refused after send",
                vec![1],
            ))),
            RecoveryMode::ExplicitUnsent => Some(Err(CodeModeHostError::unsent(
                "cell was not dispatched before disconnect",
            ))),
        }
    }
}

impl CodeModeHost for SimCellHost {
    fn tool_mode(&self) -> EmbeddedToolMode {
        EmbeddedToolMode::CodeOnly
    }

    fn supports_local_tools(&self, _session_id: &str) -> bool {
        true
    }

    fn forwards_mcp(&self, session_id: &str) -> bool {
        self.inner.forwards_mcp(session_id)
    }

    fn tool_definitions(&self, session_id: &str) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        self.inner.tool_definitions(session_id)
    }

    fn adopt<'a>(
        &'a self,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
    ) -> HostFuture<'a, ()> {
        self.inner.adopt(context, tools)
    }

    fn execute<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        self.execute_with_local_tools(source, context, Vec::new(), None)
    }

    fn execute_with_local_tools<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&'a mut dyn CodeModeObserver>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            if self.mode.hang_before_execute {
                if self.mode.gate_before_hang {
                    let gate = context
                        .cell_gate()
                        .ok_or_else(|| CodeModeHostError::new("missing cell gate"))?;
                    gate.gate().await.map_err(CodeModeHostError::new)?;
                }
                std::future::pending::<()>().await;
            }
            self.shared.executes.fetch_add(1, Ordering::AcqRel);
            self.shared
                .executed_ids
                .update(|ids| ids.push(context.call_id().to_owned()));
            let outcome = self
                .inner
                .execute_with_local_tools(source, context, tools, observer)
                .await;
            if self.mode.hang_after_reply {
                assert!(self.shared.reply.put(outcome?).is_none());
                return std::future::pending().await;
            }
            outcome
        })
    }

    fn recover<'a>(
        &'a self,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        Box::pin(async move {
            self.record_recover(context.call_id());
            match self.synthetic_recovery() {
                Some(outcome) => outcome,
                None => self.inner.recover(context).await,
            }
        })
    }

    fn recover_with_local_tools<'a>(
        &'a self,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        Box::pin(async move {
            self.record_recover(context.call_id());
            match self.synthetic_recovery() {
                Some(outcome) => outcome,
                None => self.inner.recover_with_local_tools(context, tools).await,
            }
        })
    }
}

struct CellSender {
    shared: Arc<SharedState>,
    call_id: &'static str,
    code: &'static str,
}

impl Sender for CellSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            self.shared.model_calls.fetch_add(1, Ordering::AcqRel);
            let bytes = request.body.collect().await?;
            let body: Value =
                serde_json::from_slice(&bytes).map_err(|error| Error::new(error.to_string()))?;
            let answered = has_function_response(&body);
            self.shared
                .bodies
                .update(|bodies| bodies.push(body.clone()));
            let args = json!({"description": "Check tool dispatch", "code": self.code});
            let parts = match answered {
                true => vec![json!({"text": DONE})],
                false => vec![json!({
                    "functionCall": {
                        "id": self.call_id,
                        "name": "python",
                        "args": args,
                    }
                })],
            };
            Ok(model_response(parts, true))
        })
    }
}

fn has_function_response(body: &Value) -> bool {
    body["contents"].as_array().is_some_and(|contents| {
        contents.iter().any(|content| {
            content["parts"]
                .as_array()
                .is_some_and(|parts| parts.iter().any(|part| !part["functionResponse"].is_null()))
        })
    })
}

fn last_function_response(bodies: &[Value]) -> Option<&Value> {
    bodies.last()?["contents"]
        .as_array()?
        .iter()
        .rev()
        .flat_map(|content| content["parts"].as_array().into_iter().flatten())
        .find_map(|part| part.get("functionResponse"))
}

struct Spec {
    scenario: Scenario,
    store: Store,
    call_id: &'static str,
    turn_id: &'static str,
    code: &'static str,
}

pub(super) const CASES: u64 = Scenario::ALL.len() as u64;

impl Scenario {
    const ALL: [Self; 17] = [
        Self::UnsentExplicitKv,
        Self::UnsentExplicitGateLog,
        Self::UnknownNone,
        Self::ErrorMessage,
        Self::ErrorRefused,
        Self::RecordedNestedCall,
        Self::RepliedBeforeCrash,
        Self::CompositeUnknownPrimary,
        Self::CompositeFallbackReply,
        Self::CompositeDisconnectedFallback,
        Self::CompositeDisconnectedDefault,
        Self::CompositeThirdExecutorUnsent,
        Self::CompositeDetachedIsolatedHand,
        Self::CompositeDetachedLoneDefault,
        Self::CompositeRefusalWithUnrecordedRoutes,
        Self::McpImage,
        Self::RecoveredMcpImage,
    ];

    const fn ids(self) -> (&'static str, &'static str) {
        match self {
            Self::UnsentExplicitKv => ("call_unsent_kv", "turn-unsent-kv"),
            Self::UnsentExplicitGateLog => ("call_unsent_gate", "turn-unsent-gate"),
            Self::McpImage => ("call_mcp_image", "turn-mcp-image"),
            Self::RecoveredMcpImage => ("call_recovered_image", "turn-recovered-image"),
            Self::UnknownNone => ("call_unknown_none", "turn-unknown-none"),
            Self::ErrorMessage => ("call_error_msg", "turn-error-msg"),
            Self::ErrorRefused => ("call_error_refused", "turn-error-refused"),
            Self::RecordedNestedCall => ("call_recorded_nested", "turn-recorded-nested"),
            Self::RepliedBeforeCrash => ("call_replied_before_crash", "turn-replied-before-crash"),
            Self::CompositeUnknownPrimary => ("call_composite_unknown", "turn-composite-unknown"),
            Self::CompositeFallbackReply => ("call_composite_fallback", "turn-composite-fallback"),
            Self::CompositeDisconnectedFallback => {
                ("call_composite_disconnected", "turn-composite-disconnected")
            }
            Self::CompositeDisconnectedDefault => (
                "call_composite_disconnected_default",
                "turn-composite-disconnected-default",
            ),
            Self::CompositeThirdExecutorUnsent => {
                ("call_composite_third_unsent", "turn-composite-third-unsent")
            }
            Self::CompositeDetachedIsolatedHand => (
                "call_composite_detached_isolated",
                "turn-composite-detached-isolated",
            ),
            Self::CompositeDetachedLoneDefault => (
                "call_composite_detached_lone_default",
                "turn-composite-detached-lone-default",
            ),
            Self::CompositeRefusalWithUnrecordedRoutes => (
                "call_composite_refusal_unrecorded",
                "turn-composite-refusal-unrecorded",
            ),
        }
    }

    const fn code(self) -> &'static str {
        match self {
            Self::McpImage | Self::RecoveredMcpImage => "tools.mcp__sample__mixed()",
            Self::RecordedNestedCall => {
                "p = tools.probe()
tools.stall()
print('fresh:', p['runs'])"
            }
            Self::RepliedBeforeCrash => {
                "p = tools.probe()
print('replied:', p['runs'])"
            }
            Self::CompositeFallbackReply => {
                "p = tools.probe()
print('fallback:', p['runs'])"
            }
            _ => {
                "p = tools.probe()
print('fresh:', p['call_id'], p['runs'])"
            }
        }
    }

    const fn spec(self) -> Spec {
        let (call_id, turn_id) = self.ids();
        Spec {
            scenario: self,
            store: match self {
                Self::UnsentExplicitGateLog | Self::McpImage | Self::RecoveredMcpImage => {
                    Store::GateLog
                }
                _ => Store::Kv,
            },
            call_id,
            turn_id,
            code: self.code(),
        }
    }

    const fn first_mode(self) -> HostMode {
        match self {
            Self::RecordedNestedCall => HostMode {
                hang_before_execute: false,
                gate_before_hang: false,
                hang_after_reply: false,
                recovery: RecoveryMode::Unrecorded,
            },
            Self::RepliedBeforeCrash
            | Self::RecoveredMcpImage
            | Self::CompositeUnknownPrimary
            | Self::CompositeFallbackReply
            | Self::CompositeDisconnectedFallback
            | Self::CompositeDisconnectedDefault
            | Self::CompositeDetachedIsolatedHand
            | Self::CompositeDetachedLoneDefault => HostMode {
                hang_before_execute: false,
                gate_before_hang: false,
                hang_after_reply: true,
                recovery: RecoveryMode::Unrecorded,
            },
            Self::UnsentExplicitGateLog | Self::McpImage => HostMode {
                hang_before_execute: true,
                gate_before_hang: true,
                hang_after_reply: false,
                recovery: RecoveryMode::ExplicitUnsent,
            },
            Self::UnsentExplicitKv
            | Self::UnknownNone
            | Self::ErrorMessage
            | Self::ErrorRefused
            | Self::CompositeThirdExecutorUnsent
            | Self::CompositeRefusalWithUnrecordedRoutes => HostMode {
                hang_before_execute: true,
                gate_before_hang: false,
                hang_after_reply: false,
                recovery: RecoveryMode::Unrecorded,
            },
        }
    }

    const fn second_mode(self) -> HostMode {
        let recovery = match self {
            Self::UnsentExplicitGateLog
            | Self::McpImage
            | Self::UnsentExplicitKv
            | Self::CompositeRefusalWithUnrecordedRoutes => RecoveryMode::ExplicitUnsent,
            Self::ErrorMessage => RecoveryMode::ErrorMessage,
            Self::ErrorRefused => RecoveryMode::ErrorRefused,
            Self::RepliedBeforeCrash | Self::RecoveredMcpImage | Self::CompositeFallbackReply => {
                RecoveryMode::Reply
            }
            Self::UnknownNone | Self::RecordedNestedCall | Self::CompositeUnknownPrimary => {
                RecoveryMode::Unknown
            }
            _ => RecoveryMode::Unrecorded,
        };
        HostMode {
            hang_before_execute: false,
            gate_before_hang: false,
            hang_after_reply: false,
            recovery,
        }
    }

    const fn first_epoch_counts(self) -> (u64, u64) {
        match self {
            Self::RecordedNestedCall
            | Self::RecoveredMcpImage
            | Self::RepliedBeforeCrash
            | Self::CompositeUnknownPrimary
            | Self::CompositeFallbackReply
            | Self::CompositeDisconnectedFallback
            | Self::CompositeDisconnectedDefault
            | Self::CompositeDetachedIsolatedHand
            | Self::CompositeDetachedLoneDefault => (1, 1),
            Self::UnsentExplicitKv
            | Self::McpImage
            | Self::UnsentExplicitGateLog
            | Self::UnknownNone
            | Self::ErrorMessage
            | Self::ErrorRefused
            | Self::CompositeThirdExecutorUnsent
            | Self::CompositeRefusalWithUnrecordedRoutes => (0, 0),
        }
    }
}

fn sim_host(shared: &Arc<SharedState>, mode: HostMode) -> Arc<SimCellHost> {
    Arc::new(SimCellHost {
        inner: SimPythonHost::code_only(),
        shared: Arc::clone(shared),
        mode,
    })
}

fn build_disconnected(
    scenario: Scenario,
    shared: &Arc<SharedState>,
    phase: EpochPhase,
    mode: HostMode,
) -> CodeModeExecutors {
    let executors = CodeModeExecutors::new();
    if scenario == Scenario::CompositeDisconnectedFallback {
        let fallback: Arc<str> = Arc::from(FALLBACK);
        executors.set_fallback(Some(Arc::clone(&fallback)));
        match phase {
            EpochPhase::First => {
                executors.insert(fallback, sim_host(shared, mode));
            }
            EpochPhase::Second => {
                let primary: Arc<str> = Arc::from(PRIMARY);
                let host = sim_host(shared, mode);
                executors.insert(Arc::clone(&primary), host);
                executors.set_default(Some(primary));
            }
        }
        return executors;
    }
    if matches!(
        scenario,
        Scenario::CompositeDetachedIsolatedHand | Scenario::CompositeDetachedLoneDefault
    ) {
        let primary: Arc<str> = Arc::from(PRIMARY);
        executors.insert(Arc::clone(&primary), sim_host(shared, mode));
        executors.set_default(Some(primary));
        if scenario == Scenario::CompositeDetachedIsolatedHand {
            let fallback: Arc<str> = Arc::from(FALLBACK);
            executors.insert(Arc::clone(&fallback), sim_host(shared, mode));
            executors.set_fallback(Some(fallback));
        }
        if phase == EpochPhase::First {
            let isolated: Arc<str> = Arc::from(ISOLATED);
            executors.insert(Arc::clone(&isolated), sim_host(shared, mode));
            executors.select(SESSION, Some(ExecutorSelection::Executor(isolated)));
        }
        return executors;
    }
    let default_hand: Arc<str> = Arc::from(DEFAULT_HAND);
    executors.set_default(Some(Arc::clone(&default_hand)));
    match phase {
        EpochPhase::First => {
            executors.insert(default_hand, sim_host(shared, mode));
        }
        EpochPhase::Second => {
            let selected: Arc<str> = Arc::from(SELECTED_HAND);
            executors.insert(Arc::clone(&selected), sim_host(shared, mode));
            executors.select(SESSION, Some(ExecutorSelection::Executor(selected)));
        }
    }
    executors
}

fn build_composite(
    scenario: Scenario,
    shared: &Arc<SharedState>,
    phase: EpochPhase,
    mode: HostMode,
) -> CodeModeExecutors {
    if matches!(
        scenario,
        Scenario::CompositeDisconnectedFallback
            | Scenario::CompositeDisconnectedDefault
            | Scenario::CompositeDetachedIsolatedHand
            | Scenario::CompositeDetachedLoneDefault
    ) {
        return build_disconnected(scenario, shared, phase, mode);
    }
    let executors = CodeModeExecutors::new();
    let primary: Arc<str> = Arc::from(PRIMARY);
    let fallback: Arc<str> = Arc::from(FALLBACK);
    match scenario {
        Scenario::CompositeUnknownPrimary => {
            executors.insert(Arc::clone(&primary), sim_host(shared, mode));
            executors.insert(
                Arc::clone(&fallback),
                sim_host(
                    shared,
                    HostMode {
                        recovery: RecoveryMode::Unrecorded,
                        ..mode
                    },
                ),
            );
            executors.set_default(Some(primary));
            executors.set_fallback(Some(fallback));
        }
        Scenario::CompositeThirdExecutorUnsent | Scenario::CompositeRefusalWithUnrecordedRoutes => {
            let delegate_mode = HostMode {
                recovery: RecoveryMode::Unrecorded,
                ..mode
            };
            let primary_host = sim_host(shared, mode);
            let fallback_host = sim_host(shared, delegate_mode);
            let third_host = sim_host(shared, delegate_mode);
            executors.insert(Arc::clone(&primary), primary_host);
            executors.insert(Arc::clone(&fallback), fallback_host);
            executors.insert(Arc::from(THIRD), third_host);
            executors.set_default(Some(primary));
            executors.set_fallback(Some(fallback));
        }
        _ => {
            let host = sim_host(shared, mode);
            executors.insert(Arc::clone(&fallback), host);
            executors.set_fallback(Some(fallback));
            if phase == EpochPhase::Second {
                executors.insert(
                    Arc::clone(&primary),
                    sim_host(
                        shared,
                        HostMode {
                            recovery: RecoveryMode::Unrecorded,
                            ..mode
                        },
                    ),
                );
                executors.set_default(Some(primary));
            }
        }
    }
    executors
}

fn base_tools(shared: &Arc<SharedState>, facts: Option<&Arc<GateFacts>>) -> nanocode::ToolsBuilder {
    let mut builder = Tools::builder().without_defaults();
    for name in [PROBE, STALL] {
        builder = builder.tool(nanocode::FunctionTool::new(
            name,
            "Run a simulated cell probe",
            json!({"type": "object", "properties": {}}),
            Arc::new(ProbeHandler(Arc::clone(shared))),
        ));
    }
    match facts {
        Some(facts) => {
            let gate: Arc<dyn EffectGate> = facts.clone();
            builder.effect_gate(gate)
        }
        None => builder,
    }
}

fn build_tools(
    spec: &Spec,
    shared: &Arc<SharedState>,
    facts: Option<&Arc<GateFacts>>,
    phase: EpochPhase,
) -> Result<Tools, String> {
    let mode = match phase {
        EpochPhase::First => spec.scenario.first_mode(),
        EpochPhase::Second => spec.scenario.second_mode(),
    };
    let mut builder = base_tools(shared, facts);
    if matches!(
        spec.scenario,
        Scenario::McpImage | Scenario::RecoveredMcpImage
    ) {
        builder = builder.tool(
            nanocode::FunctionTool::new(
                MCP_DISPATCH_TOOL,
                "Dispatch the sample image tool",
                json!({"type": "object"}),
                Arc::new(ProbeHandler(Arc::clone(shared))),
            )
            .content_results(true),
        );
    }
    let builder = match spec.scenario {
        Scenario::CompositeUnknownPrimary
        | Scenario::CompositeFallbackReply
        | Scenario::CompositeDisconnectedFallback
        | Scenario::CompositeDisconnectedDefault
        | Scenario::CompositeThirdExecutorUnsent
        | Scenario::CompositeDetachedIsolatedHand
        | Scenario::CompositeDetachedLoneDefault
        | Scenario::CompositeRefusalWithUnrecordedRoutes => {
            let composite = build_composite(spec.scenario, shared, phase, mode);
            builder.code_mode_host(composite)
        }
        _ => builder.code_mode_host(sim_host(shared, mode)),
    };
    builder
        .build()
        .map_err(|error| format!("cell tools build: {error}"))
}

async fn build_runtime(
    spec: &Spec,
    media: &Media,
    shared: &Arc<SharedState>,
    phase: EpochPhase,
) -> Result<Nanocode, String> {
    let (store, facts) = media.open_with(spec.store, Arc::new(UnsentEffects)).await?;
    let tools = build_tools(spec, shared, facts.as_ref(), phase)?;
    let sender = CellSender {
        shared: Arc::clone(shared),
        call_id: spec.call_id,
        code: spec.code,
    };
    runtime(Arc::new(sender), store, facts, tools, false)
}

async fn run_first(spec: &Spec, media: &Media, shared: &Arc<SharedState>) -> Result<(), String> {
    let scenario = spec.scenario;
    let rt = build_runtime(spec, media, shared, EpochPhase::First).await?;
    let (agent, events) = rt
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("{scenario:?} spawn: {error}"))?;
    drop(events);
    agent
        .prompt(PromptRequest::new(PROMPT).request_id(spec.turn_id))
        .await
        .map_err(|error| format!("{scenario:?} admit first: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{scenario:?} first turn: {error}"))?;
    Ok(())
}

struct SecondEvents {
    saw_call: bool,
    tool_result: Option<(String, Value)>,
}

fn drain_events(events: &mut AgentEvents, call_id: &str) -> SecondEvents {
    let mut saw_call = false;
    let mut tool_result = None;
    while let Some(event) = events.try_recv() {
        let Ok(payload) = serde_json::from_str::<Value>(event.payload.get()) else {
            continue;
        };
        if event.kind == AgentEventKind::ToolCall
            && payload["call_id"].as_str() == Some(call_id)
            && payload["tool"].as_str() == Some("python")
        {
            saw_call = true;
        }
        if event.kind == AgentEventKind::ToolResult
            && payload["call_id"].as_str() == Some(call_id)
            && let Some(status) = payload["status"].as_str()
        {
            tool_result = Some((status.to_owned(), payload["result"].clone()));
        }
    }
    SecondEvents {
        saw_call,
        tool_result,
    }
}

async fn run_second(
    spec: &Spec,
    media: &Media,
    shared: &Arc<SharedState>,
) -> Result<SecondEvents, String> {
    let scenario = spec.scenario;
    let rt = build_runtime(spec, media, shared, EpochPhase::Second).await?;
    let (agent, mut events) = rt
        .open_session(SESSION)
        .await
        .map_err(|error| format!("{scenario:?} reopen: {error}"))?;
    let prompt = rt
        .durable_prompt(&agent, spec.turn_id)
        .await
        .map_err(|error| format!("{scenario:?} durable prompt: {error}"))?
        .ok_or_else(|| format!("{scenario:?} missing durable prompt"))?;
    let done = agent
        .prompt(PromptRequest::new(prompt.clone()).request_id(spec.turn_id))
        .await
        .map_err(|error| format!("{scenario:?} admit second: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{scenario:?} second turn: {error}"))?;
    if done.final_message != DONE {
        let actual = &done.final_message;
        return Err(format!(
            "{scenario:?} ended with {actual:?}, expected {DONE:?}"
        ));
    }
    let observed = drain_events(&mut events, spec.call_id);
    if spec.store == Store::GateLog {
        let before_models = shared.model_calls.load(Ordering::Acquire);
        let before_execs = shared.executes.load(Ordering::Acquire);
        let replayed = agent
            .prompt(PromptRequest::new(prompt).request_id(spec.turn_id))
            .await
            .map_err(|error| format!("{scenario:?} replay admit: {error}"))?
            .result()
            .await
            .map_err(|error| format!("{scenario:?} replay turn: {error}"))?;
        if replayed.final_message != DONE
            || shared.model_calls.load(Ordering::Acquire) != before_models
            || shared.executes.load(Ordering::Acquire) != before_execs
        {
            return Err(format!("{scenario:?} replay re-ran work"));
        }
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("{scenario:?} shutdown: {error}"))?;
    Ok(observed)
}

fn verify_unsent(
    spec: &Spec,
    shared: &SharedState,
    observed: &SecondEvents,
    expected_recovers: usize,
) -> Result<(), String> {
    let scenario = spec.scenario;
    let call_id = spec.call_id;
    let expected = format!("fresh: {call_id}/code-1 1");
    let nested_id = format!("{call_id}/code-1");
    let bodies = shared.bodies.get();
    let response = last_function_response(&bodies)
        .ok_or_else(|| format!("{scenario:?} sent no functionResponse"))?;
    let rendered = response["response"]["output"].as_str().unwrap_or_default();
    if response["id"].as_str() != Some(call_id) || rendered != expected {
        return Err(format!("{scenario:?} sent functionResponse {response}"));
    }
    let recovered_ids = shared.recovered_ids.get();
    if shared.recovers.load(Ordering::Acquire) != expected_recovers as u64
        || recovered_ids.len() != expected_recovers
        || !recovered_ids.iter().all(|id| id == call_id)
        || shared.executes.load(Ordering::Acquire) != 1
        || *shared.executed_ids.get() != [call_id]
        || shared.probe_runs.load(Ordering::Acquire) != 1
        || *shared.probe_ids.get() != [nested_id]
    {
        let recovers = shared.recovers.load(Ordering::Acquire);
        let executes = shared.executes.load(Ordering::Acquire);
        let probes = shared.probe_runs.load(Ordering::Acquire);
        let ids = shared.executed_ids.get();
        let probe_ids = shared.probe_ids.get();
        return Err(format!(
            "{scenario:?} counts: rec={recovers} exec={executes} {ids:?} p={probes} {probe_ids:?}"
        ));
    }
    let matches_result = observed
        .tool_result
        .as_ref()
        .is_some_and(|(status, result)| status == "completed" && result == rendered);
    if !observed.saw_call || !matches_result {
        let saw_call = observed.saw_call;
        let tool_result = &observed.tool_result;
        return Err(format!(
            "{scenario:?} events for {call_id}: call={saw_call} result={tool_result:?}"
        ));
    }
    Ok(())
}

fn verify_moved(
    spec: &Spec,
    shared: &SharedState,
    expected_recovers: usize,
    expected_execs: u64,
    expected_probes: u64,
) -> Result<(), String> {
    let scenario = spec.scenario;
    let call_id = spec.call_id;
    let bodies = shared.bodies.get();
    let response = last_function_response(&bodies)
        .ok_or_else(|| format!("{scenario:?} sent no functionResponse"))?;
    let error = response["response"]["error"].as_str().unwrap_or_default();
    if response["id"].as_str() != Some(call_id) || !error.contains(UNKNOWN_MARKER) {
        return Err(format!(
            "{scenario:?} expected unknown MOVED response for {call_id}, got {response}"
        ));
    }
    let recovers = shared.recovers.load(Ordering::Acquire);
    let recovered_ids = shared.recovered_ids.get();
    let executes = shared.executes.load(Ordering::Acquire);
    let probes = shared.probe_runs.load(Ordering::Acquire);
    if recovers != expected_recovers as u64
        || recovered_ids.len() != expected_recovers
        || !recovered_ids.iter().all(|id| id == call_id)
        || executes != expected_execs
        || probes != expected_probes
    {
        return Err(format!(
            "{scenario:?} fresh run on unknown: rec={recovers}/{expected_recovers} exec={executes} probes={probes}"
        ));
    }
    Ok(())
}

fn verify_recorded(
    spec: &Spec,
    shared: &SharedState,
    expected_payload: Option<&str>,
) -> Result<(), String> {
    let scenario = spec.scenario;
    let call_id = spec.call_id;
    let recovers = shared.recovers.load(Ordering::Acquire);
    let executes = shared.executes.load(Ordering::Acquire);
    let probes = shared.probe_runs.load(Ordering::Acquire);
    let expected = if scenario == Scenario::CompositeFallbackReply {
        2
    } else {
        1
    };
    if recovers != expected
        || *shared.recovered_ids.get() != vec![call_id; expected as usize]
        || executes != 1
        || probes != 1
    {
        return Err(format!(
            "{scenario:?} re-ran recorded cell: rec={recovers} exec={executes} probes={probes}"
        ));
    }
    let bodies = shared.bodies.get();
    let response = last_function_response(&bodies)
        .ok_or_else(|| format!("{scenario:?} sent no functionResponse"))?;
    match expected_payload {
        Some(expected) => {
            let rendered = response["response"]["output"].as_str().unwrap_or_default();
            if rendered != expected {
                return Err(format!(
                    "{scenario:?} expected recovered payload {expected:?}, got {response}"
                ));
            }
        }
        None => {
            let text = response.to_string();
            if text.contains("fresh:") {
                return Err(format!("{scenario:?} emitted fresh output {response}"));
            }
        }
    }
    Ok(())
}

fn verify_outcome(
    spec: &Spec,
    shared: &SharedState,
    observed: &SecondEvents,
) -> Result<(), String> {
    match spec.scenario {
        Scenario::McpImage | Scenario::RecoveredMcpImage => {
            verify_recorded(spec, shared, Some("(no output)"))?;
            let bodies = shared.bodies.get();
            let image = last_function_response(&bodies)
                .and_then(|response| response.pointer("/parts/0/inlineData"));
            if !image.is_some_and(|part| part["mimeType"] == "image/png" && part["data"] == MCP_PNG)
            {
                return Err(format!(
                    "{:?} lost the MCP image on the model request",
                    spec.scenario
                ));
            }
            let bytes = MCP_PNG.len();
            let expected = json!([
                {"type": "input_text", "text": "(no output)"},
                {
                    "type": "input_image", "detail": "auto", "encoded_bytes": bytes,
                    "image_url": format!("data:image/png;base64,[omitted base64: {bytes} bytes]"),
                },
            ]);
            if observed.saw_call != (spec.scenario == Scenario::McpImage)
                || !observed
                    .tool_result
                    .as_ref()
                    .is_some_and(|(status, result)| status == "completed" && *result == expected)
            {
                return Err(format!(
                    "{:?} outer Python event did not mask the MCP image",
                    spec.scenario
                ));
            }
            Ok(())
        }
        Scenario::UnsentExplicitKv | Scenario::UnsentExplicitGateLog => {
            verify_unsent(spec, shared, observed, 1)
        }
        Scenario::CompositeThirdExecutorUnsent => verify_moved(spec, shared, 3, 0, 0),
        Scenario::CompositeDetachedIsolatedHand => verify_moved(spec, shared, 2, 1, 1),
        Scenario::CompositeDetachedLoneDefault => verify_moved(spec, shared, 1, 1, 1),
        Scenario::CompositeRefusalWithUnrecordedRoutes => verify_unsent(spec, shared, observed, 3),
        Scenario::UnknownNone | Scenario::ErrorMessage | Scenario::ErrorRefused => {
            verify_moved(spec, shared, 1, 0, 0)
        }
        Scenario::CompositeUnknownPrimary => verify_moved(spec, shared, 2, 1, 1),
        Scenario::CompositeDisconnectedFallback | Scenario::CompositeDisconnectedDefault => {
            verify_moved(spec, shared, 1, 1, 1)
        }
        Scenario::RecordedNestedCall => verify_recorded(spec, shared, None),
        Scenario::RepliedBeforeCrash => verify_recorded(spec, shared, Some("replied: 1")),
        Scenario::CompositeFallbackReply => verify_recorded(spec, shared, Some("fallback: 1")),
    }
}

fn run_scenario(seed: u64, scenario: Scenario) -> Result<u64, String> {
    let spec = scenario.spec();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let shared = Arc::new(SharedState::default());
    if scenario == Scenario::RecordedNestedCall {
        shared.stall_once.store(true, Ordering::Release);
    }
    let first_label = format!("antigravity unsent_cell {scenario:?} 0");
    match epoch(
        seed,
        &clock,
        &first_label,
        run_first(&spec, &media, &shared),
    ) {
        (Ended::Crashed | Ended::Stuck, _) => {}
        (ended, result) => {
            return Err(format!(
                "{scenario:?} first epoch ended {ended:?} ({result:?}) instead of crashing"
            ));
        }
    }
    let (want_execs, want_probes) = scenario.first_epoch_counts();
    let first_execs = shared.executes.load(Ordering::Acquire);
    let first_probes = shared.probe_runs.load(Ordering::Acquire);
    if first_execs != want_execs || first_probes != want_probes {
        return Err(format!(
            "{scenario:?} e0: exec={first_execs}/{want_execs} p={first_probes}/{want_probes}"
        ));
    }
    let second_label = format!("antigravity unsent_cell {scenario:?} 1");
    let observed = match epoch(
        seed,
        &clock,
        &second_label,
        run_second(&spec, &media, &shared),
    ) {
        (Ended::Finished, Some(Ok(observed))) => observed,
        (Ended::Finished, Some(Err(error))) => return Err(error),
        (ended, _) => return Err(format!("{scenario:?} second epoch ended {ended:?}")),
    };
    verify_outcome(&spec, &shared, &observed)?;
    Ok(shared.model_calls.load(Ordering::Acquire))
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let mut calls = 0;
    let mut wrong = Vec::new();
    for (index, scenario) in Scenario::ALL.into_iter().enumerate() {
        let derived = fnv(seed, &(index as u64).to_le_bytes());
        match run_scenario(derived, scenario) {
            Ok(count) => calls += count,
            Err(error) => wrong.push(error),
        }
    }
    (calls, wrong)
}
