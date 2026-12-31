use std::{
    cell::RefCell,
    collections::BTreeMap,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, DurableAgentExt, PromptRequest,
    codex::{Model, OpenAiAuth, transport::ResponsesTransport},
    durability::DurableSession,
};
use nanocode_agent::configuration::{
    HostServices, NativeDefaults, RuntimeBackend, RuntimeDefaults,
};
use nanocode_agent_core::{AgentHandle, BackendId, SpawnOptions, backend::BackendFuture};
use nanocode_backend_codex::durability::CodexExtract;
use nanocode_durability_core::{FactLogs, Outcome};
use nanocode_gatelog::{AtRisk, Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, Tools as GateTools, Window};
use nanocode_subagents::facts;
use nanocode_sync::Atom;
use nanocode_tool_host::effects::EffectClass;
use nanocode_tool_host::embedded::HostFuture;
use serde_json::{Value, json};

use super::{Invariant, Run, workload::Workload};
use crate::{
    executor::{Clock, Ended, Executor, Task},
    rng::Rng,
};

pub const COVERAGE: &[&str] = &[
    "codex_children_crash_between_turns",
    "codex_children_crash_in_model_call",
    "codex_children_reopened_with_history",
    "codex_children_tool_rounds",
    "codex_children_batch",
    "codex_children_reopened_other_model",
    "codex_children_fork",
    "codex_children_deferred_parent",
    "codex_children_recorded",
    "codex_children_fork_refused",
    "codex_children_fork_cold",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutation {
    ChildInMemory,
    PromptTwice,
    BatchInMemory,
    ModelUnrestored,
    TextUnrestored,
    ForkInMemory,
    ForkSeedSkipped,
    DeferredInMemory,
    ForkOverHistory,
    ChildUnrecorded,
}

pub const ALL: [Mutation; 10] = [
    Mutation::ChildInMemory,
    Mutation::PromptTwice,
    Mutation::BatchInMemory,
    Mutation::ModelUnrestored,
    Mutation::TextUnrestored,
    Mutation::ForkInMemory,
    Mutation::ForkSeedSkipped,
    Mutation::DeferredInMemory,
    Mutation::ForkOverHistory,
    Mutation::ChildUnrecorded,
];

impl Mutation {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ForkOverHistory => "codex_children_fork_over_history",
            Self::ChildUnrecorded => "codex_children_unrecorded",
            Self::ChildInMemory => "codex_children_in_memory",
            Self::PromptTwice => "codex_children_prompt_twice",
            Self::BatchInMemory => "codex_children_batch_in_memory",
            Self::ModelUnrestored => "codex_children_model_unrestored",
            Self::TextUnrestored => "codex_children_text_unrestored",
            Self::ForkInMemory => "codex_children_fork_in_memory",
            Self::ForkSeedSkipped => "codex_children_fork_seed_skipped",
            Self::DeferredInMemory => "codex_children_deferred_in_memory",
        }
    }

    pub const fn target(self) -> Invariant {
        match self {
            Self::ForkOverHistory | Self::ChildUnrecorded | Self::ForkSeedSkipped => Invariant::D1,
            Self::ChildInMemory => Invariant::D5,
            Self::PromptTwice => Invariant::D2,
            Self::BatchInMemory => Invariant::D1,
            Self::ModelUnrestored | Self::TextUnrestored => Invariant::D5,
            Self::ForkInMemory | Self::DeferredInMemory => Invariant::D1,
        }
    }

    const fn codex(self) -> nanocode_backend_codex::sim::Mutation {
        match self {
            Self::ChildInMemory => nanocode_backend_codex::sim::Mutation::FactsChildInMemory,
            Self::PromptTwice => nanocode_backend_codex::sim::Mutation::HistoryDiffedStale,
            Self::BatchInMemory => nanocode_backend_codex::sim::Mutation::FactsBatchInMemory,
            Self::ModelUnrestored => nanocode_backend_codex::sim::Mutation::FactsModelUnrestored,
            Self::TextUnrestored => nanocode_backend_codex::sim::Mutation::FactsTextUnrestored,
            Self::ForkInMemory => nanocode_backend_codex::sim::Mutation::FactsForkInMemory,
            Self::ForkSeedSkipped => nanocode_backend_codex::sim::Mutation::FactsForkSeedSkipped,
            Self::DeferredInMemory => {
                nanocode_backend_codex::sim::Mutation::FactsDeferredChildInMemory
            }
            Self::ForkOverHistory => nanocode_backend_codex::sim::Mutation::FactsForkOverHistory,
            Self::ChildUnrecorded => nanocode_backend_codex::sim::Mutation::FactsChildUnrecorded,
        }
    }
}

const SCOPE: &str = "write-set-codex-children";
const REOPENED: &str = "write-set-codex-children-reopened";
const RESTARTED: &str = "write-set-codex-children-restarted";
const ROOT: &str = "0190f5a2-7c1e-7000-8000-0000005c0de1";
const SPAWN_CALL: &str = "call_spawn_codex_child";
const BASE_URL: &str = "http://model.sim/v1";
const TOOL: &str = "act";
const MARK: &str = "CHILDTURN ";
const PARENT_PROMPT: &str = "PARENTTURN";
const PARENT_TURN: &str = "codex-parent-turn";
const ARMS: u64 = 3;
const MODEL_RULES: [(Model, &str); 2] = [(Model::Luna, "Luna rules."), (Model::Sol, "Sol rules.")];
const NOTICE: &str = "Runner mounts currently available: /sim-runner (mode: Alongside, tools: 1).";
const TURNS: (u64, u64) = (2, 4);
const ROUNDS: u64 = 3;
const SEEN_TURNS: u64 = 2;
const EPOCH_LIMIT: Duration = Duration::from_secs(600);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Spawn,
    Batch,
    Fork,
}

struct Shared {
    rounds: Vec<u64>,
    arm: Arm,
    deferred: bool,
    reopened_model: Option<Model>,
    spawned: Atom<Option<String>>,
    reforked: Atom<Option<Result<(), String>>>,
    bodies: Atom<Vec<String>>,
    runs: Atom<BTreeMap<(u64, u64), u64>>,
    unclosed: AtomicU64,
}

fn prompt(turn: u64) -> String {
    format!("{MARK}{turn}")
}

fn request_id(turn: u64) -> String {
    format!("codex-child-turn-{turn}")
}

fn done(turn: u64) -> String {
    format!("done {turn}")
}

fn position(body: &Value) -> Option<(u64, u64)> {
    let input = body["input"].as_array()?;
    let (at, turn) = input.iter().enumerate().rev().find_map(|(at, item)| {
        (item["role"] == "user")
            .then(|| item["content"].as_array())
            .flatten()?
            .iter()
            .find_map(|part| part["text"].as_str()?.strip_prefix(MARK)?.parse().ok())
            .map(|turn| (at, turn))
    })?;
    let answered = input[at..]
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .count() as u64;
    Some((turn, answered))
}

struct Wire {
    shared: Arc<Shared>,
    hold: Option<usize>,
}

impl nanocode::http::Layer for Wire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            drop(request);
            let text = String::from_utf8_lossy(&body).into_owned();
            let parsed: Value = serde_json::from_str(&text).unwrap_or_default();
            let mut sent = 0;
            self.shared.bodies.update(|bodies| {
                sent = bodies.len();
                bodies.push(text.clone());
            });
            if self.hold == Some(sent) {
                return std::future::pending().await;
            }
            let (turn, answered) = position(&parsed).unwrap_or((u64::MAX, 0));
            let wanted = self
                .shared
                .rounds
                .get(usize::try_from(turn).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
            let item = if answered < wanted {
                json!({
                    "type": "function_call",
                    "id": format!("fc_{turn}_{answered}"),
                    "call_id": format!("call_{turn}_{answered}"),
                    "name": TOOL,
                    "arguments": json!({"turn": turn, "round": answered}).to_string(),
                })
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_{turn}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": done(turn)}],
                })
            };
            let id = format!("resp_{turn}_{answered}");
            let events = [
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ];
            let sse: String = events
                .iter()
                .map(|event| {
                    format!(
                        "event: {}\ndata: {event}\n\n",
                        event["type"].as_str().unwrap_or_default()
                    )
                })
                .collect();
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                crate::steercarry::event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct Act(Arc<Shared>);

impl nanocode::FunctionHandler for Act {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let field = |key: &str| input.get(key).and_then(Value::as_u64).unwrap_or(u64::MAX);
            let key = (field("turn"), field("round"));
            self.0
                .runs
                .update(|runs| *runs.entry(key).or_default() += 1);
            Ok(Value::String(format!("ran {}.{}", key.0, key.1)))
        })
    }
}

struct External;

impl GateTools for External {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }
}

fn config(memory: Arc<MemoryGates>) -> GateConfig {
    GateConfig {
        store: memory,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(CodexExtract::new(false, vec![TOOL.to_owned()])),
        tools: Arc::new(External),
        workspace: None,
    }
}

fn catalog(shared: &Arc<Shared>) -> Result<nanocode::Tools, nanocode_tool_host::ToolsBuildError> {
    nanocode::Tools::builder()
        .without_defaults()
        .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Record one step of the child's work",
            json!({"type": "object", "properties": {"turn": {"type": "integer"}, "round": {"type": "integer"}}}),
            Arc::new(Act(Arc::clone(shared))),
        ))
        .build()
}

#[derive(Clone)]
pub(super) struct Announcing(nanocode::Defaults);

pub(super) struct Announced(Arc<<nanocode::Defaults as RuntimeDefaults>::Host>);

impl RuntimeDefaults for Announcing {
    type Codex = <nanocode::Defaults as RuntimeDefaults>::Codex;
    type Claude = <nanocode::Defaults as RuntimeDefaults>::Claude;
    type Host = Announced;
    const BUILTIN_CODEC: bool = <nanocode::Defaults as RuntimeDefaults>::BUILTIN_CODEC;
    const SUBAGENTS: bool = <nanocode::Defaults as RuntimeDefaults>::SUBAGENTS;

    fn preferred_backend(existing: &[BackendId]) -> Option<BackendId> {
        nanocode::Defaults::preferred_backend(existing)
    }

    fn default_backends(&self, existing: &[BackendId]) -> Vec<Arc<dyn RuntimeBackend>> {
        self.0.default_backends(existing)
    }

    fn default_store(&self) -> nanocode_durability::Result<nanocode::durability::SessionStore> {
        self.0.default_store()
    }

    fn new(context: Arc<nanocode_process_contracts::SessionContext>) -> Self {
        let mut inner = nanocode::Defaults::new(context);
        inner.without_runners();
        Self(inner)
    }

    fn build(self) -> nanocode_agent_core::Result<Arc<Announced>> {
        Ok(Arc::new(Announced(self.0.build()?)))
    }

    fn disable_machine_tools(&mut self) {
        self.0.disable_machine_tools();
    }
}

impl HostServices for Announced {
    fn session_context(&self) -> Arc<nanocode_process_contracts::SessionContext> {
        self.0.session_context()
    }

    fn activate(&self) {
        self.0.activate();
    }

    fn shared_tools(
        &self,
        remote: bool,
    ) -> BackendFuture<nanocode_agent_core::Result<Vec<Arc<dyn nanocode::tools::Tool>>>> {
        self.0.shared_tools(remote)
    }

    fn direct_code_tools(&self) -> Arc<[String]> {
        self.0.direct_code_tools()
    }

    fn prepare_tools(
        &self,
        handle: &AgentHandle,
        tools: nanocode::Tools,
        store: Option<nanocode::durability::SharedStore>,
    ) -> Result<nanocode::Tools, nanocode_tool_host::ToolsBuildError> {
        self.0.prepare_tools(handle, tools, store)
    }

    fn process_executors(&self) -> Arc<dyn nanocode_process_contracts::ProcessExecutors> {
        self.0.process_executors()
    }

    fn runner_routing(&self) -> Option<nanocode_tool_host::attachment::RunnerRouting> {
        self.0.runner_routing()
    }

    fn process_routes(
        &self,
        store: nanocode::durability::SharedStore,
    ) -> Arc<dyn nanocode_tool_host::attachment::ProcessRouteStore> {
        self.0.process_routes(store)
    }

    fn register<'a>(
        &'a self,
        agent: &'a Agent,
        initial: bool,
    ) -> HostFuture<'a, nanocode_agent_core::Result<()>> {
        self.0.register(agent, initial)
    }

    fn unregister(&self, session_id: &str) {
        self.0.unregister(session_id);
    }

    fn initial_notice(&self, _session_id: &str, parent_session_id: Option<&str>) -> Option<String> {
        parent_session_id.is_none().then(|| NOTICE.to_owned())
    }

    fn initial_notice_committed(&self, _agent: &Agent, _text: String) {}

    fn unavailable(&self) -> Option<String> {
        self.0.unavailable()
    }

    fn close(&self) {
        self.0.close();
    }

    fn shutdown(&self) -> BackendFuture<nanocode_agent_core::Result<()>> {
        self.0.shutdown()
    }
}

fn runtime(
    gates: &Arc<GateFacts>,
    shared: &Arc<Shared>,
    openai: nanocode::OpenAi,
    gated: bool,
) -> Result<nanocode_agent::Runtime<Announcing>, String> {
    let sessions = nanocode::session_store(GateStateStore::new(Arc::clone(gates)))
        .map_err(|error| format!("session store: {error}"))?;
    let mut builder = nanocode_agent::Runtime::<Announcing>::builder(crate::context())
        .tools(catalog(shared).map_err(|error| format!("tools: {error}"))?)
        .workspace(std::env::temp_dir())
        .durability(sessions)
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true));
    for (model, rules) in MODEL_RULES {
        builder = builder.model_instructions(nanocode::ModelSelection::Codex(model), rules);
    }
    let builder = if gated {
        builder
            .gate_turns(Arc::clone(gates))
            .acknowledge_started_turns()
    } else {
        builder
    };
    builder
        .build()
        .map_err(|error| format!("runtime build: {error}"))
}

async fn root(runtime: &nanocode_agent::Runtime<Announcing>) -> Result<Agent, String> {
    let (parent, events) = runtime
        .spawn()
        .session_id(ROOT)
        .backend::<nanocode::Codex>()
        .model(Model::Luna)
        .build()
        .await
        .map_err(|error| format!("deferred facts-only parent: {error}"))?;
    drop(events);
    Ok(parent)
}

fn client(shared: &Arc<Shared>, hold: Option<usize>) -> Result<nanocode::OpenAi, String> {
    nanocode::OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(ResponsesTransport::Https)
        .http_layer(Wire {
            shared: Arc::clone(shared),
            hold,
        })
        .model(Model::Luna)
        .store(false)
        .build()
        .map_err(|error| format!("openai client: {error}"))
}

async fn child(
    memory: Arc<MemoryGates>,
    shared: Arc<Shared>,
    hold: Option<usize>,
    turns: std::ops::Range<u64>,
    prompted: Option<u64>,
    reopened: bool,
) -> Result<(), String> {
    let mut config = config(memory);
    let parent_extract = Arc::clone(&config.extract);
    if shared.deferred {
        config.extract = Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new()));
    }
    let gates = Arc::new(GateFacts::new(config));
    let openai = client(&shared, hold)?;
    let host = Arc::new(nanocode_sync::Slot::default());
    let (_runtime, parent) = match shared.deferred {
        true => {
            gates
                .bind(ROOT, &parent_extract)
                .map_err(|error| format!("bind the Codex parent after Claude startup: {error}"))?;
            let runtime = runtime(&gates, &shared, openai, false)?;
            let parent = root(&runtime).await?;
            (Some(runtime), parent)
        }
        false => {
            let state = DurableSession::open(GateStateStore::new(Arc::clone(&gates)), ROOT)
                .await
                .map_err(|error| format!("open the parent session: {error}"))?;
            let kept = Arc::clone(&host);
            let tooled = Arc::clone(&shared);
            let mut parent = nanocode_backend_codex::CodexBuilder::new(openai, crate::context());
            for (model, rules) in MODEL_RULES {
                parent = parent.model_instructions(model, rules);
            }
            let parent = parent
                .tools_factory(move |handle| {
                    if handle.session_id() == ROOT {
                        kept.put(handle.clone());
                    }
                    catalog(&tooled)
                })
                .workspace(std::env::temp_dir())
                .durability(state)
                .await
                .map_err(|error| format!("facts-only parent: {error}"))?
                .build()
                .map_err(|error| format!("build the parent: {error}"))?;
            (None, parent.0)
        }
    };
    let (child, _): (Agent, _) = match (shared.arm, reopened) {
        (Arm::Fork, false) => {
            let log = gates.scoped(ROOT, false);
            let request = PromptRequest::new(PARENT_PROMPT).request_id(PARENT_TURN);
            let value = serde_json::value::to_raw_value(&request.prompt)
                .map_err(|error| format!("parent turn prompt: {error}"))?;
            let prompted = facts::prompted(PARENT_TURN, value)
                .map_err(|error| format!("parent turn prompt: {error}"))?;
            let after = facts::append(&*log, 0, facts::stored(prompted))
                .await
                .map_err(|error| format!("parent turn prompt: {error}"))?;
            parent
                .prompt(request)
                .await
                .map_err(|error| format!("parent turn: {error}"))?
                .result()
                .await
                .map_err(|error| format!("parent turn result: {error}"))?;
            let closed = facts::finished(PARENT_TURN, after, Outcome::Completed)
                .map_err(|error| format!("parent turn close: {error}"))?;
            if facts::append(&*log, after, closed).await.is_err() {
                shared.unclosed.fetch_add(1, Ordering::AcqRel);
            }
            let child = parent
                .fork(nanocode::ForkRequest::latest())
                .await
                .map_err(|error| format!("fork the facts-only parent: {error}"))?;
            let id = child.0.session_id().to_owned();
            shared.spawned.update(|spawned| *spawned = Some(id.clone()));
            child
        }
        (Arm::Batch, false) => {
            let handle = host
                .take()
                .ok_or("the facts-only parent built no tools for its own session")?;
            let mut spawned = handle
                .spawn_many(1)
                .await
                .map_err(|error| format!("spawn the batch child: {error}"))?;
            let child = spawned.pop().ok_or("a batch of one spawned no child")?;
            let id = child.0.session_id().to_owned();
            shared.spawned.update(|spawned| *spawned = Some(id.clone()));
            child
        }
        _ => {
            let session = shared
                .spawned
                .read(Clone::clone)
                .unwrap_or_else(|| facts::child_state(ROOT, SPAWN_CALL));
            let options = SpawnOptions::new().session_id(session);
            let options = match shared.reopened_model.filter(|_| reopened) {
                Some(model) => options.model(model),
                None => options,
            };
            parent
                .spawn_with(options)
                .await
                .map_err(|error| format!("spawn the child: {error}"))?
        }
    };
    let session = child.session_id().to_owned();
    let log = gates.scoped(&session, false);
    let mut after = 0;
    for turn in turns {
        let id = request_id(turn);
        let request = PromptRequest::new(prompt(turn)).request_id(id.clone());
        if prompted != Some(turn) {
            let value = serde_json::value::to_raw_value(&request.prompt)
                .map_err(|error| format!("child turn {turn} prompt: {error}"))?;
            let prompted = facts::prompted(&id, value)
                .map_err(|error| format!("child turn {turn} prompt: {error}"))?;
            after = facts::append(&*log, after, facts::stored(prompted))
                .await
                .map_err(|error| format!("child turn {turn} prompt: {error}"))?;
        }
        let answer = child
            .prompt(request)
            .await
            .map_err(|error| format!("child turn {turn}: {error}"))?
            .result()
            .await
            .map_err(|error| format!("child turn {turn} result: {error}"))?
            .final_message()
            .to_owned();
        if answer != done(turn) {
            return Err(format!("child turn {turn} answered {answer:?}"));
        }
        let closed = facts::finished(&id, after, Outcome::Completed)
            .map_err(|error| format!("child turn {turn} close: {error}"))?;
        match facts::append(&*log, after, closed).await {
            Ok(seq) => after = seq,
            Err(_) => {
                shared.unclosed.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    if reopened && shared.arm == Arm::Fork {
        let request = nanocode::ForkRequest::latest().session_id(session);
        let reforked = parent.fork(request).await;
        let reforked = reforked.map(drop).map_err(|error| error.to_string());
        shared.reforked.set(Some(reforked));
    }
    Ok(())
}

pub(super) fn epoch(
    seed: u64,
    clock: &Arc<Clock>,
    scope: &str,
    work: impl Future<Output = Result<(), String>>,
) -> (Ended, Option<Result<(), String>>) {
    epoch_with_limit(seed, clock, scope, EPOCH_LIMIT, work)
}

fn crash_in_model_call(
    seed: u64,
    clock: &Arc<Clock>,
    work: impl Future<Output = Result<(), String>>,
) -> (Ended, Option<Result<(), String>>) {
    let deadline = nanocode_backend_codex::client::__private::model_progress_deadline_for_sim();
    epoch_with_limit(seed, clock, SCOPE, (deadline / 2).min(EPOCH_LIMIT), work)
}

fn epoch_with_limit(
    seed: u64,
    clock: &Arc<Clock>,
    scope: &str,
    limit: Duration,
    work: impl Future<Output = Result<(), String>>,
) -> (Ended, Option<Result<(), String>>) {
    crate::host::entered(seed, clock, || {
        let result = RefCell::new(None);
        let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, scope));
        let task: Task<'_> = Box::pin(async {
            result.replace(Some(work.await));
        });
        let limit = u64::try_from(limit.as_nanos()).expect("the deadline fits in u64");
        let ended = executor.run(vec![task], Some(clock.now_ns() + limit));
        while !crate::host::spawned().is_empty() {}
        (ended, result.into_inner())
    })
}

pub(super) fn finished(
    what: &str,
    outcome: (Ended, Option<Result<(), String>>),
) -> Result<(), String> {
    match outcome {
        (Ended::Finished, Some(Ok(()))) => Ok(()),
        (ended, Some(Err(error))) => Err(format!("{what} ended {ended:?}: {error}")),
        (ended, other) => Err(format!("{what} ended {ended:?} with {other:?}")),
    }
}

pub(super) fn first_difference(left: &str, right: &str) -> usize {
    left.bytes()
        .zip(right.bytes())
        .take_while(|(left, right)| left == right)
        .count()
}

pub(super) fn around(text: &str, at: usize) -> String {
    String::from_utf8_lossy(&text.as_bytes()[at.saturating_sub(160)..(at + 160).min(text.len())])
        .into_owned()
}

fn prompt_ids(bodies: &[String]) -> BTreeMap<u64, String> {
    let mut ids = BTreeMap::new();
    for body in bodies {
        let Ok(body) = serde_json::from_str::<Value>(body) else {
            continue;
        };
        for item in body["input"].as_array().into_iter().flatten() {
            let turn = (item["role"] == "user")
                .then(|| item["content"].as_array())
                .flatten()
                .and_then(|content| {
                    content.iter().find_map(|part| {
                        part["text"]
                            .as_str()?
                            .strip_prefix(MARK)?
                            .parse::<u64>()
                            .ok()
                    })
                });
            if let (Some(turn), Some(id)) = (turn, item["id"].as_str()) {
                ids.entry(turn).or_insert_with(|| id.to_owned());
            }
        }
    }
    ids
}

fn shared(rounds: &[u64], arm: Arm, deferred: bool, reopened_model: Option<Model>) -> Arc<Shared> {
    Arc::new(Shared {
        rounds: rounds.to_vec(),
        arm,
        deferred,
        reopened_model,
        spawned: Atom::default(),
        reforked: Atom::default(),
        bodies: Atom::default(),
        runs: Atom::default(),
        unclosed: AtomicU64::new(0),
    })
}

fn starts(bodies: &[String]) -> Vec<usize> {
    let mut seen = None;
    bodies
        .iter()
        .enumerate()
        .filter_map(|(at, body)| {
            let turn = serde_json::from_str::<Value>(body)
                .ok()
                .and_then(|body| position(&body))
                .map(|(turn, _)| turn);
            (turn != seen).then(|| {
                seen = turn;
                at
            })
        })
        .collect()
}

fn judge_refork(run: &mut Run, arm: Arm, live: &Shared) {
    if arm != Arm::Fork {
        return;
    }
    run.checked(Invariant::D1);
    match live.reforked.read(Clone::clone) {
        Some(Err(error)) if error.contains("already holds history") => {
            run.cover("codex_children_fork_refused");
        }
        other => run.fail(
            Invariant::D1,
            format!(
                "codex_children_fork_refused: a fork onto the reopened fork's id, which holds history, answered {other:?}"
            ),
        ),
    }
}

async fn start_cold_fork(
    memory: Arc<MemoryGates>,
    shared: Arc<Shared>,
    interrupted: bool,
) -> Result<(), String> {
    let gates = Arc::new(GateFacts::new(config(memory)));
    let runtime = runtime(
        &gates,
        &shared,
        client(&shared, interrupted.then_some(1))?,
        true,
    )?;
    let parent = root(&runtime).await?;
    parent
        .prompt(PromptRequest::new(PARENT_PROMPT).request_id(PARENT_TURN))
        .await
        .map_err(|error| error.to_string())?
        .result()
        .await
        .map_err(|error| error.to_string())?;
    let (fork, _) = parent
        .fork(nanocode::ForkRequest::latest())
        .await
        .map_err(|error| format!("create a cold fork: {error}"))?;
    shared.spawned.set(Some(fork.session_id().to_owned()));
    if interrupted {
        prompt_cold_fork(&fork).await?;
    }
    Ok(())
}

async fn prompt_cold_fork(fork: &Agent) -> Result<(), String> {
    fork.prompt(PromptRequest::new(prompt(0)).request_id(request_id(0)))
        .await
        .map_err(|error| error.to_string())?
        .result()
        .await
        .map_err(|error| error.to_string())?;
    Ok(())
}

async fn open_cold_fork(memory: Arc<MemoryGates>, shared: Arc<Shared>) -> Result<(), String> {
    let gates = Arc::new(GateFacts::new(config(memory)));
    let runtime = runtime(&gates, &shared, client(&shared, None)?, true)?;
    let id = shared
        .spawned
        .read(Clone::clone)
        .ok_or("the cold fork has no ID")?;
    let (fork, _) = runtime
        .open_session(&id)
        .await
        .map_err(|error| error.to_string())?;
    prompt_cold_fork(&fork).await
}

fn has_fork_history(body: &str) -> bool {
    let parsed: Value = serde_json::from_str(body).unwrap_or_default();
    parsed["input"].as_array().is_some_and(|input| {
        [("user", PARENT_PROMPT), ("assistant", &done(u64::MAX))]
            .into_iter()
            .all(|(role, text)| {
                input.iter().any(|item| {
                    item["role"] == role
                        && item["content"]
                            .as_array()
                            .is_some_and(|content| content.iter().any(|part| part["text"] == text))
                })
            })
    })
}

fn judge_cold_fork(run: &mut Run, rounds: &[u64]) -> Result<(), String> {
    let clock = Clock::new();
    for interrupted in [false, true] {
        let memory = Arc::new(MemoryGates::new());
        let shared = shared(rounds, Arm::Fork, false, None);
        let work = start_cold_fork(Arc::clone(&memory), Arc::clone(&shared), interrupted);
        let start = if interrupted {
            crash_in_model_call(run.seed, &clock, work)
        } else {
            epoch(run.seed, &clock, SCOPE, work)
        };
        let requests = shared.bodies.read(Vec::len);
        if interrupted {
            if !matches!(start, (Ended::Crashed | Ended::Stuck, None)) || requests != 2 {
                return Err(format!(
                    "the fork did not stop in its first model request: {start:?}"
                ));
            }
        } else {
            finished("the fork before its first turn", start)?;
        }
        let work = open_cold_fork(memory, Arc::clone(&shared));
        let reopened = finished(
            "reopen the cold fork",
            epoch(run.seed, &clock, RESTARTED, work),
        );
        let inherited = shared.bodies.read(|bodies| {
            bodies
                .get(requests)
                .is_some_and(|body| has_fork_history(body))
        });
        run.checked(Invariant::D1);
        if let Err(error) = reopened {
            run.fail(
                Invariant::D1,
                format!("cold fork (interrupted: {interrupted}): {error}"),
            );
        } else if !inherited {
            run.fail(
                Invariant::D1,
                format!("cold fork lost its inherited history (interrupted: {interrupted})"),
            );
        } else {
            run.cover("codex_children_fork_cold");
        }
    }
    Ok(())
}

fn scenario(run: &mut Run) -> Result<(), String> {
    let seed = run.seed;
    let turns = run.rng.range(TURNS.0, TURNS.1);
    let rounds: Vec<u64> = (0..turns).map(|_| run.rng.below(ROUNDS)).collect();
    if rounds.iter().any(|&rounds| rounds > 0) {
        run.cover("codex_children_tool_rounds");
    }
    let arm = match run.rng.below(ARMS) {
        0 => Arm::Batch,
        1 => Arm::Fork,
        _ => Arm::Spawn,
    };
    match arm {
        Arm::Batch => run.cover("codex_children_batch"),
        Arm::Fork => run.cover("codex_children_fork"),
        Arm::Spawn => {}
    }
    let deferred = arm != Arm::Batch && run.rng.below(2) == 0;
    if deferred {
        run.cover("codex_children_deferred_parent");
    }
    let reopened_model = (run.rng.below(2) == 0).then_some(Model::Sol);
    if reopened_model.is_some() {
        run.cover("codex_children_reopened_other_model");
    }
    let clock = Clock::new();
    if arm == Arm::Fork {
        judge_cold_fork(run, &rounds)?;
    }
    let reference = shared(&rounds, arm, deferred, reopened_model);
    let unbroken = Arc::new(MemoryGates::new());
    finished(
        "the never-crashed child",
        epoch(
            seed,
            &clock,
            SCOPE,
            child(
                Arc::clone(&unbroken),
                Arc::clone(&reference),
                None,
                0..turns,
                None,
                false,
            ),
        ),
    )?;
    if arm != Arm::Fork {
        let meter = unbroken.meter();
        run.count("codex_children_turns", turns);
        run.count("codex_children_gate_bytes", meter.gate_bytes);
        run.count("codex_children_chunk_bytes", meter.chunk_bytes);
        run.count("codex_children_reference_appends", meter.appends);
    }
    let expected = reference.bodies.read(Clone::clone);
    let first_turns = starts(&expected);
    if first_turns.len() as u64 != turns {
        return Err(format!(
            "the never-crashed child sent {} turns of requests, not {turns}",
            first_turns.len()
        ));
    }
    let crashed = run.rng.range(1, turns - 1);
    let in_call = run.rng.below(2) == 0;
    let memory = Arc::new(MemoryGates::new());
    let live = shared(&rounds, arm, deferred, reopened_model);
    let (resumed_from, kept) = if in_call {
        run.cover("codex_children_crash_in_model_call");
        let held = first_turns[usize::try_from(crashed).expect("a turn index fits in usize")];
        let first = crash_in_model_call(
            seed,
            &clock,
            child(
                Arc::clone(&memory),
                Arc::clone(&live),
                Some(held),
                0..turns,
                None,
                false,
            ),
        );
        if !matches!(first, (Ended::Crashed | Ended::Stuck, None)) {
            return Err(format!(
                "the child never crashed in its model call {held}: {:?}",
                first.0
            ));
        }
        (held, held + 1)
    } else {
        run.cover("codex_children_crash_between_turns");
        finished(
            "the child before its crash",
            epoch(
                seed,
                &clock,
                SCOPE,
                child(
                    Arc::clone(&memory),
                    Arc::clone(&live),
                    None,
                    0..crashed,
                    None,
                    false,
                ),
            ),
        )?;
        let sent = live.bodies.read(Vec::len);
        (sent, sent)
    };
    let before = live.bodies.read(Clone::clone);
    if before.len() != kept || before[..] != expected[..kept] {
        return Err(format!(
            "the child sent {} requests before its crash where the never-crashed child sent {kept}",
            before.len()
        ));
    }
    finished(
        "the reopened child",
        epoch(
            seed,
            &clock,
            REOPENED,
            child(
                Arc::clone(&memory),
                Arc::clone(&live),
                None,
                crashed..turns,
                in_call.then_some(crashed),
                true,
            ),
        ),
    )?;
    let bodies = live.bodies.read(Clone::clone);
    let wanted = &expected[resumed_from..];
    let minted = prompt_ids(&bodies[kept..]);
    let named = prompt_ids(wanted);
    let fresh: Vec<(String, String)> = (crashed..turns)
        .filter_map(|turn| {
            let item = |id: &String| {
                format!(
                    r#""id":"{id}","role":"user","content":[{{"type":"input_text","text":"{}""#,
                    prompt(turn)
                )
            };
            Some((item(minted.get(&turn)?), item(named.get(&turn)?)))
        })
        .collect();
    run.count("codex_children_fresh_ids", fresh.len() as u64);
    let resumed: Vec<String> = bodies[kept..]
        .iter()
        .map(|body| {
            fresh.iter().fold(body.clone(), |body, (minted, named)| {
                body.replace(minted, named)
            })
        })
        .collect();
    run.checked(Invariant::D5);
    if let Some((at, (sent, wanted))) = resumed
        .iter()
        .zip(wanted)
        .enumerate()
        .find(|(_, (sent, wanted))| sent != wanted)
    {
        let byte = first_difference(sent, wanted);
        run.fail(
            Invariant::D5,
            format!(
                "codex_children_resume_render: request {at} of the child reopened before turn {crashed} differs from the never-crashed child at byte {byte}: sent ...{}... wanted ...{}...",
                around(sent, byte),
                around(wanted, byte)
            ),
        );
    } else if resumed.len() != wanted.len() {
        run.fail(
            Invariant::D5,
            format!(
                "codex_children_resume_render: the child reopened before turn {crashed} sent {} requests where the never-crashed child sent {}",
                resumed.len(),
                wanted.len()
            ),
        );
    } else {
        run.cover("codex_children_reopened_with_history");
    }
    for (what, sent) in [("never-crashed", &expected), ("reopened", &bodies)] {
        let Some(last) = sent.last() else {
            continue;
        };
        for turn in 0..turns {
            run.checked(Invariant::D2);
            let held = last
                .matches(&format!(r#""text":"{}""#, prompt(turn)))
                .count();
            if held != 1 {
                run.fail(
                    Invariant::D2,
                    format!(
                        "codex_children_prompt_once: the {what} child's last request holds turn {turn}'s prompt {held} times"
                    ),
                );
            }
        }
    }
    run.checked(Invariant::D1);
    let unclosed =
        reference.unclosed.load(Ordering::Acquire) + live.unclosed.load(Ordering::Acquire);
    if unclosed > 0 {
        run.fail(
            Invariant::D1,
            format!("codex_children_turn_closed: {unclosed} child turns could not log their close"),
        );
    }
    run.checked(Invariant::D3);
    let runs = live.runs.read(Clone::clone);
    let wanted_runs = reference.runs.read(Clone::clone);
    if let Some(((turn, round), times)) = runs.iter().find(|(_, times)| **times != 1) {
        run.fail(
            Invariant::D3,
            format!(
                "codex_children_tool_once: the child's tool call {turn}.{round} ran {times} times"
            ),
        );
    } else if runs.keys().ne(wanted_runs.keys()) {
        run.fail(
            Invariant::D3,
            format!(
                "codex_children_tool_once: the child ran tool calls {:?} where the never-crashed child ran {:?}",
                runs.keys().collect::<Vec<_>>(),
                wanted_runs.keys().collect::<Vec<_>>()
            ),
        );
    }
    judge_refork(run, arm, &live);
    if deferred {
        let work = super::real_claude_children::recorded(
            config(Arc::clone(&memory)),
            (ROOT, MARK),
            Some(
                live.spawned
                    .read(Clone::clone)
                    .unwrap_or_else(|| facts::child_state(ROOT, SPAWN_CALL)),
            ),
            (arm == Arm::Fork, false),
        );
        match finished(
            "the restarted session store",
            epoch(seed, &clock, RESTARTED, work),
        ) {
            Ok(()) => run.cover("codex_children_recorded"),
            Err(error) => run.fail(Invariant::D1, error),
        }
    }
    run.count("codex_children_requests", bodies.len() as u64);
    run.count("codex_children_appends", memory.meter().appends);
    for body in &bodies {
        run.mix(body.as_bytes());
    }
    Ok(())
}

pub fn drive(run: &mut Run, _workload: &Workload) {
    let mutation = ALL
        .into_iter()
        .find(|mutation| run.is(super::WriteSetMutation::CodexChildren(*mutation)));
    nanocode_backend_codex::sim::mutate(
        mutation.map_or(nanocode_backend_codex::sim::Mutation::None, Mutation::codex),
    );
    let scenario = scenario(run);
    nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::None);
    if let Err(error) = scenario {
        run.fail(Invariant::D1, format!("codex_children: {error}"));
    }
}
