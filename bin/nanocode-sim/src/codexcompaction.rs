mod overflow;

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ForkRequest, Nanocode, NanocodeError, PromptRequest, PromptRoute, Thinking, Tools, Turn,
    codex::Model,
    compaction::{
        CompactionFailure, CompactionOutcome, CompactionReceipt, CompactionTicket, Stale,
        SummaryUsage,
    },
    gates::CodexFold,
};
use nanocode_agent_core::{
    AgentEvents, CompactionRefusal,
    backend::StagedToolDescription,
    events::{AgentEvent, AgentEventKind, AttemptBoundary, AttemptDecision, BeforeAttempt},
};
use nanocode_backend_codex::client::auth::{
    OpenAiAuth, OpenAiAuthError, OpenAiAuthFuture, OpenAiAuthMode, OpenAiAuthSnapshot,
    OpenAiAuthSource,
};
use nanocode_durability_core::{FactLog, Folded, StoreError};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    cold_resume_wire::MeteredGates,
    executor::{Clock, Ended},
    hosttext::{Host, Render},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000c0a7c0d1";
const BASE_URL: &str = "http://model.sim/v1";
const REMOTE: &str = "\"type\":\"compaction_trigger\"";
const LOCAL: &str = "CONTEXT CHECKPOINT COMPACTION";
const SUMMARY: &str = "summary-mark";
const CONTEXT: &str = "<environment_context>";
const EFFORT: &str = "\"configuration_update\"";
const TOOL: &str = "probe";
const AUDIT: &str = "audit";
const TOOLS: &str = "TOOLS";
const RESULT: &str = "tool-result";
const NEXT: &str = "mark-next";
const OPENED: &str = "opened-instructions";
const REOPENED: &str = "changed-instructions";
const RENDERED: &str = "rendered-instructions";
const RENDERED_AGAIN: &str = "again-rendered-instructions";
const NOTICE: &str = "notice:";
const CHANGED: &str = nanocode_agent_core::INSTRUCTIONS_CHANGED;
const TURN_INPUT: u64 = 100;
const SUMMARY_INPUT: u64 = 1_000;
const OUTPUT: u64 = 7;
const TRIGGER: u64 = 40_000;
const WINDOW: u64 = 60_000;
const TINY_WINDOW: u64 = 100;
const ROUNDS: u64 = 12;
const DEADLINE: &str = "The task deadline is ";
const PACE: Duration = Duration::from_millis(2);
const STAGING: Duration = Duration::from_millis(3);
const STAGED_POLLS: usize = 24;
const POLL: Duration = Duration::from_millis(5);
const SETTLED: Duration = Duration::from_secs(1);
const FAILING: &str = "server_error";

macro_rules! mutations {
    ($($variant:ident => $name:literal, $owner:ident;)*) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub enum CodexCompactionMutation {
            #[default]
            None,
            $($variant,)*
        }

        impl CodexCompactionMutation {
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            pub const fn name(self) -> &'static str {
                match self {
                    Self::None => "none",
                    $(Self::$variant => $name,)*
                }
            }

            fn apply(self) {
                nanocode_agent_core::backend::sim::mutate(
                    nanocode_agent_core::backend::sim::Mutation::None,
                );
                nanocode_durability_core::sim::mutate(
                    nanocode_durability_core::sim::Mutation::None,
                );
                nanocode_agent::gate_log_sim::mutate(nanocode_agent::gate_log_sim::Mutation::None);
                nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::None);
                nanocode_backend_codex::client::sim::mutate(
                    nanocode_backend_codex::client::sim::Mutation::None,
                );
                match self {
                    Self::None => {}
                    $(Self::$variant => mutations!(@$owner $variant),)*
                }
            }
        }
    };
    (@agent $variant:ident) => {
        nanocode_agent_core::backend::sim::mutate(
            nanocode_agent_core::backend::sim::Mutation::$variant,
        )
    };
    (@log $variant:ident) => {
        nanocode_durability_core::sim::mutate(
            nanocode_durability_core::sim::Mutation::$variant,
        )
    };
    (@turns $variant:ident) => {
        nanocode_agent::gate_log_sim::mutate(nanocode_agent::gate_log_sim::Mutation::$variant)
    };
    (@codex $variant:ident) => {
        nanocode_backend_codex::sim::mutate(nanocode_backend_codex::sim::Mutation::$variant)
    };
    (@client $variant:ident) => {
        nanocode_backend_codex::client::sim::mutate(
            nanocode_backend_codex::client::sim::Mutation::$variant,
        )
    };
}

mutations! {
    StaleInstalled => "stale_installed", agent;
    ThresholdReattempted => "threshold_reattempted", agent;
    TicketUsageDropped => "ticket_usage_dropped", agent;
    TurnWaitsForSummary => "turn_waits_for_summary", agent;
    ResumedTurnMarked => "resumed_turn_marked", turns;
    TailTurnsUnread => "tail_turns_unread", log;
    TailLosesEffort => "tail_loses_effort", codex;
    TailRewindKeepsTurn => "tail_rewind_keeps_turn", codex;
    EmptySummaryInstalled => "empty_summary_installed", codex;
    SummaryUsesOpenedPrefix => "summary_uses_opened_prefix", codex;
    SummaryUsesOpenedEffort => "summary_uses_opened_effort", codex;
    SummaryLogged => "summary_logged", codex;
    ViolationKeepsSession => "violation_keeps_session", codex;
    SummaryUngated => "summary_ungated", codex;
    RenderedInstructionsDropped => "rendered_instructions_dropped", agent;
    RenderedInstructionsForgotten => "rendered_instructions_forgotten", codex;
    InstallKeepsNotice => "install_keeps_notice", codex;
    NoticeReadAsHost => "notice_read_as_host", codex;
    RenderHoldsDriver => "render_holds_driver", codex;
    RetriedTurnCounted => "retried_turn_counted", codex;
    RefusedTurnCounted => "refused_turn_counted", codex;
    RejectedStartBlocksInstall => "rejected_start_blocks_install", codex;
    OverflowPassesCancel => "overflow_passes_cancel", codex;
    OverflowDrainsRefills => "overflow_drains_refills", codex;
    InstallKeepsSettling => "install_keeps_settling", codex;
    InstallDropsPrompt => "install_drops_prompt", codex;
    RoutedPromptUnordered => "routed_prompt_unordered", codex;
    UnresolvedKeepsDriver => "unresolved_keeps_driver", codex;
    FailedTurnKeepsHistory => "failed_turn_keeps_history", codex;
    RefoldedHistoryRevised => "refolded_history_revised", codex;
    InstallBehindFailedTurn => "install_behind_failed_turn", codex;
    CaptureBehindFailedTurn => "capture_behind_failed_turn", codex;
    BlockedInstallCounts => "blocked_install_counts", codex;
    TransientRefusalEscapes => "transient_refusal_escapes", agent;
    CompactionTurnUncounted => "compaction_turn_uncounted", codex;
    OverflowRepeats => "overflow_repeats", agent;
    FirstTurnUnmarked => "first_turn_unmarked", codex;
    InstallKeepsForce => "install_keeps_force", codex;
    InstallMovesDeadline => "install_moves_deadline", codex;
    EmptyTailSummarizedAgain => "empty_tail_summarized_again", agent;
    SummaryKeepsRejectedImage => "summary_keeps_rejected_image", codex;
    TailKeepsReasoning => "tail_keeps_reasoning", client;
    TailDropsItem => "tail_drops_item", client;
    TailRepeatsItem => "tail_repeats_item", client;
    SplitHistorySync => "split_history_sync", codex;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CodexCompactionStats {
    pub cases: u64,
}

impl CodexCompactionStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SummaryReply {
    #[default]
    Compacted,
    Local,
    Refused,
    Violation,
    Empty,
    RejectsImages,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Sent {
    routing: Vec<(String, String)>,
    body: Value,
}

impl Sent {
    fn input(&self) -> &[Value] {
        self.body["input"].as_array().map_or(&[], Vec::as_slice)
    }

    fn conversation(&self) -> String {
        self.body["input"].to_string()
    }

    fn deadlines(&self) -> Vec<String> {
        self.input()
            .iter()
            .filter_map(|item| item["content"][0]["text"].as_str()?.split_once(DEADLINE))
            .map(|(_, deadline)| deadline.to_owned())
            .collect()
    }

    fn profile(&self) -> Value {
        let mut body = self.body.clone();
        if let Some(body) = body.as_object_mut() {
            body.remove("input");
            body.remove("client_metadata");
        }
        let turn = crate::steercarry::logical_turn(&self.body.to_string());
        json!([body, self.routing, turn])
    }
}

#[derive(Default)]
struct Wire {
    turns: Atom<Vec<Sent>>,
    summaries: Atom<Vec<Sent>>,
    summary: Atom<SummaryReply>,
    held_summary: AtomicU64,
    input: AtomicU64,
    overflows: AtomicU64,
    batches: AtomicU64,
    failing: AtomicBool,
    hold_turn: AtomicBool,
    hold_answer: AtomicBool,
    hold_queued: AtomicBool,
    turn_held: AtomicBool,
    hold_tool: AtomicBool,
    tool_held: AtomicBool,
}

struct Reply {
    items: Vec<Value>,
    input: u64,
}

fn message(id: &str, text: &str) -> Value {
    json!({
        "type": "message", "id": format!("msg_{id}"), "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    })
}

impl Wire {
    fn new() -> Arc<Self> {
        let wire = Self::default();
        wire.input.store(TURN_INPUT, Ordering::Release);
        wire.release_summary();
        Arc::new(wire)
    }

    fn hold_summary(&self, index: usize) {
        self.held_summary.store(index as u64, Ordering::Release);
    }

    fn release_summary(&self) {
        self.held_summary.store(u64::MAX, Ordering::Release);
    }

    fn asked_summaries(&self) -> usize {
        self.summaries.read(Vec::len)
    }

    fn last_summary(&self) -> Sent {
        self.summaries
            .read(|sent| sent.last().cloned())
            .unwrap_or_default()
    }

    fn last_turn(&self) -> Sent {
        self.turns
            .read(|sent| sent.last().cloned())
            .unwrap_or_default()
    }

    fn requests(&self) -> usize {
        self.turns.read(Vec::len)
    }

    async fn summarize(&self, sent: Sent, local: bool) -> Result<Reply, &'static str> {
        let index = self.summaries.update(|summaries| {
            summaries.push(sent.clone());
            summaries.len() as u64 - 1
        });
        until(|| self.held_summary.load(Ordering::Acquire) != index).await;
        let text = format!("{SUMMARY}-{index}");
        let compacted = |content: &str| json!({"type": "compaction", "id": format!("cmp_{index}"), "encrypted_content": content});
        let item = match *self.summary.get() {
            SummaryReply::Refused => return Err("compaction_refused"),
            SummaryReply::Violation => return Err("misalignment_policy_violation"),
            SummaryReply::Local if !local => return Err("compaction_refused"),
            SummaryReply::Local => message(&format!("summary_{index}"), &text),
            SummaryReply::RejectsImages if sent.conversation().contains("input_image") => {
                return Err("invalid_image");
            }
            SummaryReply::Compacted | SummaryReply::RejectsImages => compacted(&text),
            SummaryReply::Empty => compacted(""),
        };
        Ok(Reply {
            items: vec![item],
            input: SUMMARY_INPUT,
        })
    }

    async fn generate(&self, sent: Sent) -> Result<Reply, &'static str> {
        let number = self.turns.update(|turns| {
            turns.push(sent.clone());
            turns.len()
        });
        let refused = self
            .overflows
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if refused {
            return Err("context_length_exceeded");
        }
        if self.failing.load(Ordering::Acquire) {
            return Err(FAILING);
        }
        let holds = || {
            self.hold_turn.load(Ordering::Acquire)
                || self.hold_answer.load(Ordering::Acquire) && sent.conversation().contains(RESULT)
                || self.hold_queued.load(Ordering::Acquire)
                    && sent.conversation().contains("mark-queued")
        };
        if holds() {
            self.turn_held.store(true, Ordering::Release);
            until(|| !holds()).await;
            self.turn_held.store(false, Ordering::Release);
        }
        let mut items = vec![json!({
            "type": "reasoning", "id": format!("rs_{number}"), "summary": [],
            "encrypted_content": format!("thought-{number}."),
        })];
        let unprobed = sent
            .input()
            .iter()
            .rev()
            .take_while(|item| item["type"] != "function_call_output")
            .find(|item| item["role"] == "user" && !item.to_string().contains(CONTEXT))
            .is_some_and(|item| item.to_string().contains(TOOLS))
            || self
                .batches
                .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                    left.checked_sub(1)
                })
                .is_ok();
        if unprobed {
            items.extend(["a", "b"].map(|call| {
                json!({
                    "type": "function_call", "id": format!("fc_{call}{number}"),
                    "call_id": format!("call_{call}{number}"), "name": TOOL, "arguments": "{}",
                })
            }));
        } else {
            items.push(message(&number.to_string(), &format!("answer-{number}.")));
        }
        Ok(Reply {
            items,
            input: if unprobed {
                TURN_INPUT
            } else {
                self.input.load(Ordering::Acquire)
            },
        })
    }
}

async fn until(done: impl Fn() -> bool) {
    while !done() {
        nanocode_platform::sleep(POLL).await;
    }
}

struct Probe(Arc<Wire>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.0.hold_tool.load(Ordering::Acquire) {
                self.0.tool_held.store(true, Ordering::Release);
                until(|| !self.0.hold_tool.load(Ordering::Acquire)).await;
            }
            Ok(Value::String(RESULT.to_owned()))
        })
    }
}

struct Catalog {
    staged_polls: usize,
}

impl nanocode_tool_host::runtime::DynamicToolProvider for Catalog {
    fn stage_compaction_description(
        &self,
        _session_id: &str,
    ) -> Option<nanocode::HostFuture<'_, Result<StagedToolDescription, String>>> {
        Some(Box::pin(async {
            nanocode_platform::sleep(STAGING).await;
            for _ in 0..self.staged_polls {
                nanocode_executor::yield_now().await;
            }
            Ok(StagedToolDescription {
                lines: String::new(),
                binding: None,
            })
        }))
    }
}

fn streamed(id: &str, reply: &Reply) -> String {
    let mut events = vec![json!({"type": "response.created", "response": {"id": id}})];
    events.extend(reply.items.iter().enumerate().map(|(index, item)| {
        json!({"type": "response.output_item.done", "output_index": index, "item": item})
    }));
    events.push(json!({"type": "response.completed", "response": {
        "id": id, "status": "completed", "output": [],
        "usage": {
            "input_tokens": reply.input, "output_tokens": OUTPUT,
            "total_tokens": reply.input + OUTPUT,
        },
    }}));
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap_or_default()
            )
        })
        .collect()
}

struct Layer(Arc<Wire>);

impl nanocode::http::Layer for Layer {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let mut routing: Vec<(String, String)> = request
                .headers
                .iter()
                .filter(|(name, _)| {
                    ["session", "conversation", "thread", "auth", "account"]
                        .iter()
                        .any(|part| name.as_str().contains(part))
                })
                .map(|(name, value)| {
                    (
                        name.to_string(),
                        String::from_utf8_lossy(value.as_bytes()).into_owned(),
                    )
                })
                .collect();
            routing.sort();
            let zstd = request.headers.contains_key("content-encoding");
            let mut body = request.body.collect().await?;
            if zstd {
                let mut decoder = nanocode_zstd::StreamingDecoder::default();
                decoder.push(&body).expect("a zstd request body");
                body = decoder.take_output().into();
            }
            let text = String::from_utf8_lossy(&body).into_owned();
            let sent = Sent {
                routing,
                body: serde_json::from_slice(&body).unwrap_or_default(),
            };
            let (id, reply) = if text.contains(REMOTE) || text.contains(LOCAL) {
                let reply = self.0.summarize(sent, text.contains(LOCAL)).await;
                (format!("resp_summary{}", self.0.asked_summaries()), reply)
            } else {
                let reply = self.0.generate(sent).await;
                (format!("resp_{}", self.0.requests()), reply)
            };
            let (status, headers, body) = match reply {
                Ok(reply) => (
                    nanocode_http::types::StatusCode::OK,
                    event_stream(),
                    streamed(&id, &reply),
                ),
                Err(code) => (
                    match code {
                        FAILING => nanocode_http::types::StatusCode::INTERNAL_SERVER_ERROR,
                        _ => nanocode_http::types::StatusCode::BAD_REQUEST,
                    },
                    json_headers(),
                    json!({"error": {
                        "type": "invalid_request_error", "code": code,
                        "message": "simulated refusal",
                    }})
                    .to_string(),
                ),
            };
            Ok(nanocode::http::Response::new(
                status,
                headers,
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn gate_facts(gates: &Arc<MeteredGates>) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false,
            vec![TOOL.to_owned()],
        )),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

#[derive(Clone, Copy, Debug)]
enum Login {
    Key(&'static str),
    Plan(&'static str),
}

struct Plan(&'static str);

impl OpenAiAuthSource for Plan {
    fn validate(&self) -> Result<(), OpenAiAuthError> {
        Ok(())
    }

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>> {
        let mode = OpenAiAuthMode::ChatGpt;
        let signed = OpenAiAuthSnapshot::new(mode, "plan-token", Some(self.0), false, 0);
        Box::pin(async move { Ok(signed) })
    }

    fn recover_unauthorized(
        &self,
        _rejected: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>> {
        Box::pin(async { Err(OpenAiAuthError::AccountChanged) })
    }
}

impl Login {
    fn auth(self) -> OpenAiAuth {
        match self {
            Self::Key(key) => OpenAiAuth::api_key(key),
            Self::Plan(account) => OpenAiAuth::managed_chatgpt(Arc::new(Plan(account))),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Key(name) | Self::Plan(name) => name,
        }
    }
}

#[derive(Clone)]
struct Open {
    login: Login,
    model: Model,
    instructions: &'static str,
    audit: bool,
    user_settings: Option<bool>,
    thinking: Option<Thinking>,
    window: Option<u64>,
    store: bool,
    durable_execution: bool,
    acknowledge_started: bool,
    staged_polls: usize,
}

impl Default for Open {
    fn default() -> Self {
        Self {
            login: Login::Key("sk-sim"),
            model: Model::Sol62,
            instructions: OPENED,
            audit: false,
            user_settings: None,
            thinking: Some(Thinking::High),
            window: None,
            store: false,
            durable_execution: false,
            acknowledge_started: false,
            staged_polls: 0,
        }
    }
}

struct Session {
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
    gates: Arc<MeteredGates>,
    wire: Arc<Wire>,
    open: Open,
    host: Host,
}

fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

impl Session {
    async fn open(gates: MemoryGates, wire: Arc<Wire>, open: Open) -> Result<Self, String> {
        let gates = MeteredGates::paced(gates, PACE);
        let facts = gate_facts(&gates);
        let tool = |name: &str| {
            nanocode::FunctionTool::new(
                name,
                "Probe the ledger",
                json!({"type": "object", "properties": {}}),
                Arc::new(Probe(Arc::clone(&wire))),
            )
        };
        let mut tools = Tools::builder()
            .without_defaults()
            .shared_provider(Arc::new(Catalog {
                staged_polls: open.staged_polls,
            }))
            .tool(tool(TOOL));
        if open.audit {
            tools = tools.tool(tool(AUDIT));
        }
        let mut openai = nanocode::OpenAi::builder(open.login.auth())
            .api_base_url(BASE_URL)
            .transport(nanocode::codex::transport::ResponsesTransport::Https)
            .http_layer(Layer(Arc::clone(&wire)))
            .store(open.store)
            .model(open.model);
        if let Some(window) = open.window {
            openai = openai.context_window_tokens(window);
        }
        let context = nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings {
                load_project_instructions: Some(false),
                load_user_settings: open.user_settings,
                ..nanocode_home::SessionSettings::default()
            },
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        );
        let builder = Nanocode::builder(Arc::new(context));
        let builder = match open.durable_execution {
            true => builder.durability(
                nanocode_durability::MemoryStore::new().map_err(failed("durable store"))?,
            ),
            false => builder.gates(Arc::clone(&facts)),
        };
        let builder = if open.acknowledge_started {
            builder.acknowledge_started_turns()
        } else {
            builder
        };
        let runtime = builder
            .runner_management(false)
            .workspace(std::env::temp_dir())
            .instructions(open.instructions)
            .tools(tools.build().map_err(failed("tools"))?)
            .openai(
                nanocode::CodexHarness::new(openai.build().map_err(failed("openai client"))?)
                    .direct_tools_for(|_| true),
            )
            .build()
            .map_err(failed("runtime build"))?;
        let mut spawn = runtime
            .spawn()
            .session_id(SESSION)
            .backend::<nanocode::Codex>()
            .model(open.model);
        if let Some(thinking) = open.thinking {
            spawn = spawn.thinking(thinking);
        }
        let (agent, events) = spawn.build().await.map_err(failed("open"))?;
        drop(events);
        Ok(Self {
            host: Host::of(&agent, open.instructions)?,
            runtime,
            agent,
            facts,
            gates,
            wire,
            open,
        })
    }

    async fn fresh(open: Open) -> Result<Self, String> {
        let session = Self::open(MemoryGates::new(), Wire::new(), open).await?;
        session
            .facts
            .log(SESSION)
            .claim()
            .await
            .map_err(failed("claim"))?;
        Ok(session)
    }

    async fn started(open: Open) -> Result<Self, String> {
        let session = Self::fresh(open).await?;
        session.ask("mark-old").await?;
        session.ask("mark-cut").await?;
        Ok(session)
    }

    async fn prompt(&self, text: &str, id: &str) -> Result<Turn, String> {
        self.agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn ask(&self, text: &str) -> Result<String, String> {
        let id = text.split(' ').next().unwrap_or_default();
        Ok(self
            .prompt(text, id)
            .await?
            .result()
            .await
            .map_err(failed(id))?
            .final_message()
            .to_owned())
    }

    async fn begin(&self, render: Option<&Render>) -> Result<CompactionTicket, String> {
        if let Some(render) = render {
            self.host.answer_install(render);
        }
        self.agent
            .begin_compaction(None)
            .await
            .map_err(failed("begin"))?
            .ok_or_else(|| "begin found nothing to compact".to_owned())
    }

    async fn begin_held(&self) -> Result<CompactionTicket, String> {
        let asked = self.wire.asked_summaries();
        self.wire.hold_summary(asked);
        let ticket = self.begin(None).await?;
        until(|| self.wire.asked_summaries() > asked).await;
        Ok(ticket)
    }

    async fn asked_for_summary(&self) -> Result<Sent, String> {
        let ticket = self.begin_held().await?;
        ticket.cancel();
        let receipt = ticket.receipt().await;
        self.wire.release_summary();
        match receipt.outcome {
            CompactionOutcome::Cancelled => Ok(self.wire.last_summary()),
            _ => Err(format!("a cancelled summary ended {}", status(&receipt))),
        }
    }

    async fn release_summary(&self) {
        self.wire.release_summary();
        nanocode_platform::sleep(SETTLED).await;
    }

    async fn hold_turn(&self, text: &str) -> Result<Turn, String> {
        self.wire.hold_turn.store(true, Ordering::Release);
        let turn = self
            .prompt(text, text.split(' ').next().unwrap_or_default())
            .await?;
        self.turn_held().await;
        Ok(turn)
    }

    async fn route_held(&self, text: &str) -> Result<Turn, String> {
        self.wire.hold_turn.store(true, Ordering::Release);
        let id = text.split(' ').next().unwrap_or_default();
        let routed = self
            .agent
            .route_prompt_request(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))?;
        let PromptRoute::Started(turn) = routed else {
            return Err(format!("{id} steered an idle session"));
        };
        self.turn_held().await;
        Ok(turn)
    }

    async fn turn_held(&self) {
        until(|| self.wire.turn_held.load(Ordering::Acquire)).await;
    }

    fn release_turn(&self) {
        self.wire.hold_turn.store(false, Ordering::Release);
    }

    async fn flushed(&self) -> Result<(), String> {
        self.agent.flush().await.map_err(failed("flush"))?;
        self.facts
            .log(SESSION)
            .ack()
            .await
            .map_err(failed("ack"))
            .map(drop)
    }

    async fn logged(&self) -> Result<usize, String> {
        Ok(FactLog::replay(&*self.facts.log(SESSION))
            .await
            .map_err(failed("replay"))?
            .facts
            .len())
    }

    async fn listed(&self) -> Result<Vec<String>, String> {
        Ok(FactLog::replay(&*self.facts.log(SESSION))
            .await
            .map_err(failed("replay"))?
            .prompt_turns()
            .into_iter()
            .map(|turn| turn.request_id)
            .collect())
    }

    async fn reopened(&self, gates: MemoryGates, open: Open) -> Result<Self, String> {
        let wire = Wire::new();
        wire.turns.set((*self.wire.turns.get()).clone());
        Self::open(gates, wire, open).await
    }

    fn unchanged(&self) -> Open {
        Open {
            thinking: None,
            ..self.open.clone()
        }
    }

    async fn copied(&self) -> Result<Self, String> {
        self.reopened(self.gates.copied(), self.unchanged()).await
    }

    async fn asked_after_crash(&self, open: &Open, text: &str) -> Result<Vec<Sent>, String> {
        let id = text.split(' ').next().unwrap_or_default();
        let last = self.last_installed()?;
        let mut asked = Vec::new();
        for gates in self.gates.crashes() {
            let crashed = self.reopened(gates, open.clone()).await?;
            let others_ended = crashed
                .agent
                .interrupted_requests()
                .iter()
                .all(|open| open == id);
            if others_ended && crashed.last_installed()? == last {
                crashed.ask(text).await?;
                asked.push(crashed.wire.last_turn());
            }
            crashed.close().await?;
        }
        match asked.is_empty() {
            true => Err(format!("no crash after the install left {id} unanswered")),
            false => Ok(asked),
        }
    }

    async fn same_after_crash(&self, open: &Open, text: &str, sent: &Sent) -> Result<(), String> {
        for asked in self.asked_after_crash(open, text).await? {
            same("the request after a crash behind the install", sent, &asked)?;
        }
        Ok(())
    }

    fn last_installed(&self) -> Result<Option<(String, SummaryUsage)>, String> {
        Ok(self
            .agent
            .last_compaction()
            .map_err(failed("last compaction"))?
            .map(|installed| (installed.id.to_string(), installed.usage)))
    }

    async fn close(self) -> Result<(), String> {
        self.agent
            .shutdown()
            .await
            .map_err(failed("shutdown agent"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(failed("shutdown runtime"))
    }

    async fn same_when_reopened(&self) -> Result<Sent, String> {
        self.same_after(NEXT).await
    }

    async fn same_after(&self, next: &str) -> Result<Sent, String> {
        self.flushed().await?;
        let reopened = self.copied().await?;
        if self.last_installed()? != reopened.last_installed()? {
            return Err(format!(
                "live last installed {:?}, reopened {:?}",
                self.last_installed()?,
                reopened.last_installed()?
            ));
        }
        reopened.ask(next).await?;
        self.ask(next).await?;
        let (live, stored) = (self.wire.last_turn(), reopened.wire.last_turn());
        same("a reopened session's next request", &live, &stored)?;
        let kept = live.input().len() - 1;
        if live.input()[..kept] != stored.input()[..kept] {
            return Err(format!(
                "a reopened session renamed an item of {}",
                shown(&live)
            ));
        }
        for session in [self, &reopened] {
            let (child, events) = session
                .agent
                .fork(ForkRequest::latest())
                .await
                .map_err(failed("fork after the install"))?;
            drop(events);
            child.shutdown().await.map_err(failed("shutdown fork"))?;
        }
        reopened.close().await?;
        Ok(live)
    }

    async fn next_beside(&self, beside: Beside) -> Result<Sent, String> {
        if beside == Beside::Message {
            self.ask(NEXT).await?;
            return Ok(self.wire.last_turn());
        }
        self.same_when_reopened().await
    }

    async fn rewound(&self, before: &str) -> Result<(Vec<String>, Sent), String> {
        self.flushed().await?;
        let gates = MeteredGates::paced(self.gates.copied(), PACE);
        let facts = gate_facts(&gates);
        let log = facts.log(SESSION);
        log.claim().await.map_err(failed("claim"))?;
        let (_, dropped) = Folded::<CodexFold>::rewind(&*log, before, CodexFold::rewound)
            .await
            .map_err(failed("rewind"))?;
        log.ack().await.map_err(failed("ack"))?;
        let session = self.reopened(gates.copied(), self.unchanged()).await?;
        session.ask("mark-rewound").await?;
        let sent = session.wire.last_turn();
        session.close().await?;
        Ok((dropped, sent))
    }
}

fn shown(sent: &Sent) -> String {
    let items: Vec<String> = sent
        .input()
        .iter()
        .map(|item| {
            let kind = item["role"].as_str().or_else(|| item["type"].as_str());
            let text = item["content"][0]["text"]
                .as_str()
                .or_else(|| item["encrypted_content"].as_str())
                .or_else(|| item["output"].as_str())
                .or_else(|| item["call_id"].as_str())
                .or_else(|| item["reasoning"]["effort"].as_str())
                .unwrap_or_default();
            let text: String = text.chars().take(48).collect();
            format!("{}: {text}", kind.unwrap_or_default())
        })
        .collect();
    format!("{items:#?}")
}

fn bare(item: &Value) -> Value {
    let mut item = item.clone();
    if let Some(item) = item.as_object_mut() {
        item.remove("id");
    }
    item
}

fn same(what: &str, left: &Sent, right: &Sent) -> Result<(), String> {
    let bared = |sent: &Sent| sent.input().iter().map(bare).collect::<Vec<_>>();
    if bared(left) != bared(right) {
        return Err(format!(
            "{what} differs: {} against {}",
            shown(left),
            shown(right)
        ));
    }
    same_profile(what, left, right)
}

fn same_profile(what: &str, left: &Sent, right: &Sent) -> Result<(), String> {
    let (left, right) = (left.profile(), right.profile());
    if left == right {
        Ok(())
    } else {
        Err(format!("{what} is sent as {left} against {right}"))
    }
}

fn extends(what: &str, longer: &Sent, shorter: &Sent) -> Result<(), String> {
    match longer.input().strip_prefix(shorter.input()) {
        Some(_) => Ok(()),
        None => Err(format!(
            "{what} does not start with {}, but {}",
            shown(shorter),
            shown(longer)
        )),
    }
}

fn ordered(sent: &Sent, expected: &[&str], absent: &[&str]) -> Result<(), String> {
    let conversation = &sent.conversation();
    let mut last = 0;
    for mark in expected {
        let found: Vec<usize> = conversation.match_indices(mark).map(|(at, _)| at).collect();
        match found.as_slice() {
            [at] if *at >= last => last = *at,
            [_] => {
                return Err(format!("{mark} is out of order in {}", shown(sent)));
            }
            found => {
                return Err(format!(
                    "{mark} is sent {} times, not once, in {}",
                    found.len(),
                    shown(sent)
                ));
            }
        }
    }
    match absent.iter().find(|mark| conversation.contains(**mark)) {
        Some(mark) => Err(format!("{mark} is still in {}", shown(sent))),
        None => Ok(()),
    }
}

fn status(receipt: &CompactionReceipt) -> String {
    match &receipt.outcome {
        CompactionOutcome::Failed(failure) => format!("{} ({failure})", receipt.status()),
        _ => receipt.status().to_owned(),
    }
}

fn instructed(what: &str, sent: &Sent, text: &str) -> Result<(), String> {
    let prefix: String = sent.input().iter().take(2).map(Value::to_string).collect();
    let others = [OPENED, REOPENED, RENDERED, RENDERED_AGAIN];
    let stale = others
        .iter()
        .any(|other| *other != text && prefix.contains(&format!("\"{other}\"")));
    if !prefix.contains(&format!("\"{text}\"")) || stale {
        return Err(format!("{what} sends {prefix}, not {text}"));
    }
    match sent.conversation().contains(CHANGED) {
        true => Err(format!(
            "{what} reports changed instructions in {}",
            shown(sent)
        )),
        false => Ok(()),
    }
}

fn installed(receipt: &CompactionReceipt) -> Result<u64, String> {
    receipt
        .installed()
        .map(|installed| installed.tail.items)
        .ok_or_else(|| format!("the ticket ended {}, not installed", status(receipt)))
}

fn spent(receipt: &CompactionReceipt, calls: u64, exact: bool) -> Result<(), String> {
    let usage = receipt.usage.reported();
    let reported = (
        usage.input_tokens(),
        usage.output_tokens(),
        receipt.usage.is_exact(),
    );
    let expected = (calls * SUMMARY_INPUT, calls * OUTPUT, exact);
    if reported == expected {
        Ok(())
    } else {
        Err(format!(
            "the receipt reports (input, output, exact) {reported:?}, not {expected:?}"
        ))
    }
}

async fn ended(turn: Turn) -> Result<(Vec<AgentEvent>, u64), String> {
    let mut turn = turn;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let result = turn.await.map_err(failed("turn"))?;
    let input = result
        .usage
        .as_ref()
        .map_or(0, nanocode::TurnUsage::input_tokens);
    Ok((events, input))
}

fn count(events: &[AgentEvent], kind: AgentEventKind) -> usize {
    events.iter().filter(|event| event.kind == kind).count()
}

async fn tail(completed: usize) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let mut stream = session.agent.subscribe();
    let before = session.logged().await?;
    let ticket = session.begin_held().await?;
    if session.logged().await? != before {
        return Err("a running summary wrote to the log".to_owned());
    }
    session
        .agent
        .set_thinking(Thinking::Max)
        .await
        .map_err(failed("effort"))?;
    let mut expected = Vec::new();
    let mut thoughts = Vec::new();
    for turn in 0..completed {
        let prompt = format!("mark-done{turn}");
        let answer = session.ask(&prompt).await?;
        thoughts.push(answer.replace("answer", "thought"));
        expected.extend([prompt, answer]);
    }
    let cancelled = session.hold_turn("mark-cancelled").await?;
    cancelled.cancel().await.map_err(failed("cancel"))?;
    if !matches!(cancelled.result().await, Err(NanocodeError::TurnCancelled)) {
        return Err("the cancelled turn did not end cancelled".to_owned());
    }
    session.release_turn();
    session.wire.turn_held.store(false, Ordering::Release);
    session.wire.hold_tool.store(true, Ordering::Release);
    let flying = session.prompt("mark-flying TOOLS", "mark-flying").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    thoughts.push(format!("thought-{}.", session.wire.requests()));
    flying.steer("mark-steer").await.map_err(failed("steer"))?;
    let unsettled = session.logged().await?;
    session.release_summary().await;
    if session.logged().await? != unsettled {
        return Err("a finished summary wrote to the log before its install".to_owned());
    }
    session.flushed().await?;
    let uninstalled = session.copied().await?;
    if let Some(installed) = uninstalled.last_installed()? {
        return Err(format!("a crash before the install reports {installed:?}"));
    }
    session.wire.hold_turn.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    let receipt = ticket.receipt().await;
    let items = installed(&receipt)?;
    session.turn_held().await;
    session.flushed().await?;
    let crashed = session.copied().await?;
    let sent = session.wire.last_turn();
    if crashed.last_installed()? != Some((ticket.id().to_string(), receipt.usage.clone())) {
        return Err(format!(
            "a crash after install {} reports {:?}",
            ticket.id(),
            crashed.last_installed()?
        ));
    }
    let resumed = crashed.prompt("mark-flying TOOLS", "mark-flying").await?;
    resumed.result().await.map_err(failed("resumed turn"))?;
    let resent = crashed.wire.last_turn();
    same(
        "the request after a crash behind the install",
        &sent,
        &resent,
    )?;
    crashed.close().await?;
    session
        .same_after_crash(&session.unchanged(), "mark-flying TOOLS", &sent)
        .await?;
    session.release_turn();
    let (events, input) = ended(flying).await?;
    if input != 2 * TURN_INPUT {
        return Err(format!(
            "the turn reports {input} input tokens for 2 requests"
        ));
    }
    spent(&receipt, 1, true)?;
    if events.iter().any(|event| {
        matches!(
            event.kind,
            AgentEventKind::CompactionStarted | AgentEventKind::CompactionSettled
        )
    }) {
        return Err("the turn's stream carries a ticket's events".to_owned());
    }
    let seen: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    for kind in [
        AgentEventKind::CompactionStarted,
        AgentEventKind::CompactionSettled,
    ] {
        if count(&seen, kind) != 1 {
            return Err(format!(
                "the session stream carries {} {kind:?} events",
                count(&seen, kind)
            ));
        }
    }
    expected.extend(["mark-cancelled".to_owned(), "mark-flying".to_owned()]);
    let mut marks: Vec<&str> = vec!["mark-old", "mark-cut", SUMMARY_FIRST, CONTEXT];
    marks.extend(expected.iter().map(String::as_str));
    marks.push("mark-steer");
    let mut gone = vec!["answer-1.", "answer-2.", "thought-1.", "thought-2."];
    gone.extend(thoughts.iter().map(String::as_str));
    ordered(&sent, &marks, &gone)?;
    ordered(&sent, &[SUMMARY_FIRST, EFFORT, "mark-steer"], &[])?;
    let conversation = sent.conversation();
    if sent.body["reasoning"]["effort"] != "high" || !conversation.contains("\"effort\":\"max\"") {
        return Err(format!(
            "the effort changed after the cut is sent as {} in {}",
            sent.body["reasoning"],
            shown(&sent)
        ));
    }
    if conversation.matches(RESULT).count() != 2
        || conversation.matches("\"function_call\"").count() != 2
    {
        return Err(format!(
            "the tool batch after the cut lost a call or a result: {}",
            shown(&sent)
        ));
    }
    let behind = sent
        .input()
        .iter()
        .rposition(|item| item.to_string().contains(CONTEXT))
        .map_or(0, |at| sent.input().len() - at - 1);
    if items != behind as u64 {
        return Err(format!(
            "the receipt reports a tail of {items} items where the request holds {behind}"
        ));
    }
    uninstalled
        .prompt("mark-flying TOOLS", "mark-flying")
        .await?
        .result()
        .await
        .map_err(failed("turn resumed before the install"))?;
    let mut whole = vec![
        "mark-old",
        "thought-1.",
        "answer-1.",
        "mark-cut",
        "thought-2.",
        "answer-2.",
    ];
    whole.extend(expected.iter().map(String::as_str));
    ordered(&uninstalled.wire.last_turn(), &whole, &[SUMMARY])?;
    uninstalled.close().await?;

    let listed: Vec<String> = (0..completed)
        .map(|turn| format!("mark-done{turn}"))
        .chain(["mark-cancelled".to_owned(), "mark-flying".to_owned()])
        .collect();
    let turns: Vec<String> = session
        .listed()
        .await?
        .into_iter()
        .filter(|turn| !matches!(turn.as_str(), "mark-old" | "mark-cut"))
        .collect();
    if turns != listed {
        return Err(format!("the log lists the turns {turns:?}, not {listed:?}"));
    }
    for (at, before) in listed.iter().enumerate() {
        let (dropped, sent) = session.rewound(before).await?;
        if dropped != listed[at..] {
            return Err(format!("a rewind before {before} dropped {dropped:?}"));
        }
        let mut marks = vec!["mark-old", "mark-cut", SUMMARY_FIRST, CONTEXT];
        marks.extend(listed[..at].iter().map(String::as_str));
        marks.push("mark-rewound");
        let gone: Vec<&str> = listed[at..].iter().map(String::as_str).collect();
        ordered(&sent, &marks, &gone)?;
        ordered(&sent, &[SUMMARY_FIRST, EFFORT], &[])?;
    }
    if let Ok((dropped, _)) = session.rewound("mark-cut").await {
        return Err(format!(
            "a rewind to a turn inside the summary dropped {dropped:?}"
        ));
    }
    let next = session.same_when_reopened().await?;
    ordered(&next, &[SUMMARY_FIRST, CONTEXT, NEXT], &gone)?;
    session.close().await
}

const SUMMARY_FIRST: &str = "summary-mark-0";
const SUMMARY_SECOND: &str = "summary-mark-1";

async fn turn_open_at_cut() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let open = session.prompt("mark-open TOOLS", "mark-open").await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.hold_turn.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    session.turn_held().await;
    let ticket = session.begin(None).await?;
    nanocode_platform::sleep(SETTLED).await;
    extends(
        "the summary request of an open turn",
        &session.wire.last_summary(),
        &session.wire.last_turn(),
    )?;
    session.release_turn();
    open.result().await.map_err(failed("open turn"))?;
    installed(&*ticket.receipt().await)?;
    session.ask("mark-after").await?;
    ordered(
        &session.wire.last_turn(),
        &["mark-open", SUMMARY_FIRST, "answer-4.", "mark-after"],
        &["thought-4.", RESULT],
    )?;
    if let Ok((dropped, sent)) = session.rewound("mark-open").await {
        return Err(format!(
            "a rewind to a turn whose prompt is in the summary dropped {dropped:?} and sends {}",
            shown(&sent)
        ));
    }
    let (dropped, _) = session.rewound("mark-after").await?;
    if dropped != ["mark-after"] {
        return Err(format!("a rewind after the install dropped {dropped:?}"));
    }
    session.same_when_reopened().await?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Beside {
    Nothing,
    Message,
    Prompt,
}

async fn ready_at_turn_end(beside: Beside) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    let last = session.hold_turn("mark-last").await?;
    session.release_summary().await;
    session.release_turn();
    let noted = async {
        until(|| !session.wire.turn_held.load(Ordering::Acquire)).await;
        match beside {
            Beside::Message => session
                .agent
                .append_developer_message("mark-beside")
                .await
                .map(drop)
                .map_err(failed("note")),
            Beside::Nothing | Beside::Prompt => Ok(()),
        }
    };
    let (answer, noted) = both(last.result(), noted).await;
    answer.map_err(failed("last turn"))?;
    noted?;
    if beside == Beside::Prompt {
        let next = session.hold_turn("mark-beside").await?;
        session.flushed().await?;
        session
            .same_after_crash(
                &session.unchanged(),
                "mark-beside",
                &session.wire.last_turn(),
            )
            .await?;
        session.release_turn();
        next.result().await.map_err(failed("next turn"))?;
    }
    installed(&*ticket.receipt().await)?;
    session.flushed().await?;
    let turns = FactLog::replay(&*session.facts.log(SESSION))
        .await
        .map_err(failed("replay"))?
        .prompt_turns();
    if !turns
        .iter()
        .any(|turn| turn.request_id == "mark-last" && turn.finished)
    {
        return Err(format!("the turn that ended at the install is {turns:?}"));
    }
    let sent = session.next_beside(beside).await?;
    ordered(
        &sent,
        &[
            "mark-old",
            "mark-cut",
            SUMMARY_FIRST,
            CONTEXT,
            "mark-last",
            NEXT,
        ],
        &["answer-2.", "thought-3."],
    )?;
    ordered(&sent, &["answer-3."], &[])?;
    if beside != Beside::Nothing {
        ordered(&sent, &["mark-last", "mark-beside", NEXT], &[])?;
    }
    session.close().await
}

async fn both<A, B>(left: impl Future<Output = A>, right: impl Future<Output = B>) -> (A, B) {
    use nanocode_sync::future::{Either, select};
    let (left, right) = (std::pin::pin!(left), std::pin::pin!(right));
    match select(left, right).await {
        Either::Left((left, right)) => (left, right.await),
        Either::Right((right, left)) => (left.await, right),
    }
}

async fn idle_beside(beside: Beside) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    let other = async {
        match beside {
            Beside::Nothing => Ok(()),
            Beside::Message => session
                .agent
                .append_developer_message("mark-beside")
                .await
                .map(drop)
                .map_err(failed("note")),
            Beside::Prompt => session.ask("mark-beside").await.map(drop),
        }
    };
    let release = async {
        session.wire.release_summary();
        ticket.receipt().await
    };
    let (other, receipt) = both(other, release).await;
    other?;
    installed(&receipt)?;
    let sent = session.next_beside(beside).await?;
    ordered(
        &sent,
        &["mark-old", "mark-cut", SUMMARY_FIRST, NEXT],
        &["answer-2."],
    )?;
    ordered(&sent, &[CONTEXT, NEXT], &[])?;
    if beside != Beside::Nothing {
        ordered(&sent, &["mark-cut", "mark-beside", NEXT], &[])?;
    }
    session.close().await
}

async fn stale_history() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let notice = |text: &'static str| {
        let weak = session.agent.downgrade();
        async move {
            weak.append_developer_notice(text, Some(NOTICE.to_owned()))
                .await
                .ok_or("the agent is gone")?
                .map_err(failed("notice"))
        }
    };
    notice("notice: mark-first").await?;
    let ticket = session.begin_held().await?;
    let refused = session
        .agent
        .set_harness_model(nanocode::ModelSelection::Codex(Model::Luna))
        .await;
    if refused.is_ok() {
        return Err("a Codex session changed its model".to_owned());
    }
    notice("notice: mark-second").await?;
    session.release_summary().await;
    let receipt = ticket.receipt().await;
    if !matches!(
        receipt.outcome,
        CompactionOutcome::Failed(CompactionFailure::Stale(Stale::History))
    ) {
        return Err(format!(
            "a summary of a rewritten history ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 1, true)?;
    let sent = session.next_beside(Beside::Message).await?;
    ordered(
        &sent,
        &[
            "mark-old",
            "answer-1.",
            "mark-cut",
            "answer-2.",
            "mark-second",
            NEXT,
        ],
        &["mark-first", SUMMARY],
    )?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Refused,
    Empty,
    Cancelled,
    CancelledReady,
}

async fn failure(failure: Failure) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.summary.set(match failure {
        Failure::Refused => SummaryReply::Refused,
        Failure::Empty => SummaryReply::Empty,
        Failure::Cancelled | Failure::CancelledReady => SummaryReply::Compacted,
    });
    let busy = match failure {
        Failure::CancelledReady => Some(session.hold_turn("mark-busy").await?),
        _ => None,
    };
    let before = session.logged().await?;
    let (ticket, calls, exact, ended) = match failure {
        Failure::Refused => (session.begin(None).await?, 0, false, "failed"),
        Failure::Empty => (session.begin(None).await?, 1, true, "failed"),
        Failure::Cancelled => {
            let ticket = session.begin_held().await?;
            ticket.cancel();
            (ticket, 0, false, "cancelled")
        }
        Failure::CancelledReady => {
            let ticket = session.begin(None).await?;
            nanocode_platform::sleep(SETTLED).await;
            ticket.cancel();
            (ticket, 1, true, "cancelled")
        }
    };
    let receipt = ticket.receipt().await;
    if receipt.status() != ended {
        return Err(format!("a {failure:?} summary ended {}", status(&receipt)));
    }
    spent(&receipt, calls, exact)?;
    if session.logged().await? != before {
        return Err(format!("a {failure:?} summary changed the log"));
    }
    if let Some(installed) = session.last_installed()? {
        return Err(format!(
            "a {failure:?} summary is reported as {installed:?}"
        ));
    }
    session.release_turn();
    if let Some(busy) = busy {
        busy.result().await.map_err(failed("busy turn"))?;
    }
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &["mark-old", "answer-1.", "mark-cut", "answer-2.", NEXT],
        &[SUMMARY],
    )?;
    session.close().await
}

async fn violation(during_turn: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.summary.set(SummaryReply::Violation);
    let turn = match during_turn {
        true => Some(session.hold_turn("mark-held").await?),
        false => None,
    };
    let ticket = session.begin(None).await?;
    let receipt = ticket.receipt().await;
    if receipt.status() != "failed" || !status(&receipt).contains("simulated refusal") {
        return Err(format!("a policy violation ended {}", status(&receipt)));
    }
    spent(&receipt, 0, false)?;
    nanocode_platform::sleep(SETTLED).await;
    if session.begin(None).await.is_ok() {
        return Err("a policy violation left the session running".to_owned());
    }
    if let Some(turn) = turn {
        let ended = turn.result().await;
        if !matches!(ended, Err(NanocodeError::TurnStopped)) {
            return Err(format!(
                "a policy violation left the running turn to end {:?}",
                ended.map(|result| result.final_message().to_owned())
            ));
        }
    }
    session.release_turn();
    let reopened = session.copied().await?;
    reopened.ask(NEXT).await?;
    ordered(
        &reopened.wire.last_turn(),
        &["mark-old", "answer-1.", "mark-cut", "answer-2.", NEXT],
        &[SUMMARY],
    )?;
    reopened.close().await
}

async fn stopped_while_preparing() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    session.close().await?;
    let receipt = ticket.receipt().await;
    if receipt.status() != "cancelled" {
        return Err(format!(
            "a session that stopped left its ticket {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 0, false)
}

async fn local_summary() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.summary.set(SummaryReply::Local);
    let ticket = session.begin(None).await?;
    let receipt = ticket.receipt().await;
    installed(&receipt)?;
    spent(&receipt, 1, true)?;
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &["mark-old", "mark-cut", SUMMARY_SECOND, NEXT],
        &["answer-1.", "answer-2.", SUMMARY_FIRST],
    )?;
    ordered(&sent, &[CONTEXT, NEXT], &[])?;
    session.close().await
}

async fn over_trigger(session: &Session, names: [&str; 2]) -> Result<(), String> {
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask(names[0]).await?;
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    session.ask(names[1]).await?;
    nanocode_platform::sleep(SETTLED).await;
    Ok(())
}

async fn threshold(open: Open) -> Result<(Session, AgentEvents), String> {
    let session = Session::started(open).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    let stream = session.agent.subscribe();
    Ok((session, stream))
}

fn settled(stream: &mut AgentEvents) -> (usize, Vec<String>) {
    let events: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    let statuses = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::CompactionSettled)
        .filter_map(|event| {
            serde_json::from_str::<Value>(event.payload.get()).ok()?["status"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    (count(&events, AgentEventKind::CompactionStarted), statuses)
}

async fn two_thresholds() -> Result<(), String> {
    let (session, mut stream) = threshold(Open::default()).await?;
    over_trigger(&session, ["mark-w", "mark-x"]).await?;
    let first = session.last_installed()?;
    let sent = session.wire.last_summary();
    ordered(&sent, &["mark-old", "mark-w"], &[SUMMARY])?;
    over_trigger(&session, ["mark-y", "mark-z"]).await?;
    let second = session.last_installed()?;
    let seen = settled(&mut stream);
    if first.is_none()
        || second.is_none()
        || first == second
        || seen != (2, vec!["installed".to_owned(); 2])
    {
        return Err(format!(
            "two crossings of the trigger settled {seen:?} and installed {first:?}, then {second:?}"
        ));
    }
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &[
            "mark-w",
            "mark-x",
            "mark-y",
            CONTEXT,
            "mark-z",
            SUMMARY_SECOND,
            NEXT,
        ],
        &[SUMMARY_FIRST, "answer-3.", "answer-4."],
    )?;
    if let Ok((dropped, _)) = session.rewound("mark-z").await {
        return Err(format!(
            "a rewind to a turn inside the second summary dropped {dropped:?}"
        ));
    }
    session.close().await
}

async fn threshold_beside_turns() -> Result<(), String> {
    let (session, mut stream) = threshold(Open::default()).await?;
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask("mark-w").await?;
    session.wire.hold_summary(0);
    session.ask("mark-x").await?;
    session.ask("mark-y").await?;
    if session.wire.asked_summaries() != 1 {
        return Err(format!(
            "three turns over the trigger asked for {} summaries at once",
            session.wire.asked_summaries()
        ));
    }
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    session.release_summary().await;
    let seen = settled(&mut stream);
    if seen != (1, vec!["installed".to_owned()]) {
        return Err(format!("a summary held over two turns settled {seen:?}"));
    }
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &[
            "mark-w",
            SUMMARY_FIRST,
            CONTEXT,
            "answer-4.",
            "mark-y",
            "answer-5.",
            NEXT,
        ],
        &["answer-3.", "thought-"],
    )?;
    let (dropped, sent) = session.rewound("mark-y").await?;
    if dropped != ["mark-y", NEXT] {
        return Err(format!("a rewind into the tail dropped {dropped:?}"));
    }
    ordered(
        &sent,
        &[SUMMARY_FIRST, CONTEXT, "answer-4.", "mark-rewound"],
        &["mark-y"],
    )?;
    session.close().await
}

async fn failed_threshold(reply: SummaryReply) -> Result<(), String> {
    let (session, mut stream) = threshold(Open::default()).await?;
    session.wire.summary.set(reply);
    over_trigger(&session, ["mark-w", "mark-x"]).await?;
    over_trigger(&session, ["mark-y", "mark-z"]).await?;
    let seen = settled(&mut stream);
    if seen != (1, vec!["failed".to_owned()]) {
        return Err(format!(
            "a {reply:?} summary of one history was tried {} times and settled {:?}",
            seen.0, seen.1
        ));
    }
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &[
            "mark-old", "mark-cut", "mark-w", "mark-x", "mark-y", "mark-z", NEXT,
        ],
        &[SUMMARY],
    )?;
    session.close().await
}

async fn turn_beside(store: bool, summary: bool) -> Result<(Vec<Sent>, Vec<String>), String> {
    let session = Session::started(Open {
        store,
        ..Open::default()
    })
    .await?;
    let ticket = match summary {
        true => Some(session.begin_held().await?),
        false => None,
    };
    let from = session.wire.requests();
    let beside = session.prompt("mark-beside TOOLS", "mark-beside").await?;
    let (events, input) = ended(beside).await?;
    if let Some(ticket) = ticket {
        ticket.cancel();
        let receipt = ticket.receipt().await;
        if receipt.status() != "cancelled" {
            return Err(format!("the held summary ended {}", status(&receipt)));
        }
    }
    let mut seen = vec![format!("input {input}")];
    seen.extend(events.iter().filter_map(|event| {
        let payload: Value = serde_json::from_str(event.payload.get()).ok()?;
        let fields = ["call_index", "model_call_index", "call_id", "tool", "usage"]
            .map(|field| payload[field].to_string());
        Some(format!("{:?} {}", event.kind, fields.join(" ")))
    }));
    let requests = session.wire.turns.read(|turns| turns[from..].to_vec());
    session.close().await?;
    Ok((requests, seen))
}

async fn unchanged_beside(store: bool) -> Result<(), String> {
    let (alone, quiet) = turn_beside(store, false).await?;
    let (beside, seen) = turn_beside(store, true).await?;
    if alone.len() != beside.len() {
        return Err(format!(
            "a running summary changed the turn's requests from {} to {}",
            alone.len(),
            beside.len()
        ));
    }
    for (alone, beside) in alone.iter().zip(&beside) {
        same("a turn beside a running summary", alone, beside)?;
    }
    match quiet.iter().zip(&seen).find(|(quiet, seen)| quiet != seen) {
        Some((quiet, seen)) => Err(format!(
            "a running summary changed the turn's events from {quiet} to {seen}"
        )),
        None if quiet.len() != seen.len() => {
            Err("a running summary changed how many events the turn has".to_owned())
        }
        None => Ok(()),
    }
}

async fn stored_continuation() -> Result<(), String> {
    let session = Session::started(Open {
        store: true,
        ..Open::default()
    })
    .await?;
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    session.ask("mark-full").await?;
    let full = session.wire.last_turn();
    if !full.body["previous_response_id"].is_null() {
        return Err(format!(
            "the first request after an install continues {}",
            full.body["previous_response_id"]
        ));
    }
    ordered(
        &full,
        &["mark-old", "mark-cut", SUMMARY_FIRST, "mark-full"],
        &["answer-"],
    )?;
    session.ask("mark-delta").await?;
    let delta = session.wire.last_turn();
    if delta.body["previous_response_id"] != "resp_3" {
        return Err(format!(
            "the second request after an install continues {}",
            delta.body["previous_response_id"]
        ));
    }
    ordered(&delta, &["mark-delta"], &[SUMMARY, "mark-full"])?;
    session.close().await
}

async fn size_refusal(refusals: u64) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    session.wire.overflows.store(refusals, Ordering::Release);
    let mut refused = session.prompt("mark-refused", "mark-refused").await?;
    while nanocode_sync::StreamExt::next(&mut refused).await.is_some() {}
    let result = refused.await;
    let receipt = ticket.receipt().await;
    if receipt.status() != "cancelled" {
        return Err(format!(
            "a size refusal left the running ticket {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 0, false)?;
    if session.last_installed()?.is_none() {
        return Err(format!("{refusals} size refusals installed nothing"));
    }
    match (refusals, result) {
        (1, Ok(result)) => {
            let input = result
                .usage
                .as_ref()
                .map_or(0, nanocode::TurnUsage::input_tokens);
            if input != TURN_INPUT {
                return Err(format!("the refused turn reports {input} input tokens"));
            }
        }
        (1, Err(error)) => return Err(format!("the refused turn failed: {error}")),
        (_, Ok(_)) => return Err("a turn refused twice completed".to_owned()),
        (_, Err(_)) => {}
    }
    ordered(
        &session.wire.last_turn(),
        &[
            "mark-old",
            "mark-cut",
            CONTEXT,
            "mark-refused",
            SUMMARY_SECOND,
        ],
        &["answer-1.", "answer-2.", SUMMARY_FIRST],
    )?;
    session.flushed().await?;
    let reopened = session.copied().await?;
    reopened.ask(NEXT).await?;
    let stored = reopened.wire.last_turn();
    reopened.close().await?;
    session.ask(NEXT).await?;
    if refusals == 2 {
        ordered(
            &stored,
            &["mark-refused", NEXT, SUMMARY_FIRST],
            &["answer-1.", SUMMARY_SECOND],
        )?;
    } else {
        ordered(
            &stored,
            &["mark-refused", SUMMARY_SECOND, NEXT],
            &["answer-1."],
        )?;
        let what = "a session reopened after a size refusal";
        same(what, &session.wire.last_turn(), &stored)?;
    }
    session.close().await
}

async fn waits_when_full() -> Result<(), String> {
    let (session, mut stream) = threshold(Open {
        window: Some(WINDOW),
        ..Open::default()
    })
    .await?;
    session.wire.input.store(WINDOW, Ordering::Release);
    session.ask("mark-full").await?;
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    session.wire.hold_summary(0);
    let wire = Arc::clone(&session.wire);
    let from = wire.requests();
    let release = async {
        until(|| wire.asked_summaries() == 1).await;
        nanocode_platform::sleep(SETTLED).await;
        let early = wire.requests() != from;
        wire.release_summary();
        early
    };
    let (answer, early) = both(session.ask("mark-waited"), release).await;
    answer?;
    if early {
        return Err("a request that does not fit was sent before the summary".to_owned());
    }
    let events: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    let waited = events
        .iter()
        .find(|event| event.kind == AgentEventKind::CompactionSettled)
        .and_then(|event| serde_json::from_str::<Value>(event.payload.get()).ok())
        .and_then(|payload| payload["waited_ms"].as_u64());
    if waited.is_none_or(|waited| u128::from(waited) < SETTLED.as_millis()) {
        return Err(format!("the receipt reports a wait of {waited:?} ms"));
    }
    ordered(
        &session.wire.last_turn(),
        &["mark-full", SUMMARY_FIRST],
        &["answer-"],
    )?;
    ordered(&session.wire.last_turn(), &["mark-waited"], &[])?;
    session.close().await
}

async fn within<T>(what: &str, work: impl Future<Output = T>) -> Result<T, String> {
    use nanocode_sync::future::{Either, select};
    let (work, late) = (
        std::pin::pin!(work),
        std::pin::pin!(nanocode_platform::sleep(SETTLED)),
    );
    match select(work, late).await {
        Either::Left((done, _)) => Ok(done),
        Either::Right(_) => Err(format!("{what} did not end")),
    }
}

async fn prompt_during_install() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let held = Render::held(RENDERED);
    let ticket = session.begin(Some(&held)).await?;
    held.asked().await;
    within(
        "a setting changed while the host renders",
        session.agent.set_thinking(Thinking::High),
    )
    .await?
    .map_err(failed("effort"))?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let (turn, _) = both(session.prompt("mark-during", "mark-during"), async {
        nanocode_platform::sleep(SETTLED).await;
        held.answer();
    })
    .await;
    let turn = turn?;
    installed(&*ticket.receipt().await)?;
    session.turn_held().await;
    session.flushed().await?;
    let rendered = Open {
        instructions: RENDERED,
        ..session.unchanged()
    };
    let sent = session.wire.last_turn();
    session
        .same_after_crash(&rendered, "mark-during", &sent)
        .await?;
    session.release_turn();
    turn.result().await.map_err(failed("turn during install"))?;
    ordered(
        &sent,
        &["mark-old", "mark-cut", SUMMARY_FIRST, "mark-during"],
        &["answer-"],
    )?;
    ordered(&sent, &[CONTEXT, "mark-during"], &[])?;
    instructed("the turn that waited for the render", &sent, RENDERED)?;
    session.close().await
}

async fn prompt_at_install() -> Result<(), String> {
    let every = (2 * POLL + STAGING + PACE).as_millis() as u64;
    for routed in [false, true] {
        for ahead in 0..=every {
            prompt_beside_install(Duration::from_millis(ahead), 0, routed)
                .await
                .map_err(|error| format!("{ahead} ms, routed {routed}: {error}"))?;
        }
    }
    for polls in 1..STAGED_POLLS {
        prompt_beside_install(POLL + STAGING, polls, true)
            .await
            .map_err(|error| format!("{polls} polls before the install: {error}"))?;
    }
    Ok(())
}

async fn prompt_beside_install(
    ahead: Duration,
    staged_polls: usize,
    routed: bool,
) -> Result<(), String> {
    let session = Session::started(Open {
        staged_polls,
        ..Open::default()
    })
    .await?;
    let held = Render::held(RENDERED);
    session.wire.hold_summary(0);
    let ticket = session.begin(Some(&held)).await?;
    session.ask("mark-tail").await?;
    session.wire.release_summary();
    held.asked().await;
    let (turn, ()) = both(
        async {
            nanocode_platform::sleep(ahead).await;
            match routed {
                true => session.route_held("mark-during").await,
                false => session.hold_turn("mark-during").await,
            }
        },
        async {
            nanocode_platform::sleep(POLL).await;
            held.answer();
        },
    )
    .await;
    let turn = turn?;
    installed(&*ticket.receipt().await)?;
    session.flushed().await?;
    let rendered = Open {
        instructions: RENDERED,
        ..session.unchanged()
    };
    let sent = session.wire.last_turn();
    session
        .same_after_crash(&rendered, "mark-during", &sent)
        .await?;
    session.release_turn();
    turn.result().await.map_err(failed("turn at the install"))?;
    ordered(
        &sent,
        &[
            "mark-old",
            "mark-cut",
            SUMMARY_FIRST,
            CONTEXT,
            "mark-tail",
            "answer-3.",
            "mark-during",
        ],
        &["answer-1.", "answer-2."],
    )?;
    let listed = session.listed().await?;
    if !listed.ends_with(&["mark-tail".to_owned(), "mark-during".to_owned()]) {
        return Err(format!("the log lists the turns {listed:?}"));
    }
    for (before, gone) in [
        ("mark-during", &["mark-during"][..]),
        ("mark-tail", &["mark-tail", "mark-during"][..]),
    ] {
        let (dropped, sent) = session.rewound(before).await?;
        if dropped != gone {
            return Err(format!("a rewind before {before} dropped {dropped:?}"));
        }
        ordered(&sent, &[SUMMARY_FIRST, CONTEXT, "mark-rewound"], gone)?;
    }
    session.close().await
}

async fn queued_behind_durable_install() -> Result<(), String> {
    let session = Session::open(
        MemoryGates::new(),
        Wire::new(),
        Open {
            durable_execution: true,
            ..Open::default()
        },
    )
    .await?;
    session.ask("mark-old").await?;
    session.ask("mark-cut").await?;
    let ticket = session.begin_held().await?;
    let running = session.hold_turn("mark-running").await?;
    let queued = session.prompt("mark-queued", "mark-queued").await?;
    session.release_summary().await;
    session.release_turn();
    running.result().await.map_err(failed("running turn"))?;
    queued.result().await.map_err(failed("queued turn"))?;
    let receipt = within("an install behind a queued turn", ticket.receipt()).await?;
    if !behind_unfinished_turn(&receipt.outcome) {
        return Err(format!(
            "an install behind a queued durable turn ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 1, true)?;
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    session.ask(NEXT).await?;
    ordered(
        &session.wire.last_turn(),
        &["mark-running", "mark-queued", SUMMARY_SECOND, NEXT],
        &["answer-3."],
    )?;
    session.close().await
}

async fn queued_at_install(during_turn: bool, steered: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    let running = match during_turn {
        true => {
            session.wire.hold_tool.store(true, Ordering::Release);
            let turn = session.prompt("mark-running TOOLS", "mark-running").await?;
            until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
            turn
        }
        false => session.hold_turn("mark-running").await?,
    };
    if steered {
        running.steer("mark-steer").await.map_err(failed("steer"))?;
    }
    session.wire.hold_queued.store(true, Ordering::Release);
    let queued = session.prompt("mark-queued", "mark-queued").await?;
    session.release_summary().await;
    session.wire.hold_tool.store(false, Ordering::Release);
    session.release_turn();
    running.result().await.map_err(failed("running turn"))?;
    installed(&*ticket.receipt().await)?;
    session.turn_held().await;
    session.flushed().await?;
    let sent = session.wire.last_turn();
    session
        .same_after_crash(&session.unchanged(), "mark-queued", &sent)
        .await?;
    session.wire.hold_queued.store(false, Ordering::Release);
    queued.result().await.map_err(failed("queued turn"))?;
    ordered(
        &sent,
        &[SUMMARY_FIRST, "mark-running", "mark-queued"],
        &["answer-1.", "answer-2."],
    )?;
    let listed = session.listed().await?;
    if !listed.ends_with(&["mark-running".to_owned(), "mark-queued".to_owned()]) {
        return Err(format!("the log lists the turns {listed:?}"));
    }
    session.same_when_reopened().await?;
    session.close().await
}

async fn refused_transient_fork() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let (child, events) = session
        .agent
        .fork(ForkRequest::latest().transient())
        .await
        .map_err(failed("fork"))?;
    drop(events);
    let asked = session.wire.requests();
    session.wire.overflows.store(2, Ordering::Release);
    let mut turn = child
        .prompt(PromptRequest::new("mark-fork"))
        .await
        .map_err(failed("prompt the fork"))?;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let refused = match turn.await {
        Err(error) => error.to_string(),
        Ok(_) => return Err("a refused turn of a transient fork completed".to_owned()),
    };
    if !refused.contains("context window")
        || count(&events, AgentEventKind::RunFailed) != 1
        || session.wire.requests() != asked + 1
        || session.wire.asked_summaries() != 0
    {
        return Err(format!(
            "a transient fork's size refusal ended {refused} after {} requests",
            session.wire.requests() - asked
        ));
    }
    child.shutdown().await.map_err(failed("shutdown fork"))?;
    session.close().await
}

async fn cancelled_beside_install(answered: Option<Duration>) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let held = Render::held(RENDERED);
    let ticket = session.begin(Some(&held)).await?;
    held.asked().await;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session.prompt("mark-stopped", "mark-stopped").await?;
    nanocode_platform::sleep(SETTLED).await;
    if let Some(ahead) = answered {
        held.answer();
        nanocode_platform::sleep(ahead).await;
    }
    let stopped = within("a cancel beside an install", async {
        turn.cancel().await.map_err(failed("cancel"))?;
        match turn.result().await {
            Err(NanocodeError::TurnCancelled) => Ok(()),
            ended => Err(format!(
                "the cancelled turn ended {:?}",
                ended.map(|result| result.final_message().to_owned())
            )),
        }
    })
    .await?;
    stopped?;
    session.release_turn();
    held.answer();
    installed(&*ticket.receipt().await)?;
    let mut session = session;
    session.open.instructions = RENDERED;
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &["mark-old", "mark-cut", SUMMARY_FIRST, "mark-stopped", NEXT],
        &["answer-"],
    )?;
    ordered(&sent, &[CONTEXT, NEXT], &[])?;
    session.close().await
}

async fn cancelled_at_install() -> Result<(), String> {
    let every = (POLL + STAGING + PACE).as_millis() as u64;
    for ahead in 0..=every {
        cancelled_beside_install(Some(Duration::from_millis(ahead)))
            .await
            .map_err(|error| format!("{ahead} ms after the render: {error}"))?;
    }
    Ok(())
}

async fn unanswered_install(during_turn: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let held = Render::held(RENDERED);
    let ticket = session.begin(Some(&held)).await?;
    held.asked().await;
    let turn = match during_turn {
        true => Some(session.prompt("mark-held", "mark-held").await?),
        false => None,
    };
    nanocode_platform::sleep(SETTLED).await;
    session.flushed().await?;
    session.gates.stop_answering();
    held.answer();
    let receipt = ticket.receipt().await;
    if receipt.status() != "unresolved" {
        return Err(format!(
            "an install the store did not answer ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 1, true)?;
    if let Some(turn) = turn
        && let Ok(result) = turn.result().await
    {
        return Err(format!(
            "a turn behind an unresolved install answered {}",
            result.final_message()
        ));
    }
    nanocode_platform::sleep(SETTLED).await;
    if session.agent.set_thinking(Thinking::High).await.is_ok() {
        return Err("a session with an unresolved install kept running".to_owned());
    }
    let next = if during_turn { "mark-held" } else { NEXT };
    let rendered = Open {
        instructions: RENDERED,
        ..session.unchanged()
    };
    let reopened = session.reopened(session.gates.copied(), rendered).await?;
    if reopened.last_installed()? != Some((ticket.id().to_string(), receipt.usage.clone())) {
        return Err(format!(
            "the unresolved install is reopened as {:?}",
            reopened.last_installed()?
        ));
    }
    reopened.ask(next).await?;
    ordered(
        &reopened.wire.last_turn(),
        &["mark-old", "mark-cut", SUMMARY_FIRST, next],
        &["answer-"],
    )?;
    reopened.close().await
}

async fn failed_turn_folds(tools: bool, compacts: bool) -> Result<(), String> {
    let mut session = Session::started(Open::default()).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    let mut ticket = None;
    if compacts {
        let held = Render::held(RENDERED);
        ticket = Some((session.begin(Some(&held)).await?, held));
        if let Some((_, held)) = &ticket {
            held.asked().await;
        }
        session.open.instructions = RENDERED;
    }
    session.wire.hold_tool.store(tools, Ordering::Release);
    session.wire.failing.store(!tools, Ordering::Release);
    let text = if tools {
        "mark-failed TOOLS"
    } else {
        "mark-failed"
    };
    let turn = session.prompt(text, "mark-failed").await?;
    if let Some((_, held)) = &ticket {
        nanocode_platform::sleep(SETTLED).await;
        held.answer();
    }
    if tools {
        until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
        session.wire.failing.store(true, Ordering::Release);
        session.wire.hold_tool.store(false, Ordering::Release);
    }
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    if let Some((ticket, _)) = &ticket {
        installed(&*ticket.receipt().await)?;
    }
    session.wire.failing.store(false, Ordering::Release);
    session.flushed().await?;
    let refused = session.wire.last_turn();
    let reopened = session.copied().await?;
    session
        .agent
        .set_thinking(Thinking::High)
        .await
        .map_err(failed("effort after a failed turn"))?;
    let budget = session
        .agent
        .context_budget()
        .await
        .map_err(failed("budget after a failed turn"))?;
    if budget.trigger != Some(TRIGGER) {
        return Err(format!("a failed turn left the budget {budget:?}"));
    }
    let mut held = Vec::new();
    for session in [&session, &reopened] {
        let context = session.agent.context().await.map_err(failed("context"))?;
        held.push(serde_json::to_string(context.history()).map_err(failed("encode the context"))?);
    }
    if held[0] != held[1] {
        return Err(format!(
            "after a failed turn the session holds {}, reopened {}",
            held[0], held[1]
        ));
    }
    if let Ok(answer) = session.ask("mark-other").await {
        return Err(format!("a prompt behind a failed turn answered {answer}"));
    }
    let asked = session.wire.requests();
    session.ask(text).await?;
    reopened.ask(text).await?;
    let sent = session.wire.last_turn();
    if session.wire.requests() != asked + 1 {
        return Err(format!(
            "a turn sent again asked {} times",
            session.wire.requests() - asked
        ));
    }
    same("a turn sent again", &refused, &sent)?;
    same(
        "a turn sent again and reopened",
        &sent,
        &reopened.wire.last_turn(),
    )?;
    let kept: &[&str] = match compacts {
        true => &["mark-old", "mark-cut", SUMMARY_FIRST, "mark-failed"],
        false => &["mark-old", "mark-cut", "mark-failed"],
    };
    ordered(&sent, kept, if compacts { &["answer-"] } else { &[] })?;
    instructed("a turn sent again", &sent, session.open.instructions)?;
    if sent.conversation().matches(RESULT).count() != if tools { 2 } else { 0 } {
        return Err(format!(
            "the turn sent again lost a result: {}",
            shown(&sent)
        ));
    }
    session.ask("mark-other").await?;
    instructed(
        "the turn behind a turn sent again",
        &session.wire.last_turn(),
        session.open.instructions,
    )?;
    session.same_when_reopened().await?;
    reopened.close().await?;
    session.close().await
}

async fn noted_across_crashes() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    within(
        "note before prompt",
        session.agent.append_developer_message("mark-note"),
    )
    .await?
    .map_err(failed("note"))?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session.prompt("mark-prompt", "mark-prompt").await?;
    let ack = async {
        while !session.wire.turn_held.load(Ordering::Acquire) {
            let _ = session.agent.acknowledge().await;
            nanocode_platform::sleep(Duration::from_millis(1)).await;
        }
    };
    let ((), ()) = nanocode_sync::future::join(session.turn_held(), ack).await;
    session.flushed().await?;
    for gates in session.gates.crashes() {
        let crashed = session.reopened(gates, session.unchanged()).await?;
        if crashed.agent.interrupted_requests() == ["mark-prompt".to_owned()] {
            crashed.ask("mark-prompt").await?;
            ordered(&crashed.wire.last_turn(), &["mark-prompt"], &[])?;
        }
        crashed.close().await?;
    }
    session.release_turn();
    turn.result().await.map_err(failed("noted turn"))?;
    session.same_when_reopened().await?;
    session.close().await
}

async fn turn_behind_failed(compacts: bool) -> Result<(), String> {
    let mut session = Session::started(Open::default()).await?;
    let mut ticket = None;
    if compacts {
        let asked = session.wire.asked_summaries();
        session.wire.hold_summary(asked);
        ticket = Some(session.begin(Some(&Render::now(RENDERED))).await?);
        session.open.instructions = RENDERED;
    }
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.release_summary().await;
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    if let Some(ticket) = ticket {
        installed(&*ticket.receipt().await)?;
    }
    session.wire.failing.store(false, Ordering::Release);
    session.flushed().await?;
    let reopened = session.copied().await?;
    if let Ok(answer) = session.ask(NEXT).await {
        return Err(format!("a prompt behind a failed turn answered {answer}"));
    }
    for session in [&session, &reopened] {
        let asked = session.wire.requests();
        session
            .runtime
            .prepare_serial_turn_with_status(&session.agent, NEXT)
            .await
            .map_err(failed("prepare the next turn"))?;
        session.ask(NEXT).await?;
        if session.wire.requests() != asked + 1 {
            return Err("the turn behind a failed one ran it again".to_owned());
        }
    }
    let (live, stored) = (session.wire.last_turn(), reopened.wire.last_turn());
    same("the turn behind a failed one", &live, &stored)?;
    instructed(
        "the turn behind a failed one",
        &live,
        session.open.instructions,
    )?;
    match compacts {
        true => ordered(&live, &[SUMMARY_FIRST, "mark-failed", NEXT], &["answer-1."])?,
        false => ordered(&live, &["mark-cut", "mark-failed", NEXT], &[])?,
    }
    reopened.close().await?;
    session.close().await
}

async fn noted_behind_failure() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    session.wire.failing.store(false, Ordering::Release);
    session.flushed().await?;
    let reopened = session.copied().await?;
    for session in [&session, &reopened] {
        within(
            "a note behind a failed turn",
            session.agent.append_developer_message("mark-note"),
        )
        .await?
        .map_err(failed("note"))?;
        session.ask("mark-failed TOOLS").await?;
        ordered(
            &session.wire.last_turn(),
            &["mark-failed", "mark-note"],
            &[],
        )?;
    }
    same(
        "a turn sent again behind a note",
        &session.wire.last_turn(),
        &reopened.wire.last_turn(),
    )?;
    session.same_when_reopened().await?;
    reopened.close().await?;
    session.close().await
}

async fn kept_across_failure(compacts: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let first = match compacts {
        true => {
            let ticket = session.begin_held().await?;
            session.release_summary().await;
            Some(ticket)
        }
        false => None,
    };
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    if let Some(first) = first {
        installed(&*first.receipt().await)?;
    }
    turn.steer("mark-plain")
        .await
        .map_err(failed("plain steer"))?;
    turn.steer_with_id("steer-1".to_owned(), "mark-named")
        .await
        .map_err(failed("named steer"))?;
    let ticket = session.begin_held().await?;
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    session.wire.failing.store(false, Ordering::Release);
    session.ask("mark-failed TOOLS").await?;
    let sent = session.wire.last_turn();
    ordered(&sent, &["mark-failed", "mark-plain", "mark-named"], &[])?;
    session.release_summary().await;
    installed(&*within("a summary behind a failed turn", ticket.receipt()).await?)?;
    session.same_when_reopened().await?;
    session.close().await
}

async fn queued_behind_failed(compacts: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = match compacts {
        true => Some(session.begin_held().await?),
        false => None,
    };
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    let queued = session.prompt("mark-queued", "mark-queued").await?;
    if compacts {
        session.release_summary().await;
    }
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    for turn in [turn, queued] {
        if let Ok(result) = turn.result().await {
            return Err(format!(
                "a turn the provider failed answered {}",
                result.final_message()
            ));
        }
    }
    session.wire.failing.store(false, Ordering::Release);
    if let Some(ticket) = ticket {
        installed(&*ticket.receipt().await)?;
    }
    session.flushed().await?;
    let refused = session.wire.last_turn();
    let reopened = session.copied().await?;
    for text in ["mark-failed TOOLS", "mark-queued"] {
        session.ask(text).await?;
        reopened.ask(text).await?;
        let sent = session.wire.last_turn();
        if text != "mark-queued" {
            same("a turn sent again", &refused, &sent)?;
        }
        same(text, &sent, &reopened.wire.last_turn())?;
    }
    reopened.close().await?;
    session.same_when_reopened().await?;
    session.close().await
}

async fn install_beside_unread_image(during_turn: bool) -> Result<(), String> {
    use nanocode_types_core::{Prompt, UserInput};
    let ask = async |session: &Session| {
        let prompt = Prompt::content([
            UserInput::Text {
                text: "mark-image".to_owned(),
            },
            UserInput::Image {
                image_url: crate::steercarry::HELD_IMAGE.to_owned(),
                detail: None,
            },
        ]);
        session
            .agent
            .prompt(PromptRequest::new(prompt).request_id("mark-image"))
            .await
            .map_err(failed("prompt with an image"))
    };
    let mut session = Session::started(Open::default()).await?;
    let mut ticket = None;
    if during_turn {
        let held = Render::held(RENDERED);
        ticket = Some((session.begin(Some(&held)).await?, held));
        if let Some((_, held)) = &ticket {
            held.asked().await;
        }
        session.open.instructions = RENDERED;
    }
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = ask(&session).await?;
    session
        .agent
        .acknowledge()
        .await
        .map_err(failed("acknowledge"))?;
    if let Some((ticket, held)) = &ticket {
        nanocode_platform::sleep(SETTLED).await;
        held.answer();
        installed(&*ticket.receipt().await)?;
    }
    session.turn_held().await;
    let last = session.last_installed()?;
    let mut unread = 0;
    for gates in session.gates.crashes() {
        let crashed = session.reopened(gates, session.unchanged()).await?;
        if crashed.agent.interrupted_requests() == ["mark-image"]
            && crashed.last_installed()? == last
        {
            unread += 1;
            if !during_turn {
                let ticket = crashed.begin(None).await?;
                installed(&*ticket.receipt().await)?;
            }
            crashed.flushed().await?;
            let reopened = crashed.copied().await?;
            for session in [&crashed, &reopened] {
                ask(session)
                    .await?
                    .result()
                    .await
                    .map_err(failed("answer to an image"))?;
                ordered(&session.wire.last_turn(), &["mark-image"], &[])?;
            }
            same(
                "a prompt beside an install",
                &crashed.wire.last_turn(),
                &reopened.wire.last_turn(),
            )?;
            reopened.close().await?;
            crashed.same_when_reopened().await?;
        }
        crashed.close().await?;
    }
    if unread == 0 {
        return Err("no crash left the prompt unanswered".to_owned());
    }
    session.release_turn();
    turn.result().await.map_err(failed("answer to an image"))?;
    session.close().await
}

async fn failed_tool_turn_retried() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    session.wire.failing.store(false, Ordering::Release);
    session.flushed().await?;
    let reopened = session.copied().await?;
    let live_asked = session.wire.requests();
    let reopened_asked = reopened.wire.requests();
    session.ask("mark-failed TOOLS").await?;
    reopened.ask("mark-failed TOOLS").await?;
    if session.wire.requests() != live_asked + 1 || reopened.wire.requests() != reopened_asked + 1 {
        return Err(format!(
            "retrying a failed tool turn sent {} live and {} reopened requests",
            session.wire.requests() - live_asked,
            reopened.wire.requests() - reopened_asked,
        ));
    }
    let (live, stored) = (session.wire.last_turn(), reopened.wire.last_turn());
    same("a retried tool turn", &live, &stored)?;
    if live.conversation().matches(RESULT).count() != 2 {
        return Err(format!(
            "the retried tool turn lost its tool results: {}",
            shown(&live)
        ));
    }
    reopened.close().await?;
    session.close().await
}

async fn queued_beside_install() -> Result<(), String> {
    let every = (2 * POLL + STAGING + PACE).as_millis() as u64;
    for ahead in 0..=every {
        let session = Session::started(Open::default()).await?;
        let ticket = session.begin_held().await?;
        session.wire.hold_tool.store(true, Ordering::Release);
        let turn = session.prompt("mark-open TOOLS", "mark-open").await?;
        until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
        session.release_summary().await;
        session.wire.hold_tool.store(false, Ordering::Release);
        nanocode_platform::sleep(Duration::from_millis(ahead)).await;
        let queued = within(
            &format!("a prompt {ahead} ms after a turn's tools"),
            session.prompt("mark-queued", "mark-queued"),
        )
        .await??;
        turn.result().await.map_err(failed("running turn"))?;
        installed(&*ticket.receipt().await)?;
        queued.result().await.map_err(failed("queued turn"))?;
        ordered(
            &session.wire.last_turn(),
            &[SUMMARY_FIRST, "mark-open", "mark-queued"],
            &["answer-1.", "answer-2."],
        )?;
        session.close().await?;
    }
    Ok(())
}

async fn ready_after_rejected_start() -> Result<(), String> {
    let session = Session::started(Open {
        acknowledge_started: true,
        ..Open::default()
    })
    .await?;
    let ticket = session.begin_held().await?;
    session.gates.refuse_next_append();
    session.gates.fault_next(nanocode_gatelog::Fault::Before);
    let rejected = session.prompt("mark-rejected", "mark-rejected").await?;
    if !matches!(
        rejected.result().await,
        Err(NanocodeError::Backend { source, .. })
            if matches!(source.downcast_ref(), Some(StoreError::NotCommitted(_)))
    ) {
        return Err("the prompt write was not refused".to_owned());
    }
    session.wire.release_summary();
    installed(&*ticket.receipt().await)?;
    session.close().await
}

async fn ready_behind_failed_turn() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-failed TOOLS", "mark-failed").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.failing.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a turn the provider failed answered {}",
            result.final_message()
        ));
    }
    session.release_summary().await;
    let receipt = within("a summary behind a failed turn", ticket.receipt()).await?;
    if !behind_unfinished_turn(&receipt.outcome) {
        return Err(format!(
            "a summary ready behind a failed turn ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 1, true)?;
    let refused = session.agent.begin_compaction(None).await;
    if !matches!(
        refused,
        Err(NanocodeError::CompactionRefused(
            CompactionRefusal::UnfinishedTurn
        ))
    ) || session.wire.asked_summaries() != 1
    {
        return Err(format!(
            "a compaction behind a failed turn asked for {} summaries",
            session.wire.asked_summaries()
        ));
    }
    session.flushed().await?;
    let reopened = session.copied().await?;
    let asked = reopened.wire.requests();
    reopened.ask("mark-failed TOOLS").await?;
    let sent = reopened.wire.last_turn();
    if reopened.wire.requests() != asked + 1 || sent.conversation().matches(RESULT).count() != 2 {
        return Err(format!(
            "the failed turn lost its tool results: {}",
            shown(&sent)
        ));
    }
    reopened.close().await?;
    session.close().await
}

async fn reopened_in_turn(during_tool: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.hold_tool.store(during_tool, Ordering::Release);
    session
        .wire
        .hold_answer
        .store(!during_tool, Ordering::Release);
    let turn = session.prompt("mark-open TOOLS", "mark-open").await?;
    match during_tool {
        true => until(|| session.wire.tool_held.load(Ordering::Acquire)).await,
        false => session.turn_held().await,
    }
    session.flushed().await?;
    let reopened = session.copied().await?;
    session.wire.hold_tool.store(false, Ordering::Release);
    session.wire.hold_answer.store(false, Ordering::Release);
    turn.result().await.map_err(failed("first turn"))?;
    let ticket = reopened.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    reopened.ask("mark-open TOOLS").await?;
    ordered(
        &reopened.wire.last_turn(),
        &["mark-old", "mark-cut", CONTEXT, "mark-open", SUMMARY_FIRST],
        &["answer-1.", "answer-2."],
    )?;
    reopened.same_when_reopened().await?;
    reopened.close().await?;
    session.close().await
}

const fn behind_unfinished_turn(outcome: &CompactionOutcome) -> bool {
    matches!(
        outcome,
        CompactionOutcome::Failed(CompactionFailure::Install(
            NanocodeError::CompactionRefused(CompactionRefusal::UnfinishedTurn)
        ))
    )
}

async fn overtaken_threshold() -> Result<(), String> {
    let (session, mut stream) = threshold(Open::default()).await?;
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask("mark-w").await?;
    session.wire.hold_summary(0);
    session.wire.failing.store(true, Ordering::Release);
    if session.ask("mark-x").await.is_ok() {
        return Err("a turn the provider failed answered".to_owned());
    }
    session.release_summary().await;
    session.wire.failing.store(false, Ordering::Release);
    let first = settled(&mut stream);
    if first != (1, vec!["failed".to_owned()]) {
        return Err(format!(
            "a summary the failed turn overtook settled {first:?}"
        ));
    }
    session.ask("mark-x").await?;
    session.ask("mark-y").await?;
    nanocode_platform::sleep(SETTLED).await;
    let second = settled(&mut stream);
    if second != (1, vec!["installed".to_owned()]) {
        return Err(format!(
            "the turn behind a turn sent again settled {second:?}"
        ));
    }
    let sent = session.same_when_reopened().await?;
    ordered(
        &sent,
        &["mark-w", "mark-x", CONTEXT, "mark-y", SUMMARY_SECOND, NEXT],
        &["answer-3.", SUMMARY_FIRST],
    )?;
    session.close().await
}

async fn rendered_instructions(during_turn: bool) -> Result<(), String> {
    let mut session = Session::started(Open::default()).await?;
    let ticket = match during_turn {
        true => {
            session.wire.hold_tool.store(true, Ordering::Release);
            let turn = session.prompt("mark-tools TOOLS", "mark-tools").await?;
            until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
            let ticket = session.begin(Some(&Render::now(RENDERED))).await?;
            nanocode_platform::sleep(SETTLED).await;
            session.wire.hold_tool.store(false, Ordering::Release);
            turn.result().await.map_err(failed("turn"))?;
            ticket
        }
        false => session.begin(Some(&Render::now(RENDERED))).await?,
    };
    installed(&*ticket.receipt().await)?;
    session.ask("mark-a").await?;
    let sent = session.wire.last_turn();
    instructed("a turn after a rendered install", &sent, RENDERED)?;
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    session.ask("mark-b").await?;
    let sent = session.wire.last_turn();
    instructed("a turn after the next install", &sent, RENDERED)?;
    let (child, events) = session
        .agent
        .fork(ForkRequest::latest())
        .await
        .map_err(failed("fork"))?;
    drop(events);
    for mark in ["mark-fork", "mark-again"] {
        child
            .prompt(PromptRequest::new(mark))
            .await
            .map_err(failed(mark))?
            .result()
            .await
            .map_err(failed(mark))?;
        instructed("a fork's turn", &session.wire.last_turn(), RENDERED)?;
        let ticket = child
            .begin_compaction(None)
            .await
            .map_err(failed("begin in the fork"))?
            .ok_or("the fork found nothing to compact")?;
        installed(&*ticket.receipt().await)?;
    }
    child.shutdown().await.map_err(failed("shutdown fork"))?;
    let ticket = session.begin(Some(&Render::now(RENDERED_AGAIN))).await?;
    installed(&*ticket.receipt().await)?;
    session.open.instructions = RENDERED_AGAIN;
    let sent = session.same_when_reopened().await?;
    instructed("a turn after another render", &sent, RENDERED_AGAIN)?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Repin {
    Rendered,
    Opened,
    Overflow,
}

async fn changed_instructions(repin: Repin) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.flushed().await?;
    let changed = Open {
        instructions: REOPENED,
        ..session.unchanged()
    };
    let mut reopened = session.reopened(session.gates.copied(), changed).await?;
    session.close().await?;
    reopened.ask("mark-noticed").await?;
    ordered(&reopened.wire.last_turn(), &["mark-noticed", CHANGED], &[])?;
    reopened.same_after("mark-told").await?;
    match repin {
        Repin::Rendered | Repin::Opened => {
            if repin == Repin::Rendered {
                reopened.host.edit(RENDERED);
            }
            let ticket = reopened.begin(None).await?;
            installed(&*ticket.receipt().await)?;
        }
        Repin::Overflow => reopened.wire.overflows.store(1, Ordering::Release),
    }
    let text = match repin {
        Repin::Rendered => RENDERED,
        Repin::Opened | Repin::Overflow => REOPENED,
    };
    reopened.ask("mark-repinned").await?;
    let sent = reopened.wire.last_turn();
    instructed("the turn after an install that re-pins", &sent, text)?;
    ordered(&sent, &["mark-noticed", "mark-repinned"], &["answer-"])?;
    reopened.open.instructions = text;
    let sent = reopened.same_when_reopened().await?;
    instructed("a turn reopened after a re-pin", &sent, text)?;
    reopened.close().await
}

async fn crash_before_the_prompt() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session.prompt("mark-prompt", "mark-prompt").await?;
    session.turn_held().await;
    session.flushed().await?;
    let sent = session.wire.last_turn();
    session
        .same_after_crash(&session.unchanged(), "mark-prompt", &sent)
        .await?;
    session.release_turn();
    turn.result().await.map_err(failed("first turn"))?;
    ordered(&sent, &["mark-cut", SUMMARY_FIRST, "mark-prompt"], &[])?;
    ordered(&sent, &[CONTEXT, "mark-prompt"], &[])?;
    session.close().await
}

async fn gated_attempts(finish: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let asked = Arc::new(Atom::new(Vec::<AttemptBoundary>::new()));
    let record = Arc::clone(&asked);
    let gate: BeforeAttempt = Arc::new(move |boundary| {
        record.update(|asked| asked.push(boundary.clone()));
        let decision = match finish {
            true => AttemptDecision::Finish,
            false => AttemptDecision::Continue,
        };
        Box::pin(async move { Some((boundary, decision)) })
    });
    session
        .agent
        .set_compaction_gate(Some(gate))
        .map_err(failed("gate"))?;
    let ticket = session.begin(None).await?;
    session.ask("mark-ungated").await?;
    let receipt = ticket.receipt().await;
    let expected = if finish { "cancelled" } else { "installed" };
    if receipt.status() != expected {
        return Err(format!("a gated ticket ended {}", status(&receipt)));
    }
    spent(&receipt, u64::from(!finish), true)?;
    let sent = session.wire.asked_summaries();
    let id = ticket.id().to_string();
    let attempts = asked.get();
    if sent != usize::from(!finish)
        || !matches!(attempts.as_slice(), [asked] if asked.attempt == 1 && asked.request_id == id)
    {
        return Err(format!(
            "the ticket's gate was asked {attempts:?} and {sent} requests were sent"
        ));
    }
    session.close().await
}

async fn summary_prefix(model: Model) -> Result<(), String> {
    let session = Session::started(Open {
        model,
        ..Open::default()
    })
    .await?;
    let opened = session.unchanged();
    let turn = session.hold_turn("mark-held").await?;
    let during = session.asked_for_summary().await?;
    let live = session.wire.last_turn();
    extends("a summary request during a turn", &during, &live)?;
    same_profile("a summary request during a turn", &during, &live)?;
    if during.input().len() != live.input().len() + 1 {
        return Err(format!(
            "a summary request during a turn adds {} items to it",
            during.input().len() - live.input().len()
        ));
    }
    session.release_turn();
    turn.result().await.map_err(failed("held turn"))?;
    let idle = session.asked_for_summary().await?;
    extends("an idle summary request", &idle, &live)?;
    same_profile("an idle summary request", &idle, &live)?;
    session.flushed().await?;
    let reopened = session.copied().await?;
    same(
        "a reopened session's summary request",
        &idle,
        &reopened.asked_for_summary().await?,
    )?;
    reopened.close().await?;
    for (changed, open) in [
        (
            "instructions",
            Open {
                instructions: REOPENED,
                ..opened.clone()
            },
        ),
        (
            "tools",
            Open {
                audit: true,
                ..opened.clone()
            },
        ),
        (
            "effort",
            Open {
                thinking: Some(Thinking::Low),
                ..opened.clone()
            },
        ),
        (
            "settings",
            Open {
                instructions: REOPENED,
                user_settings: Some(false),
                ..opened.clone()
            },
        ),
    ] {
        let reopened = session.reopened(session.gates.copied(), open).await?;
        let what = format!("a summary request reopened with other {changed}");
        let summary = reopened.asked_for_summary().await?;
        extends(&what, &summary, &live)?;
        same_profile(&what, &summary, &live)?;
        if changed == "settings" || changed == "instructions" {
            let ticket = reopened.begin(None).await?;
            installed(&*ticket.receipt().await)?;
            reopened.ask(NEXT).await?;
            let sent = reopened.wire.last_turn();
            let prefix = sent.input()[..2]
                .iter()
                .map(Value::to_string)
                .collect::<String>();
            if !prefix.contains(REOPENED) || prefix.contains(OPENED) {
                return Err(format!(
                    "an install after a reopen with other {changed} sends {prefix} before {}",
                    shown(&sent)
                ));
            }
        }
        reopened.close().await?;
    }
    session.ask(NEXT).await?;
    let next = session.wire.last_turn();
    let shared = idle.input().len() - 1;
    if next.input().get(..shared) != idle.input().get(..shared) {
        return Err("a cancelled summary changed the next request".to_owned());
    }
    session.close().await
}

async fn reopened_on_another_login(first: Login, second: Login) -> Result<(), String> {
    let session = Session::started(Open {
        login: first,
        ..Open::default()
    })
    .await?;
    session.flushed().await?;
    let open = Open {
        login: second,
        ..session.unchanged()
    };
    let reopened = session.reopened(session.gates.copied(), open).await?;
    let ticket = reopened.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    let summary = reopened.wire.last_summary();
    reopened.ask(NEXT).await?;
    let next = reopened.wire.last_turn();
    let signed = json!(summary.routing).to_string();
    if summary.routing != next.routing
        || !signed.contains(second.name())
        || signed.contains(first.name())
    {
        return Err(format!(
            "the first summary on {second:?} after {first:?} is signed {signed}, the next turn {}",
            json!(next.routing)
        ));
    }
    reopened.close().await?;
    session.close().await
}

async fn over_the_window() -> Result<(), String> {
    let session = Session::fresh(Open {
        window: Some(TINY_WINDOW),
        ..Open::default()
    })
    .await?;
    session.ask("mark-old").await?;
    session.wire.batches.store(ROUNDS, Ordering::Release);
    session.ask("mark-rounds").await?;
    let (rounds, paid) = (session.wire.requests(), session.wire.asked_summaries());
    if rounds as u64 <= ROUNDS || paid == 0 || paid > rounds {
        return Err(format!(
            "{rounds} requests over the window paid for {paid} summaries"
        ));
    }
    session.close().await
}

async fn compacted_after_a_refusal() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.overflows.store(2, Ordering::Release);
    if session.ask("mark-refused").await.is_ok() {
        return Err("a turn refused twice completed".to_owned());
    }
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    let paid = session.wire.asked_summaries();
    session.ask(NEXT).await?;
    if session.wire.asked_summaries() != paid {
        return Err("the turn after an idle install compacted again".to_owned());
    }
    ordered(
        &session.wire.last_turn(),
        &["mark-refused", SUMMARY_SECOND, NEXT],
        &["answer-", SUMMARY_FIRST],
    )?;
    session.close().await
}

async fn refused_after_an_install() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    session.ask("mark-between").await?;
    let last = session.last_installed()?;
    session.wire.overflows.store(1, Ordering::Release);
    session.ask("mark-refused").await?;
    let moved = session.last_installed()?;
    if last.is_none() || moved.is_none() || moved == last {
        return Err(format!(
            "an overflow ticket left the last install at {moved:?} after {last:?}"
        ));
    }
    session.same_when_reopened().await?;
    session.close().await
}

async fn deadline_in_turn() -> Result<(), String> {
    let session = Session::started(Open {
        model: Model::Astra63,
        thinking: Some(Thinking::Persistent),
        ..Open::default()
    })
    .await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let turn = session.prompt("mark-tools TOOLS", "mark-tools").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    let before = session.wire.last_turn().deadlines();
    let ticket = session.begin(None).await?;
    nanocode_platform::sleep(Duration::from_mins(2)).await;
    session.wire.hold_turn.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    session.turn_held().await;
    installed(&*ticket.receipt().await)?;
    let sent = session.wire.last_turn();
    let after = sent.deadlines();
    if after.len() != 1 || before.last() != after.last() {
        return Err(format!(
            "an install in a turn moved its deadline from {before:?} to {after:?}"
        ));
    }
    session.flushed().await?;
    session
        .same_after_crash(&session.unchanged(), "mark-tools TOOLS", &sent)
        .await?;
    session.release_turn();
    turn.result().await.map_err(failed("turn"))?;
    session.close().await
}

async fn installed_in_turn(session: &Session, id: &str) -> Result<(), String> {
    session.wire.hold_answer.store(true, Ordering::Release);
    let turn = session.prompt(&format!("{id} TOOLS"), id).await?;
    session.turn_held().await;
    let ticket = session.begin(None).await?;
    nanocode_platform::sleep(SETTLED).await;
    turn.steer("mark-steer").await.map_err(failed("steer"))?;
    session.wire.hold_answer.store(false, Ordering::Release);
    turn.result().await.map_err(failed(id))?;
    installed(&*ticket.receipt().await)?;
    ordered(
        &session.wire.last_turn(),
        &[id, SUMMARY_FIRST, "mark-steer"],
        &[RESULT],
    )?;
    session.ask("mark-later").await?;
    if let Ok((dropped, sent)) = session.rewound(id).await {
        return Err(format!(
            "a rewind to {id}, whose prompt is in the summary, dropped {dropped:?} and sends {}",
            shown(&sent)
        ));
    }
    let (dropped, sent) = session.rewound("mark-later").await?;
    if dropped != ["mark-later"] {
        return Err(format!("a rewind to the later turn dropped {dropped:?}"));
    }
    ordered(
        &sent,
        &[SUMMARY_FIRST, "mark-steer", "mark-rewound"],
        &["mark-later"],
    )?;
    session.same_when_reopened().await.map(drop)
}

async fn two_queued(during_first: bool) -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    let ticket = session.begin_held().await?;
    let mut turns = vec![session.hold_turn("mark-last").await?];
    let queued = ["mark-last", "mark-first", "mark-second"];
    turns.push(session.prompt("mark-first TOOLS", "mark-first").await?);
    turns.push(session.prompt("mark-second", "mark-second").await?);
    if during_first {
        session.wire.hold_tool.store(true, Ordering::Release);
        session.release_turn();
        until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    }
    session.release_summary().await;
    session.release_turn();
    session.wire.hold_tool.store(false, Ordering::Release);
    for turn in turns {
        turn.result().await.map_err(failed("queued turn"))?;
    }
    installed(&*ticket.receipt().await)?;
    session.flushed().await?;
    let listed = session.listed().await?;
    if !listed.ends_with(&queued.map(str::to_owned)) {
        return Err(format!("the log lists the turns {listed:?}"));
    }
    session.close().await
}

async fn first_turn() -> Result<(), String> {
    let session = Session::fresh(Open::default()).await?;
    installed_in_turn(&session, "mark-first").await?;
    session.close().await
}

async fn resumed_turn() -> Result<(), String> {
    let session = Session::started(Open::default()).await?;
    session.wire.hold_answer.store(true, Ordering::Release);
    let turn = session.prompt("mark-open TOOLS", "mark-open").await?;
    session.turn_held().await;
    session.flushed().await?;
    let reopened = session.copied().await?;
    session.wire.hold_answer.store(false, Ordering::Release);
    turn.result().await.map_err(failed("first turn"))?;
    session.close().await?;
    installed_in_turn(&reopened, "mark-open").await?;
    reopened.close().await
}

type Case = (
    &'static str,
    fn() -> Pin<Box<dyn Future<Output = Result<(), String>>>>,
);

const CASES: &[Case] = &[
    ("tail after 0 turns", || Box::pin(tail(0))),
    ("tail after 1 turn", || Box::pin(tail(1))),
    ("tail after 2 turns", || Box::pin(tail(2))),
    ("turn open at the cut", || Box::pin(turn_open_at_cut())),
    ("ready at a turn's end", || {
        Box::pin(ready_at_turn_end(Beside::Nothing))
    }),
    ("ready at a turn's end with a note", || {
        Box::pin(ready_at_turn_end(Beside::Message))
    }),
    ("ready at a turn's end with a prompt", || {
        Box::pin(ready_at_turn_end(Beside::Prompt))
    }),
    ("ready when idle", || Box::pin(idle_beside(Beside::Nothing))),
    ("ready when idle with a note", || {
        Box::pin(idle_beside(Beside::Message))
    }),
    ("ready when idle with a prompt", || {
        Box::pin(idle_beside(Beside::Prompt))
    }),
    ("stale history", || Box::pin(stale_history())),
    ("provider refusal", || Box::pin(failure(Failure::Refused))),
    ("policy violation", || Box::pin(violation(false))),
    ("policy violation during a turn", || {
        Box::pin(violation(true))
    }),
    ("empty summary", || Box::pin(failure(Failure::Empty))),
    ("cancelled", || Box::pin(failure(Failure::Cancelled))),
    ("cancelled when ready", || {
        Box::pin(failure(Failure::CancelledReady))
    }),
    ("stopped while preparing", || {
        Box::pin(stopped_while_preparing())
    }),
    ("local summary", || Box::pin(local_summary())),
    ("two thresholds", || Box::pin(two_thresholds())),
    ("threshold beside turns", || {
        Box::pin(threshold_beside_turns())
    }),
    ("refused threshold", || {
        Box::pin(failed_threshold(SummaryReply::Refused))
    }),
    ("empty threshold", || {
        Box::pin(failed_threshold(SummaryReply::Empty))
    }),
    ("beside a replayed turn", || {
        Box::pin(unchanged_beside(false))
    }),
    ("beside a stored turn", || Box::pin(unchanged_beside(true))),
    ("stored continuation", || Box::pin(stored_continuation())),
    ("size refusal", || Box::pin(size_refusal(1))),
    ("two size refusals", || Box::pin(size_refusal(2))),
    ("size refusal in a transient fork", || {
        Box::pin(refused_transient_fork())
    }),
    ("size refusal and a compaction", || {
        Box::pin(compacted_after_a_refusal())
    }),
    ("full window", || Box::pin(waits_when_full())),
    ("over the window", || Box::pin(over_the_window())),
    ("deadline in a turn", || Box::pin(deadline_in_turn())),
    ("two queued prompts", || Box::pin(two_queued(false))),
    ("a queued prompt behind a started one", || {
        Box::pin(two_queued(true))
    }),
    ("size refusal after an install", || {
        Box::pin(refused_after_an_install())
    }),
    ("first turn", || Box::pin(first_turn())),
    ("resumed turn", || Box::pin(resumed_turn())),
    ("prompt during an install", || {
        Box::pin(prompt_during_install())
    }),
    ("prompt at an install", || Box::pin(prompt_at_install())),
    ("queued behind a durable install", || {
        Box::pin(queued_behind_durable_install())
    }),
    ("queued at an install", || {
        Box::pin(queued_at_install(false, false))
    }),
    ("queued at an install in a turn", || {
        Box::pin(queued_at_install(true, false))
    }),
    ("queued behind a steer at an install", || {
        Box::pin(queued_at_install(false, true))
    }),
    ("cancel while the host renders", || {
        Box::pin(cancelled_beside_install(None))
    }),
    ("cancel at an install", || Box::pin(cancelled_at_install())),
    ("unanswered install", || Box::pin(unanswered_install(false))),
    ("unanswered install in a turn", || {
        Box::pin(unanswered_install(true))
    }),
    ("failed turn", || Box::pin(failed_turn_folds(false, false))),
    ("failed tool turn", || {
        Box::pin(failed_turn_folds(true, false))
    }),
    ("failed turn behind an install", || {
        Box::pin(failed_turn_folds(false, true))
    }),
    ("failed tool turn behind an install", || {
        Box::pin(failed_turn_folds(true, true))
    }),
    ("another turn behind a failed one", || {
        Box::pin(turn_behind_failed(false))
    }),
    ("another turn behind a failed one with an install", || {
        Box::pin(turn_behind_failed(true))
    }),
    ("queued behind a failed turn", || {
        Box::pin(queued_behind_failed(false))
    }),
    ("queued behind a failed turn with an install", || {
        Box::pin(queued_behind_failed(true))
    }),
    ("install beside an unread image", || {
        Box::pin(install_beside_unread_image(false))
    }),
    ("install beside an unread image in its turn", || {
        Box::pin(install_beside_unread_image(true))
    }),
    ("note behind a failed turn", || {
        Box::pin(noted_behind_failure())
    }),
    ("note behind a prompt across crashes", || {
        Box::pin(noted_across_crashes())
    }),
    ("steers and a summary across a failed turn", || {
        Box::pin(kept_across_failure(false))
    }),
    (
        "steers and a summary across a failed turn with an install",
        || Box::pin(kept_across_failure(true)),
    ),
    ("threshold behind a failed turn", || {
        Box::pin(overtaken_threshold())
    }),
    ("reopened in a turn", || Box::pin(reopened_in_turn(false))),
    ("reopened in a tool call", || {
        Box::pin(reopened_in_turn(true))
    }),
    ("a failed tool turn sent again", || {
        Box::pin(failed_tool_turn_retried())
    }),
    ("queued beside an install in a turn", || {
        Box::pin(queued_beside_install())
    }),
    ("ready after a rejected start", || {
        Box::pin(ready_after_rejected_start())
    }),
    ("ready behind a failed turn", || {
        Box::pin(ready_behind_failed_turn())
    }),
    ("rendered instructions", || {
        Box::pin(rendered_instructions(false))
    }),
    ("rendered instructions in a turn", || {
        Box::pin(rendered_instructions(true))
    }),
    ("changed instructions and a render", || {
        Box::pin(changed_instructions(Repin::Rendered))
    }),
    ("changed instructions and an install", || {
        Box::pin(changed_instructions(Repin::Opened))
    }),
    ("changed instructions and a size refusal", || {
        Box::pin(changed_instructions(Repin::Overflow))
    }),
    ("crash before a prompt's answer", || {
        Box::pin(crash_before_the_prompt())
    }),
    ("gated attempts", || Box::pin(gated_attempts(false))),
    ("gate finishes", || Box::pin(gated_attempts(true))),
    ("reopened on the plan", || {
        let plan = Login::Plan("account-a");
        Box::pin(reopened_on_another_login(Login::Key("sk-sim"), plan))
    }),
    ("reopened on a key", || {
        let plan = Login::Plan("account-a");
        Box::pin(reopened_on_another_login(plan, Login::Key("sk-sim")))
    }),
    ("reopened on another plan account", || {
        let logins = [Login::Plan("account-a"), Login::Plan("account-b")];
        Box::pin(reopened_on_another_login(logins[0], logins[1]))
    }),
    ("summary prefix with effort updates", || {
        Box::pin(summary_prefix(Model::Sol62))
    }),
    ("summary prefix without effort updates", || {
        Box::pin(summary_prefix(Model::Luna))
    }),
];

pub(crate) fn run_checks(
    seed: u64,
    mutation: CodexCompactionMutation,
) -> Result<(u64, CodexCompactionStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = CodexCompactionStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for (name, case) in CASES.iter().chain(overflow::CASES) {
        let label = format!("codex_compaction {name}");
        stats.cases += 1;
        match epoch(seed, &clock, &label, case()) {
            (Ended::Finished, Some(Ok(()))) => {
                digest = fnv(digest, format!("{name} {}", clock.now_ns()).as_bytes());
            }
            (Ended::Finished, Some(Err(error))) => wrong.push(format!("{label}: {error}")),
            (ended, _) => wrong.push(format!("{label}: ended {ended:?} without a result")),
        }
    }
    CodexCompactionMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}
