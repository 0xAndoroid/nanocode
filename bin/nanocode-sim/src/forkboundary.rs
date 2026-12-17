use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ClaudeClient, ForkRequest, Nanocode, NanocodeError, PromptRequest, Tools,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    gates::{ClaudeFold, PiFold},
    pi::{AnthropicEndpoint, Pi, PiBuilder, PiExtract, PiHarness},
};
use nanocode_gatelog::{Codec, GateStore, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::{FNV_OFFSET, fnv},
    sqlstore::SimSql,
    steercarry::{epoch, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000f0b0da78";
const CUT_CHILD: &str = "0190f5a2-7c1e-7000-8000-0000f0b0da79";
const RECUT_CHILD: &str = "0190f5a2-7c1e-7000-8000-0000f0b0da7a";
const TOOL: &str = "probe";
const BASE_URL: &str = "http://model.sim/v1";
const PI_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const KEEP: &str = "KEEPMARK read the ledger";
const KEEP_MARK: &str = "KEEPMARK";
const ANSWER: &str = "ANSWERMARK the ledger balances";
const ANSWER_MARK: &str = "ANSWERMARK";
const CANCEL: &str = "CANCELMARK probe the ledger";
const CANCEL_MARK: &str = "CANCELMARK";
const END: &str = "ENDMARK probe the ledger";
const END_MARK: &str = "ENDMARK";
const FAIL: &str = "FAILMARK probe the ledger";
const FAIL_MARK: &str = "FAILMARK";
const RESULT: &str = "TOOLMARK probed";
const RESULT_MARK: &str = "TOOLMARK";
const FORK: &str = "FORKMARK keep the cache warm";
const FORK_MARK: &str = "FORKMARK";
const NEXT: &str = "NEXTMARK what changed";
const NEXT_MARK: &str = "NEXTMARK";
const SUMMARY: &str = "SUMMARYMARK the ledger was read";
const SUMMARY_MARK: &str = "SUMMARYMARK";
const SUMMARIZE: &str = "context summarization assistant";
const DONE: &str = "done";
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForkBoundaryMutation {
    #[default]
    None,
    FactsCancelledTurnUnforkable,
    PiCancelledTurnUnforkable,
    CompactableForkOrdinary,
    PiToolOnlyEndUnrecorded,
    FactsFailedTurnForkable,
    ClaudeCompactableSeedLive,
}

impl ForkBoundaryMutation {
    pub const ALL: &'static [Self] = &[
        Self::FactsCancelledTurnUnforkable,
        Self::PiCancelledTurnUnforkable,
        Self::CompactableForkOrdinary,
        Self::PiToolOnlyEndUnrecorded,
        Self::FactsFailedTurnForkable,
        Self::ClaudeCompactableSeedLive,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FactsCancelledTurnUnforkable => "facts_cancelled_turn_unforkable",
            Self::PiCancelledTurnUnforkable => "pi_cancelled_turn_unforkable",
            Self::CompactableForkOrdinary => "compactable_fork_ordinary",
            Self::PiToolOnlyEndUnrecorded => "pi_tool_only_end_unrecorded",
            Self::FactsFailedTurnForkable => "facts_failed_turn_forkable",
            Self::ClaudeCompactableSeedLive => "claude_compactable_seed_live",
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|entry| entry.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|entry| entry.name() == raw)
    }

    fn apply(self) {
        nanocode_durability_core::sim::mutate(match self {
            Self::FactsCancelledTurnUnforkable => {
                nanocode_durability_core::sim::Mutation::CancelledTurnUnforkable
            }
            Self::CompactableForkOrdinary => {
                nanocode_durability_core::sim::Mutation::CompactableForkOrdinary
            }
            Self::FactsFailedTurnForkable => {
                nanocode_durability_core::sim::Mutation::FailedTurnForkable
            }
            _ => nanocode_durability_core::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiCancelledTurnUnforkable => {
                nanocode_backend_pi::sim::Mutation::CancelledTurnUnforkable
            }
            Self::PiToolOnlyEndUnrecorded => {
                nanocode_backend_pi::sim::Mutation::ToolOnlyEndUnrecorded
            }
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
        nanocode::claude::sim::mutate(match self {
            Self::ClaudeCompactableSeedLive => nanocode::claude::sim::Mutation::CompactableSeedLive,
            _ => nanocode::claude::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ForkBoundaryStats {
    pub cases: u64,
    pub forks: u64,
    pub cuts: u64,
    pub refused_cuts: u64,
    pub model_calls: u64,
    pub known_defects: u64,
}

impl ForkBoundaryStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.forks += other.forks;
        self.cuts += other.cuts;
        self.refused_cuts += other.refused_cuts;
        self.model_calls += other.model_calls;
        self.known_defects += other.known_defects;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
    Pi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Store {
    Gates,
    Snapshotless,
    Sql,
}

impl Store {
    const fn of(backend: Backend) -> &'static [Self] {
        match backend {
            Backend::Claude => &[Self::Gates, Self::Snapshotless, Self::Sql],
            _ => &[Self::Gates, Self::Sql],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Cancelled,
    AnsweredThenCancelled,
    CancelledInTool,
    CancelledThenCompacted,
    EndedAfterTools,
    FailedLast,
}

impl Shape {
    const fn expected(self) -> &'static [&'static str] {
        match self {
            Self::Cancelled => &[CANCEL_MARK, RESULT_MARK],
            Self::AnsweredThenCancelled => &[KEEP_MARK, ANSWER_MARK, CANCEL_MARK, RESULT_MARK],
            Self::CancelledInTool => &[KEEP_MARK, ANSWER_MARK, CANCEL_MARK],
            Self::CancelledThenCompacted => &[SUMMARY_MARK, ANSWER_MARK, CANCEL_MARK, RESULT_MARK],
            Self::EndedAfterTools => &[END_MARK, RESULT_MARK],
            Self::FailedLast => &[KEEP_MARK, ANSWER_MARK, FAIL_MARK, RESULT_MARK],
        }
    }

    const fn answered(self) -> bool {
        !matches!(self, Self::Cancelled | Self::EndedAfterTools)
    }

    const fn provable(self) -> bool {
        matches!(
            self,
            Self::AnsweredThenCancelled | Self::EndedAfterTools | Self::FailedLast
        )
    }

    const fn holds_tool(self) -> bool {
        matches!(self, Self::CancelledInTool | Self::EndedAfterTools)
    }

    const fn of(backend: Backend) -> &'static [Self] {
        match backend {
            Backend::Pi => &[
                Self::Cancelled,
                Self::AnsweredThenCancelled,
                Self::CancelledInTool,
                Self::CancelledThenCompacted,
                Self::EndedAfterTools,
                Self::FailedLast,
            ],
            _ => &[
                Self::Cancelled,
                Self::AnsweredThenCancelled,
                Self::CancelledInTool,
                Self::EndedAfterTools,
                Self::FailedLast,
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reopen {
    Closed,
    Live,
}

enum Medium {
    Gates(Arc<MemoryGates>),
    Sql(SimSql),
}

enum Reply {
    Tool,
    Text(&'static str),
    Rejected,
}

#[derive(Default)]
struct Wire {
    calls: AtomicU64,
    effects: AtomicU64,
    bodies: Atom<Vec<String>>,
    held: AtomicBool,
    hold_tool: AtomicBool,
    running: AtomicBool,
    released: AtomicBool,
    stage: Atom<&'static str>,
}

fn last_prompt(body: &str) -> Option<&'static str> {
    [
        KEEP_MARK,
        CANCEL_MARK,
        END_MARK,
        FAIL_MARK,
        FORK_MARK,
        NEXT_MARK,
    ]
    .into_iter()
    .filter_map(|mark| body.rfind(mark).map(|at| (at, mark)))
    .max()
    .map(|(_, mark)| mark)
}

impl Wire {
    async fn reply(&self, body: &[u8]) -> Reply {
        let body = String::from_utf8_lossy(body).into_owned();
        self.calls.fetch_add(1, Ordering::AcqRel);
        let prompt = last_prompt(&body);
        let probed = body.contains(RESULT_MARK);
        let summarize = body.contains(SUMMARIZE);
        self.bodies.update(|bodies| bodies.push(body.clone()));
        if summarize {
            return Reply::Text(SUMMARY);
        }
        match prompt {
            Some(KEEP_MARK) => Reply::Text(ANSWER),
            Some(CANCEL_MARK | END_MARK | FAIL_MARK) if !probed => Reply::Tool,
            Some(FAIL_MARK) => Reply::Rejected,
            Some(CANCEL_MARK) => {
                self.held.store(true, Ordering::Release);
                while !self.released.load(Ordering::Acquire) {
                    nanocode_platform::sleep(POLL).await;
                }
                Reply::Text(DONE)
            }
            _ => Reply::Text(DONE),
        }
    }

    fn body(&self, mark: &str) -> Option<String> {
        self.bodies.read(|bodies| {
            bodies
                .iter()
                .find(|body| last_prompt(body) == Some(mark))
                .cloned()
        })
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
            self.0.effects.fetch_add(1, Ordering::AcqRel);
            if self.0.hold_tool.load(Ordering::Acquire) {
                self.0.running.store(true, Ordering::Release);
                while !self.0.released.load(Ordering::Acquire) {
                    nanocode_platform::sleep(POLL).await;
                }
            }
            Ok(Value::String(RESULT.to_owned()))
        })
    }
}

fn rejected(error: Value) -> nanocode::http::Response {
    nanocode::http::Response::new(
        nanocode_http::types::StatusCode::BAD_REQUEST,
        json_headers(),
        Box::pin(nanocode_sync::stream::once(async move {
            Ok(error.to_string().into_bytes())
        })),
    )
}

fn anthropic_rejection() -> Value {
    json!({"type": "error", "error": {"type": "invalid_request_error", "message": "simulated rejection"}})
}

fn anthropic_events(reply: &Reply) -> Option<String> {
    Some(match reply {
        Reply::Rejected => return None,
        Reply::Tool => crate::server::events(
            PI_MODEL,
            "fork-tool",
            &json!({"type": "tool_use", "id": "toolu_fork1", "name": TOOL, "input": {}}),
            Some(json!({"type": "input_json_delta", "partial_json": "{}"})),
            "tool_use",
        ),
        Reply::Text(text) => crate::server::events(
            PI_MODEL,
            "fork-text",
            &json!({"type": "text", "text": ""}),
            Some(json!({"type": "text_delta", "text": text})),
            "end_turn",
        ),
    })
}

fn streamed(sse: String) -> nanocode::http::Response {
    nanocode::http::Response::new(
        nanocode_http::types::StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(sse.into_bytes()) },
        )),
    )
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let reply = self.0.reply(request.body.as_bytes()).await;
            drop(request);
            let (status, headers, body) = match anthropic_events(&reply) {
                Some(sse) => (nanocode_http::types::StatusCode::OK, event_stream(), sse),
                None => (
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    anthropic_rejection().to_string(),
                ),
            };
            Ok(HttpResponse::new(
                status,
                headers,
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

struct PiWire(Arc<Wire>);

impl nanocode::http::Sender for PiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let reply = self.0.reply(&body).await;
            Ok(anthropic_events(&reply).map_or_else(|| rejected(anthropic_rejection()), streamed))
        })
    }
}

struct GeminiWire(Arc<Wire>);

impl nanocode::http::Sender for GeminiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let part = match self.0.reply(&body).await {
                Reply::Tool => json!({"functionCall": {"name": TOOL, "args": {}}}),
                Reply::Text(text) => json!({"text": text}),
                Reply::Rejected => {
                    return Ok(rejected(
                        json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "simulated rejection"}}),
                    ));
                }
            };
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                "modelVersion": GEMINI_MODEL,
            });
            Ok(streamed(format!("data: {chunk}\n\n")))
        })
    }
}

struct CodexWire(Arc<Wire>);

impl nanocode::http::Layer for CodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            drop(request);
            let reply = self.0.reply(&body).await;
            let number = self.0.calls.load(Ordering::Acquire);
            let id = format!("resp_fork{number}");
            let item = match reply {
                Reply::Tool => json!({
                    "type": "function_call",
                    "id": format!("fc_fork{number}"),
                    "call_id": format!("call_fork{number}"),
                    "name": TOOL,
                    "arguments": "{}",
                }),
                Reply::Text(text) => json!({
                    "type": "message",
                    "id": format!("msg_fork{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }),
                Reply::Rejected => {
                    return Ok(rejected(
                        json!({"error": {"type": "invalid_request_error", "message": "simulated rejection"}}),
                    ));
                }
            };
            let sse: String = [
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ]
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {event}\n\n",
                    event
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                )
            })
            .collect();
            Ok(streamed(sse))
        })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn gate_facts(backend: Backend, gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
    let extract: Arc<dyn nanocode_gates::Extract> = match backend {
        Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false,
            Vec::new(),
        )),
        Backend::Gemini => Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(
            Vec::new(),
        )),
        Backend::Pi => Arc::new(PiExtract::new(Vec::new())),
    };
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract,
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

fn tools(wire: &Arc<Wire>) -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Probe the ledger",
            json!({"type": "object", "properties": {}}),
            Arc::new(Probe(Arc::clone(wire))),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))
}

struct Opened {
    runtime: Nanocode,
    agent: Agent,
    facts: Option<Arc<GateFacts>>,
}

async fn open(
    backend: Backend,
    medium: &Medium,
    wire: &Arc<Wire>,
    reopen: bool,
) -> Result<Opened, String> {
    let builder = Nanocode::builder()
        .runner_management(false)
        .workspace(std::env::temp_dir());
    let (builder, facts) = match medium {
        Medium::Gates(gates) => {
            let facts = gate_facts(backend, gates);
            (builder.gates(Arc::clone(&facts)), Some(facts))
        }
        Medium::Sql(kv) => {
            let store = nanocode::session_store(kv.store())
                .map_err(|error| format!("session store: {error}"))?;
            (builder.durability(store), None)
        }
    };
    let runtime = match backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(ClaudeWire(Arc::clone(wire)));
            builder
                .tools(tools(wire)?)
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
                .build()
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(wire)))
                .model(nanocode::codex::Model::Luna)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder
                .tools(tools(wire)?)
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true))
                .build()
        }
        Backend::Gemini => builder
            .tools(tools(wire)?)
            .google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(|_| true)
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: "http://model.sim".to_owned(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                        user_agent: "sim".to_owned(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(GeminiWire(Arc::clone(wire))))
                    .app_data(std::env::temp_dir().join("nanocode-sim-fork-boundary")),
            )
            .build(),
        Backend::Pi => builder
            .tools(tools(wire)?)
            .pi(PiHarness::new()
                .anthropic(AnthropicEndpoint {
                    base_url: "https://api.anthropic.com".to_owned(),
                    api_key: Some("sim-key".to_owned()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(PiWire(Arc::clone(wire))))
                .workspace(std::env::temp_dir()))
            .for_backend::<Pi>()
            .model(PI_MODEL.to_owned())
            .build(),
    }
    .map_err(|error| format!("runtime build: {error}"))?;
    let spawn = runtime.spawn().session_id(SESSION);
    let opened = match (backend, medium) {
        (_, Medium::Sql(_)) if reopen => runtime.open_session(SESSION).await,
        (Backend::Claude, _) => {
            spawn
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Haiku55)
                .build()
                .await
        }
        (Backend::Codex, _) => {
            spawn
                .backend::<nanocode::Codex>()
                .model(nanocode::codex::Model::Luna)
                .build()
                .await
        }
        (Backend::Gemini, _) => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(GEMINI_MODEL)
                .build()
                .await
        }
        (Backend::Pi, _) => spawn.build().await,
    };
    let (agent, events) = opened.map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(Opened {
        runtime,
        agent,
        facts,
    })
}

async fn settle(agent: &Agent, facts: Option<&Arc<GateFacts>>) -> Result<(), String> {
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    if let Some(facts) = facts {
        facts
            .log(agent.session_id())
            .ack()
            .await
            .map_err(|error| format!("ack: {error}"))?;
    }
    Ok(())
}

async fn close(opened: Opened) -> Result<(), String> {
    settle(&opened.agent, opened.facts.as_ref()).await?;
    opened
        .agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown agent: {error}"))?;
    opened
        .runtime
        .shutdown()
        .await
        .map_err(|error| format!("shutdown runtime: {error}"))
}

async fn ask(agent: &Agent, prompt: &str, request: &str) -> Result<String, String> {
    Ok(agent
        .prompt(PromptRequest::new(prompt).request_id(request))
        .await
        .map_err(|error| format!("{request}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{request} result: {error}"))?
        .final_message()
        .to_owned())
}

async fn hold(flag: &AtomicBool) {
    while !flag.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
}

enum Sessioned {
    Ran(Vec<String>, bool, Option<bool>),
    Known,
}

async fn session(
    backend: Backend,
    shape: Shape,
    reopen: Reopen,
    medium: &Medium,
    wire: &Arc<Wire>,
    known: Option<KnownDefect>,
) -> Result<Sessioned, String> {
    let mut wrong = Vec::new();
    wire.stage.set("open");
    let first = open(backend, medium, wire, false).await?;
    if let Some(facts) = &first.facts {
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
    }
    if shape.answered() {
        wire.stage.set("answered turn");
        let answer = ask(&first.agent, KEEP, "fork-keep").await?;
        if answer != ANSWER {
            wrong.push(format!("the answered turn ended with {answer:?}"));
        }
    }
    if shape == Shape::FailedLast {
        wire.stage.set("fork-fail");
        let failed = first
            .agent
            .prompt(PromptRequest::new(FAIL).request_id("fork-fail"))
            .await
            .map_err(|error| format!("fork-fail: {error}"))?
            .result()
            .await;
        if matches!(failed, Ok(_) | Err(NanocodeError::TurnCancelled)) {
            wrong.push(format!(
                "the rejected turn ended {:?}, not failed",
                failed
                    .map(|result| result.final_message().to_owned())
                    .map_err(|error| error.to_string())
            ));
        }
    } else if held_turn(shape, &first, wire, known, &mut wrong).await? {
        return Ok(Sessioned::Known);
    }
    let source = match reopen {
        Reopen::Closed => {
            wire.stage.set("close");
            close(first).await?;
            wire.stage.set("reopen");
            open(backend, medium, wire, true).await?
        }
        Reopen::Live => first,
    };
    source_checks(backend, shape, medium, wire, source, wrong).await
}

async fn held_turn(
    shape: Shape,
    first: &Opened,
    wire: &Wire,
    known: Option<KnownDefect>,
    wrong: &mut Vec<String>,
) -> Result<bool, String> {
    let ending = shape == Shape::EndedAfterTools;
    let (prompt, request) = if ending {
        (END, "fork-end")
    } else {
        (CANCEL, "fork-cancel")
    };
    wire.stage.set(request);
    wire.hold_tool.store(shape.holds_tool(), Ordering::Release);
    let turn = first
        .agent
        .prompt(PromptRequest::new(prompt).request_id(request))
        .await
        .map_err(|error| format!("{request}: {error}"))?;
    wire.stage.set("tool round");
    let control = turn.control();
    let held = Box::pin(hold(if shape.holds_tool() {
        &wire.running
    } else {
        &wire.held
    }));
    let result = match nanocode_sync::future::select(Box::pin(turn.result()), held).await {
        nanocode_sync::future::Either::Left((ended, _)) => {
            return Err(format!(
                "the turn ended before it was held: {:?}",
                ended
                    .map(|result| result.final_message().to_owned())
                    .map_err(|error| error.to_string())
            ));
        }
        nanocode_sync::future::Either::Right(((), result)) => result,
    };
    if ending {
        wire.stage.set("end after tools");
        control
            .end_after_tools()
            .await
            .map_err(|error| format!("end_after_tools: {error}"))?;
        wire.released.store(true, Ordering::Release);
        wire.stage.set("ended result");
        match result.await {
            Ok(ended) if ended.final_message().is_empty() => {}
            ended => wrong.push(format!(
                "the turn asked to end after its tools ended {:?}",
                ended
                    .map(|result| result.final_message().to_owned())
                    .map_err(|error| error.to_string())
            )),
        }
    } else {
        wire.stage.set("cancel");
        control
            .cancel()
            .await
            .map_err(|error| format!("cancel: {error}"))?;
        wire.stage.set("cancelled result");
        let ended = result.await;
        wire.released.store(true, Ordering::Release);
        if let (Some(defect), Err(error)) = (known, &ended)
            && wrong.is_empty()
            && error.to_string().contains(defect.symptom)
        {
            return Ok(true);
        }
        if !matches!(ended, Err(NanocodeError::TurnCancelled)) {
            wrong.push(format!(
                "the cancelled turn ended {:?}",
                ended
                    .map(|result| result.final_message().to_owned())
                    .map_err(|error| error.to_string())
            ));
        }
    }
    Ok(false)
}

async fn source_checks(
    backend: Backend,
    shape: Shape,
    medium: &Medium,
    wire: &Wire,
    source: Opened,
    mut wrong: Vec<String>,
) -> Result<Sessioned, String> {
    if shape == Shape::CancelledThenCompacted {
        wire.stage.set("compact");
        source
            .agent
            .compact()
            .await
            .map_err(|error| format!("compact: {error}"))?;
    }
    settle(&source.agent, source.facts.as_ref()).await?;
    wire.stage.set("compactable fork");
    let cut = match compactable(backend, shape, medium, &source, CUT_CHILD, &mut wrong).await {
        Ok(cut) => cut,
        Err(error) => {
            wrong.push(error);
            return Err(wrong.join("; "));
        }
    };
    wire.stage.set("fork");
    let forked = match source.agent.fork(ForkRequest::latest()).await {
        Ok((child, events)) => {
            drop(events);
            settle(&child, source.facts.as_ref()).await?;
            wire.stage.set("fork turn");
            let answer = ask(&child, FORK, "fork-child").await?;
            if answer != DONE {
                wrong.push(format!("the fork's turn ended with {answer:?}"));
            }
            settle(&child, source.facts.as_ref()).await?;
            child
                .shutdown()
                .await
                .map_err(|error| format!("shutdown fork: {error}"))?;
            true
        }
        Err(error) => {
            wrong.push(format!(
                "the session refused an ordinary fork after a cancelled turn: {error}"
            ));
            false
        }
    };
    wire.stage.set("parent turn");
    let answer = ask(&source.agent, NEXT, "fork-next").await?;
    if answer != DONE {
        wrong.push(format!("the parent's next turn ended with {answer:?}"));
    }
    if shape == Shape::EndedAfterTools {
        settle(&source.agent, source.facts.as_ref()).await?;
        wire.stage.set("recut");
        if let Err(error) =
            compactable(backend, shape, medium, &source, RECUT_CHILD, &mut wrong).await
        {
            wrong.push(error);
        }
    }
    wire.stage.set("close source");
    close(source).await?;
    let effects = wire.effects.load(Ordering::Acquire);
    if effects != 1 {
        wrong.push(format!("the probe ran {effects} times, not once"));
    }
    Ok(Sessioned::Ran(wrong, forked, cut))
}

async fn proof(
    backend: Backend,
    facts: &GateFacts,
    session: &str,
) -> Result<Vec<nanocode_gatelog::Hash>, String> {
    let history = facts
        .settled_history(session, None)
        .await
        .map_err(|error| format!("{session} history: {error}"))?;
    match backend {
        Backend::Claude => history.proof::<ClaudeFold>(),
        _ => history.proof::<PiFold>(),
    }
    .map_err(|error| format!("{session} proof: {error}"))
}

async fn compactable(
    backend: Backend,
    shape: Shape,
    medium: &Medium,
    source: &Opened,
    child_id: &str,
    wrong: &mut Vec<String>,
) -> Result<Option<bool>, String> {
    let (Medium::Gates(gates), Some(facts), Backend::Claude | Backend::Pi) =
        (medium, &source.facts, backend)
    else {
        return Ok(None);
    };
    let before = facts
        .settled_history(SESSION, None)
        .await
        .map_err(|error| format!("capture: {error}"))?
        .cut();
    let captured = proof(backend, facts, SESSION).await;
    let forked = source
        .agent
        .fork(ForkRequest::compactable().session_id(child_id))
        .await;
    let child = match forked {
        Ok((child, events)) => {
            drop(events);
            settle(&child, Some(facts)).await?;
            child
        }
        Err(error) => {
            let exists = gates
                .tip(&nanocode_gatelog::Session::new(child_id))
                .await
                .map_err(|error| format!("child tip: {error}"))?
                .is_some();
            if exists {
                wrong.push(format!(
                    "a refused compactable fork left a child session behind: {error}"
                ));
            }
            match (shape, captured) {
                (Shape::Cancelled, _) if matches!(error, NanocodeError::ForkBeforeCompletedTurn) => {}
                (Shape::Cancelled, _) => wrong.push(format!(
                    "a compactable fork with no completed turn failed with {error}, not ForkBeforeCompletedTurn"
                )),
                (shape, _) if shape.provable() => wrong.push(format!(
                    "a compactable fork of a {shape:?} source refused: {error}"
                )),
                (_, Err(_)) => {}
                (_, Ok(_)) => wrong.push(format!(
                    "the capture proved the source but the compactable fork refused: {error}"
                )),
            }
            return Ok(Some(false));
        }
    };
    let seed = proof(backend, facts, child_id).await;
    child
        .shutdown()
        .await
        .map_err(|error| format!("shutdown compactable fork: {error}"))?;
    let after = facts
        .settled_history(SESSION, None)
        .await
        .map_err(|error| format!("recapture: {error}"))?
        .cut();
    if before != after {
        wrong.push("the source moved during the compactable fork".to_owned());
    }
    match (shape, captured, seed) {
        (Shape::Cancelled, _, _) => {
            wrong.push("a compactable fork with no completed turn made a child".to_owned());
        }
        (shape, Err(error), _) if shape.provable() => {
            wrong.push(format!("the capture refused a {shape:?} source: {error}"));
        }
        (_, Err(_), _) => {}
        (_, Ok(_), Err(error)) => wrong.push(format!("the compactable fork's seed: {error}")),
        (_, Ok(captured), Ok(seed)) if captured != seed => wrong.push(format!(
            "the compactable fork's seed proves {} messages, the capture {}",
            seed.len(),
            captured.len()
        )),
        (_, Ok(_), Ok(_)) => {}
    }
    Ok(Some(true))
}

fn marks(body: &str, end: &str) -> Vec<&'static str> {
    let head = &body[..body.rfind(end).unwrap_or(body.len())];
    let mut found = [
        KEEP_MARK,
        ANSWER_MARK,
        SUMMARY_MARK,
        CANCEL_MARK,
        END_MARK,
        FAIL_MARK,
        RESULT_MARK,
    ]
    .into_iter()
    .filter_map(|mark| head.find(mark).map(|at| (at, mark)))
    .collect::<Vec<_>>();
    found.sort_unstable();
    found.into_iter().map(|(_, mark)| mark).collect()
}

fn paired(backend: Backend, body: &str) -> bool {
    match backend {
        Backend::Claude | Backend::Pi => body.matches("toolu_fork1").count() >= 2,
        Backend::Codex => body.contains("function_call_output"),
        Backend::Gemini => body.contains("functionResponse"),
    }
}

const fn cuts_at_turns(backend: Backend, store: Store) -> bool {
    matches!(
        (backend, store),
        (
            Backend::Claude | Backend::Codex,
            Store::Gates | Store::Snapshotless
        ) | (Backend::Pi, _)
    )
}

fn judged(
    wire: &Wire,
    backend: Backend,
    store: Store,
    shape: Shape,
    forked: bool,
    wrong: &mut Vec<String>,
) {
    let failed_outside = shape == Shape::FailedLast && cuts_at_turns(backend, store);
    let mut prefixes = Vec::new();
    for (who, mark, present) in [("fork", FORK_MARK, forked), ("parent", NEXT_MARK, true)] {
        if !present {
            continue;
        }
        let expected = match who {
            "fork" if failed_outside => &[KEEP_MARK, ANSWER_MARK][..],
            _ => shape.expected(),
        };
        let Some(body) = wire.body(mark) else {
            wrong.push(format!("the {who} sent no model request with its prompt"));
            continue;
        };
        let seen = marks(&body, mark);
        if seen != expected {
            wrong.push(format!(
                "the {who}'s first request carried {seen:?} before its prompt, not {expected:?}"
            ));
        }
        if shape == Shape::CancelledInTool && !paired(backend, &body) {
            wrong.push(format!(
                "the {who}'s first request carries the cancelled tool call without its result"
            ));
        }
        prefixes.push(seen);
    }
    if let [fork, parent] = prefixes.as_slice()
        && !failed_outside
        && fork != parent
    {
        wrong.push(format!(
            "the fork's history {fork:?} differs from the parent's {parent:?}"
        ));
    }
}

struct Ran {
    calls: u64,
    forked: bool,
    cut: Option<bool>,
    known: bool,
}

#[derive(Clone, Copy)]
struct KnownDefect {
    bug: &'static str,
    symptom: &'static str,
}

const CANCEL_EXECUTING_REPLIED: KnownDefect = KnownDefect {
    bug: "nanocode-gates:cancel-executing-replied",
    symptom: "TurnGate may not move from executing to replied",
};

const fn known_defect(backend: Backend, store: Store, shape: Shape) -> Option<KnownDefect> {
    match (backend, store, shape) {
        (
            Backend::Claude | Backend::Codex,
            Store::Gates | Store::Snapshotless,
            Shape::CancelledInTool,
        ) => Some(CANCEL_EXECUTING_REPLIED),
        _ => None,
    }
}

fn excluded(
    backend: Backend,
    store: Store,
    shape: Shape,
    reopen: Reopen,
    ran: Result<Ran, String>,
) -> Result<Ran, String> {
    match (known_defect(backend, store, shape), ran) {
        (Some(defect), Ok(ran)) if !ran.known => Err(format!(
            "fork_boundary {backend:?} {store:?} {shape:?} {reopen:?}: the known defect {} no longer reproduces; remove its exclusion",
            defect.bug
        )),
        (_, ran) => ran,
    }
}

fn case(
    seed: u64,
    clock: &Arc<Clock>,
    backend: Backend,
    store: Store,
    shape: Shape,
    reopen: Reopen,
) -> Result<Ran, String> {
    let wire = Arc::new(Wire::default());
    let medium = match store {
        Store::Gates => Medium::Gates(Arc::new(MemoryGates::new())),
        Store::Snapshotless => Medium::Gates(Arc::new(MemoryGates::without_snapshots())),
        Store::Sql => Medium::Sql(SimSql::open(seed, clock)),
    };
    let label = format!("fork_boundary {backend:?} {store:?} {shape:?} {reopen:?}");
    let known = known_defect(backend, store, shape);
    let (mut wrong, forked, cut) = match epoch(
        seed,
        clock,
        &label,
        session(backend, shape, reopen, &medium, &wire, known),
    ) {
        (Ended::Finished, Some(Ok(Sessioned::Ran(wrong, forked, cut)))) => (wrong, forked, cut),
        (Ended::Finished, Some(Ok(Sessioned::Known))) => {
            return Ok(Ran {
                calls: 0,
                forked: false,
                cut: None,
                known: true,
            });
        }
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => {
            return Err(format!(
                "{label}: ended {ended:?} without a result at {} after {} model calls",
                wire.stage.get(),
                wire.calls.load(Ordering::Acquire)
            ));
        }
    };
    judged(&wire, backend, store, shape, forked, &mut wrong);
    if wrong.is_empty() {
        Ok(Ran {
            calls: wire.calls.load(Ordering::Acquire),
            forked,
            cut,
            known: false,
        })
    } else {
        Err(format!("{label}: {}", wrong.join("; ")))
    }
}

fn run_checks(
    seed: u64,
    mutation: ForkBoundaryMutation,
) -> Result<(u64, ForkBoundaryStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = ForkBoundaryStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Gemini,
        Backend::Pi,
    ] {
        for &store in Store::of(backend) {
            for &shape in Shape::of(backend) {
                for reopen in [Reopen::Closed, Reopen::Live] {
                    stats.cases += 1;
                    let ran = case(seed, &clock, backend, store, shape, reopen);
                    match excluded(backend, store, shape, reopen, ran) {
                        Ok(ran) => {
                            stats.forks += u64::from(ran.forked);
                            stats.cuts += u64::from(ran.cut == Some(true));
                            stats.refused_cuts += u64::from(ran.cut == Some(false));
                            stats.model_calls += ran.calls;
                            stats.known_defects += u64::from(ran.known);
                            digest = fnv(
                                digest,
                                format!(
                                    "{backend:?} {store:?} {shape:?} {reopen:?} {} {} {:?} {}",
                                    ran.calls, ran.forked, ran.cut, ran.known
                                )
                                .as_bytes(),
                            );
                        }
                        Err(error) => wrong.push(error),
                    }
                }
            }
        }
    }
    ForkBoundaryMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: ForkBoundaryMutation,
    twice: bool,
    verbose: bool,
    totals: &mut ForkBoundaryStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("fork_boundary :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} fork_boundary stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "fork_boundary :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("fork_boundary :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: ForkBoundaryMutation) -> String {
    let mut command = format!("nanocode-sim --scenario fork_boundary --seed {seed}");
    if mutation != ForkBoundaryMutation::None {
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
    mutation: ForkBoundaryMutation,
    totals: &ForkBoundaryStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=fork_boundary mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    if totals.known_defects > 0 {
        println!(
            "KNOWN DEFECT {} reproduced in {} cases",
            CANCEL_EXECUTING_REPLIED.bug, totals.known_defects
        );
    }
    match mutation {
        ForkBoundaryMutation::None if failed == 0 => ExitCode::SUCCESS,
        ForkBoundaryMutation::None => ExitCode::FAILURE,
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
