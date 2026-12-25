use std::{
    future::Future,
    ops::Range,
    pin::Pin,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ClaudeClient, Nanocode, PromptRequest, PromptRoute, Tools, Turn,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, PiBuilder, PiExtract, PiHarness},
};
use nanocode_durability_core::{Fact, FactLog, Input, InputKind, Marker, ModelOut, TurnStatus};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_http::{
    layer::{BoxFuture, Error as LayerError, Request, Response, Sender},
    types::StatusCode,
};
use nanocode_sync::Atom;
use nanocode_types_core::{Prompt, UserInput};
use serde_json::{Value, json};

use crate::{
    cold_resume_wire::MeteredGates,
    executor::{Clock, Ended, Executor, Task},
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::{HELD_IMAGE, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000900e0e01";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const PI_MODEL: &str = "claude-opus-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const TOOL: &str = "probe";
const TOOLS: &str = "PROBE-THE-LEDGER";
const COMPACTS: &str = "\"type\":\"compaction_trigger\"";
const RESULT: &str = "ledger-result-mark";
const FIRST: &str = "mark-first";
const QUEUED: &str = "mark-queued";
const THIRD: &str = "mark-third";
const NEXT: &str = "mark-next";
const PACE: Duration = Duration::from_millis(2);
const POLL: Duration = Duration::from_millis(5);
const SETTLED: Duration = Duration::from_secs(1);
const LIMIT: Duration = Duration::from_hours(1);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueuedPromptMutation {
    #[default]
    None,
    OpenedBeforeEnded,
    ResumedBeforeClose,
    RefusedPromptKept,
    ClaudeWritesQueued,
    CodexWritesQueued,
    GeminiWritesQueued,
}

impl QueuedPromptMutation {
    pub const ALL: &'static [Self] = &[
        Self::OpenedBeforeEnded,
        Self::ResumedBeforeClose,
        Self::RefusedPromptKept,
        Self::ClaudeWritesQueued,
        Self::CodexWritesQueued,
        Self::GeminiWritesQueued,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::OpenedBeforeEnded => "opened_before_ended",
            Self::ResumedBeforeClose => "resumed_before_close",
            Self::RefusedPromptKept => "refused_prompt_kept",
            Self::ClaudeWritesQueued => "claude_writes_queued",
            Self::CodexWritesQueued => "codex_writes_queued",
            Self::GeminiWritesQueued => "gemini_writes_queued",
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
        use nanocode::claude::sim as claude;
        use nanocode_agent::gate_log_sim as log;
        use nanocode_agent_core::backend::sim as agent;
        use nanocode_backend_antigravity::sim as gemini;
        use nanocode_backend_codex::sim as codex;
        agent::mutate(match self {
            Self::OpenedBeforeEnded => agent::Mutation::OpenedBeforeEnded,
            Self::ResumedBeforeClose => agent::Mutation::ResumedBeforeClose,
            _ => agent::Mutation::None,
        });
        log::mutate(match self {
            Self::RefusedPromptKept => log::Mutation::RefusedPromptKept,
            _ => log::Mutation::None,
        });
        claude::mutate(match self {
            Self::ClaudeWritesQueued => claude::Mutation::QueuedPromptWritten,
            _ => claude::Mutation::None,
        });
        codex::mutate(match self {
            Self::CodexWritesQueued => codex::Mutation::QueuedPromptWritten,
            _ => codex::Mutation::None,
        });
        gemini::mutate(match self {
            Self::GeminiWritesQueued => gemini::Mutation::QueuedPromptWritten,
            _ => gemini::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueuedPromptStats {
    pub cases: u64,
    pub started: u64,
    pub steered: u64,
    pub refused: u64,
    pub crashes: u64,
}

impl QueuedPromptStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.started += other.started;
        self.steered += other.steered;
        self.refused += other.refused;
        self.crashes += other.crashes;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
    Pi,
}

const BACKENDS: [Backend; 4] = [
    Backend::Claude,
    Backend::Codex,
    Backend::Gemini,
    Backend::Pi,
];

#[derive(Default)]
struct Model {
    sent: Atom<Vec<String>>,
    probes: AtomicU64,
    failing: AtomicBool,
    hold_model: AtomicBool,
    model_held: AtomicBool,
    hold_tool: AtomicBool,
    tool_held: AtomicBool,
}

#[derive(Clone)]
struct Wire(Backend, Arc<Model>);

async fn until(done: impl Fn() -> bool) {
    while !done() {
        nanocode_platform::sleep(POLL).await;
    }
}

fn sse(events: &[Value]) -> String {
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

impl Wire {
    async fn reply(&self, body: String) -> (StatusCode, String) {
        let probed = body.matches(RESULT).count() < body.matches(TOOLS).count();
        let number = self.1.sent.update(|sent| {
            sent.push(body.clone());
            sent.len()
        });
        if self.1.hold_model.load(Ordering::Acquire) {
            self.1.model_held.store(true, Ordering::Release);
            until(|| !self.1.hold_model.load(Ordering::Acquire)).await;
        }
        if self.1.failing.load(Ordering::Acquire) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"type": "error", "error": {
                    "type": "api_error", "code": 500, "status": "INTERNAL",
                    "message": "simulated outage",
                }})
                .to_string(),
            );
        }
        let compacts = body.contains(COMPACTS);
        (StatusCode::OK, self.answer(number, probed, compacts))
    }

    fn answer(&self, number: usize, probed: bool, compacts: bool) -> String {
        let text = format!("answer-{number}.");
        let call = format!("call_{number}");
        match self.0 {
            Backend::Claude | Backend::Pi => {
                let model = match self.0 {
                    Backend::Pi => PI_MODEL,
                    _ => CLAUDE_MODEL,
                };
                let (block, delta, stop) = match probed {
                    true => (
                        json!({"type": "tool_use", "id": call, "name": TOOL, "input": {}}),
                        json!({"type": "input_json_delta", "partial_json": "{}"}),
                        "tool_use",
                    ),
                    false => (
                        json!({"type": "text", "text": ""}),
                        json!({"type": "text_delta", "text": text}),
                        "end_turn",
                    ),
                };
                sse(&[
                    json!({"type": "message_start", "message": {
                        "id": format!("msg_{number}"), "type": "message", "role": "assistant",
                        "model": model, "content": [],
                        "usage": {"input_tokens": 100, "output_tokens": 1},
                    }}),
                    json!({"type": "content_block_start", "index": 0, "content_block": block}),
                    json!({"type": "content_block_delta", "index": 0, "delta": delta}),
                    json!({"type": "content_block_stop", "index": 0}),
                    json!({"type": "message_delta", "delta": {"stop_reason": stop},
                           "usage": {"output_tokens": 7}}),
                    json!({"type": "message_stop"}),
                ])
            }
            Backend::Codex => {
                let id = format!("resp_{number}");
                let item = match probed {
                    _ if compacts => json!({
                        "type": "compaction", "id": format!("cmp_{number}"),
                        "encrypted_content": text,
                    }),
                    true => json!({
                        "type": "function_call", "id": format!("fc_{number}"), "call_id": call,
                        "name": TOOL, "arguments": "{}",
                    }),
                    false => json!({
                        "type": "message", "id": format!("msg_{number}"), "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }),
                };
                sse(&[
                    json!({"type": "response.created", "response": {"id": id}}),
                    json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                    json!({"type": "response.completed", "response": {
                        "id": id, "status": "completed", "output": [],
                        "usage": {"input_tokens": 100, "output_tokens": 7, "total_tokens": 107},
                    }}),
                ])
            }
            Backend::Gemini => {
                let part = match probed {
                    true => json!({"functionCall": {"id": call, "name": TOOL, "args": {}}}),
                    false => json!({"text": text}),
                };
                let chunk = json!({
                    "candidates": [{
                        "content": {"role": "model", "parts": [part]}, "finishReason": "STOP",
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 100, "candidatesTokenCount": 7, "totalTokenCount": 107,
                    },
                    "modelVersion": GEMINI_MODEL,
                });
                format!("data: {chunk}\n\n")
            }
        }
    }
}

impl HttpTransport for Wire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let (status, reply) = self.reply(request.body.to_string()).await;
            let headers = match status {
                StatusCode::OK => event_stream(),
                _ => json_headers(),
            };
            Ok(HttpResponse::new(
                status,
                headers,
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Sender for Wire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, LayerError>> {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let (status, reply) = self
                .reply(String::from_utf8_lossy(&body).into_owned())
                .await;
            let headers = match status {
                StatusCode::OK => event_stream(),
                _ => json_headers(),
            };
            Ok(Response::new(
                status,
                headers,
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl nanocode::http::Layer for Wire {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: nanocode::http::Next<'a>,
    ) -> BoxFuture<'a, Result<Response, LayerError>> {
        Sender::send(self, request)
    }
}

struct Probe(Arc<Model>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.probes.fetch_add(1, Ordering::AcqRel);
            if self.0.hold_tool.load(Ordering::Acquire) {
                self.0.tool_held.store(true, Ordering::Release);
                until(|| !self.0.hold_tool.load(Ordering::Acquire)).await;
            }
            Ok(Value::String(RESULT.to_owned()))
        })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn gate_facts(backend: Backend, gates: &Arc<MeteredGates>) -> Arc<GateFacts> {
    let tools = vec![TOOL.to_owned()];
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: match backend {
            Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(tools)),
            Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
                false, tools,
            )),
            Backend::Gemini => {
                Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(tools))
            }
            Backend::Pi => Arc::new(PiExtract::new(tools)),
        },
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

struct Session {
    backend: Backend,
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
    gates: Arc<MeteredGates>,
    model: Arc<Model>,
}

impl Session {
    async fn open(backend: Backend, gates: MemoryGates, fresh: bool) -> Result<Self, String> {
        let model = Arc::new(Model::default());
        let wire = Wire(backend, Arc::clone(&model));
        let gates = MeteredGates::paced(gates, PACE);
        let facts = gate_facts(backend, &gates);
        let tools = Tools::builder()
            .without_defaults()
            .tool(nanocode::FunctionTool::new(
                TOOL,
                "Read the ledger",
                json!({"type": "object", "properties": {}}),
                Arc::new(Probe(Arc::clone(&model))),
            ))
            .build()
            .map_err(failed("tools"))?;
        let builder = Nanocode::builder(crate::context())
            .runner_management(false)
            .workspace(std::env::temp_dir())
            .tools(tools)
            .gates(Arc::clone(&facts));
        let runtime = match backend {
            Backend::Claude => {
                let client = ClaudeClient::messages_api(
                    BASE_URL,
                    "sk-sim",
                    Duration::from_secs(10),
                    Duration::from_secs(600),
                )
                .map_err(failed("claude client"))?
                .with_transport(wire);
                builder.claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
            }
            Backend::Codex => {
                let client =
                    nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                        .api_base_url(BASE_URL)
                        .transport(nanocode::codex::transport::ResponsesTransport::Https)
                        .http_layer(wire)
                        .model(nanocode::codex::Model::Luna)
                        .store(false)
                        .build()
                        .map_err(failed("codex client"))?;
                builder.openai(nanocode::CodexHarness::new(client).direct_tools_for(|_| true))
            }
            Backend::Gemini => builder.google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(|_| true)
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: BASE_URL.into(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".into()),
                        user_agent: "sim".into(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(wire))
                    .app_data("/workspace"),
            ),
            Backend::Pi => builder.pi(PiHarness::new()
                .anthropic(AnthropicEndpoint {
                    base_url: BASE_URL.into(),
                    api_key: Some("sk-sim".into()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(wire))),
        }
        .build()
        .map_err(failed("runtime"))?;
        let opened = match (fresh, backend) {
            (false, _) => runtime.open_session(SESSION).await,
            (true, Backend::Claude) => {
                runtime
                    .spawn()
                    .session_id(SESSION)
                    .backend::<nanocode::Claude>()
                    .model(nanocode::ClaudeModel::Haiku55)
                    .build()
                    .await
            }
            (true, Backend::Codex) => {
                runtime
                    .spawn()
                    .session_id(SESSION)
                    .backend::<nanocode::Codex>()
                    .model(nanocode::codex::Model::Luna)
                    .build()
                    .await
            }
            (true, Backend::Gemini) => {
                runtime
                    .spawn()
                    .session_id(SESSION)
                    .backend::<crate::antigravitydurable::Gemini>()
                    .model(GEMINI_MODEL)
                    .build()
                    .await
            }
            (true, Backend::Pi) => {
                runtime
                    .spawn()
                    .session_id(SESSION)
                    .backend::<nanocode::pi::Pi>()
                    .model(PI_MODEL.to_owned())
                    .build()
                    .await
            }
        };
        let (agent, events) = opened.map_err(failed("open"))?;
        drop(events);
        if fresh {
            facts.log(SESSION).claim().await.map_err(failed("claim"))?;
        }
        Ok(Self {
            backend,
            runtime,
            agent,
            facts,
            gates,
            model,
        })
    }

    async fn started(backend: Backend) -> Result<Self, String> {
        let session = Self::open(backend, MemoryGates::new(), true).await?;
        session.ask("mark-old").await?;
        Ok(session)
    }

    async fn prompt(&self, text: &str) -> Result<Turn, String> {
        let id = named(text);
        self.agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn ask(&self, text: &str) -> Result<String, String> {
        Ok(self
            .prompt(text)
            .await?
            .result()
            .await
            .map_err(failed(named(text)))?
            .final_message()
            .to_owned())
    }

    fn requests(&self) -> usize {
        self.model.sent.read(Vec::len)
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

    async fn ordered(&self, expected: &[&str]) -> Result<(), String> {
        let replay = FactLog::replay(&*self.facts.log(SESSION))
            .await
            .map_err(failed("replay"))?;
        let mut turns: Vec<&str> = Vec::new();
        let mut open: Option<&str> = None;
        for (seq, fact) in &replay.facts {
            let turn = match fact {
                Fact::Input(Input {
                    turn,
                    kind: InputKind::Prompt,
                    ..
                }) => {
                    if let Some(open) = open {
                        return Err(format!(
                            "fact {seq} is the prompt of {turn} while {open} is open"
                        ));
                    }
                    open = Some(turn);
                    turns.push(turn);
                    continue;
                }
                Fact::Marker(Marker::Status {
                    turn,
                    status: TurnStatus::Finished { .. },
                }) => {
                    if open == Some(turn) {
                        open = None;
                        continue;
                    }
                    turn
                }
                Fact::ModelOut(ModelOut { turn, .. }) => turn,
                _ => continue,
            };
            if open != Some(turn) {
                return Err(format!(
                    "fact {seq} belongs to {turn} while {open:?} is open"
                ));
            }
        }
        if open.is_some() || !turns.ends_with(expected) {
            return Err(format!(
                "the log holds the turns {turns:?} with {open:?} open, not {expected:?}"
            ));
        }
        Ok(())
    }

    async fn settled_for(&self, next: &str) -> Result<(), String> {
        let reopened = self
            .runtime
            .prepare_serial_turn_with_status(&self.agent, next)
            .await
            .map_err(failed("prepare the next turn"))?;
        match reopened {
            true => Err(format!("a settled session was reopened before {next}")),
            false => Ok(()),
        }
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

    async fn same_when_reopened(&self, expected: &[&str]) -> Result<u64, String> {
        self.flushed().await?;
        let reopened = Self::open(self.backend, self.gates.copied(), false).await?;
        let left = reopened.agent.interrupted_requests();
        if !left.is_empty() {
            return Err(format!("a reopened session runs {left:?} again"));
        }
        self.ordered(expected).await?;
        reopened
            .ordered(expected)
            .await
            .map_err(failed("reopened"))?;
        reopened.ask(NEXT).await?;
        let (requests, probes) = (
            reopened.requests(),
            reopened.model.probes.load(Ordering::Acquire),
        );
        if (requests, probes) != (1, 0) {
            return Err(format!(
                "the next prompt after a reopen sent {requests} requests and called the tool {probes} times"
            ));
        }
        let sent = reopened
            .model
            .sent
            .read(|sent| sent.last().cloned())
            .unwrap_or_default();
        for mark in expected {
            if sent.matches(&format!("{mark} ")).count() != 1 {
                return Err(format!("a reopened session does not send {mark} once"));
            }
        }
        reopened.close().await?;
        self.crashes(expected).await
    }

    async fn crashes(&self, expected: &[&str]) -> Result<u64, String> {
        let crashes = self.gates.crashes();
        let count = crashes.len() as u64;
        for gates in crashes {
            let crashed = Self::open(self.backend, gates, false)
                .await
                .map_err(failed("a crash"))?;
            let replay = FactLog::replay(&*crashed.facts.log(SESSION))
                .await
                .map_err(failed("replay a crash"))?;
            let turns = replay.prompt_turns();
            let open: Vec<&str> = turns
                .iter()
                .filter(|turn| !turn.finished)
                .map(|turn| turn.request_id.as_str())
                .collect();
            let last = turns.last().map(|turn| turn.request_id.as_str());
            if open.iter().any(|open| Some(*open) != last) {
                return Err(format!(
                    "a crash leaves {open:?} open behind the turns {turns:?} of {expected:?}"
                ));
            }
            if !open.is_empty() {
                let left = open.join(", ");
                crashed
                    .ask(NEXT)
                    .await
                    .map_err(|error| format!("a prompt after a crash in {left}: {error}"))?;
                crashed.flushed().await?;
                crashed.ordered(&[&left, NEXT]).await?;
            }
            crashed.close().await?;
        }
        Ok(count)
    }
}

fn named(text: &str) -> &str {
    text.split(' ').next().unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sends {
    Prompt,
    Route,
}

#[derive(Debug)]
enum Accepted {
    Queued,
    Steered,
    Refused,
}

impl Session {
    async fn send(&self, sends: Sends, text: &str) -> Result<(Accepted, Option<Turn>), String> {
        let request = PromptRequest::new(text).request_id(named(text));
        match sends {
            Sends::Prompt => match self.agent.prompt(request).await {
                Ok(turn) => Ok((Accepted::Queued, Some(turn))),
                Err(_) if self.backend == Backend::Pi => Ok((Accepted::Refused, None)),
                Err(error) => Err(format!("{text} was refused: {error}")),
            },
            Sends::Route => match self.agent.route_prompt_request(request).await {
                Ok(PromptRoute::Started(turn)) => Ok((Accepted::Queued, Some(turn))),
                Ok(PromptRoute::Steered) => Ok((Accepted::Steered, None)),
                Err(_) if self.backend == Backend::Pi => Ok((Accepted::Refused, None)),
                Err(error) => Err(format!("{text} was not routed: {error}")),
            },
        }
    }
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

async fn queued(
    backend: Backend,
    in_tool: bool,
    sends: Sends,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let held = match in_tool {
        true => (&session.model.hold_tool, &session.model.tool_held),
        false => (&session.model.hold_model, &session.model.model_held),
    };
    held.0.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| held.1.load(Ordering::Acquire)).await;
    let mut turns = vec![(FIRST, first)];
    let mut sent = Vec::new();
    for text in [QUEUED, THIRD] {
        let (accepted, turn) = within(
            &format!("sending {text}"),
            session.send(sends, &format!("{text} .")),
        )
        .await??;
        match accepted {
            Accepted::Queued => stats.started += 1,
            Accepted::Steered => stats.steered += 1,
            Accepted::Refused => stats.refused += 1,
        }
        if let Some(turn) = turn {
            sent.push(text);
            turns.push((text, turn));
        }
    }
    session.flushed().await?;
    held.0.store(false, Ordering::Release);
    for (text, turn) in turns {
        turn.result().await.map_err(failed(text))?;
    }
    let mut expected = vec![FIRST];
    expected.extend(sent);
    stats.crashes += session.same_when_reopened(&expected).await?;
    session.close().await
}

async fn sent_at_end(
    backend: Backend,
    sends: Sends,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    for ahead in 0..=(2 * POLL + PACE).as_millis() as u64 {
        for polls in 0..3 {
            let session = Session::started(backend).await?;
            session.model.hold_tool.store(true, Ordering::Release);
            let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
            until(|| session.model.tool_held.load(Ordering::Acquire)).await;
            session.model.hold_tool.store(false, Ordering::Release);
            nanocode_platform::sleep(Duration::from_millis(ahead)).await;
            for _ in 0..polls {
                nanocode_executor::yield_now().await;
            }
            let at = format!("{ahead} ms and {polls} polls after the tool");
            let (accepted, turn) = within(&at, session.send(sends, &format!("{QUEUED} .")))
                .await?
                .map_err(failed(&at))?;
            match accepted {
                Accepted::Queued => stats.started += 1,
                Accepted::Steered => stats.steered += 1,
                Accepted::Refused => stats.refused += 1,
            }
            let mut expected = vec![FIRST];
            expected.extend(turn.is_some().then_some(QUEUED));
            first.result().await.map_err(failed(FIRST))?;
            if let Some(turn) = turn {
                turn.result().await.map_err(failed(&at))?;
            }
            stats.crashes += session
                .same_when_reopened(&expected)
                .await
                .map_err(failed(&at))?;
            session.close().await?;
        }
    }
    Ok(())
}

async fn steer_left_unread(backend: Backend) -> Result<(), String> {
    let session = Session::started(backend).await?;
    session.model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| session.model.tool_held.load(Ordering::Acquire)).await;
    let control = first.control();
    control
        .steer_with_id("steer-1".to_owned(), "mark-steer")
        .await
        .map_err(failed("steer"))?;
    let release = async {
        nanocode_platform::sleep(POLL).await;
        session.model.hold_tool.store(false, Ordering::Release);
    };
    let (cancelled, ()) = nanocode_sync::future::join(control.cancel(), release).await;
    cancelled.map_err(failed("cancel"))?;
    if first.result().await.is_ok() {
        return Err("a cancelled turn answered".to_owned());
    }
    session.flushed().await?;
    let reopened = Session::open(backend, session.gates.copied(), false).await?;
    for session in [&session, &reopened] {
        session.settled_for(THIRD).await?;
        session.ask(&format!("{THIRD} .")).await?;
        session.settled_for(NEXT).await?;
    }
    reopened.close().await?;
    session.close().await
}

async fn queued_behind_failure(
    backend: Backend,
    forgotten: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let text = format!("{FIRST} {TOOLS}");
    session.model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&text).await?;
    until(|| session.model.tool_held.load(Ordering::Acquire)).await;
    let (_, turn) = within(
        "a prompt behind a running turn",
        session.send(Sends::Prompt, &format!("{QUEUED} .")),
    )
    .await??;
    session.model.failing.store(true, Ordering::Release);
    session.model.hold_tool.store(false, Ordering::Release);
    if first.result().await.is_ok() {
        return Err("a turn the provider failed answered".to_owned());
    }
    if let Some(turn) = turn
        && let Ok(result) = turn.result().await
    {
        return Err(format!(
            "a turn behind a failed one answered {}",
            result.final_message()
        ));
    }
    session.model.failing.store(false, Ordering::Release);
    if backend == Backend::Pi {
        stats.crashes += session.same_when_reopened(&[FIRST]).await?;
        return session.close().await;
    }
    session.ask(&text).await.map_err(failed("sent again"))?;
    if session.model.probes.load(Ordering::Acquire) != 1 {
        return Err("a turn sent again called its tool again".to_owned());
    }
    let mut expected = vec![FIRST];
    if forgotten {
        session
            .runtime
            .prepare_serial_turn_with_status(&session.agent, THIRD)
            .await
            .map_err(failed("prepare the next turn"))?;
        session.ask(&format!("{THIRD} .")).await?;
        expected.push(THIRD);
        session.settled_for(NEXT).await?;
    } else {
        session.ask(&format!("{QUEUED} .")).await?;
        expected.push(QUEUED);
    }
    stats.crashes += session.same_when_reopened(&expected).await?;
    session.close().await
}

async fn installed_beside_image(backend: Backend) -> Result<(), String> {
    let ask = async |session: &Session| {
        let prompt = Prompt::content([
            UserInput::Text {
                text: format!("{QUEUED} ."),
            },
            UserInput::Image {
                image_url: HELD_IMAGE.to_owned(),
                detail: None,
            },
        ]);
        session
            .agent
            .prompt(PromptRequest::new(prompt).request_id(QUEUED))
            .await
            .map_err(failed("prompt with an image"))
    };
    let session = Session::started(backend).await?;
    session.ask(&format!("{FIRST} .")).await?;
    session.model.hold_model.store(true, Ordering::Release);
    let turn = ask(&session).await?;
    session
        .agent
        .acknowledge()
        .await
        .map_err(failed("acknowledge"))?;
    until(|| session.model.model_held.load(Ordering::Acquire)).await;
    let mut unread = 0;
    for gates in session.gates.crashes() {
        let crashed = Session::open(backend, gates, false).await?;
        if crashed.agent.interrupted_requests() == [QUEUED] {
            unread += 1;
            let ticket = crashed
                .agent
                .begin_compaction(None)
                .await
                .map_err(failed("begin"))?
                .ok_or("begin found nothing to compact")?;
            let receipt = ticket.receipt().await;
            if receipt.installed().is_none() {
                return Err(format!("the ticket ended {}", receipt.status()));
            }
            crashed.flushed().await?;
            let reopened = Session::open(backend, crashed.gates.copied(), false).await?;
            for session in [&crashed, &reopened] {
                ask(session)
                    .await?
                    .result()
                    .await
                    .map_err(failed("answer to an image"))?;
                let sent = session
                    .model
                    .sent
                    .read(|sent| sent.last().cloned())
                    .unwrap_or_default();
                let data = HELD_IMAGE.rsplit(',').next().unwrap_or_default();
                let counts = (
                    sent.matches(&format!("{QUEUED} ")).count(),
                    sent.matches(data).count(),
                );
                if counts != (1, 1) {
                    return Err(format!(
                        "beside an install the prompt and its image are sent {counts:?} times"
                    ));
                }
            }
            reopened.close().await?;
        }
        crashed.close().await?;
    }
    if unread == 0 {
        return Err("no crash left the prompt unanswered".to_owned());
    }
    session.model.hold_model.store(false, Ordering::Release);
    turn.result().await.map_err(failed("answer to an image"))?;
    session.close().await
}

type Case = (
    &'static str,
    for<'a> fn(
        Backend,
        &'a mut QueuedPromptStats,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + 'a>>,
);

const CASES: &[Case] = &[
    ("prompt in a tool call", |backend, stats| {
        Box::pin(queued(backend, true, Sends::Prompt, stats))
    }),
    ("prompt in a model call", |backend, stats| {
        Box::pin(queued(backend, false, Sends::Prompt, stats))
    }),
    ("prompt at a turn's end", |backend, stats| {
        Box::pin(sent_at_end(backend, Sends::Prompt, stats))
    }),
    ("route at a turn's end", |backend, stats| {
        Box::pin(sent_at_end(backend, Sends::Route, stats))
    }),
    ("prompt behind a failed turn", |backend, stats| {
        Box::pin(queued_behind_failure(backend, false, stats))
    }),
    ("forgotten prompt behind a failed turn", |backend, stats| {
        Box::pin(queued_behind_failure(backend, true, stats))
    }),
    ("steer left unread", |backend, _| {
        Box::pin(steer_left_unread(backend))
    }),
    ("install beside an unread image", |backend, _| {
        Box::pin(installed_beside_image(backend))
    }),
];

fn epoch(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    work: impl Future<Output = Result<(), String>>,
) -> Result<(), String> {
    let result = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
    let task: Task<'_> = Box::pin(async {
        result.replace(Some(work.await));
    });
    let limit = clock.now_ns() + u64::try_from(LIMIT.as_nanos()).unwrap_or(u64::MAX);
    let ended = executor.run(vec![task], Some(limit));
    drop(executor);
    loop {
        let spawned = crate::host::spawned();
        if spawned.is_empty() {
            break;
        }
        drop(spawned);
    }
    match (ended, result.into_inner()) {
        (Ended::Finished, Some(result)) => result,
        (ended, _) => Err(format!("ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: QueuedPromptMutation,
) -> Result<(u64, QueuedPromptStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = QueuedPromptStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in BACKENDS {
        for (name, case) in CASES {
            let label = format!("queued_prompt {backend:?} {name}");
            stats.cases += 1;
            match epoch(seed, &clock, &label, case(backend, &mut stats)) {
                Ok(()) => digest = fnv(digest, format!("{label} {}", clock.now_ns()).as_bytes()),
                Err(error) => wrong.push(format!("{label}: {error}")),
            }
        }
    }
    QueuedPromptMutation::None.apply();
    match wrong.is_empty() {
        true => Ok((digest, stats)),
        false => Err(wrong.join(" | ")),
    }
}

pub fn judge(
    seed: u64,
    mutation: QueuedPromptMutation,
    twice: bool,
    verbose: bool,
    totals: &mut QueuedPromptStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("queued_prompt :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} queued_prompt stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "queued_prompt :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("queued_prompt :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: QueuedPromptMutation) -> String {
    let mut command = format!("nanocode-sim --scenario queued_prompt --seed {seed}");
    if mutation != QueuedPromptMutation::None {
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
    mutation: QueuedPromptMutation,
    totals: &QueuedPromptStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=queued_prompt mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        QueuedPromptMutation::None if failed == 0 => ExitCode::SUCCESS,
        QueuedPromptMutation::None => ExitCode::FAILURE,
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
