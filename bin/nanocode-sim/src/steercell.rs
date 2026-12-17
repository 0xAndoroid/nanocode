use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, PromptRequest, SteerPriority, Thinking, Tools,
    antigravity::GoogleBuilder,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, Pi, PiBuilder, PiHarness},
};
use nanocode_code_mode::{
    ToolContext, ToolDefinition, ToolOutputBody,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeHostError, HostFuture},
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000ce11a7e";
const PYTHON: &str = "python";
const CODE: &str = "print(ledger())";
const HELD: &str = "CELLDONEMARK";
const INTERRUPTED: &str = "CELLINTERRUPTEDMARK";
const WRITING: &str = "CELLWRITINGMARK";
const WRITTEN: &str = " written";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const PROMPT: &str = "CELLTURN check the ledger";
const REQUEST: &str = "turn-cell";
const STEER_ID: &str = "steer-cell";
const STEER_TEXT: &str = "CELLSTEERMARK use the second ledger";
const STEER_MARK: &str = "CELLSTEERMARK";
const DONE: &str = "done";
const POLL: Duration = Duration::from_millis(5);
const SETTLE: Duration = Duration::from_millis(50);
const WITHIN_SETTLE: Duration = Duration::from_millis(10);
const BEYOND_SETTLE: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Cell,
    Output,
    Silent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    CodexGated,
    CodexFacts,
    Gemini,
    Pi,
}

struct Wire {
    phase: Phase,
    calls: AtomicU64,
    bodies: Atom<Vec<String>>,
    started: AtomicBool,
    released: AtomicBool,
    preempts: AtomicU64,
    before_release: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reply {
    Cell,
    Writing,
    Silent,
    Done,
}

impl Wire {
    fn reply(&self, body: &[u8]) -> Reply {
        let number = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        self.bodies
            .update(|bodies| bodies.push(String::from_utf8_lossy(body).into_owned()));
        match (number, self.phase) {
            (1, Phase::Cell) => Reply::Cell,
            (1, Phase::Output) => Reply::Writing,
            (1, Phase::Silent) => Reply::Silent,
            _ => Reply::Done,
        }
    }

    async fn hold(&self, reply: Reply) {
        if reply != Reply::Silent {
            return;
        }
        self.started.store(true, Ordering::Release);
        while !self.released.load(Ordering::Acquire) {
            nanocode_platform::sleep(POLL).await;
        }
    }
}

fn whole((head, held): (String, Option<String>)) -> (String, Option<String>) {
    (head + held.as_deref().unwrap_or_default(), None)
}

fn chunks<E: Send + 'static>(
    wire: &Arc<Wire>,
    (head, held): (String, Option<String>),
) -> impl nanocode_sync::Stream<Item = Result<Vec<u8>, E>> + Send + 'static {
    let wire = Arc::clone(wire);
    nanocode_sync::stream::unfold((Some(head), held), move |(head, held)| {
        let wire = Arc::clone(&wire);
        async move {
            if let Some(head) = head {
                if held.is_some() {
                    wire.started.store(true, Ordering::Release);
                }
                return Some((Ok(head.into_bytes()), (None, held)));
            }
            let held = held?;
            while !wire.released.load(Ordering::Acquire) {
                nanocode_platform::sleep(POLL).await;
            }
            Some((Ok(held.into_bytes()), (None, None)))
        }
    })
}

fn held_at(sse: &str, at: &str) -> (String, Option<String>) {
    let index = sse
        .find(at)
        .expect("the held Messages stream has the event it is held at");
    (sse[..index].to_owned(), Some(sse[index..].to_owned()))
}

struct Cell(Arc<Wire>);

impl CodeModeHost for Cell {
    fn tool_definitions(
        &self,
        _session_id: &str,
    ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        Ok(Vec::new())
    }

    fn execute<'a>(
        &'a self,
        _source: &'a str,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            self.0.started.store(true, Ordering::Release);
            let (text, success) = loop {
                if self.0.preempts.load(Ordering::Acquire) > 0 {
                    break (format!("Script interrupted\nOutput:\n{INTERRUPTED}"), false);
                }
                if self.0.released.load(Ordering::Acquire) {
                    break (HELD.to_owned(), true);
                }
                nanocode_platform::sleep(POLL).await;
            };
            Ok(CodeModeExecution {
                cell: None,
                output: ToolOutputBody::Text(text),
                success,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
            })
        })
    }

    fn execute_with_local_tools<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        _tools: Vec<Arc<dyn nanocode_code_mode::Tool>>,
        _observer: Option<&'a mut dyn nanocode_code_mode::embedded::CodeModeObserver>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        self.execute(source, context)
    }

    fn preempt_turn<'a>(
        &'a self,
        _session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        self.0.preempts.fetch_add(1, Ordering::AcqRel);
        Box::pin(async { Ok(()) })
    }
}

fn anthropic_events(reply: Reply) -> (String, Option<String>) {
    match reply {
        Reply::Cell => (
            crate::server::events(
                CLAUDE_MODEL,
                "cell1",
                &json!({"type": "tool_use", "id": "toolu_cell1", "name": PYTHON, "input": {}}),
                Some(
                    json!({"type": "input_json_delta", "partial_json": json!({"code": CODE}).to_string()}),
                ),
                "tool_use",
            ),
            None,
        ),
        Reply::Writing => held_at(
            &crate::server::events(
                CLAUDE_MODEL,
                "cell-writing",
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": WRITING})),
                "end_turn",
            ),
            "event: content_block_stop",
        ),
        Reply::Silent => whole(anthropic_events(Reply::Writing)),
        Reply::Done => (
            crate::server::events(
                CLAUDE_MODEL,
                "cell-text",
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": DONE})),
                "end_turn",
            ),
            None,
        ),
    }
}

fn streamed(wire: &Arc<Wire>, body: (String, Option<String>)) -> nanocode::http::Response {
    nanocode::http::Response::new(
        nanocode_http::types::StatusCode::OK,
        event_stream(),
        Box::pin(chunks(wire, body)),
    )
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let reply = self.0.reply(request.body.as_bytes());
            drop(request);
            self.0.hold(reply).await;
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(chunks(&self.0, anthropic_events(reply))),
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
            let reply = self.0.reply(&body);
            self.0.hold(reply).await;
            Ok(streamed(&self.0, anthropic_events(reply)))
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
            let last = |part: Value| {
                let chunk = json!({
                    "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                    "modelVersion": GEMINI_MODEL,
                });
                format!("data: {chunk}\n\n")
            };
            let reply = self.0.reply(&body);
            self.0.hold(reply).await;
            let writing = || {
                let chunk = json!({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": WRITING}]}}],
                    "modelVersion": GEMINI_MODEL,
                });
                (
                    format!("data: {chunk}\n\n"),
                    Some(last(json!({"text": WRITTEN}))),
                )
            };
            let body = match reply {
                Reply::Cell => (
                    last(json!({"functionCall": {"name": PYTHON, "args": {"code": CODE}}})),
                    None,
                ),
                Reply::Writing => writing(),
                Reply::Silent => whole(writing()),
                Reply::Done => (last(json!({"text": DONE})), None),
            };
            Ok(streamed(&self.0, body))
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
            let reply = self.0.reply(&body);
            let number = self.0.calls.load(Ordering::Acquire);
            self.0.hold(reply).await;
            let id = format!("resp_cell{number}");
            let message = |text: &str| {
                json!({
                    "type": "message",
                    "id": format!("msg_cell{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                })
            };
            let item = match reply {
                Reply::Cell => json!({
                    "type": "function_call",
                    "id": "fc_cell1",
                    "call_id": "call_cell1",
                    "name": PYTHON,
                    "arguments": json!({"code": CODE}).to_string(),
                }),
                Reply::Writing | Reply::Silent => message(&format!("{WRITING}{WRITTEN}")),
                Reply::Done => message(DONE),
            };
            let created = codex_sse(&[json!({"type": "response.created", "response": {"id": id}})]);
            let rest = codex_sse(&[
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ]);
            let delta = codex_sse(&[
                json!({"type": "response.output_text.delta", "output_index": 0, "delta": WRITING}),
            ]);
            let body = match reply {
                Reply::Writing => (created + &delta, Some(rest)),
                Reply::Silent => (created + &delta + &rest, None),
                Reply::Cell | Reply::Done => (created + &rest, None),
            };
            Ok(streamed(&self.0, body))
        })
    }
}

fn codex_sse(events: &[Value]) -> String {
    events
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
        .collect()
}

fn tools(wire: &Arc<Wire>) -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .code_mode_host(Cell(Arc::clone(wire)))
        .build()
        .map_err(|error| format!("tools: {error}"))
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn facts() -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::new(MemoryGates::new()) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false,
            Vec::new(),
        )),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

async fn open(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<nanocode::Agent, String> {
    let builder = Nanocode::builder(crate::context())
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir());
    let builder = match backend {
        Backend::CodexFacts => builder.gates(facts()),
        Backend::Claude | Backend::Codex | Backend::CodexGated | Backend::Gemini | Backend::Pi => {
            builder.durability(
                nanocode::session_store(kv.store())
                    .map_err(|error| format!("session store: {error}"))?,
            )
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
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| false))
                .build()
        }
        Backend::Codex | Backend::CodexGated | Backend::CodexFacts => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(wire)))
                .model(nanocode::codex::Model::Luna)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder
                .tools(tools(wire)?)
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| false))
                .build()
        }
        Backend::Gemini => builder
            .tools(tools(wire)?)
            .google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(|_| false)
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: "http://model.sim".to_owned(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                        user_agent: "sim".to_owned(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(GeminiWire(Arc::clone(wire))))
                    .app_data(std::env::temp_dir().join("nanocode-sim-steer-cell")),
            )
            .build(),
        Backend::Pi => builder
            .pi(PiHarness::new()
                .anthropic(AnthropicEndpoint {
                    base_url: "https://api.anthropic.com".to_owned(),
                    api_key: Some("sim-key".to_owned()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(PiWire(Arc::clone(wire))))
                .workspace(std::env::temp_dir())
                .tools(tools(wire)?))
            .for_backend::<Pi>()
            .model(CLAUDE_MODEL.to_owned())
            .build(),
    }
    .map_err(|error| format!("runtime build: {error}"))?;
    let spawn = runtime.spawn().session_id(SESSION);
    let opened = match backend {
        Backend::Claude => {
            spawn
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Haiku55)
                .build()
                .await
        }
        Backend::Codex | Backend::CodexGated | Backend::CodexFacts => {
            spawn
                .backend::<nanocode::Codex>()
                .model(nanocode::codex::Model::Luna)
                .build()
                .await
        }
        Backend::Gemini => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(GEMINI_MODEL)
                .build()
                .await
        }
        Backend::Pi => spawn.build().await,
    };
    let (agent, events) = opened.map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(agent)
}

async fn turn(
    backend: Backend,
    priority: SteerPriority,
    wire: &Arc<Wire>,
    kv: &SimSql,
) -> Result<nanocode::TurnResult, String> {
    let agent = open(backend, wire, kv).await?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id(REQUEST))
        .await
        .map_err(|error| format!("turn: {error}"))?;
    while !wire.started.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_priority(STEER_ID.to_owned(), Prompt::new(STEER_TEXT), priority)
        .await
        .map_err(|error| format!("steer: {error}"))?;
    nanocode_platform::sleep(SETTLE).await;
    wire.before_release
        .store(wire.calls.load(Ordering::Acquire), Ordering::Release);
    wire.released.store(true, Ordering::Release);
    turn.result()
        .await
        .map_err(|error| format!("turn result: {error}"))
}

const fn interrupts(priority: SteerPriority) -> bool {
    match priority {
        SteerPriority::Now => true,
        SteerPriority::Next => false,
        SteerPriority::NextWithin(after) => after.as_nanos() < SETTLE.as_nanos(),
    }
}

const fn cuts(backend: Backend, priority: SteerPriority) -> bool {
    matches!(priority, SteerPriority::Now) && !matches!(backend, Backend::CodexGated)
}

fn judged(
    wire: &Wire,
    (backend, priority): (Backend, SteerPriority),
    result: &nanocode::TurnResult,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let cuts = wire.phase != Phase::Cell && cuts(backend, priority);
    let output = match wire.phase {
        Phase::Cell => {
            let preempts = wire.preempts.load(Ordering::Acquire);
            let interrupts = interrupts(priority);
            if interrupts && preempts == 0 {
                wrong.push("the steer did not interrupt the running Python cell".to_owned());
            }
            if !interrupts && preempts > 0 {
                wrong.push(format!(
                    "a steer preempted the running Python cell {preempts} times"
                ));
            }
            if interrupts { INTERRUPTED } else { HELD }
        }
        Phase::Output | Phase::Silent => {
            let before = wire.before_release.load(Ordering::Acquire);
            if cuts && before != 2 {
                wrong.push(format!(
                    "{before} model requests before the held output was released: the steer did not cut the model output"
                ));
            }
            if !cuts && before != 1 {
                wrong.push(format!(
                    "{before} model requests before the held output was released: the steer cut the model output"
                ));
            }
            WRITING
        }
    };
    if result.final_message() != DONE {
        wrong.push(format!(
            "the turn's final message was {:?}, not {DONE:?}",
            result.final_message()
        ));
    }
    let bodies = wire.bodies.get();
    if bodies.len() != 2 {
        wrong.push(format!("{} model requests, not 2", bodies.len()));
        return wrong;
    }
    if bodies[0].contains(STEER_MARK) {
        wrong.push("the first model request held the steer".to_owned());
    }
    let body = &bodies[1];
    if body.matches(STEER_MARK).count() != 1 {
        wrong.push("the second model request did not hold the steer once".to_owned());
    }
    match (body.find(output), body.find(STEER_MARK)) {
        (Some(at), Some(steer)) if at < steer => {}
        (None, _) if cuts => {}
        (at, steer) => wrong.push(format!(
            "the steer at {steer:?} does not follow the {output} output at {at:?}"
        )),
    }
    wrong
}

fn case(
    seed: u64,
    clock: &Arc<Clock>,
    (phase, backend, priority): (Phase, Backend, SteerPriority),
) -> Result<u64, String> {
    let wire = Arc::new(Wire {
        phase,
        calls: AtomicU64::new(0),
        bodies: Atom::new(Vec::new()),
        started: AtomicBool::new(false),
        released: AtomicBool::new(false),
        preempts: AtomicU64::new(0),
        before_release: AtomicU64::new(0),
    });
    let kv = SimSql::open(seed, clock);
    let label = format!("steer_cell {phase:?} {backend:?} {priority:?}");
    nanocode_backend_codex::sim::release_model_cut(backend == Backend::Codex);
    let ended = epoch(seed, clock, &label, turn(backend, priority, &wire, &kv));
    nanocode_backend_codex::sim::release_model_cut(false);
    let result = match ended {
        (Ended::Finished, Some(Ok(result))) => result,
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => return Err(format!("{label}: ended {ended:?} without a result")),
    };
    let wrong = judged(&wire, (backend, priority), &result);
    if wrong.is_empty() {
        Ok(wire.calls.load(Ordering::Acquire))
    } else {
        Err(format!("{label}: {}", wrong.join("; ")))
    }
}

pub fn check(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let mut calls = 0;
    let mut wrong = Vec::new();
    for phase in [Phase::Cell, Phase::Output, Phase::Silent] {
        for backend in [
            Backend::Claude,
            Backend::Codex,
            Backend::CodexGated,
            Backend::CodexFacts,
            Backend::Gemini,
            Backend::Pi,
        ] {
            for priority in [
                SteerPriority::Now,
                SteerPriority::Next,
                SteerPriority::NextWithin(WITHIN_SETTLE),
                SteerPriority::NextWithin(BEYOND_SETTLE),
            ] {
                match case(seed, clock, (phase, backend, priority)) {
                    Ok(count) => calls += count,
                    Err(error) => wrong.push(error),
                }
            }
        }
    }
    if wrong.is_empty() {
        Ok(calls)
    } else {
        Err(wrong.join(" | "))
    }
}
