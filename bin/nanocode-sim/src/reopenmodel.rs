use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, AgentEvents, ClaudeClient, Nanocode, NanocodeError, PromptRequest, Tools,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, PiBuilder, PiExtract, PiHarness},
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-000000e0de11";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_FIRST: nanocode::ClaudeModel = nanocode::ClaudeModel::Sonnet46;
const CLAUDE_SECOND: nanocode::ClaudeModel = nanocode::ClaudeModel::Opus55;
const CLAUDE_FALLBACK: &str = "claude-opus-4-8";
const CODEX_FIRST: nanocode::codex::Model = nanocode::codex::Model::Luna;
const CODEX_SECOND: nanocode::codex::Model = nanocode::codex::Model::Terra;
const GEMINI_FIRST: &str = "gemini-4-neon";
const GEMINI_SECOND: &str = "gemini-3-pro-preview";
const PI_FIRST: &str = "claude-haiku-5-5";
const PI_SECOND: &str = "claude-sonnet-4-6";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReopenModelMutation {
    #[default]
    None,
    ClaudeKeepsRecordedModel,
    ClaudeSwitchKeepsLatch,
    CodexKeepsRecordedModel,
    AntigravityKeepsRecordedModel,
    PiKeepsRecordedModel,
}

impl ReopenModelMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudeKeepsRecordedModel,
        Self::ClaudeSwitchKeepsLatch,
        Self::CodexKeepsRecordedModel,
        Self::AntigravityKeepsRecordedModel,
        Self::PiKeepsRecordedModel,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudeKeepsRecordedModel => "claude_keeps_recorded_model",
            Self::ClaudeSwitchKeepsLatch => "claude_switch_keeps_latch",
            Self::CodexKeepsRecordedModel => "codex_keeps_recorded_model",
            Self::AntigravityKeepsRecordedModel => "antigravity_keeps_recorded_model",
            Self::PiKeepsRecordedModel => "pi_keeps_recorded_model",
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
        nanocode::claude::sim::mutate(match self {
            Self::ClaudeKeepsRecordedModel => {
                nanocode::claude::sim::Mutation::ReopenKeepsRecordedModel
            }
            Self::ClaudeSwitchKeepsLatch => nanocode::claude::sim::Mutation::SwitchKeepsLatch,
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexKeepsRecordedModel => {
                nanocode_backend_codex::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::AntigravityKeepsRecordedModel => {
                nanocode_backend_antigravity::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiKeepsRecordedModel => {
                nanocode_backend_pi::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReopenModelStats {
    pub cases: u64,
    pub opens: u64,
    pub refused: u64,
    pub model_calls: u64,
}

impl ReopenModelStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.opens += other.opens;
        self.refused += other.refused;
        self.model_calls += other.model_calls;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
    Pi,
}

impl Backend {
    fn models(self) -> (String, String) {
        match self {
            Self::Claude => (
                CLAUDE_FIRST.as_str().to_owned(),
                CLAUDE_SECOND.as_str().to_owned(),
            ),
            Self::Codex => (
                CODEX_FIRST.as_str().to_owned(),
                CODEX_SECOND.as_str().to_owned(),
            ),
            Self::Gemini => (GEMINI_FIRST.to_owned(), GEMINI_SECOND.to_owned()),
            Self::Pi => (PI_FIRST.to_owned(), PI_SECOND.to_owned()),
        }
    }

    const fn switches(self) -> bool {
        matches!(self, Self::Claude | Self::Pi)
    }
}

#[derive(Default)]
struct Wire {
    models: Atom<Vec<String>>,
    refusals: AtomicU64,
}

impl Wire {
    fn record(&self, model: String) {
        self.models.update(|models| models.push(model.clone()));
    }

    fn calls(&self) -> usize {
        self.models.read(Vec::len)
    }

    fn since(&self, from: usize) -> Vec<String> {
        self.models.read(|models| models[from..].to_vec())
    }
}

fn body_model(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default()
}

fn anthropic_sse(model: &str, refusal: bool) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_reopen",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 100, "output_tokens": 0},
        },
    });
    let block_start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}});
    let delta = json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}});
    let block_stop = json!({"type": "content_block_stop", "index": 0});
    let stop = if refusal {
        json!({"stop_reason": "refusal", "stop_sequence": null, "stop_details": {"type": "refusal", "category": "cyber"}})
    } else {
        json!({"stop_reason": "end_turn", "stop_sequence": null})
    };
    let message_delta =
        json!({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}});
    let message_stop = json!({"type": "message_stop"});
    format!(
        "event: message_start\ndata: {start}\n\n\
         event: content_block_start\ndata: {block_start}\n\n\
         event: content_block_delta\ndata: {delta}\n\n\
         event: content_block_stop\ndata: {block_stop}\n\n\
         event: message_delta\ndata: {message_delta}\n\n\
         event: message_stop\ndata: {message_stop}\n\n"
    )
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let model = body_model(request.body.as_bytes());
            drop(request);
            self.0.record(model.clone());
            let refusal = model == CLAUDE_FIRST.as_str()
                && self.0.refusals.fetch_add(1, Ordering::AcqRel) == 0;
            let sse = anthropic_sse(&model, refusal);
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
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
            let model = body_model(&request.body.collect().await?);
            self.0.record(model.clone());
            let sse = anthropic_sse(&model, false);
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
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
            let model = request
                .url
                .split_once("/models/")
                .and_then(|(_, rest)| rest.split(':').next())
                .unwrap_or_default()
                .to_owned();
            drop(request.body.collect().await?);
            self.0.record(model);
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": "done"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 1, "totalTokenCount": 101},
            });
            let sse = format!("data: {chunk}\n\n");
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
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
            let model = body_model(&request.body.collect().await?);
            self.0.record(model);
            let events = [
                json!({"type": "response.created", "response": {"id": "resp_reopen"}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": {
                    "type": "message",
                    "id": "msg_reopen",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }}),
                json!({"type": "response.completed", "response": {"id": "resp_reopen", "status": "completed", "output": [], "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101}}}),
            ];
            let sse: String = events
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
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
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

fn facts(backend: Backend, gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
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

fn runtime(backend: Backend, wire: &Arc<Wire>, facts: Arc<GateFacts>) -> Result<Nanocode, String> {
    let builder = Nanocode::builder(crate::context())
        .runner_management(false)
        .tools_factory(|_| Tools::builder().without_defaults().build())
        .workspace(std::env::temp_dir())
        .gates(facts);
    match backend {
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
                .claude(nanocode::ClaudeHarness::new(client).configure(|claude| {
                    Ok(claude
                        .refusal_fallback_scope(nanocode::claude::RefusalFallbackScope::Session))
                }))
                .build()
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(wire)))
                .model(CODEX_FIRST)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder.openai(nanocode::CodexHarness::new(openai)).build()
        }
        Backend::Gemini => builder
            .google(
                nanocode::antigravity::AntigravityHarness::new()
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: "http://model.sim".to_owned(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                        user_agent: "sim".to_owned(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(GeminiWire(Arc::clone(wire))))
                    .app_data(std::env::temp_dir().join("nanocode-sim-reopen-model")),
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
                .tools(
                    Tools::builder()
                        .without_defaults()
                        .build()
                        .map_err(|error| format!("tools: {error}"))?,
                ))
            .for_backend::<nanocode::pi::Pi>()
            .model(PI_FIRST.to_owned())
            .build(),
    }
    .map_err(|error| format!("runtime build: {error}"))
}

async fn spawn(
    runtime: &Nanocode,
    backend: Backend,
    second: bool,
) -> Result<(Agent, AgentEvents), NanocodeError> {
    let spawn = runtime.spawn().session_id(SESSION);
    match (backend, second) {
        (Backend::Claude, false) => {
            spawn
                .backend::<nanocode::Claude>()
                .model(CLAUDE_FIRST)
                .build()
                .await
        }
        (Backend::Claude, true) => {
            spawn
                .backend::<nanocode::Claude>()
                .model(CLAUDE_SECOND)
                .build()
                .await
        }
        (Backend::Codex, false) => {
            spawn
                .backend::<nanocode::Codex>()
                .model(CODEX_FIRST)
                .build()
                .await
        }
        (Backend::Codex, true) => {
            spawn
                .backend::<nanocode::Codex>()
                .model(CODEX_SECOND)
                .build()
                .await
        }
        (Backend::Gemini, second) => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(if second { GEMINI_SECOND } else { GEMINI_FIRST })
                .build()
                .await
        }
        (Backend::Pi, second) => {
            spawn
                .backend::<nanocode::pi::Pi>()
                .model(if second { PI_SECOND } else { PI_FIRST }.to_owned())
                .build()
                .await
        }
    }
}

struct Ran {
    wrong: Vec<String>,
    opens: u64,
    refused: u64,
}

async fn session(
    backend: Backend,
    wire: &Arc<Wire>,
    gates: &Arc<MemoryGates>,
    second: bool,
    turn: usize,
    ran: &mut Ran,
) -> Result<(), String> {
    let (first_model, second_model) = backend.models();
    let requested = if second { &second_model } else { &first_model };
    let facts = facts(backend, gates);
    let runtime = runtime(backend, wire, Arc::clone(&facts))?;
    let opened = spawn(&runtime, backend, second).await;
    let refusing = second && !backend.switches();
    let agent = match opened {
        Ok((agent, events)) => {
            drop(events);
            agent
        }
        Err(error) if refusing => {
            let detail = error.to_string();
            if !detail.contains(first_model.as_str()) || !detail.contains(second_model.as_str()) {
                ran.wrong.push(format!(
                    "reopen {turn} on {requested} was refused with {detail:?}, which does not name both {first_model} and {second_model}"
                ));
            }
            ran.refused += 1;
            runtime
                .shutdown()
                .await
                .map_err(|error| format!("shutdown runtime: {error}"))?;
            return Ok(());
        }
        Err(error) => return Err(format!("open {turn} on {requested}: {error}")),
    };
    ran.opens += 1;
    if turn == 0 {
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
    }
    let from = wire.calls();
    let result = agent
        .prompt(PromptRequest::new(format!("turn {turn}")).request_id(format!("reopen-{turn}")))
        .await
        .map_err(|error| format!("turn {turn}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("turn {turn} result: {error}"));
    let sent = wire.since(from);
    let expected = match (backend, turn) {
        (Backend::Claude, 0) => vec![requested.clone(), CLAUDE_FALLBACK.to_owned()],
        (Backend::Claude, 1) => vec![CLAUDE_FALLBACK.to_owned()],
        _ => vec![requested.clone()],
    };
    if refusing {
        ran.wrong.push(format!(
            "reopen {turn} on {requested} opened a thread recorded on {first_model} and sent {sent:?}"
        ));
    } else if sent != expected {
        ran.wrong.push(format!(
            "reopen {turn} requested {requested} and the wire carried {sent:?}, not {expected:?}"
        ));
    }
    result?;
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    facts
        .log(SESSION)
        .ack()
        .await
        .map_err(|error| format!("ack: {error}"))?;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown agent: {error}"))?;
    runtime
        .shutdown()
        .await
        .map_err(|error| format!("shutdown runtime: {error}"))
}

async fn run(backend: Backend, wire: &Arc<Wire>) -> Result<Ran, String> {
    let gates = Arc::new(MemoryGates::new());
    let mut ran = Ran {
        wrong: Vec::new(),
        opens: 0,
        refused: 0,
    };
    for (turn, second) in [false, false, true, true, false].into_iter().enumerate() {
        session(backend, wire, &gates, second, turn, &mut ran).await?;
    }
    Ok(ran)
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<(Ran, usize), String> {
    let wire = Arc::new(Wire::default());
    let label = format!("reopen_model {backend:?}");
    match epoch(seed, clock, &label, run(backend, &wire)) {
        (Ended::Finished, Some(Ok(ran))) if ran.wrong.is_empty() => Ok((ran, wire.calls())),
        (Ended::Finished, Some(Ok(ran))) => Err(format!("{label}: {}", ran.wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(seed: u64, mutation: ReopenModelMutation) -> Result<(u64, ReopenModelStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = ReopenModelStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Gemini,
        Backend::Pi,
    ] {
        stats.cases += 1;
        match case(seed, &clock, backend) {
            Ok((ran, calls)) => {
                stats.opens += ran.opens;
                stats.refused += ran.refused;
                stats.model_calls += calls as u64;
                digest = fnv(
                    digest,
                    format!("{backend:?} {calls} {} {}", ran.opens, ran.refused).as_bytes(),
                );
            }
            Err(error) => wrong.push(error),
        }
    }
    ReopenModelMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: ReopenModelMutation,
    twice: bool,
    verbose: bool,
    totals: &mut ReopenModelStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("reopen_model :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} reopen_model stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "reopen_model :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("reopen_model :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: ReopenModelMutation) -> String {
    let mut command = format!("nanocode-sim --scenario reopen_model --seed {seed}");
    if mutation != ReopenModelMutation::None {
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
    mutation: ReopenModelMutation,
    totals: &ReopenModelStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=reopen_model mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        ReopenModelMutation::None if failed == 0 => ExitCode::SUCCESS,
        ReopenModelMutation::None => ExitCode::FAILURE,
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
