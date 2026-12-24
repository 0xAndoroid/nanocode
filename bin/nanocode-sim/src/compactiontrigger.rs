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
    ClaudeClient, Nanocode, NanocodeError, PromptRequest, Thinking, Tools,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, Pi, PiBuilder, PiHarness},
};
use nanocode_types_core::events::AgentEventKind;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::{FNV_OFFSET, fnv},
    sqlstore::SimSql,
    steercarry::{epoch, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000c0a77e16";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const SUMMARY: &str = "<summary>compacted history</summary>";
const CODEX_COMPACTION: &str = "\"type\":\"compaction_trigger\"";
const BELOW: u64 = 1_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompactionTriggerMutation {
    #[default]
    None,
    ClaudeTriggerIgnored,
    CodexTriggerIgnored,
    PiTriggerAsWindow,
    AntigravityTriggerClamped,
    TriggerOverWindowAccepted,
}

impl CompactionTriggerMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudeTriggerIgnored,
        Self::CodexTriggerIgnored,
        Self::PiTriggerAsWindow,
        Self::AntigravityTriggerClamped,
        Self::TriggerOverWindowAccepted,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudeTriggerIgnored => "claude_trigger_ignored",
            Self::CodexTriggerIgnored => "codex_trigger_ignored",
            Self::PiTriggerAsWindow => "pi_trigger_as_window",
            Self::AntigravityTriggerClamped => "antigravity_trigger_clamped",
            Self::TriggerOverWindowAccepted => "trigger_over_window_accepted",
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
            Self::ClaudeTriggerIgnored => nanocode::claude::sim::Mutation::TriggerIgnored,
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexTriggerIgnored => nanocode_backend_codex::sim::Mutation::TriggerIgnored,
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiTriggerAsWindow => nanocode_backend_pi::sim::Mutation::TriggerAsWindow,
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::AntigravityTriggerClamped => {
                nanocode_backend_antigravity::sim::Mutation::TriggerClamped
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_agent::backend::sim::mutate(match self {
            Self::TriggerOverWindowAccepted => {
                nanocode_agent::backend::sim::Mutation::TriggerOverWindowAccepted
            }
            _ => nanocode_agent::backend::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CompactionTriggerStats {
    pub cases: u64,
    pub turns: u64,
    pub model_calls: u64,
    pub compactions: u64,
}

impl CompactionTriggerStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.turns += other.turns;
        self.model_calls += other.model_calls;
        self.compactions += other.compactions;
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
    const fn prepares(self) -> bool {
        matches!(self, Self::Claude)
    }

    const fn trigger(self) -> u64 {
        match self {
            Self::Gemini => 600_000,
            Self::Claude | Self::Codex | Self::Pi => 100_000,
        }
    }
}

struct Wire {
    calls: AtomicU64,
    usage: AtomicU64,
}

impl Wire {
    fn reply(&self) -> (u64, u64) {
        let number = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        (number, self.usage.load(Ordering::Acquire))
    }
}

fn anthropic_sse(number: u64, usage: u64) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": format!("msg_trigger{number}"),
            "type": "message",
            "role": "assistant",
            "model": CLAUDE_MODEL,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": usage, "output_tokens": 0},
        },
    });
    let block_start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}});
    let delta = json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SUMMARY}});
    let block_stop = json!({"type": "content_block_stop", "index": 0});
    let message_delta = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 1}});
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
            let server_compaction = serde_json::from_str::<Value>(&request.body)
                .is_ok_and(|body| body.get("compaction").is_some());
            drop(request);
            if server_compaction {
                return Ok(HttpResponse::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "compaction parameter is not supported"}}).to_string().into_bytes())
                    })),
                ));
            }
            let (number, usage) = self.0.reply();
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(anthropic_sse(number, usage).into_bytes())
                })),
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
            drop(request.body.collect().await?);
            let (number, usage) = self.0.reply();
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(anthropic_sse(number, usage).into_bytes())
                })),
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
            drop(request.body.collect().await?);
            let (_, usage) = self.0.reply();
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": SUMMARY}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": usage, "candidatesTokenCount": 1, "totalTokenCount": usage + 1},
                "modelVersion": GEMINI_MODEL,
            });
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(format!("data: {chunk}\n\n").into_bytes())
                })),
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
            let body = request.body.collect().await?;
            drop(request);
            let (number, usage) = self.0.reply();
            let id = format!("resp_trigger{number}");
            let item = if String::from_utf8_lossy(&body).contains(CODEX_COMPACTION) {
                json!({"type": "compaction", "id": format!("cmp_trigger{number}"), "encrypted_content": format!("COMPACTED{number}")})
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_trigger{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": SUMMARY}],
                })
            };
            let events = [
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": usage, "output_tokens": 1, "total_tokens": usage + 1}}}),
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

async fn open(
    backend: Backend,
    wire: &Arc<Wire>,
    kv: &SimSql,
) -> Result<(nanocode::Agent, nanocode::AgentEvents), String> {
    let store =
        nanocode::session_store(kv.store()).map_err(|error| format!("session store: {error}"))?;
    let tools = || {
        Tools::builder()
            .without_defaults()
            .build()
            .map_err(|error| format!("tools: {error}"))
    };
    let builder = Nanocode::builder(crate::context())
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(store);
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
                .tools(tools()?)
                .claude(nanocode::ClaudeHarness::new(client))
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
                .tools(tools()?)
                .openai(nanocode::CodexHarness::new(openai))
                .build()
        }
        Backend::Gemini => builder
            .tools(tools()?)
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
                    .app_data(std::env::temp_dir().join("nanocode-sim-compaction-trigger")),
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
                .tools(tools()?))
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
        Backend::Codex => {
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
    Ok((agent, events))
}

struct Ran {
    wrong: Vec<String>,
    turns: u64,
    compactions: u64,
    estimates: Vec<u64>,
}

async fn budget(agent: &nanocode::Agent) -> Result<nanocode::backend::ContextBudget, String> {
    agent
        .context_budget()
        .await
        .map_err(|error| format!("context budget: {error}"))
}

async fn settled(
    agent: &nanocode::Agent,
    events: &mut nanocode::AgentEvents,
) -> Result<Vec<Value>, String> {
    let open = agent
        .open_compaction()
        .map_err(|error| format!("open compaction: {error}"))?;
    if let Some(ticket) = open {
        ticket.receipt().await;
    }
    let mut started = Vec::new();
    while let Some(Some(event)) =
        nanocode_sync::FutureExt::now_or_never(nanocode_sync::StreamExt::next(events))
    {
        let payload = || {
            serde_json::from_str::<Value>(event.payload.get())
                .map_err(|error| format!("compaction event: {error}"))
        };
        match event.kind {
            AgentEventKind::CompactionStarted => started.push(payload()?),
            AgentEventKind::CompactionSettled => {
                let settled = payload()?;
                if settled["status"] != "installed" {
                    return Err(format!("a threshold ticket settled as {settled}"));
                }
            }
            _ => {}
        }
    }
    Ok(started)
}

async fn run(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<Ran, String> {
    let (agent, mut events) = open(backend, wire, kv).await?;
    let trigger = backend.trigger();
    let window = budget(&agent).await?.window;
    if trigger >= window {
        return Err(format!(
            "the {window}-token window leaves no room for a {trigger}-token trigger"
        ));
    }
    let mut ran = Ran {
        wrong: Vec::new(),
        turns: 0,
        compactions: 0,
        estimates: Vec::new(),
    };
    for refused in [0, window + 1] {
        match agent.set_auto_compact_token_limit(Some(refused)).await {
            Err(NanocodeError::InvalidRequest(_)) => {}
            other => ran.wrong.push(format!(
                "a {refused}-token trigger on a {window}-token window was {other:?}, not refused"
            )),
        }
    }
    agent
        .set_auto_compact_token_limit(Some(trigger))
        .await
        .map_err(|error| format!("set trigger: {error}"))?;
    let set = budget(&agent).await?;
    if set.window != window || set.trigger != Some(trigger) {
        ran.wrong.push(format!(
            "the budget after setting a {trigger}-token trigger is {set:?}"
        ));
    }
    let plan = [
        (BELOW, false),
        (trigger - BELOW, false),
        (trigger, false),
        (BELOW, true),
    ];
    for (index, (usage, compacts)) in plan.into_iter().enumerate() {
        wire.usage.store(usage, Ordering::Release);
        let mut turn = agent
            .prompt(
                PromptRequest::new(format!("turn {index}")).request_id(format!("trigger-{index}")),
            )
            .await
            .map_err(|error| format!("turn {index}: {error}"))?;
        let mut started = Vec::new();
        while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
            if event.kind == AgentEventKind::ModelCompactionStarted {
                started.push(
                    serde_json::from_str::<Value>(event.payload.get())
                        .map_err(|error| format!("compaction event: {error}"))?,
                );
            }
        }
        turn.await
            .map_err(|error| format!("turn {index} result: {error}"))?;
        if backend.prepares() {
            started.extend(settled(&agent, &mut events).await?);
        }
        ran.turns += 1;
        ran.compactions += started.len() as u64;
        if started.len() != usize::from(compacts) {
            ran.wrong.push(format!(
                "turn {index} after {usage} reported input tokens compacted {} times, not {}",
                started.len(),
                usize::from(compacts)
            ));
        }
        for event in &started {
            let limit = event
                .get("auto_compact_token_limit")
                .and_then(Value::as_u64);
            let active = event.get("active_context_tokens").and_then(Value::as_u64);
            if (limit != Some(trigger) && !backend.prepares())
                || active.is_none_or(|active| active < trigger)
            {
                ran.wrong.push(format!(
                    "turn {index} compacted at {active:?} tokens against a limit of {limit:?}, not at {trigger}"
                ));
            }
        }
        let after = budget(&agent).await?;
        ran.estimates.push(after.estimated_input);
        let reached = after.estimated_input >= trigger;
        if (index == 1 && reached) || (index == 2 && !reached) {
            ran.wrong.push(format!(
                "after turn {index} reported {usage} input tokens the budget estimates {} against a {trigger}-token trigger",
                after.estimated_input
            ));
        }
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    Ok(ran)
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<(Ran, u64), String> {
    let wire = Arc::new(Wire {
        calls: AtomicU64::new(0),
        usage: AtomicU64::new(BELOW),
    });
    let kv = SimSql::open(seed, clock);
    let label = format!("compaction_trigger {backend:?}");
    match epoch(seed, clock, &label, run(backend, &wire, &kv)) {
        (Ended::Finished, Some(Ok(ran))) if ran.wrong.is_empty() => {
            Ok((ran, wire.calls.load(Ordering::Acquire)))
        }
        (Ended::Finished, Some(Ok(ran))) => Err(format!("{label}: {}", ran.wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: CompactionTriggerMutation,
) -> Result<(u64, CompactionTriggerStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = CompactionTriggerStats::default();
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
                stats.turns += ran.turns;
                stats.compactions += ran.compactions;
                stats.model_calls += calls;
                digest = fnv(
                    digest,
                    format!("{backend:?} {calls} {:?}", ran.estimates).as_bytes(),
                );
            }
            Err(error) => wrong.push(error),
        }
    }
    CompactionTriggerMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: CompactionTriggerMutation,
    twice: bool,
    verbose: bool,
    totals: &mut CompactionTriggerStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("compaction_trigger :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} compaction_trigger stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "compaction_trigger :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("compaction_trigger :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: CompactionTriggerMutation) -> String {
    let mut command = format!("nanocode-sim --scenario compaction_trigger --seed {seed}");
    if mutation != CompactionTriggerMutation::None {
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
    mutation: CompactionTriggerMutation,
    totals: &CompactionTriggerStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=compaction_trigger mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        CompactionTriggerMutation::None if failed == 0 => ExitCode::SUCCESS,
        CompactionTriggerMutation::None => ExitCode::FAILURE,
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
