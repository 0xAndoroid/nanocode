use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, PromptRequest, Tools,
    antigravity::GoogleBuilder,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_sync::Atom;
use nanocode_tool_host::effects::EffectClass;
use serde_json::{Value, json, value::RawValue};

use crate::{
    executor::{Clock, Ended},
    rng::Rng,
    steercarry::{CRASH_AFTER, epoch, event_stream},
};

const TOOL: &str = "mcp__ledger__probe";
const MARKER: &str = "PROBEMARK";
const OUTPUT: &str = "PROBEMARK \"quoted\" caf\u{e9} \u{2603}\ttab\nline two";
const TURN: &str = "probe-turn";
const STEER_ID: &str = "probe-steer";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const POLL: Duration = Duration::from_millis(5);
const RESULT_KEYS: [&str; 3] = ["tool_use_id", "call_id", "functionResponse"];
const EXEC: &str = "python";
const SCRIPT: &str = "r = tools.mcp__ledger__probe()\nprint(json.dumps(r))";
const GATE_UNKNOWN: &str = "Tool execution interrupted by a host crash; outcome unknown";
const PYTHON_NOT_RUN: &str = "Python did not run";
const KILL_MARGIN: Duration = Duration::from_secs(30);
const SYSTEM_DATE: &str = "Today's date: ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Direct,
    Cell,
    OpenRound,
}

const LANES: [(Backend, &str); 3] = [
    (Backend::Claude, "0190f5a2-7c1e-7000-8000-0000006a7e01"),
    (Backend::Codex, "0190f5a2-7c1e-7000-8000-0000006a7e02"),
    (Backend::Gemini, "0190f5a2-7c1e-7000-8000-0000006a7e03"),
];

const CODE_LANES: [(Backend, &str); 3] = [
    (Backend::Claude, "0190f5a2-7c1e-7000-8000-0000006a7c01"),
    (Backend::Codex, "0190f5a2-7c1e-7000-8000-0000006a7c02"),
    (Backend::Gemini, "0190f5a2-7c1e-7000-8000-0000006a7c03"),
];

const OPEN_ROUND_LANES: [(Backend, &str); 3] = [
    (Backend::Claude, "0190f5a2-7c1e-7000-8000-0000006a7d01"),
    (Backend::Codex, "0190f5a2-7c1e-7000-8000-0000006a7d02"),
    (Backend::Gemini, "0190f5a2-7c1e-7000-8000-0000006a7d03"),
];

struct Lane {
    backend: Backend,
    session: &'static str,
    mode: Mode,
    bodies: Atom<Vec<String>>,
    hung_at: Atom<Option<usize>>,
    issued: AtomicU64,
    hang: AtomicBool,
}

impl Lane {
    fn steer(&self) -> String {
        format!("STEERMARK-{:?} use the second ledger", self.backend)
    }

    async fn reply(&self, body: &[u8]) -> Option<u64> {
        let body = String::from_utf8_lossy(body).into_owned();
        let resulted = match self.mode {
            Mode::Cell | Mode::OpenRound => self.issued.load(Ordering::Acquire) > 0,
            Mode::Direct => body.contains(MARKER),
        };
        let at = self.bodies.update(|bodies| {
            bodies.push(body.clone());
            bodies.len() - 1
        });
        if resulted && self.hang.load(Ordering::Acquire) {
            self.hung_at.set(Some(at));
            std::future::pending::<()>().await;
        }
        (!resulted && self.issued.load(Ordering::Acquire) == 0)
            .then(|| self.issued.fetch_add(1, Ordering::AcqRel) + 1)
    }
}

struct Lanes {
    lanes: Vec<Arc<Lane>>,
    mode: Mode,
    effect: EffectClass,
    runs: AtomicU64,
    entered: AtomicU64,
    released: AtomicBool,
}

impl Lanes {
    fn of(&self, backend: Backend) -> &Arc<Lane> {
        self.lanes
            .iter()
            .find(|lane| lane.backend == backend)
            .expect("every backend has a lane")
    }
}

struct Probe(Arc<Lanes>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.runs.fetch_add(1, Ordering::AcqRel);
            self.0.entered.fetch_add(1, Ordering::AcqRel);
            while !self.0.released.load(Ordering::Acquire) {
                nanocode_platform::sleep(POLL).await;
            }
            Ok(Value::String(OUTPUT.to_owned()))
        })
    }
}

struct ProbeEffects(EffectClass);

impl nanocode_gates::Tools for ProbeEffects {
    fn effect(&self, tool: &str) -> EffectClass {
        if tool == TOOL {
            self.0
        } else {
            EffectClass::External
        }
    }
}

struct ClaudeWire(Arc<Lane>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let call = self.0.reply(request.body.as_bytes()).await;
            drop(request);
            let (block, delta, stop) = match call {
                Some(number) if self.0.mode == Mode::Cell => (
                    json!({"type": "tool_use", "id": format!("toolu_probe{number}"), "name": EXEC, "input": {}}),
                    json!({"type": "input_json_delta", "partial_json": json!({"description": "Probe the ledger", "code": SCRIPT}).to_string()}),
                    "tool_use",
                ),
                Some(number) => (
                    json!({"type": "tool_use", "id": format!("toolu_probe{number}"), "name": TOOL, "input": {}}),
                    json!({"type": "input_json_delta", "partial_json": "{}"}),
                    "tool_use",
                ),
                None => (
                    json!({"type": "text", "text": ""}),
                    json!({"type": "text_delta", "text": "done"}),
                    "end_turn",
                ),
            };
            let sse = crate::server::events(CLAUDE_MODEL, "probe", &block, Some(delta), stop);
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

struct CodexWire(Arc<Lane>);

impl nanocode::http::Layer for CodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let call = self.0.reply(&body).await;
            let number = self.0.bodies.read(Vec::len);
            let id = format!("resp_probe{number}");
            let item = match call {
                Some(call) if self.0.mode == Mode::Cell => json!({
                    "type": "function_call",
                    "id": format!("fc_probe{call}"),
                    "call_id": format!("call_probe{call}"),
                    "name": EXEC,
                    "arguments": json!({"description": "Probe the ledger", "code": SCRIPT}).to_string(),
                }),
                Some(call) => json!({
                    "type": "function_call",
                    "id": format!("fc_probe{call}"),
                    "call_id": format!("call_probe{call}"),
                    "name": TOOL,
                    "arguments": "{}",
                }),
                None => json!({
                    "type": "message",
                    "id": format!("msg_probe{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }),
            };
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

struct GeminiWire(Arc<Lane>);

impl nanocode::http::Sender for GeminiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let part = match self.0.reply(&body).await {
                Some(_) if self.0.mode == Mode::Cell => {
                    json!({"functionCall": {"name": EXEC, "args": {"description": "Probe the ledger", "code": SCRIPT}}})
                }
                Some(_) => json!({"functionCall": {"name": TOOL, "args": {}}}),
                None => json!({"text": "done"}),
            };
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                "modelVersion": GEMINI_MODEL,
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

fn facts(
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    effect: EffectClass,
) -> Arc<nanocode_gates::GateFacts> {
    Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
        store: Arc::clone(gates) as nanocode_gates::SharedGates,
        policy: nanocode_gates::Policy {
            codec: nanocode_gatelog::Codec::Plain,
            at_risk: nanocode_gatelog::AtRisk { max: None },
            seen: nanocode_gates::Window::Turns(1),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        tools: Arc::new(ProbeEffects(effect)),
        workspace: None,
    }))
}

fn probe_tools(lanes: &Arc<Lanes>) -> Result<Tools, nanocode_tool_host::ToolsBuildError> {
    let code = lanes.mode == Mode::Cell;
    let exposure = if code {
        nanocode_tool_host::ToolExposure::CodeModeOnly
    } else {
        nanocode_tool_host::ToolExposure::DirectOnly
    };
    let mut tools = Tools::builder()
        .without_defaults()
        .exposure(exposure)
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Read one ledger line from the ledger server",
            json!({"type": "object", "properties": {}}),
            Arc::new(Probe(Arc::clone(lanes))),
        ))
        .build()?;
    if code {
        tools = tools.code_mode_host(crate::simpython::SimPythonHost::code_only());
    }
    Ok(tools)
}

fn runtime(lanes: &Arc<Lanes>, facts: Arc<nanocode_gates::GateFacts>) -> Result<Nanocode, String> {
    let claude = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(ClaudeWire(Arc::clone(lanes.of(Backend::Claude))));
    let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(CodexWire(Arc::clone(lanes.of(Backend::Codex))))
        .model(nanocode::codex::Model::Luna)
        .store(false)
        .build()
        .map_err(|error| format!("openai client: {error}"))?;
    let held = Arc::clone(lanes);
    let direct = lanes.mode != Mode::Cell;
    Nanocode::builder(crate::context())
        .runner_management(false)
        .tools_factory(move |_| probe_tools(&held))
        .gates(facts)
        .claude(nanocode::ClaudeHarness::new(claude).direct_tools_for(move |_| direct))
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(move |_| direct))
        .google(
            nanocode::antigravity::AntigravityHarness::new()
                .direct_tools_for(move |_| direct)
                .endpoint(nanocode::antigravity::Endpoint {
                    base_url: "http://model.sim".to_owned(),
                    auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                    user_agent: "sim".to_owned(),
                    route: nanocode::antigravity::Route::GeminiApi,
                    notice: None,
                })
                .sender(Arc::new(GeminiWire(Arc::clone(lanes.of(Backend::Gemini)))))
                .app_data(std::env::temp_dir().join("nanocode-sim-gate-tools")),
        )
        .build()
        .map_err(|error| format!("runtime build: {error}"))
}

async fn spawned(runtime: &Nanocode, lane: &Lane) -> Result<nanocode::Agent, String> {
    let spawn = runtime.spawn().session_id(lane.session);
    let opened = match lane.backend {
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
    };
    let (agent, events) = opened.map_err(|error| format!("{:?} spawn: {error}", lane.backend))?;
    drop(events);
    Ok(agent)
}

async fn killed(
    lanes: &Arc<Lanes>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
) -> Result<(), String> {
    let facts = facts(gates, lanes.effect);
    let runtime = runtime(lanes, Arc::clone(&facts))?;
    let mut turns = Vec::new();
    for lane in &lanes.lanes {
        let agent = spawned(&runtime, lane).await?;
        let turn = agent
            .prompt(
                PromptRequest::new(format!("PROBETURN read the ledger {:?}", lane.backend))
                    .request_id(TURN),
            )
            .await
            .map_err(|error| format!("{:?} prompt: {error}", lane.backend))?;
        turns.push((agent, turn));
    }
    while lanes.entered.load(Ordering::Acquire) < LANES.len() as u64 {
        nanocode_platform::sleep(POLL).await;
    }
    if lanes.mode != Mode::Direct {
        for lane in &lanes.lanes {
            facts
                .log(lane.session)
                .ack()
                .await
                .map_err(|error| format!("{:?} ack: {error}", lane.backend))?;
        }
        std::future::pending::<()>().await;
    }
    for (lane, (_, turn)) in lanes.lanes.iter().zip(&turns) {
        turn.steer_with_id(STEER_ID.to_owned(), Prompt::new(lane.steer()))
            .await
            .map_err(|error| format!("{:?} steer: {error}", lane.backend))?;
    }
    lanes.released.store(true, Ordering::Release);
    while lanes.lanes.iter().any(|lane| lane.hung_at.get().is_none()) {
        nanocode_platform::sleep(POLL).await;
    }
    for lane in &lanes.lanes {
        facts
            .log(lane.session)
            .ack()
            .await
            .map_err(|error| format!("{:?} ack: {error}", lane.backend))?;
    }
    std::future::pending::<()>().await;
    drop(turns);
    Ok(())
}

async fn closed(
    facts: &Arc<nanocode_gates::GateFacts>,
    session: &str,
) -> Result<(usize, usize, usize), String> {
    let store = nanocode_gates::GateStateStore::new(Arc::clone(facts));
    let logs = nanocode_durability_core::StateStore::facts(&store)
        .ok_or("a gate log store serves no fact logs")?;
    let replay = logs
        .scoped(session, true)
        .replay()
        .await
        .map_err(|error| format!("gate log facts unreadable: {error}"))?;
    let mut held = (0, 0, 0);
    for (_, fact) in &replay.facts {
        match fact {
            nanocode_durability_core::Fact::Input(input)
                if input.turn == TURN
                    && input.kind == nanocode_durability_core::InputKind::Prompt =>
            {
                held.0 += 1;
            }
            nanocode_durability_core::Fact::Marker(nanocode_durability_core::Marker::Status {
                turn,
                status: nanocode_durability_core::TurnStatus::Finished { .. },
            }) if turn == TURN => held.1 += 1,
            nanocode_durability_core::Fact::EffectResult(_) => held.2 += 1,
            _ => {}
        }
    }
    Ok(held)
}

async fn resumed(
    lanes: &Arc<Lanes>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
) -> Result<(), String> {
    let facts = facts(gates, lanes.effect);
    let runtime = runtime(lanes, Arc::clone(&facts))?;
    let mut agents = Vec::new();
    for lane in &lanes.lanes {
        let (agent, events) = runtime
            .open_session(lane.session)
            .await
            .map_err(|error| format!("{:?} reopen: {error}", lane.backend))?;
        if !agent.interrupted_requests().iter().any(|id| id == TURN) {
            return Err(format!(
                "{:?} reopened without {TURN} among its interrupted turns",
                lane.backend
            ));
        }
        agents.push((agent, events));
    }
    for (lane, (agent, _)) in lanes.lanes.iter().zip(&agents) {
        agent
            .resume_interrupted_turns()
            .await
            .map_err(|error| format!("{:?} resume: {error}", lane.backend))?;
    }
    for (agent, events) in &mut agents {
        agent.requests_settled().await;
        while let Some(event) = events.try_recv() {
            if event
                .model_call_billing()
                .map_err(|error| error.to_string())?
                .is_some()
                && event
                    .model_call_timing()
                    .map_err(|error| error.to_string())?
                    .is_some_and(|timing| timing.replayed)
            {
                return Err("call_billing_replayed: recovered model call charged again".to_owned());
            }
        }
    }
    for lane in &lanes.lanes {
        let held = closed(&facts, lane.session).await?;
        if (held.0, held.1) != (1, 1) {
            return Err(format!(
                "{:?}'s gate log holds {TURN}'s prompt {} times and its finish {} times, not once each",
                lane.backend, held.0, held.1
            ));
        }
        if lanes.mode != Mode::Direct && held.2 != 1 {
            return Err(format!(
                "{:?}'s gate log holds {} effect results for the interrupted call, not 1",
                lane.backend, held.2
            ));
        }
    }
    drop(agents);
    drop(runtime.shutdown().await);
    if lanes.mode == Mode::Direct {
        return replayed_steers(lanes, gates).await;
    }
    Ok(())
}

async fn replayed_steers(
    lanes: &Lanes,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
) -> Result<(), String> {
    use nanocode_durability_core::FactLogs;
    let mut wrong = Vec::new();
    for lane in &lanes.lanes {
        let extract: Arc<dyn nanocode_gates::Extract> = match lane.backend {
            Backend::Claude => Arc::new(nanocode::gates::ClaudeExtract::new(vec![TOOL.to_owned()])),
            Backend::Codex => Arc::new(nanocode::gates::CodexExtract::new(
                false,
                vec![TOOL.to_owned()],
            )),
            Backend::Gemini => continue,
        };
        let (state, logs) = nanocode::gates::gate_sessions(
            Arc::clone(gates) as nanocode_gates::SharedGates,
            extract,
        );
        let store =
            nanocode::session_store(state).map_err(|error| format!("session store: {error}"))?;
        let stored = store
            .load(lane.session)
            .await
            .and_then(nanocode::durability::StoredSession::into_transcript)
            .map_err(|error| format!("{:?} stored transcript: {error}", lane.backend))?;
        let mut history = logs
            .facts()
            .history(lane.session.to_owned())
            .await
            .map_err(|error| format!("{:?} gate history: {error}", lane.backend))?
            .ok_or_else(|| format!("{:?} missing gate history", lane.backend))?;
        let legacy = serde_json::from_value(history["transcript"].take())
            .map_err(|error| format!("{:?} gate transcript: {error}", lane.backend))?;
        let steer = lane.steer();
        for (kind, items) in [("stored", stored), ("JSON", legacy)] {
            if let Err(error) = replayed_steer(&items, &steer) {
                wrong.push(format!("{:?} {kind}: {error}", lane.backend));
            }
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("; "))
    }
}

fn replayed_steer(
    items: &[nanocode::durability::TranscriptItem],
    steer: &str,
) -> Result<(), String> {
    use nanocode::durability::TranscriptItem;
    let mut placed = Vec::new();
    let mut result = None;
    for (at, item) in items.iter().enumerate() {
        match item {
            TranscriptItem::ToolResult { output, .. } if output.contains(MARKER) => {
                result = Some(at);
            }
            TranscriptItem::User(text) if text.contains(steer) => placed.push(at),
            _ => {}
        }
    }
    match (placed.as_slice(), result) {
        ([at], Some(result)) if result < *at => Ok(()),
        _ => Err(format!(
            "stored transcript shows the steer at {placed:?}, expected once after tool result at {result:?}"
        )),
    }
}

fn innermost<'a>(raw: &'a RawValue, marker: &str) -> Option<&'a str> {
    let text = raw.get();
    if !text.contains(marker) {
        return None;
    }
    if let Ok(items) = serde_json::from_str::<Vec<&'a RawValue>>(text) {
        return items.into_iter().find_map(|item| innermost(item, marker));
    }
    let fields: HashMap<String, &'a RawValue> = serde_json::from_str(text).ok()?;
    fields
        .values()
        .find_map(|field| innermost(field, marker))
        .or_else(|| {
            RESULT_KEYS
                .iter()
                .any(|key| fields.contains_key(*key))
                .then_some(text)
        })
}

fn fragment(body: &str) -> Option<&str> {
    innermost(serde_json::from_str(body).ok()?, MARKER)
}

fn cell_result(value: &Value, backend: Backend) -> Option<String> {
    match value {
        Value::Array(items) => items.iter().find_map(|item| cell_result(item, backend)),
        Value::Object(map) => {
            let matched = match backend {
                Backend::Claude => {
                    map.get("type").and_then(Value::as_str) == Some("tool_result")
                        && map.get("tool_use_id").and_then(Value::as_str) == Some("toolu_probe1")
                }
                Backend::Codex => {
                    map.get("type").and_then(Value::as_str) == Some("function_call_output")
                        && map.get("call_id").and_then(Value::as_str) == Some("call_probe1")
                }
                Backend::Gemini => {
                    map.get("functionResponse")
                        .and_then(|resp| resp.get("name"))
                        .and_then(Value::as_str)
                        == Some(EXEC)
                }
            };
            if matched {
                return Some(value.to_string());
            }
            map.values().find_map(|field| cell_result(field, backend))
        }
        _ => None,
    }
}

fn judged_cell(lane: &Lane, resumed_from: usize) -> Result<(), String> {
    let backend = lane.backend;
    let bodies = lane.bodies.get();
    let after = bodies
        .get(resumed_from)
        .ok_or_else(|| format!("{backend:?} sent no request after the resume"))?;
    let parsed: Value = serde_json::from_str(after)
        .map_err(|error| format!("{backend:?}'s request after the resume is not JSON: {error}"))?;
    let Some(result) = cell_result(&parsed, backend) else {
        return Err(format!(
            "{backend:?}'s request after the resume holds no {EXEC} result for the interrupted call"
        ));
    };
    if !result.contains(GATE_UNKNOWN) || result.contains(PYTHON_NOT_RUN) {
        return Err(format!(
            "{backend:?}'s {EXEC} result after the resume did not surface host-crash unknown outcome directly: {result}"
        ));
    }
    Ok(())
}

fn until_tomorrow() -> Duration {
    let now = nanocode_platform::system_time();
    let since = now
        .duration_since(nanocode_platform::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs());
    let local = i64::try_from(since).unwrap_or(i64::MAX)
        + i64::from(nanocode_platform::utc_offset_seconds(now));
    Duration::from_secs(86_400 - local.rem_euclid(86_400).unsigned_abs())
}

fn kept_system(lane: &Lane, resumed_from: usize) -> Result<(), String> {
    let bodies = lane.bodies.get();
    let system = |at: usize| {
        let body = bodies
            .get(at)
            .ok_or("Claude sent no request on one side of the resume")?;
        serde_json::from_str::<Value>(body)
            .map(|mut body| {
                if let Some(blocks) = body["system"].as_array_mut() {
                    for block in blocks {
                        if let Some(obj) = block.as_object_mut() {
                            obj.remove("cache_control");
                        }
                    }
                }
                body["system"].to_string()
            })
            .map_err(|error| format!("a Claude request body is not JSON: {error}"))
    };
    let before = system(
        resumed_from
            .checked_sub(1)
            .ok_or("Claude sent no request before the kill")?,
    )?;
    let after = system(resumed_from)?;
    if !before.contains(SYSTEM_DATE) {
        return Err(format!("Claude's system prompt shows no date: {before}"));
    }
    if before != after {
        return Err(format!(
            "Claude reopened past midnight sent a different system prompt than before the kill: {before} then {after}"
        ));
    }
    Ok(())
}

fn judged(lane: &Lane, resumed_from: usize) -> Result<(), String> {
    let backend = lane.backend;
    let bodies = lane.bodies.get();
    let before = (*lane.hung_at.get())
        .and_then(|at| bodies.get(at))
        .ok_or_else(|| format!("{backend:?} never sent its tool result before the kill"))?;
    let after = bodies
        .get(resumed_from)
        .ok_or_else(|| format!("{backend:?} sent no request after the resume"))?;
    let held = fragment(before)
        .ok_or_else(|| format!("{backend:?}'s request before the kill holds no {TOOL} result"))?;
    let Some(replayed) = fragment(after) else {
        return Err(format!(
            "{backend:?}'s request after the resume lost the {TOOL} result {held}"
        ));
    };
    if replayed != held {
        return Err(format!(
            "{backend:?}'s {TOOL} result changed across the resume: {held} then {replayed}"
        ));
    }
    let steer = lane.steer();
    let steered = (
        before.matches(&steer).count(),
        after.matches(&steer).count(),
    );
    if steered.0 == 0 || steered.0 != steered.1 {
        return Err(format!(
            "{backend:?} held the mid-turn steer {} times before the kill and {} times after the resume",
            steered.0, steered.1
        ));
    }
    Ok(())
}

fn judged_open_round(lane: &Lane, resumed_from: usize) -> Result<(), String> {
    let backend = lane.backend;
    let bodies = lane.bodies.get();
    let after = bodies
        .get(resumed_from)
        .ok_or_else(|| format!("{backend:?} sent no request after the resume"))?;
    if fragment(after).is_none() {
        return Err(format!(
            "{backend:?}'s request after the resume did not replay its open round and run {TOOL}"
        ));
    }
    Ok(())
}

pub fn check(seed: u64) -> Result<u64, String> {
    Ok(run(seed, Mode::Direct)? + run(seed, Mode::Cell)? + run(seed, Mode::OpenRound)?)
}

fn run(seed: u64, mode: Mode) -> Result<u64, String> {
    let clock = &Clock::new();
    crate::host::enter(seed, clock);
    let mut rng = Rng::derive(seed, "gate_tools");
    if mode == Mode::Cell {
        clock.skip(until_tomorrow().saturating_sub(CRASH_AFTER + KILL_MARGIN));
    }
    let effect = match (mode, rng.pick(2)) {
        (Mode::Cell, _) => EffectClass::External,
        (Mode::OpenRound, _) => EffectClass::None,
        (Mode::Direct, 0) => EffectClass::External,
        (Mode::Direct, _) => EffectClass::mcp(true, false),
    };
    let lane_specs = match mode {
        Mode::Direct => LANES,
        Mode::Cell => CODE_LANES,
        Mode::OpenRound => OPEN_ROUND_LANES,
    };
    let lanes = Arc::new(Lanes {
        lanes: lane_specs
            .iter()
            .map(|(backend, session)| {
                Arc::new(Lane {
                    backend: *backend,
                    session,
                    mode,
                    bodies: Atom::default(),
                    hung_at: Atom::new(None),
                    issued: AtomicU64::new(0),
                    hang: AtomicBool::new(true),
                })
            })
            .collect(),
        mode,
        effect,
        runs: AtomicU64::new(0),
        entered: AtomicU64::new(0),
        released: AtomicBool::new(false),
    });
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let label = match mode {
        Mode::Cell => format!("gate_cells {effect:?}"),
        Mode::OpenRound => format!("gate_open_round {effect:?}"),
        Mode::Direct => format!("gate_tools {effect:?}"),
    };
    match epoch(
        seed,
        clock,
        &format!("{label} killed"),
        killed(&lanes, &gates),
    ) {
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (Ended::Finished, _) => {
            return Err(format!("{label}: the killed runtime finished its turns"));
        }
        (Ended::Crashed | Ended::Stuck, _) => {}
    }
    if let Some(lane) = lanes
        .lanes
        .iter()
        .find(|lane| mode == Mode::Direct && lane.hung_at.get().is_none())
    {
        return Err(format!(
            "{label}: {:?} never sent its tool result before the kill",
            lane.backend
        ));
    }
    if mode == Mode::OpenRound {
        lanes.released.store(true, Ordering::Release);
    }
    let resumed_from: Vec<usize> = lanes
        .lanes
        .iter()
        .map(|lane| {
            lane.hang.store(false, Ordering::Release);
            lane.bodies.read(Vec::len)
        })
        .collect();
    if mode == Mode::Cell {
        clock.skip(until_tomorrow());
    }
    let resumed = epoch(
        seed,
        clock,
        &format!("{label} resumed"),
        resumed(&lanes, &gates),
    );
    let runs = lanes.runs.load(Ordering::Acquire);
    let expected_runs = match mode {
        Mode::OpenRound => (LANES.len() * 2) as u64,
        Mode::Direct | Mode::Cell => LANES.len() as u64,
    };
    if runs != expected_runs {
        return Err(format!(
            "{label}: {TOOL} ran {runs} times for {} sessions, expected {expected_runs}",
            LANES.len()
        ));
    }
    match resumed {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => return Err(format!("{label}: the resumed runtime ended {ended:?}")),
    }
    for (lane, from) in lanes.lanes.iter().zip(resumed_from) {
        match mode {
            Mode::Cell if lane.backend == Backend::Claude => {
                judged_cell(lane, from).and_then(|()| kept_system(lane, from))
            }
            Mode::Cell => judged_cell(lane, from),
            Mode::OpenRound => judged_open_round(lane, from),
            Mode::Direct => judged(lane, from),
        }
        .map_err(|error| format!("{label}: {error}"))?;
    }
    Ok(lanes
        .lanes
        .iter()
        .map(|lane| lane.bodies.read(Vec::len) as u64)
        .sum())
}
