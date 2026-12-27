use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, NanocodeError, PromptRequest, Tools,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_gatelog::{Content, Entry, GateStore, Kind, Outcome, Resume, Session, Status};
use nanocode_sync::{Atom, Signal};
use nanocode_tool_host::effects::EffectClass;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::Rng,
    steercarry::{epoch, event_stream},
};

const TOOL_HOLD: &str = "mcp__ledger__hold";
const TOOL_QUICK: &str = "mcp__ledger__quick";
const AFTER_OUTPUT: &str = "AFTEROK";
const QUICK_OUTPUT: &str = "QUICKOK";
const DONE: &str = "done";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const POLL: Duration = Duration::from_millis(5);
const CANCELLED_TEXT: &str = "Tool execution interrupted; outcome unknown.";
const HOST_CRASH_TEXT: &str = "host crash";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
}

struct Lane {
    backend: Backend,
    session: &'static str,
    two_calls: bool,
    second_turn: AtomicBool,
    bodies: Atom<Vec<String>>,
    issued: AtomicU64,
    hold_runs: AtomicU64,
    quick_runs: AtomicU64,
    entered: Signal,
}

impl Lane {
    fn new(backend: Backend, session: &'static str, two_calls: bool) -> Arc<Self> {
        Arc::new(Self {
            backend,
            session,
            two_calls,
            second_turn: AtomicBool::new(false),
            bodies: Atom::default(),
            issued: AtomicU64::new(0),
            hold_runs: AtomicU64::new(0),
            quick_runs: AtomicU64::new(0),
            entered: Signal::new(),
        })
    }

    fn record(&self, body: &[u8]) -> (bool, bool, u64) {
        let body = String::from_utf8_lossy(body).into_owned();
        let has_quick = body.contains(QUICK_OUTPUT);
        self.bodies.update(|bodies| bodies.push(body.clone()));
        let second = self.second_turn.load(Ordering::Acquire);
        let call = self.issued.fetch_add(1, Ordering::AcqRel) + 1;
        (second, has_quick, call)
    }
}

struct HoldTool(Arc<Lane>);

impl nanocode::FunctionHandler for HoldTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.hold_runs.fetch_add(1, Ordering::AcqRel);
            self.0.entered.fire();
            loop {
                nanocode_platform::sleep(POLL).await;
            }
        })
    }
}

struct QuickTool(Arc<Lane>);

impl nanocode::FunctionHandler for QuickTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.quick_runs.fetch_add(1, Ordering::AcqRel);
            let output = input
                .get("tag")
                .and_then(Value::as_str)
                .unwrap_or(QUICK_OUTPUT);
            Ok(Value::String(output.to_owned()))
        })
    }
}

struct ExternalTools;

impl nanocode_gates::Tools for ExternalTools {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }
}

fn claude_two_tool_sse(
    model: &str,
    id: &str,
    first: &str,
    second: &str,
    first_input: &str,
) -> String {
    let list = [
        (
            "message_start",
            json!({"type":"message_start","message":{"id":format!("msg_{id}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}),
        ),
        (
            "content_block_start",
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":first,"name":TOOL_HOLD,"input":{}}}),
        ),
        (
            "content_block_delta",
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":first_input}}),
        ),
        (
            "content_block_stop",
            json!({"type":"content_block_stop","index":0}),
        ),
        (
            "content_block_start",
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":second,"name":TOOL_QUICK,"input":{}}}),
        ),
        (
            "content_block_delta",
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":json!({"tag": AFTER_OUTPUT}).to_string()}}),
        ),
        (
            "content_block_stop",
            json!({"type":"content_block_stop","index":1}),
        ),
        (
            "message_delta",
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":1}}),
        ),
        ("message_stop", json!({"type":"message_stop"})),
    ];
    list.into_iter()
        .map(|(name, event)| format!("event: {name}\ndata: {event}\n\n"))
        .collect()
}

struct ClaudeWire(Arc<Lane>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let (second, has_quick, number) = self.0.record(request.body.as_bytes());
            drop(request);
            let sse = if !second {
                if self.0.two_calls {
                    claude_two_tool_sse(
                        CLAUDE_MODEL,
                        &format!("gc{number}"),
                        &format!("toolu_hold_{number}"),
                        &format!("toolu_after_{number}"),
                        "{}",
                    )
                } else {
                    crate::server::events(
                        CLAUDE_MODEL,
                        &format!("gc{number}"),
                        &json!({"type": "tool_use", "id": format!("toolu_hold_{number}"), "name": TOOL_HOLD, "input": {}}),
                        Some(json!({"type": "input_json_delta", "partial_json": "{}"})),
                        "tool_use",
                    )
                }
            } else if number == 2 {
                claude_two_tool_sse(
                    CLAUDE_MODEL,
                    &format!("gc{number}"),
                    "toolu_invalid",
                    "toolu_valid",
                    "[]",
                )
            } else if !has_quick {
                crate::server::events(
                    CLAUDE_MODEL,
                    &format!("gc{number}"),
                    &json!({"type": "tool_use", "id": format!("toolu_quick_{number}"), "name": TOOL_QUICK, "input": {}}),
                    Some(json!({"type": "input_json_delta", "partial_json": "{}"})),
                    "tool_use",
                )
            } else {
                crate::server::events(
                    CLAUDE_MODEL,
                    &format!("gc{number}"),
                    &json!({"type": "text", "text": ""}),
                    Some(json!({"type": "text_delta", "text": DONE})),
                    "end_turn",
                )
            };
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
            let (second, has_quick, number) = self.0.record(&body);
            let id = format!("resp_gc{number}");
            let items: Vec<Value> = if !second {
                let mut items = vec![json!({
                    "type": "function_call",
                    "id": format!("fc_hold_{number}"),
                    "call_id": format!("call_hold_{number}"),
                    "name": TOOL_HOLD,
                    "arguments": "{}",
                })];
                if self.0.two_calls {
                    items.push(json!({
                        "type": "function_call",
                        "id": format!("fc_after_{number}"),
                        "call_id": format!("call_after_{number}"),
                        "name": TOOL_QUICK,
                        "arguments": json!({"tag": AFTER_OUTPUT}).to_string(),
                    }));
                }
                items
            } else if !has_quick {
                vec![json!({
                    "type": "function_call",
                    "id": format!("fc_quick_{number}"),
                    "call_id": format!("call_quick_{number}"),
                    "name": TOOL_QUICK,
                    "arguments": json!({"tag": QUICK_OUTPUT}).to_string(),
                })]
            } else {
                vec![json!({
                    "type": "message",
                    "id": format!("msg_gc{number}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": DONE}],
                })]
            };
            let mut events = Vec::with_capacity(items.len() + 2);
            events.push(json!({"type": "response.created", "response": {"id": id}}));
            for (index, item) in items.into_iter().enumerate() {
                events.push(json!({
                    "type": "response.output_item.done",
                    "output_index": index,
                    "item": item,
                }));
            }
            events.push(json!({
                "type": "response.completed",
                "response": {
                    "id": id,
                    "status": "completed",
                    "output": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
                }
            }));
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

fn facts(
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    tools: Vec<String>,
) -> Arc<nanocode_gates::GateFacts> {
    Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
        store: Arc::clone(gates) as nanocode_gates::SharedGates,
        policy: nanocode_gates::Policy {
            codec: nanocode_gatelog::Codec::Plain,
            at_risk: nanocode_gatelog::AtRisk { max: None },
            seen: nanocode_gates::Window::Turns(2),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(tools)),
        tools: Arc::new(ExternalTools),
        workspace: None,
    }))
}

fn tools(lane: &Arc<Lane>) -> Result<Tools, nanocode_tool_host::ToolsBuildError> {
    Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL_HOLD,
            "Wait until cancelled",
            json!({"type": "object", "properties": {}}),
            Arc::new(HoldTool(Arc::clone(lane))),
        ))
        .tool(nanocode::FunctionTool::new(
            TOOL_QUICK,
            "Return immediately",
            json!({"type": "object", "properties": {"tag": {"type": "string"}}}),
            Arc::new(QuickTool(Arc::clone(lane))),
        ))
        .build()
}

fn claude_client(lane: &Arc<Lane>) -> Result<ClaudeClient, String> {
    ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map(|client| client.with_transport(ClaudeWire(Arc::clone(lane))))
    .map_err(|error| format!("claude client: {error}"))
}

fn runtime(
    lane: &Arc<Lane>,
    gates: &Arc<nanocode_gatelog::MemoryGates>,
) -> Result<Nanocode, String> {
    let claude = claude_client(lane)?;
    let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(CodexWire(Arc::clone(lane)))
        .model(nanocode::codex::Model::Luna)
        .store(false)
        .build()
        .map_err(|error| format!("openai client: {error}"))?;
    let held = Arc::clone(lane);
    Nanocode::builder(crate::context())
        .runner_management(false)
        .tools_factory(move |_| tools(&held))
        .gates(facts(gates, Vec::new()))
        .claude(nanocode::ClaudeHarness::new(claude).direct_tools_for(|_| true))
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true))
        .build()
        .map_err(|error| format!("runtime build: {error}"))
}

async fn spawn(runtime: &Nanocode, lane: &Lane) -> Result<nanocode::Agent, String> {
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
    };
    let (agent, events) = opened.map_err(|error| format!("{:?} spawn: {error}", lane.backend))?;
    drop(events);
    Ok(agent)
}

async fn verify_cancelled_gate(
    gates: &Arc<nanocode_gatelog::MemoryGates>,
    session: &str,
    label: &str,
    check_backend_text: bool,
) -> Result<(), String> {
    let session = Session::new(session);
    let mut resume = Resume::new(session.key());
    let head = gates
        .live(&session, &mut resume)
        .await
        .map_err(|error| format!("{label}: gate log unreadable: {error}"))?;
    let live = resume
        .finish(head)
        .map_err(|error| format!("{label}: gate log decode: {error}"))?;
    if !live.open_calls().is_empty() {
        return Err(format!(
            "{label}: cancelled turn left open calls in gate log: {:?}",
            live.open_calls()
        ));
    }
    if live.gates().last().map(|gate| gate.kind) != Some(Kind::Reply) {
        return Err(format!(
            "{label}: cancelled turn did not close with a Reply gate: {:?}",
            live.gates().last().map(|gate| gate.kind)
        ));
    }
    let has_close = live
        .entries()
        .iter()
        .any(|entry| matches!(entry.entry, Entry::Close(Outcome::Cancelled)));
    if !has_close {
        return Err(format!("{label}: missing Close(Cancelled) entry in gate log"));
    }
    let mut unknown_results = 0_u64;
    let mut saw_cancelled_text = false;
    for entry in live.entries() {
        if let Entry::Result {
            status: Status::Unknown,
            content,
            ..
        } = &entry.entry
        {
            unknown_results += 1;
            if let Content::Inline(bytes) = content {
                let text = String::from_utf8_lossy(bytes);
                if check_backend_text && text.contains(HOST_CRASH_TEXT) {
                    return Err(format!(
                        "{label}: cancelled call fell back to host-crash result instead of backend cancel settlement"
                    ));
                }
                if text.contains(CANCELLED_TEXT) {
                    saw_cancelled_text = true;
                }
            }
        }
    }
    if unknown_results == 0 {
        return Err(format!(
            "{label}: cancelled turn recorded no Status::Unknown result in gate log"
        ));
    }
    if check_backend_text && !saw_cancelled_text {
        return Err(format!(
            "{label}: cancelled call result did not carry unknown-outcome text"
        ));
    }
    Ok(())
}

async fn cancel_hold(
    agent: &nanocode::Agent,
    lane: &Lane,
    label: &str,
    cancel_delay_ms: u64,
) -> Result<(), String> {
    let turn1 = agent
        .prompt(PromptRequest::new("first turn: run hold tool"))
        .await
        .map_err(|error| format!("{label}: prompt 1: {error}"))?;
    let control = turn1.control();
    let result_fut = turn1.result();
    let cancel_fut = async {
        lane.entered.wait().await;
        if cancel_delay_ms > 0 {
            nanocode_platform::sleep(Duration::from_millis(cancel_delay_ms)).await;
        }
        control.cancel().await
    };
    let (first_res, cancel_res) = nanocode_sync::join!(result_fut, cancel_fut);
    cancel_res.map_err(|error| format!("{label}: cancel: {error}"))?;
    match first_res {
        Err(NanocodeError::TurnCancelled) => {}
        Err(error) => {
            return Err(format!(
                "{label}: cancelled turn returned {error:?}, expected TurnCancelled"
            ));
        }
        Ok(done) => {
            return Err(format!(
                "{label}: cancelled turn unexpectedly completed: {:?}",
                done.final_message
            ));
        }
    }

    if lane.hold_runs.load(Ordering::Acquire) != 1 {
        return Err(format!(
            "{label}: hold tool ran {} times before turn 2, expected 1",
            lane.hold_runs.load(Ordering::Acquire)
        ));
    }

    Ok(())
}

async fn native_claude() -> Result<u64, String> {
    use nanocode::{Claude, DurableAgentExt, claude::ToolDefinition, durability::DurableSession};

    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let lane = Lane::new(
        Backend::Claude,
        "0190f5a2-7c1e-7000-8000-000000159705",
        false,
    );
    let facts = facts(&gates, vec![TOOL_HOLD.into()]);
    let store = nanocode_gates::GateStateStore::new(Arc::clone(&facts));
    let state = DurableSession::open(store, lane.session)
        .await
        .map_err(|error| format!("native Claude session: {error}"))?;
    let held = Arc::clone(&lane);
    let tool = ToolDefinition {
        name: TOOL_HOLD.into(),
        description: "Wait until cancelled".into(),
        input_schema: json!({"type": "object", "properties": {}}).into(),
        strict: None,
        defer_loading: false,
        cache_control: None,
    };
    let (agent, _) = Claude::builder(claude_client(&lane)?, CLAUDE_MODEL, crate::context())
        .session_id(lane.session)
        .tool(tool, move |_| {
            held.hold_runs.fetch_add(1, Ordering::AcqRel);
            held.entered.fire();
            std::future::pending()
        })
        .durability(state)
        .await
        .map_err(|error| format!("native Claude durability: {error}"))?
        .build()
        .map_err(|error| format!("native Claude build: {error}"))?;
    let turns = nanocode_agent::GateTurns::open(facts.log(lane.session), lane.session)
        .await
        .map_err(|error| format!("native Claude turn log: {error}"))?;
    let agent = agent.with_durable_turns(Arc::new(turns));
    cancel_hold(&agent, &lane, "native Claude", 0).await?;
    agent.flush().await.map_err(|error| error.to_string())?;
    verify_cancelled_gate(&gates, lane.session, "native Claude", true).await?;
    agent.shutdown().await.map_err(|error| error.to_string())?;
    Ok(lane.issued.load(Ordering::Acquire))
}

async fn run_case(
    backend: Backend,
    session: &'static str,
    reopen: bool,
    two_calls: bool,
    cancel_delay_ms: u64,
) -> Result<u64, String> {
    let label = format!("{backend:?} reopen={reopen} two_calls={two_calls}");
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let lane = Lane::new(backend, session, two_calls);
    let rt = runtime(&lane, &gates)?;
    let agent = spawn(&rt, &lane).await?;
    cancel_hold(&agent, &lane, &label, cancel_delay_ms).await?;
    verify_cancelled_gate(&gates, session, &label, !two_calls).await?;

    let quick_after_turn1 = lane.quick_runs.load(Ordering::Acquire);
    lane.second_turn.store(true, Ordering::Release);
    let bodies_before_turn2 = lane.bodies.read(Vec::len);

    let (rt, agent) = if reopen {
        agent
            .shutdown()
            .await
            .map_err(|error| format!("{label}: shutdown: {error}"))?;
        drop(rt);
        let rt = runtime(&lane, &gates)?;
        let (agent, events) = rt
            .open_session(session)
            .await
            .map_err(|error| format!("{label}: open_session: {error}"))?;
        drop(events);
        let pending = rt
            .pending_turns(session)
            .await
            .map_err(|error| format!("{label}: pending_turns: {error}"))?;
        if !pending.is_empty() {
            return Err(format!(
                "{label}: reopened session still has pending turns: {pending:?}"
            ));
        }
        if lane.hold_runs.load(Ordering::Acquire) != 1 {
            return Err(format!(
                "{label}: reopen replayed cancelled tool ({} runs)",
                lane.hold_runs.load(Ordering::Acquire)
            ));
        }
        (rt, agent)
    } else {
        (rt, agent)
    };

    let turn2 = agent
        .prompt(PromptRequest::new("second turn: run quick tool"))
        .await
        .map_err(|error| format!("{label}: prompt 2: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{label}: turn 2 result: {error}"))?;
    if turn2.final_message != DONE {
        return Err(format!(
            "{label}: turn 2 ended with {:?}, expected {DONE:?}",
            turn2.final_message
        ));
    }

    let second_request = lane
        .bodies
        .read(|bodies| bodies.get(bodies_before_turn2).cloned())
        .ok_or_else(|| format!("{label}: turn 2 made no model request"))?;
    if !second_request.contains("outcome unknown") {
        return Err(format!(
            "{label}: turn 2 model request did not tell model the cancelled call had outcome unknown"
        ));
    }
    if lane.hold_runs.load(Ordering::Acquire) != 1 {
        return Err(format!(
            "{label}: cancelled hold tool was replayed ({} runs)",
            lane.hold_runs.load(Ordering::Acquire)
        ));
    }
    let expected = match backend {
        Backend::Claude => {
            let body = lane
                .bodies
                .read(|bodies| bodies.get(bodies_before_turn2 + 1).cloned())
                .ok_or_else(|| format!("{label}: no model request after mixed tools"))?;
            let request: Value =
                serde_json::from_str(&body).map_err(|error| format!("{label}: {error}"))?;
            let results = request["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|message| message["content"].as_array())
                .flatten()
                .filter(|block| block["type"] == "tool_result");
            for (id, text) in [
                ("toolu_invalid", "InputValidationError"),
                ("toolu_valid", AFTER_OUTPUT),
            ] {
                let mut matching = results.clone().filter(|block| block["tool_use_id"] == id);
                if !matching
                    .next()
                    .is_some_and(|block| block["content"].to_string().contains(text))
                    || matching.next().is_some()
                {
                    return Err(format!("{label}: expected one {text} result for {id}"));
                }
            }
            2
        }
        Backend::Codex => 1,
    };
    if lane.quick_runs.load(Ordering::Acquire) != quick_after_turn1 + expected {
        return Err(format!(
            "{label}: quick tool ran {} times on turn 2, expected {expected}",
            lane.quick_runs.load(Ordering::Acquire) - quick_after_turn1
        ));
    }

    agent
        .shutdown()
        .await
        .map_err(|error| format!("{label}: final shutdown: {error}"))?;
    drop(rt);
    if backend == Backend::Claude {
        let log = facts(&gates, vec![TOOL_HOLD.into(), TOOL_QUICK.into()]).log(session);
        let folded =
            nanocode_durability_core::fold_facts::<nanocode::claude::durability::ClaudeFold>(&*log)
                .await
                .map_err(|error| format!("{label}: reopen after mixed tools: {error}"))?;
        if folded.seq() == 0 {
            return Err(format!("{label}: empty fold after mixed tools"));
        }
    }
    Ok(lane.issued.load(Ordering::Acquire))
}

pub(crate) fn check(seed: u64) -> Result<u64, String> {
    let mut rng = Rng::derive(seed, "gate_cancel");
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let backends = if rng.pick(2) == 0 {
        [Backend::Claude, Backend::Codex]
    } else {
        [Backend::Codex, Backend::Claude]
    };
    let mut total_calls = match epoch(seed, &clock, "native Claude cancellation", native_claude()) {
        (Ended::Finished, Some(result)) => result?,
        (ended, _) => return Err(format!("native Claude cancellation ended {ended:?}")),
    };
    for backend in backends {
        let live_session = match backend {
            Backend::Claude => "0190f5a2-7c1e-7000-8000-000000159701",
            Backend::Codex => "0190f5a2-7c1e-7000-8000-000000159702",
        };
        let reopen_session = match backend {
            Backend::Claude => "0190f5a2-7c1e-7000-8000-000000159703",
            Backend::Codex => "0190f5a2-7c1e-7000-8000-000000159704",
        };
        let delay1 = rng.below(20);
        let delay2 = rng.below(20);
        let two_on_reopen = backend == Backend::Claude || rng.pick(2) == 0;
        for (session, reopen, two_calls, delay) in [
            (live_session, false, false, delay1),
            (reopen_session, true, two_on_reopen, delay2),
        ] {
            match epoch(
                seed,
                &clock,
                &format!("gate_cancel {backend:?} reopen={reopen}"),
                run_case(backend, session, reopen, two_calls, delay),
            ) {
                (Ended::Finished, Some(Ok(calls))) => total_calls += calls,
                (Ended::Finished, Some(Err(error))) => return Err(error),
                (ended, _) => {
                    return Err(format!(
                        "gate_cancel {backend:?} reopen={reopen}: ended {ended:?}"
                    ));
                }
            }
        }
    }
    Ok(total_calls)
}
