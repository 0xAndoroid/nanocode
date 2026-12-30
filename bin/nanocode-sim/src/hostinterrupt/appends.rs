use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, AgentEvents, ClaudeClient, Nanocode, PromptRequest, Tools,
    antigravity::GoogleBuilder as _,
    claude::transport::SenderTransport,
    http::{BoxFuture, Error, Layer, Next, Request, Response, Sender},
    pi::PiBuilder as _,
};
use nanocode_agent_core::events::{AgentEventData, AgentEventKind, RunEvent, RunFailureReason};
use nanocode_gatelog::{Codec, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use super::{
    BASE_URL, CLAUDE_MODEL, GEMINI_MODEL, NoEffects, TOOL,
    unresolved::{Store, failed},
};
use crate::{
    executor::{Clock, Ended},
    rng::Rng,
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057b9";
const FIRST: &str = "mark-first";
const LOST: &str = "mark-lost";
const NEXT: &str = "mark-next";
const LAST: &str = "mark-last";
const CELL: &str = "one = tools.lookup()\ntwo = tools.lookup()\nprint(json.dumps([one, two]))";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backend {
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

#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    backend: Backend,
    cells: bool,
    applied: bool,
    prepares: bool,
    acknowledges: bool,
    retried: bool,
}

pub(super) fn cases(seed: u64) -> Vec<Case> {
    let mut rng = Rng::derive(seed, "host_interrupt appends");
    let mut cases = Vec::new();
    for backend in BACKENDS {
        for cells in [false, true] {
            for applied in [false, true] {
                cases.push(Case {
                    backend,
                    cells,
                    applied,
                    prepares: rng.chance(500_000),
                    acknowledges: rng.chance(500_000),
                    retried: rng.chance(500_000),
                });
            }
        }
    }
    cases
}

struct Wire {
    backend: Backend,
    cells: bool,
    sent: Atom<Vec<String>>,
    lookups: AtomicU64,
}

#[derive(Clone)]
struct Model(Arc<Wire>);

impl Wire {
    fn messages(&self, body: &str) -> Vec<String> {
        let key = match self.backend {
            Backend::Claude | Backend::Pi => "messages",
            Backend::Codex => "input",
            Backend::Gemini => "contents",
        };
        serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|body| {
                let messages = body[key].as_array()?;
                Some(messages.iter().map(Value::to_string).collect())
            })
            .unwrap_or_default()
    }

    fn calls_tool(&self, body: &str) -> bool {
        let messages = self.messages(body);
        let Some(at) = messages.iter().rposition(|message| message.contains(LOST)) else {
            return false;
        };
        let later = |message: &String| [NEXT, LAST].iter().any(|mark| message.contains(mark));
        let answered = |message: &String| {
            [
                "tool_use",
                "function_call",
                "functionCall",
                "answer-",
                "\"model\"",
            ]
            .iter()
            .any(|mark| message.contains(mark))
        };
        !messages[at..].iter().any(later) && !messages[at + 1..].iter().any(answered)
    }

    fn reply(&self, body: String) -> String {
        let tool = self.calls_tool(&body);
        let number = self.sent.update(|sent| {
            sent.push(body.clone());
            sent.len()
        });
        let (name, input) = match self.cells {
            true => (
                "python",
                json!({"description": "Run two lookups", "code": CELL}),
            ),
            false => (TOOL, json!({})),
        };
        let text = format!("answer-{number}.");
        let id = format!("call_{number}");
        let events = match self.backend {
            Backend::Claude | Backend::Pi => {
                let (block, delta, stop) = match tool {
                    true => (
                        json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                        json!({"type": "input_json_delta", "partial_json": input.to_string()}),
                        "tool_use",
                    ),
                    false => (
                        json!({"type": "text", "text": ""}),
                        json!({"type": "text_delta", "text": text}),
                        "end_turn",
                    ),
                };
                vec![
                    json!({"type": "message_start", "message": {"id": format!("msg_{number}"), "role": "assistant", "type": "message", "content": [], "model": CLAUDE_MODEL, "usage": {"input_tokens": 10, "output_tokens": 1}}}),
                    json!({"type": "content_block_start", "index": 0, "content_block": block}),
                    json!({"type": "content_block_delta", "index": 0, "delta": delta}),
                    json!({"type": "content_block_stop", "index": 0}),
                    json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 2}}),
                    json!({"type": "message_stop"}),
                ]
            }
            Backend::Codex => {
                let item = match tool {
                    true => {
                        json!({"type": "function_call", "id": format!("fc_{number}"), "call_id": id, "name": name, "arguments": input.to_string()})
                    }
                    false => {
                        json!({"type": "message", "id": format!("msg_{number}"), "role": "assistant", "content": [{"type": "output_text", "text": text}]})
                    }
                };
                let response = format!("resp_{number}");
                vec![
                    json!({"type": "response.created", "response": {"id": response}}),
                    json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                    json!({"type": "response.completed", "response": {"id": response, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
                ]
            }
            Backend::Gemini => {
                let part = match tool {
                    true => json!({"functionCall": {"id": id, "name": name, "args": input}}),
                    false => json!({"text": text}),
                };
                let chunk = json!({"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}, "modelVersion": GEMINI_MODEL});
                return format!("data: {chunk}\n\n");
            }
        };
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
}

impl Sender for Model {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(10)).await;
            let body = request.body.collect().await?;
            let reply = self.0.reply(String::from_utf8_lossy(&body).into_owned());
            Ok(Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Layer for Model {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: Next<'a>,
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Sender::send(self, request)
    }
}

struct Lookup(Arc<Wire>);

impl nanocode::FunctionHandler for Lookup {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.lookups.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String("found".to_owned()))
        })
    }
}

fn process(store: &Arc<Store>, wire: &Arc<Wire>, case: Case) -> Result<Nanocode, String> {
    let names = vec![if case.cells { "python" } else { TOOL }.to_owned()];
    let extract: Arc<dyn nanocode_gates::Extract> = match case.backend {
        Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(names)),
        Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false, names,
        )),
        Backend::Gemini => Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(names)),
        Backend::Pi => Arc::new(nanocode::pi::PiExtract::new(names)),
    };
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(store) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(8),
            thinking: ThinkingRetention::Session,
        },
        extract,
        tools: Arc::new(NoEffects),
        workspace: None,
    }));
    let mut tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Look the value up",
            json!({"type": "object", "properties": {}}),
            Arc::new(Lookup(Arc::clone(wire))),
        ))
        .effect_gate(Arc::clone(&facts) as Arc<dyn nanocode_tool_host::effects::EffectGate>)
        .build()
        .map_err(failed("tools"))?;
    if case.cells {
        tools = tools.code_mode_host(crate::simpython::SimPythonHost::code_only());
    }
    let mut builder = Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .gates(facts);
    if case.acknowledges {
        builder = builder.acknowledge_started_turns();
    }
    let direct = !case.cells;
    let model = Model(Arc::clone(wire));
    match case.backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(failed("claude client"))?
            .with_transport(SenderTransport(model));
            builder
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(move |_| direct))
                .build()
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(model)
                .model(nanocode::codex::Model::Luna)
                .store(false)
                .build()
                .map_err(failed("openai client"))?;
            builder
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(move |_| direct))
                .build()
        }
        Backend::Gemini => builder
            .google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(move |_| direct)
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: "http://model.sim".into(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".into()),
                        user_agent: "sim".into(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(model))
                    .app_data("/workspace"),
            )
            .build(),
        Backend::Pi => builder
            .pi(nanocode::pi::PiHarness::new()
                .anthropic(nanocode::pi::AnthropicEndpoint {
                    base_url: BASE_URL.into(),
                    api_key: Some("sk-sim".into()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(model)))
            .build(),
    }
    .map_err(failed("runtime build"))
}

async fn spawn(runtime: &Nanocode, backend: Backend) -> Result<Agent, String> {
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
        Backend::Pi => {
            spawn
                .backend::<nanocode::pi::Pi>()
                .model(CLAUDE_MODEL.to_owned())
                .build()
                .await
        }
    };
    let (agent, events) = opened.map_err(failed("spawn"))?;
    drop(events);
    Ok(agent)
}

async fn ask(
    runtime: &Nanocode,
    agent: &Agent,
    case: Case,
    message: &str,
) -> Result<String, String> {
    if case.prepares {
        runtime
            .prepare_serial_turn_with_status(agent, message)
            .await
            .map_err(failed("prepare"))?;
    }
    agent
        .prompt(PromptRequest::new(message).request_id(message))
        .await
        .map_err(failed(message))?
        .result()
        .await
        .map(|result| result.final_message)
        .map_err(failed(message))
}

fn check_codex_failure(
    mut events: AgentEvents,
    lost: &Result<String, String>,
) -> Result<(), String> {
    let reports: Vec<_> = std::iter::from_fn(|| events.try_recv())
        .filter(|event| event.kind == AgentEventKind::RunError || event.kind.is_terminal())
        .map(|event| event.data().map_err(failed("decode run event")))
        .collect::<Result<_, _>>()?;
    match reports.as_slice() {
        [AgentEventData::Run(RunEvent::Completed(_))] => Ok(()),
        [
            AgentEventData::Run(RunEvent::Error(error)),
            AgentEventData::Run(RunEvent::Failed(end)),
        ] if lost.as_ref().err() == Some(&failed(LOST)(&error.message))
            && matches!(
                (end.reason_code, end.metrics.model_calls),
                (RunFailureReason::Backend, 0) | (RunFailureReason::Durability, 1..)
            ) =>
        {
            Ok(())
        }
        _ => Err(format!(
            "expected one run.error matching {lost:?} before run.failed, got {reports:?}"
        )),
    }
}

async fn lose(store: Arc<Store>, wire: Arc<Wire>, case: Case, nth: u64) -> Result<bool, String> {
    let runtime = process(&store, &wire, case)?;
    let agent = spawn(&runtime, case.backend).await?;
    ask(&runtime, &agent, case, FIRST).await?;
    let events = (case.backend == Backend::Codex).then(|| agent.subscribe());
    store.lose(nth, case.applied);
    let lost = ask(&runtime, &agent, case, LOST).await;
    let reached = store.recover();
    if reached {
        if let Some(events) = events {
            check_codex_failure(events, &lost)?;
        }
        if case.retried {
            match ask(&runtime, &agent, case, LOST).await {
                Err(error) if !error.ends_with("already finished") => return Err(error),
                _ => {}
            }
        } else {
            ask(&runtime, &agent, case, NEXT).await?;
        }
        ask(&runtime, &agent, case, LAST).await?;
        let sent = wire
            .sent
            .read(|sent| sent.last().cloned())
            .unwrap_or_default();
        let count = |mark: &str| sent.matches(mark).count();
        let marks = [FIRST, LOST, NEXT, LAST].map(count);
        if marks[0] != 1 || marks[1] > 1 || marks[2] != usize::from(!case.retried) || marks[3] != 1
        {
            return Err(format!(
                "the last request holds the messages {marks:?} times"
            ));
        }
        let lookups = wire.lookups.load(Ordering::Acquire);
        if lookups > if case.cells { 2 } else { 1 } {
            return Err(format!("the tool turn ran {lookups} lookups"));
        }
    } else {
        lost?;
    }
    agent.shutdown().await.map_err(failed("shutdown"))?;
    runtime
        .shutdown()
        .await
        .map_err(failed("runtime shutdown"))?;
    Ok(reached)
}

pub(super) fn simulate_case(seed: u64, case: Case) -> (Vec<String>, u64, u64) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let (mut wrong, mut appends, mut calls) = (Vec::new(), 0, 0);
    for nth in 1.. {
        let wire = Arc::new(Wire {
            backend: case.backend,
            cells: case.cells,
            sent: Atom::new(Vec::new()),
            lookups: AtomicU64::new(0),
        });
        let run = epoch(
            seed,
            &clock,
            &format!("host_interrupt append {nth} {case:?}"),
            lose(Arc::new(Store::default()), Arc::clone(&wire), case, nth),
        );
        calls += wire.sent.read(|sent| sent.len() as u64);
        match run {
            (Ended::Finished, Some(Ok(true))) => appends += 1,
            (Ended::Finished, Some(Ok(false))) => break,
            (Ended::Finished, Some(Err(error))) => {
                appends += 1;
                wrong.push(format!("append {nth}: {error}"));
            }
            (ended, _) => {
                wrong.push(format!("append {nth} ended {ended:?}"));
                break;
            }
        }
    }
    (wrong, appends, calls)
}
