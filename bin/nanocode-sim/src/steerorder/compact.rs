use super::{Arc, BASE_URL, Clock, Duration, Ended, POLL, SimSql, TOOL, epoch, event_stream};
use nanocode::{
    ClaudeClient, HarnessFamily, ModelSelection, Nanocode, PromptRequest, Tools,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_http::types::StatusCode;
use nanocode_sync::Atom;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000057ee16";
const MODEL: &str = "sim-custom";
const REQUEST: &str = "turn-compact-steer";
const PROMPT: &str = "Read the ledger";
const STEER: &str = "Check the totals";
const SUMMARY: &str = "Ledger summary";
const DONE: &str = "Done";
const COMPACT: &str = "Your task is to create a detailed summary of the conversation so far";
const CONTEXT_TOKENS: u64 = 200_000;
const COMPACT_WINDOW: u64 = 60_000;
const FIRST_INPUT_TOKENS: u64 = 50_000;
const MAX_OUTPUT_TOKENS: u32 = 4096;

#[derive(Default)]
struct Wire {
    bodies: Atom<Vec<String>>,
    summaries: AtomicU64,
    tools: AtomicU64,
    accepted: AtomicBool,
}

struct Transport(Arc<Wire>);

impl HttpTransport for Transport {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let compact = request.body.contains(COMPACT);
            let number = self.0.bodies.update(|bodies| {
                bodies.push(request.body.clone());
                bodies.len()
            });
            if compact && self.0.summaries.fetch_add(1, Ordering::AcqRel) == 0 {
                std::future::pending::<()>().await;
            }
            let id = format!("compact_steer_{number}");
            let sse = if number == 1 {
                crate::server::events_after(
                    MODEL,
                    &id,
                    (
                        &json!({"type":"tool_use","id":"toolu_ledger","name":TOOL,"input":{}}),
                        Some(json!({"type":"input_json_delta","partial_json":"{}"})),
                    ),
                    "tool_use",
                    FIRST_INPUT_TOKENS,
                )
            } else {
                let text = if compact {
                    format!("<summary>{SUMMARY}</summary>")
                } else {
                    DONE.into()
                };
                crate::server::events(
                    MODEL,
                    &id,
                    &json!({"type":"text","text":""}),
                    Some(json!({"type":"text_delta","text":text})),
                    "end_turn",
                )
            };
            Ok(HttpResponse::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct Read(Arc<Wire>);

impl nanocode::FunctionHandler for Read {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async {
            self.0.tools.fetch_add(1, Ordering::AcqRel);
            Ok(json!("Ledger rows"))
        })
    }
}

fn runtime(wire: &Arc<Wire>, kv: &SimSql) -> Result<Nanocode, String> {
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Read the ledger rows",
            json!({"type":"object","properties":{}}),
            Arc::new(Read(Arc::clone(wire))),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(Transport(Arc::clone(wire)));
    let store = nanocode::session_store(kv.store()).map_err(|error| format!("store: {error}"))?;
    let harness = nanocode::ClaudeHarness::new(client)
        .direct_tools_for(|_| true)
        .configure(|builder| {
            Ok(builder
                .auto_compact_window_tokens(COMPACT_WINDOW)
                .context_window_tokens(CONTEXT_TOKENS)
                .max_tokens(MAX_OUTPUT_TOKENS)
                .steer_preempts_model(false))
        });
    Nanocode::builder()
        .tools(tools)
        .runner_management(false)
        .durability(store)
        .claude(harness)
        .build()
        .map_err(|error| format!("runtime: {error}"))
}

async fn interrupted(wire: &Arc<Wire>, kv: &SimSql) -> Result<(), String> {
    let runtime = runtime(wire, kv)?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .harness_model(ModelSelection::new(HarnessFamily::Claude, MODEL))
        .build()
        .await
        .map_err(|error| format!("spawn: {error}"))?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id(REQUEST))
        .await
        .map_err(|error| format!("prompt: {error}"))?;
    while wire.summaries.load(Ordering::Acquire) == 0 {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_id("late-ledger-steer".to_owned(), Prompt::new(STEER))
        .await
        .map_err(|error| format!("steer: {error}"))?;
    wire.accepted.store(true, Ordering::Release);
    nanocode_platform::sleep(crate::steercarry::CRASH_AFTER + POLL).await;
    Err("compaction crash never happened".into())
}

async fn resumed(wire: &Arc<Wire>, kv: &SimSql) -> Result<String, String> {
    let runtime = runtime(wire, kv)?;
    let (agent, _events) = runtime
        .open_session(SESSION)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    let result = agent
        .prompt(PromptRequest::new(PROMPT).request_id(REQUEST))
        .await
        .map_err(|error| format!("resume: {error}"))?
        .result()
        .await
        .map_err(|error| format!("resumed turn: {error}"))?;
    Ok(result.final_message)
}

pub(crate) fn check(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let wire = Arc::new(Wire::default());
    let kv = SimSql::open(seed, clock);
    let crash = epoch(
        seed,
        clock,
        "steer during compaction",
        interrupted(&wire, &kv),
    );
    if crash != (Ended::Crashed, None) || !wire.accepted.load(Ordering::Acquire) {
        return Err(format!(
            "expected a crash after accepting the steer, got {crash:?}"
        ));
    }
    match epoch(
        seed,
        clock,
        "resume compaction with steer",
        resumed(&wire, &kv),
    ) {
        (Ended::Finished, Some(Ok(answer))) if answer == DONE => {}
        (_, Some(Err(error))) => return Err(error),
        other => {
            return Err(format!(
                "expected the resumed turn to finish, got {other:?}"
            ));
        }
    }
    if wire.summaries.load(Ordering::Acquire) != 2 || wire.tools.load(Ordering::Acquire) != 1 {
        return Err("expected to retry the summary but not the tool".to_owned());
    }
    let bodies = wire.bodies.get();
    let [_, summary, retried, model] = bodies.as_slice() else {
        return Err("expected one tool round, two summaries and one resumed model request".into());
    };
    if summary != retried {
        return Err("the retried compaction request changed".to_owned());
    }
    if !model.contains(SUMMARY) || model.matches(STEER).count() != 1 {
        return Err(
            "resumed model request lacks the summary or exactly one copy of the steer".into(),
        );
    }
    Ok(4)
}
