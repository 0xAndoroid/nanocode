use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, PromptRequest, Thinking, Tools,
    claude::{durability::ClaudeExtract, transport::SenderTransport},
    http::{BoxFuture, Error, Request, Response, Sender},
};
use nanocode_gatelog::{AtRisk, Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use serde_json::{Value, json};

use super::{BASE_URL, NoEffects, Reply, TOOL, UNKNOWN_OUTCOME, claude_events};
use crate::{
    executor::{Clock, Ended},
    steercarry::{CRASH_AFTER, epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057a6";
const LOOK_UP: &str = "Look up the original value";
const NEXT: &str = "Answer the new question";
const ANSWER: &str = "New answer";
const CHECK: &str = "Check the session again";
const LAST: &str = "Still open";

#[derive(Default)]
struct Model {
    calls: AtomicU64,
    tools: AtomicU64,
    saw_unknown: AtomicBool,
}

struct Wire(Arc<Model>);

impl Sender for Wire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(10)).await;
            let body = request.body.collect().await?;
            let body = String::from_utf8_lossy(&body);
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let reply = if body.contains(CHECK) {
                Reply::Text(LAST)
            } else if body.contains(NEXT) {
                Reply::Text(ANSWER)
            } else if body.contains(UNKNOWN_OUTCOME) {
                self.0.saw_unknown.store(true, Ordering::Release);
                Reply::Text("The tool outcome is unknown")
            } else if number == 1 {
                Reply::Tool(TOOL, json!({}))
            } else {
                Reply::Text("The interrupted tool result was missing")
            };
            let number = usize::try_from(number).expect("the scenario has a few model calls");
            let events = claude_events(number, &reply);
            Ok(Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(events.into_bytes())
                })),
            ))
        })
    }
}

struct Lookup(Arc<Model>);

impl nanocode::FunctionHandler for Lookup {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.0.tools.fetch_add(1, Ordering::AcqRel) == 0 {
                nanocode_platform::sleep(CRASH_AFTER).await;
            }
            Ok(Value::Null)
        })
    }
}

fn runtime(gates: &Arc<MemoryGates>, model: &Arc<Model>) -> Result<Nanocode, String> {
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk::STANDARD,
            seen: Window::Turns(1),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(ClaudeExtract::new(vec![TOOL.to_owned()])),
        tools: Arc::new(NoEffects),
        workspace: None,
    }));
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Look the value up",
            json!({"type": "object", "properties": {}}),
            Arc::new(Lookup(Arc::clone(model))),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("client: {error}"))?
    .with_transport(SenderTransport(Wire(Arc::clone(model))));
    Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .thinking(Thinking::Low)
        .gates(facts)
        .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
        .build()
        .map_err(|error| format!("runtime: {error}"))
}

async fn prompt(agent: &nanocode::Agent, id: Option<&str>, text: &str) -> Result<String, String> {
    let request = PromptRequest::new(text);
    let request = match id {
        Some(id) => request.request_id(id),
        None => request,
    };
    let turn = agent
        .prompt(request)
        .await
        .map_err(|error| format!("prompt {text}: {error}"))?;
    if id.is_some() {
        agent
            .acknowledge()
            .await
            .map_err(|error| format!("acknowledge {text}: {error}"))?;
    }
    turn.result()
        .await
        .map(|result| result.final_message)
        .map_err(|error| format!("result {text}: {error}"))
}

async fn crash(
    gates: &Arc<MemoryGates>,
    model: &Arc<Model>,
    identified: bool,
) -> Result<String, String> {
    let runtime = runtime(gates, model)?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .backend::<nanocode::Claude>()
        .model(nanocode::ClaudeModel::Haiku55)
        .build()
        .await
        .map_err(|error| format!("spawn: {error}"))?;
    prompt(&agent, identified.then_some("original"), LOOK_UP).await
}

async fn reopened(
    gates: &Arc<MemoryGates>,
    model: &Arc<Model>,
    id: Option<&str>,
    text: &str,
) -> Result<String, String> {
    let runtime = runtime(gates, model)?;
    let (agent, _events) = runtime
        .open_session(SESSION)
        .await
        .map_err(|error| format!("open before {text}: {error}"))?;
    if text == CHECK && !agent.interrupted_requests().is_empty() {
        return Err(format!(
            "the completed turns still need recovery: {:?}",
            agent.interrupted_requests()
        ));
    }
    prompt(&agent, id, text).await
}

fn verify(seed: u64, identified: bool, model: &Arc<Model>) -> Result<(), String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let gates = Arc::new(MemoryGates::new());
    let stopped = epoch(
        seed,
        &clock,
        "crash in Claude tool",
        crash(&gates, model, identified),
    );
    if stopped != (Ended::Crashed, None) || model.tools.load(Ordering::Acquire) != 1 {
        return Err(format!("first host did not crash in the tool: {stopped:?}"));
    }
    for (id, text, expected) in [("next", NEXT, ANSWER), ("check", CHECK, LAST)] {
        let (ended, answer) = epoch(
            seed,
            &clock,
            text,
            reopened(&gates, model, identified.then_some(id), text),
        );
        match (ended, answer) {
            (Ended::Finished, Some(Ok(answer))) if answer == expected => {}
            (Ended::Finished, Some(Err(error))) => return Err(error),
            other => return Err(format!("expected {expected:?}, got {other:?}")),
        }
    }
    let calls = model.tools.load(Ordering::Acquire);
    if calls != 1 {
        return Err(format!("an interrupted tool ran {calls} times"));
    }
    if !model.saw_unknown.load(Ordering::Acquire) {
        return Err("the resumed turn never saw the unknown tool outcome".to_owned());
    }
    Ok(())
}

pub(super) fn simulate_case(seed: u64, identified: bool) -> (Result<(), String>, u64) {
    let model = Arc::new(Model::default());
    (
        verify(seed, identified, &model),
        model.calls.load(Ordering::Acquire),
    )
}
