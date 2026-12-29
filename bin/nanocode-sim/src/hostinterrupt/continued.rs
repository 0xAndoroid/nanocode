use std::{sync::Arc, time::Duration};

use nanocode::{
    Tools,
    codex::transport::host::{
        ConnectedHost, HostConnectRequest, HostError, HostFuture, HostHttpResponse, HostTransport,
        send_http,
    },
    http::{BoxFuture, Error, Request, Response, Sender},
};
use nanocode_agent_core::AgentHandle;
use nanocode_http::types::StatusCode;
use nanocode_subagents::{
    AgentId, AgentStatus, AgentTask, AgentUpdate, DEFAULT_MAX_SUBAGENTS, MessageDisposition,
    MessagePriority, MessagePurpose, Registry, ScopedAgentUpdate,
};
use nanocode_sync::{Atom, mpsc, watch};
use serde_json::{Value, json};

use super::{BASE_URL, CHILD_DONE, CHILD_TASK, FOUND, Reply, codex_events, identified::codex_exec};
use crate::{
    executor::{Clock, Ended},
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057a3";
const FOLLOW_UP: &str = "QUEUEDFOLLOWUP confirm the submitted value";
const SUBMITTED_RESPONSE: &str = "resp_identified1";
const ANSWERED_RESPONSE: &str = "resp_stop1";
const SUBMITTED_CALL: &str = "call_identified1";
const PYTHON: &str = "\"name\":\"python\"";
const FUNCTION_OUTPUT: &str = "function_call_output";
const ACCEPTED: &str = "\"accepted\":true";
const WAIT_BOUND: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FollowUp {
    Absent,
    AfterAnswer,
    AfterSubmit,
}

pub(super) const FOLLOW_UPS: [FollowUp; 3] = [
    FollowUp::Absent,
    FollowUp::AfterAnswer,
    FollowUp::AfterSubmit,
];

impl FollowUp {
    const fn turns(self) -> u64 {
        match self {
            Self::Absent => 1,
            Self::AfterAnswer | Self::AfterSubmit => 2,
        }
    }

    const fn result(self) -> &'static str {
        match self {
            Self::AfterAnswer => CHILD_DONE,
            Self::Absent | Self::AfterSubmit => FOUND,
        }
    }

    const fn response(self) -> &'static str {
        match self {
            Self::AfterAnswer => ANSWERED_RESPONSE,
            Self::Absent | Self::AfterSubmit => SUBMITTED_RESPONSE,
        }
    }
}

struct Model {
    follow_up: FollowUp,
    requests: watch::Sender<u64>,
    released: watch::Sender<bool>,
    refused: Atom<Option<String>>,
}

impl Model {
    fn reply(&self, number: u64, body: &str) -> Result<String, String> {
        let request: Value =
            serde_json::from_str(body).map_err(|error| format!("request {number}: {error}"))?;
        match (number, self.follow_up) {
            (1, FollowUp::AfterAnswer) => {
                opening(&request, body)?;
                Ok(codex_events(1, &Reply::Text(CHILD_DONE)))
            }
            (1, FollowUp::Absent | FollowUp::AfterSubmit) => {
                opening(&request, body)?;
                let code = format!(
                    "result = tools.submit_result(output=\"{FOUND}\")\nprint(json.dumps(result))"
                );
                Ok(codex_exec(1, &code))
            }
            (2, FollowUp::AfterAnswer | FollowUp::AfterSubmit) => {
                continuation(&request, self.follow_up)?;
                Ok(codex_events(2, &Reply::Text(CHILD_DONE)))
            }
            _ => Err(format!(
                "submitted_turn_continued: the child sent unexpected request {number}"
            )),
        }
    }
}

fn opening(request: &Value, body: &str) -> Result<(), String> {
    if !request["previous_response_id"].is_null() {
        return Err("the child's first request continued another response".to_owned());
    }
    if !body.contains(PYTHON) {
        return Err("the child's first request offered no python tool".to_owned());
    }
    Ok(())
}

fn continuation(request: &Value, follow_up: FollowUp) -> Result<(), String> {
    let previous = request["previous_response_id"].as_str();
    if previous != Some(follow_up.response()) {
        return Err(format!(
            "the queued turn continued {previous:?} instead of {}",
            follow_up.response()
        ));
    }
    let input = request["input"]
        .as_array()
        .ok_or("the queued turn sent no input list")?;
    let prompt = input
        .iter()
        .position(|item| item.to_string().contains(FOLLOW_UP))
        .ok_or("the queued turn sent no queued prompt")?;
    if follow_up == FollowUp::AfterSubmit {
        submitted_output(input, prompt)?;
    } else if input.iter().any(|item| item["type"] == FUNCTION_OUTPUT) {
        return Err("the queued turn sent an output for a call no response made".to_owned());
    }
    if input
        .iter()
        .any(|item| item.to_string().contains(CHILD_TASK))
    {
        return Err("the queued turn replayed the history its response holds".to_owned());
    }
    Ok(())
}

fn submitted_output(input: &[Value], prompt: usize) -> Result<(), String> {
    let outputs: Vec<usize> = input
        .iter()
        .enumerate()
        .filter(|(_, item)| item["type"] == FUNCTION_OUTPUT && item["call_id"] == SUBMITTED_CALL)
        .map(|(at, _)| at)
        .collect();
    let [output] = outputs[..] else {
        return Err(format!(
            "No tool output found for function call {SUBMITTED_CALL}: the queued turn sent {} outputs among {} items",
            outputs.len(),
            input.len()
        ));
    };
    if !input[output]
        .to_string()
        .replace('\\', "")
        .contains(ACCEPTED)
    {
        return Err(format!(
            "the submitted call's output lost its receipt: {}",
            input[output]
        ));
    }
    if output != 0
        || prompt != 1
        || input.len() != 2
        || input[prompt]["type"] != "message"
        || input[prompt]["role"] != "user"
    {
        return Err(
            "the queued delta must contain only the submitted output then the prompt".to_owned(),
        );
    }
    Ok(())
}

#[derive(Clone)]
struct Wire(Arc<Model>);

impl Sender for Wire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            let mut released = self.0.released.subscribe();
            self.0.requests.send_modify(|requests| *requests += 1);
            let number = *self.0.requests.borrow();
            drop(released.wait_for(|released| *released).await);
            let (status, body) = match self.0.reply(number, &body) {
                Ok(events) => (StatusCode::OK, events),
                Err(message) => {
                    let error = json!({"error": {
                        "type": "invalid_request_error",
                        "message": message,
                        "param": "input",
                        "code": null,
                    }});
                    self.0.refused.update(|refused| {
                        refused.get_or_insert_with(|| message.clone());
                    });
                    (StatusCode::BAD_REQUEST, error.to_string())
                }
            };
            Ok(Response::new(
                status,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

impl HostTransport for Wire {
    fn connect<'a>(
        &'a self,
        _request: HostConnectRequest<'a>,
    ) -> HostFuture<'a, Result<ConnectedHost, HostError>> {
        Box::pin(async { Err(HostError::new("the simulated host serves HTTPS only")) })
    }

    fn http<'a>(
        &'a self,
        request: HostConnectRequest<'a>,
        body: &'a str,
    ) -> HostFuture<'a, Result<HostHttpResponse, HostError>> {
        Box::pin(send_http(self, request, body))
    }

    fn sleep<'a>(&'a self, _session_id: &'a str, duration: Duration) -> HostFuture<'a, ()> {
        Box::pin(nanocode_platform::sleep(duration))
    }
}

fn openai(wire: &Wire) -> Result<nanocode::OpenAi, String> {
    nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .store(true)
        .host_transport(wire.clone())
        .model(nanocode::codex::Model::Luna)
        .build()
        .map_err(|error| format!("openai client: {error}"))
}

async fn queue_follow_up(registry: &Arc<Registry>, child: AgentId) -> Result<(), String> {
    let receipt = registry
        .send_message(
            SESSION,
            None,
            child,
            MessagePriority::Deferred,
            MessagePurpose::Coordinate,
            None,
            FOLLOW_UP.to_owned(),
        )
        .await
        .map_err(|error| format!("queueing the follow-up: {error}"))?;
    if receipt.disposition != MessageDisposition::Queued {
        return Err(format!(
            "the follow-up was {:?} instead of queued behind the open turn",
            receipt.disposition
        ));
    }
    Ok(())
}

async fn settled(
    updates: &mut mpsc::UnboundedReceiver<ScopedAgentUpdate>,
    turns: u64,
) -> Result<AgentStatus, String> {
    let mut running = false;
    let mut ended = 0;
    while let Some(scoped) = updates.recv().await {
        let (AgentUpdate::Status { status, .. } | AgentUpdate::Completion { status, .. }) =
            scoped.update
        else {
            continue;
        };
        if status.is_active() {
            running = true;
        } else if std::mem::take(&mut running) {
            ended += 1;
            if ended == turns {
                return Ok(status);
            }
        }
    }
    Err(format!("the updates closed after {ended} child turns"))
}

async fn child_turns(
    wire: &Wire,
    registry: &Arc<Registry>,
    parent: &AgentHandle,
    updates: &mut mpsc::UnboundedReceiver<ScopedAgentUpdate>,
) -> Result<AgentStatus, String> {
    let task = AgentTask {
        role: "worker".to_owned(),
        task: CHILD_TASK.to_owned(),
        output_schema: Value::Bool(true),
    };
    let mut requests = wire.0.requests.subscribe();
    let started = nanocode_subagents::start_agent(parent, registry, SESSION, task)
        .await
        .map_err(|error| format!("starting the child failed: {error}"))?;
    drop(
        nanocode_platform::timeout(WAIT_BOUND, requests.wait_for(|requests| *requests > 0))
            .await
            .map_err(|error| format!("the child never asked the model: {error}"))?,
    );
    if wire.0.follow_up != FollowUp::Absent {
        queue_follow_up(registry, started.agent_id).await?;
    }
    wire.0.released.send_replace(true);
    nanocode_platform::timeout(WAIT_BOUND, settled(updates, wire.0.follow_up.turns()))
        .await
        .map_err(|error| format!("the child never settled: {error}"))?
}

async fn continued(wire: &Wire) -> Result<(), String> {
    let (registry, control, mut updates) = nanocode_subagents::channel(DEFAULT_MAX_SUBAGENTS);
    let captured = Arc::new(Atom::new(None::<AgentHandle>));
    let capture = Arc::clone(&captured);
    let install = Arc::clone(&registry);
    let (root, _events) =
        nanocode_backend_codex::CodexBuilder::new(openai(wire)?, crate::context())
            .tools_factory(move |parent| {
                capture.update(|slot| {
                    slot.get_or_insert_with(|| parent.clone());
                });
                nanocode_subagents::install_tools(
                    Tools::default().code_mode_host(crate::simpython::SimPythonHost::new()),
                    parent,
                    Arc::clone(&install),
                )
            })
            .build()
            .map_err(|error| format!("codex agent: {error}"))?;
    let parent = captured
        .read(Option::clone)
        .ok_or("the agent built no tools")?;
    let status = child_turns(wire, &registry, &parent, &mut updates).await;
    control.shutdown().await;
    root.shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    if let Some(refused) = wire.0.refused.read(Option::clone) {
        return Err(format!("{refused} (the child ended {status:?})"));
    }
    let status = status?;
    let found = Value::String(wire.0.follow_up.result().to_owned());
    if !matches!(&status, AgentStatus::Completed { output } if *output == found) {
        return Err(format!("the child ended {status:?}"));
    }
    let requests = *wire.0.requests.borrow();
    if requests != wire.0.follow_up.turns() {
        return Err(format!(
            "the child sent {requests} requests instead of {}",
            wire.0.follow_up.turns()
        ));
    }
    Ok(())
}

pub(super) fn simulate_case(seed: u64, follow_up: FollowUp) -> (Vec<String>, u64) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Wire(Arc::new(Model {
        follow_up,
        requests: watch::Sender::new(0),
        released: watch::Sender::new(false),
        refused: Atom::new(None),
    }));
    let (ended, result) = epoch(
        seed,
        &clock,
        &format!("host_interrupt continued {follow_up:?}"),
        continued(&wire),
    );
    let calls = *wire.0.requests.borrow();
    let wrong = match (ended, result) {
        (Ended::Finished, Some(Ok(()))) => Vec::new(),
        (Ended::Finished, Some(Err(error))) => vec![error],
        (ended, _) => vec![format!("ended {ended:?} without a result")],
    };
    (wrong, calls)
}
