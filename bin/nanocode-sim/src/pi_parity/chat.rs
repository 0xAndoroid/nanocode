use std::{path::Path, sync::Arc};

use nanocode::pi::{
    Cause, OpenAiEndpoint, OpenAiWire, Pi, PiBuilder, PiContent, PiHarness, PiMessage, PiToolSpec,
    ProviderFailure, host_tools, openai,
};
use nanocode_agent_core::{
    NanocodeError, Thinking,
    events::{AgentEventKind, AgentEventPublisher},
};
use nanocode_embed::host::{PiEndpointConfig, configure_pi_harness};
use nanocode_model_wire::sim::{self, Mutation};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use super::{MemFiles, MockShell, PiParityMutation};
use crate::{
    executor::{Clock, Executor, Task},
    mocks::{WireResponse, scripted_sync},
    rng::Rng,
    sqlstore::SimSql,
};

const URL: &str = "https://pi.invalid/v1/chat/completions";

pub(super) fn frame(value: Value) -> String {
    format!("data: {value}\n\n")
}

fn delta(value: Value) -> String {
    frame(json!({"choices":[{"index":0,"delta":value,"finish_reason":null}]}))
}

fn finish(reason: &str) -> String {
    frame(json!({"choices":[{"index":0,"delta":{},"finish_reason":reason}]}))
}

fn tools() -> String {
    let first = json!({"index":0,"id":"a:1","type":"function",
        "function":{"name":"write","arguments":r#"{"path":"a","content":""#}});
    let second = json!({"index":1,"id":"b:2","type":"function",
        "function":{"name":"write","arguments":r#"{"path":"b","content":""#}});
    frame(
        json!({"model":"served","service_tier":"priority","choices":[{
            "delta":{"role":"assistant","reasoning_content":"check "}
        }]}),
    ) + &delta(json!({"reasoning":"both"}))
        + &delta(json!({"tool_calls":[second,first]}))
        + &delta(json!({"tool_calls":[{"index":0,"function":{"arguments":"one\"}"}}]}))
        + &delta(json!({"tool_calls":[{"index":1,"function":{"arguments":"two\"}"}}]}))
        + &finish("tool_calls")
        + &frame(json!({"choices":[],"usage":{
            "prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":31},
            "completion_tokens":17,"completion_tokens_details":{"reasoning_tokens":8}
        }}))
        + "data: [DONE]\n\n"
}

fn reply(index: usize) -> WireResponse {
    match index {
        0 => {
            let body = tools();
            let (head, tail) = body.split_at(body.len() / 2);
            let tail = tail.to_owned();
            WireResponse::Split {
                head: head.into(),
                on_head: Box::new(|| {}),
                tail: Box::pin(async move { tail }),
            }
        }
        1 => WireResponse::Sse(
            delta(json!({"content":"All "})) + &delta(json!({"content":"done!"})) + &finish("stop"),
        ),
        2 => WireResponse::Sse(delta(json!({"content":"part"})) + &finish("length")),
        3 => WireResponse::Sse(delta(json!({"content":"rest"})) + &finish("stop")),
        4 => WireResponse::Split {
            head: delta(json!({"content":"cancel me"})),
            on_head: Box::new(|| {}),
            tail: Box::pin(std::future::pending()),
        },
        _ => WireResponse::Rejected(json!({"error":{"message":"unexpected request"}})),
    }
}

fn check_requests(sent: &[(String, Vec<u8>)]) -> Result<(), String> {
    if sent.len() != 5 || sent.iter().any(|(url, _)| url != URL) {
        return Err(format!(
            "wrong Chat requests: {:?}",
            sent.iter().map(|r| &r.0).collect::<Vec<_>>()
        ));
    }
    let bodies = sent
        .iter()
        .map(|(_, bytes)| serde_json::from_slice::<Value>(bytes))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    for request in &bodies {
        if request["stream"] != true
            || request["stream_options"]["include_usage"] != true
            || request["model"] != "custom-model"
            || request["reasoning_effort"] != "high"
            || request["max_tokens"] != 1024
            || request["messages"][0]["role"] != "system"
            || request.get("input").is_some()
            || request.get("reasoning").is_some()
            || !request["tools"].as_array().is_some_and(|tools| {
                !tools.is_empty()
                    && tools.iter().all(|tool| {
                        tool["type"] == "function"
                            && tool["function"]["parameters"]["type"] == "object"
                    })
            })
        {
            return Err(format!("Chat request drift: {request}"));
        }
    }
    let history = bodies[1]["messages"]
        .as_array()
        .ok_or("missing Chat history")?;
    let [.., assistant, first, second] = history.as_slice() else {
        return Err("missing tool history".into());
    };
    if assistant["reasoning_content"] != "check both"
        || assistant["role"] != "assistant"
        || assistant["tool_calls"][0]["id"] != "a:1"
        || assistant["tool_calls"][1]["id"] != "b:2"
        || !assistant["tool_calls"][0]["function"]["arguments"].is_string()
        || first["role"] != "tool"
        || second["role"] != "tool"
        || first["tool_call_id"] != "a:1"
        || second["tool_call_id"] != "b:2"
        || !bodies[2]["messages"].to_string().contains("All done!")
        || !bodies[3]["messages"]
            .to_string()
            .contains("Output token limit hit")
    {
        return Err(format!("Chat replay drift: {history:?}"));
    }
    Ok(())
}

fn telemetry(events: &mut nanocode::AgentEvents) -> Result<(), String> {
    let mut calls = Vec::new();
    let mut reasoning = String::new();
    let mut answer = String::new();
    while let Some(event) = events.try_recv() {
        let payload: Value = event.decode_payload().map_err(|error| error.to_string())?;
        match event.kind {
            AgentEventKind::ModelCallCompleted => calls.push(payload),
            AgentEventKind::ReasoningSummaryDelta => {
                reasoning.push_str(payload["text"].as_str().ok_or("missing reasoning")?)
            }
            AgentEventKind::AssistantDelta => {
                answer.push_str(payload["text"].as_str().ok_or("missing delta")?)
            }
            _ => {}
        }
    }
    let [first, second] = calls.as_slice() else {
        return Err(format!("Chat call count: {calls:?}"));
    };
    if reasoning != "check both"
        || answer != "All done!"
        || first["reported_model"] != "served"
        || first["reported_service_tier"] != "priority"
        || !first["duration_ns"].is_u64()
        || !first["time_to_first_event_ns"].is_u64()
        || first["usage"]["input_tokens"] != 100
        || first["usage"]["output_tokens"] != 17
        || first["usage"]["input_tokens_details"]["cached_tokens"] != 31
        || first["usage"]["output_tokens_details"]["reasoning_tokens"] != 8
        || first["usage"]["input_tokens_details"]
            .get("cache_write_tokens")
            .is_some()
        || ["reported_model", "reported_service_tier", "usage"]
            .iter()
            .any(|key| second.get(*key).is_some())
    {
        return Err(format!("Chat events: {reasoning:?}, {answer:?}, {calls:?}"));
    }
    Ok(())
}

async fn turns(seed: u64, clock: &Arc<Clock>) -> Result<(), String> {
    let captured = Arc::new(Atom::new(Vec::new()));
    let log = Arc::clone(&captured);
    let sender = scripted_sync(move |url, body| {
        let mut requests = (*log.get()).clone();
        let index = requests.len();
        requests.push((url, body));
        log.set(requests);
        reply(index)
    });
    let files = Arc::new(MemFiles::new());
    let tools = host_tools(
        "/workspace".into(),
        files.clone(),
        Arc::new(MockShell),
        crate::context(),
    )
    .map_err(|error| error.to_string())?;
    let config = PiEndpointConfig {
        provider: Some("custom".into()),
        base_url: Some("https://pi.invalid/v1/".into()),
        openai_wire: OpenAiWire::ChatCompletions,
        ..Default::default()
    };
    let harness = configure_pi_harness(
        PiHarness::new(),
        Some(&config),
        &[("CUSTOM_API_KEY".into(), "fixture".into())],
    )
    .map_err(|error| error.to_string())?
    .require_explicit_api_key()
    .map_err(|error| error.to_string())?
    .sender(Arc::new(sender))
    .max_output_tokens(1024)
    .tools(tools);
    let store =
        nanocode::session_store(SimSql::open(seed, clock).store()).map_err(|e| e.to_string())?;
    let runtime = nanocode::Nanocode::builder(crate::context())
        .runner_management(false)
        .durability(store)
        .pi(harness)
        .for_backend::<Pi>()
        .model("custom-model".to_owned())
        .workspace("/workspace")
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, mut events) = runtime
        .spawn()
        .thinking(Thinking::High)
        .build()
        .await
        .map_err(|e| e.to_string())?;
    for (prompt, expected) in [("Write both files", "All done!"), ("Continue", "rest")] {
        let turn = agent.prompt(prompt).await.map_err(|e| e.to_string())?;
        let result = turn.result().await.map_err(|e| e.to_string())?;
        if result.final_message != expected {
            return Err(format!("Chat answer: {:?}", result.final_message));
        }
        if expected == "All done!" {
            telemetry(&mut events)?;
        }
    }
    while events.try_recv().is_some() {}
    let turn = agent.prompt("Cancel").await.map_err(|e| e.to_string())?;
    while let Some(event) = events.recv().await {
        if event.kind == AgentEventKind::ModelResponseStarted {
            break;
        }
    }
    turn.cancel().await.map_err(|error| error.to_string())?;
    if !matches!(turn.result().await, Err(NanocodeError::TurnCancelled)) {
        return Err("Chat cancellation did not interrupt the open stream".into());
    }
    agent.shutdown().await.map_err(|error| error.to_string())?;
    let written = files.files.get();
    if written.get(Path::new("/workspace/a")).map(Vec::as_slice) != Some(b"one".as_slice())
        || written.get(Path::new("/workspace/b")).map(Vec::as_slice) != Some(b"two".as_slice())
    {
        return Err(format!("Chat tools wrote {written:?}"));
    }
    check_requests(&captured.get())
}

fn requests() -> Result<(), String> {
    let options = openai::OpenAiRequestOptions {
        model: "custom-model",
        session_id: "session",
        thinking: Thinking::High,
        max_output_tokens: Some(42),
    };
    let default = OpenAiEndpoint::default();
    let responses = openai::build_request_body(
        &default,
        options,
        "system",
        &[PiMessage::user_text("hi")],
        &[],
    );
    let expected = json!({
        "model":"custom-model", "store":false, "stream":true,
        "input":[{"role":"developer","content":"system"},{"role":"user","content":[{"type":"input_text","text":"hi"}]}],
        "prompt_cache_key":"session", "reasoning":{"effort":"high","summary":"auto"},
        "include":["reasoning.encrypted_content"], "max_output_tokens":42,
    });
    let encode = |request: &Value| serde_json::to_vec(request).map_err(|error| error.to_string());
    if encode(&responses)? != encode(&expected)? {
        return Err(format!("default Responses wire changed: {responses}"));
    }
    let endpoint = OpenAiEndpoint {
        wire: OpenAiWire::ChatCompletions,
        ..default
    };
    let image = PiContent::Image {
        mime_type: "image/png".into(),
        data: "YWJj".into(),
    };
    let result = |id: &str| PiMessage::ToolResult {
        tool_call_id: id.into(),
        tool_name: "picture".into(),
        content: vec![image.clone()],
        is_error: false,
    };
    let schema = json!({"anyOf":[{"type":"object","required":["file"]}]});
    let tool = PiToolSpec {
        name: "picture".into(),
        description: "capture".into(),
        parameters: schema.clone(),
    };
    let messages = [
        PiMessage::User {
            content: vec![image.clone()],
        },
        result("first"),
        result("second"),
    ];
    let body = openai::build_request_body(&endpoint, options, "system", &messages, &[tool]);
    let parts = &body["messages"];
    let parameters = &body["tools"][0]["function"]["parameters"];
    if parts[0] != json!({"role":"system","content":"system"})
        || parts[1]["content"][0]["image_url"]["url"] != "data:image/png;base64,YWJj"
        || parts[2]["tool_call_id"] != "first"
        || parts[3]["tool_call_id"] != "second"
        || parts[4]["role"] != "user"
        || parts[4]["content"] != json!([parts[1]["content"][0], parts[1]["content"][0]])
        || parameters["type"] != "object"
        || parameters["anyOf"] != schema["anyOf"]
    {
        return Err(format!("Chat lost media or tool schema: {body}"));
    }
    Ok(())
}

async fn failures() -> Result<(), String> {
    let endpoint = OpenAiEndpoint {
        base_url: format!("{URL}/"),
        wire: OpenAiWire::ChatCompletions,
        ..Default::default()
    };
    let body = json!({"model":"custom-model"});
    for case in ["http", "stream", "flat", "cut"] {
        let sender = scripted_sync(move |url, _| {
            if url != URL {
                return WireResponse::Rejected(json!({"error":"wrong URL"}));
            }
            let provider = json!({"error":{"type":"invalid_request_error","code":"bad_schema","message":"bad tool"}});
            match case {
                "http" => WireResponse::Rejected(provider),
                "flat" => WireResponse::Sse(frame(
                    json!({"status":400,"type":"invalid_request_error","code":"bad_schema","message":"bad tool"}),
                )),
                "stream" => {
                    WireResponse::Sse(frame(json!({"status":400,"error":provider["error"]})))
                }
                _ => WireResponse::Sse(
                    delta(
                        json!({"tool_calls":[{"index":0,"id":"cut","function":{"name":"write","arguments":"{}"}}]}),
                    ) + "data: [DONE]\n\n",
                ),
            }
        });
        let (publisher, mut events) = AgentEventPublisher::channel("chat");
        let error = openai::run_stream(&sender, &endpoint, "session", &body, &publisher)
            .await
            .err()
            .ok_or_else(|| format!("Chat accepted {case} failure"))?;
        let failure = ProviderFailure::get(&error)
            .ok_or_else(|| format!("unclassified Chat {case}: {error}"))?;
        let retries = std::iter::from_fn(|| events.try_recv())
            .filter(|event| event.kind == AgentEventKind::ModelAttemptRetrying)
            .count();
        let correct = if case == "cut" {
            failure.cause() == Cause::Interrupted && retries == 6 && failure.status().is_none()
        } else {
            failure.cause() == Cause::Rejected
                && retries == 0
                && failure.status() == Some(400)
                && failure.error_type() == Some("invalid_request_error")
                && failure.code() == Some("bad_schema")
                && failure.message() == Some("bad tool")
        };
        if !correct {
            return Err(format!("Chat {case}: {error}, retries {retries}"));
        }
    }
    Ok(())
}

async fn stream_contract() -> Result<(), String> {
    use super::{
        ScriptedOpenAiSender,
        ScriptedReply::{ReadError, Sse},
    };
    use nanocode_agent_core::events::WithheldToolInput;
    use nanocode_model_wire::retry::Call;
    use std::sync::atomic::{AtomicU32, Ordering};

    let endpoint = OpenAiEndpoint {
        wire: OpenAiWire::ChatCompletions,
        ..Default::default()
    };
    let body = json!({"model":"custom-model"});
    let mut wrong = Vec::new();
    let tool = delta(
        json!({"tool_calls":[{"index":0,"id":"call","function":{"name":"read","arguments":"{"}}]}),
    ) + &delta(
        json!({"tool_calls":[{"index":0,"function":{"name":"read","arguments":"}"}}]}),
    ) + &finish("tool_calls");
    let answer = delta(json!({"content":"done"})) + &finish("stop");
    for (case, first) in [
        ("read reset after tool finish", ReadError(tool.clone())),
        (
            "flat 429",
            Sse(frame(json!({"status":429,"message":"busy"}))),
        ),
        (
            "flat 503",
            Sse(frame(json!({"status":503,"message":"busy"}))),
        ),
    ] {
        let sender = ScriptedOpenAiSender::scripted(vec![first, Sse(answer.clone())]);
        let (publisher, mut events) = AgentEventPublisher::channel("chat");
        let result = openai::run_stream(&sender, &endpoint, "session", &body, &publisher).await;
        let completed = std::iter::from_fn(|| events.try_recv())
            .filter(|event| event.kind == AgentEventKind::ModelCallCompleted)
            .count();
        if !result
            .as_ref()
            .is_ok_and(|r| r.tool_calls().is_empty() && r.text() == "done")
            || sender.captured().len() != 2
            || completed != 1
        {
            wrong.push(format!("{case}: {result:?}, completed {completed}"));
        }
    }
    let sender = scripted_sync(move |_, _| {
        let tail = tool.clone();
        WireResponse::Split {
            head: delta(json!({"content":"look"})),
            on_head: Box::new(|| {}),
            tail: Box::pin(async move {
                nanocode_platform::sleep(WithheldToolInput::INTERVAL).await;
                tail
            }),
        }
    });
    let (publisher, mut events) = AgentEventPublisher::channel("chat");
    let result = openai::run_stream(&sender, &endpoint, "session", &body, &publisher)
        .await
        .map_err(|e| e.to_string())?;
    let order = std::iter::from_fn(|| events.try_recv())
        .map(|e| e.kind)
        .filter(|kind| {
            matches!(
                kind,
                AgentEventKind::AssistantDelta
                    | AgentEventKind::AssistantTextBlockEnd
                    | AgentEventKind::ToolInputDelta
            )
        })
        .collect::<Vec<_>>();
    if order
        != [
            AgentEventKind::AssistantDelta,
            AgentEventKind::AssistantTextBlockEnd,
            AgentEventKind::ToolInputDelta,
        ]
    {
        wrong.push(format!("tool event order {order:?}"));
    }
    if !matches!(result.tool_calls().as_slice(), [tool] if tool.name == "read" && tool.arguments == json!({}))
    {
        wrong.push(format!("repeated tool name: {:?}", result.tool_calls()));
    }
    for (usage, expected, unreported) in [
        (json!({"total_tokens":17}), json!({"total_tokens":17}), 1),
        (
            json!({"completion_tokens":2}),
            json!({"output_tokens":2}),
            1,
        ),
        (
            json!({"prompt_tokens":17,"completion_tokens":2,"cached_tokens":10}),
            json!({"input_tokens":17,"output_tokens":2,"input_tokens_details":{"cached_tokens":10}}),
            0,
        ),
    ] {
        let sender = ScriptedOpenAiSender::new(vec![
            answer.clone() + &frame(json!({"choices":[],"usage":usage})),
        ]);
        let (publisher, mut events) = AgentEventPublisher::channel("chat");
        let missing = AtomicU32::new(0);
        let mut call =
            Call::new(1, &publisher, "custom-model", "disabled", "none").counting(&missing);
        let response = openai::stream(&sender, &endpoint, "session", &body, &mut call)
            .await
            .and_then(|response| call.complete(response))
            .map_err(|e| e.to_string())?;
        let done = std::iter::from_fn(|| events.try_recv())
            .find(|e| e.kind == AgentEventKind::ModelCallCompleted)
            .ok_or("missing Chat completion")?;
        let data: Value = done.decode_payload().map_err(|e| e.to_string())?;
        let outstanding = missing.load(Ordering::Acquire);
        if data["usage"] != expected
            || outstanding != unreported
            || (usage["cached_tokens"] == 10
                && (
                    response.usage.cached_input_tokens,
                    response.usage.input_tokens,
                ) != (10, 7))
        {
            wrong.push(format!(
                "{usage} produced {}, unreported {outstanding}, {:?}",
                data["usage"], response.usage
            ));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("; "))
    }
}

pub(super) fn check(
    seed: u64,
    clock: &Arc<Clock>,
    mutation: PiParityMutation,
) -> Result<(), String> {
    requests()?;
    sim::mutate(match mutation {
        PiParityMutation::ChatToolIndexIgnored => Mutation::ChatToolIndexIgnored,
        PiParityMutation::ChatResetAsEof => Mutation::ChatResetAsEof,
        PiParityMutation::ChatFlatErrorMissed => Mutation::ChatFlatErrorMissed,
        PiParityMutation::ChatUsageAssumed => Mutation::ChatUsageAssumed,
        PiParityMutation::ChatTextLeftOpen => Mutation::ChatTextLeftOpen,
        PiParityMutation::ChatNameAppended => Mutation::ChatNameAppended,
        _ => Mutation::None,
    });
    let mut result = None;
    let task: Task<'_> = Box::pin(async {
        result = Some(
            async {
                turns(seed, clock).await?;
                failures().await?;
                stream_contract().await
            }
            .await,
        );
    });
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, "pi_chat"));
    let ended = executor.run(vec![task], None);
    sim::mutate(Mutation::None);
    result.ok_or_else(|| format!("Chat task did not complete: {ended:?}"))?
}
