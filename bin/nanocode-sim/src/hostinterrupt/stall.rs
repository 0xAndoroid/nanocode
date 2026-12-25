use std::{
    cell::RefCell,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use nanocode::{
    OpenAi,
    codex::{Model, OpenAiAuth, ResponseItem, transport::ResponsesTransport},
};
use nanocode_agent_core::hedge::{HedgePolicy, Hedging};
use nanocode_backend_codex::client::__private::model_progress_deadline_for_sim;
use nanocode_http::{
    layer::{BoxFuture, Error, Layer, Next, Request, Response},
    types::StatusCode,
};
use nanocode_sync::stream;
use serde_json::json;

use crate::{
    executor::{Clock, Ended, Executor, Task},
    host,
    rng::Rng,
    steercarry::event_stream,
};

const BASE_URL: &str = "http://model.sim/v1";
const KEEPALIVE_STEP: Duration = Duration::from_secs(60);
const RETRY_MARGIN: Duration = Duration::from_secs(60);

#[derive(Clone, Copy)]
enum Mode {
    PreHeaderHang,
    SseKeepalives,
    TwoStallsCap,
    SlowTextDeltas,
    SlowToolArgDeltas,
}

#[derive(Clone)]
struct Wire {
    mode: Mode,
    deadline: Duration,
    requests: Arc<AtomicUsize>,
}

fn completed_sse(text: &str) -> String {
    let events = [
        json!({"type": "response.created", "response": {"id": "resp_ok"}}),
        json!({"type": "response.output_text.delta", "output_index": 0, "delta": text}),
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_ok",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        }),
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp_ok",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_ok",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }],
            }
        }),
    ];
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

fn immediate_response(sse: String) -> Response {
    Response::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(stream::once(async move { Ok(sse.into_bytes()) })),
    )
}

fn keepalive_response(initial: String, chunk: &'static str) -> Response {
    let body = stream::unfold(Some(initial), move |pending| async move {
        if let Some(first) = pending {
            return Some((Ok(first.into_bytes()), None));
        }
        nanocode_platform::sleep(KEEPALIVE_STEP).await;
        Some((Ok(chunk.as_bytes().to_vec()), None))
    });
    Response::new(StatusCode::OK, event_stream(), Box::pin(body))
}

fn paced_response(interval: Duration, chunks: Vec<String>) -> Response {
    let body = stream::unfold((0usize, chunks), move |(index, chunks)| async move {
        let chunk = chunks.get(index)?.clone();
        if index > 0 {
            nanocode_platform::sleep(interval).await;
        }
        Some((Ok(chunk.into_bytes()), (index + 1, chunks)))
    });
    Response::new(StatusCode::OK, event_stream(), Box::pin(body))
}

impl Layer for Wire {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: Next<'a>,
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            let _ = request.body.collect().await?;
            let index = self.requests.fetch_add(1, Ordering::AcqRel);
            let interval = self.deadline.saturating_sub(Duration::from_secs(1));
            match (self.mode, index) {
                (Mode::PreHeaderHang, 0) => std::future::pending().await,
                (Mode::PreHeaderHang, _) => Ok(immediate_response(completed_sse(
                    "pre-header-recovered",
                ))),
                (Mode::SseKeepalives, 0) => Ok(keepalive_response(
                    concat!(
                        "data: {\"type\":\"response.created\"}\n\n",
                        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[]}}\n\n",
                    )
                    .to_owned(),
                    ": keepalive\n\ndata: {\"type\":\"keepalive\"}\n\n",
                )),
                (Mode::SseKeepalives, _) => Ok(immediate_response(completed_sse("sse-recovered"))),
                (Mode::TwoStallsCap, _) => Ok(keepalive_response(
                    "data: {\"type\":\"response.created\"}\n\n".to_owned(),
                    "data: {\"type\":\"response.in_progress\"}\n\n",
                )),
                (Mode::SlowTextDeltas, _) => Ok(paced_response(
                    interval,
                    vec![
                        concat!(
                            "data: {\"type\":\"response.created\"}\n\n",
                            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[]}}\n\n",
                        )
                        .to_owned(),
                        "data: {\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"part1-\"}\n\n"
                            .to_owned(),
                        concat!(
                            "data: {\"type\":\"response.output_text.delta\",\"output_index\":1,\"delta\":\"part2\"}\n\n",
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"part1-part2\"}]}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_slow\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"part1-part2\"}]}]}}\n\n",
                        )
                        .to_owned(),
                    ],
                )),
                (Mode::SlowToolArgDeltas, _) => Ok(paced_response(
                    interval,
                    vec![
                        concat!(
                            "data: {\"type\":\"response.created\"}\n\n",
                            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"exec\",\"arguments\":\"\"}}\n\n",
                        )
                        .to_owned(),
                        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"{\\\"cmd\\\":\"}\n\n"
                            .to_owned(),
                        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"\\\"echo \"}\n\n"
                            .to_owned(),
                        concat!(
                            "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"hi\\\"}\"}\n\n",
                            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"exec\",\"arguments\":\"{\\\"cmd\\\":\\\"echo hi\\\"}\"}}\n\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_tool\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"exec\",\"arguments\":\"{\\\"cmd\\\":\\\"echo hi\\\"}\"}]}}\n\n",
                        )
                        .to_owned(),
                    ],
                )),
            }
        })
    }
}

fn run_epoch<T>(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    limit: Duration,
    work: impl Future<Output = T>,
) -> (Ended, Option<T>) {
    host::entered(seed, clock, || {
        let result = RefCell::new(None);
        let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
        let task: Task<'_> = Box::pin(async {
            result.replace(Some(work.await));
        });
        let limit_ns = u64::try_from(limit.as_nanos()).unwrap_or(u64::MAX);
        let ended = executor.run(vec![task], Some(clock.now_ns().saturating_add(limit_ns)));
        while !host::spawned().is_empty() {}
        (ended, result.into_inner())
    })
}

fn run_call(
    seed: u64,
    label: &str,
    mode: Mode,
    deadline: Duration,
    limit: Duration,
) -> (
    Ended,
    Option<Result<nanocode::codex::CompletedResponse, String>>,
    usize,
    u64,
) {
    let clock = Clock::new();
    let start_ns = clock.now_ns();
    let requests = Arc::new(AtomicUsize::new(0));
    let wire = Wire {
        mode,
        deadline,
        requests: Arc::clone(&requests),
    };
    let (ended, result) = run_epoch(seed, &clock, label, limit, async move {
        let openai = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(BASE_URL)
            .transport(ResponsesTransport::Https)
            .hedging(Arc::new(Hedging::new(HedgePolicy::DEFAULT)))
            .http_layer(wire)
            .model(Model::Luna)
            .store(false)
            .build()
            .map_err(|error| format!("openai client: {error}"))?;
        let mut session = openai
            .instructions("sim")
            .build()
            .map_err(|error| format!("openai session: {error}"))?;
        let mut turn = session.turn();
        turn.create("ping").await.map_err(|error| error.to_string())
    });
    let elapsed_ns = clock.now_ns().saturating_sub(start_ns);
    (ended, result, requests.load(Ordering::Acquire), elapsed_ns)
}

enum Expected {
    Text(&'static str),
    ExecCall,
    Capped,
}

struct Case {
    label: &'static str,
    mode: Mode,
    limit: Duration,
    requests: usize,
    earliest: Duration,
    expected: Expected,
}

pub(super) fn verify(seed: u64) -> Result<(), String> {
    let deadline = model_progress_deadline_for_sim();
    let interval = deadline.saturating_sub(Duration::from_secs(1));
    let cases = [
        Case {
            label: "codex_stall_pre_header",
            mode: Mode::PreHeaderHang,
            limit: deadline + RETRY_MARGIN,
            requests: 2,
            earliest: deadline,
            expected: Expected::Text("pre-header-recovered"),
        },
        Case {
            label: "codex_stall_sse_keepalives",
            mode: Mode::SseKeepalives,
            limit: deadline + RETRY_MARGIN,
            requests: 2,
            earliest: deadline,
            expected: Expected::Text("sse-recovered"),
        },
        Case {
            label: "codex_stall_cap",
            mode: Mode::TwoStallsCap,
            limit: deadline * 2 + RETRY_MARGIN,
            requests: 2,
            earliest: Duration::ZERO,
            expected: Expected::Capped,
        },
        Case {
            label: "codex_slow_text_deltas",
            mode: Mode::SlowTextDeltas,
            limit: deadline * 3,
            requests: 1,
            earliest: interval * 2,
            expected: Expected::Text("part1-part2"),
        },
        Case {
            label: "codex_slow_tool_arg_deltas",
            mode: Mode::SlowToolArgDeltas,
            limit: deadline * 4,
            requests: 1,
            earliest: interval * 3,
            expected: Expected::ExecCall,
        },
    ];
    for case in cases {
        let (ended, result, requests, elapsed_ns) =
            run_call(seed, case.label, case.mode, deadline, case.limit);
        let answered = match (&case.expected, &result) {
            (Expected::Text(text), Some(Ok(completed))) => completed.output_text() == *text,
            (Expected::ExecCall, Some(Ok(completed))) => completed.tool_calls().any(|item| {
                matches!(
                    item,
                    ResponseItem::FunctionCall { name, arguments, .. }
                        if name.as_ref() == "exec" && arguments.as_ref() == r#"{"cmd":"echo hi"}"#
                )
            }),
            (Expected::Capped, Some(Err(error))) => {
                error.contains("twice in a row") && error.contains("last: response.in_progress")
            }
            _ => false,
        };
        if ended != Ended::Finished
            || !answered
            || requests != case.requests
            || u128::from(elapsed_ns) < case.earliest.as_nanos()
        {
            return Err(format!(
                "{} ended {ended:?} after {requests} requests and {elapsed_ns} ns, expected {} requests and at least {:?}: {result:?}",
                case.label, case.requests, case.earliest
            ));
        }
    }
    Ok(())
}
