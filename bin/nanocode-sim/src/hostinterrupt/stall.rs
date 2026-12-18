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

pub(super) fn verify(seed: u64) -> Result<(), String> {
    let deadline = model_progress_deadline_for_sim();
    let deadline_ns = u64::try_from(deadline.as_nanos()).unwrap_or(u64::MAX);
    let interval_ns = u64::try_from(deadline.saturating_sub(Duration::from_secs(1)).as_nanos())
        .unwrap_or(u64::MAX);

    let (ended, result, requests, elapsed_ns) = run_call(
        seed,
        "codex_stall_pre_header",
        Mode::PreHeaderHang,
        deadline,
        deadline + RETRY_MARGIN,
    );
    match (ended, result) {
        (Ended::Finished, Some(Ok(completed))) => {
            if completed.output_text() != "pre-header-recovered" {
                return Err(format!(
                    "codex pre-header stall answered {:?}",
                    completed.output_text()
                ));
            }
            if requests != 2 {
                return Err(format!(
                    "codex pre-header stall sent {requests} requests instead of 2"
                ));
            }
            if elapsed_ns < deadline_ns {
                return Err(format!(
                    "codex pre-header stall recovered early at {elapsed_ns} ns (< {deadline_ns} ns)"
                ));
            }
        }
        (ended, other) => {
            return Err(format!(
                "codex pre-header stall ended {ended:?} after {requests} requests: {other:?}"
            ));
        }
    }

    let (ended, result, requests, elapsed_ns) = run_call(
        seed,
        "codex_stall_sse_keepalives",
        Mode::SseKeepalives,
        deadline,
        deadline + RETRY_MARGIN,
    );
    match (ended, result) {
        (Ended::Finished, Some(Ok(completed))) => {
            if completed.output_text() != "sse-recovered" {
                return Err(format!(
                    "codex SSE keepalive stall answered {:?}",
                    completed.output_text()
                ));
            }
            if requests != 2 {
                return Err(format!(
                    "codex SSE keepalive stall sent {requests} requests instead of 2"
                ));
            }
            if elapsed_ns < deadline_ns {
                return Err(format!(
                    "codex SSE keepalive stall recovered early at {elapsed_ns} ns (< {deadline_ns} ns)"
                ));
            }
        }
        (ended, other) => {
            return Err(format!(
                "codex SSE keepalive stall ended {ended:?} after {requests} requests: {other:?}"
            ));
        }
    }

    let (ended, result, requests, _) = run_call(
        seed,
        "codex_stall_cap",
        Mode::TwoStallsCap,
        deadline,
        deadline * 2 + RETRY_MARGIN,
    );
    match (ended, result) {
        (Ended::Finished, Some(Err(error))) => {
            if requests != 2 {
                return Err(format!(
                    "codex stall cap sent {requests} requests instead of 2 ({error})"
                ));
            }
            if !error.contains("twice in a row") || !error.contains("last: response.in_progress") {
                return Err(format!(
                    "codex stall cap error missed expected detail: {error}"
                ));
            }
        }
        (ended, other) => {
            return Err(format!(
                "codex stall cap ended {ended:?} after {requests} requests: {other:?}"
            ));
        }
    }

    let (ended, result, requests, elapsed_ns) = run_call(
        seed,
        "codex_slow_text_deltas",
        Mode::SlowTextDeltas,
        deadline,
        deadline * 3,
    );
    match (ended, result) {
        (Ended::Finished, Some(Ok(completed))) => {
            if requests != 1 {
                return Err(format!(
                    "codex slow text deltas retried ({requests} requests)"
                ));
            }
            if completed.output_text() != "part1-part2" {
                return Err(format!(
                    "codex slow text deltas answered {:?}",
                    completed.output_text()
                ));
            }
            if elapsed_ns < 2 * interval_ns {
                return Err(format!(
                    "codex slow text deltas elapsed {elapsed_ns} ns (< {})",
                    2 * interval_ns
                ));
            }
        }
        (ended, other) => {
            return Err(format!(
                "codex slow text deltas ended {ended:?} after {requests} requests: {other:?}"
            ));
        }
    }

    let (ended, result, requests, elapsed_ns) = run_call(
        seed,
        "codex_slow_tool_arg_deltas",
        Mode::SlowToolArgDeltas,
        deadline,
        deadline * 4,
    );
    match (ended, result) {
        (Ended::Finished, Some(Ok(completed))) => {
            if requests != 1 {
                return Err(format!(
                    "codex slow tool-arg deltas retried ({requests} requests)"
                ));
            }
            let tool_ok = completed.tool_calls().any(|item| {
                matches!(
                    item,
                    ResponseItem::FunctionCall { name, arguments, .. }
                        if name.as_ref() == "exec" && arguments.as_ref() == r#"{"cmd":"echo hi"}"#
                )
            });
            if !tool_ok {
                return Err("codex slow tool-arg deltas missed expected exec call".to_owned());
            }
            if elapsed_ns < 3 * interval_ns {
                return Err(format!(
                    "codex slow tool-arg deltas elapsed {elapsed_ns} ns (< {})",
                    3 * interval_ns
                ));
            }
        }
        (ended, other) => {
            return Err(format!(
                "codex slow tool-arg deltas ended {ended:?} after {requests} requests: {other:?}"
            ));
        }
    }

    Ok(())
}
