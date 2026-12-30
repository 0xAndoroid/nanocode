use super::*;
use crate::log::{RecordedSpan, capture_spans};
use crate::turn_spans::TurnSpans;
use nanocode_agent_core::events::{AgentEvent, AgentEventKind, EventPayload};
use nanocode_http::{
    layer::{self, Response},
    types::{HeaderMap, StatusCode},
};
use nanocode_sync::future::{Either, select};
use std::pin::pin;

const TOOL_NAME: &str = "telemetry_probe";
const REPORTED_MODEL: &str = "provider-snapshot";
const DELAY_MIN_MS: u64 = 15;
const DELAY_RANGE_MS: u64 = 80;
const NS_PER_MS: u64 = 1_000_000;
const MS_PER_SECOND: f64 = 1_000.0;
const FLOAT_EPSILON: f64 = 1e-6;

enum ReplyPlan {
    ToolThenText {
        first_ms: u64,
        second_ms: u64,
        blank_second: bool,
    },
    Fail { delay_ms: u64 },
}

fn model_response_version(parts: Vec<Value>, model_version: Option<&str>) -> Response {
    let start = json!({"modelVersion": model_version});
    let end = json!({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        "modelVersion": "  "
    });
    let body = format!("data: {start}\n\ndata: {end}\n\n");
    Response::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

struct TelemetrySender {
    plan: ReplyPlan,
    calls: AtomicU64,
}

impl TelemetrySender {
    fn new(plan: ReplyPlan) -> Arc<Self> {
        Arc::new(Self {
            plan,
            calls: AtomicU64::new(0),
        })
    }
}

impl layer::Sender for TelemetrySender {
    fn send(
        &self,
        _request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let call = self.calls.fetch_add(1, Ordering::AcqRel);
            match self.plan {
                ReplyPlan::ToolThenText {
                    first_ms,
                    second_ms,
                    blank_second,
                } => {
                    let delay_ms = if call == 0 { first_ms } else { second_ms };
                    nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
                    let (parts, model_version) = if call == 0 {
                        (
                            vec![json!({"functionCall": {"name": TOOL_NAME, "args": {}}})],
                            Some(REPORTED_MODEL),
                        )
                    } else {
                        (vec![json!({"text": DONE})], blank_second.then_some("   "))
                    };
                    Ok(model_response_version(parts, model_version))
                }
                ReplyPlan::Fail { delay_ms } => {
                    nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
                    Ok(Response::new(
                        StatusCode::BAD_REQUEST,
                        HeaderMap::new(),
                        Box::pin(nanocode_sync::stream::once(async {
                            Ok(br#"{"error":{"message":"invalid telemetry request"}}"#.to_vec())
                        })),
                    ))
                }
            }
        })
    }
}

struct ProbeTool;

impl nanocode::FunctionHandler for ProbeTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async { Ok(Value::String("probe ok".to_owned())) })
    }
}

fn approx_eq(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= FLOAT_EPSILON
}

fn ns_to_ms(ns: u64) -> f64 {
    Duration::from_nanos(ns).as_secs_f64() * MS_PER_SECOND
}

fn synthetic_event(seq: u64, kind: AgentEventKind, payload: Value) -> Result<AgentEvent, String> {
    let payload = EventPayload::encode(&payload)
        .map_err(|error| format!("encode synthetic {kind:?}: {error}"))?;
    Ok(AgentEvent {
        protocol_version: 1,
        request_id: Arc::from("synthetic-tool-only"),
        seq,
        kind,
        payload,
    })
}

fn check_synthetic_turn_spans(first_event_ns: u64) -> Result<(), String> {
    let (built, spans) = capture_spans(|| -> Result<(), String> {
        let mut turn = TurnSpans::default();
        let events = [
            synthetic_event(1, AgentEventKind::RunStarted, json!({}))?,
            synthetic_event(
                2,
                AgentEventKind::ModelCallStarted,
                json!({"call_index": 1, "model": MODEL}),
            )?,
            synthetic_event(
                3,
                AgentEventKind::ToolCall,
                json!({"call_id": "call-1", "tool": TOOL_NAME}),
            )?,
            synthetic_event(
                4,
                AgentEventKind::ModelCallCompleted,
                json!({
                    "call_index": 1,
                    "model": MODEL,
                    "time_to_first_event_ns": first_event_ns,
                    "time_to_first_output_ns": Value::Null,
                    "usage": {
                        "input_tokens": 12,
                        "output_tokens": 5,
                        "input_tokens_details": {"cached_tokens": 3},
                    },
                }),
            )?,
            synthetic_event(
                5,
                AgentEventKind::ToolResult,
                json!({"call_id": "call-1", "status": "completed", "duration_ns": 1_000}),
            )?,
            synthetic_event(
                6,
                AgentEventKind::ModelCallStarted,
                json!({"call_index": 2, "model": MODEL}),
            )?,
            synthetic_event(
                7,
                AgentEventKind::ModelCallFailed,
                json!({
                    "call_index": 2,
                    "model": MODEL,
                    "time_to_first_event_ns": first_event_ns / 2,
                    "error": "stream broken",
                }),
            )?,
            synthetic_event(
                8,
                AgentEventKind::ModelCallStarted,
                json!({"call_index": 3, "model": MODEL}),
            )?,
            synthetic_event(
                9,
                AgentEventKind::ModelCallFailed,
                json!({
                    "call_index": 3,
                    "model": MODEL,
                    "error": "connect failed",
                }),
            )?,
            synthetic_event(
                10,
                AgentEventKind::RunCompleted,
                json!({"status": "completed"}),
            )?,
        ];
        for event in &events {
            turn.event(event, Some(SESSION));
        }
        Ok(())
    });
    built?;
    spans_ok(&spans, first_event_ns)
}

fn spans_ok(spans: &[RecordedSpan], first_event_ns: u64) -> Result<(), String> {
    let model_calls: Vec<&RecordedSpan> = spans
        .iter()
        .filter(|span| span.name == "nc.model_call")
        .collect();
    if model_calls.len() != 3 {
        return Err(format!(
            "synthetic TurnSpans emitted {} nc.model_call spans, expected 3",
            model_calls.len()
        ));
    }
    let tool_only = model_calls[0];
    if tool_only.f64("model_call.first_token_ms").is_some() {
        return Err("tool-call-only nc.model_call unexpectedly recorded first_token_ms".to_owned());
    }
    let expected_ms = ns_to_ms(first_event_ns);
    let actual_ms = tool_only.f64("model_call.first_event_ms").ok_or(
        "antigravity_first_event_latency_missing: tool-call-only nc.model_call omitted model_call.first_event_ms",
    )?;
    if !approx_eq(actual_ms, expected_ms) {
        return Err(format!(
            "tool-call-only nc.model_call recorded first_event_ms={actual_ms}, expected {expected_ms}"
        ));
    }
    if tool_only.u64("usage.input_tokens") != Some(12)
        || tool_only.u64("usage.output_tokens") != Some(5)
        || tool_only.u64("usage.cached_tokens") != Some(3)
    {
        return Err(format!(
            "tool-call-only nc.model_call recorded wrong usage fields: {:?}",
            tool_only.fields
        ));
    }
    let failed_with_ttfe = model_calls[1];
    let failed_expected = ns_to_ms(first_event_ns / 2);
    let failed_actual = failed_with_ttfe.f64("model_call.first_event_ms").ok_or(
        "antigravity_first_event_latency_missing: ModelCallFailed with time_to_first_event_ns omitted model_call.first_event_ms",
    )?;
    if !approx_eq(failed_actual, failed_expected) {
        return Err(format!(
            "ModelCallFailed recorded first_event_ms={failed_actual}, expected {failed_expected}"
        ));
    }
    if failed_with_ttfe.str("otel.status_code") != Some("ERROR") {
        return Err("ModelCallFailed nc.model_call did not set otel.status_code=ERROR".to_owned());
    }
    let failed_without_ttfe = model_calls[2];
    if failed_without_ttfe.f64("model_call.first_event_ms").is_some() {
        return Err(
            "ModelCallFailed without time_to_first_event_ns unexpectedly recorded model_call.first_event_ms"
                .to_owned(),
        );
    }
    if failed_without_ttfe.str("otel.status_code") != Some("ERROR") {
        return Err(
            "ModelCallFailed without time_to_first_event_ns did not set otel.status_code=ERROR"
                .to_owned(),
        );
    }
    Ok(())
}

async fn run_live_turn(
    media: &Media,
    first_ms: u64,
    second_ms: u64,
    limit: Option<u64>,
    blank_second: bool,
) -> Result<Vec<AgentEvent>, String> {
    let sender = TelemetrySender::new(ReplyPlan::ToolThenText {
        first_ms,
        second_ms,
        blank_second,
    });
    let (store, _facts) = media.open(Store::Kv).await?;
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL_NAME,
            "Telemetry probe tool",
            json!({"type": "object", "properties": {}}),
            Arc::new(ProbeTool),
        ))
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = runtime(
        Arc::clone(&sender) as Arc<dyn layer::Sender>,
        store,
        None,
        tools,
        true,
    )?;
    let (agent, mut events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    agent
        .set_auto_compact_token_limit(limit)
        .await
        .map_err(|error| format!("set compact limit: {error}"))?;
    let mut turn_spans = TurnSpans::default();
    let handle = agent
        .prompt(PromptRequest::new(PROMPT).request_id("antigravity-telemetry"))
        .await
        .map_err(|error| format!("admit: {error}"))?;
    let mut captured = Vec::new();
    let mut result_fut = pin!(handle.result());
    let outcome = loop {
        let mut recv_fut = pin!(events.recv());
        match select(result_fut.as_mut(), recv_fut.as_mut()).await {
            Either::Left((done, _)) => break done,
            Either::Right((Some(event), _)) => {
                turn_spans.event(&event, Some(SESSION));
                captured.push(event);
            }
            Either::Right((None, _)) => break result_fut.await,
        }
    };
    while let Some(event) = events.try_recv() {
        turn_spans.event(&event, Some(SESSION));
        captured.push(event);
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    let done = outcome.map_err(|error| format!("result: {error}"))?;
    if done.final_message != DONE {
        return Err(format!("expected {DONE:?}, got {:?}", done.final_message));
    }
    if done
        .usage()
        .is_none_or(|usage| usage.estimated_cost().is_some())
    {
        return Err("unpriced provider snapshot was billed as the requested model".to_owned());
    }
    Ok(captured)
}

async fn run_failed_call(media: &Media, delay_ms: u64) -> Result<(), String> {
    let sender = TelemetrySender::new(ReplyPlan::Fail { delay_ms });
    let (store, _facts) = media.open(Store::Kv).await?;
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = runtime(
        Arc::clone(&sender) as Arc<dyn layer::Sender>,
        store,
        None,
        tools,
        false,
    )?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("open failed-call agent: {error}"))?;
    let handle = agent
        .prompt(PromptRequest::new(PROMPT).request_id("antigravity-telemetry-fail"))
        .await
        .map_err(|error| format!("admit failed-call turn: {error}"))?;
    let outcome = handle.result().await;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown failed-call agent: {error}"))?;
    if outcome.is_ok() {
        return Err("expected failed Antigravity call to return an error".to_owned());
    }
    Ok(())
}

fn check_context_windows(events: &[AgentEvent], limit: Option<u64>) -> Result<(), String> {
    let profile = nanocode_backend_antigravity::Profile::for_model(MODEL);
    let window = nanocode_agent_core::events::ModelCallContextWindow {
        tokens: profile.context_window,
        auto_compact_token_limit: Some(limit.unwrap_or(profile.compaction_limit)),
    };
    let mut starts = 0;
    for event in events {
        let actual = event
            .model_call_context_window()
            .map_err(|error| format!("decode call context window: {error}"))?;
        let started = event.kind == AgentEventKind::ModelCallStarted;
        starts += usize::from(started);
        if actual != started.then_some(window) {
            return Err(format!(
                "antigravity_model_call_context_window_missing: {:?} reported {actual:?}, window {window:?}",
                event.kind
            ));
        }
    }
    if starts != 2 {
        return Err(format!("expected 2 ModelCallStarted events, got {starts}"));
    }
    Ok(())
}

fn check_reported_models(events: &[AgentEvent]) -> Result<(), String> {
    let completed: Vec<&AgentEvent> = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::ModelCallCompleted)
        .collect();
    if completed.len() != 2 {
        return Err(format!(
            "expected 2 ModelCallCompleted events, got {}",
            completed.len()
        ));
    }
    for (index, event) in completed.into_iter().enumerate() {
        let payload: Value = event
            .decode_payload()
            .map_err(|error| format!("decode completed payload: {error}"))?;
        let reported = event
            .model_call_reported_model()
            .map_err(|error| format!("decode reported_model: {error}"))?;
        let expected = (index == 0).then_some(REPORTED_MODEL);
        if payload["model"] != MODEL
            || reported.as_deref() != expected
            || payload.get("reported_model").is_some() != expected.is_some()
        {
            return Err(format!(
                "antigravity_reported_model_dropped: call {index} {payload}"
            ));
        }
    }
    Ok(())
}

fn check_live_spans(
    events: &[AgentEvent],
    spans: &[RecordedSpan],
    first_ms: u64,
    second_ms: u64,
) -> Result<(), String> {
    let completed_ttfe: Vec<(u64, Option<u64>)> = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::ModelCallCompleted)
        .map(|event| {
            let value: Value = serde_json::from_str(event.payload.get()).unwrap_or(Value::Null);
            (
                value["time_to_first_event_ns"].as_u64().unwrap_or(0),
                value["time_to_first_output_ns"].as_u64(),
            )
        })
        .collect();
    if completed_ttfe.len() != 2 {
        return Err(format!(
            "expected 2 ModelCallCompleted events, got {}",
            completed_ttfe.len()
        ));
    }
    let backend_spans: Vec<&RecordedSpan> = spans
        .iter()
        .filter(|span| span.name == "model.call" && span.target == "nanocode")
        .collect();
    if backend_spans.len() != 2 {
        return Err(format!(
            "antigravity_model_call_span_missing: expected 2 backend model.call spans, got {}",
            backend_spans.len()
        ));
    }
    let first_backend = backend_spans[0];
    let first_delay_ns = first_ms * NS_PER_MS;
    if first_backend.entries == 0 {
        return Err("backend model.call span 0 was never entered".to_owned());
    }
    if first_backend.str("session.id") != Some(SESSION)
        || first_backend.str("model") != Some(MODEL)
        || first_backend.str("reasoning.mode") != Some("standard")
        || first_backend.u64("model.call_index") != Some(0)
        || first_backend.u64("model.attempts") != Some(1)
        || first_backend.str("model.response.status") != Some("stop")
        || first_backend.u64("model.output.item_count") != Some(1)
        || first_backend.u64("model.tool_call_count") != Some(1)
        || first_backend.u64("input_tokens") != Some(1)
        || first_backend.u64("output_tokens") != Some(1)
        || first_backend.u64("total_tokens") != Some(2)
        || first_backend.str("status") != Some("completed")
        || first_backend.str("otel.status_code") != Some("OK")
    {
        return Err(format!(
            "tool-call-only backend model.call span had unexpected attributes: {:?}",
            first_backend.fields
        ));
    }
    let span0_ttfe = first_backend
        .u64("time_to_first_event_ns")
        .ok_or("tool-call-only backend model.call span omitted time_to_first_event_ns")?;
    let span0_dur = first_backend
        .u64("duration_ns")
        .ok_or("tool-call-only backend model.call span omitted duration_ns")?;
    if span0_ttfe < first_delay_ns || span0_ttfe > span0_dur || span0_ttfe != completed_ttfe[0].0 {
        return Err(format!(
            "tool-call-only backend model.call span time_to_first_event_ns={span0_ttfe} duration={span0_dur} event={} delay={first_delay_ns}",
            completed_ttfe[0].0
        ));
    }
    if first_backend.u64("time_to_first_output_ns").is_some() || completed_ttfe[0].1.is_some() {
        return Err(
            "tool-call-only backend model.call span unexpectedly recorded time_to_first_output_ns"
                .to_owned(),
        );
    }

    let second_backend = backend_spans[1];
    let second_delay_ns = second_ms * NS_PER_MS;
    if second_backend.entries == 0
        || second_backend.u64("model.call_index") != Some(1)
        || second_backend.u64("model.tool_call_count") != Some(0)
        || second_backend.str("status") != Some("completed")
        || second_backend.str("otel.status_code") != Some("OK")
    {
        return Err(format!(
            "text backend model.call span had unexpected attributes: {:?}",
            second_backend.fields
        ));
    }
    let span1_ttfe = second_backend
        .u64("time_to_first_event_ns")
        .ok_or("text backend model.call span omitted time_to_first_event_ns")?;
    let span1_ttfo = second_backend
        .u64("time_to_first_output_ns")
        .ok_or("text backend model.call span omitted time_to_first_output_ns")?;
    let span1_dur = second_backend
        .u64("duration_ns")
        .ok_or("text backend model.call span omitted duration_ns")?;
    if span1_ttfe < second_delay_ns
        || span1_ttfe > span1_dur
        || span1_ttfe != completed_ttfe[1].0
        || Some(span1_ttfo) != completed_ttfe[1].1
    {
        return Err(format!(
            "text backend model.call span timing mismatch: ttfe={span1_ttfe} ttfo={span1_ttfo} dur={span1_dur} event={:?}",
            completed_ttfe[1]
        ));
    }

    let nc_spans: Vec<&RecordedSpan> = spans
        .iter()
        .filter(|span| span.name == "nc.model_call" && span.target == "nanocode")
        .collect();
    if nc_spans.len() != 2 {
        return Err(format!(
            "expected 2 nc.model_call spans from live TurnSpans, got {}",
            nc_spans.len()
        ));
    }
    if nc_spans[0].f64("model_call.first_token_ms").is_some() {
        return Err(
            "live tool-call-only nc.model_call unexpectedly recorded model_call.first_token_ms"
                .to_owned(),
        );
    }
    let nc0_ttfe_ms = nc_spans[0].f64("model_call.first_event_ms").ok_or(
        "antigravity_first_event_latency_missing: live tool-call-only nc.model_call omitted model_call.first_event_ms",
    )?;
    if !approx_eq(nc0_ttfe_ms, ns_to_ms(completed_ttfe[0].0)) {
        return Err(format!(
            "live tool-call-only nc.model_call first_event_ms={nc0_ttfe_ms}, expected {}",
            ns_to_ms(completed_ttfe[0].0)
        ));
    }
    let nc1_ttft_ms = nc_spans[1]
        .f64("model_call.first_token_ms")
        .ok_or("live text nc.model_call omitted model_call.first_token_ms")?;
    if nc1_ttft_ms < second_ms as f64 {
        return Err(format!(
            "live text nc.model_call first_token_ms={nc1_ttft_ms} < delay {second_ms}"
        ));
    }
    let nc1_ttfe_ms = nc_spans[1].f64("model_call.first_event_ms").ok_or(
        "antigravity_first_event_latency_missing: live text nc.model_call omitted model_call.first_event_ms",
    )?;
    if !approx_eq(nc1_ttfe_ms, ns_to_ms(completed_ttfe[1].0)) {
        return Err(format!(
            "live text nc.model_call first_event_ms={nc1_ttfe_ms}, expected {}",
            ns_to_ms(completed_ttfe[1].0)
        ));
    }
    Ok(())
}

fn check_failed_spans(spans: &[RecordedSpan], delay_ms: u64) -> Result<(), String> {
    let backend_spans: Vec<&RecordedSpan> = spans
        .iter()
        .filter(|span| span.name == "model.call" && span.target == "nanocode")
        .collect();
    if backend_spans.len() != 1 {
        return Err(format!(
            "antigravity_model_call_span_missing: expected 1 failed backend model.call span, got {}",
            backend_spans.len()
        ));
    }
    let failed = backend_spans[0];
    let duration_ns = failed
        .u64("duration_ns")
        .ok_or("failed backend model.call span omitted duration_ns")?;
    if failed.entries == 0
        || failed.str("status") != Some("failed")
        || failed.str("otel.status_code") != Some("ERROR")
        || duration_ns < delay_ms * NS_PER_MS
    {
        return Err(format!(
            "failed backend model.call span had unexpected attributes: {:?}",
            failed.fields
        ));
    }
    Ok(())
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let mut rng = Rng::derive(seed, "antigravity telemetry");
    let profile = nanocode_backend_antigravity::Profile::for_model(MODEL);
    let limit = seed
        .is_multiple_of(2)
        .then_some(profile.compaction_limit / 2);
    let first_ms = DELAY_MIN_MS + rng.below(DELAY_RANGE_MS);
    let second_ms = DELAY_MIN_MS + rng.below(DELAY_RANGE_MS);
    let fail_ms = DELAY_MIN_MS + rng.below(DELAY_RANGE_MS);
    let synthetic_ns = (DELAY_MIN_MS + rng.below(DELAY_RANGE_MS)) * NS_PER_MS + 345_678;
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let mut wrong = Vec::new();
    let mut calls = 0_u64;

    let ((ended, result), spans) = capture_spans(|| {
        epoch(
            seed,
            &clock,
            "antigravity telemetry live",
            run_live_turn(&media, first_ms, second_ms, limit, !seed.is_multiple_of(2)),
        )
    });
    match (ended, result) {
        (Ended::Finished, Some(Ok(events))) => {
            calls += 2;
            if let Err(error) = check_live_spans(&events, &spans, first_ms, second_ms) {
                wrong.push(error);
            }
            if let Err(error) = check_context_windows(&events, limit) {
                wrong.push(error);
            }
            if let Err(error) = check_reported_models(&events) {
                wrong.push(error);
            }
        }
        (Ended::Finished, Some(Err(error))) => wrong.push(format!("telemetry live: {error}")),
        (ended, _) => wrong.push(format!("telemetry live ended {ended:?}")),
    }

    let fail_media = super::media(seed.wrapping_add(1), &clock);
    let ((ended, result), spans) = capture_spans(|| {
        epoch(
            seed,
            &clock,
            "antigravity telemetry fail",
            run_failed_call(&fail_media, fail_ms),
        )
    });
    match (ended, result) {
        (Ended::Finished, Some(Ok(()))) => {
            calls += 1;
            if let Err(error) = check_failed_spans(&spans, fail_ms) {
                wrong.push(error);
            }
        }
        (Ended::Finished, Some(Err(error))) => wrong.push(format!("telemetry fail: {error}")),
        (ended, _) => wrong.push(format!("telemetry fail ended {ended:?}")),
    }

    if let Err(error) = check_synthetic_turn_spans(synthetic_ns) {
        wrong.push(error);
    }

    (calls, wrong)
}
