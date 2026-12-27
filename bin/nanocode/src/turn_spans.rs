use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
};

use nanocode::agent::events::{AgentEvent, AgentEventKind};
use nanocode_platform::{Duration, Instant};
use nanocode_trace::{Span, field::Empty};
use serde_json::Value;

const MS_PER_SECOND: f64 = 1_000.0;

static OMIT_FIRST_EVENT: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
pub fn set_omit_first_event(omit: bool) {
    OMIT_FIRST_EVENT.store(omit, Ordering::SeqCst);
}

#[derive(Default)]
pub struct TurnSpans {
    turn: Option<Span>,
    model: Option<(Span, Instant, bool)>,
    tools: HashMap<String, Span>,
    model_calls: u64,
    tool_calls: u64,
    steers: u64,
}

impl TurnSpans {
    pub fn begin(&mut self, request_id: &str, session_id: Option<&str>) -> Span {
        self.finish(None);
        let span = nanocode_trace::info_span!(
            target: "nanocode",
            "nc.turn",
            turn.request_id = request_id,
            session.id = session_id.unwrap_or_default(),
            turn.outcome = Empty,
            turn.model_calls = Empty,
            turn.tool_calls = Empty,
            turn.steers = Empty,
            otel.status_code = Empty,
        );
        if !span.is_disabled() {
            self.turn = Some(span.clone());
        }
        span
    }

    pub fn event(&mut self, event: &AgentEvent, session_id: Option<&str>) {
        if self.turn.is_none() {
            if event.kind != AgentEventKind::RunStarted
                || !nanocode_trace::enabled!(target: "nanocode", nanocode_trace::Level::INFO)
            {
                return;
            }
            let span = self.begin(&event.request_id, session_id);
            if span.is_disabled() {
                return;
            }
        }
        let Some(turn) = self.turn.clone() else {
            return;
        };
        match event.kind {
            AgentEventKind::ModelCallStarted => {
                let payload = payload(event);
                let span = nanocode_trace::info_span!(
                    target: "nanocode",
                    parent: &turn,
                    "nc.model_call",
                    model = payload["model"].as_str().unwrap_or_default(),
                    model_call.index = payload["call_index"].as_u64(),
                    model_call.first_token_ms = Empty,
                    model_call.first_event_ms = Empty,
                    usage.input_tokens = Empty,
                    usage.output_tokens = Empty,
                    usage.cached_tokens = Empty,
                    otel.status_code = Empty,
                );
                self.model = Some((span, nanocode_platform::now(), false));
            }
            AgentEventKind::AssistantDelta | AgentEventKind::ReasoningSummaryDelta => {
                if let Some((span, started, seen)) = &mut self.model
                    && !*seen
                {
                    *seen = true;
                    span.record(
                        "model_call.first_token_ms",
                        nanocode_platform::elapsed(*started).as_secs_f64() * MS_PER_SECOND,
                    );
                }
            }
            AgentEventKind::ModelCallCompleted | AgentEventKind::ModelCallFailed => {
                self.model_calls += 1;
                if let Some((span, _, _)) = self.model.take() {
                    let payload = payload(event);
                    if !OMIT_FIRST_EVENT.load(Ordering::Relaxed)
                        && let Some(first_event_ns) = payload["time_to_first_event_ns"].as_u64()
                    {
                        span.record(
                            "model_call.first_event_ms",
                            Duration::from_nanos(first_event_ns).as_secs_f64() * MS_PER_SECOND,
                        );
                    }
                    let usage = &payload["usage"];
                    span.record("usage.input_tokens", usage["input_tokens"].as_u64());
                    span.record("usage.output_tokens", usage["output_tokens"].as_u64());
                    span.record(
                        "usage.cached_tokens",
                        usage["input_tokens_details"]["cached_tokens"].as_u64(),
                    );
                    if event.kind == AgentEventKind::ModelCallFailed {
                        span.record("otel.status_code", "ERROR");
                    }
                }
            }
            AgentEventKind::ToolCall => {
                let payload = payload(event);
                self.tool_calls += 1;
                let call_id = payload["call_id"].as_str().unwrap_or_default().to_owned();
                let parent = payload["parent_call_id"]
                    .as_str()
                    .or_else(|| call_id.rsplit_once('/').map(|(parent, _)| parent))
                    .and_then(|parent| self.tools.get(parent))
                    .unwrap_or(&turn);
                let span = nanocode_trace::info_span!(
                    target: "nanocode",
                    parent: parent,
                    "nc.tool_call",
                    tool.name = payload["tool"].as_str().unwrap_or_default(),
                    tool.call_id = call_id.as_str(),
                    tool.status = Empty,
                    tool.duration_ns = Empty,
                    otel.status_code = Empty,
                );
                self.tools.insert(call_id, span);
            }
            AgentEventKind::ToolResult => {
                let payload = payload(event);
                if let Some(span) = payload["call_id"]
                    .as_str()
                    .and_then(|call_id| self.tools.remove(call_id))
                {
                    let status = payload["status"].as_str().unwrap_or_default();
                    span.record("tool.status", status);
                    span.record("tool.duration_ns", payload["duration_ns"].as_u64());
                    if status != "completed" {
                        span.record("otel.status_code", "ERROR");
                    }
                }
            }
            AgentEventKind::RunSteered => {
                self.steers += 1;
                nanocode_trace::info!(target: "nanocode", parent: &turn, "steer delivered");
            }
            AgentEventKind::RunCompleted | AgentEventKind::RunFailed => {
                let payload = payload(event);
                let status = payload["status"].as_str().unwrap_or("failed").to_owned();
                self.finish(Some(&status));
            }
            _ => {}
        }
    }

    fn finish(&mut self, outcome: Option<&str>) {
        self.model = None;
        self.tools.clear();
        let counts = (
            std::mem::take(&mut self.model_calls),
            std::mem::take(&mut self.tool_calls),
            std::mem::take(&mut self.steers),
        );
        let Some(turn) = self.turn.take() else {
            return;
        };
        let Some(outcome) = outcome else {
            turn.record("turn.outcome", "superseded");
            return;
        };
        turn.record("turn.outcome", outcome);
        turn.record("turn.model_calls", counts.0);
        turn.record("turn.tool_calls", counts.1);
        turn.record("turn.steers", counts.2);
        if outcome != "completed" {
            turn.record("otel.status_code", "ERROR");
        }
    }
}

fn payload(event: &AgentEvent) -> Value {
    serde_json::from_str(event.payload.get()).unwrap_or(Value::Null)
}
