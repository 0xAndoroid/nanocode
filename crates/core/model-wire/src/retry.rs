mod failure;

use crate::sse::SseDecoder;
use crate::types::{PiContent, PiModelResponse};
pub(crate) use failure::Problem;
pub use failure::{Cause, ProviderFailure, context_overflow};
use nanocode_agent_core::events::{
    AgentEventKind, AgentEventPublisher, AssistantTextBlockEnd, StreamStart, WithheldToolInput,
};
use nanocode_agent_core::{NanocodeError, Result};
use nanocode_http::layer::{Request, Response, Sender, retry};
use nanocode_sync::StreamExt;
use nanocode_types::events::EventPayload;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

const MAX_RETRIES: u32 = 6;
const RETRY_BASE_MS: u64 = 500;
const RETRY_CAP_MS: u64 = 30_000;
const MAX_DIAGNOSTIC_CHARS: usize = 500;

pub(crate) fn capture_model(report: &mut Option<String>, model: &Value) {
    if let Some(name) = model
        .as_str()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        *report = Some(name.to_owned());
    }
}

#[derive(Default)]
struct TextBlock {
    closed: Vec<String>,
    interrupted: String,
}

pub struct Call<'a> {
    pub(crate) index: u32,
    pub(crate) events: &'a AgentEventPublisher,
    pub(crate) model: &'a str,
    reasoning_mode: &'a str,
    effort: &'a str,
    request_started: nanocode_platform::Instant,
    started: Option<nanocode_platform::Instant>,
    retries: u32,
    first_event: Option<Duration>,
    pub(crate) upstream_provider: Option<String>,
    reported_service_tier: Option<String>,
    pub(crate) reported_usage: Option<Value>,
    reasoning_started: bool,
    blocks: Vec<TextBlock>,
    ordinal: usize,
    text: String,
    matching: Vec<usize>,
    pub(crate) withheld_input: WithheldToolInput,
    unreported: Option<&'a AtomicU32>,
    api_key: Option<String>,
    diagnostic: Option<String>,
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        self.fail(false);
    }
}

impl<'a> Call<'a> {
    pub fn new(
        index: u32,
        events: &'a AgentEventPublisher,
        model: &'a str,
        reasoning_mode: &'a str,
        effort: &'a str,
    ) -> Self {
        let request_started = nanocode_platform::now();
        Self {
            index,
            events,
            model,
            reasoning_mode,
            effort,
            request_started,
            started: None,
            retries: 0,
            first_event: None,
            upstream_provider: None,
            reported_service_tier: None,
            reported_usage: None,
            reasoning_started: false,
            blocks: Vec::new(),
            ordinal: 0,
            text: String::new(),
            matching: Vec::new(),
            withheld_input: WithheldToolInput::since(request_started),
            unreported: None,
            api_key: None,
            diagnostic: None,
        }
    }

    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn model(&self) -> &'a str {
        self.model
    }

    #[must_use]
    pub const fn counting(mut self, unreported: &'a AtomicU32) -> Self {
        self.unreported = Some(unreported);
        self
    }

    fn reported(&self) {
        if let Some(unreported) = self.unreported {
            unreported.fetch_sub(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn capture_service_tier(&mut self, response: &Value) {
        capture_model(&mut self.reported_service_tier, &response["service_tier"]);
    }

    pub(crate) fn tool_input(&mut self, id: &str, tool: &str) {
        let _ = self
            .withheld_input
            .signal(self.events, self.index, id, tool);
    }

    fn publish(&self, kind: AgentEventKind, payload: Value) {
        if let Ok(payload) = EventPayload::encode(&payload) {
            let _ = self.events.publish_next(kind, payload);
        }
    }

    pub fn ensure_started(&mut self) {
        if self.started.is_none() {
            self.started = Some(nanocode_platform::now());
            self.publish(
                AgentEventKind::ModelCallStarted,
                json!({
                    "call_index": self.index,
                    "model": self.model,
                    "reasoning_mode": self.reasoning_mode,
                    "effort": self.effort,
                }),
            );
        }
    }

    pub fn fail(&mut self, preempted: bool) {
        let Some(started) = self.started.take() else {
            return;
        };
        let error = match self.diagnostic.take() {
            Some(message) => format!("Model call failed: {message}"),
            None => "Model call failed".to_owned(),
        };
        let mut payload = json!({
            "call_index": self.index,
            "model": self.model,
            "duration_ns": nanocode_platform::elapsed(started).as_nanos(),
            "error": error,
        });
        if preempted {
            payload["preempted"] = Value::Bool(true);
        }
        self.publish(AgentEventKind::ModelCallFailed, payload);
    }

    pub fn complete(&mut self, response: PiModelResponse) -> Result<PiModelResponse> {
        let response = self.finish(response)?;
        let refusal = response
            .stop_reason
            .as_deref()
            .is_some_and(|reason| reason.eq_ignore_ascii_case("refusal"))
            .then(|| self.failure(Problem::new(Cause::Refused)));
        match refusal {
            Some(error) => Err(error),
            None => Ok(response),
        }
    }

    pub(crate) fn finish(&mut self, response: PiModelResponse) -> Result<PiModelResponse> {
        let Some(started) = self.started.take() else {
            return Err(NanocodeError::InvalidAttemptState {
                detail: "Pi call completed before start",
            });
        };
        let duration = nanocode_platform::elapsed(started);
        let mut payload = json!({
            "call_index": self.index,
            "model": self.model,
            "attempt": self.attempt(),
            "connection_generation": 0,
            "status": response.stop_reason.as_deref().unwrap_or("unknown"),
            "duration_ns": duration.as_nanos(),
            "tool_calls": response.content.iter().filter(|item| matches!(item, PiContent::ToolCall { .. })).count(),
        });
        if let Some(first) = self.first_event {
            payload["time_to_first_event_ns"] = json!(first.as_nanos());
        }
        if let Some(usage) = self
            .reported_usage
            .take()
            .or_else(|| (!response.usage.is_zero()).then(|| response.usage.event_usage()))
        {
            if (usage["input_tokens"].is_u64() && usage["output_tokens"].is_u64())
                || crate::sim::mutated(crate::sim::Mutation::ChatUsageAssumed)
            {
                self.reported();
            }
            payload["usage"] = usage;
        }
        if let Some(tier) = &self.reported_service_tier {
            payload["reported_service_tier"] = json!(tier);
        }
        if let Some(reported_model) = response.reported_model.as_deref().filter(|name| {
            !name.trim().is_empty()
                && !crate::sim::mutated(crate::sim::Mutation::ReportedModelDropped)
        }) {
            payload["reported_model"] = json!(reported_model);
        }
        if let Some(provider) = &self.upstream_provider {
            payload["upstream_provider"] = json!(provider);
        }
        self.publish(AgentEventKind::ModelCallCompleted, payload);
        Ok(response)
    }

    fn publish_start(&self, kind: AgentEventKind) {
        if let Ok(payload) = EventPayload::encode(&StreamStart {
            model_call_index: self.index,
        }) {
            let _ = self.events.publish_next(kind, payload);
        }
    }

    pub(crate) fn stream_event(&mut self) {
        if self.first_event.is_none() {
            self.first_event = self.started.map(nanocode_platform::elapsed);
            self.publish_start(AgentEventKind::ModelResponseStarted);
        }
    }

    pub(crate) fn start_reasoning(&mut self) {
        if !self.reasoning_started {
            self.reasoning_started = true;
            self.publish_start(AgentEventKind::ReasoningStarted);
        }
    }

    pub(crate) fn text_delta(&mut self, delta: &str) {
        let start = self.text.len();
        if start == 0 {
            if self.ordinal == self.blocks.len() {
                self.blocks.push(TextBlock::default());
            }
            self.matching.clear();
            let block = &self.blocks[self.ordinal];
            self.matching.extend(0..block.closed.len());
            if !block.interrupted.is_empty() {
                self.matching.push(block.closed.len());
            }
        }
        self.text.push_str(delta);
        if self.matching.is_empty() {
            self.publish_delta(delta);
            return;
        }
        let block = &self.blocks[self.ordinal];
        self.matching.retain(|&index| {
            block
                .closed
                .get(index)
                .unwrap_or(&block.interrupted)
                .get(start..)
                .is_some_and(|tail| tail.starts_with(delta))
        });
        if self.matching.is_empty() {
            self.publish_delta(
                self.text
                    .strip_prefix(&block.interrupted)
                    .unwrap_or(&self.text),
            );
        }
    }

    fn publish_delta(&self, text: &str) {
        if !text.is_empty()
            && let Ok(payload) =
                EventPayload::encode(&crate::types::delta_payload(self.index, text))
        {
            let _ = self
                .events
                .publish_next(AgentEventKind::AssistantDelta, payload);
        }
    }

    pub(crate) fn end_text(&mut self) {
        if self.text.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.text);
        let ordinal = self.ordinal;
        self.ordinal += 1;
        let block = &self.blocks[ordinal];
        if block.closed.contains(&text) {
            return;
        }
        if !self.matching.is_empty() {
            self.publish_delta(text.strip_prefix(&block.interrupted).unwrap_or(&text));
        }
        self.blocks[ordinal].interrupted.clear();
        self.blocks[ordinal].closed.push(text);
        if let Ok(payload) = EventPayload::encode(&AssistantTextBlockEnd {
            model_call_index: self.index,
            item_id: None,
            phase: None,
        }) {
            let _ = self
                .events
                .publish_next(AgentEventKind::AssistantTextBlockEnd, payload);
        }
    }

    const fn attempt(&self) -> u32 {
        self.retries + 1
    }

    fn next_delay(&mut self, server_delay: Option<Duration>) -> Option<Duration> {
        if self.retries == MAX_RETRIES {
            return None;
        }
        self.retries += 1;
        let backoff = retry::jittered_backoff(RETRY_BASE_MS, self.retries, RETRY_CAP_MS);
        Some(server_delay.map_or(backoff, |delay| {
            delay.max(backoff).min(Duration::from_secs(60))
        }))
    }

    pub(crate) fn failure(&mut self, mut problem: Problem) -> NanocodeError {
        self.diagnostic = problem
            .diagnostic(self.api_key.as_deref())
            .map(|message| message.chars().take(MAX_DIAGNOSTIC_CHARS).collect());
        problem.failure(
            self.attempt(),
            nanocode_platform::elapsed(self.request_started),
        )
    }

    pub(crate) async fn send(
        &mut self,
        sender: &dyn Sender,
        request: Request,
        api_key: Option<&str>,
    ) -> Result<Option<Response>> {
        self.api_key = api_key.map(str::to_owned);
        self.ensure_started();
        let gated = self.events.attempt_gate().is_some()
            && !crate::sim::mutated(crate::sim::Mutation::AttemptUngated);
        if gated && !self.events.before_attempt().await {
            return Err(NanocodeError::InvalidAttemptState {
                detail: "host did not admit the attempt",
            });
        }
        if let Some(unreported) = self.unreported {
            unreported.fetch_add(1, Ordering::AcqRel);
        }
        let sent = if gated {
            sender.send_once(request)
        } else {
            sender.send(request)
        };
        let Ok(response) = sent.await else {
            self.retry("transport", Problem::new(Cause::Transport))
                .await?;
            return Ok(None);
        };
        let status = response.status.as_u16();
        if response.status.is_success() || (!gated && status < 400) {
            return Ok(Some(response));
        }
        self.reported();
        let mut bytes = Vec::new();
        let mut body = response.body;
        while let Some(Ok(chunk)) = body.next().await {
            bytes.extend_from_slice(&chunk);
        }
        let problem = Problem::http(status, &String::from_utf8_lossy(&bytes), &response.headers);
        self.retry("http", problem).await?;
        Ok(None)
    }

    pub(crate) async fn read_stream(
        &mut self,
        response: Response,
        consume: impl FnMut(&str, bool, &mut Self) -> std::result::Result<(), Problem>,
    ) -> Result<bool> {
        self.read_stream_until(response, None, consume).await
    }

    pub(crate) async fn read_stream_until(
        &mut self,
        response: Response,
        terminator: Option<&str>,
        mut consume: impl FnMut(&str, bool, &mut Self) -> std::result::Result<(), Problem>,
    ) -> Result<bool> {
        let (_, _, mut body, mut hook) = response.into_parts();
        let mut decoder = SseDecoder::default();
        loop {
            let (frames, trailing) = match body.next().await {
                Some(Ok(bytes)) => (decoder.push(&bytes), false),
                Some(Err(_))
                    if terminator.is_some()
                        && !crate::sim::mutated(crate::sim::Mutation::ChatResetAsEof) =>
                {
                    drop(body);
                    self.retry_cut().await?;
                    return Ok(false);
                }
                Some(Err(_)) | None => (decoder.finish(), true),
            };
            for frame in frames {
                frame.observe(&mut hook).await?;
                if terminator == Some(frame.data().trim()) {
                    return Ok(true);
                }
                self.stream_event();
                if let Err(problem) = consume(frame.data(), trailing, self) {
                    drop(body);
                    self.retry("stream", problem).await?;
                    return Ok(false);
                }
            }
            if trailing {
                return Ok(true);
            }
        }
    }

    pub(crate) async fn retry_cut(&mut self) -> Result<()> {
        self.retry("incomplete_stream", Problem::new(Cause::Interrupted))
            .await
    }

    pub async fn retry_empty(&mut self) -> Result<()> {
        self.retry("empty_response", Problem::new(Cause::Empty))
            .await
    }

    async fn retry(&mut self, class: &str, problem: Problem) -> Result<()> {
        let attempt = self.attempt();
        if !problem.transient() {
            return Err(self.failure(problem));
        }
        let Some(delay) = self.next_delay(problem.retry_after) else {
            return Err(self.failure(problem));
        };
        if !self.text.is_empty() && self.matching.is_empty() {
            self.blocks[self.ordinal].interrupted = std::mem::take(&mut self.text);
        }
        self.text.clear();
        self.ordinal = 0;
        self.first_event = None;
        self.upstream_provider = None;
        self.reported_service_tier = None;
        self.reported_usage = None;
        self.reasoning_started = false;
        if crate::sim::mutated(crate::sim::Mutation::ReplayTextBlock) {
            self.blocks.clear();
        }
        self.ensure_started();
        self.publish(
            AgentEventKind::ModelAttemptRetrying,
            json!({
                "model_call_index": self.index,
                "error_class": class,
                "attempt": attempt,
                "next_attempt": self.attempt(),
                "max_attempts": MAX_RETRIES + 1,
                "delay_ns": delay.as_nanos(),
                "error": problem.to_string(),
            }),
        );
        nanocode_platform::sleep(delay).await;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn assert_withheld_input(events: &mut nanocode_agent_core::AgentEvents, id: &str) {
    let event = events
        .try_recv()
        .expect("the withheld argument is signalled");
    assert_eq!(event.kind, AgentEventKind::ToolInputDelta);
    let input: Value = event.decode_payload().unwrap();
    assert_eq!(input["call_id"], id);
    assert_eq!(input["tool"], "probe");
    assert_eq!(input["text"], "");
    assert!(events.try_recv().is_none(), "one signal per interval");
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_http::header::HeaderMap;
    use nanocode_http::layer::{BoxFuture, Error, RequestBody, Response};
    use nanocode_http::{Method, StatusCode};

    struct Rejecting(String);

    impl Sender for Rejecting {
        fn send(&self, _: Request) -> BoxFuture<'_, std::result::Result<Response, Error>> {
            let body = self.0.clone().into_bytes();
            Box::pin(async move {
                Ok(Response::new(
                    StatusCode::BAD_REQUEST,
                    HeaderMap::default(),
                    Box::pin(nanocode_sync::stream::iter([Ok(body)])),
                ))
            })
        }
    }

    #[test]
    fn failed_call_event_keeps_the_capped_provider_message_without_the_key() {
        let (publisher, mut events) = AgentEventPublisher::channel("test");
        let rejected = format!("bad tool schema for sk-secret {}", "x".repeat(1_000));
        let request = Request {
            method: Method::POST,
            url: "https://provider.test".to_owned(),
            headers: HeaderMap::default(),
            body: RequestBody::from(Vec::new()),
        };
        let mut call = Call::new(0, &publisher, "test", "disabled", "none");
        let sent = nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(call.send(&Rejecting(rejected), request, Some("sk-secret")));
        let Err(error) = sent else {
            panic!("the provider rejected the request");
        };
        assert!(!error.to_string().contains("bad tool schema"));
        drop(call);
        let failed = std::iter::from_fn(|| events.try_recv())
            .find(|event| event.kind == AgentEventKind::ModelCallFailed)
            .expect("a failed call event");
        let payload: Value = failed.decode_payload().unwrap();
        let message = payload["error"]
            .as_str()
            .and_then(|error| error.strip_prefix("Model call failed: "))
            .expect("the provider message");
        assert!(message.starts_with("bad tool schema for [REDACTED] x"));
        assert_eq!(message.chars().count(), MAX_DIAGNOSTIC_CHARS);
    }
}
