use crate::types::{PiContent, PiModelResponse, ProviderKind};
use nanocode_agent_core::events::{
    AgentEventKind, AgentEventPublisher, AssistantTextBlockEnd, StreamStart,
};
use nanocode_agent_core::{NanocodeError, Result};
use nanocode_http::layer::{Body, Error as HttpError, Request, Sender, retry};
use nanocode_sync::StreamExt;
use nanocode_types::events::EventPayload;
use serde_json::{Value, json};
use std::time::Duration;

const MAX_RETRIES: u32 = 6;
const RETRY_BASE_MS: u64 = 500;
const RETRY_CAP_MS: u64 = 30_000;

#[derive(Default)]
struct TextBlock {
    closed: Vec<String>,
    interrupted: String,
}

pub(crate) struct Call<'a> {
    pub(crate) index: u32,
    pub(crate) events: &'a AgentEventPublisher,
    model: &'a str,
    reasoning_mode: &'a str,
    effort: &'a str,
    started: Option<nanocode_platform::Instant>,
    retries: u32,
    first_event: Option<Duration>,
    reasoning_started: bool,
    blocks: Vec<TextBlock>,
    ordinal: usize,
    text: String,
    matching: Vec<usize>,
}

impl Drop for Call<'_> {
    fn drop(&mut self) {
        self.fail(false);
    }
}

impl<'a> Call<'a> {
    pub(crate) const fn new(
        index: u32,
        events: &'a AgentEventPublisher,
        model: &'a str,
        reasoning_mode: &'a str,
        effort: &'a str,
    ) -> Self {
        Self {
            index,
            events,
            model,
            reasoning_mode,
            effort,
            started: None,
            retries: 0,
            first_event: None,
            reasoning_started: false,
            blocks: Vec::new(),
            ordinal: 0,
            text: String::new(),
            matching: Vec::new(),
        }
    }

    fn publish(&self, kind: AgentEventKind, payload: Value) {
        if let Ok(payload) = EventPayload::encode(&payload) {
            let _ = self.events.publish_next(kind, payload);
        }
    }

    pub(crate) fn ensure_started(&mut self) {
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

    pub(crate) fn fail(&mut self, preempted: bool) {
        let Some(started) = self.started.take() else {
            return;
        };
        let mut payload = json!({
            "call_index": self.index,
            "model": self.model,
            "duration_ns": nanocode_platform::elapsed(started).as_nanos(),
            "error": "Pi model call failed",
        });
        if preempted {
            payload["preempted"] = Value::Bool(true);
        }
        self.publish(AgentEventKind::ModelCallFailed, payload);
    }

    pub(crate) fn complete(&mut self, response: &PiModelResponse, model: Option<&str>) {
        let Some(started) = self.started.take() else {
            return;
        };
        let duration = nanocode_platform::elapsed(started);
        let payload = json!({
            "call_index": self.index,
            "model": response.reported_model.as_deref().or(model).unwrap_or(self.model),
            "attempt": self.attempt(),
            "connection_generation": 0,
            "status": response.stop_reason.as_deref().unwrap_or("unknown"),
            "duration_ns": duration.as_nanos(),
            "time_to_first_event_ns": self.first_event.unwrap_or(duration).as_nanos(),
            "tool_calls": response.content.iter().filter(|item| matches!(item, PiContent::ToolCall { .. })).count(),
            "usage": response.usage.event_usage(),
        });
        self.publish(AgentEventKind::ModelCallCompleted, payload);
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

    pub(crate) async fn send(
        &mut self,
        sender: &dyn Sender,
        request: Request,
        provider: ProviderKind,
        api_key: Option<&str>,
    ) -> Result<Option<Body>> {
        let (name, operation) = match provider {
            ProviderKind::OpenAi => ("OpenAI", "responses"),
            ProviderKind::Anthropic => ("Anthropic", "messages"),
            ProviderKind::Google => ("Google", "generateContent"),
        };
        self.ensure_started();
        let response = match sender.send(request).await {
            Ok(response) => response,
            Err(error) => {
                let summary = format!("Pi {name} request failed");
                self.retry("transport", &summary, Some(error.detail()), None)
                    .await?;
                return Ok(None);
            }
        };
        let status = response.status.as_u16();
        if status < 400 {
            return Ok(Some(response.body));
        }
        let server_delay = retry::retry_after(&response.headers);
        let should_retry = retry::should_retry(&response.headers);
        let mut bytes = Vec::new();
        let mut body = response.body;
        while let Some(chunk) = body.next().await {
            if let Ok(chunk) = chunk {
                bytes.extend_from_slice(&chunk);
            }
        }
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(secret) = api_key.filter(|s| !s.is_empty()) {
            text = text.replace(secret, "[REDACTED]");
        }
        let summary = format!("Pi {name} {operation} answered {status}");
        let detail = text.chars().take(500).collect::<String>();
        if !should_retry.unwrap_or_else(|| retry::retryable_status_with_body(status, &text)) {
            return Err(NanocodeError::InvalidRequest(format!(
                "{summary}: {detail}"
            )));
        }
        self.retry("http", &summary, Some(&detail), server_delay)
            .await?;
        Ok(None)
    }

    pub(crate) async fn retry_cut(&mut self, reason: &str, error: Option<HttpError>) -> Result<()> {
        self.retry(
            "incomplete_stream",
            reason,
            error.as_ref().map(HttpError::detail),
            None,
        )
        .await
    }

    pub(crate) async fn retry_empty(&mut self, reason: &str) -> Result<()> {
        self.retry("empty_response", reason, None, None).await
    }

    async fn retry(
        &mut self,
        class: &str,
        summary: &str,
        detail: Option<&str>,
        server_delay: Option<Duration>,
    ) -> Result<()> {
        if !self.text.is_empty() && self.matching.is_empty() {
            self.blocks[self.ordinal].interrupted = std::mem::take(&mut self.text);
        }
        self.text.clear();
        self.ordinal = 0;
        self.first_event = None;
        self.reasoning_started = false;
        if crate::sim::mutated(crate::sim::Mutation::ReplayTextBlock) {
            self.blocks.clear();
        }
        let attempt = self.attempt();
        let Some(delay) = self.next_delay(server_delay) else {
            let detail = detail.map(|text| format!(": {text}")).unwrap_or_default();
            return Err(NanocodeError::InvalidRequest(format!(
                "{summary}{detail} after {attempt} attempts"
            )));
        };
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
                "error": summary,
            }),
        );
        nanocode_platform::sleep(delay).await;
        Ok(())
    }
}

pub(crate) async fn read_stream(
    mut body: Body,
    mut consume: impl FnMut(&[u8]) -> Result<()>,
) -> Result<Option<HttpError>> {
    while let Some(chunk) = body.next().await {
        match chunk {
            Ok(bytes) => consume(&bytes)?,
            Err(error) => return Ok(Some(error)),
        }
    }
    Ok(None)
}
