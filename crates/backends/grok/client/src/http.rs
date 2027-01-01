use crate::models::DEFAULT_BASE_URL;
use crate::sse::{
    SseDecoder, StreamAccumulator, StreamDelta, classify_status_and_text, decode_usage,
};
use crate::types::{CompactResponse, GrokError, GrokItem, GrokResponse};
use crate::wire::{ResponsesRequest, build_compact_body, build_headers, build_responses_body};
use nanocode_http::Method;
use nanocode_http::header::HeaderMap;
use nanocode_http::layer::{Body, Request, Sender};
use nanocode_sync::StreamExt;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

const DEFAULT_MAX_RETRIES: u32 = 3;
const BASE_RETRY_MS: u64 = 1_000;
const MAX_RETRY_MS: u64 = 30_000;
#[cfg(not(target_family = "wasm"))]
const CONNECT_TIMEOUT_SECS: u64 = 30;
#[cfg(not(target_family = "wasm"))]
const READ_TIMEOUT_SECS: u64 = 600;

#[derive(Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub base_url: String,
    pub api_key: Option<String>,
}

impl std::fmt::Debug for Endpoint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Endpoint")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl Default for Endpoint {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_owned(),
            api_key: None,
        }
    }
}

impl Endpoint {
    #[must_use]
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            base_url: base_url.into(),
            api_key,
        }
    }

    #[must_use]
    pub fn responses_url(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.ends_with("/responses") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/responses")
        }
    }

    #[must_use]
    pub fn compact_url(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.ends_with("/responses/compact") {
            trimmed.to_owned()
        } else if trimmed.ends_with("/responses") {
            format!("{trimmed}/compact")
        } else {
            format!("{trimmed}/responses/compact")
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_retries: u32,
    pub base_delay_ms: u64,
    pub max_delay_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            base_delay_ms: BASE_RETRY_MS,
            max_delay_ms: MAX_RETRY_MS,
        }
    }
}

impl RetryPolicy {
    #[must_use]
    pub fn delay(&self, attempt: u32, retry_after_secs: Option<u64>) -> Duration {
        if let Some(secs) = retry_after_secs.filter(|secs| *secs > 0) {
            return Duration::from_secs(secs).min(Duration::from_millis(self.max_delay_ms));
        }
        let shift = attempt.saturating_sub(1).min(16);
        let factor = 1_u64.checked_shl(shift).unwrap_or(u64::MAX);
        let delay_ms = self
            .base_delay_ms
            .saturating_mul(factor)
            .min(self.max_delay_ms);
        Duration::from_millis(delay_ms)
    }
}

#[cfg(not(target_family = "wasm"))]
struct NativeSender(nanocode_http::Client);

#[cfg(not(target_family = "wasm"))]
impl Sender for NativeSender {
    fn send(
        &self,
        request: Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            nanocode_http::ClientSender::new(&self.0)
                .send(request)
                .await
        })
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn native_sender() -> Result<Arc<dyn Sender>, GrokError> {
    nanocode_tls::install_default_rustls_crypto_provider();
    let http = nanocode_http::Client::builder()
        .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
        .read_timeout(Duration::from_secs(READ_TIMEOUT_SECS))
        .build()
        .map_err(|error| GrokError::InvalidRequest(error.to_string()))?;
    Ok(Arc::new(NativeSender(http)))
}

#[cfg(target_family = "wasm")]
pub fn native_sender() -> Result<Arc<dyn Sender>, GrokError> {
    Err(GrokError::InvalidRequest(
        "the grok harness on wasm needs a host sender: GrokHarness::sender".to_owned(),
    ))
}

#[derive(Clone)]
pub struct Client {
    endpoint: Endpoint,
    sender: Arc<dyn Sender>,
    retry: RetryPolicy,
}

impl Client {
    #[must_use]
    pub fn new(endpoint: Endpoint, sender: Arc<dyn Sender>) -> Self {
        Self {
            endpoint,
            sender,
            retry: RetryPolicy::default(),
        }
    }

    #[must_use]
    pub const fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    #[must_use]
    pub const fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub async fn stream_responses(
        &self,
        request: &ResponsesRequest<'_>,
        mut on_delta: impl FnMut(StreamDelta) + Send,
    ) -> Result<GrokResponse, GrokError> {
        assert!(!request.model.trim().is_empty());
        let url = self.endpoint.responses_url();
        let body_value = build_responses_body(request);
        let body_bytes = serde_json::to_vec(&body_value)
            .map_err(|error| GrokError::InvalidRequest(error.to_string()))?;

        let mut attempt = 0_u32;
        loop {
            let headers = build_headers(
                self.endpoint.api_key.as_deref(),
                request.model,
                request.session_id,
                request.request_id,
                request.turn_index,
                attempt,
                request.stream,
            );
            let outcome = self
                .send_responses_once(&url, headers, body_bytes.clone(), request, &mut on_delta)
                .await;
            match outcome {
                Ok(response) => return Ok(response),
                Err(error) if error.is_retryable() && attempt < self.retry.max_retries => {
                    attempt += 1;
                    let delay = self.retry.delay(attempt, error.retry_after_secs());
                    nanocode_platform::sleep(delay).await;
                }
                Err(error) => return Err(error),
            }
        }
    }

    async fn send_responses_once(
        &self,
        url: &str,
        headers: HeaderMap,
        body: Vec<u8>,
        request: &ResponsesRequest<'_>,
        on_delta: &mut (dyn FnMut(StreamDelta) + Send),
    ) -> Result<GrokResponse, GrokError> {
        let http_request = Request {
            method: Method::POST,
            url: url.to_owned(),
            headers,
            body: body.into(),
        };
        let response =
            self.sender
                .send(http_request)
                .await
                .map_err(|error| GrokError::Transient {
                    status: None,
                    message: error.to_string(),
                    retry_after_secs: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let mut stream = response.body;
        if !(200..300).contains(&status) {
            let raw = collect_body(&mut stream).await?;
            return Err(decode_http_error(status, &raw, retry_after));
        }
        if !request.stream {
            let raw = collect_body(&mut stream).await?;
            let value: Value = serde_json::from_slice(&raw)
                .map_err(|error| GrokError::Stream(format!("invalid JSON response: {error}")))?;
            return crate::sse::decode_response_object(&value, request.model);
        }
        let mut decoder = SseDecoder::default();
        let mut accumulator = StreamAccumulator::new(request.model.to_owned());
        while let Some(chunk) = stream.next().await {
            let bytes = chunk.map_err(|error| GrokError::Stream(error.to_string()))?;
            for (event, data) in decoder.push(&bytes) {
                accumulator.handle_frame(event.as_deref(), &data, on_delta)?;
            }
        }
        for (event, data) in decoder.finish() {
            accumulator.handle_frame(event.as_deref(), &data, on_delta)?;
        }
        accumulator.finish()
    }

    pub async fn compact_responses(
        &self,
        model: &str,
        session_id: &str,
        request_id: &str,
        items: &[GrokItem],
    ) -> Result<CompactResponse, GrokError> {
        assert!(!model.trim().is_empty());
        let url = self.endpoint.compact_url();
        let body_value = build_compact_body(model, items);
        let body_bytes = serde_json::to_vec(&body_value)
            .map_err(|error| GrokError::InvalidRequest(error.to_string()))?;
        let headers = build_headers(
            self.endpoint.api_key.as_deref(),
            model,
            session_id,
            request_id,
            None,
            0,
            false,
        );
        let http_request = Request {
            method: Method::POST,
            url,
            headers,
            body: body_bytes.into(),
        };
        let response =
            self.sender
                .send(http_request)
                .await
                .map_err(|error| GrokError::Transient {
                    status: None,
                    message: error.to_string(),
                    retry_after_secs: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let mut stream = response.body;
        let raw = collect_body(&mut stream).await?;
        if !(200..300).contains(&status) {
            return Err(decode_http_error(status, &raw, retry_after));
        }
        let value: Value = serde_json::from_slice(&raw)
            .map_err(|error| GrokError::Stream(format!("invalid compact JSON: {error}")))?;
        decode_compact_response(&value, model)
    }
}

fn decode_compact_response(
    value: &Value,
    fallback_model: &str,
) -> Result<CompactResponse, GrokError> {
    let id = value.get("id").and_then(Value::as_str).map(str::to_owned);
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(fallback_model)
        .to_owned();
    let usage = decode_usage(value);
    let dropped_message_count = value
        .pointer("/usage/dropped_message_count")
        .and_then(Value::as_u64);
    let raw_output = value
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| GrokError::Stream("compact response missing output array".to_owned()))?;
    let mut output = Vec::with_capacity(raw_output.len());
    for entry in raw_output {
        if entry.get("type").and_then(Value::as_str) == Some("compaction") {
            output.push(GrokItem::Compaction {
                item: entry.clone(),
            });
        } else if entry.get("type").and_then(Value::as_str) == Some("reasoning") {
            output.push(GrokItem::Reasoning {
                item: entry.clone(),
            });
        } else if let Some(role) = entry.get("role").and_then(Value::as_str) {
            let content = entry
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            match role {
                "system" => output.push(GrokItem::system(content)),
                "user" => output.push(GrokItem::user_meta(content)),
                "assistant" => output.push(GrokItem::Assistant {
                    content,
                    tool_calls: Vec::new(),
                    model: Some(model.clone()),
                }),
                _ => output.push(GrokItem::Compaction {
                    item: entry.clone(),
                }),
            }
        } else {
            output.push(GrokItem::Compaction {
                item: entry.clone(),
            });
        }
    }
    Ok(CompactResponse {
        id,
        model,
        output,
        usage,
        dropped_message_count,
    })
}

async fn collect_body(stream: &mut Body) -> Result<Vec<u8>, GrokError> {
    let mut raw = Vec::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|error| GrokError::Stream(error.to_string()))?;
        raw.extend_from_slice(&bytes);
    }
    Ok(raw)
}

fn parse_retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
}

fn decode_http_error(status: u16, raw: &[u8], retry_after: Option<u64>) -> GrokError {
    if let Ok(value) = serde_json::from_slice::<Value>(raw) {
        let error = value.get("error").unwrap_or(&value);
        let code = error.get("code").and_then(Value::as_str);
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| String::from_utf8_lossy(raw).into_owned());
        return classify_status_and_text(Some(status), code, &message, retry_after);
    }
    let text = String::from_utf8_lossy(raw).into_owned();
    classify_status_and_text(Some(status), None, &text, retry_after)
}
