use crate::models::DEFAULT_BASE_URL;
use crate::sim::{ClientMutation, client_mutated};
use crate::sse::{
    SseDecoder, StreamAccumulator, StreamDelta, classify_status_and_text, decode_usage,
};
use crate::types::{
    CompactResponse, GeneratedImage, GrokError, GrokItem, GrokResponse, VideoGenerationRequest,
};
use crate::wire::{
    GROK_USER_AGENT, ResponsesRequest, build_compact_body, build_headers, build_responses_body,
};
use nanocode_http::Method;
use nanocode_http::header::{HeaderMap, HeaderName, HeaderValue};
use nanocode_http::layer::{Body, Request, Sender};
use nanocode_sync::StreamExt;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Duration;

const DEFAULT_MAX_RETRIES: u32 = 3;
const BASE_RETRY_MS: u64 = 1_000;
const MAX_RETRY_MS: u64 = 30_000;
const MAX_RETRY_AFTER_SECS: u64 = 120;
const DEFAULT_IMAGE_MODEL: &str = "grok-imagine-image-2.0";
const DEFAULT_VIDEO_MODEL: &str = "grok-imagine-video-1.5";
const VIDEO_POLL_INTERVAL_SECS: u64 = 5;
const VIDEO_POLL_MAX_ATTEMPTS: u32 = 60;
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

    fn api_root(&self) -> &str {
        let trimmed = self.base_url.trim_end_matches('/');
        if let Some(root) = trimmed.strip_suffix("/responses/compact") {
            root
        } else if let Some(root) = trimmed.strip_suffix("/responses") {
            root
        } else {
            trimmed
        }
    }

    #[must_use]
    pub fn images_generations_url(&self) -> String {
        format!("{}/images/generations", self.api_root())
    }

    #[must_use]
    pub fn images_edits_url(&self) -> String {
        format!("{}/images/edits", self.api_root())
    }

    #[must_use]
    pub fn videos_generations_url(&self) -> String {
        format!("{}/videos/generations", self.api_root())
    }

    #[must_use]
    pub fn videos_status_url(&self, request_id: &str) -> String {
        format!("{}/videos/{request_id}", self.api_root())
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
                    should_retry: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let should_retry = parse_should_retry(&response.headers);
        let context_window_header = parse_u64_header(&response.headers, "x-grok-context-window");
        let max_completion_tokens_header =
            parse_u32_header(&response.headers, "x-grok-max-completion-tokens");
        let mut stream = response.body;
        if !(200..300).contains(&status) {
            let raw = collect_body(&mut stream).await?;
            return Err(decode_http_error(status, &raw, retry_after, should_retry));
        }
        if !request.stream {
            let raw = collect_body(&mut stream).await?;
            let value: Value = serde_json::from_slice(&raw)
                .map_err(|error| GrokError::Stream(format!("invalid JSON response: {error}")))?;
            let mut decoded = crate::sse::decode_response_object(&value, request.model)?;
            decoded.context_window_header = context_window_header;
            decoded.max_completion_tokens_header = max_completion_tokens_header;
            return Ok(decoded);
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
        let mut decoded = accumulator.finish()?;
        decoded.context_window_header = context_window_header;
        decoded.max_completion_tokens_header = max_completion_tokens_header;
        Ok(decoded)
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
                    should_retry: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let should_retry = parse_should_retry(&response.headers);
        let mut stream = response.body;
        let raw = collect_body(&mut stream).await?;
        if !(200..300).contains(&status) {
            return Err(decode_http_error(status, &raw, retry_after, should_retry));
        }
        let value: Value = serde_json::from_slice(&raw)
            .map_err(|error| GrokError::Stream(format!("invalid compact JSON: {error}")))?;
        decode_compact_response(&value, model)
    }

    pub async fn generate_image(
        &self,
        prompt: &str,
        aspect_ratio: Option<&str>,
        model: Option<&str>,
    ) -> Result<GeneratedImage, GrokError> {
        let model_id = model
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(DEFAULT_IMAGE_MODEL);
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(model_id.to_owned()));
        body.insert("prompt".to_owned(), Value::String(prompt.to_owned()));
        if let Some(ratio) = aspect_ratio
            .map(str::trim)
            .filter(|ratio| !ratio.is_empty() && !ratio.eq_ignore_ascii_case("auto"))
        {
            body.insert("aspect_ratio".to_owned(), Value::String(ratio.to_owned()));
        }
        body.insert("resolution".to_owned(), Value::String("1k".to_owned()));
        body.insert(
            "response_format".to_owned(),
            Value::String("b64_json".to_owned()),
        );
        let raw = self
            .post_json(
                &self.endpoint.images_generations_url(),
                model_id,
                &Value::Object(body),
            )
            .await?;
        decode_generated_image(&raw)
    }

    pub async fn edit_image(
        &self,
        prompt: &str,
        image_urls: &[String],
        aspect_ratio: Option<&str>,
        model: Option<&str>,
    ) -> Result<GeneratedImage, GrokError> {
        if image_urls.is_empty() {
            return Err(GrokError::InvalidRequest(
                "edit_image requires at least one image".to_owned(),
            ));
        }
        let model_id = model
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(DEFAULT_IMAGE_MODEL);
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(model_id.to_owned()));
        body.insert("prompt".to_owned(), Value::String(prompt.to_owned()));
        if let [single] = image_urls {
            body.insert(
                "image".to_owned(),
                json!({ "url": single, "type": "image_url" }),
            );
        } else {
            let images = image_urls
                .iter()
                .map(|url| json!({ "url": url, "type": "image_url" }))
                .collect();
            body.insert("images".to_owned(), Value::Array(images));
        }
        if let Some(ratio) = aspect_ratio
            .map(str::trim)
            .filter(|ratio| !ratio.is_empty() && !ratio.eq_ignore_ascii_case("auto"))
        {
            body.insert("aspect_ratio".to_owned(), Value::String(ratio.to_owned()));
        }
        body.insert("resolution".to_owned(), Value::String("1k".to_owned()));
        body.insert(
            "response_format".to_owned(),
            Value::String("b64_json".to_owned()),
        );
        let raw = self
            .post_json(
                &self.endpoint.images_edits_url(),
                model_id,
                &Value::Object(body),
            )
            .await?;
        decode_generated_image(&raw)
    }

    pub async fn generate_video(
        &self,
        request: &VideoGenerationRequest,
    ) -> Result<Vec<u8>, GrokError> {
        let model_id = request
            .model
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(DEFAULT_VIDEO_MODEL);
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(model_id.to_owned()));
        if let Some(prompt) = request
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            body.insert("prompt".to_owned(), Value::String(prompt.to_owned()));
        }
        if let Some(duration) = request.duration {
            body.insert("duration".to_owned(), json!(duration));
        }
        if let Some(ratio) = request
            .aspect_ratio
            .as_deref()
            .map(str::trim)
            .filter(|ratio| !ratio.is_empty() && !ratio.eq_ignore_ascii_case("auto"))
        {
            body.insert("aspect_ratio".to_owned(), Value::String(ratio.to_owned()));
        }
        if !request.resolution.trim().is_empty() {
            body.insert(
                "resolution".to_owned(),
                Value::String(request.resolution.clone()),
            );
        }
        if let Some(image_url) = request
            .image_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            body.insert("image_url".to_owned(), Value::String(image_url.to_owned()));
        }
        if !request.reference_images.is_empty() {
            let images = request
                .reference_images
                .iter()
                .cloned()
                .map(Value::String)
                .collect();
            body.insert("reference_images".to_owned(), Value::Array(images));
        }
        if !request.reference_voices.is_empty() {
            let audios = request
                .reference_voices
                .iter()
                .cloned()
                .map(Value::String)
                .collect();
            body.insert("reference_audios".to_owned(), Value::Array(audios));
        }
        if let Some(first_frame) = request
            .first_frame
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            body.insert(
                "first_frame".to_owned(),
                Value::String(first_frame.to_owned()),
            );
        }
        if let Some(last_frame) = request
            .last_frame
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            body.insert(
                "last_frame".to_owned(),
                Value::String(last_frame.to_owned()),
            );
        }
        if !request.keyframes.is_empty() {
            let frames = request
                .keyframes
                .iter()
                .map(|(url, timestamp)| json!({ "image_url": url, "timestamp": timestamp }))
                .collect();
            body.insert("keyframes".to_owned(), Value::Array(frames));
        }
        let start_raw = self
            .post_json(
                &self.endpoint.videos_generations_url(),
                model_id,
                &Value::Object(body),
            )
            .await?;
        let start_value: Value = serde_json::from_slice(&start_raw)
            .map_err(|error| GrokError::Stream(format!("invalid video start JSON: {error}")))?;
        let request_id = start_value
            .get("request_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| GrokError::Stream("video generation missing request_id".to_owned()))?
            .to_owned();
        let status_url = self.endpoint.videos_status_url(&request_id);
        for attempt in 0..VIDEO_POLL_MAX_ATTEMPTS {
            if attempt > 0 {
                nanocode_platform::sleep(Duration::from_secs(VIDEO_POLL_INTERVAL_SECS)).await;
            }
            let poll_raw = self.get_bytes(&status_url, true).await?;
            let poll_value: Value = serde_json::from_slice(&poll_raw).map_err(|error| {
                GrokError::Stream(format!("invalid video status JSON: {error}"))
            })?;
            match poll_value.get("status").and_then(Value::as_str) {
                Some("done") => {
                    let video_url = poll_value
                        .pointer("/video/url")
                        .or_else(|| poll_value.get("url"))
                        .and_then(Value::as_str)
                        .filter(|url| !url.is_empty())
                        .ok_or_else(|| {
                            GrokError::Stream("video status done without video.url".to_owned())
                        })?;
                    return self.get_bytes(video_url, false).await;
                }
                Some("failed" | "expired") => {
                    let detail = poll_value
                        .get("error")
                        .and_then(|err| {
                            err.as_str()
                                .or_else(|| err.get("message").and_then(Value::as_str))
                        })
                        .unwrap_or("video generation failed");
                    return Err(GrokError::Stream(detail.to_owned()));
                }
                _ => {}
            }
        }
        Err(GrokError::Transient {
            status: None,
            message: "video generation timed out".to_owned(),
            retry_after_secs: None,
            should_retry: Some(false),
        })
    }

    async fn post_json(&self, url: &str, model: &str, body: &Value) -> Result<Vec<u8>, GrokError> {
        let body_bytes = serde_json::to_vec(body)
            .map_err(|error| GrokError::InvalidRequest(error.to_string()))?;
        let headers = build_headers(
            self.endpoint.api_key.as_deref(),
            model,
            "",
            "",
            None,
            0,
            false,
        );
        let http_request = Request {
            method: Method::POST,
            url: url.to_owned(),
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
                    should_retry: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let should_retry = parse_should_retry(&response.headers);
        let mut stream = response.body;
        let raw = collect_body(&mut stream).await?;
        if !(200..300).contains(&status) {
            return Err(decode_http_error(status, &raw, retry_after, should_retry));
        }
        Ok(raw)
    }

    async fn get_bytes(&self, url: &str, include_auth: bool) -> Result<Vec<u8>, GrokError> {
        let mut headers = HeaderMap::new();
        insert_header(&mut headers, "user-agent", GROK_USER_AGENT);
        if include_auth {
            insert_header(&mut headers, "accept", "application/json");
            if let Some(key) = self
                .endpoint
                .api_key
                .as_deref()
                .filter(|key| !key.trim().is_empty())
            {
                insert_header(&mut headers, "authorization", &format!("Bearer {key}"));
            }
        }
        let http_request = Request {
            method: Method::GET,
            url: url.to_owned(),
            headers,
            body: Vec::new().into(),
        };
        let response =
            self.sender
                .send(http_request)
                .await
                .map_err(|error| GrokError::Transient {
                    status: None,
                    message: error.to_string(),
                    retry_after_secs: None,
                    should_retry: None,
                })?;
        let status = response.status.as_u16();
        let retry_after = parse_retry_after(&response.headers);
        let should_retry = parse_should_retry(&response.headers);
        let mut stream = response.body;
        let raw = collect_body(&mut stream).await?;
        if !(200..300).contains(&status) {
            return Err(decode_http_error(status, &raw, retry_after, should_retry));
        }
        Ok(raw)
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

fn decode_generated_image(raw: &[u8]) -> Result<GeneratedImage, GrokError> {
    let value: Value = serde_json::from_slice(raw)
        .map_err(|error| GrokError::Stream(format!("invalid image JSON: {error}")))?;
    let first = value
        .get("data")
        .and_then(Value::as_array)
        .and_then(|items| items.first())
        .ok_or_else(|| GrokError::Stream("image response missing data[0]".to_owned()))?;
    let data_base64 = first
        .get("b64_json")
        .and_then(Value::as_str)
        .filter(|data| !data.is_empty())
        .ok_or_else(|| GrokError::Stream("image response missing b64_json".to_owned()))?
        .to_owned();
    let mime_type = first
        .get("mime_type")
        .and_then(Value::as_str)
        .filter(|mime| !mime.is_empty())
        .unwrap_or("image/jpeg")
        .to_owned();
    Ok(GeneratedImage {
        data_base64,
        mime_type,
    })
}

fn parse_retry_after(headers: &HeaderMap) -> Option<u64> {
    headers
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .map(|secs| secs.min(MAX_RETRY_AFTER_SECS))
}

fn parse_should_retry(headers: &HeaderMap) -> Option<bool> {
    if client_mutated(ClientMutation::ShouldRetryIgnored) {
        return None;
    }
    let raw = headers
        .get("x-should-retry")
        .and_then(|value| value.to_str().ok())?
        .trim();
    if raw.eq_ignore_ascii_case("true") {
        Some(true)
    } else if raw.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_u64_header(headers: &HeaderMap, name: &str) -> Option<u64> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
}

fn parse_u32_header(headers: &HeaderMap, name: &str) -> Option<u32> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.trim().parse::<u32>().ok())
}

fn decode_http_error(
    status: u16,
    raw: &[u8],
    retry_after: Option<u64>,
    should_retry: Option<bool>,
) -> GrokError {
    if let Ok(value) = serde_json::from_slice::<Value>(raw) {
        if let Some(flat_message) = value.get("error").and_then(Value::as_str) {
            let code = value.get("code").and_then(Value::as_str);
            return classify_status_and_text(
                Some(status),
                code,
                flat_message,
                retry_after,
                should_retry,
            );
        }
        let error = value.get("error").unwrap_or(&value);
        let code = error
            .get("code")
            .and_then(Value::as_str)
            .or_else(|| value.get("code").and_then(Value::as_str));
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| String::from_utf8_lossy(raw).into_owned());
        return classify_status_and_text(Some(status), code, &message, retry_after, should_retry);
    }
    let text = String::from_utf8_lossy(raw).into_owned();
    classify_status_and_text(Some(status), None, &text, retry_after, should_retry)
}

fn insert_header(headers: &mut HeaderMap, name: &str, value: &str) {
    if let (Ok(header_name), Ok(header_value)) = (
        HeaderName::from_bytes(name.as_bytes()),
        HeaderValue::from_str(value),
    ) {
        headers.insert(header_name, header_value);
    }
}
