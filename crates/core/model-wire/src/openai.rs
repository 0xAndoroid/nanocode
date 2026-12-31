use crate::retry::{Call, Cause, Problem};
use crate::types::{
    CacheRetention, PDF_MIME_TYPE, PiContent, PiMessage, PiModelResponse, PiToolSpec, PiUsage,
    file_notice,
};
use nanocode_agent_core::events::{AgentEventKind, AgentEventPublisher};
use nanocode_agent_core::{NanocodeError, Result, Thinking};
use nanocode_http::Method;
use nanocode_http::header::{HeaderMap, HeaderName, HeaderValue};
use nanocode_http::layer::{Request, RequestBody, Sender};
use nanocode_types::events::EventPayload;
use nanocode_types::responses::{ReasoningPart, StreamedReasoning};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

mod chat;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpenAiWire {
    #[default]
    Responses,
    ChatCompletions,
}

pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";

#[derive(Clone, PartialEq, Eq)]
pub struct OpenAiEndpoint {
    pub wire: OpenAiWire,
    pub base_url: String,
    pub api_key: Option<String>,
    pub subscription: bool,
    pub model_prefix: Option<String>,
    pub provider_routing: Option<Value>,
}

impl std::fmt::Debug for OpenAiEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiEndpoint")
            .field("wire", &self.wire)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("subscription", &self.subscription)
            .field("model_prefix", &self.model_prefix)
            .field("provider_routing", &self.provider_routing)
            .finish()
    }
}

impl Default for OpenAiEndpoint {
    fn default() -> Self {
        Self {
            wire: OpenAiWire::default(),
            base_url: DEFAULT_OPENAI_BASE_URL.to_owned(),
            api_key: None,
            subscription: false,
            model_prefix: None,
            provider_routing: None,
        }
    }
}

impl OpenAiEndpoint {
    #[must_use]
    pub fn responses_url(&self) -> String {
        self.url("/responses")
    }

    fn url(&self, suffix: &str) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.ends_with(suffix) {
            trimmed.to_owned()
        } else {
            format!("{trimmed}{suffix}")
        }
    }

    #[must_use]
    pub fn wire_model(&self, model: &str) -> String {
        match self.model_prefix.as_deref() {
            Some(prefix) if !prefix.is_empty() && !model.starts_with(&format!("{prefix}/")) => {
                format!("{prefix}/{model}")
            }
            _ => model.to_owned(),
        }
    }
}

fn normalize_id_part(part: &str) -> String {
    let mut sanitized: String = part
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    while sanitized.ends_with('_') {
        sanitized.pop();
    }
    if sanitized.is_empty() {
        "call".to_owned()
    } else {
        sanitized
    }
}

fn tool_call_id(call_id: &str, item_id: Option<&str>) -> String {
    match item_id {
        Some(item_id) => format!("{call_id}|{item_id}"),
        None => call_id.to_owned(),
    }
}

fn output_item_id(item: &Value) -> Option<&str> {
    item["id"].as_str().filter(|id| !id.is_empty())
}

fn split_call_and_item_id(id: &str) -> (String, String) {
    if let Some((call_id, item_id)) = id.split_once('|') {
        let call = normalize_id_part(call_id);
        let mut item = normalize_id_part(item_id);
        if !item.starts_with("fc_") {
            item = normalize_id_part(&format!("fc_{item}"));
        }
        (call, item)
    } else {
        let call = normalize_id_part(id);
        let item = normalize_id_part(&format!("fc_{call}"));
        (call, item)
    }
}

fn is_gpt6_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    tail.starts_with("gpt-6") || tail.starts_with("gpt-daybreak")
}

fn supports_verbosity(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    tail.starts_with("gpt-5") || tail.starts_with("gpt-6") || tail.starts_with("gpt-daybreak")
}

fn file_part(mime_type: &str, data: &str, filename: Option<&str>) -> Value {
    if mime_type != PDF_MIME_TYPE {
        return json!({ "type": "input_text", "text": file_notice(mime_type, filename) });
    }
    let mut part = json!({
        "type": "input_file",
        "file_data": format!("data:{mime_type};base64,{data}"),
    });
    if let Some(name) = filename
        && let Some(object) = part.as_object_mut()
    {
        object.insert("filename".to_owned(), Value::String(name.to_owned()));
    }
    part
}

fn image_detail_for_model(model: &str) -> &'static str {
    if is_gpt6_model(model) {
        "original"
    } else {
        "auto"
    }
}

const CUT_STREAM: &str = "Pi OpenAI stream ended before response.completed";
const OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH: usize = 64;
const OPENAI_RESPONSES_MIN_OUTPUT_TOKENS: u32 = 16;

fn supports_none_reasoning_effort(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let lower = lower.rsplit('/').next().unwrap_or(lower.as_str());
    lower.starts_with("gpt-6")
        || lower.starts_with("gpt-5.1")
        || lower.starts_with("gpt-5.2")
        || lower.starts_with("gpt-5.3")
        || lower.starts_with("gpt-5.4")
}

pub fn clamp_prompt_cache_key(session_id: &str) -> &str {
    if session_id.len() <= OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH {
        return session_id;
    }
    let mut end = OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH;
    while !session_id.is_char_boundary(end) {
        end -= 1;
    }
    &session_id[..end]
}

fn reasoning_effort(model: &str, thinking: Thinking) -> Option<&'static str> {
    match thinking {
        Thinking::None => supports_none_reasoning_effort(model).then_some("none"),
        Thinking::Low => Some("low"),
        Thinking::Medium => Some("medium"),
        Thinking::High => Some("high"),
        Thinking::Xhigh => Some("xhigh"),
        Thinking::Max => Some("max"),
        Thinking::Ultra => {
            let lower = model.to_ascii_lowercase();
            if lower.contains("gpt-6.3") || lower.contains("gpt-6.2") {
                Some("max")
            } else {
                Some("xhigh")
            }
        }
        Thinking::Persistent => Some(Thinking::Persistent.request_value()),
    }
}

fn supports_explicit_prompt_cache_mode(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    tail.starts_with("gpt-6") || tail.starts_with("gpt-5.6") || tail.starts_with("gpt-daybreak")
}

fn supports_prompt_cache_retention(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    !supports_explicit_prompt_cache_mode(model)
        && (tail.starts_with("gpt-5.1")
            || tail.starts_with("gpt-5.2")
            || tail.starts_with("gpt-5.3")
            || tail.starts_with("gpt-5.4")
            || tail.starts_with("gpt-5.5")
            || tail.starts_with("gpt-4.1")
            || tail == "gpt-5"
            || tail.starts_with("gpt-5-codex"))
}

fn assistant_message_id(msg_idx: usize, part_idx: usize, text_parts: &[Value]) -> String {
    if crate::sim::mutated(crate::sim::Mutation::OpenAiAssistantIdShifts) {
        return if part_idx == 0 {
            format!("msg_{msg_idx}")
        } else {
            format!("msg_{msg_idx}_{part_idx}")
        };
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&(part_idx as u64).to_le_bytes());
    for part in text_parts {
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            mix(&(text.len() as u64).to_le_bytes());
            mix(text.as_bytes());
        }
    }
    if part_idx == 0 {
        format!("msg_{hash:016x}")
    } else {
        format!("msg_{hash:016x}_{part_idx}")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OpenAiRequestOptions<'a> {
    pub model: &'a str,
    pub session_id: &'a str,
    pub thinking: Thinking,
    pub max_output_tokens: Option<u32>,
}

#[must_use]
pub fn build_request_body(
    endpoint: &OpenAiEndpoint,
    options: OpenAiRequestOptions<'_>,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
) -> Value {
    build_request_body_with_retention(
        endpoint,
        options,
        system_prompt,
        messages,
        tools,
        CacheRetention::Short,
    )
}

#[must_use]
pub fn build_request_body_with_retention(
    endpoint: &OpenAiEndpoint,
    options: OpenAiRequestOptions<'_>,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
    cache_retention: CacheRetention,
) -> Value {
    if endpoint.wire == OpenAiWire::ChatCompletions {
        return chat::request(endpoint, options, system_prompt, messages, tools);
    }
    let OpenAiRequestOptions {
        model,
        session_id,
        thinking,
        max_output_tokens,
    } = options;
    let top_level_subscription_instructions = endpoint.subscription
        && crate::sim::mutated(crate::sim::Mutation::SubscriptionUsesTopLevelInstructions);
    let mut input: Vec<Value> = Vec::new();
    if !system_prompt.is_empty() && !top_level_subscription_instructions {
        input.push(json!({
            "role": "developer",
            "content": system_prompt,
        }));
    }

    for (msg_idx, msg) in messages.iter().enumerate() {
        match msg {
            PiMessage::User { content } => {
                let parts: Vec<Value> = content
                    .iter()
                    .filter_map(|block| match block {
                        PiContent::Text { text } if !text.is_empty() => Some(json!({
                            "type": "input_text",
                            "text": text,
                        })),
                        PiContent::Image { mime_type, data } => Some(json!({
                            "type": "input_image",
                            "detail": image_detail_for_model(model),
                            "image_url": format!("data:{mime_type};base64,{data}"),
                        })),
                        PiContent::File {
                            mime_type,
                            data,
                            filename,
                        } => Some(file_part(mime_type, data, filename.as_deref())),
                        _ => None,
                    })
                    .collect();
                if !parts.is_empty() {
                    input.push(json!({
                        "role": "user",
                        "content": parts,
                    }));
                }
            }
            PiMessage::Assistant { content, .. } => {
                let mut text_parts: Vec<Value> = Vec::new();
                let mut part_idx: usize = 0;
                for block in content {
                    match block {
                        PiContent::ReasoningItem { item } => {
                            let mut cleaned = item.clone();
                            if let Some(object) = cleaned.as_object_mut() {
                                object.remove("status");
                            }
                            input.push(cleaned);
                        }
                        PiContent::Text { text } if !text.is_empty() => {
                            text_parts.push(json!({
                                "type": "output_text",
                                "text": text,
                                "annotations": [],
                            }));
                        }
                        PiContent::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            if !text_parts.is_empty() {
                                let id = assistant_message_id(msg_idx, part_idx, &text_parts);
                                input.push(json!({
                                    "type": "message",
                                    "role": "assistant",
                                    "content": std::mem::take(&mut text_parts),
                                    "status": "completed",
                                    "id": id,
                                }));
                                part_idx += 1;
                            }
                            let (call_id, item_id) = split_call_and_item_id(id);
                            let args_str = serde_json::to_string(arguments)
                                .unwrap_or_else(|_| "{}".to_owned());
                            let mut call_item = json!({
                                "type": "function_call",
                                "id": item_id,
                                "call_id": call_id,
                                "name": name,
                                "arguments": args_str,
                            });
                            if !crate::sim::mutated(
                                crate::sim::Mutation::OpenAiFunctionCallOmitsStatus,
                            ) && let Some(obj) = call_item.as_object_mut()
                            {
                                obj.insert(
                                    "status".to_owned(),
                                    Value::String("completed".to_owned()),
                                );
                            }
                            input.push(call_item);
                        }
                        _ => {}
                    }
                }
                if !text_parts.is_empty() {
                    let id = assistant_message_id(msg_idx, part_idx, &text_parts);
                    input.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": text_parts,
                        "status": "completed",
                        "id": id,
                    }));
                }
            }
            PiMessage::ToolResult {
                tool_call_id,
                content,
                ..
            } => {
                let (call_id, _) = split_call_and_item_id(tool_call_id);
                let text = content
                    .iter()
                    .filter_map(|block| match block {
                        PiContent::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let has_media = content
                    .iter()
                    .any(|block| matches!(block, PiContent::Image { .. } | PiContent::File { .. }));
                let output_val = if !has_media {
                    Value::String(if text.is_empty() {
                        "(no output)".to_owned()
                    } else {
                        text
                    })
                } else {
                    let mut parts = Vec::new();
                    if !text.is_empty() {
                        parts.push(json!({ "type": "input_text", "text": text }));
                    }
                    for block in content {
                        match block {
                            PiContent::Image { mime_type, data } => parts.push(json!({
                                "type": "input_image",
                                "detail": image_detail_for_model(model),
                                "image_url": format!("data:{mime_type};base64,{data}"),
                            })),
                            PiContent::File {
                                mime_type,
                                data,
                                filename,
                            } => parts.push(file_part(mime_type, data, filename.as_deref())),
                            _ => {}
                        }
                    }
                    Value::Array(parts)
                };
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output_val,
                }));
            }
        }
    }

    let wire_tools: Vec<Value> = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": crate::types::canonicalize_json(tool.parameters.clone()),
                "strict": false,
            })
        })
        .collect();

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(endpoint.wire_model(model)),
    );
    if top_level_subscription_instructions && !system_prompt.is_empty() {
        body.insert(
            "instructions".to_owned(),
            Value::String(system_prompt.to_owned()),
        );
    }
    body.insert("store".to_owned(), Value::Bool(false));
    body.insert("stream".to_owned(), Value::Bool(true));
    body.insert("input".to_owned(), Value::Array(input));
    if !wire_tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(wire_tools));
        body.insert("tool_choice".to_owned(), Value::String("auto".to_owned()));
        body.insert("parallel_tool_calls".to_owned(), Value::Bool(true));
    }
    let effective_retention = if cache_retention == CacheRetention::Short
        && crate::sim::mutated(crate::sim::Mutation::ShortRetentionEmitsLongCache)
    {
        CacheRetention::Long
    } else {
        cache_retention
    };
    if effective_retention != CacheRetention::None && !session_id.is_empty() {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(clamp_prompt_cache_key(session_id).to_owned()),
        );
    }
    if !endpoint.subscription {
        if supports_explicit_prompt_cache_mode(model) {
            match effective_retention {
                CacheRetention::None => {
                    body.insert(
                        "prompt_cache_options".to_owned(),
                        json!({ "mode": "explicit" }),
                    );
                }
                CacheRetention::Long
                    if !crate::sim::mutated(crate::sim::Mutation::OpenAiRetentionMissing) =>
                {
                    body.insert("prompt_cache_options".to_owned(), json!({ "ttl": "30m" }));
                }
                CacheRetention::Short | CacheRetention::Long => {}
            }
        } else if effective_retention == CacheRetention::Long
            && supports_prompt_cache_retention(model)
            && !crate::sim::mutated(crate::sim::Mutation::OpenAiRetentionMissing)
        {
            body.insert(
                "prompt_cache_retention".to_owned(),
                Value::String("24h".to_owned()),
            );
        }
    }
    if let Some(effort) = reasoning_effort(model, thinking) {
        let reasoning = if effort == "none" {
            json!({ "effort": "none" })
        } else if is_gpt6_model(model) {
            json!({
                "effort": effort,
                "context": "all_turns",
            })
        } else {
            json!({
                "effort": effort,
                "summary": "auto",
            })
        };
        body.insert("reasoning".to_owned(), reasoning);
        if effort != "none" {
            body.insert("include".to_owned(), json!(["reasoning.encrypted_content"]));
        }
    }
    if endpoint.subscription || supports_verbosity(model) {
        body.insert("text".to_owned(), json!({ "verbosity": "low" }));
    }
    if !endpoint.subscription
        && let Some(max_tokens) = max_output_tokens
    {
        let clamped = max_tokens.max(OPENAI_RESPONSES_MIN_OUTPUT_TOKENS);
        body.insert(
            "max_output_tokens".to_owned(),
            Value::Number(serde_json::Number::from(clamped)),
        );
    }
    if let Some(routing) = &endpoint.provider_routing {
        body.insert("provider".to_owned(), routing.clone());
    }

    Value::Object(body)
}

pub async fn run_stream(
    sender: &dyn Sender,
    endpoint: &OpenAiEndpoint,
    session_id: &str,
    body: &Value,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    run_stream_call(sender, endpoint, session_id, body, 0, events).await
}

pub async fn run_stream_call(
    sender: &dyn Sender,
    endpoint: &OpenAiEndpoint,
    session_id: &str,
    body: &Value,
    model_call_index: u32,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    let model = body["model"].as_str().unwrap_or_default();
    let effort = match endpoint.wire {
        OpenAiWire::Responses => &body["reasoning"]["effort"],
        OpenAiWire::ChatCompletions => &body["reasoning_effort"],
    }
    .as_str()
    .unwrap_or("none");
    let mode = if effort == "none" {
        "disabled"
    } else {
        "standard"
    };
    let mut call = Call::new(model_call_index, events, model, mode, effort);
    let response = stream(sender, endpoint, session_id, body, &mut call).await?;
    call.finish(response)
}

pub async fn stream(
    sender: &dyn Sender,
    endpoint: &OpenAiEndpoint,
    session_id: &str,
    body: &Value,
    call: &mut Call<'_>,
) -> Result<PiModelResponse> {
    let model_call_index = call.index;
    let url = match endpoint.wire {
        OpenAiWire::Responses => endpoint.responses_url(),
        OpenAiWire::ChatCompletions => endpoint.url("/chat/completions"),
    };
    let payload = serde_json::to_vec(body).map_err(|error| {
        NanocodeError::InvalidRequest(format!("serialize OpenAI body: {error}"))
    })?;

    loop {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("application/json"),
        );
        headers.insert(
            HeaderName::from_static("accept"),
            HeaderValue::from_static("text/event-stream"),
        );
        if let Some(api_key) = endpoint.api_key.as_deref().filter(|key| !key.is_empty())
            && let Ok(val) = HeaderValue::from_str(&format!("Bearer {api_key}"))
        {
            headers.insert(HeaderName::from_static("authorization"), val);
        }
        if endpoint.provider_routing.is_some() {
            headers.insert(
                HeaderName::from_static("x-openrouter-metadata"),
                HeaderValue::from_static("enabled"),
            );
        }
        headers.insert(
            HeaderName::from_static("user-agent"),
            HeaderValue::from_static(concat!("nanocode/", env!("CARGO_PKG_VERSION"))),
        );
        if endpoint.subscription {
            headers.insert(
                HeaderName::from_static("originator"),
                HeaderValue::from_static("pi"),
            );
        }
        if !session_id.is_empty()
            && let Ok(val) = HeaderValue::from_str(session_id)
        {
            headers.insert(HeaderName::from_static("session-id"), val.clone());
            headers.insert(HeaderName::from_static("x-client-request-id"), val.clone());
            if endpoint.subscription {
                headers.insert(HeaderName::from_static("session_id"), val.clone());
                headers.insert(HeaderName::from_static("thread-id"), val);
            }
        }

        let request = Request {
            method: Method::POST,
            url: url.clone(),
            headers,
            body: RequestBody::from(payload.clone()),
        };

        let Some(response) = call
            .send(sender, request, endpoint.api_key.as_deref())
            .await?
        else {
            continue;
        };
        if endpoint.wire == OpenAiWire::ChatCompletions {
            if let Some(result) = chat::read(response, call).await? {
                return Ok(result);
            }
            continue;
        }
        let mut state = StreamAccumulator {
            model_call_index,
            ..StreamAccumulator::default()
        };
        if !call
            .read_stream(response, |data, _, call| state.handle_sse(data, call))
            .await?
        {
            continue;
        }
        if state.saw_refusal {
            return Ok(PiModelResponse {
                content: Vec::new(),
                usage: state.usage,
                stop_reason: Some("refusal".to_owned()),
                reported_model: state.reported_model,
                provider: Some(crate::types::ProviderKind::OpenAi),
            });
        }
        if state.stop_reason.is_none() {
            call.retry_cut().await?;
            continue;
        }
        return state.finish();
    }
}

fn emit_reasoning(index: u32, events: &AgentEventPublisher, text: &str) {
    if !text.is_empty()
        && let Ok(payload) = EventPayload::encode(&crate::types::delta_payload(index, text))
    {
        let _ = events.publish_next(AgentEventKind::ReasoningSummaryDelta, payload);
    }
}

fn tool_arguments(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(object @ Value::Object(_)) => object,
        Ok(_) => crate::types::unparsed_tool_arguments(raw, "tool arguments must be a JSON object"),
        Err(error) => crate::types::unparsed_tool_arguments(raw, &error.to_string()),
    }
}

fn serving_provider(response: &Value) -> Option<String> {
    let metadata = &response["openrouter_metadata"];
    let (entries, key, served) = if metadata["attempts"].is_null() {
        (&metadata["endpoints"]["available"], "selected", json!(true))
    } else {
        (&metadata["attempts"], "status", json!(200))
    };
    let mut providers = entries
        .as_array()?
        .iter()
        .filter(|entry| entry[key] == served)
        .map(|entry| entry["provider"].as_str());
    let provider = providers.next()??;
    providers
        .all(|other| other == Some(provider))
        .then(|| provider.to_owned())
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
enum OutputKey {
    Index(u64),
    Item(String),
    Call(String),
}

#[derive(PartialEq)]
enum OutputContent {
    Block(PiContent),
    Untranslated(String),
}

struct OutputItem {
    index: Option<u64>,
    id: Option<String>,
    content: OutputContent,
}

#[derive(Default)]
struct StreamAccumulator {
    model_call_index: u32,
    output: Vec<OutputItem>,
    positions: BTreeMap<OutputKey, usize>,
    open_calls: BTreeMap<u64, (String, String)>,
    streamed_text: String,
    reasoning: StreamedReasoning,
    usage: PiUsage,
    stop_reason: Option<String>,
    reported_model: Option<String>,
    partial_output: bool,
    unfinished_item: bool,
    saw_refusal: bool,
}

impl StreamAccumulator {
    fn handle_sse(&mut self, data: &str, call: &mut Call<'_>) -> std::result::Result<(), Problem> {
        let events = call.events;
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Ok(());
        };
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let terminal = matches!(
            kind,
            "response.completed" | "response.done" | "response.incomplete"
        );
        let response = &value["response"];
        crate::retry::capture_model(&mut self.reported_model, &response["model"]);
        call.capture_service_tier(response);
        let failed = matches!(kind, "error" | "response.failed")
            || !value["error"].is_null()
            || !response["error"].is_null();
        if self.stop_reason.is_some() && (terminal || failed || kind == "response.output_item.done")
        {
            return Err(Problem::new(Cause::Invalid));
        }
        if kind == "response.cancelled" || response["status"] == "cancelled" {
            return Err(Problem::new(Cause::Failed));
        }
        self.saw_refusal |= matches!(kind, "response.refusal.delta" | "response.refusal.done")
            || value["part"]["type"] == "refusal"
            || response["incomplete_details"]["reason"] == "content_filter";
        if terminal || failed {
            self.read_usage(response);
            call.upstream_provider = serving_provider(response);
        }
        if self.saw_refusal {
            return Ok(());
        }
        if failed {
            return Err(Problem::frame(&value));
        }
        if terminal
            || matches!(
                kind,
                "response.output_text.done"
                    | "response.content_part.done"
                    | "response.output_item.done"
                    | "response.output_item.added"
                    | "response.function_call_arguments.delta"
                    | "response.custom_tool_call_input.delta"
            )
        {
            call.end_text();
        }
        match kind {
            "response.output_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    self.streamed_text.push_str(delta);
                    call.text_delta(delta);
                }
            }
            "response.output_item.added" if value["item"]["type"] == "reasoning" => {
                call.start_reasoning();
            }
            "response.output_item.added" => {
                let item = &value["item"];
                if let (Some(index), Some(call_id), Some(name)) = (
                    value["output_index"].as_u64(),
                    item["call_id"].as_str(),
                    item["name"].as_str(),
                ) {
                    let id = tool_call_id(call_id, output_item_id(item));
                    self.open_calls.insert(index, (id, name.to_owned()));
                }
            }
            "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
                if let Some((id, name)) = value["output_index"]
                    .as_u64()
                    .and_then(|index| self.open_calls.get(&index))
                {
                    call.tool_input(id, name);
                }
            }
            "response.reasoning_summary_text.delta"
            | "response.reasoning_summary.delta"
            | "response.reasoning_text.delta" => {
                call.start_reasoning();
                if let Some(delta) = value["delta"].as_str() {
                    let index = value["output_index"]
                        .as_u64()
                        .unwrap_or(self.output.len() as u64);
                    let part = if kind == "response.reasoning_text.delta" {
                        ReasoningPart::Content(value["content_index"].as_i64().unwrap_or(0))
                    } else {
                        ReasoningPart::Summary(value["summary_index"].as_i64().unwrap_or(0))
                    };
                    self.reasoning.push(index, part, delta);
                    emit_reasoning(self.model_call_index, events, delta);
                }
            }
            "response.output_item.done" => {
                if let Some(item) = value.get("item") {
                    if item["status"] == "in_progress" {
                        self.unfinished_item = true;
                        self.saw_refusal |= item["content"].as_array().is_some_and(|parts| {
                            parts.iter().any(|part| {
                                part["type"] == "refusal" || part["refusal"].is_string()
                            })
                        });
                    } else {
                        self.push_output_item(item, value["output_index"].as_u64(), events)?;
                    }
                }
            }
            _ if terminal => self.apply_response_summary(kind, response, events)?,
            _ => {}
        }
        Ok(())
    }

    fn push_output_item(
        &mut self,
        item: &Value,
        index: Option<u64>,
        events: &AgentEventPublisher,
    ) -> std::result::Result<(), Problem> {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if let Some(status) = item.get("status")
            && status != "completed"
        {
            if status != "incomplete" || item_type == "function_call" {
                return Err(Problem::new(Cause::Invalid));
            }
            self.partial_output = true;
        }
        let content = match item_type {
            "reasoning" => {
                let output = index.unwrap_or(self.output.len() as u64);
                for field in ["content", "summary"] {
                    for (i, block) in item[field].as_array().into_iter().flatten().enumerate() {
                        let part = match (field, block["type"].as_str()) {
                            ("content", Some("reasoning_text" | "text")) => {
                                ReasoningPart::Content(i as i64)
                            }
                            ("summary", Some("summary_text")) => ReasoningPart::Summary(i as i64),
                            _ => continue,
                        };
                        if let Some(text) = block["text"].as_str() {
                            let rest = self.reasoning.remaining(output, part, text);
                            emit_reasoning(self.model_call_index, events, rest);
                        }
                    }
                }
                let mut item = item.clone();
                if let Some(object) = item.as_object_mut() {
                    object.remove("status");
                }
                OutputContent::Block(PiContent::ReasoningItem { item })
            }
            "message" => {
                let mut text = String::new();
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    for part in parts {
                        let refusal = part.get("refusal").and_then(Value::as_str);
                        self.saw_refusal |= refusal.is_some() || part["type"] == "refusal";
                        if let Some(t) = part.get("text").and_then(Value::as_str).or(refusal) {
                            text.push_str(t);
                        }
                    }
                }
                OutputContent::Block(PiContent::Text { text })
            }
            "function_call" => {
                let (Some(call_id), Some(name), Some(args_raw)) = (
                    item["call_id"]
                        .as_str()
                        .filter(|id| !id.is_empty() && !id.contains('|')),
                    item["name"].as_str().filter(|name| !name.is_empty()),
                    item["arguments"].as_str(),
                ) else {
                    return Err(Problem::new(Cause::Invalid));
                };
                let arguments = tool_arguments(args_raw);
                OutputContent::Block(PiContent::ToolCall {
                    id: call_id.to_owned(),
                    name: name.to_owned(),
                    arguments,
                })
            }
            _ => OutputContent::Untranslated(item_type.to_owned()),
        };
        self.record_item(index, output_item_id(item), content)
    }

    fn record_item(
        &mut self,
        index: Option<u64>,
        id: Option<&str>,
        content: OutputContent,
    ) -> std::result::Result<(), Problem> {
        let call = match &content {
            OutputContent::Block(PiContent::ToolCall { id, .. }) => {
                Some(OutputKey::Call(id.clone()))
            }
            _ => None,
        };
        let slot = if call.is_none() && id.is_none() {
            Some(index.unwrap_or(self.output.len() as u64))
        } else {
            index
        };
        let keys = [
            slot.map(OutputKey::Index),
            id.map(|id| OutputKey::Item(id.to_owned())),
            call,
        ];
        let position = keys
            .iter()
            .flatten()
            .find_map(|key| self.positions.get(key).copied())
            .unwrap_or(self.output.len());
        for key in keys.into_iter().flatten() {
            if self
                .positions
                .insert(key, position)
                .is_some_and(|old| old != position)
            {
                return Err(Problem::new(Cause::Invalid));
            }
        }
        if let Some(previous) = self.output.get_mut(position) {
            if previous.content != content
                || previous.id.as_deref().zip(id).is_some_and(|(a, b)| a != b)
            {
                return Err(Problem::new(Cause::Invalid));
            }
            previous.index = previous.index.or(index);
            if previous.id.is_none() {
                previous.id = id.map(str::to_owned);
            }
            return Ok(());
        }
        self.output.push(OutputItem {
            index,
            id: id.map(str::to_owned),
            content,
        });
        Ok(())
    }

    fn apply_response_summary(
        &mut self,
        kind: &str,
        resp: &Value,
        events: &AgentEventPublisher,
    ) -> std::result::Result<(), Problem> {
        let details = &resp["incomplete_details"];
        if !details.is_null() && details["reason"] != "max_output_tokens" {
            return Err(Problem::new(Cause::Invalid));
        }
        let incomplete = kind == "response.incomplete" || !details.is_null();
        let status = match resp["status"].as_str() {
            Some("completed") if incomplete => "incomplete",
            Some(status @ ("completed" | "incomplete" | "max_tokens" | "maxtokens")) => status,
            _ => return Err(Problem::new(Cause::Invalid)),
        };
        if self.unfinished_item {
            return Err(Problem::new(Cause::Invalid));
        }
        if let Some(output) = resp.get("output").and_then(Value::as_array) {
            for (index, item) in output.iter().enumerate() {
                self.push_output_item(item, Some(index as u64), events)?;
            }
        }
        if status == "completed" && self.partial_output {
            return Err(Problem::new(Cause::Invalid));
        }
        if (status != "completed" || self.saw_refusal)
            && self.output.iter().any(|item| {
                matches!(
                    item.content,
                    OutputContent::Block(PiContent::ToolCall { .. })
                )
            })
        {
            return Err(Problem::new(Cause::Invalid));
        }
        self.stop_reason = Some(status.to_owned());
        Ok(())
    }

    fn read_usage(&mut self, resp: &Value) {
        if let Some(u) = resp.get("usage") {
            let total_input = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cached = u
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let written = u
                .get("input_tokens_details")
                .and_then(|d| d.get("cache_write_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            let reasoning = u
                .get("output_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.usage.input_tokens = total_input.saturating_sub(cached).saturating_sub(written);
            self.usage.cache_write_input_tokens = written;
            self.usage.cached_input_tokens = cached;
            self.usage.output_tokens = output;
            self.usage.reasoning_output_tokens = reasoning;
        }
    }

    fn finish(mut self) -> Result<PiModelResponse> {
        if self.stop_reason.is_none() {
            return Err(NanocodeError::MalformedResponse { detail: CUT_STREAM });
        }
        for (position, item) in self.output.iter_mut().enumerate() {
            item.index.get_or_insert(position as u64);
        }
        self.output.sort_by_key(|item| item.index);
        let mut content = Vec::with_capacity(self.output.len());
        for item in self.output {
            let OutputContent::Block(mut block) = item.content else {
                continue;
            };
            if matches!(&block, PiContent::Text { text } if text.is_empty()) {
                continue;
            }
            if let PiContent::ToolCall { id, .. } = &mut block {
                *id = tool_call_id(id, item.id.as_deref());
            }
            content.push(block);
        }
        if content.is_empty() && !self.streamed_text.is_empty() {
            content.push(PiContent::Text {
                text: self.streamed_text,
            });
        }
        Ok(PiModelResponse {
            content,
            usage: self.usage,
            stop_reason: self.stop_reason,
            reported_model: self.reported_model,
            provider: Some(crate::types::ProviderKind::OpenAi),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_agent_core::events::WithheldToolInput;

    fn parse(events: &[&Value]) -> Result<PiModelResponse> {
        let (publisher, _receiver) = AgentEventPublisher::channel("test");
        let mut state = StreamAccumulator::default();
        let mut call = Call::new(0, &publisher, "test", "disabled", "none");
        for event in events {
            state.handle_sse(&event.to_string(), &mut call)?;
        }
        state.finish()
    }

    fn call() -> Value {
        json!({"type":"function_call","call_id":"c","name":"probe","arguments":"{}"})
    }

    fn done(item: &Value, index: u64) -> Value {
        json!({"type":"response.output_item.done","output_index":index,"item":item})
    }

    fn completed(output: Value) -> Value {
        json!({"type":"response.completed","response":{"status":"completed","output":output}})
    }

    fn message(status: &str) -> Value {
        json!({"type":"message","id":"m","status":status,
            "content":[{"type":"output_text","text":"prelude"}]})
    }

    fn empty_message() -> Value {
        let mut item = message("completed");
        item["content"][0]["text"] = json!("");
        item
    }

    #[test]
    fn withheld_arguments_signal_the_id_of_the_finished_call() -> Result<()> {
        let (publisher, mut events) = AgentEventPublisher::channel("test");
        let mut state = StreamAccumulator::default();
        let mut call = Call::new(0, &publisher, "test", "disabled", "none");
        let mut items = Vec::new();
        for (index, (kind, item_id, id)) in [
            ("function_call_arguments", "fc_0", "call_0|fc_0"),
            ("custom_tool_call_input", "", "call_1"),
        ]
        .into_iter()
        .enumerate()
        {
            call.withheld_input =
                WithheldToolInput::since(nanocode_platform::now() - WithheldToolInput::INTERVAL);
            let item = json!({"type":"function_call","id":item_id,
                "call_id":format!("call_{index}"),"name":"probe","arguments":"{}"});
            let delta = json!({"type":format!("response.{kind}.delta"),
                "output_index":index,"delta":"{"});
            for frame in [
                json!({"type":"response.output_item.added","output_index":index,"item":item}),
                delta.clone(),
                delta,
            ] {
                state.handle_sse(&frame.to_string(), &mut call)?;
            }
            crate::retry::assert_withheld_input(&mut events, id);
            items.push(item);
        }
        state.handle_sse(&completed(json!(items)).to_string(), &mut call)?;
        let calls = state.finish()?.tool_calls();
        assert_eq!(calls[0].id, "call_0|fc_0");
        assert_eq!(calls[1].id, "call_1");
        Ok(())
    }

    #[test]
    fn repeated_calls_with_equivalent_arguments_return_once() -> Result<()> {
        let mut item = call();
        item["id"] = json!("fc1");
        item["arguments"] = json!(r#"{"path":"one","offset":1}"#);
        let event = done(&item, 0);
        item["arguments"] = json!(r#"{ "offset": 1, "path": "one" }"#);
        item["status"] = json!("completed");
        let end = completed(json!([item]));
        assert_eq!(parse(&[&event, &end])?.tool_calls().len(), 1);
        let calls = parse(&[&event, &event, &end])?.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "c|fc1");
        assert_eq!(calls[0].arguments, json!({"path":"one","offset":1}));
        assert_eq!(parse(&[&event, &completed(json!([]))])?.tool_calls(), calls);
        assert_eq!(
            parse(&[&completed(json!([item, item]))])?.tool_calls(),
            calls
        );
        Ok(())
    }

    #[test]
    fn conflicting_calls_fail_in_streamed_or_terminal_copies() {
        let mut item = call();
        item["id"] = json!("fc1");
        item["arguments"] = json!(r#"{"path":"one"}"#);
        let event = done(&item, 0);
        for (key, replacement) in [
            ("arguments", r#"{"path":"two"}"#),
            ("name", "different"),
            ("id", "fc2"),
            ("call_id", "other"),
        ] {
            let mut changed = item.clone();
            changed[key] = json!(replacement);
            assert!(
                parse(&[&event, &completed(json!([changed]))]).is_err(),
                "{key}"
            );
            assert!(
                parse(&[&event, &done(&changed, 1), &completed(json!([]))]).is_err(),
                "{key}"
            );
        }
    }

    #[test]
    fn empty_messages_and_untranslated_items_cannot_alias_calls() {
        let mut tool = call();
        tool["id"] = json!("fc1");
        let search = json!({"type":"web_search_call","status":"completed"});
        for mut item in [empty_message(), search] {
            for (index, id) in [(0, "m"), (0, "fc1"), (1, "fc1")] {
                item["id"] = json!(id);
                assert!(
                    parse(&[&done(&tool, index), &completed(json!([item]))]).is_err(),
                    "terminal {item}, streamed index {index}"
                );
                assert!(
                    parse(&[&done(&item, index), &completed(json!([tool]))]).is_err(),
                    "streamed {item} at index {index}"
                );
            }
        }
    }

    #[test]
    fn empty_slots_check_type_without_emitting_content() -> Result<()> {
        let event = done(&call(), 0);
        let empty = done(&empty_message(), 1);
        let end = completed(json!([call(), empty_message()]));
        let response = parse(&[&event, &empty, &end])?;
        assert_eq!(response.tool_calls().len(), 1);
        assert_eq!(response.content.len(), 1);
        let search = json!({"type":"web_search_call","id":"m","status":"completed"});
        let end = completed(json!([call(), search]));
        assert_eq!(parse(&[&event, &end])?, response);
        assert!(parse(&[&event, &empty, &end]).is_err());
        let other = json!({"type":"file_search_call","id":"m","status":"completed"});
        assert!(parse(&[&event, &done(&other, 1), &end]).is_err());
        Ok(())
    }

    #[test]
    fn a_late_item_id_cannot_alias_another_call() {
        let first = done(&call(), 0);
        let mut item = call();
        item["id"] = json!("fc");
        let end = completed(json!([item]));
        item["call_id"] = json!("other");
        assert!(parse(&[&first, &done(&item, 1), &end]).is_err());
    }

    #[test]
    fn call_ids_cannot_alias_combined_ids() {
        let mut first = call();
        first["id"] = json!("fc");
        let mut second = call();
        second["call_id"] = json!("c|fc");
        assert!(parse(&[&completed(json!([first, second]))]).is_err());
    }

    #[test]
    fn mixed_delivery_preserves_each_completed_item_once() -> Result<()> {
        let text = message("completed");
        let first = call();
        let mut second = call();
        second["call_id"] = json!("other");
        let end = completed(json!([text, first, second]));
        let expected = parse(&[&end])?;
        assert_eq!(expected.tool_calls().len(), 2);
        assert_eq!(expected.text(), "prelude");
        let prelude = done(&text, 0);
        let event = done(&first, 1);
        assert_eq!(parse(&[&prelude, &end])?, expected);
        assert_eq!(parse(&[&prelude, &event, &end])?, expected);
        assert_eq!(parse(&[&event, &end])?, expected);
        assert_eq!(
            parse(&[&prelude, &prelude, &event, &done(&second, 2), &end])?,
            expected
        );
        Ok(())
    }

    #[test]
    fn unindexed_streamed_items_keep_their_order_without_terminal_output() -> Result<()> {
        let text = json!({"type":"message","content":[{"text":"prelude"}]});
        let prelude = json!({"type":"response.output_item.done","item":text});
        let event = json!({"type":"response.output_item.done","item":call()});
        let end = completed(json!([]));
        let response = parse(&[&prelude, &event, &end])?;
        assert_eq!(response, parse(&[&completed(json!([text, call()]))])?);
        Ok(())
    }

    #[test]
    fn completed_reasoning_can_repeat_a_statusless_item() -> Result<()> {
        let mut item = json!({"type":"reasoning","id":"r","summary":[]});
        let event = done(&item, 0);
        item["status"] = json!("completed");
        let end = completed(json!([item, call()]));
        let response = parse(&[&event, &end])?;
        assert_eq!(response.content.len(), 2);
        assert_eq!(response.tool_calls().len(), 1);
        Ok(())
    }

    #[test]
    fn late_cancellation_invalidates_completed_calls() {
        let end = completed(json!([call()]));
        let cancel = json!({"type":"response.cancelled","response":{"status":"cancelled"}});
        assert!(parse(&[&end, &cancel]).is_err());
    }

    #[test]
    fn a_response_error_invalidates_completed_calls() {
        let mut end = completed(json!([call()]));
        end["response"]["error"] = json!({"code":"server_error","message":"failed"});
        assert!(parse(&[&done(&call(), 0), &end]).is_err());
    }

    #[test]
    fn refusal_completion_keeps_the_provider_model_from_usage() -> Result<()> {
        let (publisher, _receiver) = AgentEventPublisher::channel("test");
        for (later, expected) in [
            (None, "early"),
            (Some("  "), "early"),
            (Some("late"), "late"),
        ] {
            let mut state = StreamAccumulator::default();
            let mut call = Call::new(0, &publisher, "test", "disabled", "none");
            for frame in [
                json!({"type":"response.created","response":{"model":"early"}}),
                json!({"type":"response.refusal.done","refusal":"declined"}),
            ] {
                state.handle_sse(&frame.to_string(), &mut call)?;
            }
            assert_eq!(state.reported_model.as_deref(), Some("early"));
            let end = json!({"type":"response.incomplete","response":{
                "model":later,"incomplete_details":{"reason":"content_filter"},
                "usage":{"input_tokens":37,"output_tokens":10}
            }});
            state.handle_sse(&end.to_string(), &mut call)?;
            assert_eq!(state.reported_model.as_deref(), Some(expected));
            assert_eq!(state.usage.input_tokens, 37);
        }
        Ok(())
    }

    #[test]
    fn refusal_events_block_otherwise_completed_calls() {
        let event = done(&call(), 0);
        let end = completed(json!([call()]));
        for refusal in [
            json!({"type":"response.refusal.done","refusal":"declined"}),
            json!({"type":"response.refusal.delta","delta":"declined"}),
            json!({"type":"response.content_part.added","part":{"type":"refusal"}}),
        ] {
            assert!(parse(&[&event, &refusal, &end]).is_err(), "{refusal}");
        }
    }

    #[test]
    fn incomplete_messages_are_not_successful_answers_or_tool_siblings() {
        let partial = message("incomplete");
        let event = done(&partial, 0);
        assert!(parse(&[&event, &completed(json!([partial]))]).is_err());
        assert!(parse(&[&event, &completed(json!([]))]).is_err());
        assert!(parse(&[&done(&call(), 0), &completed(json!([call(), partial]))]).is_err());
    }

    #[test]
    fn token_limits_but_not_content_filters_allow_partial_text() -> Result<()> {
        let partial = message("incomplete");
        let event = done(&partial, 0);
        let mut end = json!({"type":"response.incomplete","response":{
            "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
            "output":[partial]}});
        let early = json!({"type":"response.created","response":{"model":"early"}});
        end["response"]["model"] = json!("  ");
        let response = parse(&[&early, &event, &end])?;
        assert_eq!(response.reported_model.as_deref(), Some("early"));
        assert_eq!(response.text(), "prelude");
        assert_eq!(response.stop_reason.as_deref(), Some("incomplete"));
        end["response"]["incomplete_details"]["reason"] = json!("content_filter");
        assert!(parse(&[&event, &end]).is_err());
        Ok(())
    }

    #[test]
    fn completed_response_accepts_calls_with_or_without_item_status() -> Result<()> {
        let mut item = call();
        let done = json!({"type":"response.output_item.done","item":item});
        let summary = json!({"type":"response.done","response":{"status":"completed"}});
        assert_eq!(parse(&[&done, &summary])?.tool_calls().len(), 1);
        item["status"] = json!("completed");
        let response = json!({"status":"completed","output":[item]});
        let end = json!({"type":"response.completed","response":response});
        assert_eq!(parse(&[&end])?.tool_calls().len(), 1);
        assert_eq!(parse(&[&done, &end])?.tool_calls().len(), 1);
        Ok(())
    }

    #[test]
    fn incomplete_call_is_invalid_in_either_copy_even_with_valid_arguments() {
        let mut item = call();
        let done = json!({"type":"response.output_item.done","item":item});
        item["status"] = json!("incomplete");
        let response = json!({"status":"completed","output":[item]});
        let output = json!({"type":"response.completed","response":response});
        let unfinished = json!({"type":"response.output_item.done","item":item});
        let end = json!({"type":"response.completed","response":{"status":"completed"}});
        assert!(parse(&[&unfinished, &end]).is_err());
        assert!(parse(&[&output]).is_err());
        assert!(parse(&[&done, &output]).is_err());
    }

    #[test]
    fn only_completed_responses_allow_tools() {
        let done = json!({"type":"response.output_item.done","item":call()});
        assert!(parse(&[&done]).is_err());
        for status in ["incomplete", "failed", "cancelled", "in_progress"] {
            let mut end = json!({"type":"response.done","response":{"status":status}});
            assert!(parse(&[&done, &end]).is_err(), "{status}");
            end["response"]["output"] = json!([call()]);
            assert!(parse(&[&end]).is_err(), "{status}");
        }
    }

    #[test]
    fn truncation_overrides_a_completed_status() {
        let response = json!({"status":"completed","output":[call()]});
        let mut end = json!({"type":"response.incomplete","response":response});
        assert!(parse(&[&end]).is_err());
        end["type"] = json!("response.completed");
        end["response"]["incomplete_details"] = json!({"reason":"max_output_tokens"});
        assert!(parse(&[&end]).is_err());
    }

    #[test]
    fn refusal_cannot_return_tools() {
        let refusal = json!({"type":"message","content":[{"refusal":"declined"}]});
        let response = json!({"status":"completed","output":[call(),refusal]});
        let done = json!({"type":"response.output_item.done","item":call()});
        let end = json!({"type":"response.completed","response":response});
        assert!(parse(&[&end]).is_err());
        assert!(parse(&[&done, &end]).is_err());
    }

    #[test]
    fn later_events_cannot_complete_unfinished_calls() {
        let done = json!({"type":"response.output_item.done","item":call()});
        let cut = json!({"type":"response.incomplete","response":{"status":"incomplete"}});
        let end = json!({"type":"response.completed","response":{"status":"completed"}});
        assert!(parse(&[&done, &cut, &end]).is_err());
        assert!(parse(&[&end, &done]).is_err());
    }

    #[test]
    fn incomplete_text_can_continue() -> Result<()> {
        let delta = json!({"type":"response.output_text.delta","delta":"partial"});
        let end = json!({"type":"response.incomplete","response":{"status":"incomplete"}});
        let response = parse(&[&delta, &end])?;
        assert_eq!(response.text(), "partial");
        assert_eq!(response.stop_reason.as_deref(), Some("incomplete"));
        Ok(())
    }

    #[test]
    fn failed_text_is_not_an_answer() {
        let delta = json!({"type":"response.output_text.delta","delta":"partial"});
        let end = json!({"type":"response.done","response":{"status":"failed"}});
        assert!(parse(&[&delta, &end]).is_err());
    }

    #[test]
    fn sse_decoder_handles_crlf_frames_and_trailing_cr() {
        let mut decoder = crate::sse::SseDecoder::default();
        let data = |frames: Vec<crate::sse::SseEvent>| {
            frames
                .into_iter()
                .map(|frame| frame.data().to_owned())
                .collect::<Vec<_>>()
        };
        let first = decoder.push(b"data: {\"a\":1}\r\n\r\ndata: {\"b\":2}\r");
        assert_eq!(data(first), vec![r#"{"a":1}"#]);

        let second = decoder.push(b"\n\r\ndata: {\"c\":3}\r");
        assert_eq!(data(second), vec![r#"{"b":2}"#]);

        let final_events = decoder.finish();
        assert_eq!(data(final_events), vec![r#"{"c":3}"#]);
    }

    #[test]
    fn build_request_body_emits_unique_ids_for_multipart_assistant_messages() {
        let endpoint = OpenAiEndpoint::default();
        let messages = vec![
            PiMessage::user_text("Run checks"),
            PiMessage::Assistant {
                content: vec![
                    PiContent::Text {
                        text: "Checking first...".to_owned(),
                    },
                    PiContent::ToolCall {
                        id: "call_1".to_owned(),
                        name: "bash".to_owned(),
                        arguments: json!({ "command": "echo 1" }),
                    },
                    PiContent::Text {
                        text: "Checking second...".to_owned(),
                    },
                    PiContent::ToolCall {
                        id: "call_2".to_owned(),
                        name: "bash".to_owned(),
                        arguments: json!({ "command": "echo 2" }),
                    },
                    PiContent::Text {
                        text: "Done checking.".to_owned(),
                    },
                ],
                model: Some("gpt-6.2-astra".to_owned()),
                provider: None,
            },
        ];

        let body = build_request_body(
            &endpoint,
            OpenAiRequestOptions {
                model: "gpt-6.2-astra",
                session_id: "sess-1",
                thinking: Thinking::High,
                max_output_tokens: Some(1024),
            },
            "",
            &messages,
            &[],
        );

        let ids: Vec<&str> = body["input"]
            .as_array()
            .expect("input array")
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .filter_map(|item| item.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids.len(), 3);
        assert!(ids[0].starts_with("msg_"));
        assert!(ids[1].starts_with("msg_") && ids[1].ends_with("_1"));
        assert!(ids[2].starts_with("msg_") && ids[2].ends_with("_2"));
        assert_ne!(ids[0], ids[1]);
        assert_ne!(ids[1], ids[2]);
        assert_ne!(ids[0], ids[2]);
    }

    #[test]
    fn reasoning_effort_allows_max_on_gpt_6_2_and_clamps_older_models() {
        assert_eq!(
            reasoning_effort("gpt-6.2-astra", Thinking::Max),
            Some("max")
        );
        assert_eq!(
            reasoning_effort("gpt-6.2-sol", Thinking::Ultra),
            Some("max")
        );
        assert_eq!(
            reasoning_effort("openai/gpt-6.2-astra", Thinking::Max),
            Some("max")
        );
        assert_eq!(
            reasoning_effort("gpt-6.2-astra", Thinking::Xhigh),
            Some("xhigh")
        );
        assert_eq!(reasoning_effort("gpt-5.4", Thinking::Max), Some("max"));
        assert_eq!(reasoning_effort("o3", Thinking::Ultra), Some("xhigh"));

        let endpoint = OpenAiEndpoint::default();
        let body = build_request_body(
            &endpoint,
            OpenAiRequestOptions {
                model: "gpt-6.2-astra",
                session_id: "sess-max",
                thinking: Thinking::Max,
                max_output_tokens: None,
            },
            "",
            &[PiMessage::user_text("hi")],
            &[],
        );
        assert_eq!(
            body.pointer("/reasoning/effort").and_then(Value::as_str),
            Some("max")
        );
    }

    #[test]
    fn gpt6_wire_parity_sets_verbosity_all_turns_and_original_image_detail() {
        let endpoint = OpenAiEndpoint::default();
        let messages = vec![PiMessage::User {
            content: vec![
                PiContent::Text {
                    text: "inspect".to_owned(),
                },
                PiContent::Image {
                    mime_type: "image/png".to_owned(),
                    data: "AAAA".to_owned(),
                },
            ],
        }];
        let body = build_request_body(
            &endpoint,
            OpenAiRequestOptions {
                model: "gpt-6.2-sol",
                session_id: "sess_pi",
                thinking: Thinking::Max,
                max_output_tokens: Some(128_000),
            },
            "sys",
            &messages,
            &[],
        );
        assert_eq!(body["text"]["verbosity"], "low");
        assert_eq!(body["reasoning"]["effort"], "max");
        assert_eq!(body["reasoning"]["context"], "all_turns");
        assert!(body["reasoning"].get("summary").is_none());
        assert_eq!(body["max_output_tokens"], 128_000);
        let user_msg = body["input"].as_array().unwrap().last().unwrap();
        let img = user_msg["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["type"] == "input_image")
            .unwrap();
        assert_eq!(img["detail"], "original");
    }

    #[test]
    fn openai_effort_matrix_emits_reasoning_effort_for_gpt62_models() {
        let models = ["gpt-6.2-astra", "gpt-6.2-sol"];
        let levels = [
            (Thinking::Medium, "medium"),
            (Thinking::High, "high"),
            (Thinking::Xhigh, "xhigh"),
        ];
        let messages = vec![PiMessage::user_text("solve the task")];

        for model in models {
            for (thinking, expected) in levels {
                for subscription in [false, true] {
                    let endpoint = OpenAiEndpoint {
                        subscription,
                        ..OpenAiEndpoint::default()
                    };
                    let body = build_request_body(
                        &endpoint,
                        OpenAiRequestOptions {
                            model,
                            session_id: "sess-effort",
                            thinking,
                            max_output_tokens: Some(16_384),
                        },
                        "system",
                        &messages,
                        &[],
                    );
                    assert_eq!(body["model"], model);
                    assert_eq!(body["reasoning"]["effort"], expected);
                    assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
                }
            }
        }
    }

    struct Reply {
        end: Value,
        metadata: bool,
    }

    impl Sender for Reply {
        fn send(
            &self,
            request: Request,
        ) -> nanocode_http::layer::BoxFuture<
            '_,
            std::result::Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
        > {
            let header = request.headers.get("x-openrouter-metadata");
            assert_eq!(header.is_some_and(|v| v == "enabled"), self.metadata);
            let reply = format!("data: {}\n\ndata: [DONE]\n\n", self.end);
            Box::pin(async move {
                Ok(nanocode_http::layer::Response::new(
                    nanocode_http::StatusCode::OK,
                    HeaderMap::default(),
                    Box::pin(nanocode_sync::stream::iter([Ok(reply.into_bytes())])),
                ))
            })
        }
    }

    fn published_upstream(end: Value, routing: Option<Value>) -> Option<Value> {
        let (publisher, mut events) = AgentEventPublisher::channel("test");
        let endpoint = OpenAiEndpoint {
            provider_routing: routing,
            ..OpenAiEndpoint::default()
        };
        let sender = Reply {
            end,
            metadata: endpoint.provider_routing.is_some(),
        };
        let model = "deepseek/deepseek-v4.1-flash-1214";
        let body = json!({"model": model});
        let mut call = Call::new(0, &publisher, model, "disabled", "none");
        let _ = nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let response = stream(&sender, &endpoint, "s", &body, &mut call).await?;
                call.complete(response)
            });
        while let Some(event) = events.try_recv() {
            if event.kind == AgentEventKind::ModelCallCompleted {
                let payload = serde_json::to_value(&event.payload).unwrap();
                return payload.get("upstream_provider").cloned();
            }
        }
        panic!("no completed model call");
    }

    #[test]
    fn completed_call_names_the_openrouter_upstream_that_served_it() {
        let observed: Value =
            serde_json::from_str(include_str!("openrouter_completed.json")).unwrap();
        let routed = || Some(json!({"zdr": true}));
        let first_try = &observed["first_try"];
        assert_eq!(
            published_upstream(first_try.clone(), routed()),
            Some(json!("Fireworks"))
        );

        let mut refused = first_try.clone();
        refused["response"]["incomplete_details"] = json!({"reason":"content_filter"});
        assert_eq!(
            published_upstream(refused, routed()),
            Some(json!("Fireworks"))
        );

        let mut failover = observed["failover"].clone();
        assert_eq!(
            published_upstream(failover.clone(), routed()),
            Some(json!("Wafer"))
        );
        failover["response"]["openrouter_metadata"]["attempts"][2]["provider"] = json!("Together");
        assert_eq!(
            published_upstream(failover.clone(), routed()),
            Some(json!("Together"))
        );
        failover["response"]["openrouter_metadata"]["attempts"][2]["status"] = json!(502);
        assert_eq!(published_upstream(failover, routed()), None);

        let mut unreported = first_try.clone();
        unreported["response"]["openrouter_metadata"] = Value::Null;
        assert_eq!(published_upstream(unreported, None), None);
    }

    #[test]
    fn request_body_includes_openrouter_provider_routing_when_configured() {
        let routing = json!({
            "order": ["fireworks/ultrafast", "baseten/fast"],
            "only": ["fireworks/ultrafast", "baseten/fast"],
            "allow_fallbacks": false,
            "zdr": true
        });
        let endpoint = OpenAiEndpoint {
            base_url: "https://openrouter.ai/api/v1".to_owned(),
            api_key: Some("or-key".to_owned()),
            provider_routing: Some(routing.clone()),
            ..OpenAiEndpoint::default()
        };
        let body = build_request_body(
            &endpoint,
            OpenAiRequestOptions {
                model: "deepseek/deepseek-v4.1-flash-1214",
                session_id: "sess-1",
                thinking: Thinking::Low,
                max_output_tokens: None,
            },
            "",
            &[],
            &[],
        );
        assert_eq!(body.get("provider"), Some(&routing));

        let unpinned = OpenAiEndpoint::default();
        let plain = build_request_body(
            &unpinned,
            OpenAiRequestOptions {
                model: "deepseek/deepseek-v4.1-flash-1214",
                session_id: "sess-1",
                thinking: Thinking::Low,
                max_output_tokens: None,
            },
            "",
            &[],
            &[],
        );
        assert_eq!(plain.get("provider"), None);
    }
}
