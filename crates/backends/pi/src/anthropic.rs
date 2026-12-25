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
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

pub const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";
pub const DEFAULT_ANTHROPIC_BETAS: &str = "fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14,context-management-2025-06-27,thinking-token-count-2026-05-13,effort-2025-11-24,prompt-caching-scope-2026-01-05";
pub const SUBSCRIPTION_ANTHROPIC_BETAS: &str = "claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14,context-management-2025-06-27,thinking-token-count-2026-05-13,effort-2025-11-24,prompt-caching-scope-2026-01-05";
const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude.";
const CLAUDE_CLI_USER_AGENT: &str = "claude-cli/2.1.341 (external, cli)";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnthropicRequestOptions {
    pub headless: bool,
    pub cache_retention: CacheRetention,
}

fn cache_control_value(retention: CacheRetention) -> Option<Value> {
    match retention {
        CacheRetention::None => None,
        CacheRetention::Short => {
            if crate::sim::mutated(crate::sim::Mutation::ShortRetentionEmitsLongCache) {
                Some(json!({ "type": "ephemeral", "ttl": "1h" }))
            } else {
                Some(json!({ "type": "ephemeral" }))
            }
        }
        CacheRetention::Long => Some(json!({ "type": "ephemeral", "ttl": "1h" })),
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct AnthropicEndpoint {
    pub base_url: String,
    pub api_key: Option<String>,
    pub subscription: bool,
}

impl std::fmt::Debug for AnthropicEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicEndpoint")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("subscription", &self.subscription)
            .finish()
    }
}

impl Default for AnthropicEndpoint {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_ANTHROPIC_BASE_URL.to_owned(),
            api_key: None,
            subscription: false,
        }
    }
}

impl AnthropicEndpoint {
    #[must_use]
    pub fn messages_url(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.contains("/v1/messages") {
            trimmed.to_owned()
        } else if self.subscription {
            format!("{trimmed}/v1/messages?beta=true")
        } else {
            format!("{trimmed}/v1/messages")
        }
    }
}

#[must_use]
pub fn to_claude_code_name(name: &str) -> String {
    match name.to_ascii_lowercase().as_str() {
        "read" => "Read".to_owned(),
        "write" => "Write".to_owned(),
        "edit" => "Edit".to_owned(),
        "bash" => "Bash".to_owned(),
        "grep" => "Grep".to_owned(),
        "glob" => "Glob".to_owned(),
        "askuserquestion" => "AskUserQuestion".to_owned(),
        "webfetch" => "WebFetch".to_owned(),
        "websearch" => "WebSearch".to_owned(),
        _ => name.to_owned(),
    }
}

#[must_use]
pub fn from_claude_code_name(name: &str, tools: &[PiToolSpec]) -> String {
    let lower = name.to_ascii_lowercase();
    if let Some(found) = tools
        .iter()
        .find(|tool| tool.name.to_ascii_lowercase() == lower)
    {
        return found.name.clone();
    }
    name.to_owned()
}

fn normalize_tool_call_id(id: &str) -> String {
    let sanitized: String = id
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
    if sanitized.is_empty() {
        "tool_call".to_owned()
    } else {
        sanitized
    }
}

pub fn supports_adaptive_thinking(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("opus-4-6")
        || lower.contains("opus-4.6")
        || lower.contains("sonnet-4-6")
        || lower.contains("sonnet-4.6")
        || lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("haiku-5")
}

pub fn supports_xhigh_effort(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("haiku-5")
}

fn supports_reasoning(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    if supports_adaptive_thinking(&lower) {
        return true;
    }
    if lower.contains("haiku-4-5")
        || lower.contains("haiku-4.5")
        || lower.contains("claude-3-5")
        || lower.contains("claude-3.5")
        || lower.contains("claude-3-haiku")
        || lower.contains("claude-3-opus")
        || lower.contains("claude-3-sonnet")
    {
        return false;
    }
    lower.contains("claude-3-7")
        || lower.contains("claude-3.7")
        || lower.contains("sonnet-4")
        || lower.contains("opus-4")
}

fn map_effort(model: &str, thinking: Thinking) -> Option<&'static str> {
    match thinking {
        Thinking::None => None,
        Thinking::Low => Some("low"),
        Thinking::Medium => Some("medium"),
        Thinking::High => Some("high"),
        Thinking::Xhigh => {
            if supports_xhigh_effort(model) {
                Some("xhigh")
            } else {
                Some("high")
            }
        }
        Thinking::Max | Thinking::Ultra | Thinking::Persistent => Some("max"),
    }
}

fn budget_tokens_for_thinking(thinking: Thinking, max_tokens: u32) -> Option<u32> {
    let raw = match thinking {
        Thinking::None => return None,
        Thinking::Low => 4_096,
        Thinking::Medium => 10_240,
        Thinking::High => 16_384,
        Thinking::Xhigh | Thinking::Max | Thinking::Ultra | Thinking::Persistent => 32_768,
    };
    let cap = max_tokens.saturating_sub(1_024).max(1_024);
    Some(raw.min(cap))
}

#[must_use]
pub fn build_request(
    model: &str,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
    thinking: Thinking,
    max_tokens: u32,
    is_subscription: bool,
) -> Value {
    build_request_with_options(
        model,
        system_prompt,
        messages,
        tools,
        thinking,
        max_tokens,
        is_subscription,
        AnthropicRequestOptions::default(),
    )
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_request_with_options(
    model: &str,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
    thinking: Thinking,
    max_tokens: u32,
    is_subscription: bool,
    options: AnthropicRequestOptions,
) -> Value {
    build_request_inner(
        model,
        system_prompt,
        messages,
        tools,
        thinking,
        max_tokens,
        is_subscription,
        options,
        true,
    )
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_request_uncached(
    model: &str,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
    thinking: Thinking,
    max_tokens: u32,
    is_subscription: bool,
    options: AnthropicRequestOptions,
) -> Value {
    build_request_inner(
        model,
        system_prompt,
        messages,
        tools,
        thinking,
        max_tokens,
        is_subscription,
        options,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_request_inner(
    model: &str,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
    thinking: Thinking,
    max_tokens: u32,
    is_subscription: bool,
    options: AnthropicRequestOptions,
    cache_enabled: bool,
) -> Value {
    let cache_control = if cache_enabled {
        cache_control_value(options.cache_retention)
    } else {
        None
    };
    let mut system_blocks: Vec<Value> = Vec::new();
    if is_subscription {
        let mut block = json!({
            "type": "text",
            "text": CLAUDE_CODE_IDENTITY,
        });
        if let Some(control) = cache_control.as_ref()
            && let Some(obj) = block.as_object_mut()
        {
            obj.insert("cache_control".to_owned(), control.clone());
        }
        system_blocks.push(block);
    }
    if !system_prompt.is_empty() {
        let mut block = json!({
            "type": "text",
            "text": system_prompt,
        });
        if let Some(control) = cache_control.as_ref()
            && let Some(obj) = block.as_object_mut()
        {
            obj.insert("cache_control".to_owned(), control.clone());
        }
        system_blocks.push(block);
    }

    let mut api_tools: Vec<Value> = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        let wire_name = if is_subscription {
            to_claude_code_name(&tool.name)
        } else {
            tool.name.clone()
        };
        let input_schema = if tool.parameters.is_object() {
            crate::types::canonicalize_json(tool.parameters.clone())
        } else {
            json!({ "type": "object", "properties": {} })
        };
        let mut entry = Map::new();
        entry.insert("name".to_owned(), Value::String(wire_name));
        entry.insert(
            "description".to_owned(),
            Value::String(tool.description.clone()),
        );
        entry.insert("input_schema".to_owned(), input_schema);
        if index + 1 == tools.len()
            && let Some(control) = cache_control.as_ref()
        {
            entry.insert("cache_control".to_owned(), control.clone());
        }
        api_tools.push(Value::Object(entry));
    }

    let mut wire_messages: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() {
        match &messages[idx] {
            PiMessage::User { content } => {
                let blocks = convert_user_blocks(content);
                if !blocks.is_empty() {
                    if let Some((role, existing)) = wire_messages.last_mut()
                        && *role == "user"
                    {
                        existing.extend(blocks);
                    } else {
                        wire_messages.push(("user", blocks));
                    }
                }
                idx += 1;
            }
            PiMessage::Assistant { content, .. } => {
                let blocks = convert_assistant_blocks(content, is_subscription);
                if !blocks.is_empty() {
                    wire_messages.push(("assistant", blocks));
                }
                idx += 1;
            }
            PiMessage::ToolResult { .. } => {
                let mut result_blocks: Vec<Value> = Vec::new();
                let mut failed_media: Vec<Value> = Vec::new();
                while idx < messages.len() {
                    let PiMessage::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                        ..
                    } = &messages[idx]
                    else {
                        break;
                    };
                    let mut inner = convert_tool_result_content(content);
                    if *is_error && let Value::Array(blocks) = &mut inner {
                        failed_media.extend(blocks.extract_if(.., |block| block["type"] != "text"));
                    }
                    let mut block = Map::new();
                    block.insert("type".to_owned(), Value::String("tool_result".to_owned()));
                    block.insert(
                        "tool_use_id".to_owned(),
                        Value::String(normalize_tool_call_id(tool_call_id)),
                    );
                    block.insert("content".to_owned(), inner);
                    if *is_error {
                        block.insert("is_error".to_owned(), Value::Bool(true));
                    }
                    result_blocks.push(Value::Object(block));
                    idx += 1;
                }
                result_blocks.extend(failed_media);
                if !result_blocks.is_empty() {
                    if let Some((role, existing)) = wire_messages.last_mut()
                        && *role == "user"
                    {
                        existing.extend(result_blocks);
                    } else {
                        wire_messages.push(("user", result_blocks));
                    }
                }
            }
        }
    }

    if let Some(control) = cache_control
        && let Some((role, blocks)) = wire_messages.last_mut()
        && *role == "user"
        && let Some(obj) = blocks
            .iter_mut()
            .rev()
            .find(|block| {
                !matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
            })
            .and_then(Value::as_object_mut)
    {
        obj.insert("cache_control".to_owned(), control);
    }

    let rendered_messages: Vec<Value> = wire_messages
        .into_iter()
        .map(|(role, content)| {
            json!({
                "role": role,
                "content": content,
            })
        })
        .collect();

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.to_owned()));
    body.insert(
        "max_tokens".to_owned(),
        Value::Number(serde_json::Number::from(max_tokens)),
    );
    body.insert("stream".to_owned(), Value::Bool(true));
    if !system_blocks.is_empty() {
        body.insert("system".to_owned(), Value::Array(system_blocks));
    }
    body.insert("messages".to_owned(), Value::Array(rendered_messages));
    if !api_tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(api_tools));
    }
    if supports_adaptive_thinking(model) {
        match map_effort(model, thinking) {
            Some(effort) => {
                let display = if options.headless {
                    "omitted"
                } else {
                    "summarized"
                };
                body.insert(
                    "thinking".to_owned(),
                    json!({ "type": "adaptive", "display": display }),
                );
                body.insert("output_config".to_owned(), json!({ "effort": effort }));
                body.insert(
                    "context_management".to_owned(),
                    json!({
                        "edits": [{
                            "type": "clear_thinking_20251015",
                            "keep": "all",
                        }],
                    }),
                );
            }
            None => {
                body.insert("thinking".to_owned(), json!({ "type": "disabled" }));
            }
        }
    } else if supports_reasoning(model) {
        if let Some(budget_tokens) = budget_tokens_for_thinking(thinking, max_tokens) {
            body.insert(
                "thinking".to_owned(),
                json!({
                    "type": "enabled",
                    "budget_tokens": budget_tokens,
                }),
            );
        } else {
            body.insert("thinking".to_owned(), json!({ "type": "disabled" }));
        }
    }

    Value::Object(body)
}

fn convert_user_blocks(content: &[PiContent]) -> Vec<Value> {
    let mut blocks = Vec::new();
    for item in content {
        match item {
            PiContent::Text { text } => {
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
            }
            PiContent::Image { mime_type, data } => {
                blocks.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": data,
                    }
                }));
            }
            PiContent::File {
                mime_type,
                data,
                filename,
            } => blocks.push(file_block(mime_type, data, filename.as_deref())),
            _ => {}
        }
    }
    blocks
}

fn file_block(mime_type: &str, data: &str, filename: Option<&str>) -> Value {
    if mime_type != PDF_MIME_TYPE {
        return json!({ "type": "text", "text": file_notice(mime_type, filename) });
    }
    let mut block = json!({
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": mime_type,
            "data": data,
        }
    });
    if let Some(name) = filename
        && let Some(object) = block.as_object_mut()
    {
        object.insert("title".to_owned(), Value::String(name.to_owned()));
    }
    block
}

fn convert_assistant_blocks(content: &[PiContent], is_subscription: bool) -> Vec<Value> {
    let mut blocks = Vec::new();
    for item in content {
        match item {
            PiContent::Text { text } => {
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
            }
            PiContent::Thinking {
                thinking,
                signature,
            } => {
                if let Some(sig) = signature.as_deref().filter(|s| !s.is_empty()) {
                    blocks.push(json!({
                        "type": "thinking",
                        "thinking": thinking,
                        "signature": sig,
                    }));
                }
            }
            PiContent::RedactedThinking { data } => {
                blocks.push(json!({
                    "type": "redacted_thinking",
                    "data": data,
                }));
            }
            PiContent::ToolCall {
                id,
                name,
                arguments,
            } => {
                let wire_name = if is_subscription {
                    to_claude_code_name(name)
                } else {
                    name.clone()
                };
                let input = if arguments.is_object() {
                    arguments.clone()
                } else {
                    json!({})
                };
                blocks.push(json!({
                    "type": "tool_use",
                    "id": normalize_tool_call_id(id),
                    "name": wire_name,
                    "input": input,
                }));
            }
            _ => {}
        }
    }
    blocks
}

fn convert_tool_result_content(content: &[PiContent]) -> Value {
    let has_media = content
        .iter()
        .any(|c| matches!(c, PiContent::Image { .. } | PiContent::File { .. }));
    if !has_media {
        let joined = content
            .iter()
            .filter_map(|c| match c {
                PiContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        return Value::String(joined);
    }
    let blocks: Vec<Value> = content
        .iter()
        .filter_map(|c| match c {
            PiContent::Text { text } => Some(json!({ "type": "text", "text": text })),
            PiContent::Image { mime_type, data } => Some(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": data,
                }
            })),
            PiContent::File {
                mime_type,
                data,
                filename,
            } => Some(file_block(mime_type, data, filename.as_deref())),
            _ => None,
        })
        .collect();
    Value::Array(blocks)
}

enum InFlightBlock {
    Text(String),
    Thinking {
        text: String,
        signature: String,
    },
    RedactedThinking(String),
    ToolUse {
        id: String,
        name: String,
        partial_json: String,
        initial: Value,
    },
    Other,
}

const CUT_STREAM: &str = "Pi Anthropic stream ended without stop_reason";

#[derive(Default)]
struct StreamAccumulator {
    blocks: BTreeMap<usize, InFlightBlock>,
    open_text: Option<usize>,
    usage: PiUsage,
    stop_reason: Option<String>,
    reported_model: Option<String>,
}

impl StreamAccumulator {
    fn handle_sse(
        &mut self,
        data: &str,
        tools: &[PiToolSpec],
        is_subscription: bool,
        call: &mut Call<'_>,
    ) -> std::result::Result<(), Problem> {
        let model_call_index = call.index;
        let events = call.events;
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Ok(());
        };
        let Some(kind) = value.get("type").and_then(Value::as_str) else {
            return Ok(());
        };
        if let Some(index) = self.open_text
            && (matches!(kind, "content_block_start" | "message_stop")
                || (kind == "message_delta" && value["delta"]["stop_reason"].is_string())
                || (kind == "content_block_stop" && value["index"].as_u64() == Some(index as u64)))
        {
            self.open_text = None;
            call.end_text();
        }
        match kind {
            "message_start" => {
                if let Some(message) = value.get("message") {
                    if let Some(model) = message.get("model").and_then(Value::as_str) {
                        self.reported_model = Some(model.to_owned());
                    }
                    if let Some(u) = message.get("usage") {
                        self.usage.input_tokens = u
                            .get("input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(self.usage.input_tokens);
                        self.usage.cached_input_tokens = u
                            .get("cache_read_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(self.usage.cached_input_tokens);
                        self.usage.cache_write_input_tokens = u
                            .get("cache_creation_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(self.usage.cache_write_input_tokens);
                        self.usage.output_tokens = u
                            .get("output_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(self.usage.output_tokens);
                    }
                }
            }
            "content_block_start" => {
                let index = value
                    .get("index")
                    .and_then(Value::as_u64)
                    .map_or(self.blocks.len(), |n| {
                        usize::try_from(n).unwrap_or(self.blocks.len())
                    });
                let block = value.get("content_block").unwrap_or(&Value::Null);
                let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(block_type, "thinking" | "redacted_thinking") {
                    call.start_reasoning();
                }
                let slot = match block_type {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        if !text.is_empty() {
                            self.open_text = Some(index);
                            call.text_delta(&text);
                        }
                        InFlightBlock::Text(text)
                    }
                    "thinking" => {
                        let thinking = block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let signature = block
                            .get("signature")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        if !thinking.is_empty() {
                            publish_json(
                                events,
                                AgentEventKind::ReasoningSummaryDelta,
                                crate::types::delta_payload(model_call_index, &thinking),
                            );
                        }
                        InFlightBlock::Thinking {
                            text: thinking,
                            signature,
                        }
                    }
                    "redacted_thinking" => {
                        let data = block
                            .get("data")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        InFlightBlock::RedactedThinking(data)
                    }
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let raw_name = block.get("name").and_then(Value::as_str).unwrap_or("");
                        let resolved_name = if is_subscription {
                            from_claude_code_name(raw_name, tools)
                        } else {
                            raw_name.to_owned()
                        };
                        let initial = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        InFlightBlock::ToolUse {
                            id,
                            name: resolved_name,
                            partial_json: String::new(),
                            initial,
                        }
                    }
                    _ => InFlightBlock::Other,
                };
                self.blocks.insert(index, slot);
            }
            "content_block_delta" => {
                let Some(index) = value
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|n| usize::try_from(n).ok())
                else {
                    return Ok(());
                };
                let delta = value.get("delta").unwrap_or(&Value::Null);
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                if let Some(slot) = self.blocks.get_mut(&index) {
                    match (slot, delta_type) {
                        (InFlightBlock::Text(buf), "text_delta") => {
                            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                                if !text.is_empty() {
                                    self.open_text = Some(index);
                                    call.text_delta(text);
                                }
                                buf.push_str(text);
                            }
                        }
                        (InFlightBlock::Thinking { text, .. }, "thinking_delta") => {
                            if let Some(chunk) = delta.get("thinking").and_then(Value::as_str) {
                                if !chunk.is_empty() {
                                    publish_json(
                                        events,
                                        AgentEventKind::ReasoningSummaryDelta,
                                        crate::types::delta_payload(model_call_index, chunk),
                                    );
                                }
                                text.push_str(chunk);
                            }
                        }
                        (InFlightBlock::Thinking { signature, .. }, "signature_delta") => {
                            if let Some(sig) = delta.get("signature").and_then(Value::as_str) {
                                signature.push_str(sig);
                            }
                        }
                        (
                            InFlightBlock::ToolUse {
                                id,
                                name,
                                partial_json,
                                ..
                            },
                            "input_json_delta",
                        ) => {
                            call.tool_input(id, name);
                            if let Some(chunk) = delta.get("partial_json").and_then(Value::as_str) {
                                partial_json.push_str(chunk);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = value.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(reason.to_owned());
                }
                if let Some(u) = value.get("usage") {
                    if let Some(v) = u.get("input_tokens").and_then(Value::as_u64) {
                        self.usage.input_tokens = v;
                    }
                    if let Some(v) = u.get("cache_read_input_tokens").and_then(Value::as_u64) {
                        self.usage.cached_input_tokens = v;
                    }
                    if let Some(v) = u.get("cache_creation_input_tokens").and_then(Value::as_u64) {
                        self.usage.cache_write_input_tokens = v;
                    }
                    if let Some(v) = u.get("output_tokens").and_then(Value::as_u64) {
                        self.usage.output_tokens = v;
                    }
                }
            }
            "error" => {
                return Err(if self.stop_reason.is_some() {
                    Problem::new(Cause::Invalid)
                } else {
                    Problem::frame(&value)
                });
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> Result<PiModelResponse> {
        let mut content = Vec::with_capacity(self.blocks.len());
        for (_, slot) in self.blocks {
            match slot {
                InFlightBlock::Text(text) => {
                    content.push(PiContent::Text { text });
                }
                InFlightBlock::Thinking { text, signature } => {
                    content.push(PiContent::Thinking {
                        thinking: text,
                        signature: (!signature.is_empty()).then_some(signature),
                    });
                }
                InFlightBlock::RedactedThinking(data) => {
                    content.push(PiContent::RedactedThinking { data });
                }
                InFlightBlock::ToolUse {
                    id,
                    name,
                    partial_json,
                    initial,
                } => {
                    let arguments = if partial_json.trim().is_empty() {
                        initial
                    } else {
                        match serde_json::from_str::<Value>(&partial_json) {
                            Ok(Value::Object(map)) => Value::Object(map),
                            Ok(_) => crate::types::unparsed_tool_arguments(
                                &partial_json,
                                "tool input must be a JSON object",
                            ),
                            Err(error) => crate::types::unparsed_tool_arguments(
                                &partial_json,
                                &error.to_string(),
                            ),
                        }
                    };
                    content.push(PiContent::ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                InFlightBlock::Other => {}
            }
        }

        if self.stop_reason.is_none() {
            return Err(NanocodeError::MalformedResponse { detail: CUT_STREAM });
        }

        Ok(PiModelResponse {
            content,
            usage: self.usage,
            stop_reason: self.stop_reason,
            reported_model: self.reported_model,
            provider: Some(crate::types::ProviderKind::Anthropic),
        })
    }
}

fn publish_json(events: &AgentEventPublisher, kind: AgentEventKind, payload: Value) {
    if let Ok(encoded) = EventPayload::encode(&payload) {
        let _ = events.publish_next(kind, encoded);
    }
}

pub async fn run_stream(
    sender: &dyn Sender,
    endpoint: &AnthropicEndpoint,
    body: &Value,
    tools: &[PiToolSpec],
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    run_stream_call(sender, endpoint, body, tools, 0, events).await
}

pub async fn run_stream_call(
    sender: &dyn Sender,
    endpoint: &AnthropicEndpoint,
    body: &Value,
    tools: &[PiToolSpec],
    model_call_index: u32,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    let model = body["model"].as_str().unwrap_or("unknown");
    let thinking = &body["thinking"];
    let (mode, effort) = match thinking["type"].as_str() {
        Some("adaptive") => (
            "adaptive",
            body["output_config"]["effort"]
                .as_str()
                .unwrap_or("unknown")
                .to_owned(),
        ),
        Some("enabled") => (
            "budget",
            thinking["budget_tokens"]
                .as_u64()
                .map_or_else(|| "unknown".to_owned(), |tokens| tokens.to_string()),
        ),
        _ => ("disabled", "none".to_owned()),
    };
    let mut call = Call::new(model_call_index, events, model, mode, &effort);
    let response = stream(sender, endpoint, body, tools, &mut call).await?;
    call.complete(response)
}

pub(crate) async fn stream(
    sender: &dyn Sender,
    endpoint: &AnthropicEndpoint,
    body: &Value,
    tools: &[PiToolSpec],
    call: &mut Call<'_>,
) -> Result<PiModelResponse> {
    let url = endpoint.messages_url();
    let payload = serde_json::to_vec(body).map_err(|error| {
        NanocodeError::InvalidRequest(format!("serialize Anthropic body: {error}"))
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
        headers.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static(DEFAULT_ANTHROPIC_VERSION),
        );
        headers.insert(
            HeaderName::from_static("anthropic-beta"),
            HeaderValue::from_static(if endpoint.subscription {
                SUBSCRIPTION_ANTHROPIC_BETAS
            } else {
                DEFAULT_ANTHROPIC_BETAS
            }),
        );
        if endpoint.subscription {
            headers.insert(
                HeaderName::from_static("user-agent"),
                HeaderValue::from_static(CLAUDE_CLI_USER_AGENT),
            );
            headers.insert(
                HeaderName::from_static("x-app"),
                HeaderValue::from_static("cli"),
            );
            headers.insert(
                HeaderName::from_static("anthropic-dangerous-direct-browser-access"),
                HeaderValue::from_static("true"),
            );
        }
        if let Some(api_key) = endpoint.api_key.as_deref().filter(|key| !key.is_empty()) {
            if endpoint.subscription || api_key.contains("sk-ant-oat") {
                if let Ok(val) = HeaderValue::from_str(&format!("Bearer {api_key}")) {
                    headers.insert(HeaderName::from_static("authorization"), val);
                }
            } else if let Ok(val) = HeaderValue::from_str(api_key) {
                headers.insert(HeaderName::from_static("x-api-key"), val);
            }
        }

        let request = Request {
            method: Method::POST,
            url: url.clone(),
            headers,
            body: RequestBody::from(payload.clone()),
        };

        let Some(body_stream) = call
            .send(sender, request, endpoint.api_key.as_deref())
            .await?
        else {
            continue;
        };
        let mut state = StreamAccumulator::default();
        if !call
            .read_stream(body_stream, |data, _, call| {
                state.handle_sse(data, tools, endpoint.subscription, call)
            })
            .await?
        {
            continue;
        }
        if state.stop_reason.is_none() {
            call.retry_cut().await?;
            continue;
        }

        return state.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_agent_core::events::WithheldToolInput;

    #[test]
    fn withheld_arguments_signal_their_call() -> Result<()> {
        let (publisher, mut events) = AgentEventPublisher::channel("test");
        let mut state = StreamAccumulator::default();
        let mut call = Call::new(0, &publisher, "test", "disabled", "none");
        call.withheld_input =
            WithheldToolInput::since(nanocode_platform::now() - WithheldToolInput::INTERVAL);
        let delta = json!({"type":"content_block_delta","index":0,
            "delta":{"type":"input_json_delta","partial_json":"{"}});
        for frame in [
            json!({"type":"content_block_start","index":0,
                "content_block":{"type":"tool_use","id":"call","name":"probe","input":{}}}),
            delta.clone(),
            delta,
        ] {
            state.handle_sse(&frame.to_string(), &[], false, &mut call)?;
        }
        crate::retry::assert_withheld_input(&mut events, "call");
        Ok(())
    }

    #[test]
    fn anthropic_effort_matrix_emits_adaptive_thinking_and_output_config() {
        assert!(DEFAULT_ANTHROPIC_BETAS.contains("effort-2025-11-24"));
        assert!(SUBSCRIPTION_ANTHROPIC_BETAS.contains("effort-2025-11-24"));

        let models = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"];
        let levels = [
            (Thinking::Medium, "medium"),
            (Thinking::High, "high"),
            (Thinking::Xhigh, "xhigh"),
        ];
        let messages = vec![PiMessage::user_text("solve the task")];

        for model in models {
            for (thinking, expected) in levels {
                for is_subscription in [false, true] {
                    let body = build_request_with_options(
                        model,
                        "system",
                        &messages,
                        &[],
                        thinking,
                        16_384,
                        is_subscription,
                        AnthropicRequestOptions {
                            headless: true,
                            cache_retention: CacheRetention::Short,
                        },
                    );
                    assert_eq!(body["model"], model);
                    assert_eq!(body["output_config"]["effort"], expected);
                    assert_eq!(body["thinking"]["type"], "adaptive");
                    assert_eq!(body["thinking"]["display"], "omitted");
                    assert_eq!(
                        body["context_management"]["edits"][0]["type"],
                        "clear_thinking_20251015"
                    );
                }
            }
        }
    }

    #[test]
    fn failed_tool_results_hold_only_text() {
        let text = |text: &str| PiContent::Text {
            text: text.to_owned(),
        };
        let image = |data: &str| PiContent::Image {
            mime_type: "image/png".to_owned(),
            data: data.to_owned(),
        };
        let result = |id: &str, content, is_error| PiMessage::ToolResult {
            tool_call_id: id.to_owned(),
            tool_name: "python".to_owned(),
            content,
            is_error,
        };
        let messages = [
            result("image", vec![text("hung"), image("QQ==")], true),
            result(
                "pdf",
                vec![
                    text("raised"),
                    PiContent::File {
                        mime_type: PDF_MIME_TYPE.to_owned(),
                        data: "JVBERi0=".to_owned(),
                        filename: None,
                    },
                ],
                true,
            ),
            result("fine", vec![text("shown"), image("Qg==")], false),
        ];
        let body = build_request_uncached(
            "claude-opus-5-5",
            "",
            &messages,
            &[],
            Thinking::Medium,
            16_384,
            false,
            AnthropicRequestOptions {
                headless: true,
                cache_retention: CacheRetention::Short,
            },
        );
        let png = |data: &str| json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
        assert_eq!(
            body["messages"],
            json!([{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "image", "is_error": true,
                    "content": [{"type": "text", "text": "hung"}]},
                {"type": "tool_result", "tool_use_id": "pdf", "is_error": true,
                    "content": [{"type": "text", "text": "raised"}]},
                {"type": "tool_result", "tool_use_id": "fine",
                    "content": [{"type": "text", "text": "shown"}, png("Qg==")]},
                png("QQ=="),
                {"type": "document", "source": {
                    "type": "base64", "media_type": "application/pdf", "data": "JVBERi0=",
                }},
            ]}])
        );
    }
}
