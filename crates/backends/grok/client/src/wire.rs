use crate::models::{default_max_output_tokens, normalize_model_id, reasoning_effort_wire};
use crate::sim::{ClientMutation, client_mutated};
use crate::types::{ContentPart, GrokItem, GrokToolSpec, HostedTool, ToolChoice};
use nanocode_http::header::{HeaderMap, HeaderName, HeaderValue};
use nanocode_types_core::Thinking;
use serde_json::{Map, Value, json};

pub const GROK_USER_AGENT: &str = "grok-shell/1.0.106 (linux; x86_64)";

#[derive(Clone, Debug)]
pub struct ResponsesRequest<'a> {
    pub model: &'a str,
    pub session_id: &'a str,
    pub request_id: &'a str,
    pub turn_index: Option<u64>,
    pub thinking: Thinking,
    pub max_output_tokens: Option<u32>,
    pub items: &'a [GrokItem],
    pub tools: &'a [GrokToolSpec],
    pub hosted_tools: &'a [HostedTool],
    pub tool_choice: Option<ToolChoice>,
    pub stream: bool,
}

#[must_use]
pub fn build_responses_body(request: &ResponsesRequest<'_>) -> Value {
    let model = normalize_model_id(request.model);
    let max_output_tokens = request
        .max_output_tokens
        .unwrap_or_else(|| default_max_output_tokens(&model));
    let mut input = Vec::with_capacity(request.items.len());
    for item in request.items {
        push_input_item(&mut input, item);
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.clone()));
    body.insert("input".to_owned(), Value::Array(input));
    body.insert("max_output_tokens".to_owned(), json!(max_output_tokens));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    if !client_mutated(ClientMutation::StoreNotFalse) {
        body.insert("store".to_owned(), Value::Bool(false));
    }

    let mut includes = vec![Value::String("reasoning.encrypted_content".to_owned())];
    if request
        .hosted_tools
        .iter()
        .any(|tool| matches!(tool, HostedTool::WebSearch | HostedTool::XSearch))
    {
        includes.push(Value::String("no_inline_citations".to_owned()));
    }
    body.insert("include".to_owned(), Value::Array(includes));

    if !request.session_id.is_empty() && !client_mutated(ClientMutation::PromptCacheKeyOmitted) {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(request.session_id.to_owned()),
        );
    }

    let mut reasoning = Map::new();
    if let Some(effort) = reasoning_effort_wire(&model, request.thinking) {
        reasoning.insert("effort".to_owned(), Value::String(effort.to_owned()));
    }
    reasoning.insert("summary".to_owned(), Value::String("concise".to_owned()));
    body.insert("reasoning".to_owned(), Value::Object(reasoning));

    let tools = build_tools(request.tools, request.hosted_tools);
    if !tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(tools));
    }
    if let Some(choice) = &request.tool_choice {
        body.insert("tool_choice".to_owned(), encode_tool_choice(choice));
    }

    let mut value = Value::Object(body);
    patch_reasoning_text_types(&mut value);
    value
}

#[must_use]
pub fn build_compact_body(model: &str, items: &[GrokItem]) -> Value {
    let model = normalize_model_id(model);
    let mut input = Vec::with_capacity(items.len());
    for item in items {
        push_input_item(&mut input, item);
    }
    let mut value = json!({
        "model": model,
        "input": input,
    });
    patch_reasoning_text_types(&mut value);
    value
}

pub fn patch_reasoning_text_types(body: &mut Value) {
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    for item in input {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            continue;
        }
        let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in content {
            if let Some(object) = part.as_object_mut() {
                object
                    .entry("type".to_owned())
                    .or_insert_with(|| Value::String("reasoning_text".to_owned()));
            }
        }
    }
}

fn push_input_item(out: &mut Vec<Value>, item: &GrokItem) {
    match item {
        GrokItem::System { content } => {
            out.push(json!({
                "type": "message",
                "role": "system",
                "content": content,
            }));
        }
        GrokItem::User { content, .. } => {
            let encoded = encode_user_content(content);
            out.push(json!({
                "type": "message",
                "role": "user",
                "content": encoded,
            }));
        }
        GrokItem::Reasoning { item } => {
            if client_mutated(ClientMutation::ReasoningEncryptedDropped) {
                return;
            }
            let mut cleaned = item.clone();
            if let Some(object) = cleaned.as_object_mut() {
                object.remove("status");
            }
            out.push(cleaned);
        }
        GrokItem::Assistant {
            content,
            tool_calls,
            ..
        } => {
            if !content.is_empty() {
                out.push(json!({
                    "type": "message",
                    "role": "assistant",
                    "content": content,
                }));
            }
            for call in tool_calls {
                let trimmed = call.arguments.trim();
                let arguments = if trimmed.is_empty()
                    || serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments).is_err()
                {
                    "{}"
                } else {
                    call.arguments.as_str()
                };
                out.push(json!({
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": arguments,
                }));
            }
        }
        GrokItem::ToolResult {
            call_id,
            content,
            images,
            ..
        } => {
            let output = if images.is_empty() {
                Value::String(content.clone())
            } else {
                let mut parts = vec![json!({
                    "type": "input_text",
                    "text": content,
                })];
                for attachment in images {
                    match attachment {
                        ContentPart::Image { .. } | ContentPart::File { .. } => {
                            parts.push(encode_content_part(attachment));
                        }
                        ContentPart::Text { .. } => {}
                    }
                }
                Value::Array(parts)
            };
            out.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": output,
            }));
        }
        GrokItem::BackendToolCall { item } | GrokItem::Compaction { item } => {
            out.push(item.clone());
        }
    }
}

fn encode_content_part(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text { text } => json!({
            "type": "input_text",
            "text": text,
        }),
        ContentPart::Image { url } => json!({
            "type": "input_image",
            "detail": "auto",
            "image_url": url,
        }),
        ContentPart::File {
            file_data,
            filename,
        } => {
            let mut obj = Map::new();
            obj.insert("type".to_owned(), Value::String("input_file".to_owned()));
            obj.insert("file_data".to_owned(), Value::String(file_data.clone()));
            if let Some(name) = filename.as_deref().filter(|name| !name.is_empty()) {
                obj.insert("filename".to_owned(), Value::String(name.to_owned()));
            }
            Value::Object(obj)
        }
    }
}

fn encode_user_content(parts: &[ContentPart]) -> Value {
    if let [ContentPart::Text { text }] = parts {
        return Value::String(text.clone());
    }
    let items: Vec<Value> = parts.iter().map(encode_content_part).collect();
    Value::Array(items)
}

fn build_tools(tools: &[GrokToolSpec], hosted: &[HostedTool]) -> Vec<Value> {
    let mut out = Vec::with_capacity(tools.len() + hosted.len());
    for tool in tools {
        if hosted
            .iter()
            .any(|hosted_tool| hosted_tool.wire_name() == tool.name)
        {
            continue;
        }
        out.push(json!({
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }));
    }
    for hosted_tool in hosted {
        out.push(json!({ "type": hosted_tool.wire_name() }));
    }
    out
}

fn encode_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => Value::String("auto".to_owned()),
        ToolChoice::None => Value::String("none".to_owned()),
        ToolChoice::Required => Value::String("required".to_owned()),
        ToolChoice::Function(name) => json!({
            "type": "function",
            "name": name,
        }),
    }
}

pub fn build_headers(
    api_key: Option<&str>,
    model: &str,
    session_id: &str,
    request_id: &str,
    turn_index: Option<u64>,
    transient_retry: u32,
    accept_sse: bool,
) -> HeaderMap {
    let mut headers = HeaderMap::new();
    insert_header(&mut headers, "content-type", "application/json");
    insert_header(&mut headers, "user-agent", GROK_USER_AGENT);
    if accept_sse {
        insert_header(&mut headers, "accept", "text/event-stream");
    } else {
        insert_header(&mut headers, "accept", "application/json");
    }
    if let Some(key) = api_key.filter(|key| !key.trim().is_empty()) {
        insert_header(&mut headers, "authorization", &format!("Bearer {key}"));
    }
    if !session_id.is_empty() && !client_mutated(ClientMutation::PromptCacheKeyOmitted) {
        insert_header(&mut headers, "x-grok-conv-id", session_id);
        insert_header(&mut headers, "x-grok-session-id", session_id);
        insert_header(&mut headers, "x-grok-agent-id", session_id);
    }
    if !request_id.is_empty() {
        insert_header(&mut headers, "x-grok-req-id", request_id);
    }
    if !model.is_empty() {
        insert_header(&mut headers, "x-grok-model-override", model);
    }
    if let Some(index) = turn_index {
        insert_header(&mut headers, "x-grok-turn-idx", &index.to_string());
    }
    if transient_retry > 0 {
        insert_header(
            &mut headers,
            "x-grok-transient-retry",
            &transient_retry.to_string(),
        );
    }
    headers
}

fn insert_header(headers: &mut HeaderMap, name: &str, value: &str) {
    if let (Ok(header_name), Ok(header_value)) = (
        HeaderName::from_bytes(name.as_bytes()),
        HeaderValue::from_str(value),
    ) {
        headers.insert(header_name, header_value);
    }
}
