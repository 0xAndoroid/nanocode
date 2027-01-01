use crate::sim::{ClientMutation, client_mutated};
use crate::types::{GrokError, GrokItem, GrokResponse, GrokToolCall, GrokUsage, IncompleteReason};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub enum StreamDelta {
    Text(String),
    Thinking(String),
}

#[derive(Default)]
pub struct SseDecoder {
    pending: Vec<u8>,
    event: Option<String>,
    data: Option<String>,
}

impl SseDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<(Option<String>, String)> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=end).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let text = String::from_utf8_lossy(&line).into_owned();
            self.line(&text, &mut out);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<(Option<String>, String)> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let remaining = std::mem::take(&mut self.pending);
            let text = String::from_utf8_lossy(&remaining);
            self.line(text.trim_end_matches(['\r', '\n']), &mut out);
        }
        self.line("", &mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<(Option<String>, String)>) {
        if line.is_empty() {
            let event = self.event.take();
            if let Some(data) = self.data.take() {
                out.push((event, data));
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event = Some(rest.strip_prefix(' ').unwrap_or(rest).to_owned());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let rest = rest.strip_prefix(' ').unwrap_or(rest);
            match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(rest);
                }
                None => self.data = Some(rest.to_owned()),
            }
        }
    }
}

#[derive(Default)]
pub struct StreamAccumulator {
    fallback_model: String,
    response_id: Option<String>,
    text_deltas: String,
    call_args: BTreeMap<u64, String>,
    call_meta: BTreeMap<u64, (String, String)>,
    output_items: Vec<Value>,
    terminal: Option<GrokResponse>,
}

impl StreamAccumulator {
    #[must_use]
    pub fn new(model: String) -> Self {
        Self {
            fallback_model: model,
            ..Self::default()
        }
    }

    pub fn handle_frame(
        &mut self,
        event_name: Option<&str>,
        data: &str,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<(), GrokError> {
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|error| GrokError::Stream(format!("invalid SSE JSON: {error}")))?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or(event_name)
            .unwrap_or_default();
        match kind {
            "response.created" | "response.in_progress" | "response.queued" => {
                if let Some(id) = value.pointer("/response/id").and_then(Value::as_str) {
                    self.response_id = Some(id.to_owned());
                }
            }
            "response.output_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    self.text_deltas.push_str(delta);
                    on_delta(StreamDelta::Text(delta.to_owned()));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str)
                    && !delta.is_empty()
                {
                    on_delta(StreamDelta::Thinking(delta.to_owned()));
                }
            }
            "response.output_item.added" => {
                if let Some(item) = value.get("item")
                    && item.get("type").and_then(Value::as_str) == Some("function_call")
                    && let Some(index) = value.get("output_index").and_then(Value::as_u64)
                {
                    let call_id = item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    self.call_meta.insert(index, (call_id, name));
                }
            }
            "response.function_call_arguments.delta" => {
                if let (Some(index), Some(delta)) = (
                    value.get("output_index").and_then(Value::as_u64),
                    value.get("delta").and_then(Value::as_str),
                ) {
                    self.call_args.entry(index).or_default().push_str(delta);
                }
            }
            "response.output_item.done" => {
                if let Some(item) = value.get("item") {
                    self.output_items.push(item.clone());
                }
            }
            "response.completed" => {
                let response = value.get("response").unwrap_or(&value);
                let has_output = response
                    .get("output")
                    .and_then(Value::as_array)
                    .is_some_and(|items| !items.is_empty());
                let mut decoded = decode_response_object(response, &self.fallback_model)?;
                if !has_output && !self.output_items.is_empty() {
                    decoded = decode_output_items(
                        decoded.response_id.or_else(|| self.response_id.clone()),
                        decoded.model,
                        &self.output_items,
                        decoded.usage,
                        decoded.incomplete,
                    )?;
                }
                if decoded.text.is_empty() && !self.text_deltas.is_empty() {
                    decoded.text = self.text_deltas.clone();
                    if decoded.tool_calls.is_empty() {
                        decoded.items.push(GrokItem::Assistant {
                            content: decoded.text.clone(),
                            tool_calls: Vec::new(),
                            model: Some(decoded.model.clone()),
                        });
                    }
                }
                self.terminal = Some(decoded);
            }
            "response.incomplete" => {
                let response = value.get("response").unwrap_or(&value);
                let reason_raw = response
                    .pointer("/incomplete_details/reason")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let reason = IncompleteReason::parse(reason_raw);
                let has_output = response
                    .get("output")
                    .and_then(Value::as_array)
                    .is_some_and(|items| !items.is_empty());
                let mut decoded = decode_response_object(response, &self.fallback_model)?;
                decoded.incomplete = Some(reason.clone());
                if !has_output && !self.output_items.is_empty() {
                    decoded = decode_output_items(
                        decoded.response_id.or_else(|| self.response_id.clone()),
                        decoded.model,
                        &self.output_items,
                        decoded.usage,
                        Some(reason),
                    )?;
                }
                if decoded.text.is_empty() && !self.text_deltas.is_empty() {
                    decoded.text = self.text_deltas.clone();
                    if decoded.tool_calls.is_empty() {
                        decoded.items.push(GrokItem::Assistant {
                            content: decoded.text.clone(),
                            tool_calls: Vec::new(),
                            model: Some(decoded.model.clone()),
                        });
                    }
                }
                self.terminal = Some(decoded);
            }
            "response.failed" => {
                let error = value
                    .pointer("/response/error")
                    .or_else(|| value.get("error"));
                return Err(classify_error_object(error, "response.failed"));
            }
            "error" | "response.error" => {
                let error = value.get("error").unwrap_or(&value);
                return Err(classify_error_object(Some(error), "stream error"));
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish(self) -> Result<GrokResponse, GrokError> {
        if let Some(response) = self.terminal {
            return Ok(response);
        }
        if !self.output_items.is_empty() {
            return decode_output_items(
                self.response_id,
                self.fallback_model,
                &self.output_items,
                GrokUsage::default(),
                None,
            );
        }
        Err(GrokError::Stream(
            "Responses SSE stream ended before response.completed".to_owned(),
        ))
    }
}

pub fn decode_response_object(
    response: &Value,
    fallback_model: &str,
) -> Result<GrokResponse, GrokError> {
    let response_id = response
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let model = response
        .get("model")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or(fallback_model)
        .to_owned();
    let usage = decode_usage(response);
    let incomplete = response
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
        .map(IncompleteReason::parse);
    let output = response
        .get("output")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    decode_output_items(response_id, model, output, usage, incomplete)
}

fn decode_output_items(
    response_id: Option<String>,
    model: String,
    output: &[Value],
    usage: GrokUsage,
    incomplete: Option<IncompleteReason>,
) -> Result<GrokResponse, GrokError> {
    let mut items = Vec::with_capacity(output.len() + 1);
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for entry in output {
        let kind = entry
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "message" => {
                if let Some(parts) = entry.get("content").and_then(Value::as_array) {
                    for part in parts {
                        if part.get("type").and_then(Value::as_str) == Some("output_text")
                            && let Some(piece) = part.get("text").and_then(Value::as_str)
                        {
                            if !text.is_empty() && !piece.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(piece);
                        }
                    }
                }
            }
            "function_call" => {
                let call_id = entry
                    .get("call_id")
                    .or_else(|| entry.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let arguments = entry
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}")
                    .to_owned();
                tool_calls.push(GrokToolCall {
                    id: call_id,
                    name,
                    arguments,
                });
            }
            "reasoning" => {
                items.push(GrokItem::Reasoning {
                    item: entry.clone(),
                });
            }
            "web_search_call" | "custom_tool_call" | "code_interpreter_call" => {
                items.push(GrokItem::BackendToolCall {
                    item: entry.clone(),
                });
            }
            "compaction" => {
                items.push(GrokItem::Compaction {
                    item: entry.clone(),
                });
            }
            _ => {}
        }
    }
    if !text.is_empty() || !tool_calls.is_empty() {
        items.push(GrokItem::Assistant {
            content: text.clone(),
            tool_calls: tool_calls.clone(),
            model: Some(model.clone()),
        });
    }
    Ok(GrokResponse {
        response_id,
        model,
        items,
        text,
        tool_calls,
        usage,
        incomplete,
        context_window_header: None,
        max_completion_tokens_header: None,
    })
}

#[must_use]
pub fn decode_usage(response: &Value) -> GrokUsage {
    let usage = response.get("usage");
    let input_tokens = usage
        .and_then(|value| value.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_input_tokens = usage
        .and_then(|value| value.pointer("/input_tokens_details/cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output_tokens = usage
        .and_then(|value| value.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .and_then(|value| value.pointer("/output_tokens_details/reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let context_details = usage.and_then(|value| value.get("context_details"));
    let context_total = if client_mutated(ClientMutation::ContextDetailsIgnored) {
        None
    } else {
        context_details
            .and_then(|details| {
                let ctx_input = details.get("input_tokens").and_then(Value::as_u64);
                let ctx_output = details.get("output_tokens").and_then(Value::as_u64);
                match (ctx_input, ctx_output) {
                    (Some(inp), Some(out)) => Some(inp.saturating_add(out)),
                    (Some(inp), None) => Some(inp),
                    (None, Some(out)) => Some(out),
                    (None, None) => details.get("total_tokens").and_then(Value::as_u64),
                }
            })
            .or_else(|| {
                response
                    .pointer("/context_details/total_tokens")
                    .and_then(Value::as_u64)
            })
            .filter(|tokens| *tokens > 0)
    };
    let total_tokens = context_total
        .or_else(|| {
            usage
                .and_then(|value| value.get("total_tokens"))
                .and_then(Value::as_u64)
        })
        .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
    let cost_in_usd_ticks = usage
        .and_then(|value| value.get("cost_in_usd_ticks"))
        .and_then(Value::as_i64);
    GrokUsage {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        reasoning_tokens,
        total_tokens,
        cost_in_usd_ticks,
    }
}

#[must_use]
pub fn classify_error_object(error: Option<&Value>, fallback: &str) -> GrokError {
    let code = error
        .and_then(|value| value.get("code"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let message = error
        .and_then(|value| value.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(fallback);
    classify_status_and_text(None, Some(code), message, None, None)
}

#[must_use]
pub fn is_context_length_text(code: Option<&str>, message: &str) -> bool {
    let code_lower = code.unwrap_or_default().to_ascii_lowercase();
    if matches!(
        code_lower.as_str(),
        "context_length_exceeded" | "max_prompt_tokens" | "prompt_too_long"
    ) {
        return true;
    }
    let lower = message.to_ascii_lowercase();
    lower.contains("context_length_exceeded")
        || lower.contains("max_prompt_tokens")
        || lower.contains("maximum context length")
        || lower.contains("exceeds the context window")
        || lower.contains("prompt is too long")
        || lower.contains("exceeds the maximum number of tokens")
        || (lower.contains("context") && lower.contains("token") && lower.contains("limit"))
}

#[must_use]
pub fn classify_status_and_text(
    status: Option<u16>,
    code: Option<&str>,
    message: &str,
    retry_after_secs: Option<u64>,
    should_retry: Option<bool>,
) -> GrokError {
    let lower = message.to_ascii_lowercase();
    if status == Some(401) {
        return GrokError::Auth(message.to_owned());
    }
    if status == Some(403) {
        if let Some(code) = code.filter(|value| !value.is_empty()) {
            return GrokError::InvalidRequest(format!("{code}: {message}"));
        }
        return GrokError::InvalidRequest(message.to_owned());
    }
    if status == Some(413) {
        return GrokError::PayloadTooLarge(message.to_owned());
    }
    if is_context_length_text(code, message) {
        return GrokError::ContextLengthExceeded(message.to_owned());
    }
    if lower.contains("encrypted_content")
        || code.is_some_and(|value| value.to_ascii_lowercase().contains("encrypted"))
    {
        return GrokError::EncryptedContent(message.to_owned());
    }
    if status == Some(429) {
        return GrokError::RateLimited {
            message: message.to_owned(),
            retry_after_secs,
            should_retry,
        };
    }
    if matches!(status, Some(408 | 500..=599)) || status.is_none() && code == Some("server_error") {
        return GrokError::Transient {
            status,
            message: message.to_owned(),
            retry_after_secs,
            should_retry,
        };
    }
    if let Some(code) = code.filter(|value| !value.is_empty()) {
        return GrokError::InvalidRequest(format!("{code}: {message}"));
    }
    GrokError::InvalidRequest(message.to_owned())
}
