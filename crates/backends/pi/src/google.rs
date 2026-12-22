use crate::retry::{Call, read_stream};
use crate::types::{
    PDF_MIME_TYPE, PiContent, PiMessage, PiModelResponse, PiToolSpec, PiUsage, ProviderKind,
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

pub const DEFAULT_GOOGLE_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

#[derive(Clone, Debug)]
pub struct GoogleEndpoint {
    pub base_url: String,
    pub api_key: Option<String>,
}

impl Default for GoogleEndpoint {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_GOOGLE_BASE_URL.to_owned(),
            api_key: None,
        }
    }
}

impl GoogleEndpoint {
    #[cfg(not(target_family = "wasm"))]
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("GEMINI_API_KEY")
            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
            .ok()
            .filter(|v| !v.trim().is_empty())?;
        let base_url = std::env::var("GEMINI_BASE_URL")
            .or_else(|_| std::env::var("GOOGLE_BASE_URL"))
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_GOOGLE_BASE_URL.to_owned());
        Some(Self {
            base_url,
            api_key: Some(api_key),
        })
    }

    pub fn stream_url(&self, model: &str) -> String {
        let base = self.base_url.trim_end_matches('/');
        let normalized = normalize_model_id(model);
        format!("{base}/models/{normalized}:streamGenerateContent?alt=sse")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GoogleRequestOptions<'a> {
    pub model: &'a str,
    pub thinking: Thinking,
    pub max_output_tokens: u32,
}

fn normalize_model_id(model: &str) -> &str {
    model
        .strip_prefix("models/")
        .or_else(|| model.strip_prefix("google/"))
        .unwrap_or(model)
}

fn gemini_major_version(model: &str) -> Option<u32> {
    let lower = model.to_ascii_lowercase();
    let idx = lower.find("gemini")?;
    let rest = &lower[idx + "gemini".len()..];
    let rest = rest.strip_prefix("-live").unwrap_or(rest);
    let rest = rest.strip_prefix('-')?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

pub fn uses_google_thinking_level(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    if gemini_major_version(&lower).is_some_and(|v| v >= 3) {
        return true;
    }
    lower == "gemini-flash-latest"
        || lower == "gemini-flash-lite-latest"
        || lower.contains("gemma-4")
        || lower.contains("gemma4")
}

pub fn requires_tool_call_id(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.starts_with("claude-")
        || lower.starts_with("gpt-oss-")
        || gemini_major_version(&lower).is_some_and(|v| v >= 3)
}

enum FilePart {
    Inline(Value),
    Notice(String),
}

fn inline_data(mime_type: &str, data: &str) -> Value {
    json!({
        "inlineData": {
            "mimeType": mime_type,
            "data": data,
        }
    })
}

pub(crate) fn reads_pdf(model: &str) -> bool {
    !normalize_model_id(model)
        .to_ascii_lowercase()
        .starts_with("gemma")
        || crate::sim::mutated(crate::sim::Mutation::GemmaFileSent)
}

fn file_part(model: &str, mime_type: &str, data: &str, filename: Option<&str>) -> FilePart {
    if mime_type == PDF_MIME_TYPE && reads_pdf(model) {
        FilePart::Inline(inline_data(mime_type, data))
    } else {
        FilePart::Notice(file_notice(mime_type, filename))
    }
}

fn supports_multimodal_function_response(model: &str) -> bool {
    gemini_major_version(model).is_none_or(|v| v >= 3)
}

pub fn supports_strict_tool_sampling(model: &str) -> bool {
    gemini_major_version(model).is_some_and(|v| v >= 3)
}

fn supports_xhigh_level(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    if gemini_major_version(&lower).is_some_and(|v| v >= 4) {
        return !lower.contains("carbon") && !lower.contains("argon");
    }
    false
}

fn thinking_config(model: &str, thinking: Thinking) -> Value {
    let lower = model.to_ascii_lowercase();
    if uses_google_thinking_level(&lower) {
        match thinking {
            Thinking::None => {
                if gemini_major_version(&lower).is_some_and(|v| v >= 4) {
                    json!({ "thinkingLevel": "LOW" })
                } else {
                    json!({ "thinkingBudget": 0 })
                }
            }
            Thinking::Low => json!({ "includeThoughts": true, "thinkingLevel": "LOW" }),
            Thinking::Medium => json!({ "includeThoughts": true, "thinkingLevel": "MEDIUM" }),
            Thinking::High => json!({ "includeThoughts": true, "thinkingLevel": "HIGH" }),
            Thinking::Xhigh | Thinking::Max | Thinking::Ultra | Thinking::Persistent => {
                let level = if supports_xhigh_level(&lower) {
                    "XHIGH"
                } else {
                    "HIGH"
                };
                json!({ "includeThoughts": true, "thinkingLevel": level })
            }
        }
    } else {
        match thinking {
            Thinking::None => json!({ "thinkingBudget": 0 }),
            Thinking::Low => json!({ "includeThoughts": true, "thinkingBudget": 2048 }),
            Thinking::Medium => json!({ "includeThoughts": true, "thinkingBudget": 8192 }),
            Thinking::High
            | Thinking::Xhigh
            | Thinking::Max
            | Thinking::Ultra
            | Thinking::Persistent => {
                let budget = if lower.contains("2.5-pro") {
                    32_768
                } else {
                    24_576
                };
                json!({ "includeThoughts": true, "thinkingBudget": budget })
            }
        }
    }
}

fn is_valid_thought_signature(sig: &str) -> bool {
    if sig.is_empty() || !sig.len().is_multiple_of(4) {
        return false;
    }
    sig.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'_' | b'-' | b'='))
}

fn normalize_tool_call_id(model: &str, id: &str) -> String {
    if !requires_tool_call_id(model) {
        return id.to_owned();
    }
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect()
}

fn rewrite_const_as_enum(schema: &Value, is_name_map: bool) -> Value {
    match schema {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| rewrite_const_as_enum(item, false))
                .collect(),
        ),
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::new();
            for key in keys {
                let val = &map[key];
                let transformed = if is_name_map || is_subschema_key(key) {
                    rewrite_const_as_enum(val, false)
                } else if is_name_map_key(key) {
                    rewrite_const_as_enum(val, true)
                } else {
                    val.clone()
                };
                out.insert(key.clone(), transformed);
            }
            if !is_name_map
                && !out.contains_key("enum")
                && let Some(const_val) = out.get("const").cloned()
                && (const_val.is_string() || const_val.is_number())
            {
                out.remove("const");
                out.insert("enum".to_owned(), Value::Array(vec![const_val]));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn is_name_map_key(key: &str) -> bool {
    matches!(
        key,
        "properties"
            | "patternProperties"
            | "$defs"
            | "definitions"
            | "dependentSchemas"
            | "dependencies"
    )
}

fn is_subschema_key(key: &str) -> bool {
    matches!(
        key,
        "additionalProperties"
            | "unevaluatedProperties"
            | "propertyNames"
            | "items"
            | "prefixItems"
            | "additionalItems"
            | "unevaluatedItems"
            | "contains"
            | "allOf"
            | "anyOf"
            | "oneOf"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contentSchema"
    )
}

pub fn build_request_body(
    options: GoogleRequestOptions<'_>,
    system_prompt: &str,
    messages: &[PiMessage],
    tools: &[PiToolSpec],
) -> Value {
    let mut contents: Vec<Value> = Vec::new();
    let include_id = requires_tool_call_id(options.model);
    let multimodal_fr = supports_multimodal_function_response(options.model);

    for message in messages {
        match message {
            PiMessage::User { content } => {
                let mut parts = Vec::new();
                for block in content {
                    match block {
                        PiContent::Text { text } => {
                            parts.push(json!({ "text": text }));
                        }
                        PiContent::Image { mime_type, data } => {
                            parts.push(inline_data(mime_type, data));
                        }
                        PiContent::File {
                            mime_type,
                            data,
                            filename,
                        } => match file_part(options.model, mime_type, data, filename.as_deref()) {
                            FilePart::Inline(part) => parts.push(part),
                            FilePart::Notice(text) => parts.push(json!({ "text": text })),
                        },
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    contents.push(json!({ "role": "user", "parts": parts }));
                }
            }
            PiMessage::Assistant {
                content,
                model: msg_model,
                provider: msg_provider,
            } => {
                let same_provider_and_model = same_google_provider_and_model(
                    *msg_provider,
                    msg_model.as_deref(),
                    options.model,
                );
                let mut tool_sigs: BTreeMap<String, String> = BTreeMap::new();
                let mut trailing_text_sigs: Vec<String> = Vec::new();
                if same_provider_and_model {
                    for block in content {
                        if let PiContent::GoogleThoughtSignature {
                            signature,
                            tool_call_id,
                        } = block
                            && is_valid_thought_signature(signature)
                        {
                            if let Some(id) = tool_call_id {
                                tool_sigs.insert(id.clone(), signature.clone());
                            } else {
                                trailing_text_sigs.push(signature.clone());
                            }
                        }
                    }
                }
                let has_signed_text = !trailing_text_sigs.is_empty();
                let echo_raw_thoughts =
                    crate::sim::mutated(crate::sim::Mutation::GoogleRawThoughtsEchoed);
                let mut parts: Vec<Value> = Vec::new();
                let mut text_sig_iter = trailing_text_sigs.into_iter();
                for block in content {
                    match block {
                        PiContent::Thinking {
                            thinking,
                            signature,
                        } => {
                            if same_provider_and_model {
                                let valid_sig = signature
                                    .as_deref()
                                    .filter(|s| is_valid_thought_signature(s));
                                if !echo_raw_thoughts && valid_sig.is_none() && !has_signed_text {
                                    continue;
                                }
                                if thinking.trim().is_empty() && valid_sig.is_none() {
                                    continue;
                                }
                                let mut obj = Map::new();
                                obj.insert("thought".to_owned(), Value::Bool(true));
                                obj.insert("text".to_owned(), Value::String(thinking.clone()));
                                if let Some(sig) = valid_sig {
                                    obj.insert(
                                        "thoughtSignature".to_owned(),
                                        Value::String(sig.to_owned()),
                                    );
                                }
                                parts.push(Value::Object(obj));
                            } else if !thinking.trim().is_empty() {
                                parts.push(json!({ "text": thinking }));
                            }
                        }
                        PiContent::Text { text } => {
                            let sig = text_sig_iter.next();
                            if text.trim().is_empty() && sig.is_none() {
                                continue;
                            }
                            let mut obj = Map::new();
                            obj.insert("text".to_owned(), Value::String(text.clone()));
                            if let Some(s) = sig {
                                obj.insert("thoughtSignature".to_owned(), Value::String(s));
                            }
                            parts.push(Value::Object(obj));
                        }
                        PiContent::ToolCall {
                            id,
                            name,
                            arguments,
                        } => {
                            let mut fc = Map::new();
                            fc.insert("name".to_owned(), Value::String(name.clone()));
                            fc.insert(
                                "args".to_owned(),
                                if arguments.is_object() {
                                    arguments.clone()
                                } else {
                                    json!({})
                                },
                            );
                            if include_id {
                                fc.insert(
                                    "id".to_owned(),
                                    Value::String(normalize_tool_call_id(options.model, id)),
                                );
                            }
                            let mut part = Map::new();
                            part.insert("functionCall".to_owned(), Value::Object(fc));
                            if let Some(sig) = tool_sigs.get(id) {
                                part.insert(
                                    "thoughtSignature".to_owned(),
                                    Value::String(sig.clone()),
                                );
                            }
                            parts.push(Value::Object(part));
                        }
                        PiContent::GoogleThoughtSignature { .. }
                        | PiContent::Image { .. }
                        | PiContent::File { .. }
                        | PiContent::RedactedThinking { .. }
                        | PiContent::ReasoningItem { .. } => {}
                    }
                }
                for leftover_sig in text_sig_iter {
                    parts.push(json!({ "text": "", "thoughtSignature": leftover_sig }));
                }
                if !parts.is_empty() {
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
            }
            PiMessage::ToolResult {
                tool_call_id,
                tool_name,
                content,
                is_error,
            } => {
                let mut texts: Vec<String> = Vec::new();
                let mut media_parts: Vec<Value> = Vec::new();
                let mut has_file = false;
                for block in content {
                    match block {
                        PiContent::Text { text } => texts.push(text.clone()),
                        PiContent::Image { mime_type, data } => {
                            media_parts.push(inline_data(mime_type, data));
                        }
                        PiContent::File {
                            mime_type,
                            data,
                            filename,
                        } => match file_part(options.model, mime_type, data, filename.as_deref()) {
                            FilePart::Inline(part) => {
                                has_file = true;
                                media_parts.push(part);
                            }
                            FilePart::Notice(text) => texts.push(text),
                        },
                        _ => {}
                    }
                }
                let text_result = texts.join("\n");
                let media_label = if has_file { "file" } else { "image" };
                let has_text = !text_result.trim().is_empty();
                let has_media = !media_parts.is_empty();
                let response_value = if has_text {
                    text_result
                } else if has_media {
                    format!("(see attached {media_label})")
                } else {
                    String::new()
                };
                let response_obj = if *is_error {
                    json!({ "error": response_value })
                } else {
                    json!({ "output": response_value })
                };
                let mut fr = Map::new();
                fr.insert("name".to_owned(), Value::String(tool_name.clone()));
                fr.insert("response".to_owned(), response_obj);
                if include_id {
                    fr.insert(
                        "id".to_owned(),
                        Value::String(normalize_tool_call_id(options.model, tool_call_id)),
                    );
                }
                if has_media && multimodal_fr {
                    fr.insert("parts".to_owned(), Value::Array(media_parts.clone()));
                }
                let fr_part = json!({ "functionResponse": Value::Object(fr) });
                let merged = if let Some(last) = contents.last_mut()
                    && last.get("role").and_then(Value::as_str) == Some("user")
                    && last
                        .get("parts")
                        .and_then(Value::as_array)
                        .is_some_and(|p| p.iter().any(|x| x.get("functionResponse").is_some()))
                {
                    if let Some(parts_arr) = last.get_mut("parts").and_then(Value::as_array_mut) {
                        parts_arr.push(fr_part.clone());
                    }
                    true
                } else {
                    false
                };
                if !merged {
                    contents.push(json!({
                        "role": "user",
                        "parts": [fr_part],
                    }));
                }
                if has_media && !multimodal_fr {
                    let mut extra = vec![json!({ "text": format!("Tool result {media_label}:") })];
                    extra.extend(media_parts);
                    contents.push(json!({ "role": "user", "parts": extra }));
                }
            }
        }
    }

    let mut body = Map::new();
    body.insert("contents".to_owned(), Value::Array(contents));

    if !system_prompt.is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": [{ "text": system_prompt }] }),
        );
    }

    let mut generation_config = Map::new();
    generation_config.insert(
        "maxOutputTokens".to_owned(),
        Value::Number(options.max_output_tokens.into()),
    );
    generation_config.insert(
        "thinkingConfig".to_owned(),
        thinking_config(options.model, options.thinking),
    );
    body.insert(
        "generationConfig".to_owned(),
        Value::Object(generation_config),
    );

    if !tools.is_empty() {
        let mut sorted: Vec<&PiToolSpec> = tools.iter().collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        let decls: Vec<Value> = sorted
            .into_iter()
            .map(|spec| {
                json!({
                    "name": spec.name,
                    "description": spec.description,
                    "parametersJsonSchema": rewrite_const_as_enum(&spec.parameters, false),
                })
            })
            .collect();
        body.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": decls }]),
        );
        let mode = if supports_strict_tool_sampling(options.model) {
            "VALIDATED"
        } else {
            "AUTO"
        };
        body.insert(
            "toolConfig".to_owned(),
            json!({ "functionCallingConfig": { "mode": mode } }),
        );
    }

    Value::Object(body)
}

pub fn hash_session_id(identity: &str) -> String {
    let hash = identity.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    (hash as i64).to_string()
}

pub fn attach_session_id(body: &mut Value, endpoint: &GoogleEndpoint, session_id: &str) {
    if session_id.is_empty()
        || crate::sim::mutated(crate::sim::Mutation::GoogleSessionIdOmitted)
        || endpoint.base_url.trim_end_matches('/') != DEFAULT_GOOGLE_BASE_URL
    {
        return;
    }
    if let Some(obj) = body.as_object_mut() {
        obj.entry("sessionId".to_owned())
            .or_insert_with(|| Value::String(hash_session_id(session_id)));
    }
}

#[derive(Default)]
struct SseDecoder {
    pending: Vec<u8>,
    data: String,
    has_data: bool,
}

impl SseDecoder {
    fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=end).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.line(&String::from_utf8_lossy(&line), &mut out);
        }
        out
    }

    fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let line = String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned();
            self.line(line.trim_end_matches(['\r', '\n']), &mut out);
        }
        self.line("", &mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<String>) {
        if line.is_empty() {
            if self.has_data {
                out.push(std::mem::take(&mut self.data));
                self.has_data = false;
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if self.has_data {
                self.data.push('\n');
            }
            self.data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            self.has_data = true;
        }
    }
}

fn publish_json(events: &AgentEventPublisher, kind: AgentEventKind, payload: Value) {
    if let Ok(encoded) = EventPayload::encode(&payload) {
        let _ = events.publish_next(kind, encoded);
    }
}

fn same_google_provider_and_model(
    provider: Option<ProviderKind>,
    recorded_model: Option<&str>,
    requested_model: &str,
) -> bool {
    if !provider.is_none_or(|p| p == ProviderKind::Google) {
        return false;
    }
    if crate::sim::mutated(crate::sim::Mutation::GoogleAliasStripsThoughtSignature) {
        return provider == Some(ProviderKind::Google)
            && recorded_model
                .is_some_and(|m| normalize_model_id(m) == normalize_model_id(requested_model));
    }
    if provider == Some(ProviderKind::Google) {
        return true;
    }
    let Some(recorded) = recorded_model else {
        return true;
    };
    let rec = normalize_model_id(recorded);
    let req = normalize_model_id(requested_model);
    rec == req || rec.starts_with(&format!("{req}-")) || req.starts_with(&format!("{rec}-"))
}

const CUT_STREAM: &str = "Pi Google stream ended without finishReason";

#[derive(Default)]
struct StreamAccumulator {
    candidate_index: Option<u64>,
    content: Vec<PiContent>,
    current_text: String,
    current_text_sig: Option<String>,
    current_thinking: String,
    current_thinking_sig: Option<String>,
    usage: PiUsage,
    stop_reason: Option<String>,
    reported_model: Option<String>,
    round: usize,
    tool_call_seq: u64,
}

impl StreamAccumulator {
    fn flush_text(&mut self, call: Option<&mut Call<'_>>) {
        if !self.current_text.is_empty() || self.current_text_sig.is_some() {
            let text = std::mem::take(&mut self.current_text);
            let sig = self.current_text_sig.take();
            if !text.is_empty() {
                if let Some(call) = call {
                    call.end_text();
                }
                self.content.push(PiContent::Text { text });
            }
            if let Some(signature) = sig {
                self.content.push(PiContent::GoogleThoughtSignature {
                    signature,
                    tool_call_id: None,
                });
            }
        }
    }

    fn flush_thinking(&mut self) {
        if !self.current_thinking.is_empty() || self.current_thinking_sig.is_some() {
            let thinking = std::mem::take(&mut self.current_thinking);
            let signature = self.current_thinking_sig.take();
            self.content.push(PiContent::Thinking {
                thinking,
                signature,
            });
        }
    }

    fn handle_chunk(
        &mut self,
        data: &str,
        mut call: Option<&mut Call<'_>>,
        trailing: bool,
    ) -> Result<()> {
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(value) => value,
            Err(error) if trailing && self.stop_reason.is_none() && error.is_eof() => return Ok(()),
            Err(error) => {
                return Err(NanocodeError::InvalidRequest(format!(
                    "Pi Google SSE parse failed: {error}"
                )));
            }
        };
        if let Some(reason) = val
            .pointer("/promptFeedback/blockReason")
            .or_else(|| val.pointer("/prompt_feedback/block_reason"))
            .and_then(Value::as_str)
            && !reason.is_empty()
            && !reason.eq_ignore_ascii_case("BLOCK_REASON_UNSPECIFIED")
        {
            return Err(NanocodeError::InvalidRequest(format!(
                "Pi Google prompt blocked: {reason}"
            )));
        }
        if let Some(err) = val.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown Google stream error");
            return Err(NanocodeError::InvalidRequest(format!(
                "Pi Google stream error: {msg}"
            )));
        }
        if let Some(m) = val.get("modelVersion").and_then(Value::as_str) {
            self.reported_model = Some(m.to_owned());
        }
        if let Some(usage) = val.get("usageMetadata") {
            let prompt_tokens = usage
                .get("promptTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cached = usage
                .get("cachedContentTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let candidates = usage
                .get("candidatesTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let thoughts = usage
                .get("thoughtsTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.usage.input_tokens = prompt_tokens.saturating_sub(cached);
            self.usage.cached_input_tokens = cached;
            self.usage.output_tokens = candidates.saturating_add(thoughts);
            self.usage.reasoning_output_tokens = thoughts;
        }

        if let Some(candidates) = val.get("candidates").and_then(Value::as_array)
            && let Some(candidate) = candidates.first()
        {
            let index = candidate.get("index").map_or(Some(0), Value::as_u64);
            if candidates.len() != 1
                || index.is_none()
                || self.candidate_index.is_some() && self.candidate_index != index
            {
                return Err(NanocodeError::InvalidRequest(
                    "Pi Google expected one consistent candidate index".into(),
                ));
            }
            self.candidate_index = index;
            if self.stop_reason.is_some() {
                return Err(NanocodeError::InvalidRequest(
                    "Pi Google returned another candidate after finishReason".into(),
                ));
            }
            if let Some(parts) = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
            {
                for part in parts {
                    let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
                    if is_thought && let Some(call) = call.as_deref_mut() {
                        call.start_reasoning();
                    }
                    let sig = part
                        .get("thoughtSignature")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned);

                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if is_thought {
                            self.flush_text(call.as_deref_mut());
                            self.current_thinking.push_str(text);
                            if sig.is_some() {
                                self.current_thinking_sig = sig;
                            }
                            if !text.is_empty()
                                && let Some(call) = call.as_deref()
                            {
                                publish_json(
                                    call.events,
                                    AgentEventKind::ReasoningSummaryDelta,
                                    crate::types::delta_payload(call.index, text),
                                );
                            }
                        } else {
                            self.flush_thinking();
                            self.current_text.push_str(text);
                            if sig.is_some() {
                                self.current_text_sig = sig;
                            }
                            if !text.is_empty()
                                && let Some(call) = call.as_deref_mut()
                            {
                                call.text_delta(text);
                            }
                        }
                    } else if let Some(fc) = part.get("functionCall") {
                        self.flush_thinking();
                        self.flush_text(call.as_deref_mut());
                        let name = fc
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        self.tool_call_seq += 1;
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| {
                                format!("{name}_{}_{}", self.round, self.tool_call_seq)
                            });
                        if let Some(signature) = sig {
                            self.content.push(PiContent::GoogleThoughtSignature {
                                signature,
                                tool_call_id: Some(id.clone()),
                            });
                        }
                        self.content.push(PiContent::ToolCall {
                            id,
                            name,
                            arguments: args,
                        });
                    }
                }
            }

            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str)
                && !reason.trim().is_empty()
                && reason != "FINISH_REASON_UNSPECIFIED"
            {
                let stop = match (reason, self.tool_call_seq) {
                    ("STOP" | "stop", 0) => "stop",
                    ("MAX_TOKENS" | "max_tokens", 0) => "max_tokens",
                    ("STOP", _) => "tool_use",
                    _ => {
                        return Err(NanocodeError::InvalidRequest(format!(
                            "Pi Google generation failed with finishReason {reason}"
                        )));
                    }
                };
                self.flush_thinking();
                self.flush_text(call);
                self.stop_reason = Some(stop.to_owned());
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<PiModelResponse> {
        if self.stop_reason.is_none() {
            return Err(NanocodeError::InvalidRequest(CUT_STREAM.into()));
        }
        Ok(PiModelResponse {
            content: self.content,
            usage: self.usage,
            stop_reason: self.stop_reason,
            reported_model: self.reported_model,
            provider: Some(ProviderKind::Google),
        })
    }
}

pub fn parse_sse_stream(sse: &str) -> Result<PiModelResponse> {
    parse_sse_stream_with_round(sse, 0)
}

pub fn parse_sse_stream_with_round(sse: &str, round: usize) -> Result<PiModelResponse> {
    let mut decoder = SseDecoder::default();
    let mut state = StreamAccumulator {
        round,
        ..StreamAccumulator::default()
    };
    for frame in decoder.push(sse.as_bytes()) {
        state.handle_chunk(&frame, None, false)?;
    }
    for frame in decoder.finish() {
        state.handle_chunk(&frame, None, false)?;
    }
    state.finish()
}

pub async fn run_stream(
    sender: &dyn Sender,
    endpoint: &GoogleEndpoint,
    model: &str,
    body: &Value,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    run_stream_round(sender, endpoint, model, body, 0, events).await
}

pub async fn run_stream_round(
    sender: &dyn Sender,
    endpoint: &GoogleEndpoint,
    model: &str,
    body: &Value,
    round: usize,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    run_stream_round_call(sender, endpoint, model, body, round, 0, events).await
}

pub async fn run_stream_round_call(
    sender: &dyn Sender,
    endpoint: &GoogleEndpoint,
    model: &str,
    body: &Value,
    round: usize,
    model_call_index: u32,
    events: &AgentEventPublisher,
) -> Result<PiModelResponse> {
    let thinking = &body["generationConfig"]["thinkingConfig"];
    let (mode, effort) = if let Some(level) = thinking["thinkingLevel"].as_str() {
        ("level", level.to_ascii_lowercase())
    } else if let Some(budget) = thinking["thinkingBudget"].as_i64().filter(|n| *n != 0) {
        ("budget", budget.to_string())
    } else {
        ("disabled", "none".to_owned())
    };
    let mut call = Call::new(model_call_index, events, model, mode, &effort);
    stream(sender, endpoint, model, body, round, &mut call).await
}

pub(crate) async fn stream(
    sender: &dyn Sender,
    endpoint: &GoogleEndpoint,
    model: &str,
    body: &Value,
    round: usize,
    call: &mut Call<'_>,
) -> Result<PiModelResponse> {
    let url = endpoint.stream_url(model);
    let payload = serde_json::to_vec(body).map_err(|error| {
        NanocodeError::InvalidRequest(format!("serialize Google body: {error}"))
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
        if let Some(api_key) = endpoint.api_key.as_deref().filter(|s| !s.is_empty())
            && let Ok(val) = HeaderValue::from_str(api_key)
        {
            headers.insert(HeaderName::from_static("x-goog-api-key"), val);
        }

        let request = Request {
            method: Method::POST,
            url: url.clone(),
            headers,
            body: RequestBody::from(payload.clone()),
        };

        let Some(body_stream) = call
            .send(
                sender,
                request,
                ProviderKind::Google,
                endpoint.api_key.as_deref(),
            )
            .await?
        else {
            continue;
        };
        let mut decoder = SseDecoder::default();
        let mut state = StreamAccumulator {
            round,
            ..StreamAccumulator::default()
        };
        let stream_err = read_stream(body_stream, |bytes| {
            for data in decoder.push(bytes) {
                call.stream_event();
                state.handle_chunk(&data, Some(call), false)?;
            }
            Ok(())
        })
        .await?;
        for data in decoder.finish() {
            call.stream_event();
            state.handle_chunk(&data, Some(call), true)?;
        }
        if state.stop_reason.is_none() {
            call.retry_cut(CUT_STREAM, stream_err).await?;
            continue;
        }
        let result = state.finish()?;
        call.complete(&result, Some(model));
        return Ok(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(candidate: Value) -> String {
        format!("data: {}\n\n", json!({"candidates":[candidate]}))
    }

    fn call() -> String {
        let part = json!({"functionCall":{"name":"probe","args":{}}});
        frame(json!({"content":{"parts":[part]}}))
    }

    #[test]
    fn stop_completes_calls_and_token_limit_preserves_text() -> Result<()> {
        let stop = frame(json!({"finishReason":"STOP"}));
        let response = parse_sse_stream(&(call() + &stop))?;
        assert_eq!(response.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(response.tool_calls().len(), 1);
        let text = frame(json!({"content":{"parts":[{"text":"partial"}]}}));
        assert_eq!(
            parse_sse_stream(&format!("{text}{stop}"))?.text(),
            "partial"
        );
        let limit = frame(json!({"finishReason":"MAX_TOKENS"}));
        let response = parse_sse_stream(&(text + &limit))?;
        assert_eq!(response.text(), "partial");
        assert_eq!(response.stop_reason.as_deref(), Some("max_tokens"));
        Ok(())
    }

    #[test]
    fn eof_and_failed_generation_reject_calls_and_partial_text() {
        let text = frame(json!({"content":{"parts":[{"text":"partial"}]}}));
        for end in [
            String::new(),
            frame(json!({"finishReason":"FINISH_REASON_UNSPECIFIED"})),
            frame(json!({"finishReason":"SAFETY"})),
        ] {
            assert!(parse_sse_stream(&(call() + &end)).is_err(), "call: {end:?}");
            assert!(
                parse_sse_stream(&format!("{text}{end}")).is_err(),
                "text: {end:?}"
            );
        }
    }

    #[test]
    fn calls_must_precede_a_successful_stop() {
        let limit = frame(json!({"finishReason":"MAX_TOKENS"}));
        let stop = frame(json!({"finishReason":"STOP"}));
        assert!(parse_sse_stream(&(call() + &limit)).is_err());
        assert!(parse_sse_stream(&(stop + &call())).is_err());
    }

    #[test]
    fn only_the_calling_candidate_can_finish_a_call() -> Result<()> {
        let part = json!({"functionCall":{"name":"read","args":{"path":"one"}}});
        let start = frame(json!({"index":0,"content":{"parts":[part]}}));
        let stop = frame(json!({"index":0,"finishReason":"STOP"}));
        let other = frame(json!({"index":1,"finishReason":"STOP"}));
        assert_eq!(
            parse_sse_stream(&format!("{start}{stop}"))?
                .tool_calls()
                .len(),
            1
        );
        assert!(parse_sse_stream(&format!("{start}{other}")).is_err());
        assert!(parse_sse_stream(&(call() + &other)).is_err());
        Ok(())
    }
}
