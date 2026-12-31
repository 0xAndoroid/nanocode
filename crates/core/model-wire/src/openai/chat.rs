use std::collections::{BTreeMap, BTreeSet};

use nanocode_http::layer::Response;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    OpenAiEndpoint, OpenAiRequestOptions, emit_reasoning, reasoning_effort, tool_arguments,
};
use crate::retry::{Call, Cause, Problem};
use crate::sim::{Mutation, mutated};
use crate::types::{
    PDF_MIME_TYPE, PiContent, PiMessage, PiModelResponse, PiToolSpec, PiUsage, ProviderKind,
    canonicalize_json, file_notice,
};

pub(super) fn request(
    endpoint: &OpenAiEndpoint,
    options: OpenAiRequestOptions<'_>,
    system: &str,
    history: &[PiMessage],
    tools: &[PiToolSpec],
) -> Value {
    let mut body = json!({
        "model": endpoint.wire_model(options.model),
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": messages(system, history),
    });
    if let Some(effort) = reasoning_effort(options.model, options.thinking) {
        body["reasoning_effort"] = json!(effort);
    }
    if let Some(limit) = options.max_output_tokens {
        body["max_tokens"] = json!(limit);
    }
    if !tools.is_empty() {
        body["tools"] = tools.iter().map(function).collect();
    }
    if let Some(provider) = &endpoint.provider_routing {
        body["provider"] = provider.clone();
    }
    body
}

fn function(tool: &PiToolSpec) -> Value {
    let mut parameters = tool.parameters.clone();
    if let Some(root) = parameters.as_object_mut() {
        root.entry("type").or_insert_with(|| json!("object"));
    }
    json!({"type": "function", "function": {
        "name": tool.name,
        "description": tool.description,
        "parameters": canonicalize_json(parameters),
    }})
}

fn messages(system: &str, history: &[PiMessage]) -> Vec<Value> {
    let mut messages = Vec::new();
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    let mut media = Vec::new();
    for message in history {
        if !matches!(message, PiMessage::ToolResult { .. }) && !media.is_empty() {
            messages.push(json!({"role": "user", "content": std::mem::take(&mut media)}));
        }
        match message {
            PiMessage::User { content } => {
                let parts: Vec<_> = content.iter().filter_map(user_part).collect();
                match parts.as_slice() {
                    [] => {}
                    [part] if part["type"] == "text" => {
                        messages.push(json!({"role": "user", "content": part["text"]}));
                    }
                    _ => messages.push(json!({"role": "user", "content": parts})),
                }
            }
            PiMessage::Assistant {
                content, provider, ..
            } => {
                if let Some(message) = assistant(content, *provider) {
                    messages.push(message);
                }
            }
            PiMessage::ToolResult {
                tool_call_id,
                content,
                ..
            } => {
                let mut text = Vec::new();
                for part in content.iter().filter_map(user_part) {
                    if let Some(line) = part["text"].as_str() {
                        text.push(line.to_owned());
                    } else {
                        text.push("(see attached media)".to_owned());
                        media.push(part);
                    }
                }
                messages.push(json!({
                    "role": "tool", "tool_call_id": tool_call_id, "content": text.join("\n"),
                }));
            }
        }
    }
    if !media.is_empty() {
        messages.push(json!({"role": "user", "content": media}));
    }
    messages
}

fn user_part(block: &PiContent) -> Option<Value> {
    match block {
        PiContent::Text { text } if !text.is_empty() => Some(json!({"type":"text", "text":text})),
        PiContent::Image { mime_type, data } => Some(json!({
            "type":"image_url", "image_url":{"url":format!("data:{mime_type};base64,{data}")},
        })),
        PiContent::File {
            mime_type,
            data,
            filename,
        } if mime_type == PDF_MIME_TYPE => {
            let mut file = json!({"file_data":format!("data:{mime_type};base64,{data}")});
            if let Some(name) = filename {
                file["filename"] = json!(name);
            }
            Some(json!({"type":"file", "file":file}))
        }
        PiContent::File {
            mime_type,
            filename,
            ..
        } => Some(json!({
            "type":"text", "text":file_notice(mime_type, filename.as_deref()),
        })),
        _ => None,
    }
}

fn assistant(content: &[PiContent], provider: Option<ProviderKind>) -> Option<Value> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for block in content {
        match block {
            PiContent::Text { text: part } => text.push_str(part),
            PiContent::Thinking {
                thinking,
                signature: None,
            } if matches!(provider, None | Some(ProviderKind::OpenAi)) => {
                reasoning.push_str(thinking)
            }
            PiContent::ToolCall {
                id,
                name,
                arguments,
            } => calls.push(json!({
                "type":"function", "id":id,
                "function":{"name":name, "arguments":arguments.to_string()},
            })),
            _ => {}
        }
    }
    if text.is_empty() && calls.is_empty() && reasoning.is_empty() {
        return None;
    }
    let mut message = json!({"role":"assistant", "content":text});
    if !reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    Some(message)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Finish {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    index: u64,
    delta: Option<Delta>,
    finish_reason: Option<Finish>,
}

#[derive(Deserialize)]
struct Delta {
    content: Option<String>,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    refusal: Option<String>,
    tool_calls: Option<Vec<Fragment>>,
}

#[derive(Deserialize)]
struct Fragment {
    index: u64,
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<Function>,
}

#[derive(Deserialize)]
struct Function {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Default)]
struct Tool {
    id: Option<String>,
    name: String,
    arguments: String,
}

const fn invalid() -> Problem {
    Problem::new(Cause::Invalid)
}

impl Tool {
    fn append(&mut self, part: Fragment, call: &mut Call<'_>) -> Result<(), Problem> {
        if part.kind.is_some_and(|kind| kind != "function") {
            return Err(invalid());
        }
        if let Some(id) = part.id {
            if id.is_empty() || self.id.as_ref().is_some_and(|previous| *previous != id) {
                return Err(invalid());
            }
            self.id = Some(id);
        }
        if let Some(function) = part.function {
            if let Some(name) = function.name.filter(|name| !name.is_empty()) {
                if mutated(Mutation::ChatNameAppended) {
                    self.name.push_str(&name);
                } else if self.name.is_empty() || self.name == name {
                    self.name = name;
                } else {
                    return Err(invalid());
                }
            }
            if let Some(args) = function.arguments {
                self.arguments.push_str(&args);
                if let Some(id) = &self.id
                    && !self.name.is_empty()
                    && !args.is_empty()
                {
                    call.tool_input(id, &self.name);
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Stream {
    reported_model: Option<String>,
    usage: PiUsage,
    text: String,
    reasoning: String,
    tools: BTreeMap<u64, Tool>,
    refusal: bool,
    finish: Option<Finish>,
}

impl Stream {
    fn chunk(&mut self, data: &str, trailing: bool, call: &mut Call<'_>) -> Result<(), Problem> {
        if data.trim().is_empty() {
            return Ok(());
        }
        let value: Value = serde_json::from_str(data).map_err(|error| {
            if trailing && error.is_eof() {
                Problem::new(Cause::Interrupted)
            } else {
                invalid()
            }
        })?;
        if !value["error"].is_null()
            || value["type"] == "error"
            || (!mutated(Mutation::ChatFlatErrorMissed)
                && (value["message"].is_string()
                    || (!value["code"].is_null() && value["choices"].is_null())
                    || Problem::error_status(&[&value]).is_some()))
        {
            return Err(Problem::frame(&value));
        }
        crate::retry::capture_model(&mut self.reported_model, &value["model"]);
        call.capture_service_tier(&value);
        if !value["openrouter_metadata"].is_null()
            && let Some(provider) = super::serving_provider(&value)
        {
            call.upstream_provider = Some(provider);
        }
        if !value["usage"].is_null() {
            self.usage = usage(&value["usage"], call)?;
        }
        let choices = value["choices"].as_array().map(Vec::as_slice);
        let choice = match choices {
            Some([]) => return Ok(()),
            None if value["usage"].is_object() => return Ok(()),
            Some([choice]) => choice,
            _ => return Err(invalid()),
        };
        if !choice["error"].is_null() || choice["finish_reason"] == "error" {
            return Err(Problem::frame(choice));
        }
        let choice = Choice::deserialize(choice).map_err(|_| invalid())?;
        if choice.index != 0
            || self.finish.is_some()
            || (choice.delta.is_none() && choice.finish_reason.is_none())
        {
            return Err(invalid());
        }
        if let Some(delta) = choice.delta {
            self.delta(delta, call)?;
        }
        if let Some(reason) = choice.finish_reason {
            call.end_text();
            self.finish = Some(reason);
        }
        Ok(())
    }

    fn delta(&mut self, delta: Delta, call: &mut Call<'_>) -> Result<(), Problem> {
        self.refusal |= delta.refusal.is_some_and(|text| !text.is_empty());
        if let Some(reasoning) = delta
            .reasoning_content
            .filter(|s| !s.is_empty())
            .or(delta.reasoning)
            .filter(|s| !s.is_empty())
        {
            call.start_reasoning();
            emit_reasoning(call.index, call.events, &reasoning);
            self.reasoning.push_str(&reasoning);
        }
        if let Some(text) = delta.content.filter(|s| !s.is_empty()) {
            call.text_delta(&text);
            self.text.push_str(&text);
        }
        for part in delta.tool_calls.into_iter().flatten() {
            if !mutated(Mutation::ChatTextLeftOpen) {
                call.end_text();
            }
            let index = if mutated(Mutation::ChatToolIndexIgnored) {
                0
            } else {
                part.index
            };
            self.tools.entry(index).or_default().append(part, call)?;
        }
        Ok(())
    }

    fn content(&mut self, reason: &Finish) -> Result<Vec<PiContent>, Problem> {
        let mut content = Vec::new();
        if self.refusal || matches!(reason, Finish::ContentFilter) {
            return Ok(content);
        }
        if !self.reasoning.is_empty() {
            content.push(PiContent::Thinking {
                thinking: std::mem::take(&mut self.reasoning),
                signature: None,
            });
        }
        if !self.text.is_empty() {
            content.push(PiContent::Text {
                text: std::mem::take(&mut self.text),
            });
        }
        if matches!(reason, Finish::Length) {
            return Ok(content);
        }
        if matches!(reason, Finish::ToolCalls) && self.tools.is_empty() {
            return Err(invalid());
        }
        let mut ids = BTreeSet::new();
        for tool in std::mem::take(&mut self.tools).into_values() {
            let id = tool.id.ok_or_else(invalid)?;
            if !ids.insert(id.clone()) || tool.name.is_empty() {
                return Err(invalid());
            }
            content.push(PiContent::ToolCall {
                id,
                name: tool.name,
                arguments: tool_arguments(&tool.arguments),
            });
        }
        Ok(content)
    }
}

fn usage(value: &Value, call: &mut Call<'_>) -> Result<PiUsage, Problem> {
    let count = |field: &Value| match field {
        Value::Null => Ok(None),
        _ => field.as_u64().map(Some).ok_or_else(invalid),
    };
    if !value.is_object() {
        return Err(invalid());
    }
    let input = count(&value["prompt_tokens"])?;
    let output = count(&value["completion_tokens"])?;
    let details = &value["prompt_tokens_details"];
    let cached = count(&details["cached_tokens"])?
        .or(count(&value["cached_tokens"])?)
        .or(count(&value["prompt_cache_hit_tokens"])?);
    let written = count(&details["cache_write_tokens"])?;
    let reasoning = count(&value["completion_tokens_details"]["reasoning_tokens"])?;
    let mut event = json!({});
    if let Some(tokens) = input {
        event["input_tokens"] = json!(tokens);
    }
    if let Some(tokens) = output {
        event["output_tokens"] = json!(tokens);
    }
    if let Some(tokens) = cached {
        event["input_tokens_details"]["cached_tokens"] = json!(tokens);
    }
    if let Some(tokens) = written {
        event["input_tokens_details"]["cache_write_tokens"] = json!(tokens);
    }
    if let Some(tokens) = reasoning {
        event["output_tokens_details"]["reasoning_tokens"] = json!(tokens);
    }
    if let Some(tokens) = count(&value["total_tokens"])? {
        event["total_tokens"] = json!(tokens);
    }
    call.reported_usage = event
        .as_object()
        .is_some_and(|fields| !fields.is_empty())
        .then_some(event);
    let cached = cached.unwrap_or_default();
    let written = written.unwrap_or_default();
    Ok(PiUsage {
        input_tokens: match input {
            Some(tokens) => tokens
                .checked_sub(cached)
                .and_then(|n| n.checked_sub(written))
                .ok_or_else(invalid)?,
            None => 0,
        },
        cached_input_tokens: cached,
        cache_write_input_tokens: written,
        output_tokens: output.unwrap_or_default(),
        reasoning_output_tokens: reasoning.unwrap_or_default(),
    })
}

pub(super) async fn read(
    response: Response,
    call: &mut Call<'_>,
) -> nanocode_agent_core::Result<Option<PiModelResponse>> {
    let mut state = Stream::default();
    if !call
        .read_stream_until(response, Some("[DONE]"), |data, trailing, call| {
            state.chunk(data, trailing, call)
        })
        .await?
    {
        return Ok(None);
    }
    let Some(reason) = state.finish.take() else {
        call.retry_cut().await?;
        return Ok(None);
    };
    let content = state
        .content(&reason)
        .map_err(|problem| call.failure(problem))?;
    let status = match reason {
        _ if state.refusal => "refusal",
        Finish::ContentFilter => "refusal",
        Finish::Length => "length",
        Finish::Stop | Finish::ToolCalls => "completed",
    };
    Ok(Some(PiModelResponse {
        content,
        usage: state.usage,
        stop_reason: Some(status.to_owned()),
        reported_model: state.reported_model,
        provider: Some(ProviderKind::OpenAi),
    }))
}
