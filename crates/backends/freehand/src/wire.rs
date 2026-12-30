use nanocode_agent_core::events::AgentEventPublisher;
use nanocode_agent_core::{NanocodeError, Result, Thinking};
use nanocode_http::layer::Sender;
use nanocode_model_wire::anthropic::{self, AnthropicEndpoint, AnthropicRequestOptions};
use nanocode_model_wire::google::{self, GoogleEndpoint, GoogleRequestOptions};
use nanocode_model_wire::openai::{self, OpenAiEndpoint, OpenAiRequestOptions};
use nanocode_model_wire::types::{
    CacheRetention, PiContent, PiMessage, PiModelResponse, PiToolSpec, ProviderKind,
    default_max_output_tokens,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wire {
    pub protocol: ProviderKind,
    pub model: String,
    #[serde(default)]
    pub subscription: bool,
}

#[derive(Clone, Default)]
pub struct Endpoints {
    pub anthropic: Option<AnthropicEndpoint>,
    pub anthropic_sender: Option<Arc<dyn Sender>>,
    pub openai: Option<OpenAiEndpoint>,
    pub google: Option<GoogleEndpoint>,
    pub google_sender: Option<Arc<dyn Sender>>,
    pub sender: Option<Arc<dyn Sender>>,
}

pub struct StepRequest<'a> {
    pub session_id: &'a str,
    pub system_prompt: &'a str,
    pub items: &'a [Value],
    pub tools: &'a [PiToolSpec],
    pub thinking: Thinking,
    pub max_output_tokens: Option<u32>,
    pub cache_retention: CacheRetention,
    pub headless: bool,
    pub model_call_index: u32,
}

fn missing(what: &str, model: &str) -> NanocodeError {
    NanocodeError::InvalidRequest(format!("the freehand harness needs {what} for {model}"))
}

fn taken(mut body: Value, key: &str) -> Vec<Value> {
    match body.get_mut(key).map(Value::take) {
        Some(Value::Array(items)) => items,
        _ => Vec::new(),
    }
}

fn extended(body: &mut Value, key: &str, items: Vec<Value>) {
    let Some(object) = body.as_object_mut() else {
        return;
    };
    match object.get_mut(key) {
        Some(Value::Array(existing)) => existing.extend(items),
        _ => {
            object.insert(key.to_owned(), Value::Array(items));
        }
    }
}

impl Wire {
    pub fn choose(model: &str, endpoints: &Endpoints) -> Result<Self> {
        let native = ProviderKind::for_model(model);
        let served = match native {
            ProviderKind::Anthropic => endpoints.anthropic.is_some(),
            ProviderKind::OpenAi => endpoints.openai.is_some(),
            ProviderKind::Google => endpoints.google.is_some(),
        };
        let protocol = if served || endpoints.openai.is_none() {
            native
        } else {
            ProviderKind::OpenAi
        };
        let subscription = match protocol {
            ProviderKind::Anthropic => endpoints
                .anthropic
                .as_ref()
                .map(|endpoint| endpoint.subscription),
            ProviderKind::OpenAi => endpoints
                .openai
                .as_ref()
                .map(|endpoint| endpoint.subscription),
            ProviderKind::Google => endpoints.google.as_ref().map(|_| false),
        }
        .ok_or_else(|| {
            missing(
                match protocol {
                    ProviderKind::Anthropic => "an Anthropic Messages endpoint",
                    ProviderKind::OpenAi => "an OpenAI Responses endpoint",
                    ProviderKind::Google => "a Google endpoint",
                },
                model,
            )
        })?;
        Ok(Self {
            protocol,
            model: model.to_owned(),
            subscription,
        })
    }

    #[must_use]
    pub const fn image_part(&self) -> &'static str {
        match self.protocol {
            ProviderKind::Anthropic => "an image block",
            ProviderKind::OpenAi => "an input_image part",
            ProviderKind::Google => "an inlineData part",
        }
    }

    const fn items_key(&self) -> &'static str {
        match self.protocol {
            ProviderKind::Anthropic => "messages",
            ProviderKind::OpenAi => "input",
            ProviderKind::Google => "contents",
        }
    }

    #[must_use]
    pub fn native(&self, messages: &[PiMessage]) -> Vec<Value> {
        let body = match self.protocol {
            ProviderKind::Anthropic => anthropic::build_request_uncached(
                &self.model,
                "",
                messages,
                &[],
                Thinking::None,
                0,
                self.subscription,
                AnthropicRequestOptions::default(),
            ),
            ProviderKind::OpenAi => openai::build_request_body(
                &OpenAiEndpoint {
                    subscription: self.subscription,
                    ..OpenAiEndpoint::default()
                },
                OpenAiRequestOptions {
                    model: &self.model,
                    session_id: "",
                    thinking: Thinking::None,
                    max_output_tokens: None,
                },
                "",
                messages,
                &[],
            ),
            ProviderKind::Google => google::build_request_body(
                GoogleRequestOptions {
                    model: &self.model,
                    thinking: Thinking::None,
                    max_output_tokens: 0,
                },
                "",
                messages,
                &[],
            ),
        };
        taken(body, self.items_key())
    }

    #[must_use]
    pub fn user(&self, content: Vec<PiContent>) -> Vec<Value> {
        self.native(&[PiMessage::User { content }])
    }

    #[must_use]
    pub fn note(&self, text: &str) -> Value {
        match self.protocol {
            ProviderKind::Anthropic => json!({
                "role": "user",
                "content": [{ "type": "text", "text": text }],
            }),
            ProviderKind::OpenAi => json!({
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": text }],
            }),
            ProviderKind::Google => json!({ "role": "user", "parts": [{ "text": text }] }),
        }
    }

    fn max_output_tokens(&self, request: &StepRequest<'_>) -> u32 {
        request
            .max_output_tokens
            .unwrap_or_else(|| default_max_output_tokens(&self.model))
    }

    pub async fn call(
        &self,
        endpoints: &Endpoints,
        request: &StepRequest<'_>,
        events: &AgentEventPublisher,
    ) -> Result<PiModelResponse> {
        match self.protocol {
            ProviderKind::Anthropic => self.call_messages(endpoints, request, events).await,
            ProviderKind::OpenAi => self.call_responses(endpoints, request, events).await,
            ProviderKind::Google => self.call_gemini(endpoints, request, events).await,
        }
    }

    async fn call_messages(
        &self,
        endpoints: &Endpoints,
        request: &StepRequest<'_>,
        events: &AgentEventPublisher,
    ) -> Result<PiModelResponse> {
        let endpoint = endpoints
            .anthropic
            .as_ref()
            .ok_or_else(|| missing("an Anthropic Messages endpoint", &self.model))?;
        let sender = endpoints
            .anthropic_sender
            .as_ref()
            .or(endpoints.sender.as_ref())
            .ok_or_else(|| missing("an HTTP sender", &self.model))?;
        let mut body = anthropic::build_request_with_options(
            &self.model,
            request.system_prompt,
            &[],
            request.tools,
            request.thinking,
            self.max_output_tokens(request),
            endpoint.subscription,
            AnthropicRequestOptions {
                headless: request.headless,
                cache_retention: request.cache_retention,
            },
        );
        let mut messages = joined(request.items);
        if let Some(control) = anthropic::cache_control_value(request.cache_retention) {
            anchor(&mut messages, control);
        }
        extended(&mut body, self.items_key(), messages);
        anthropic::run_stream_call(
            sender.as_ref(),
            endpoint,
            &body,
            request.tools,
            request.model_call_index,
            events,
        )
        .await
    }

    async fn call_responses(
        &self,
        endpoints: &Endpoints,
        request: &StepRequest<'_>,
        events: &AgentEventPublisher,
    ) -> Result<PiModelResponse> {
        let endpoint = endpoints
            .openai
            .as_ref()
            .ok_or_else(|| missing("an OpenAI Responses endpoint", &self.model))?;
        let sender = endpoints
            .sender
            .as_ref()
            .ok_or_else(|| missing("an HTTP sender", &self.model))?;
        let mut body = openai::build_request_body_with_retention(
            endpoint,
            OpenAiRequestOptions {
                model: &self.model,
                session_id: request.session_id,
                thinking: request.thinking,
                max_output_tokens: request.max_output_tokens,
            },
            request.system_prompt,
            &[],
            request.tools,
            request.cache_retention,
        );
        if let Some(object) = body.as_object_mut() {
            object.remove("text");
        }
        extended(&mut body, self.items_key(), request.items.to_vec());
        openai::run_stream_call(
            sender.as_ref(),
            endpoint,
            request.session_id,
            &body,
            request.model_call_index,
            events,
        )
        .await
    }

    async fn call_gemini(
        &self,
        endpoints: &Endpoints,
        request: &StepRequest<'_>,
        events: &AgentEventPublisher,
    ) -> Result<PiModelResponse> {
        let endpoint = endpoints
            .google
            .as_ref()
            .ok_or_else(|| missing("a Google endpoint", &self.model))?;
        let sender = endpoints
            .google_sender
            .as_ref()
            .or(endpoints.sender.as_ref())
            .ok_or_else(|| missing("an HTTP sender", &self.model))?;
        let mut body = google::build_request_body(
            GoogleRequestOptions {
                model: &self.model,
                thinking: request.thinking,
                max_output_tokens: self.max_output_tokens(request),
            },
            request.system_prompt,
            &[],
            request.tools,
        );
        extended(&mut body, self.items_key(), request.items.to_vec());
        google::attach_session_id(&mut body, endpoint, request.session_id);
        google::run_stream_round_call(
            sender.as_ref(),
            endpoint,
            &self.model,
            &body,
            request.items.len() + 1,
            request.model_call_index,
            events,
        )
        .await
    }
}

fn blocks(content: Value) -> Vec<Value> {
    match content {
        Value::Array(blocks) => blocks,
        Value::String(text) => vec![json!({ "type": "text", "text": text })],
        other => vec![other],
    }
}

fn is_tool_result(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("tool_result")
}

fn joined(items: &[Value]) -> Vec<Value> {
    let mut messages: Vec<Value> = Vec::with_capacity(items.len());
    for item in items {
        let user = item.get("role").and_then(Value::as_str) == Some("user");
        let follows = messages
            .last()
            .and_then(|last| last.get("role"))
            .and_then(Value::as_str)
            == Some("user");
        if user
            && follows
            && let Some(last) = messages.last_mut().and_then(|last| last.get_mut("content"))
        {
            let mut merged = blocks(last.take());
            merged.extend(blocks(item.get("content").cloned().unwrap_or_default()));
            let (mut results, rest): (Vec<Value>, Vec<Value>) =
                merged.into_iter().partition(is_tool_result);
            results.extend(rest);
            *last = Value::Array(results);
            continue;
        }
        messages.push(item.clone());
    }
    messages
}

fn anchor(messages: &mut [Value], control: Value) {
    let Some(content) = messages
        .last_mut()
        .filter(|last| last.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|last| last.get_mut("content"))
    else {
        return;
    };
    let mut anchored = blocks(content.take());
    if let Some(block) = anchored.last_mut().and_then(Value::as_object_mut) {
        block.insert("cache_control".to_owned(), control);
    }
    *content = Value::Array(anchored);
}
