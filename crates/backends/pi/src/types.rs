use nanocode_agent_core::events::{AgentEventKind, AgentEventPublisher};
use nanocode_agent_core::{CostStatus, EstimatedUsdCost, ReportedTurnUsage, Thinking, TurnUsage};
use nanocode_types::events::EventPayload;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheRetention {
    None,
    #[default]
    Short,
    Long,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    Anthropic,
    OpenAi,
    Google,
}

impl ProviderKind {
    #[must_use]
    pub fn for_model(model: &str) -> Self {
        let lower = model.trim().to_ascii_lowercase();
        if lower.starts_with("claude")
            || lower.contains("/claude")
            || lower.starts_with("anthropic/")
            || lower.starts_with("opus-")
            || lower.starts_with("sonnet-")
            || lower.starts_with("haiku-")
            || lower.starts_with("fable-")
        {
            Self::Anthropic
        } else if lower.starts_with("gemini")
            || lower.contains("/gemini")
            || lower.starts_with("google/")
            || lower.starts_with("gemma")
            || lower.contains("/gemma")
        {
            Self::Google
        } else {
            Self::OpenAi
        }
    }

    #[must_use]
    pub const fn transport_label(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic_sse",
            Self::OpenAi => "openai_responses_sse",
            Self::Google => "google_generative_ai_sse",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PiContent {
    Text {
        text: String,
    },
    Image {
        mime_type: String,
        data: String,
    },
    File {
        mime_type: String,
        data: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filename: Option<String>,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ReasoningItem {
        item: Value,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
    GoogleThoughtSignature {
        signature: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
    },
}

pub(crate) const PDF_MIME_TYPE: &str = "application/pdf";

impl PiContent {
    #[must_use]
    pub(crate) fn from_file_data(file_data: &str, filename: Option<&str>) -> Self {
        let parsed = file_data
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,"));
        match parsed {
            Some((mime_type, data)) if !mime_type.is_empty() && !data.is_empty() => Self::File {
                mime_type: mime_type.to_owned(),
                data: data.to_owned(),
                filename: filename.map(ToOwned::to_owned),
            },
            _ => Self::Text {
                text: format!(
                    "[file omitted: {} is not a base64 data URL]",
                    file_label(filename)
                ),
            },
        }
    }
}

fn file_label(filename: Option<&str>) -> &str {
    filename
        .filter(|name| !name.is_empty())
        .unwrap_or("an attached file")
}

pub(crate) fn sends_file(model: &str, mime_type: &str) -> bool {
    mime_type == PDF_MIME_TYPE
        && (crate::google::reads_pdf(model)
            || crate::sim::mutated(crate::sim::Mutation::GemmaFileEstimated))
}

fn pdf_chars(data: &str) -> usize {
    if crate::sim::mutated(crate::sim::Mutation::FileEstimatedByLength) {
        return data.len();
    }
    nanocode_sys::base64::STANDARD
        .decode(data)
        .ok()
        .and_then(|bytes| nanocode_image::pdf_pages(&bytes))
        .map_or(data.len(), |pages| {
            pages.saturating_mul(IMAGE_CHARS + nanocode_image::PDF_PAGE_TEXT_TOKENS * 4)
        })
}

pub(crate) fn file_notice(mime_type: &str, filename: Option<&str>) -> String {
    format!(
        "[file omitted: this model cannot read {} ({mime_type})]",
        file_label(filename)
    )
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum PiMessage {
    User {
        content: Vec<PiContent>,
    },
    Assistant {
        content: Vec<PiContent>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider: Option<ProviderKind>,
    },
    ToolResult {
        tool_call_id: String,
        tool_name: String,
        content: Vec<PiContent>,
        is_error: bool,
    },
}

impl PiMessage {
    #[must_use]
    pub fn user_text(text: impl Into<String>) -> Self {
        Self::User {
            content: vec![PiContent::Text { text: text.into() }],
        }
    }

    #[must_use]
    pub fn assistant_text(&self) -> String {
        match self {
            Self::Assistant { content, .. } => content
                .iter()
                .filter_map(|block| match block {
                    PiContent::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }

    #[must_use]
    pub fn tool_calls(&self) -> Vec<PiToolCall> {
        match self {
            Self::Assistant { content, .. } => content
                .iter()
                .filter_map(|block| match block {
                    PiContent::ToolCall {
                        id,
                        name,
                        arguments,
                    } => Some(PiToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    }),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PiToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiUsage {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub cache_write_input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_output_tokens: u64,
}

impl PiUsage {
    pub const fn accumulate(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cache_write_input_tokens = self
            .cache_write_input_tokens
            .saturating_add(other.cache_write_input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_output_tokens = self
            .reasoning_output_tokens
            .saturating_add(other.reasoning_output_tokens);
    }

    pub(crate) const fn is_zero(&self) -> bool {
        self.input_tokens == 0
            && self.cached_input_tokens == 0
            && self.cache_write_input_tokens == 0
            && self.output_tokens == 0
            && self.reasoning_output_tokens == 0
    }

    pub(crate) const fn total_input_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_input_tokens)
            .saturating_add(self.cache_write_input_tokens)
    }

    #[must_use]
    pub const fn context_tokens(&self) -> u64 {
        self.total_input_tokens().saturating_add(self.output_tokens)
    }

    pub(crate) fn event_usage(&self) -> Value {
        serde_json::json!({
            "input_tokens": self.total_input_tokens(),
            "input_tokens_details": {
                "cached_tokens": self.cached_input_tokens,
                "cache_write_tokens": self.cache_write_input_tokens,
            },
            "output_tokens": self.output_tokens,
            "output_tokens_details": { "reasoning_tokens": self.reasoning_output_tokens },
            "total_tokens": self.context_tokens(),
        })
    }

    #[must_use]
    pub fn to_turn_usage(&self, estimated_cost: Option<EstimatedUsdCost>) -> TurnUsage {
        let cost_status = match (&estimated_cost, self.is_zero()) {
            (Some(_), _) => CostStatus::EstimatedFromUsage,
            (None, true) => CostStatus::UsageNotReported,
            (None, false) => CostStatus::Unpriced,
        };
        TurnUsage::from_reported(ReportedTurnUsage {
            input_tokens: if crate::sim::mutated(crate::sim::Mutation::TurnUsageExclusive) {
                self.input_tokens
            } else {
                self.total_input_tokens()
            },
            cached_input_tokens: self.cached_input_tokens,
            cache_write_input_tokens: self.cache_write_input_tokens,
            output_tokens: self.output_tokens,
            reasoning_output_tokens: self.reasoning_output_tokens,
            total_tokens: self.context_tokens(),
            estimated_cost,
            cost_status,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PiModelResponse {
    pub content: Vec<PiContent>,
    pub usage: PiUsage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderKind>,
}

impl PiModelResponse {
    pub(crate) fn is_empty_answer(&self) -> bool {
        matches!(
            self.stop_reason.as_deref(),
            Some("completed" | "stop" | "end_turn" | "stop_sequence")
        ) && !self.content.iter().any(|item| match item {
            PiContent::Text { text } => !text.trim().is_empty(),
            PiContent::ToolCall { .. } => true,
            _ => false,
        })
    }

    pub(crate) fn emit_completed(
        &self,
        events: &AgentEventPublisher,
        call_index: u32,
        model: Option<&str>,
        attempt: u32,
        started: nanocode_platform::Instant,
        first_event: Option<std::time::Duration>,
    ) {
        let duration = nanocode_platform::elapsed(started);
        let payload = serde_json::json!({
            "call_index": call_index,
            "model": self.reported_model.as_deref().or(model),
            "attempt": attempt,
            "connection_generation": 0,
            "status": self.stop_reason.as_deref().unwrap_or("unknown"),
            "duration_ns": duration.as_nanos(),
            "time_to_first_event_ns": first_event.unwrap_or(duration).as_nanos(),
            "tool_calls": self.content.iter().filter(|item| matches!(item, PiContent::ToolCall { .. })).count(),
            "usage": self.usage.event_usage(),
        });
        if let Ok(encoded) = EventPayload::encode(&payload) {
            let _ = events.publish_next(AgentEventKind::ModelCallCompleted, encoded);
        }
    }

    #[must_use]
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|block| match block {
                PiContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    #[must_use]
    pub fn tool_calls(&self) -> Vec<PiToolCall> {
        self.content
            .iter()
            .filter_map(|block| match block {
                PiContent::ToolCall {
                    id,
                    name,
                    arguments,
                } => Some(PiToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                }),
                _ => None,
            })
            .collect()
    }
}

#[must_use]
pub fn default_context_window(model: &str) -> u64 {
    let lower = model.to_ascii_lowercase();
    if lower.contains("gemini-4") || lower.contains("gemini-3") || lower.contains("gemini-2.5") {
        1_048_576
    } else if lower.contains("claude")
        || lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("fable")
    {
        1_000_000
    } else if lower.contains("gpt-6") || lower.contains("gpt-5") {
        500_000
    } else {
        200_000
    }
}

#[must_use]
pub fn default_max_output_tokens(model: &str) -> u32 {
    let lower = model.to_ascii_lowercase();
    if lower.contains("claude-opus-5")
        || lower.contains("claude-sonnet-5")
        || lower.contains("claude-fable-5")
        || lower.contains("fable-5")
        || lower.contains("claude-mythos-5")
        || lower.contains("claude-opus-4-6")
        || lower.contains("claude-sonnet-4-6")
        || lower.contains("gpt-6")
    {
        128_000
    } else if lower.contains("gemini-4")
        || lower.contains("gemini-3")
        || lower.contains("gemini-2.5")
    {
        65_536
    } else {
        32_000
    }
}

#[must_use]
pub fn default_thinking_for_model(model: &str) -> Thinking {
    let lower = model.trim().to_ascii_lowercase();
    if lower.contains("haiku-4-5") || lower.contains("haiku-4.5") {
        Thinking::None
    } else if lower.contains("opus-5-6")
        || lower.contains("opus-5.6")
        || lower.contains("sonnet-5-6")
        || lower.contains("sonnet-5.6")
        || lower.contains("opus-5-5")
        || lower.contains("opus-5.5")
        || lower.contains("sonnet-5-5")
        || lower.contains("sonnet-5.5")
        || lower.contains("fable-5-2")
        || lower.contains("fable-5.2")
        || lower.contains("haiku-5-5")
        || lower.contains("haiku-5.5")
        || lower.contains("gemini-4-carbon")
        || lower.contains("gemini-4-argon")
    {
        Thinking::Medium
    } else if lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("sonnet-5")
        || lower.contains("opus-4-6")
        || lower.contains("sonnet-4-6")
        || lower.contains("opus-4-7")
        || lower.contains("gemini-4")
        || lower.contains("gemini-3")
    {
        Thinking::High
    } else {
        Thinking::Medium
    }
}

#[must_use]
pub fn has_preservable_reasoning(content: &[PiContent], provider: ProviderKind) -> bool {
    content.iter().any(|block| match (provider, block) {
        (ProviderKind::OpenAi, PiContent::ReasoningItem { item }) => !item.is_null(),
        (ProviderKind::Anthropic, PiContent::Thinking { signature, .. }) => {
            signature.as_deref().is_some_and(|s| !s.is_empty())
        }
        (ProviderKind::Anthropic, PiContent::RedactedThinking { data }) => !data.is_empty(),
        (ProviderKind::Google, PiContent::Thinking { signature, .. }) => {
            signature.as_deref().is_some_and(|s| !s.is_empty())
        }
        (ProviderKind::Google, PiContent::GoogleThoughtSignature { signature, .. }) => {
            !signature.is_empty()
        }
        _ => false,
    })
}

#[must_use]
pub fn estimate_messages_tokens(messages: &[PiMessage]) -> u64 {
    estimate_tokens(None, messages)
}

#[must_use]
pub fn estimate_model_messages_tokens(model: &str, messages: &[PiMessage]) -> u64 {
    estimate_tokens(Some(model), messages)
}

fn estimate_tokens(model: Option<&str>, messages: &[PiMessage]) -> u64 {
    let mut chars = 0usize;
    for msg in messages {
        match msg {
            PiMessage::User { content } | PiMessage::Assistant { content, .. } => {
                for block in content {
                    chars += estimate_block_chars(model, block);
                }
            }
            PiMessage::ToolResult { content, .. } => {
                for block in content {
                    chars += estimate_block_chars(model, block);
                }
            }
        }
    }
    u64::try_from(chars.div_ceil(4)).unwrap_or(u64::MAX)
}

pub const UNPARSED_TOOL_ARGUMENTS_KEY: &str = "__piUnparsedToolArguments";

#[must_use]
pub fn unparsed_tool_arguments(raw: &str, error: &str) -> Value {
    let preview: String = raw.chars().take(512).collect();
    serde_json::json!({
        UNPARSED_TOOL_ARGUMENTS_KEY: {
            "error": error,
            "raw": preview,
            "len": raw.len(),
        }
    })
}

#[must_use]
pub fn canonicalize_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.into_iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (key, val) in entries {
                sorted.insert(key, canonicalize_json(val));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(canonicalize_json).collect()),
        other => other,
    }
}

const IMAGE_CHARS: usize = 4800;

fn estimate_block_chars(model: Option<&str>, block: &PiContent) -> usize {
    match block {
        PiContent::Text { text } => text.len(),
        PiContent::Image { .. } => IMAGE_CHARS,
        PiContent::File {
            mime_type,
            filename,
            ..
        } if model.is_some_and(|model| !sends_file(model, mime_type)) => {
            file_notice(mime_type, filename.as_deref()).len()
        }
        PiContent::File { data, .. } => pdf_chars(data),
        PiContent::Thinking { thinking, .. } => thinking.len(),
        PiContent::RedactedThinking { data } => data.len() / 4,
        PiContent::ReasoningItem { .. } => 512,
        PiContent::ToolCall {
            name, arguments, ..
        } => name.len() + arguments.to_string().len(),
        PiContent::GoogleThoughtSignature { .. } => 0,
    }
}

pub(crate) fn delta_payload(model_call_index: u32, text: &str) -> Value {
    serde_json::json!({ "model_call_index": model_call_index, "text": text, "delta": text })
}
