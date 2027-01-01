use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    Image { url: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GrokItem {
    System {
        content: String,
    },
    User {
        content: Vec<ContentPart>,
        #[serde(default)]
        synthetic: bool,
    },
    Reasoning {
        item: Value,
    },
    Assistant {
        #[serde(default)]
        content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<GrokToolCall>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    ToolResult {
        call_id: String,
        #[serde(default)]
        tool_name: String,
        content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ContentPart>,
        #[serde(default)]
        is_error: bool,
    },
    BackendToolCall {
        item: Value,
    },
    Compaction {
        item: Value,
    },
}

impl GrokItem {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self::System {
            content: content.into(),
        }
    }

    #[must_use]
    pub fn user_text(text: impl Into<String>) -> Self {
        Self::User {
            content: vec![ContentPart::Text { text: text.into() }],
            synthetic: false,
        }
    }

    #[must_use]
    pub fn user_meta(text: impl Into<String>) -> Self {
        Self::User {
            content: vec![ContentPart::Text { text: text.into() }],
            synthetic: true,
        }
    }

    #[must_use]
    pub fn user_text_joined(&self) -> String {
        match self {
            Self::User { content, .. } => content
                .iter()
                .filter_map(|part| match part {
                    ContentPart::Text { text } => Some(text.as_str()),
                    ContentPart::Image { .. } => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            Self::System { content } | Self::Assistant { content, .. } => content.clone(),
            Self::ToolResult { content, .. } => content.clone(),
            Self::Reasoning { .. } | Self::BackendToolCall { .. } | Self::Compaction { .. } => {
                String::new()
            }
        }
    }

    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::System { content } => content.len(),
            Self::User { content, .. } => content
                .iter()
                .map(|part| match part {
                    ContentPart::Text { text } => text.len(),
                    ContentPart::Image { url } => url.len(),
                })
                .sum(),
            Self::Reasoning { item } => {
                let text_len = item
                    .get("content")
                    .and_then(Value::as_array)
                    .map_or(0, |parts| {
                        parts
                            .iter()
                            .filter_map(|part| part.get("text").and_then(Value::as_str))
                            .map(str::len)
                            .sum()
                    });
                let encrypted_len = item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .map_or(0, |enc| enc.len().saturating_mul(3) / 4);
                text_len.max(encrypted_len)
            }
            Self::Assistant {
                content,
                tool_calls,
                ..
            } => {
                let call_bytes: usize = tool_calls
                    .iter()
                    .map(|call| call.name.len() + call.arguments.len() + call.id.len())
                    .sum();
                content.len() + call_bytes
            }
            Self::ToolResult {
                content, images, ..
            } => {
                let image_bytes: usize = images
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text { text } => text.len(),
                        ContentPart::Image { url } => url.len(),
                    })
                    .sum();
                content.len() + image_bytes
            }
            Self::BackendToolCall { item } | Self::Compaction { item } => item.to_string().len(),
        }
    }
}

#[must_use]
pub fn estimate_items_tokens(items: &[GrokItem]) -> u64 {
    let bytes: usize = items.iter().map(GrokItem::estimated_bytes).sum();
    u64::try_from(bytes.div_ceil(4)).unwrap_or(u64::MAX)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostedTool {
    WebSearch,
    XSearch,
    CodeExecution,
}

impl HostedTool {
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::WebSearch => "web_search",
            Self::XSearch => "x_search",
            Self::CodeExecution => "code_execution",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

impl GrokUsage {
    pub const fn add_assign(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
    }

    #[must_use]
    pub const fn context_tokens(self) -> u64 {
        if self.total_tokens > 0 {
            self.total_tokens
        } else {
            self.input_tokens
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IncompleteReason {
    MaxPromptTokens,
    MaxOutputTokens,
    MaxTimeLimit,
    ContentFilter,
    Other(String),
}

impl IncompleteReason {
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            "max_prompt_tokens" => Self::MaxPromptTokens,
            "max_output_tokens" => Self::MaxOutputTokens,
            "max_time_limit" => Self::MaxTimeLimit,
            "content_filter" => Self::ContentFilter,
            other => Self::Other(other.to_owned()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokResponse {
    pub response_id: Option<String>,
    pub model: String,
    pub items: Vec<GrokItem>,
    pub text: String,
    pub tool_calls: Vec<GrokToolCall>,
    pub usage: GrokUsage,
    pub incomplete: Option<IncompleteReason>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactResponse {
    pub id: Option<String>,
    pub model: String,
    pub output: Vec<GrokItem>,
    pub usage: GrokUsage,
    pub dropped_message_count: Option<u64>,
}

#[derive(Clone, Debug)]
pub enum GrokError {
    Auth(String),
    ContextLengthExceeded(String),
    PayloadTooLarge(String),
    EncryptedContent(String),
    RateLimited {
        message: String,
        retry_after_secs: Option<u64>,
    },
    Transient {
        status: Option<u16>,
        message: String,
        retry_after_secs: Option<u64>,
    },
    InvalidRequest(String),
    Incomplete {
        reason: IncompleteReason,
        detail: String,
    },
    Stream(String),
    Cancelled,
}

impl GrokError {
    #[must_use]
    pub const fn is_context_length_exceeded(&self) -> bool {
        matches!(
            self,
            Self::ContextLengthExceeded(_)
                | Self::Incomplete {
                    reason: IncompleteReason::MaxPromptTokens,
                    ..
                }
        )
    }

    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Self::RateLimited { .. } | Self::Transient { .. })
    }

    #[must_use]
    pub const fn retry_after_secs(&self) -> Option<u64> {
        match self {
            Self::RateLimited {
                retry_after_secs, ..
            }
            | Self::Transient {
                retry_after_secs, ..
            } => *retry_after_secs,
            _ => None,
        }
    }
}

impl fmt::Display for GrokError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auth(detail) => write!(formatter, "xAI authentication failed: {detail}"),
            Self::ContextLengthExceeded(detail) => {
                write!(formatter, "xAI context length exceeded: {detail}")
            }
            Self::PayloadTooLarge(detail) => write!(formatter, "xAI payload too large: {detail}"),
            Self::EncryptedContent(detail) => {
                write!(formatter, "xAI encrypted reasoning rejected: {detail}")
            }
            Self::RateLimited { message, .. } => write!(formatter, "xAI rate limited: {message}"),
            Self::Transient {
                status: Some(status),
                message,
                ..
            } => write!(formatter, "xAI HTTP {status}: {message}"),
            Self::Transient {
                status: None,
                message,
                ..
            } => write!(formatter, "xAI transient error: {message}"),
            Self::InvalidRequest(detail) => write!(formatter, "xAI invalid request: {detail}"),
            Self::Incomplete { reason, detail } => {
                write!(formatter, "xAI incomplete response ({reason:?}): {detail}")
            }
            Self::Stream(detail) => write!(formatter, "xAI stream error: {detail}"),
            Self::Cancelled => formatter.write_str("xAI request cancelled"),
        }
    }
}

impl std::error::Error for GrokError {}
