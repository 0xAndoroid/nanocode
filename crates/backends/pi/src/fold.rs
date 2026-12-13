use crate::durability::{FAMILY, decode_messages};
use crate::types::{PiContent, PiMessage, PiModelResponse, PiToolCall};
use nanocode_durability::facts::{Decision, DurableFold, Fact, FoldError, Seen};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PiDecision {
    Template {},
    TurnStarted {
        request_id: String,
        prompt: Vec<PiContent>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        steers: Vec<Vec<PiContent>>,
    },
    UserMessage {
        content: Vec<PiContent>,
    },
    Compacted {
        messages: Vec<PiMessage>,
    },
    Compacting {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_turn: Option<String>,
    },
    TurnFinished {
        request_id: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        cache_one_hour: bool,
        #[serde(default, skip_serializing_if = "is_zero")]
        last_request_unix_ms: u64,
    },
}

const fn is_zero(n: &u64) -> bool {
    *n == 0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiCompacted {
    pub messages: Vec<PiMessage>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct PiFold {
    pub messages: Vec<PiMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub answered_calls: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    has_template: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compacting: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cache_one_hour: bool,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub last_request_unix_ms: u64,
}

impl PiFold {
    #[must_use]
    pub const fn has_template(&self) -> bool {
        self.has_template
    }

    #[must_use]
    pub fn pending_tool_calls(&self) -> Vec<PiToolCall> {
        let mut answered = BTreeSet::new();
        let mut idx = self.messages.len();
        while idx > 0 {
            match &self.messages[idx - 1] {
                PiMessage::ToolResult { tool_call_id, .. } => {
                    answered.insert(tool_call_id.as_str());
                    idx -= 1;
                }
                _ => break,
            }
        }
        let Some(PiMessage::Assistant { content, .. }) =
            idx.checked_sub(1).and_then(|i| self.messages.get(i))
        else {
            return Vec::new();
        };
        content
            .iter()
            .filter_map(|block| match block {
                PiContent::ToolCall {
                    id,
                    name,
                    arguments,
                } if !answered.contains(id.as_str()) && !self.answered_calls.contains(id) => {
                    Some(PiToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    })
                }
                _ => None,
            })
            .collect()
    }

    #[must_use]
    pub fn completed_tail_text(&self) -> Option<String> {
        let PiMessage::Assistant { content, .. } = self.messages.last()? else {
            return None;
        };
        if content
            .iter()
            .any(|block| matches!(block, PiContent::ToolCall { .. }))
        {
            return None;
        }
        let text = content
            .iter()
            .filter_map(|block| match block {
                PiContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        (!text.trim().is_empty()).then_some(text)
    }
}

impl DurableFold for PiFold {
    const FAMILY: &'static str = FAMILY;
    const FORMAT: u32 = 1;
    type Decision = PiDecision;

    fn apply(&mut self, seq: u64, fact: Seen<'_, Self::Decision>) -> Result<(), FoldError> {
        match fact {
            Fact::Base(base) => {
                let value: Value =
                    serde_json::from_str(base.checkpoint.get()).map_err(|error| {
                        FoldError::Decode {
                            seq,
                            reason: format!("pi base checkpoint does not decode: {error}"),
                        }
                    })?;
                self.messages = decode_messages(&value);
                self.active_turn = None;
                self.answered_calls.clear();
            }
            Fact::Decision(Decision::Backend(decision)) => match decision {
                PiDecision::Template {} => {
                    self.has_template = true;
                }
                PiDecision::TurnStarted {
                    request_id,
                    prompt,
                    steers,
                } => {
                    self.active_turn = Some(request_id.clone());
                    self.answered_calls.clear();
                    self.messages.push(PiMessage::User {
                        content: prompt.clone(),
                    });
                    for steer in steers {
                        self.messages.push(PiMessage::User {
                            content: steer.clone(),
                        });
                    }
                }
                PiDecision::UserMessage { content } => {
                    self.messages.push(PiMessage::User {
                        content: content.clone(),
                    });
                }
                PiDecision::Compacted { messages } => {
                    self.messages.clone_from(messages);
                }
                PiDecision::Compacting { active_turn } => {
                    if self.compacting.is_some() {
                        return Err(FoldError::Rejected {
                            seq,
                            reason: "a Pi compaction opened twice".to_owned(),
                        });
                    }
                    self.compacting = Some(active_turn.clone());
                }
                PiDecision::TurnFinished {
                    cache_one_hour,
                    last_request_unix_ms,
                    ..
                } => {
                    self.active_turn = None;
                    self.answered_calls.clear();
                    if *cache_one_hour {
                        self.cache_one_hour = true;
                    }
                    if *last_request_unix_ms > 0 {
                        self.last_request_unix_ms = *last_request_unix_ms;
                    }
                }
            },
            Fact::ModelOut(out) => {
                if let Some(active_turn) = self.compacting.take() {
                    let compacted: PiCompacted =
                        serde_json::from_str(out.response.get()).map_err(|error| {
                            FoldError::Decode {
                                seq,
                                reason: format!("pi compacted history does not decode: {error}"),
                            }
                        })?;
                    self.messages = compacted.messages;
                    self.active_turn = active_turn;
                    self.answered_calls.clear();
                    return Ok(());
                }
                let response: PiModelResponse =
                    serde_json::from_str(out.response.get()).map_err(|error| {
                        FoldError::Decode {
                            seq,
                            reason: format!("pi model output does not decode: {error}"),
                        }
                    })?;
                let provider = response
                    .reported_model
                    .as_deref()
                    .map(crate::types::ProviderKind::for_model);
                let has_visible =
                    !response.text().trim().is_empty() || !response.tool_calls().is_empty();
                let has_reasoning =
                    provider.is_some_and(|p| {
                        crate::types::has_preservable_reasoning(&response.content, p)
                    }) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::Anthropic,
                    ) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::OpenAi,
                    ) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::Google,
                    );
                if !response.content.is_empty() && (has_visible || has_reasoning) {
                    self.messages.push(PiMessage::Assistant {
                        content: response.content,
                        model: response.reported_model,
                        provider,
                    });
                    self.answered_calls.clear();
                }
            }
            Fact::EffectResult(result) => {
                let value: Value = serde_json::from_str(result.output.get())
                    .unwrap_or_else(|_| Value::String(result.output.get().to_owned()));
                let tool_name = value
                    .get("tool_name")
                    .and_then(Value::as_str)
                    .or(result.tool.as_deref())
                    .unwrap_or_default()
                    .to_owned();
                let content = value
                    .get("content")
                    .and_then(|c| serde_json::from_value::<Vec<PiContent>>(c.clone()).ok())
                    .unwrap_or_else(|| {
                        vec![PiContent::Text {
                            text: value.to_string(),
                        }]
                    });
                let is_error = value
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| result.status.as_deref() == Some("failed"));
                if self.answered_calls.insert(result.call_id.clone()) {
                    self.messages.push(PiMessage::ToolResult {
                        tool_call_id: result.call_id,
                        tool_name,
                        content,
                        is_error,
                    });
                }
            }
            Fact::Input(_) | Fact::Intent(_) | Fact::Decision(_) | Fact::Marker(_) => {}
        }
        Ok(())
    }

    fn request(&self) -> Result<Vec<u8>, FoldError> {
        serde_json::to_vec(&self.messages).map_err(|error| FoldError::Encode(error.to_string()))
    }
}
