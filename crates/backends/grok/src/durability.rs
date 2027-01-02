use crate::fold::GrokFold;
use nanocode_agent_core::{
    HarnessFamily, ModelSelection, SessionCheckpoint, Thinking, input::PromptMessage,
};
use nanocode_backend_grok_client::{ContentPart, GrokItem, model_spec};
use nanocode_durability::{
    AdmittedTurn, CheckpointFormat, EncodedPayload, Error, Result as DurableResult, SessionRecord,
    TranscriptItem,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FAMILY: &str = "grok";
pub const FORMAT: &str = "grok.v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrokCheckpoint {
    pub format: String,
    pub model: String,
    pub thinking: Thinking,
    pub state: GrokFold,
}

fn decode(checkpoint: &Value) -> Option<GrokCheckpoint> {
    GrokCheckpoint::deserialize(checkpoint).ok()
}

enum Said {
    User(String),
    Assistant(String),
}

fn said(fold: &GrokFold) -> Vec<Said> {
    let mut out = Vec::new();
    for item in &fold.items {
        match item {
            GrokItem::User {
                content,
                synthetic: false,
            } => {
                let text = content
                    .iter()
                    .filter_map(|part| match part {
                        ContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let cleaned = unwrap_query(&text);
                if !cleaned.is_empty() {
                    out.push(Said::User(cleaned));
                }
            }
            GrokItem::Assistant { content, .. } if !content.trim().is_empty() => {
                out.push(Said::Assistant(content.clone()));
            }
            _ => {}
        }
    }
    out
}

fn unwrap_query(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("<user_query>")
        && let Some(inner) = rest.strip_suffix("</user_query>")
    {
        return inner.trim().to_owned();
    }
    trimmed.to_owned()
}

pub(crate) fn prompt_messages(fold: &GrokFold) -> Vec<PromptMessage> {
    said(fold)
        .into_iter()
        .map(|entry| match entry {
            Said::User(text) => PromptMessage::user(text),
            Said::Assistant(text) => PromptMessage::assistant(text),
        })
        .collect()
}

pub struct GrokCheckpointFormat;

impl CheckpointFormat for GrokCheckpointFormat {
    fn family(&self) -> HarnessFamily {
        HarnessFamily::new(FAMILY)
    }

    fn owns(&self, checkpoint: &Value) -> bool {
        checkpoint.get("format").and_then(Value::as_str) == Some(FORMAT)
    }

    fn encode(&self, checkpoint: Value) -> DurableResult<EncodedPayload> {
        EncodedPayload::encode(&checkpoint)
    }

    fn session_checkpoint(
        &self,
        record: &SessionRecord,
        checkpoint: Value,
    ) -> DurableResult<SessionCheckpoint> {
        let decoded = decode(&checkpoint)
            .ok_or_else(|| Error::InvalidState("a grok checkpoint does not decode".into()))?;
        Ok(SessionCheckpoint::native(
            record.session_id.clone(),
            ModelSelection::new(HarnessFamily::new(FAMILY), decoded.model),
            decoded.thinking,
            record.lineage.clone(),
            record.session_id.clone(),
            None,
            true,
            checkpoint,
        ))
    }

    fn thinking(&self, record: &SessionRecord, checkpoint: &Value) -> DurableResult<Thinking> {
        Ok(decode(checkpoint).map_or_else(
            || model_spec(record.model.model.as_str()).default_thinking,
            |decoded| decoded.thinking,
        ))
    }

    fn transcript(&self, checkpoint: &Value, _turns: &[AdmittedTurn<'_>]) -> Vec<TranscriptItem> {
        decode(checkpoint)
            .map(|decoded| said(&decoded.state))
            .unwrap_or_default()
            .into_iter()
            .map(|entry| match entry {
                Said::User(text) => TranscriptItem::User(text),
                Said::Assistant(text) => TranscriptItem::Assistant(text),
            })
            .collect()
    }
}
