use crate::fold::FreehandFold;
use nanocode_agent_core::{
    HarnessFamily, ModelSelection, SessionCheckpoint, Thinking, input::PromptMessage,
};
use nanocode_durability::{
    AdmittedTurn, CheckpointFormat, EncodedPayload, Error, Result as DurableResult, SessionRecord,
    TranscriptItem,
};
use nanocode_model_wire::types::default_thinking_for_model;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FAMILY: &str = "freehand";
pub const FORMAT: &str = "freehand.v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FreehandCheckpoint {
    pub format: String,
    pub model: String,
    pub thinking: Thinking,
    pub state: FreehandFold,
}

fn decode(checkpoint: &Value) -> Option<FreehandCheckpoint> {
    FreehandCheckpoint::deserialize(checkpoint).ok()
}

enum Said {
    User(String),
    Assistant(String),
}

fn said(fold: &FreehandFold) -> Vec<Said> {
    let mut out = Vec::new();
    for item in &fold.items {
        let text = ["content", "parts"]
            .iter()
            .find_map(|key| item.get(*key))
            .map(text_of)
            .unwrap_or_default();
        if text.is_empty() || text.starts_with("[harness]") {
            continue;
        }
        match item.get("role").and_then(Value::as_str) {
            Some("user") => out.push(Said::User(text)),
            Some("assistant" | "model") => out.push(Said::Assistant(text)),
            _ => {}
        }
    }
    out
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter(|block| block.get("thought").is_none())
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

pub(crate) fn prompt_messages(fold: &FreehandFold) -> Vec<PromptMessage> {
    said(fold)
        .into_iter()
        .map(|said| match said {
            Said::User(text) => PromptMessage::user(text),
            Said::Assistant(text) => PromptMessage::assistant(text),
        })
        .collect()
}

pub struct FreehandCheckpointFormat;

impl CheckpointFormat for FreehandCheckpointFormat {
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
            .ok_or_else(|| Error::InvalidState("a freehand checkpoint does not decode".into()))?;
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
            || default_thinking_for_model(record.model.model.as_str()),
            |decoded| decoded.thinking,
        ))
    }

    fn transcript(&self, checkpoint: &Value, _turns: &[AdmittedTurn<'_>]) -> Vec<TranscriptItem> {
        decode(checkpoint)
            .map(|decoded| said(&decoded.state))
            .unwrap_or_default()
            .into_iter()
            .map(|said| match said {
                Said::User(text) => TranscriptItem::User(text),
                Said::Assistant(text) => TranscriptItem::Assistant(text),
            })
            .collect()
    }
}
