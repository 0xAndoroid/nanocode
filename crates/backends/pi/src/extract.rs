use crate::fold::PiDecision;
use crate::types::{PiContent, PiModelResponse};
use nanocode_gatelog::{Block, Status};
use nanocode_gates::{Decided, Extract, Extracted, Intended, Summarized, Used};
use nanocode_tool_host::ToolOutput;
use serde_json::value::RawValue;

pub struct PiExtract {
    tools: Vec<String>,
}

impl PiExtract {
    #[must_use]
    pub fn new(mut tools: Vec<String>) -> Self {
        for name in crate::tools::HAND_TOOLS {
            if !tools.iter().any(|existing| existing == name) {
                tools.push((*name).to_owned());
            }
        }
        let python = nanocode_tool_host::code_mode::PYTHON_TOOL_NAME;
        if !tools.iter().any(|name| name == python) {
            tools.push(python.to_owned());
        }
        Self { tools }
    }

    pub(crate) fn offering(mut self, names: impl IntoIterator<Item = String>) -> Self {
        for name in names {
            if !self.tools.contains(&name) {
                self.tools.push(name);
            }
        }
        self
    }

    fn tool_index(&self, name: &str) -> Option<u16> {
        self.tools
            .iter()
            .position(|entry| entry == name)
            .and_then(|pos| u16::try_from(pos).ok())
    }
}

impl Extract for PiExtract {
    fn decided(&self, decision: &RawValue) -> Decided {
        match serde_json::from_str::<PiDecision>(decision.get()) {
            Ok(PiDecision::Template(_)) => Decided::Template,
            Ok(PiDecision::Compacting { .. }) => Decided::Compaction,
            Ok(
                PiDecision::TurnStarted { .. }
                | PiDecision::UserMessage { .. }
                | PiDecision::Compacted { .. }
                | PiDecision::TurnFinished { .. }
                | PiDecision::CacheState { .. }
                | PiDecision::Settings { .. }
                | PiDecision::ContextPrefix { .. },
            ) => Decided::Turn,
            Err(_) => Decided::Template,
        }
    }

    fn compaction(&self, decision: &RawValue, response: &RawValue) -> Result<Vec<u8>, String> {
        serde_json::to_vec(&(decision, response))
            .map_err(|error| format!("a Pi compaction cannot be encoded: {error}"))
    }

    fn summary(&self, bytes: &[u8]) -> Result<Summarized, String> {
        let (decision, response) = serde_json::from_slice(bytes)
            .map_err(|error| format!("a Pi compaction cannot be read: {error}"))?;
        Ok(Summarized { decision, response })
    }

    fn blocks(&self, response: &RawValue) -> Result<Extracted, String> {
        let decoded: PiModelResponse = serde_json::from_str(response.get())
            .map_err(|error| format!("a pi reply does not decode: {error}"))?;
        let unlisted = !crate::sim::mutated(crate::sim::Mutation::UnlistedDropped)
            && !crate::sim::mutated(crate::sim::Mutation::HarnessToolsUnlisted);
        let mut blocks = Vec::with_capacity(decoded.content.len() + 1);
        blocks.push(Block::Native(response.get().as_bytes().to_vec()));
        for item in &decoded.content {
            let PiContent::ToolCall {
                id,
                name,
                arguments,
            } = item
            else {
                continue;
            };
            match self.tool_index(name) {
                Some(tool) => blocks.push(Block::ToolUse {
                    id: id.clone(),
                    tool: u64::from(tool),
                    input: serde_json::to_vec(arguments).map_err(|error| error.to_string())?,
                }),
                None if unlisted => blocks.push(Block::Native(
                    serde_json::to_vec(item).map_err(|error| error.to_string())?,
                )),
                None => {}
            }
        }
        Ok(Extracted {
            blocks,
            cost: decoded.usage.output_tokens,
            retrievable: false,
        })
    }

    fn response(&self, blocks: &[Block]) -> Result<Box<RawValue>, String> {
        let Some(Block::Native(raw)) = blocks.first() else {
            return Err("a pi reply starts with its raw payload".to_owned());
        };
        let text = std::str::from_utf8(raw).map_err(|error| error.to_string())?;
        RawValue::from_string(text.to_owned()).map_err(|error| error.to_string())
    }

    fn intended(&self, blocks: &[Block], block: usize) -> Option<Intended> {
        let Block::ToolUse { tool, .. } = blocks.get(block)? else {
            return None;
        };
        Some(Intended {
            tool: self.tools.get(usize::try_from(*tool).ok()?)?.clone(),
            block: u32::try_from(block.checked_sub(1)?).ok()?,
        })
    }

    fn tools(&self) -> Option<&[String]> {
        Some(&self.tools)
    }

    fn native(&self, blocks: &[Block], block: usize) -> Option<Used> {
        let at = u32::try_from(block.checked_sub(1)?).ok()?;
        let Block::Native(bytes) = blocks.get(block)? else {
            return None;
        };
        if crate::sim::mutated(crate::sim::Mutation::UnlistedUnread) {
            return None;
        }
        let PiContent::ToolCall { id, name, .. } = serde_json::from_slice(bytes).ok()? else {
            return None;
        };
        Some(Used {
            id,
            tool: name,
            block: at,
        })
    }

    fn unlisted(&self, id: &str, tool: &str, input: &[u8]) -> Result<Block, String> {
        if crate::sim::mutated(crate::sim::Mutation::UnlistedRefused) {
            return Err("a Pi gate log refused a tool use outside its tool list".to_owned());
        }
        let arguments = serde_json::from_slice(input)
            .map_err(|error| format!("a Pi tool use's input does not decode: {error}"))?;
        serde_json::to_vec(&PiContent::ToolCall {
            id: id.to_owned(),
            name: tool.to_owned(),
            arguments,
        })
        .map(Block::Native)
        .map_err(|error| error.to_string())
    }

    fn unlisted_arguments(&self, native: &[u8]) -> Result<Vec<u8>, String> {
        match serde_json::from_slice(native) {
            Ok(PiContent::ToolCall { arguments, .. }) => {
                serde_json::to_vec(&arguments).map_err(|error| error.to_string())
            }
            Ok(_) => Err("a Pi unlisted tool use holds no tool call".to_owned()),
            Err(error) => Err(format!("a Pi unlisted tool use does not decode: {error}")),
        }
    }

    fn result(&self, output: &RawValue) -> Result<(Status, Vec<u8>), String> {
        let value: serde_json::Value =
            serde_json::from_str(output.get()).map_err(|error| error.to_string())?;
        let content = value
            .get("content")
            .ok_or_else(|| "a Pi tool result has no content".to_owned())?;
        serde_json::from_value::<Vec<PiContent>>(content.clone())
            .map_err(|error| format!("a Pi tool result content does not decode: {error}"))?;
        let is_error = value
            .get("is_error")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| "a Pi tool result has no boolean is_error".to_owned())?;
        let status = if is_error { Status::Error } else { Status::Ok };
        Ok((status, output.get().as_bytes().to_vec()))
    }

    fn recovered(&self, output: &ToolOutput) -> Option<Box<RawValue>> {
        let (content, is_error) = crate::tools::tool_output_to_pi_content(output);
        serde_json::value::to_raw_value(&serde_json::json!({
            "content": content,
            "is_error": is_error,
            "success": !is_error,
        }))
        .ok()
    }

    fn failed(&self, text: &str) -> Result<Box<RawValue>, String> {
        serde_json::value::to_raw_value(&serde_json::json!({
            "content": [PiContent::Text { text: text.to_owned() }],
            "is_error": true,
            "success": false,
        }))
        .map_err(|error| error.to_string())
    }
}
