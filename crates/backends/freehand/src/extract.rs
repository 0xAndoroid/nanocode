use crate::fold::{FreehandDecision, ToolOut};
use crate::prompts::BASH;
use nanocode_gatelog::{Block, Status};
use nanocode_gates::{Decided, Extract, Extracted, Intended, Used};
use nanocode_model_wire::types::{PiContent, PiModelResponse};
use serde_json::value::RawValue;

pub struct FreehandExtract {
    tools: Vec<String>,
}

impl FreehandExtract {
    #[must_use]
    pub fn new(mut tools: Vec<String>) -> Self {
        for name in crate::tools::HAND_TOOLS {
            if !tools.iter().any(|existing| existing == name) {
                tools.push((*name).to_owned());
            }
        }
        Self { tools }
    }

    fn tool_index(&self, name: &str) -> Option<u16> {
        self.tools
            .iter()
            .position(|entry| entry == name)
            .and_then(|pos| u16::try_from(pos).ok())
    }
}

impl Extract for FreehandExtract {
    fn decided(&self, decision: &RawValue) -> Decided {
        match serde_json::from_str::<FreehandDecision>(decision.get()) {
            Ok(FreehandDecision::Template(_)) | Err(_) => Decided::Template,
            Ok(_) => Decided::Turn,
        }
    }

    fn blocks(&self, response: &RawValue) -> Result<Extracted, String> {
        let decoded: PiModelResponse = serde_json::from_str(response.get())
            .map_err(|error| format!("a freehand reply does not decode: {error}"))?;
        let mut blocks = Vec::with_capacity(decoded.content.len() + 1);
        blocks.push(Block::Native(response.get().as_bytes().to_vec()));
        for item in &decoded.content {
            if let PiContent::ToolCall {
                id,
                name,
                arguments,
            } = item
            {
                match self.tool_index(name) {
                    Some(tool) => {
                        let input =
                            serde_json::to_vec(arguments).map_err(|error| error.to_string())?;
                        blocks.push(Block::ToolUse {
                            id: id.clone(),
                            tool: u64::from(tool),
                            input,
                        });
                    }
                    None => {
                        let bytes = serde_json::to_vec(item).map_err(|error| error.to_string())?;
                        blocks.push(Block::Native(bytes));
                    }
                }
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
            return Err("a freehand reply starts with its raw payload".to_owned());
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

    fn native(&self, blocks: &[Block], block: usize) -> Option<Used> {
        let Block::Native(bytes) = blocks.get(block)? else {
            return None;
        };
        let index = u32::try_from(block.checked_sub(1)?).ok()?;
        let PiContent::ToolCall { id, name, .. } = serde_json::from_slice(bytes).ok()? else {
            return None;
        };
        Some(Used {
            id,
            tool: name,
            block: index,
        })
    }

    fn tools(&self) -> Option<&[String]> {
        Some(&self.tools)
    }

    fn unlisted(&self, id: &str, tool: &str, input: &[u8]) -> Result<Block, String> {
        let arguments: serde_json::Value =
            serde_json::from_slice(input).map_err(|error| error.to_string())?;
        let bytes = serde_json::to_vec(&PiContent::ToolCall {
            id: id.to_owned(),
            name: tool.to_owned(),
            arguments,
        })
        .map_err(|error| error.to_string())?;
        Ok(Block::Native(bytes))
    }

    fn unlisted_arguments(&self, native: &[u8]) -> Result<Vec<u8>, String> {
        let PiContent::ToolCall { arguments, .. } = serde_json::from_slice(native)
            .map_err(|error| format!("a freehand tool call does not decode: {error}"))?
        else {
            return Err("a freehand unlisted tool use is not a tool call".to_owned());
        };
        serde_json::to_vec(&arguments).map_err(|error| error.to_string())
    }

    fn failed(&self, text: &str) -> Result<Box<RawValue>, String> {
        serde_json::value::to_raw_value(&ToolOut::failed(BASH, text.to_owned()))
            .map_err(|error| error.to_string())
    }

    fn result(&self, output: &RawValue) -> Result<(Status, Vec<u8>), String> {
        let value: serde_json::Value =
            serde_json::from_str(output.get()).map_err(|error| error.to_string())?;
        let status = if value
            .get("is_error")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            Status::Error
        } else {
            Status::Ok
        };
        Ok((status, output.get().as_bytes().to_vec()))
    }
}
