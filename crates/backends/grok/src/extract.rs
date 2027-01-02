use crate::fold::{GrokDecision, GrokStepOut, GrokToolOut};
use crate::tools::{HAND_TOOLS, MEDIA_TOOLS};
use nanocode_backend_grok_client::GrokToolCall;
use nanocode_gatelog::{Block, Status};
use nanocode_gates::{Decided, Extract, Extracted, Intended, Used};
use nanocode_tool_host::code_mode::PYTHON_TOOL_NAME;
use serde_json::value::RawValue;

pub struct GrokExtract {
    tools: Vec<String>,
}

impl GrokExtract {
    #[must_use]
    pub fn new(mut tools: Vec<String>) -> Self {
        for name in [PYTHON_TOOL_NAME]
            .into_iter()
            .chain(HAND_TOOLS)
            .chain(MEDIA_TOOLS)
        {
            if !tools.iter().any(|existing| existing == name) {
                tools.push(name.to_owned());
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

impl Extract for GrokExtract {
    fn decided(&self, decision: &RawValue) -> Decided {
        match serde_json::from_str::<GrokDecision>(decision.get()) {
            Ok(GrokDecision::Template(_)) | Err(_) => Decided::Template,
            Ok(_) => Decided::Turn,
        }
    }

    fn blocks(&self, response: &RawValue) -> Result<Extracted, String> {
        let decoded: GrokStepOut = serde_json::from_str(response.get())
            .map_err(|error| format!("a grok reply does not decode: {error}"))?;
        let mut blocks = Vec::with_capacity(decoded.response.tool_calls.len() + 1);
        blocks.push(Block::Native(response.get().as_bytes().to_vec()));
        for call in &decoded.response.tool_calls {
            match self.tool_index(&call.name) {
                Some(tool) => {
                    blocks.push(Block::ToolUse {
                        id: call.id.clone(),
                        tool: u64::from(tool),
                        input: call.arguments.as_bytes().to_vec(),
                    });
                }
                None => {
                    let bytes = serde_json::to_vec(call).map_err(|error| error.to_string())?;
                    blocks.push(Block::Native(bytes));
                }
            }
        }
        Ok(Extracted {
            blocks,
            cost: decoded.response.usage.output_tokens,
            retrievable: false,
        })
    }

    fn response(&self, blocks: &[Block]) -> Result<Box<RawValue>, String> {
        let Some(Block::Native(raw)) = blocks.first() else {
            return Err("a grok reply starts with its raw payload".to_owned());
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
        let call: GrokToolCall = serde_json::from_slice(bytes).ok()?;
        Some(Used {
            id: call.id,
            tool: call.name,
            block: index,
        })
    }

    fn tools(&self) -> Option<&[String]> {
        Some(&self.tools)
    }

    fn unlisted(&self, id: &str, tool: &str, input: &[u8]) -> Result<Block, String> {
        let arguments = String::from_utf8(input.to_vec()).map_err(|error| error.to_string())?;
        let bytes = serde_json::to_vec(&GrokToolCall {
            id: id.to_owned(),
            name: tool.to_owned(),
            arguments,
        })
        .map_err(|error| error.to_string())?;
        Ok(Block::Native(bytes))
    }

    fn unlisted_arguments(&self, native: &[u8]) -> Result<Vec<u8>, String> {
        let call: GrokToolCall = serde_json::from_slice(native)
            .map_err(|error| format!("a grok tool call does not decode: {error}"))?;
        Ok(call.arguments.into_bytes())
    }

    fn failed(&self, text: &str) -> Result<Box<RawValue>, String> {
        serde_json::value::to_raw_value(&GrokToolOut::failed(
            "run_terminal_command",
            text.to_owned(),
        ))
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
