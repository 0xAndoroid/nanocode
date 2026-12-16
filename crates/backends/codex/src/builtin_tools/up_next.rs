use nanocode_tools::ToolDefinition;
use serde::Deserialize;
use serde_json::json;

use super::{Tool, ToolContext, ToolInput, ToolOutput, ToolResult};

pub(crate) const NAME: &str = "update_up_next";

pub(crate) fn offered(model: crate::client::Model) -> bool {
    crate::client::ModelConfig::persistent_instructions(model)
        .is_some_and(|instructions| instructions.contains(NAME))
}

pub(crate) fn handlers(offered: bool) -> Vec<std::sync::Arc<dyn Tool>> {
    match offered {
        true => vec![std::sync::Arc::new(UpdateUpNextTool)],
        false => Vec::new(),
    }
}

pub struct UpdateUpNextTool;

impl Tool for UpdateUpNextTool {
    fn definition(&self) -> ToolDefinition {
        super::extensions::definition(NAME)
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let args = input.decode_json::<UpdateUpNextArgs>()?;
            nanocode_trace::debug!(
                up_next = ?args.up_next,
                history_summary = ?args.history_summary,
                "updating up next"
            );
            Ok(ToolOutput::text("ok").with_structured_result(json!({ "ok": true })))
        })
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct UpdateUpNextArgs {
    up_next: Option<String>,
    history_summary: Option<String>,
}
