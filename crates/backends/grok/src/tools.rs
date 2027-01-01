use crate::sim::{Mutation, mutated};
use nanocode_backend_grok_client::GrokToolSpec;
use nanocode_backend_grok_tools::{Engine, NAMES, ToolRunOutput, description, parameters};
use nanocode_process_contracts::{FileHost, SessionEnvironment, ShellExecutor};
use nanocode_tool_contracts::{
    Tool, ToolCallFuture, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputContent,
    ToolResult,
};
use nanocode_tool_host::{Tools, ToolsBuildError};
use nanocode_types::ImageDetail;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

pub const HAND_TOOLS: [&str; 6] = NAMES;

#[derive(Clone)]
struct GrokToolAdapter {
    engine: Engine,
    spec: GrokToolSpec,
}

impl Tool for GrokToolAdapter {
    fn definition(&self) -> ToolDefinition {
        let name = if mutated(Mutation::ToolSchemaNameMismatch)
            && self.spec.name == "run_terminal_command"
        {
            "bash".to_owned()
        } else {
            self.spec.name.clone()
        };
        ToolDefinition::function(
            name,
            self.spec.description.clone(),
            self.spec.parameters.clone(),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let args: Value = input.decode_json()?;
            let environment =
                SessionEnvironment::new(context.session_id(), context.root_session_id());
            match self
                .engine
                .run(Some(&environment), &self.spec.name, &args)
                .await
            {
                Ok(ToolRunOutput::Text(text)) => Ok(ToolOutput::text(text)),
                Ok(ToolRunOutput::Image {
                    text,
                    mime,
                    data_base64,
                }) => Ok(ToolOutput::content(vec![
                    ToolOutputContent::InputText { text },
                    ToolOutputContent::InputImage {
                        image_url: format!("data:{mime};base64,{data_base64}"),
                        detail: ImageDetail::Auto,
                    },
                ])),
                Ok(ToolRunOutput::Pdf {
                    text,
                    data_base64,
                    filename,
                }) => Ok(ToolOutput::content(vec![
                    ToolOutputContent::InputText { text },
                    ToolOutputContent::InputFile {
                        file_data: format!("data:application/pdf;base64,{data_base64}"),
                        filename,
                    },
                ])),
                Err(error) => Ok(ToolOutput::error(error)),
            }
        })
    }
}

pub fn local_tools(engine: Engine) -> Result<Tools, ToolsBuildError> {
    let mut builder = Tools::builder().without_defaults();
    for name in NAMES {
        let desc = description(name).unwrap_or_default();
        let params = parameters(name).unwrap_or_else(|| serde_json::json!({"type": "object"}));
        builder = builder.tool(GrokToolAdapter {
            engine: engine.clone(),
            spec: GrokToolSpec {
                name: name.to_owned(),
                description: desc.to_owned(),
                parameters: params,
            },
        });
    }
    builder.build()
}

pub fn host_tools(
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
    shell: Arc<dyn ShellExecutor>,
) -> Result<Tools, ToolsBuildError> {
    local_tools(Engine::new(shell, files, workspace))
}
