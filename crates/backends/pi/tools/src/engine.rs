use crate::read::ReadOutput;
use nanocode_process_contracts::{FileHost, SessionContext, SessionEnvironment, ShellExecutor};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolRunOutput {
    Text(String),
    Image {
        text: String,
        mime: &'static str,
        data_base64: String,
        detail: nanocode_image::ImageDetail,
    },
    Pdf {
        text: String,
        data_base64: String,
        filename: Option<String>,
    },
}

#[derive(Clone)]
pub struct Engine {
    shell: Arc<dyn ShellExecutor>,
    files: Arc<dyn FileHost>,
    workspace: PathBuf,
    context: Arc<SessionContext>,
}

impl Engine {
    #[must_use]
    pub fn new(
        shell: Arc<dyn ShellExecutor>,
        files: Arc<dyn FileHost>,
        workspace: PathBuf,
        context: Arc<SessionContext>,
    ) -> Self {
        Self {
            shell,
            files,
            workspace,
            context,
        }
    }

    #[must_use]
    pub const fn workspace(&self) -> &PathBuf {
        &self.workspace
    }

    pub async fn run(
        &self,
        environment: Option<&SessionEnvironment>,
        caller: &str,
        name: &str,
        args: &Value,
    ) -> Result<ToolRunOutput, String> {
        match name {
            "read" => {
                match crate::read::run_with_spill(
                    &self.context,
                    self.files.as_ref(),
                    &self.workspace,
                    args,
                    environment.is_none_or(SessionEnvironment::allow_spill),
                )
                .await?
                {
                    ReadOutput::Text(text) => Ok(ToolRunOutput::Text(text)),
                    ReadOutput::Image {
                        text,
                        mime,
                        data_base64,
                        detail,
                    } => Ok(ToolRunOutput::Image {
                        text,
                        mime,
                        data_base64,
                        detail,
                    }),
                    ReadOutput::Pdf {
                        text,
                        data_base64,
                        filename,
                    } => Ok(ToolRunOutput::Pdf {
                        text,
                        data_base64,
                        filename,
                    }),
                }
            }
            "write" => crate::write::run(&self.context, self.files.as_ref(), &self.workspace, args)
                .await
                .map(ToolRunOutput::Text),
            "edit" => crate::edit::run(&self.context, self.files.as_ref(), &self.workspace, args)
                .await
                .map(ToolRunOutput::Text),
            "bash" => crate::bash::run(
                self.shell.as_ref(),
                self.files.as_ref(),
                &self.workspace,
                environment,
                caller,
                args,
            )
            .await
            .map(ToolRunOutput::Text),
            other => Err(format!("Unknown Pi tool: {other}")),
        }
    }
}
