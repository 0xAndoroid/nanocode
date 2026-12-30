use crate::prompts::BASH;
use nanocode_process_contracts::{
    ExecCommand, FileHost, OutputUnit, SessionEnvironment, ShellExecutor, WriteStdin,
};
use nanocode_tool_contracts::{
    Tool, ToolCallFuture, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
};
use nanocode_tool_host::{Tools, ToolsBuildError};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

pub const HAND_TOOLS: [&str; 1] = [BASH];

const POLL_WINDOW_MS: u64 = 10_000;
const DESCRIPTION: &str = "Run a shell script in the workspace. Returns its combined stdout and stderr, and an error naming the exit code when that is not 0. The script is killed after timeout seconds when one is given.";

#[derive(Clone)]
struct ShellTool {
    shell: Arc<dyn ShellExecutor>,
    workspace: PathBuf,
}

#[derive(Deserialize)]
struct Arguments {
    command: String,
    #[serde(default)]
    timeout: Option<u64>,
}

impl Tool for ShellTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(
            BASH,
            DESCRIPTION,
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell script to run" },
                    "timeout": { "type": "number", "description": "Timeout in seconds" }
                },
                "required": ["command"]
            }),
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
            let arguments: Arguments = input.decode_json()?;
            let environment =
                SessionEnvironment::new(context.session_id(), context.root_session_id());
            Ok(
                match self
                    .run(&arguments, environment, context.session_id())
                    .await
                {
                    Ok(output) => ToolOutput::text(output),
                    Err(error) => ToolOutput::error(error),
                },
            )
        })
    }
}

impl ShellTool {
    async fn run(
        &self,
        arguments: &Arguments,
        environment: SessionEnvironment,
        caller: &str,
    ) -> Result<String, String> {
        let limit_ms = arguments.timeout.map(|secs| secs.saturating_mul(1_000));
        let window = |elapsed_ms: u64| {
            limit_ms.map_or(POLL_WINDOW_MS, |limit| {
                limit.saturating_sub(elapsed_ms).clamp(1, POLL_WINDOW_MS)
            })
        };
        let started = nanocode_platform::now();
        let request = ExecCommand::new(
            arguments.command.clone(),
            Some(self.workspace.to_string_lossy().into_owned()),
            None,
            Some(false),
            false,
            Some(window(0)),
            Some(usize::MAX),
        )
        .with_output_unit(OutputUnit::Chars)
        .from_caller(caller)
        .with_session(environment);
        let mut result = self.shell.execute(request, &self.workspace).await;
        let mut output = std::mem::take(&mut result.output);
        while result.exit_code.is_none()
            && let Some(session) = result.session_id
        {
            let elapsed_ms =
                u64::try_from(nanocode_platform::elapsed(started).as_millis()).unwrap_or(u64::MAX);
            if let (Some(limit), Some(secs)) = (limit_ms, arguments.timeout)
                && elapsed_ms >= limit
            {
                self.shell.terminate(session, Some(caller.to_owned())).await;
                return Err(format!(
                    "{output}\n\nCommand timed out after {secs} seconds"
                ));
            }
            let session = i32::try_from(session).map_err(|error| error.to_string())?;
            let poll = WriteStdin::new(
                session,
                String::new(),
                Some(window(elapsed_ms)),
                Some(usize::MAX),
            )
            .with_output_unit(OutputUnit::Chars)
            .from_caller(caller);
            result = self.shell.write_stdin(poll).await;
            output.push_str(&result.output);
        }
        match result.exit_code {
            Some(0) => Ok(output),
            Some(code) => Err(format!("{output}\n\nCommand exited with code {code}")),
            None => Err(result
                .error
                .unwrap_or_else(|| "Command failed to execute".to_owned())),
        }
    }
}

pub fn host_tools(
    workspace: PathBuf,
    _files: Arc<dyn FileHost>,
    shell: Arc<dyn ShellExecutor>,
) -> Result<Tools, ToolsBuildError> {
    local_tools(workspace, shell)
}

pub fn local_tools(
    workspace: PathBuf,
    shell: Arc<dyn ShellExecutor>,
) -> Result<Tools, ToolsBuildError> {
    Tools::builder()
        .without_defaults()
        .tool(ShellTool { shell, workspace })
        .build()
}
