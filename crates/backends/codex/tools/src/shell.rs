use std::{path::PathBuf, sync::Arc};

use nanocode_tools::{RunningTask, ToolDefinition};
use serde::Deserialize;

use super::{
    StandardTool, Tool, ToolContext, ToolInput, ToolOutput, ToolResult,
    apply_patch::{Patches, heredoc},
};

use nanocode_process_contracts::{
    DEFAULT_MAX_OUTPUT_TOKENS, ExecCommand, ExecCommandResult, OutputUnit, ShellExecutor,
    SpilledOutput, WriteStdin, effective_token_limit, redact_and_limit_in,
};
use nanocode_types::Model;

pub(crate) struct ExecCommandHandler {
    patches: Patches,
    sessions: Arc<dyn ShellExecutor>,
    workspace: PathBuf,
    session_context: Arc<nanocode_home::SessionContext>,
}

impl ExecCommandHandler {
    pub(crate) const fn new(
        workspace: PathBuf,
        sessions: Arc<dyn ShellExecutor>,
        patches: Patches,
        session_context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        Self {
            patches,
            sessions,
            workspace,
            session_context,
        }
    }
}

impl Tool for ExecCommandHandler {
    fn definition(&self) -> ToolDefinition {
        StandardTool::ExecCommand.definition()
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn running_tasks(&self) -> Vec<RunningTask> {
        self.sessions
            .running()
            .into_iter()
            .map(|process| RunningTask {
                id: process.session_id.to_string(),
                label: process.command,
                silent_for: process.silent_for,
            })
            .collect()
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let output: ToolResult = {
                let mut arguments = input.decode_json::<ExecCommandArguments>()?;
                let mut summary = String::new();
                loop {
                    let patch = match heredoc(&arguments.cmd) {
                        Ok(patch) => patch,
                        Err(error) => return Ok(ToolOutput::error(error)),
                    };
                    let Some((patch, cd, rest)) = patch else {
                        break;
                    };
                    let base = self
                        .workspace
                        .join(arguments.workdir.as_deref().unwrap_or_default());
                    let directory = base.join(cd.as_deref().unwrap_or_default());
                    let applied = match self.patches.apply(patch, directory.clone(), context).await
                    {
                        Ok(applied) => applied,
                        Err(error) => return Ok(ToolOutput::error(error)),
                    };
                    if !summary.is_empty() && !summary.ends_with('\n') {
                        summary.push('\n');
                    }
                    summary.push_str(&applied);
                    if cd.is_some() {
                        arguments.workdir = Some(directory.to_string_lossy().into_owned());
                    }
                    arguments.cmd = rest;
                    if arguments.cmd.is_empty() {
                        let (direct_limit, output_unit) = shell_output_limit(
                            arguments.max_output_tokens,
                            context,
                            &self.session_context,
                        );
                        return Ok(shell_execution(
                            ExecCommandResult {
                                chunk_id: None,
                                error: None,
                                exit_code: Some(0),
                                original_token_count: None,
                                output: summary,
                                session_id: None,
                                time_left_seconds: None,
                                wall_time_seconds: 0.0,
                            },
                            None,
                            "",
                            direct_limit,
                            output_unit,
                        ));
                    }
                }
                let (direct_limit, output_unit) =
                    shell_output_limit(arguments.max_output_tokens, context, &self.session_context);
                let command = ExecCommand::new(
                    arguments.cmd,
                    arguments.workdir,
                    arguments.shell,
                    arguments.login,
                    arguments.tty,
                    arguments.yield_time_ms,
                    None,
                )
                .with_output_unit(output_unit)
                .with_min_wait_ms(context.tool_settings().min_wait_ms)
                .from_caller(context.session_id());
                let command = for_call(command, context);
                let mut spill = None;
                #[cfg(not(target_family = "wasm"))]
                let result =
                    if let Some(owner) = self.session_context.foreground(context.session_id()) {
                        let Ok(work) = owner.admit(
                            context.call_id(),
                            context.turn_id(),
                            nanocode_home::foreground::ForegroundKind::Command,
                        ) else {
                            return Ok(ToolOutput::error("foreground is sealed"));
                        };
                        let result = self
                            .sessions
                            .execute_tracked(command, &self.workspace, Some(&mut spill), &work)
                            .await;
                        if let Some(code) = result.exit_code
                            && result.error.is_none()
                        {
                            work.command(code, result.output.clone());
                        } else {
                            if result.session_id.is_some() {
                                work.running();
                            }
                            work.consumed();
                        }
                        result
                    } else {
                        self.sessions
                            .execute_with_spill(command, &self.workspace, &mut spill)
                            .await
                    };
                #[cfg(target_family = "wasm")]
                let result = self
                    .sessions
                    .execute_with_spill(command, &self.workspace, &mut spill)
                    .await;
                if !summary.is_empty() && !summary.ends_with('\n') && !result.output.is_empty() {
                    summary.push('\n');
                }
                Ok(shell_execution(
                    result,
                    spill,
                    &summary,
                    direct_limit,
                    output_unit,
                ))
            };
            output
        })
    }
}

pub(crate) struct WriteStdinHandler {
    sessions: Arc<dyn ShellExecutor>,
    session_context: Arc<nanocode_home::SessionContext>,
}

impl WriteStdinHandler {
    pub(crate) const fn new(
        sessions: Arc<dyn ShellExecutor>,
        session_context: Arc<nanocode_home::SessionContext>,
    ) -> Self {
        Self {
            sessions,
            session_context,
        }
    }
}

impl Tool for WriteStdinHandler {
    fn definition(&self) -> ToolDefinition {
        StandardTool::WriteStdin.definition()
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let output: ToolResult = {
                let arguments = input.decode_json::<WriteStdinArguments>()?;
                let (direct_limit, output_unit) =
                    shell_output_limit(arguments.max_output_tokens, context, &self.session_context);
                let request = WriteStdin::new(
                    arguments.session_id,
                    arguments.chars,
                    arguments.yield_time_ms,
                    None,
                )
                .with_output_unit(output_unit)
                .with_min_wait_ms(context.tool_settings().min_wait_ms)
                .from_caller(context.session_id());
                let mut spill = None;
                let result = self
                    .sessions
                    .write_stdin_for_call(
                        request,
                        Some(&mut spill),
                        context.call_id(),
                        context.turn_id(),
                    )
                    .await;
                Ok(shell_execution(
                    result,
                    spill,
                    "",
                    direct_limit,
                    output_unit,
                ))
            };
            output
        })
    }
}

pub(crate) fn for_call(command: ExecCommand, context: ToolContext<'_>) -> ExecCommand {
    if context.deferred_output() {
        command.with_session(
            nanocode_home::SessionEnvironment::new(context.session_id(), context.root_session_id())
                .with_deferred_output(true),
        )
    } else {
        command
    }
}

fn shell_output_limit(
    requested: Option<usize>,
    context: ToolContext<'_>,
    session_context: &nanocode_home::SessionContext,
) -> (Option<usize>, OutputUnit) {
    if session_context.settings.tool_output_max_chars.is_some() {
        return (None, OutputUnit::Chars);
    }
    if context.deferred_output() {
        return (requested, OutputUnit::Tokens);
    }
    let (limit, output_unit) = output_limit(requested, context);
    (Some(limit), output_unit)
}

pub(crate) fn output_limit(
    requested: Option<usize>,
    context: ToolContext<'_>,
) -> (usize, OutputUnit) {
    let requested = requested.unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
    let budget = context.output_token_budget();
    let bytes = context
        .model()
        .parse::<Model>()
        .is_ok_and(Model::truncates_tool_output_by_bytes);
    match bytes && requested >= budget {
        true => (budget, OutputUnit::Chars),
        false => (requested.min(budget), OutputUnit::Tokens),
    }
}

fn shell_execution(
    mut result: ExecCommandResult,
    spill: Option<SpilledOutput>,
    prefix: &str,
    direct_limit: Option<usize>,
    output_unit: OutputUnit,
) -> ToolOutput {
    if let Some(error) = &result.error {
        return ToolOutput::error(error);
    }
    result.output.insert_str(0, prefix);
    let limit = effective_token_limit(direct_limit);
    let event_text = if result.output.len() > limit {
        let full = shell_response_text(&result);
        result.output = match spill {
            Some(spill) => {
                let body = spill.preview(limit.saturating_sub(prefix.len()), output_unit);
                format!("{prefix}{body}")
            }
            None => redact_and_limit_in(result.output, &[], limit, output_unit).0,
        };
        Some(full)
    } else {
        None
    };
    let structured_result = match serde_json::to_value(&result) {
        Ok(value) => value,
        Err(error) => {
            return ToolOutput::error(format!("failed to encode tool result: {error}"));
        }
    };
    let mut output = ToolOutput::text(shell_response_text(&result))
        .with_structured_result(structured_result)
        .with_process_trace(
            result.exit_code,
            result.session_id,
            result.original_token_count,
            result.output.len(),
            result.wall_time_seconds,
        );
    output.event_text = event_text;
    output
}

fn shell_response_text(result: &ExecCommandResult) -> String {
    let mut sections = Vec::new();
    if let Some(chunk_id) = result
        .chunk_id
        .as_deref()
        .filter(|chunk_id| !chunk_id.is_empty())
    {
        sections.push(format!("Chunk ID: {chunk_id}"));
    }
    sections.push(format!(
        "Wall time: {:.4} seconds",
        result.wall_time_seconds
    ));
    if let Some(time_left_seconds) = result.time_left_seconds {
        sections.push(format!("Time left: {time_left_seconds} seconds"));
    }
    if let Some(exit_code) = result.exit_code {
        sections.push(format!("Process exited with code {exit_code}"));
    }
    if let Some(session_id) = result.session_id {
        sections.push(format!("Process running with session ID {session_id}"));
    }
    if let Some(original_token_count) = result.original_token_count {
        sections.push(format!("Original token count: {original_token_count}"));
    }
    sections.push("Output:".to_owned());
    let mut text = sections.join("\n");
    text.push('\n');
    text.push_str(&result.output);
    text
}

#[derive(Deserialize)]
struct ExecCommandArguments {
    cmd: String,

    #[serde(default, rename = "justification")]
    _justification: Option<String>,
    #[serde(default)]
    workdir: Option<String>,
    #[serde(default)]
    shell: Option<String>,
    #[serde(default)]
    login: Option<bool>,
    #[serde(default)]
    tty: bool,
    #[serde(default)]
    yield_time_ms: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default, rename = "prefix_rule")]
    _prefix_rule: Option<Vec<String>>,
    #[serde(default, rename = "sandbox_permissions")]
    _sandbox_permissions: Option<String>,
}

#[derive(Deserialize)]
struct WriteStdinArguments {
    session_id: i32,
    #[serde(default)]
    chars: String,
    #[serde(default)]
    yield_time_ms: Option<u64>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
}
