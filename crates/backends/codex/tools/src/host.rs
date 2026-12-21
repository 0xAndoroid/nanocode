use std::{path::PathBuf, sync::Arc};

use nanocode_process_contracts::{FileHost, ShellExecutor};
use nanocode_tool_host::{Tools, ToolsBuildError};

use super::{
    apply_patch::{HostApplyPatchHandler, Patches},
    code_mode_policy::standard_tool_policy,
    shell::{ExecCommandHandler, WriteStdinHandler},
    view_audio::HostViewAudioHandler,
    view_image::HostViewImageHandler,
    view_pdf::HostViewPdfHandler,
};

pub fn host_tools(
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
    shell: Arc<dyn ShellExecutor>,
    session_context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let tools = Tools::builder()
        .without_defaults()
        .tool(HostApplyPatchHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewImageHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewAudioHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewPdfHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(ExecCommandHandler::new(
            workspace,
            Arc::clone(&shell),
            Patches::Host(files),
            Arc::clone(&session_context),
        ));
    let tools = match shell.keeps_sessions() {
        true => tools.tool(WriteStdinHandler::new(shell, Arc::clone(&session_context))),
        false => tools,
    };
    let tools = if session_context
        .settings
        .is_tool_hidden(super::StandardTool::UpdatePlan.name())
    {
        tools
    } else {
        tools.tool(super::standard::UpdatePlanTool::new())
    };
    tools
        .build()
        .map(|tools| tools.with_code_mode_policy(standard_tool_policy()))
}

pub fn host_file_tools(
    workspace: PathBuf,
    files: Arc<dyn FileHost>,
) -> Result<Tools, ToolsBuildError> {
    Tools::builder()
        .without_defaults()
        .tool(HostApplyPatchHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewImageHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewAudioHandler::new(
            workspace.clone(),
            Arc::clone(&files),
        ))
        .tool(HostViewPdfHandler::new(workspace, files))
        .build()
        .map(|tools| tools.with_code_mode_policy(standard_tool_policy()))
}
