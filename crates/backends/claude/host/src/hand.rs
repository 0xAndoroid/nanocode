use std::{path::PathBuf, sync::Arc};

use nanocode_tool_host::{Tools, ToolsBuildError};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandFiles {
    #[default]
    Machine,
    Confined,
}

pub fn hand_tools_with(
    directory: PathBuf,
    files: HandFiles,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let files = match files {
        HandFiles::Machine => nanocode_backend_claude_tools::tools::ClaudeWorkspaceFiles::machine(
            &directory,
            Arc::clone(&context),
        ),
        HandFiles::Confined => {
            nanocode_backend_claude_tools::tools::ClaudeWorkspaceFiles::confined(
                &directory,
                Arc::clone(&context),
            )
        }
    }
    .map_err(|error| {
        ToolsBuildError::HostInitialization(format!(
            "Claude file tools require the hand directory {}: {error}",
            directory.display()
        ))
    })?;
    crate::claude_files::selection(
        &Arc::new(files),
        directory.clone(),
        Arc::new(nanocode_sync::Atom::new(directory)),
        None,
        Arc::new(crate::claude_bash::Jobs::default()),
        Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
        context,
    )
}
