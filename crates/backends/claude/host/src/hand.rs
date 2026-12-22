use std::{path::PathBuf, sync::Arc};

use nanocode_tool_host::{Tools, ToolsBuildError};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandFiles {
    #[default]
    Machine,
    Confined,
}

pub async fn command_web(
    workspace: &std::path::Path,
    argv: &[String],
    name: &str,
    input: &Value,
    session_context: &nanocode_home::SessionContext,
) -> Result<String, String> {
    let key = if name == "WebFetch" { "url" } else { "query" };
    let arg = input[key]
        .as_str()
        .ok_or_else(|| format!("{name} requires {key}"))?;
    let question = if name == "WebFetch" {
        input["prompt"]
            .as_str()
            .or_else(|| input["question"].as_str())
    } else {
        None
    };
    nanocode_process::run_web_commands(
        session_context,
        workspace,
        &[nanocode_process::WebCommand {
            argv,
            input: arg,
            question,
        }],
    )
    .await
}

pub fn runner_tools(
    workspace: PathBuf,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let executor = Arc::new(nanocode_process::NativeForeground(Arc::clone(&context)));
    runner_tools_with_executor(workspace, executor, context)
}

pub fn runner_tools_with_executor(
    workspace: PathBuf,
    executor: Arc<dyn nanocode_process_contracts::ForegroundExecutor>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let files = nanocode_backend_claude_tools::tools::ClaudeWorkspaceFiles::new(
        &workspace,
        Arc::clone(&context),
    )
    .map_err(|error| {
        ToolsBuildError::HostInitialization(format!(
            "Claude file tools require the runner workspace {}: {error}",
            workspace.display()
        ))
    })?;
    crate::claude_files::selection(
        &Arc::new(files),
        workspace.clone(),
        Arc::new(nanocode_sync::Atom::new(workspace)),
        None,
        Arc::new(crate::claude_bash::Jobs::default()),
        executor,
        context,
    )
}

pub fn hand_tools(
    directory: PathBuf,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    hand_tools_with(directory, HandFiles::Machine, context)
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
    let tools = crate::claude_files::selection(
        &Arc::new(files),
        directory.clone(),
        Arc::new(nanocode_sync::Atom::new(directory.clone())),
        None,
        Arc::new(crate::claude_bash::Jobs::default()),
        Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
        Arc::clone(&context),
    )?;
    let mut builder = tools.into_builder();
    let settings = &context.settings;
    for (name, command) in [
        ("WebFetch", &settings.web_fetch_command),
        ("WebSearch", &settings.web_search_command),
    ] {
        if let Some(argv) = command.as_ref().filter(|argv| !argv.is_empty()) {
            let upstream = nanocode_backend_claude_tools::upstream::tool(name);
            builder = builder.tool(nanocode_tool_host::FunctionTool::new(
                name,
                upstream.description.to_string(),
                upstream.input_schema(),
                Arc::new(CommandWeb {
                    directory: directory.clone(),
                    argv: argv.clone(),
                    context: Arc::clone(&context),
                }),
            ));
        }
    }
    builder.build()
}

struct CommandWeb {
    directory: PathBuf,
    argv: Vec<String>,
    context: Arc<nanocode_home::SessionContext>,
}

impl nanocode_tool_host::FunctionHandler for CommandWeb {
    fn call<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        _: nanocode_tool_host::ToolContext<'a>,
    ) -> nanocode_tool_host::embedded::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let supported: &[&str] = match name {
                "WebSearch" => &["query"],
                "WebFetch" => &["url", "prompt"],
                _ => return Err(format!("unsupported Hand web tool {name}")),
            };
            if let Some(key) = input
                .as_object()
                .and_then(|args| args.keys().find(|key| !supported.contains(&key.as_str())))
            {
                return Err(format!("unsupported {name} option: {key}"));
            }
            command_web(&self.directory, &self.argv, name, &input, &self.context)
                .await
                .map(Value::String)
        })
    }
}
